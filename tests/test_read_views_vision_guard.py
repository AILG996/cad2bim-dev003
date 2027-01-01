# -*- coding: utf-8 -*-
"""
Unit tests for Task 3:
- `cad2bim.agent.read_views` strict dual-view ID-binding & visual-channel guard
- `cad2bim.agent.disambiguator` telemetry counters, usage capture, and `resolve_relation(..., images=...)`
- `cad2bim.agent.vector_cropper.render_view_pair_pngs` (bulge arcs, MTEXT, LEADER, nested INSERT, cycle safety, matplotlib fallback)
"""

from __future__ import annotations

import base64
import builtins
import hashlib
import io
import json

import ezdxf
import numpy as np
import pytest

from cad2bim.agent.disambiguator import (
    Disambiguator,
    MultiProviderClient,
    ProviderConfig,
    resolve_relation,
)
from cad2bim.agent.read_views import (
    PNG_MAGIC,
    prepare_view_packet,
    review_view_packet,
    validate_view_bindings,
)
from cad2bim.agent.vector_cropper import render_view_pair_pngs


def _png(tag: bytes = b"") -> bytes:
    return PNG_MAGIC + b"0" * 32 + tag


def _base_item() -> dict:
    return {
        "packet_id": "F4_EE28",
        "scope": {"storey_id": "F4", "axis_x_span_mm": [12200.0, 15000.0]},
        "plan": {"mark": {"handle": "E86C", "text": "C1528B"}, "outline_handle": "E869"},
        "detail_tokens": [
            {"handle": "EE28", "text": "四层 C1528B 节点"},
            {"handle": "EE6C", "text": "+11.700"},
            {"handle": "EE71", "text": "+12.700"},
            {"handle": "EE76", "text": "+15.500"},
            {"handle": "EE7B", "text": "+15.550"},
            {"handle": "EE5B", "text": "1000"},
            {"handle": "EE5C", "text": "900"},
            {"handle": "EE7D", "text": "净距50"},
        ],
        "schedule_row": [{"handle": "EEEC", "text": "1500x2800"}],
        "unit_note": {"handle": "U1", "text": "标高以米计，其余尺寸以毫米计"},
        "revision_clauses": ["仅替代二至四层 A 轴 3~4 轴"],
    }


def _expected_f4() -> dict[str, str]:
    return {
        "plan_mark": "E86C",
        "detail_title": "EE28",
        "schedule_size": "EEEC",
        "finish": "EE6C",
        "sill_level": "EE71",
        "head_level": "EE76",
        "beam_soffit": "EE7B",
        "sill_dimension": "EE5B",
        "gap_note": "EE7D",
    }


def _mock_client(reply_fn) -> MultiProviderClient:
    cfg = ProviderConfig(name="local", base_url="https://mock.invalid/v1", model="mock-vlm")
    return MultiProviderClient(providers=[cfg], transport=reply_fn, env={})


def _resp_envelope(payload: dict, *, usage: dict | None = None) -> tuple[int, str]:
    body: dict = {"choices": [{"message": {"content": json.dumps(payload, ensure_ascii=False)}}]}
    if usage is not None:
        body["usage"] = usage
    return 200, json.dumps(body, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Checks 1-7: Core Dual-View Guardrails
# ---------------------------------------------------------------------------

def test_review_view_packet_checks_1_to_7():
    item = _base_item()
    p_png, d_png = _png(b"P"), _png(b"D")
    exp = _expected_f4()

    # 1. Valid 2-image byte-exact roundtrip
    usage_in = {
        "prompt_tokens": 120,
        "completion_tokens": 45,
        "total_tokens": 165,
        "prompt_cache_hit_tokens": 60,
    }

    def ok_tx(req, timeout_s):
        body = json.loads(req.data)
        blocks = body["messages"][1]["content"]
        assert len(blocks) == 3
        assert blocks[0]["type"] == "text"
        assert all(b["type"] == "image_url" for b in blocks[1:])
        dec = [base64.b64decode(b["image_url"]["url"].split(",", 1)[1], validate=True) for b in blocks[1:]]
        assert dec == [p_png, d_png]
        return _resp_envelope(
            {"packet_id": "F4_EE28", "decision": "link", "bindings": exp},
            usage=usage_in,
        )

    c = _mock_client(ok_tx)
    r = review_view_packet(c, item, plan_png=p_png, detail_png=d_png, expected_ids=exp)
    assert r["status"] == "shadow_match"
    assert r["committed"] is False
    assert r["bindings"] == exp
    assert r["images_sha256"] == [hashlib.sha256(p_png).hexdigest(), hashlib.sha256(d_png).hexdigest()]
    assert r["model_used"] == "mock-vlm"
    assert r["provider_used"] == "local"
    assert r["tokens"] == usage_in
    assert c.telemetry_counters()["vision_calls"] == 1
    assert c.telemetry_counters()["http_attempts"] == 1
    assert c.telemetry_counters()["relation_calls"] == 0
    assert c.telemetry_counters()["table_calls"] == 0
    assert c.last_meta["usage"] == usage_in
    assert c.call_history[-1]["usage"] == usage_in

    # 2. Beam depth (EE5C=900) confused as sill_dimension -> reject_evidence
    bad = dict(exp, sill_dimension="EE5C")
    r_bad = review_view_packet(
        _mock_client(lambda req, t: _resp_envelope({"packet_id": "F4_EE28", "decision": "link", "bindings": bad})),
        item,
        plan_png=p_png,
        detail_png=d_png,
        expected_ids=exp,
    )
    assert r_bad["status"] == "reject_evidence"
    assert r_bad["bindings"] == {}

    # 3. Extra numeric/coord field (sill_mm: 1000) -> invalid_schema
    r_num = review_view_packet(
        _mock_client(
            lambda req, t: _resp_envelope(
                {"packet_id": "F4_EE28", "decision": "link", "bindings": exp, "sill_mm": 1000}
            )
        ),
        item,
        plan_png=p_png,
        detail_png=d_png,
        expected_ids=exp,
    )
    assert r_num["status"] == "invalid_schema"
    assert r_num["bindings"] == {}

    # 4. Wrong packet_id -> wrong_scope
    r_sc = review_view_packet(
        _mock_client(lambda req, t: _resp_envelope({"packet_id": "F2_ED7C", "decision": "link", "bindings": exp})),
        item,
        plan_png=p_png,
        detail_png=d_png,
        expected_ids=exp,
    )
    assert r_sc["status"] == "wrong_scope"
    assert r_sc["bindings"] == {}

    # 5. Cross-storey mismatch -> abstain
    r_ab = review_view_packet(
        _mock_client(lambda req, t: _resp_envelope({"packet_id": "F4_EE28", "decision": "abstain", "bindings": {}})),
        item,
        plan_png=p_png,
        detail_png=d_png,
        expected_ids=exp,
    )
    assert r_ab["status"] == "abstain"
    assert r_ab["bindings"] == {}

    # 6. Duplicate numeric token ("1000" under two handles) without expected_ids -> requery
    item_dup = dict(item, detail_tokens=[*item["detail_tokens"], {"handle": "EE99", "text": "1000"}])
    r_dup = review_view_packet(_mock_client(ok_tx), item_dup, plan_png=p_png, detail_png=d_png)
    assert r_dup["status"] == "requery"
    assert r_dup["bindings"] == {}

    # 7. Transport timeout -> missing_visual_reply (via MultiProviderClient) or transport_exception (direct raise)
    def boom(req, t):
        raise TimeoutError("simulated")

    c_to = _mock_client(boom)
    r_to = review_view_packet(c_to, item, plan_png=p_png, detail_png=d_png, expected_ids=exp)
    assert r_to["status"] in ("transport_exception", "missing_visual_reply")
    assert c_to.telemetry_counters()["http_attempts"] == 1
    assert c_to.telemetry_counters()["vision_calls"] == 1

    class _RaisingClient:
        call_history: list[dict] = []

        def complete_json(self, *args, **kwargs):
            raise TimeoutError("direct timeout")

    r_to2 = review_view_packet(_RaisingClient(), item, plan_png=p_png, detail_png=d_png, expected_ids=exp)
    assert r_to2["status"] == "transport_exception"


# ---------------------------------------------------------------------------
# Check 8: has_images=False fake client -> missing_visual_reply
# ---------------------------------------------------------------------------

def test_fake_text_only_client_blocked_as_missing_visual_reply():
    item = _base_item()
    exp = _expected_f4()

    class _FakeTextOnlyClient:
        def __init__(self) -> None:
            self.call_history: list[dict] = []
            self.last_meta: dict = {}

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            self.call_history.append({
                "role": "vision",
                "provider_used": "fake",
                "model_used": "fake-text",
                "latency_ms": 1.0,
                "fallback_used": False,
                "has_images": False,
                "ok": True,
            })
            return {
                "ok": True,
                "data": {"packet_id": "F4_EE28", "decision": "link", "bindings": exp},
                "model_used": "fake-text",
                "provider_used": "fake",
                "latency_ms": 1.0,
            }

    r = review_view_packet(_FakeTextOnlyClient(), item, plan_png=_png(b"1"), detail_png=_png(b"2"), expected_ids=exp)
    assert r["status"] == "missing_visual_reply"
    assert r["bindings"] == {}


# ---------------------------------------------------------------------------
# Check 9: resolve_relation(..., images=[...]) routes through role="vision"
# ---------------------------------------------------------------------------

def test_resolve_relation_passes_images_to_vision_channel_and_tracks_telemetry():
    p_png, d_png = _png(b"P"), _png(b"D")
    seen_roles: list[str] = []
    seen_image_counts: list[int] = []

    def tx(req, timeout_s):
        body = json.loads(req.data)
        content = body["messages"][1]["content"]
        assert isinstance(content, list)
        img_blocks = [b for b in content if b["type"] == "image_url"]
        seen_image_counts.append(len(img_blocks))
        decoded = [base64.b64decode(b["image_url"]["url"].split(",", 1)[1], validate=True) for b in img_blocks]
        assert decoded == [p_png, d_png]
        return _resp_envelope({
            "issue_id": "ISS-1",
            "decision": "choose",
            "choice_id": "cand_rev",
            "evidence_ids": ["EE5B"],
            "rationale": "matched visual sill callout",
        })

    client = _mock_client(tx)
    issue = {"issue_id": "ISS-1", "code": "REVISION_SCOPE_REVIEW", "affected_element_ids": ["W-1"]}
    cands = [
        {"candidate_id": "cand_keep_baseline", "evidence_strength": "baseline", "auto_applicable": True, "evidence_ids": ["BASE"]},
        {"candidate_id": "cand_rev", "evidence_strength": "direct", "auto_applicable": True, "evidence_ids": ["EE5B"]},
    ]
    ev = [{"evidence_id": "EE5B", "text": "1000"}]

    disamb = Disambiguator(mode="openai_compatible", llm_client=client)
    res = disamb.resolve_relation(issue, cands, ev, images=[p_png, d_png])
    assert res["decision"] == "choose"
    assert res["choice_id"] == "cand_rev"
    assert seen_image_counts == [2]
    assert len(client.call_history) == 1
    seen_roles.append(client.call_history[0]["role"])
    assert seen_roles == ["vision"]
    assert client.call_history[0]["has_images"] is True
    counters = client.telemetry_counters()
    assert counters == {"relation_calls": 0, "vision_calls": 1, "table_calls": 0, "http_attempts": 1}

    # Text-only call increments relation_calls separately, offline does zero HTTP attempts.
    offline_c = _mock_client(lambda req, t: (_ for _ in ()).throw(AssertionError("should not call network")))
    offline_c.mode = "offline_deterministic"
    off_res = resolve_relation(issue, cands, ev, mode="offline_deterministic", client=offline_c, images=[p_png, d_png])
    assert off_res["real_requests"] == 0
    assert offline_c.telemetry_counters()["http_attempts"] == 0

    # Fallback attempt increments http_attempts per attempt while keeping vision_calls at 1.
    calls = {"n": 0}

    def flakey_tx(req, timeout_s):
        calls["n"] += 1
        if calls["n"] == 1:
            return 429, '{"error":"rate limit"}'
        return _resp_envelope({"ok": True})

    cfg1 = ProviderConfig(name="local", base_url="https://p1.invalid/v1", model="m1")
    cfg2 = ProviderConfig(name="local", base_url="https://p2.invalid/v1", model="m2")
    fb_c = MultiProviderClient(providers=[cfg1, cfg2], transport=flakey_tx, env={})
    fb_meta = fb_c.complete_json("sys", "usr", role="vision", images=[p_png], allow_image_fallback=True)
    assert fb_meta["ok"] is True and fb_meta["fallback_used"] is True
    assert fb_c.telemetry_counters() == {
        "relation_calls": 0,
        "vision_calls": 1,
        "table_calls": 0,
        "http_attempts": 2,
    }


# ---------------------------------------------------------------------------
# Check 10: render_view_pair_pngs on rich synthetic DXF + no-matplotlib fallback
# ---------------------------------------------------------------------------

def test_render_view_pair_pngs_entities_and_fallback(monkeypatch):
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # Plan view around [0, 0, 4000, 3000]
    msp.add_line((0, 0), (4000, 0), dxfattribs={"layer": "WALL"})
    msp.add_line((0, 200), (4000, 200), dxfattribs={"layer": "WALL"})
    msp.add_text("C1528B", dxfattribs={"insert": (1500, 350), "height": 180, "layer": "TEXT"})

    # Detail view far away around [10000, 10000, 14000, 14000]
    msp.add_line((10200, 10500), (13500, 10500), dxfattribs={"layer": "WALL"})
    # Bulge-arc LWPOLYLINE (semicircle bump)
    msp.add_lwpolyline(
        [(10500, 11000, 0.0), (11500, 11000, 0.5), (12500, 11000, 0.0), (12500, 12000, 0.0)],
        format="xyb",
        dxfattribs={"layer": "DETAIL"},
    )
    # MTEXT with Chinese + Unicode escape
    mt = msp.add_mtext(r"四层 C1528B 节点\P1000 \U+6807\U+9AD8", dxfattribs={"layer": "ANNO"})
    mt.set_location((10600, 13200))
    # LEADER entity
    msp.add_leader([(11200, 11500), (11800, 12300), (12600, 12300)], dxfattribs={"layer": "DIM"})

    # Nested INSERT (depth 2) + cycle-safe self/mutual reference block
    inner_blk = doc.blocks.new("DETAIL_INNER")
    inner_blk.add_text("+12.700", dxfattribs={"insert": (0, 0), "height": 120, "layer": "ANNO"})
    outer_blk = doc.blocks.new("DETAIL_OUTER")
    outer_blk.add_blockref("DETAIL_INNER", (200, 300))
    msp.add_blockref("DETAIL_OUTER", (10500, 12100))

    # Cycle blocks: CYC_A -> CYC_B -> CYC_A
    cyc_a = doc.blocks.new("CYC_A")
    cyc_b = doc.blocks.new("CYC_B")
    cyc_a.add_blockref("CYC_B", (0, 0))
    cyc_b.add_blockref("CYC_A", (0, 0))
    cyc_a.add_text("CYC_TXT", dxfattribs={"insert": (10, 10), "height": 80, "layer": "ANNO"})
    msp.add_blockref("CYC_A", (12800, 12800))

    # Transform matrix: shift global plan bbox by (-5000, -5000) into DXF local space
    mat = np.array([
        [1.0, 0.0, -5000.0],
        [0.0, 1.0, -5000.0],
        [0.0, 0.0, 1.0],
    ])
    res = render_view_pair_pngs(
        doc,
        plan_bbox_mm=[5000.0, 5000.0, 9000.0, 8000.0],
        target_outline_mm=[6200.0, 5000.0, 7700.0, 5200.0],
        detail_bbox_mm=[10000.0, 10000.0, 14000.0, 14000.0],
        mat=mat,
        dpi=160,
    )
    assert res["rendered"] is True
    assert res["plan_png"].startswith(PNG_MAGIC)
    assert res["detail_png"].startswith(PNG_MAGIC)
    assert res["plan_sha256"] == hashlib.sha256(res["plan_png"]).hexdigest()
    assert res["detail_sha256"] == hashlib.sha256(res["detail_png"]).hexdigest()
    assert len(res["plan_sha256"]) == 64
    assert len(res["detail_sha256"]) == 64

    plan_texts = {t["text"] for t in res["plan_tokens"]}
    assert "C1528B" in plan_texts

    detail_texts = [t["text"] for t in res["detail_tokens"]]
    assert any("四层 C1528B 节点" in t and "标高" in t for t in detail_texts)
    assert "+12.700" in detail_texts
    assert "CYC_TXT" in detail_texts
    for tok in res["detail_tokens"]:
        assert set(tok.keys()) == {"handle", "text", "xy_mm", "layer"}
        assert isinstance(tok["handle"], str) and tok["handle"] != ""

    # Verify red highlight (#DC2626 -> RGB ~ 220, 38, 38) appears in plan_png and NOT in detail_png.
    import matplotlib.image as mpimg

    plan_img = mpimg.imread(io.BytesIO(res["plan_png"]))[:, :, :3]
    detail_img = mpimg.imread(io.BytesIO(res["detail_png"]))[:, :, :3]
    plan_red = int(np.sum((plan_img[:, :, 0] > 0.78) & (plan_img[:, :, 1] < 0.25) & (plan_img[:, :, 2] < 0.25)))
    detail_red = int(np.sum((detail_img[:, :, 0] > 0.78) & (detail_img[:, :, 1] < 0.25) & (detail_img[:, :, 2] < 0.25)))
    assert plan_red > 50
    assert detail_red == 0

    # No-matplotlib fallback returns rendered=False gracefully with tokens preserved.
    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("mocked no matplotlib")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    fb = render_view_pair_pngs(
        doc,
        plan_bbox_mm=[0.0, 0.0, 4000.0, 3000.0],
        target_outline_mm=[1200.0, 0.0, 2700.0, 200.0],
        detail_bbox_mm=[10000.0, 10000.0, 14000.0, 14000.0],
    )
    assert fb["rendered"] is False
    assert fb["plan_png"] == b""
    assert fb["detail_png"] == b""
    assert fb["plan_sha256"] == ""
    assert fb["detail_sha256"] == ""
    assert fb["crop_meta"]["fallback_reason"] == "matplotlib_unavailable"
    assert any("+12.700" == t["text"] for t in fb["detail_tokens"])


# ---------------------------------------------------------------------------
# Check 11: Production-mode (expected_ids=None) numeric-chain validation
# ---------------------------------------------------------------------------

def test_production_mode_numeric_chain_validation():
    item = _base_item()
    exp = _expected_f4()

    # Valid F4 arithmetic chain: 15.500 - 12.700 = 2.800 (2800), 15.550 - 15.500 = 0.050 (50), 12.700 - 11.700 = 1.000 (1000)
    st, bound = validate_view_bindings(
        item,
        {"packet_id": "F4_EE28", "decision": "link", "bindings": exp},
    )
    assert st == "shadow_match"
    assert bound == exp

    # Mismatched sill dimension (900 != 1000)
    bad_sill = dict(exp, sill_dimension="EE5C")
    st2, bound2 = validate_view_bindings(
        item,
        {"packet_id": "F4_EE28", "decision": "link", "bindings": bad_sill},
    )
    assert st2 == "reject_evidence"
    assert bound2 == {}

    # Mismatched head - sill vs schedule_height (modify schedule row to 1500x2600)
    item_bad_h = dict(item, schedule_row=[{"handle": "EEEC", "text": "1500x2600"}])
    st3, _ = validate_view_bindings(
        item_bad_h,
        {"packet_id": "F4_EE28", "decision": "link", "bindings": exp},
    )
    assert st3 == "reject_evidence"

    # Mismatched gap_note (净距120 vs 15550 - 15500 = 50)
    item_bad_gap = dict(
        item,
        detail_tokens=[
            {"handle": "EE7D", "text": "净距120"} if t["handle"] == "EE7D" else t
            for t in item["detail_tokens"]
        ],
    )
    st4, _ = validate_view_bindings(
        item_bad_gap,
        {"packet_id": "F4_EE28", "decision": "link", "bindings": exp},
    )
    assert st4 == "reject_evidence"

    # Numeric value (int instead of str) inside bindings -> invalid_schema
    st5, _ = validate_view_bindings(
        item,
        {"packet_id": "F4_EE28", "decision": "link", "bindings": dict(exp, sill_dimension=1000)},
    )
    assert st5 == "invalid_schema"


# ---------------------------------------------------------------------------
# Check 12: Payload scrubber strips current/proposed/answer/expected_ids/reference
# ---------------------------------------------------------------------------

def test_prepare_view_packet_scrubs_anchoring_and_answer_keys():
    dirty = _base_item()
    dirty["current"] = {"sill_mm": 0}
    dirty["proposed"] = {"sill_mm": 1000}
    dirty["answer"] = {"bindings": _expected_f4()}
    dirty["expected_ids"] = _expected_f4()
    dirty["reference"] = {"ifc_guid": "abc"}
    dirty["scope"]["proposed"] = {"sill_mm": 999}
    dirty["plan"]["mark"]["answer"] = "E86C"

    payload, imgs = prepare_view_packet(dirty, plan_png=_png(b"A"), detail_png=_png(b"B"))
    wire = json.dumps(payload, ensure_ascii=False)
    for forbidden in ("current", "proposed", "answer", "expected_ids", "reference"):
        assert f'"{forbidden}"' not in wire
    assert imgs == [_png(b"A"), _png(b"B")]

    # Non-PNG bytes rejected cleanly.
    with pytest.raises(ValueError):
        prepare_view_packet(dirty, plan_png=b"not-a-png", detail_png=_png(b"B"))


# ---------------------------------------------------------------------------
# Review Gate 1 Fix Round 1B Regression Tests
# ---------------------------------------------------------------------------

def test_image_cross_provider_fallback_disabled_by_default():
    seen_hosts: list[str] = []

    def fail_first(req, timeout_s):
        seen_hosts.append(req.full_url)
        if "p1.invalid" in req.full_url:
            return 500, '{"error":"primary down"}'
        return _resp_envelope({"ok": True})

    cfg1 = ProviderConfig(name="p1", base_url="https://p1.invalid/v1", api_key="sk-p1-111111", model="m1")
    cfg2 = ProviderConfig(name="p2", base_url="https://p2.invalid/v1", api_key="sk-p2-222222", model="m2")
    c = MultiProviderClient(providers=[cfg1, cfg2], transport=fail_first, env={})

    res_img = c.complete_json("sys", "usr", role="vision", images=[_png(b"X")])
    assert res_img["ok"] is False
    assert res_img["abstained"] is True
    assert res_img["reason"] == "vision_provider_failed_no_cross_provider_fallback"
    assert res_img["fallback_used"] is False
    assert res_img["usage"] is None
    assert len(seen_hosts) == 1
    assert "p1.invalid" in seen_hosts[0]
    assert c.call_history[-1]["image_count"] == 1

    # Non-image text/table fallback continues to work unchanged.
    seen_hosts.clear()
    res_txt = c.complete_json("sys", "usr", role="text")
    assert res_txt["ok"] is True
    assert res_txt["provider_used"] == "p2"
    assert res_txt["fallback_used"] is True
    assert len(seen_hosts) == 2

    # Opt-in allow_image_fallback=True on __init__ enables multi-provider retry.
    seen_hosts.clear()
    c_opt = MultiProviderClient(providers=[cfg1, cfg2], transport=fail_first, env={}, allow_image_fallback=True)
    res_opt = c_opt.complete_json("sys", "usr", role="vision", images=[_png(b"Y")])
    assert res_opt["ok"] is True
    assert res_opt["provider_used"] == "p2"
    assert len(seen_hosts) == 2


def test_mixed_unit_clause_parsing_and_word_boundaries():
    from cad2bim.agent.read_views import _extract_unit_scales, _parse_schedule_height_mm, _parse_value_mm

    assert _extract_unit_scales("标高以米计 其余尺寸以毫米计") == (1000.0, 1.0)
    assert _extract_unit_scales("标高单位：米 尺寸单位：毫米") == (1000.0, 1.0)
    assert _extract_unit_scales("标高以m计 其余均以mm计") == (1000.0, 1.0)
    assert _extract_unit_scales("除标高按米外其余为毫米") == (1000.0, 1.0)
    assert _extract_unit_scales("50min") == (None, None)

    assert _parse_value_mm("50min", 1.0) is None
    assert _parse_value_mm("50min", 1000.0, is_elevation=True) is None
    assert _parse_value_mm("净距50min", 1.0) is None
    assert _parse_value_mm("1000毫米", None) == 1000.0
    assert _parse_value_mm("12米", None) == 12000.0
    assert _parse_value_mm("±0.000", 1000.0, is_elevation=True) == 0.0
    assert _parse_schedule_height_mm("1500x2800毫米", None) == 2800.0
    assert _parse_schedule_height_mm("1.5x2.8米", None) == 2800.0
    assert _parse_schedule_height_mm("1500x2800min", 1.0) is None


def test_numeric_chain_duplicates_beam_soffit_negative_and_required_bindings():
    item = _base_item()
    exp = _expected_f4()

    # Duplicate normalized elevations: +12.700 vs 12.700 / +12.70 / 12700mm -> requery
    for dup_txt in ("12.700", "+12.70", "12700mm"):
        item_dup_e = dict(item, detail_tokens=[*item["detail_tokens"], {"handle": "DUP_E", "text": dup_txt}])
        st, b = validate_view_bindings(item_dup_e, {"packet_id": "F4_EE28", "decision": "link", "bindings": exp})
        assert st == "requery", f"expected requery for {dup_txt}"
        assert b == {}

    # Wrapped dimension token "窗台1000" colliding with bare "1000" -> requery
    item_wrap = dict(item, detail_tokens=[*item["detail_tokens"], {"handle": "WRAP_1000", "text": "窗台1000"}])
    st_w, _ = validate_view_bindings(item_wrap, {"packet_id": "F4_EE28", "decision": "link", "bindings": exp})
    assert st_w == "requery"

    # Duplicate gap_note text and parsed gap_mm -> requery
    for dup_gap in ("净距50", "50mm"):
        item_gap_d = dict(item, detail_tokens=[*item["detail_tokens"], {"handle": "DUP_G", "text": dup_gap}])
        st_g, _ = validate_view_bindings(item_gap_d, {"packet_id": "F4_EE28", "decision": "link", "bindings": exp})
        assert st_g == "requery", f"expected requery for {dup_gap}"

    # "50min" must NOT falsely collide with "净距50"
    item_50min = dict(item, detail_tokens=[*item["detail_tokens"], {"handle": "TIME_NOTE", "text": "50min"}])
    st_min, _ = validate_view_bindings(item_50min, {"packet_id": "F4_EE28", "decision": "link", "bindings": exp})
    assert st_min == "shadow_match"

    # beam_soffit bound without gap_note -> requery
    no_gap = {k: v for k, v in exp.items() if k != "gap_note"}
    st_ng, _ = validate_view_bindings(item, {"packet_id": "F4_EE28", "decision": "link", "bindings": no_gap})
    assert st_ng == "requery"

    # Negative sill_dim_mm -> reject_evidence (even if sill - finish were negative)
    item_neg_sill = dict(
        item,
        detail_tokens=[
            {"handle": "EE6C", "text": "+12.700"} if t["handle"] == "EE6C" else
            {"handle": "EE71", "text": "+11.700"} if t["handle"] == "EE71" else
            {"handle": "EE76", "text": "+14.500"} if t["handle"] == "EE76" else
            {"handle": "EE7B", "text": "+14.550"} if t["handle"] == "EE7B" else
            {"handle": "EE5B", "text": "-1000"} if t["handle"] == "EE5B" else t
            for t in item["detail_tokens"]
        ],
    )
    st_neg, _ = validate_view_bindings(item_neg_sill, {"packet_id": "F4_EE28", "decision": "link", "bindings": exp})
    assert st_neg == "reject_evidence"

    # Missing plan_mark or detail_title -> requery; unknown plan_mark -> reject_evidence
    for req_k in ("plan_mark", "detail_title"):
        missing = {k: v for k, v in exp.items() if k != req_k}
        st_m, _ = validate_view_bindings(item, {"packet_id": "F4_EE28", "decision": "link", "bindings": missing})
        assert st_m == "requery", f"expected requery when missing {req_k}"

    bad_pm = dict(exp, plan_mark="NON_EXISTENT")
    st_pm, _ = validate_view_bindings(item, {"packet_id": "F4_EE28", "decision": "link", "bindings": bad_pm})
    assert st_pm == "reject_evidence"


def test_prepare_view_packet_projects_tokens_and_case_insensitive_scrub():
    dirty = _base_item()
    dirty["plan"]["mark"] = {"handle": "E86C", "text": "C1528B", "xy_mm": [100.0, 200.0], "layer": "TEXT"}
    dirty["detail_tokens"] = [
        {"handle": "EE5B", "text": "1000", "xy_mm": [10.0, 20.0], "bbox_mm": [0, 0, 10, 10], "layer": "ANNO"}
    ]
    dirty["plan_tokens"] = [
        {"handle": "E86C", "text": "C1528B", "xy_mm": [50.0, 60.0], "layer": "PLAN"}
    ]
    dirty["schedule_row"] = [
        {"handle": "EEEC", "text": "1500x2800", "xy_mm": [1.0, 2.0], "layer": "SCHED"}
    ]
    dirty["unit_note"] = {"handle": "U1", "text": "标高以米计 其余尺寸以毫米计", "xy_mm": [9.0, 9.0], "layer": "U"}
    dirty["scope"]["Current"] = {"sill_mm": 0}
    dirty["scope"]["PROPOSED"] = {"sill_mm": 1000}
    dirty["scope"]["Expected_IDs"] = {"x": "y"}
    dirty["scope"]["Gold"] = "leak"

    payload, _ = prepare_view_packet(dirty, plan_png=_png(b"A"), detail_png=_png(b"B"))
    assert payload["plan_mark"] == {"handle": "E86C", "text": "C1528B"}
    assert payload["detail_tokens"] == [{"handle": "EE5B", "text": "1000"}]
    assert payload["plan_tokens"] == [{"handle": "E86C", "text": "C1528B"}]
    assert payload["schedule_row"] == [{"handle": "EEEC", "text": "1500x2800"}]
    assert payload["unit_note"] == {"handle": "U1", "text": "标高以米计 其余尺寸以毫米计"}

    wire = json.dumps(payload, ensure_ascii=False)
    for leaked in ("xy_mm", "bbox_mm", '"layer"', "Current", "PROPOSED", "Expected_IDs", "Gold"):
        assert leaked not in wire


def test_vlm_only_env_cache_keys_telemetry_usage_and_image_guards(tmp_path):
    p_png, d_png = _png(b"P"), _png(b"D")
    issue = {"issue_id": "ISS-V", "code": "REVISION_SCOPE_REVIEW", "affected_element_ids": ["W-1"]}
    cands = [
        {"candidate_id": "cand_keep_baseline", "evidence_strength": "baseline", "auto_applicable": True, "evidence_ids": ["BASE"]},
        {"candidate_id": "cand_rev", "evidence_strength": "direct", "auto_applicable": True, "evidence_ids": ["EE5B"]},
    ]
    ev = [{"evidence_id": "EE5B", "text": "1000"}]

    # 1. CAD2BIM_VLM_*-only MultiProviderClient works through resolve_relation(..., images=[...]).
    seen_models: list[str] = []

    def vlm_tx(req, timeout_s):
        body = json.loads(req.data)
        seen_models.append(body["model"])
        return _resp_envelope({
            "issue_id": "ISS-V",
            "decision": "choose",
            "choice_id": "cand_rev",
            "evidence_ids": ["EE5B"],
            "rationale": "vlm-only ok",
        })

    vlm_env = {
        "CAD2BIM_VLM_API_KEY": "sk-vlm-only-123456",
        "CAD2BIM_VLM_BASE_URL": "https://vlm.invalid/v1",
        "CAD2BIM_VLM_MODEL": "vision-only-model-v1",
    }
    vlm_client = MultiProviderClient(mode="openai_compatible", transport=vlm_tx, env=vlm_env)
    assert vlm_client.is_configured() is False
    assert vlm_client.is_configured(role="vision") is True

    cache: dict[str, dict] = {}
    res_vlm = resolve_relation(issue, cands, ev, mode="openai_compatible", client=vlm_client, cache=cache, images=[p_png, d_png])
    assert res_vlm["decision"] == "choose"
    assert res_vlm["real_requests"] == 1
    assert seen_models == ["vision-only-model-v1"]
    assert any(k.startswith("vision-only-model-v1|") for k in cache)

    # 2. Image cache key differentiates [b"AB", b"C"] vs [b"A", b"BC"] and detects overwritten file content.
    cache2: dict[str, dict] = {}
    c_calls = {"n": 0}

    def count_tx(req, timeout_s):
        c_calls["n"] += 1
        return _resp_envelope({
            "issue_id": "ISS-V",
            "decision": "choose",
            "choice_id": "cand_rev",
            "evidence_ids": ["EE5B"],
            "rationale": "ok",
        })

    c_cache = _mock_client(count_tx)
    resolve_relation(issue, cands, ev, mode="openai_compatible", client=c_cache, cache=cache2, images=[b"AB", b"C"])
    resolve_relation(issue, cands, ev, mode="openai_compatible", client=c_cache, cache=cache2, images=[b"A", b"BC"])
    assert c_calls["n"] == 2

    img_file = tmp_path / "view.png"
    img_file.write_bytes(_png(b"FIRST"))
    resolve_relation(issue, cands, ev, mode="openai_compatible", client=c_cache, cache=cache2, images=[img_file])
    assert c_calls["n"] == 3
    img_file.write_bytes(_png(b"SECOND"))
    resolve_relation(issue, cands, ev, mode="openai_compatible", client=c_cache, cache=cache2, images=[str(img_file)])
    assert c_calls["n"] == 4

    # 3. Telemetry: role="vision" without images does NOT increment vision_calls; role="text" increments relation_calls.
    tel_c = _mock_client(lambda req, t: _resp_envelope({"ok": True}))
    tel_c.complete_json("sys", "usr", role="vision", images=None)
    assert tel_c.telemetry_counters()["vision_calls"] == 0
    assert tel_c.telemetry_counters()["http_attempts"] == 1
    tel_c.complete_json("sys", "usr", role="text")
    assert tel_c.telemetry_counters()["relation_calls"] == 1

    # 4. Early returns include usage=None; HTTP 200 non-JSON preserves usage.
    off_c = MultiProviderClient(mode="offline_deterministic", env={})
    assert off_c.complete_json("s", "u")["usage"] is None
    empty_c = MultiProviderClient(providers=[], env={})
    assert empty_c.complete_json("s", "u")["usage"] is None
    bad_img_c = _mock_client(lambda req, t: _resp_envelope({"ok": True}))
    assert bad_img_c.complete_json("s", "u", images=[tmp_path / "missing.png"])["usage"] is None

    usage_non_json = {"prompt_tokens": 55, "completion_tokens": 12, "total_tokens": 67}
    non_json_c = _mock_client(
        lambda req, t: (200, json.dumps({"choices": [{"message": {"content": "not json"}}], "usage": usage_non_json}))
    )
    nj_res = non_json_c.complete_json("s", "u", role="text")
    assert nj_res["ok"] is False
    assert nj_res["usage"] == usage_non_json
    assert non_json_c.call_history[-1]["usage"] == usage_non_json

    # 5. image_count != len(imgs) triggers missing_visual_reply in review_view_packet.
    class _WrongImgCountClient:
        def __init__(self) -> None:
            self.call_history: list[dict] = []
            self.last_meta: dict = {}

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            self.call_history.append({
                "role": "vision",
                "provider_used": "fake",
                "model_used": "fake-vlm",
                "latency_ms": 1.0,
                "fallback_used": False,
                "has_images": True,
                "image_count": 1,
                "ok": True,
            })
            return {
                "ok": True,
                "data": {"packet_id": "F4_EE28", "decision": "link", "bindings": _expected_f4()},
                "model_used": "fake-vlm",
                "provider_used": "fake",
                "latency_ms": 1.0,
            }

    r_wc = review_view_packet(_WrongImgCountClient(), _base_item(), plan_png=p_png, detail_png=d_png, expected_ids=_expected_f4())
    assert r_wc["status"] == "missing_visual_reply"

    # 6. Custom client whose complete_decision lacks `images` param fails closed instead of running text-only.
    class _NoImageParamClient:
        called = False

        def complete_decision(self, task, payload, allowed_choices):
            self.called = True
            return {"issue_id": "ISS-V", "decision": "choose", "choice_id": "cand_rev", "evidence_ids": ["EE5B"]}

    no_img_c = _NoImageParamClient()
    res_no_img = resolve_relation(issue, cands, ev, mode="openai_compatible", client=no_img_c, images=[p_png, d_png])
    assert no_img_c.called is False
    assert res_no_img["degraded"] is True
    assert res_no_img["reason"] == "llm_client_unconfigured_for_vision"


def test_render_view_pair_pngs_alias_zero_entities_warning_and_empty_handle_skip():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_line((0, 0), (1000, 0), dxfattribs={"layer": "WALL"})
    txt_empty = msp.add_text("NO_HANDLE", dxfattribs={"insert": (200, 200), "height": 100, "layer": "ANNO"})
    txt_empty.dxf.handle = ""

    # Empty plan window triggers zero_entities_warning
    res_empty = render_view_pair_pngs(
        doc,
        plan_bbox_mm=[50000.0, 50000.0, 51000.0, 51000.0],
        target_outline_mm=[50100.0, 50100.0, 50200.0, 50200.0],
        detail_bbox_mm=[0.0, 0.0, 1200.0, 1200.0],
        global_to_local_mat=np.eye(3),
    )
    assert res_empty["crop_meta"]["zero_entities_warning"] is True
    assert all(t["handle"] != "" for t in res_empty["detail_tokens"])

    # Mutual exclusivity of mat and global_to_local_mat
    with pytest.raises(ValueError):
        render_view_pair_pngs(
            doc,
            plan_bbox_mm=[0, 0, 1000, 1000],
            target_outline_mm=[0, 0, 100, 100],
            detail_bbox_mm=[0, 0, 1000, 1000],
            mat=np.eye(3),
            global_to_local_mat=np.eye(3),
        )
