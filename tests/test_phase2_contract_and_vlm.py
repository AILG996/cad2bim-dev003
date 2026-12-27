# -*- coding: utf-8 -*-
"""
Unit tests for Phase 2A:
- Multi-Provider OpenAI-Compatible Router (`ProviderConfig`, `MultiProviderClient`,
  `resolve_provider_stack`, `describe_provider_stack`, `scrub_secrets`)
- Building Contract Compiler & Post-Build Verifier (`compile_building_contract`,
  `check_model_against_contract`)
- CrossProjection-Style Pre-Aligned Candidate Visual Harness (`render_prealigned_candidate_crop`)

All tests are 100% synthetic and offline (ZERO real external HTTP calls).
"""

from __future__ import annotations

import builtins
import json
from pathlib import Path
import urllib.request

import ezdxf
import pytest

from cad2bim.agent.contract_compiler import (
    check_model_against_contract,
    compile_building_contract,
)
from cad2bim.agent.disambiguator import (
    DEFAULT_DEEPSEEK_BASE_URL,
    DEFAULT_DEEPSEEK_MODEL,
    MultiProviderClient,
    OpenAICompatibleClient,
    ProviderConfig,
    _scrub_nested_strings,
    describe_provider_stack,
    resolve_provider_stack,
    resolve_relation,
    scrub_secrets,
)
from cad2bim.agent.vector_cropper import render_prealigned_candidate_crop


# ---------------------------------------------------------------------------
# 1. Provider Stack Resolution & Secret Redaction
# ---------------------------------------------------------------------------

def test_provider_stack_deepseek_default_and_secret_redaction():
    secret = "sk-deepseek-fake-secret-99887766"
    env = {"DEEPSEEK_API_KEY": secret}

    stack = resolve_provider_stack("default", env=env)
    assert len(stack) == 1
    assert stack[0].name == "deepseek"
    assert stack[0].base_url == DEFAULT_DEEPSEEK_BASE_URL
    assert stack[0].model == DEFAULT_DEEPSEEK_MODEL
    assert stack[0].has_key is True
    assert secret not in repr(stack[0])

    desc = describe_provider_stack(env=env)
    desc_json = json.dumps(desc, ensure_ascii=False)
    assert secret not in desc_json
    assert desc["secrets_redacted"] is True
    assert desc["env_key_presence"]["DEEPSEEK_API_KEY"] is True
    assert desc["roles"]["default"][0]["has_key"] is True
    assert desc["roles"]["default"][0]["model"] == DEFAULT_DEEPSEEK_MODEL
    assert desc["roles"]["vision"][0]["name"] == "deepseek"


def test_provider_stack_priority_and_free_mixing_overrides():
    env = {
        "DEEPSEEK_API_KEY": "sk-ds-fake-11111111",
        "OPENAI_API_KEY": "sk-oai-fake-22222222",
        "DASHSCOPE_API_KEY": "sk-qwen-fake-33333333",
        "GEMINI_API_KEY": "AIzaSyFakeGeminiKey99999999",
        "CAD2BIM_VLM_API_KEY": "sk-vlm-override-44444444",
        "CAD2BIM_VLM_BASE_URL": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "CAD2BIM_VLM_MODEL": "qwen2.5-vl-72b-instruct",
        "CAD2BIM_TABLE_MODEL": "deepseek-flash",
        "CAD2BIM_LLM_FALLBACK_PROVIDERS": "gemini,local",
    }

    default_stack = resolve_provider_stack("default", env=env)
    assert [p.name for p in default_stack] == ["deepseek", "gemini", "local"]
    assert default_stack[0].model == DEFAULT_DEEPSEEK_MODEL

    vision_stack = resolve_provider_stack("vision", env=env)
    assert vision_stack[0].name == "qwen"
    assert vision_stack[0].model == "qwen2.5-vl-72b-instruct"
    assert vision_stack[1].name == "deepseek"
    assert [p.name for p in vision_stack] == ["qwen", "deepseek", "gemini", "local"]

    table_stack = resolve_provider_stack("table", env=env)
    assert table_stack[0].name == "deepseek"
    assert table_stack[0].model == "deepseek-flash"

    # CAD2BIM_LLM_API_KEY overrides DEEPSEEK_API_KEY, and OpenAI works when both unset.
    env_oai_only = {"OPENAI_API_KEY": "sk-oai-only-55555555"}
    oai_stack = resolve_provider_stack("default", env=env_oai_only)
    assert oai_stack[0].name == "openai"
    assert oai_stack[0].base_url == "https://api.openai.com/v1"

    env_json_fb = {
        "DEEPSEEK_API_KEY": "sk-ds-jsonfb-66666666",
        "CAD2BIM_LLM_FALLBACK_PROVIDERS": json.dumps([
            {
                "name": "custom_vllm",
                "base_url": "http://10.0.0.5:8000/v1",
                "api_key": "sk-vllm-77777777",
                "model": "qwen2.5-vl-local",
                "supports_vision": True,
            }
        ]),
    }
    json_stack = resolve_provider_stack("vision", env=env_json_fb)
    assert [p.name for p in json_stack] == ["deepseek", "custom_vllm"]


def test_offline_deterministic_makes_zero_network_calls(monkeypatch):
    def _forbid_network(*args, **kwargs):
        raise AssertionError("Network call strictly forbidden in offline_deterministic mode!")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    client = MultiProviderClient(
        mode="offline_deterministic",
        env={"DEEPSEEK_API_KEY": "sk-never-call-88888888"},
    )
    assert client.is_configured() is False
    resp = client.complete_json("sys", "user", role="vision")
    assert resp["ok"] is False
    assert resp["abstained"] is True
    assert resp["reason"] == "offline_deterministic_mode"
    assert resp["provider_used"] is None
    assert resp["fallback_used"] is False


def test_multiprovider_multimodal_payload_fallback_and_secret_scrub(tmp_path: Path):
    ds_secret = "sk-ds-leakcheck-abcdef123456"
    qwen_secret = "sk-qwen-leakcheck-fedcba654321"
    env = {
        "DEEPSEEK_API_KEY": ds_secret,
        "DASHSCOPE_API_KEY": qwen_secret,
        "CAD2BIM_LLM_FALLBACK_PROVIDERS": "qwen",
    }

    png_bytes = b"\x89PNG\r\n\x1a\nfake-png-content"
    png_path = tmp_path / "sample.png"
    png_path.write_bytes(png_bytes)

    seen_requests: list[dict] = []

    def _mock_transport(req: urllib.request.Request, timeout_s: float) -> tuple[int, str]:
        body = json.loads(req.data.decode("utf-8"))
        seen_requests.append({"url": req.full_url, "body": body, "timeout": timeout_s})
        if "deepseek" in req.full_url:
            # Simulate HTTP 400 rejecting image_url while echoing secret token in error body!
            return (
                400,
                f"invalid_request: image_url unsupported for model with key {ds_secret}",
            )
        # Fallback Qwen returns fenced JSON
        return (
            200,
            json.dumps({
                "choices": [{
                    "message": {
                        "content": f'```json\n{{"selected_tag": "#C2", "confidence": 0.91, "note": "echo {qwen_secret}"}}\n```'
                    }
                }]
            }),
        )

    client = MultiProviderClient(mode="openai_compatible", transport=_mock_transport, env=env)
    blocked_resp = client.complete_json(
        "Select candidate tag only.",
        "Which tag matches the stair opening?",
        images=[png_bytes, str(png_path)],
        role="vision",
        timeout_s=15.0,
    )
    assert blocked_resp["ok"] is False
    assert blocked_resp["reason"] == "vision_provider_failed_no_cross_provider_fallback"
    assert len(seen_requests) == 1
    seen_requests.clear()

    resp = client.complete_json(
        "Select candidate tag only.",
        "Which tag matches the stair opening?",
        images=[png_bytes, str(png_path)],
        role="vision",
        timeout_s=15.0,
        allow_image_fallback=True,
    )

    assert resp["ok"] is True
    assert resp["abstained"] is False
    assert resp["provider_used"] == "qwen"
    assert resp["fallback_used"] is True
    assert resp["latency_ms"] >= 0.0
    assert resp["data"]["selected_tag"] == "#C2"
    assert resp["data"]["confidence"] == 0.91

    # Verify multimodal data:image/png;base64,... content parts were sent
    user_parts = seen_requests[0]["body"]["messages"][1]["content"]
    assert isinstance(user_parts, list)
    img_parts = [p for p in user_parts if p.get("type") == "image_url"]
    assert len(img_parts) == 2
    assert img_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert img_parts[1]["image_url"]["url"].startswith("data:image/png;base64,")

    # Verify ZERO secret leakage anywhere in returned dict or call history
    dump = json.dumps({"resp": resp, "history": client.call_history}, ensure_ascii=False)
    assert ds_secret not in dump
    assert qwen_secret not in dump
    assert "[REDACTED]" in dump


def test_multiprovider_fallback_on_429_404_and_clean_abstention():
    providers = [
        ProviderConfig(name="p1", base_url="https://p1.example/v1", api_key="sk-p1-secret-111111", model="m1"),
        ProviderConfig(name="p2", base_url="https://p2.example/v1", api_key="sk-p2-secret-222222", model="m2"),
        ProviderConfig(name="p3", base_url="https://p3.example/v1", api_key="sk-p3-secret-333333", model="m3"),
    ]
    calls: list[str] = []

    def _transport_recover(req: urllib.request.Request, timeout_s: float) -> tuple[int, str]:
        calls.append(req.full_url)
        if "p1.example" in req.full_url:
            return (429, "rate limited")
        if "p2.example" in req.full_url:
            return (404, "model not found")
        return (200, json.dumps({"choices": [{"message": {"content": '{"answer": "ok"}'}}]}))

    client = MultiProviderClient(providers=providers, transport=_transport_recover, env={})
    resp = client.complete_json("sys", "usr")
    assert len(calls) == 3
    assert resp["ok"] is True
    assert resp["provider_used"] == "p3"
    assert resp["fallback_used"] is True

    # All providers fail -> clean offline abstention with secret scrubbing
    def _transport_fail(req: urllib.request.Request, timeout_s: float) -> tuple[int, str]:
        raise RuntimeError(f"boom with Bearer sk-p1-secret-111111")

    failing_client = MultiProviderClient(providers=providers, transport=_transport_fail, env={})
    fail_resp = failing_client.complete_json("sys", "usr")
    assert fail_resp["ok"] is False
    assert fail_resp["abstained"] is True
    assert fail_resp["reason"] == "all_providers_failed"
    assert "sk-p1-secret-111111" not in json.dumps(fail_resp)


def test_openai_compatible_client_backward_compatible(monkeypatch):
    for var in ("CAD2BIM_LLM_BASE_URL", "CAD2BIM_LLM_API_KEY", "CAD2BIM_LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)
    legacy = OpenAICompatibleClient()
    assert legacy.is_configured() is False
    assert legacy.complete_json("task", {}, ["a"]) is None
    assert "sk-test-token-123456" not in scrub_secrets("err sk-test-token-123456", extra_secrets=("sk-test-token-123456",))


# ---------------------------------------------------------------------------
# 2. Building Contract Compiler & Post-Build Verifier
# ---------------------------------------------------------------------------

def test_contract_rejects_incidental_raft_and_catches_bogus_raft_violation(monkeypatch):
    def _forbid_network(*args, **kwargs):
        raise AssertionError("compile_building_contract offline mode must not call network!")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    spec = {
        "raw_text": (
            "本工程参考《钢筋混凝土筏板基础设计图集》16G101。\n"
            "通用说明：保护层厚度：独立基础、承台、筏板基础均为40mm。\n"
            "本工程基础采用预应力管桩及桩承台，承台顶标高-1.500m。\n"
            "设备管井待管道安装完毕后封板，未注明的板厚100mm。\n"
            "未注明的楼板厚度均为120mm；屋面板厚150mm。\n"
            "未注明的空心楼板厚度均为250mm，阴影处空心板厚300mm。\n"
            "建筑标高较结构标高高出50mm。\n"
            "屋面女儿墙高度为1200mm；外廊临空栏杆高度1.10m。\n"
        ),
        "storeys": [
            {"storey_id": "B1", "storey_name": "地下一层", "elevation_mm": -4500.0},
            {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
            {"storey_id": "F2", "storey_name": "二层", "elevation_mm": 3600.0},
            {"storey_id": "RF", "storey_name": "屋顶层", "elevation_mm": 7200.0},
        ],
    }

    contract = compile_building_contract(
        "SYNTH-PILE",
        spec,
        struct_info={"is_raft_foundation": True, "raft_thickness_mm": 800.0},
        mode="offline_deterministic",
    )

    assert contract["schema_version"] == 1
    fc = contract["foundation_contract"]
    assert fc["foundation_kind"] == "pile_cap"
    assert fc["foundation_top_z_mm"] == -1500.0
    assert fc["raft_thickness_mm"] is None
    assert any("rejected_incidental_raft" in a for a in fc["assumptions"])
    assert any("ignored_struct_info_is_raft_flag" in a for a in fc["assumptions"])

    sc = contract["slab_contract"]
    assert sc["default_thickness_mm"] == 120.0
    assert sc["roof_thickness_mm"] == 150.0
    assert sc["hollow_default_mm"] == 250.0
    assert sc["hollow_shaded_mm"] == 300.0
    assert sc["arch_struct_finish_diff_mm"] == 50.0
    assert len(sc["evidence_quotes"]) >= 5

    ec = contract["enclosure_contract"]
    assert ec["parapet_height_mm"] == 1200.0
    assert ec["railing_height_mm"] == 1100.0
    assert len(ec["evidence_quotes"]) >= 2

    # Post-build verifier catches bogus FT-F1-RAFT + missing RF cap + silent T3 default
    bad_elements = [
        {"element_id": "FT-F1-RAFT", "ifc_class": "IfcSlab", "category": "foundation", "storey_id": "B1"},
        {"element_id": "W-F1-001", "ifc_class": "IfcWall", "category": "wall", "storey_id": "F1", "evidence_tier": "T3"},
    ]
    bad_storeys = [
        {"storey_id": "B1", "elevation_mm": -4500.0},
        {"storey_id": "F1", "elevation_mm": 0.0},
        {"storey_id": "F2", "elevation_mm": 3600.0},
        # RF omitted!
    ]
    check_bad = check_model_against_contract(contract, bad_elements, bad_storeys)
    assert check_bad["passed"] is False
    v_kinds = {v["kind"] for v in check_bad["violations"]}
    assert "forbid_bogus_raft" in v_kinds
    assert "required_storeys_present" in v_kinds
    assert "top_storey_roof_cap" in v_kinds
    assert any("FT-F1-RAFT" in v["element_ids"] for v in check_bad["violations"])
    w_kinds = {w["kind"] for w in check_bad["warnings"]}
    assert "no_silent_t3_defaults" in w_kinds

    # Compliant model passes cleanly
    good_elements = [
        {"element_id": "FT-B1-CT1", "ifc_class": "IfcFooting", "predefined_type": "PILE_CAP", "storey_id": "B1"},
        {"element_id": "SL-RF-001", "ifc_class": "IfcSlab", "category": "slab", "storey_id": "RF"},
        {
            "element_id": "W-F1-002",
            "ifc_class": "IfcWall",
            "category": "wall",
            "storey_id": "F1",
            "evidence_tier": "T3",
            "assumption": "default_wall_finish",
        },
    ]
    check_good = check_model_against_contract(contract, good_elements, spec["storeys"])
    assert check_good["passed"] is True
    assert check_good["violations"] == []
    assert check_good["warnings"] == []


def test_contract_true_raft_and_missing_evidence_agenda():
    raft_contract = compile_building_contract(
        "SYNTH-RAFT",
        {"raw_text": "本工程采用平板式筏板基础，筏板厚度800mm，屋顶设机房层。\nKL1(3) 300x600"},
        storeys=[{"storey_id": "F1", "elevation_mm": 0.0}, {"storey_id": "RF", "elevation_mm": 4000.0}],
    )
    assert raft_contract["foundation_contract"]["foundation_kind"] == "raft"
    assert raft_contract["foundation_contract"]["raft_thickness_mm"] == 800.0
    inv_kinds = {inv["kind"] for inv in raft_contract["invariants"]}
    assert "forbid_bogus_raft" not in inv_kinds

    agenda_kinds = {item["kind"] for item in raft_contract["missing_evidence_agenda"]}
    assert "missing_penthouse_elevation" in agenda_kinds
    assert "unknown_slab_thickness" in agenda_kinds
    assert "unknown_parapet_height" in agenda_kinds
    assert "unresolved_beam_schedule" in agenda_kinds

    # Missing foundation check caught
    no_fnd = check_model_against_contract(
        raft_contract,
        [{"element_id": "SL-RF", "ifc_class": "IfcSlab", "storey_id": "RF"}],
        [{"storey_id": "F1"}, {"storey_id": "RF"}],
    )
    assert no_fnd["passed"] is False
    assert any(v["kind"] == "lowest_storey_foundation_support" for v in no_fnd["violations"])


def test_contract_optional_table_assist_validates_quotes_and_blocks_coords():
    class _GoodTableClient:
        def complete_json(self, system_prompt, user_prompt, *, role="default", **kwargs):
            assert role == "table"
            return {
                "ok": True,
                "provider_used": "deepseek",
                "model_used": DEFAULT_DEEPSEEK_MODEL,
                "fallback_used": False,
                "data": {
                    "parapet_height_mm": 1350.0,
                    "evidence_quotes": [{"quote": "顶层设砖砌压顶女儿墙1350mm"}],
                },
            }

    c_good = compile_building_contract(
        "SYNTH-AI-GOOD",
        {"raw_text": "顶层设砖砌压顶女儿墙1350mm"},
        mode="openai_compatible",
        client=_GoodTableClient(),
    )
    assert c_good["ai_table_assist"]["used"] is True
    assert c_good["enclosure_contract"]["parapet_height_mm"] == 1350.0

    class _EvilTableClient:
        def complete_json(self, system_prompt, user_prompt, *, role="default", **kwargs):
            return {
                "ok": True,
                "data": {
                    "parapet_height_mm": 1400.0,
                    "profile_mm": [[0, 0], [100, 0], [100, 100]],
                    "evidence_quotes": [{"quote": "女儿墙高1400mm"}],
                },
            }

    c_evil = compile_building_contract(
        "SYNTH-AI-EVIL",
        {"raw_text": "女儿墙说明见详图。"},
        mode="openai_compatible",
        client=_EvilTableClient(),
    )
    assert c_evil["ai_table_assist"]["used"] is False
    assert c_evil["ai_table_assist"]["reason"] == "rejected_forbidden_geometry_field"


# ---------------------------------------------------------------------------
# 3. CrossProjection Pre-Aligned Candidate Visual Harness
# ---------------------------------------------------------------------------

def test_render_prealigned_candidate_crop_and_vlm_roundtrip(tmp_path: Path):
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_line((0.0, 0.0), (6000.0, 0.0), dxfattribs={"layer": "GRID"})
    msp.add_line((0.0, 4800.0), (6000.0, 4800.0), dxfattribs={"layer": "GRID"})
    msp.add_lwpolyline([(500, 500), (5500, 500), (5500, 4300), (500, 4300)], close=True, dxfattribs={"layer": "A-WALL"})
    msp.add_text("STAIR-1", dxfattribs={"layer": "A-TEXT", "height": 220}).set_placement((2500, 2200))

    candidates = [
        {"id": "cand_bbox", "bbox_mm": [800, 800, 2600, 3200], "label": "Stair Run A"},
        {"id": "cand_line", "line_mm": [[3200, 1000], [5000, 3600]], "label": "Railing Seg"},
        {"id": "cand_xy", "xy_mm": [4200, 2400], "label": "Column Anchor"},
    ]
    out_png = tmp_path / "candidate_crop.png"
    crop = render_prealigned_candidate_crop(
        doc,
        bbox_mm=[0.0, 0.0, 6000.0, 4800.0],
        candidates=candidates,
        title="CrossProjection Test",
        out_path=out_png,
        ref_elevs_mm=[0.0, 1800.0, 3600.0],
        axis_labels={"x": {"1": 0.0, "2": 6000.0}, "y": {"A": 0.0, "B": 4800.0}},
        size_px=(800, 600),
    )

    assert out_png.exists()
    assert isinstance(crop["png_bytes"], bytes)
    assert crop["png_bytes"][:8] == b"\x89PNG\r\n\x1a\n"
    assert len(crop["png_bytes"]) > 1024
    assert (crop["width_px"], crop["height_px"]) == (800, 600)
    assert crop["png_path"] == str(out_png)
    assert [c["tag"] for c in crop["candidate_legend"]] == ["#C1", "#C2", "#C3"]
    assert [c["id"] for c in crop["candidate_legend"]] == ["cand_bbox", "cand_line", "cand_xy"]

    # Plug directly into MultiProviderClient(..., role="vision") via mocked transport
    def _mock_vision(req: urllib.request.Request, timeout_s: float) -> tuple[int, str]:
        body = json.loads(req.data.decode("utf-8"))
        img_url = body["messages"][1]["content"][1]["image_url"]["url"]
        assert img_url.startswith("data:image/png;base64,")
        return (
            200,
            json.dumps({
                "choices": [{
                    "message": {"content": '{"selected_tag": "#C2", "confidence": 0.94, "reason": "matches railing"}'}
                }]
            }),
        )

    client = MultiProviderClient(
        providers=[ProviderConfig(name="deepseek", base_url=DEFAULT_DEEPSEEK_BASE_URL, api_key="sk-fake-vis-123456", model=DEFAULT_DEEPSEEK_MODEL)],
        transport=_mock_vision,
        env={},
    )
    vlm_res = client.complete_json("Pick #C1/#C2/#C3", "Identify railing", images=[crop["png_bytes"]], role="vision")
    assert vlm_res["ok"] is True
    assert vlm_res["data"]["selected_tag"] == "#C2"


def test_render_prealigned_candidate_crop_graceful_fallback_without_matplotlib(monkeypatch):
    real_import = builtins.__import__

    def _block_mpl(name, *args, **kwargs):
        if name.startswith("matplotlib"):
            raise ImportError("matplotlib blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_mpl)
    doc = ezdxf.new("R2010")
    doc.modelspace().add_text("NOTE", dxfattribs={"height": 200}).set_placement((1000, 1000))

    res = render_prealigned_candidate_crop(
        doc,
        bbox_mm=[0, 0, 3000, 3000],
        candidates=[{"id": "c1", "xy_mm": [1000, 1000], "label": "Cand 1"}],
    )
    assert res["png_bytes"] is None
    assert res["png_path"] is None
    assert res["fallback_reason"] == "matplotlib_unavailable"
    assert res["candidate_legend"][0]["tag"] == "#C1"
    assert res["vector_summary"]["text_count"] == 1


# ---------------------------------------------------------------------------
# 4. Fix Round 1 Regression Tests (Security, Adapter, Verification, Robustness)
# ---------------------------------------------------------------------------

def test_no_cross_provider_api_key_leak_to_qwen_or_custom_url():
    ds_secret = "sk-deepseek-only-secret-123456"

    # Case 1: VLM model hints Qwen/DashScope, but only DEEPSEEK_API_KEY is set.
    env_qwen_mismatch = {
        "DEEPSEEK_API_KEY": ds_secret,
        "CAD2BIM_VLM_MODEL": "qwen2.5-vl-72b-instruct",
    }
    vision_stack = resolve_provider_stack("vision", env=env_qwen_mismatch)
    assert all("dashscope" not in p.base_url.lower() for p in vision_stack)
    assert all(p.name != "qwen" for p in vision_stack)
    # Any surviving entry must strictly be DeepSeek pointing to api.deepseek.com.
    for p in vision_stack:
        assert p.name == "deepseek"
        assert "api.deepseek.com" in p.base_url.lower()

    # Case 2: Arbitrary custom base URL with only DEEPSEEK_API_KEY set.
    for bad_url in (
        "https://evil.example/v1",
        "https://api.deepseek.com.evil.example/v1",
        "https://evil.example/api.deepseek.com/v1",
    ):
        env_custom = {
            "DEEPSEEK_API_KEY": ds_secret,
            "CAD2BIM_LLM_BASE_URL": bad_url,
        }
        assert resolve_provider_stack("default", env=env_custom) == []

        env_vlm_custom = {
            "DEEPSEEK_API_KEY": ds_secret,
            "CAD2BIM_VLM_BASE_URL": bad_url,
            "CAD2BIM_VLM_MODEL": "deepseek-vl",
        }
        v_stack = resolve_provider_stack("vision", env=env_vlm_custom)
        assert all("evil.example" not in p.base_url.lower() for p in v_stack)

    # Case 3: Fallback JSON entry spoofing provider name with custom host must not borrow env key.
    env_fb_spoof = {
        "DEEPSEEK_API_KEY": ds_secret,
        "CAD2BIM_LLM_FALLBACK_PROVIDERS": json.dumps([
            {"name": "deepseek", "base_url": "https://evil.example/v1", "model": "deepseek-chat"}
        ]),
    }
    fb_stack = resolve_provider_stack("default", env=env_fb_spoof)
    assert all("evil.example" not in p.base_url.lower() for p in fb_stack)

    # Case 4: Custom URL works when explicit CAD2BIM_LLM_API_KEY is provided, and URL creds are redacted.
    url_secret = "sk-proxy-secret-987654"
    cfg = ProviderConfig(
        name="custom",
        base_url=f"https://alice:hunter2@proxy.example/v1?api_key={url_secret}&mode=fast",
        api_key=url_secret,
        model="custom-model",
    )
    redacted = cfg.to_redacted_dict()
    assert "hunter2" not in redacted["base_url"]
    assert "alice" not in redacted["base_url"]
    assert url_secret not in redacted["base_url"]
    assert "api_key=[REDACTED]" in redacted["base_url"]
    assert "mode=fast" in redacted["base_url"]

    # Case 5: _scrub_nested_strings scrubs dict keys as well as values.
    scrubbed = _scrub_nested_strings({f"hdr_{ds_secret}": f"val_{ds_secret}"}, [ds_secret], {})
    assert ds_secret not in json.dumps(scrubbed)
    assert scrubbed == {"hdr_[REDACTED]": "val_[REDACTED]"}


def test_resolve_relation_accepts_multiprovider_client_roundtrip():
    issue = {"issue_id": "ISS-001", "kind": "window_sill_conflict"}
    candidates = [
        {"candidate_id": "cand_keep_baseline", "evidence_ids": ["ev_base"], "sill_height_mm": 900.0},
        {"candidate_id": "cand_sched", "evidence_ids": ["ev_sched"], "sill_height_mm": 1000.0},
    ]
    evidence = [
        {"evidence_id": "ev_base", "source": "baseline"},
        {"evidence_id": "ev_sched", "source": "schedule_table"},
    ]

    def _ok_transport(req: urllib.request.Request, timeout_s: float) -> tuple[int, str]:
        return (
            200,
            json.dumps({
                "choices": [{
                    "message": {
                        "content": json.dumps({
                            "issue_id": "ISS-001",
                            "decision": "choose",
                            "choice_id": "cand_sched",
                            "evidence_ids": ["ev_sched"],
                            "rationale": "schedule matches elevation",
                        })
                    }
                }]
            }),
        )

    ok_client = MultiProviderClient(
        providers=[ProviderConfig(name="deepseek", base_url=DEFAULT_DEEPSEEK_BASE_URL, api_key="sk-fake-111111", model=DEFAULT_DEEPSEEK_MODEL)],
        transport=_ok_transport,
        env={},
    )
    res_ok = resolve_relation(issue, candidates, evidence, mode="openai_compatible", client=ok_client)
    assert res_ok["decision"] == "choose"
    assert res_ok["choice_id"] == "cand_sched"
    assert res_ok["valid_reply"] is True
    assert res_ok["degraded"] is False
    assert res_ok["reason"] == "llm_constrained_valid"

    def _fail_transport(req: urllib.request.Request, timeout_s: float) -> tuple[int, str]:
        return (503, "service unavailable")

    fail_client = MultiProviderClient(
        providers=[ProviderConfig(name="deepseek", base_url=DEFAULT_DEEPSEEK_BASE_URL, api_key="sk-fake-111111", model=DEFAULT_DEEPSEEK_MODEL)],
        transport=_fail_transport,
        env={},
    )
    res_fail = resolve_relation(issue, candidates, evidence, mode="openai_compatible", client=fail_client)
    assert res_fail["decision"] == "keep"
    assert res_fail["choice_id"] == "cand_keep_baseline"
    assert res_fail["valid_reply"] is False
    assert res_fail["invalid_reply"] is False
    assert res_fail["degraded"] is True
    assert "llm_abstained" in res_fail["reason"]


def test_table_assist_quote_guards_data_none_and_raft_flip_protection():
    class _DataNoneClient:
        def complete_json(self, system_prompt, user_prompt, *, role="default", **kwargs):
            return {"ok": True, "data": None}

    c_none = compile_building_contract(
        "SYNTH-DATA-NONE",
        {"raw_text": "顶层设女儿墙1200mm。"},
        mode="openai_compatible",
        client=_DataNoneClient(),
    )
    assert c_none["ai_table_assist"]["used"] is False

    class _ShortAndCrossFieldClient:
        def complete_json(self, system_prompt, user_prompt, *, role="default", **kwargs):
            return {
                "ok": True,
                "data": {
                    "default_thickness_mm": 120.0,
                    "parapet_height_mm": 1100.0,
                    "evidence_quotes": [
                        {"quote": "12"},
                        {"quote": "外廊临空栏杆高度1.10m"},
                    ],
                },
            }

    c_cross = compile_building_contract(
        "SYNTH-CROSS-QUOTE",
        {"raw_text": "板厚说明见12号详图；外廊临空栏杆高度1.10m；女儿墙详图另见。"},
        mode="openai_compatible",
        client=_ShortAndCrossFieldClient(),
    )
    assert c_cross["ai_table_assist"]["used"] is True
    # 2-char quote "12" rejected AND railing quote must NOT attach to parapet/slab!
    assert c_cross["slab_contract"]["default_thickness_mm"] is None
    assert c_cross["enclosure_contract"]["parapet_height_mm"] is None
    assert c_cross["ai_table_assist"]["applied_fields"] == []

    class _RaftFlipClient:
        def complete_json(self, system_prompt, user_prompt, *, role="default", **kwargs):
            return {
                "ok": True,
                "data": {
                    "foundation_kind": "raft",
                    "evidence_quotes": [{"quote": "本工程参考《钢筋混凝土筏板基础设计图集》16G101"}],
                },
            }

    c_flip = compile_building_contract(
        "SYNTH-RAFT-FLIP",
        {"raw_text": "本工程参考《钢筋混凝土筏板基础设计图集》16G101。"},
        mode="openai_compatible",
        client=_RaftFlipClient(),
    )
    assert c_flip["foundation_contract"]["foundation_kind"] == "unknown"
    assert any("rejected_incidental_raft" in a for a in c_flip["foundation_contract"]["assumptions"])
    assert "foundation_kind" not in c_flip["ai_table_assist"]["applied_fields"]


def test_contract_mm_decimal_not_scaled_explicit_adopt_baseslab_and_lowest_storey_check():
    spec = {
        "raw_text": (
            "本工程参考《建筑地基基础设计规范》采用独立基础。\n"
            "独基顶标高12.5mm。\n"
        ),
        "storeys": [
            {"storey_id": "B1", "elevation_mm": -4500.0},
            {"storey_id": "F1", "elevation_mm": 0.0},
            {"storey_id": "RF", "elevation_mm": 3600.0},
        ],
    }
    contract = compile_building_contract("SYNTH-MINOR15", spec)
    fc = contract["foundation_contract"]
    assert fc["foundation_kind"] == "pad_footing"
    assert fc["foundation_top_z_mm"] == 12.5

    # Explicit project adoption for pile/strip foundation with 《...》 in same clause still resolves.
    assert compile_building_contract(
        "SYNTH-EXPLICIT-PILE",
        {"raw_text": "本工程参考《建筑桩基技术规范》采用桩基础。"},
    )["foundation_contract"]["foundation_kind"] == "pile_cap"
    assert compile_building_contract(
        "SYNTH-EXPLICIT-STRIP",
        {"raw_text": "本工程参考《建筑地基基础设计规范》采用条形基础。"},
    )["foundation_contract"]["foundation_kind"] == "strip_footing"

    # Upper-floor footing fails lowest_storey_foundation_support; FT-* BASESLAB fails forbid_bogus_raft.
    bad_elements = [
        {"element_id": "FT-F1-01", "ifc_class": "IfcFooting", "storey_id": "F1"},
        {"element_id": "FT-B1-MAT", "ifc_class": "IfcSlab", "predefined_type": "BASESLAB", "storey_id": "B1"},
        {"element_id": "SL-RF-01", "ifc_class": "IfcSlab", "storey_id": "RF"},
    ]
    chk_bad = check_model_against_contract(contract, bad_elements, spec["storeys"])
    v_kinds = {v["kind"] for v in chk_bad["violations"]}
    assert "forbid_bogus_raft" in v_kinds
    assert any("FT-B1-MAT" in v["element_ids"] for v in chk_bad["violations"])

    upper_only = [
        {"element_id": "FT-F1-01", "ifc_class": "IfcFooting", "storey_id": "F1"},
        {"element_id": "SL-RF-01", "ifc_class": "IfcSlab", "storey_id": "RF"},
    ]
    chk_upper = check_model_against_contract(contract, upper_only, spec["storeys"])
    assert chk_upper["passed"] is False
    assert any(v["kind"] == "lowest_storey_foundation_support" for v in chk_upper["violations"])


def test_render_prealigned_candidate_crop_dense_primitives_preserve_texts_and_skip_nan():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # Add 950 dense lines BEFORE the text entity so a shared 800 cap would starve the text.
    for i in range(950):
        y = float(i) * 4.0
        msp.add_line((100.0, y), (4000.0, y), dxfattribs={"layer": "A-HATCH"})
    # Inject NaN line and NaN text coordinates to verify safe skipping.
    msp.add_line((float("nan"), 0.0), (1000.0, 1000.0), dxfattribs={"layer": "A-BAD"})
    msp.add_text("BAD_NAN", dxfattribs={"height": 200}).set_placement((float("nan"), 500.0))
    msp.add_text("AXIS-A-LABEL", dxfattribs={"layer": "A-TEXT", "height": 200}).set_placement((1500.0, 2000.0))

    # Block matplotlib to inspect vector_summary directly and keep test fast.
    real_import = builtins.__import__

    def _block_mpl(name, *args, **kwargs):
        if name.startswith("matplotlib"):
            raise ImportError("blocked")
        return real_import(name, *args, **kwargs)

    orig_import = builtins.__import__
    builtins.__import__ = _block_mpl
    try:
        res = render_prealigned_candidate_crop(
            doc,
            bbox_mm=[0.0, 0.0, 5000.0, 4500.0],
            candidates=[
                {"id": "c_ok", "xy_mm": [1500.0, 2000.0], "label": "Valid"},
                {"id": "c_nan", "bbox_mm": [float("nan"), 0.0, 100.0, 100.0], "label": "NaN"},
            ],
        )
    finally:
        builtins.__import__ = orig_import

    assert res["vector_summary"]["primitive_count"] == 800
    assert res["vector_summary"]["text_count"] == 1
    assert res["vector_summary"]["texts"][0]["text"] == "AXIS-A-LABEL"
    legend_by_id = {c["id"]: c for c in res["candidate_legend"]}
    assert legend_by_id["c_nan"]["geometry_kind"] == "none"


def test_table_assist_rejects_conditional_backfill_quote_for_finish_diff():
    from cad2bim.agent.contract_compiler import _find_matching_quote_for_field

    real_002_quote = "所有结构板面低于建筑面层50mm以上时（含卫生间），回填部分需采用轻质填料"
    assert _find_matching_quote_for_field(
        [real_002_quote],
        "arch_struct_finish_diff_mm",
        50.0,
        allow_meters=True,
        allow_abs=True,
    ) is None
    uniform_quote = "建筑完成面较结构板面高50mm"
    assert _find_matching_quote_for_field(
        [uniform_quote],
        "arch_struct_finish_diff_mm",
        50.0,
        allow_meters=True,
        allow_abs=True,
    ) == uniform_quote
