# -*- coding: utf-8 -*-
"""Task 6 generalization stress tests: sheet-shift, node-shuffle, layer-scrub, and title-rewording."""

from __future__ import annotations

import json
from pathlib import Path

import ezdxf

from cad2bim.agent.disambiguator import MultiProviderClient, ProviderConfig
from cad2bim.agent.read_views import review_view_packet
from cad2bim.agent.sheet_index import build_sheet_index
from cad2bim.agent.vector_cropper import render_view_pair_pngs
from cad2bim.eval.perturbation_bench import perturb_revision_dxf_generalization


def _build_synthetic_revision_dxf(path: Path) -> None:
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # Main F4 floor plan frame at (0..20000, 0..10000)
    msp.add_lwpolyline([(0, 0), (20000, 0), (20000, 10000), (0, 10000)], close=True, dxfattribs={"layer": "A-FRAME"})
    msp.add_text("四层建筑平面图", dxfattribs={"layer": "A-TITLE", "insert": (2000, -500), "height": 300})
    msp.add_lwpolyline(
        [(12850, -100), (14350, -100), (14350, 100), (12850, 100)],
        close=True,
        dxfattribs={"layer": "A-WINDOW"},
    )
    msp.add_text("C1528B", dxfattribs={"layer": "A-WIN-TXT", "insert": (13300, 300), "height": 220})

    # Far-away revision sheet containing two detail slots (F2 slot & F4 slot)
    rx0, ry0 = 120000.0, 40000.0
    msp.add_lwpolyline(
        [(rx0, ry0), (rx0 + 24000, ry0), (rx0 + 24000, ry0 + 14000), (rx0, ry0 + 14000)],
        close=True,
        dxfattribs={"layer": "A-REV-FRAME"},
    )
    msp.add_text(
        "教学楼 建筑门窗-梁节点几何协调修订 R1 2026-11-22",
        dxfattribs={"layer": "A-REV-TITLE", "insert": (rx0 + 500, ry0 + 13000), "height": 260},
    )
    msp.add_text(
        "仅替代二至四层 A轴 3~4轴，五层保留原图。标高以米计，其余尺寸以毫米计。",
        dxfattribs={"layer": "A-REV-NOTE", "insert": (rx0 + 500, ry0 + 12200), "height": 180},
    )

    # Slot 0 (F2 detail)
    s0x, s0y = rx0 + 1000.0, ry0 + 2000.0
    msp.add_lwpolyline([(s0x, s0y), (s0x + 8000, s0y), (s0x + 8000, s0y + 8000), (s0x, s0y + 8000)], close=True, dxfattribs={"layer": "A-DET"})
    msp.add_text("二层 C1519B 节点", dxfattribs={"layer": "A-DET-TXT", "insert": (s0x + 500, s0y + 7200), "height": 200})
    msp.add_text("+3.900", dxfattribs={"layer": "A-DET-TXT", "insert": (s0x + 500, s0y + 1000), "height": 180})

    # Slot 1 (F4 detail with full consistent chain)
    s1x, s1y = rx0 + 12000.0, ry0 + 2000.0
    msp.add_lwpolyline([(s1x, s1y), (s1x + 8000, s1y), (s1x + 8000, s1y + 8000), (s1x, s1y + 8000)], close=True, dxfattribs={"layer": "A-DET"})
    msp.add_text("四层 C1528B 节点", dxfattribs={"layer": "A-DET-TXT", "insert": (s1x + 500, s1y + 7200), "height": 200})
    msp.add_text("+11.700", dxfattribs={"layer": "A-DET-TXT", "insert": (s1x + 500, s1y + 1000), "height": 180})
    msp.add_text("+12.700", dxfattribs={"layer": "A-DET-TXT", "insert": (s1x + 500, s1y + 2000), "height": 180})
    msp.add_text("+15.500", dxfattribs={"layer": "A-DET-TXT", "insert": (s1x + 500, s1y + 5000), "height": 180})
    msp.add_text("+15.550", dxfattribs={"layer": "A-DET-TXT", "insert": (s1x + 500, s1y + 5400), "height": 180})
    msp.add_text("1000", dxfattribs={"layer": "A-DET-DIM", "insert": (s1x + 3000, s1y + 1500), "height": 180})
    msp.add_text("900", dxfattribs={"layer": "A-DET-DIM", "insert": (s1x + 3000, s1y + 5800), "height": 180})
    msp.add_text("净距50", dxfattribs={"layer": "A-DET-TXT", "insert": (s1x + 4500, s1y + 5200), "height": 180})
    msp.add_text("1500x2800", dxfattribs={"layer": "A-DET-TXT", "insert": (s1x + 4500, s1y + 7200), "height": 180})
    doc.saveas(str(path))


def test_perturbed_revision_sheet_survives_shift_shuffle_scrub_reword_and_vision_validates(tmp_path):
    src = tmp_path / "orig.dxf"
    dst = tmp_path / "perturbed.dxf"
    _build_synthetic_revision_dxf(src)

    rx0, ry0 = 120000.0, 40000.0
    slots = [
        (rx0 + 800.0, ry0 + 1800.0, rx0 + 9200.0, ry0 + 10200.0),
        (rx0 + 11800.0, ry0 + 1800.0, rx0 + 20200.0, ry0 + 10200.0),
    ]
    shift = (210000.0, -75000.0)
    info = perturb_revision_dxf_generalization(
        src,
        dst,
        shift_xy_mm=shift,
        shuffle_detail_slots=slots,
        reword_titles=True,
        scrub_layers=True,
        seed=13,
    )
    assert info["slot_permutation"] == [1, 0]
    assert info["reworded_count"] >= 2
    assert info["obfuscated_layer_count"] >= 6

    doc_p = ezdxf.readfile(str(dst))
    # 1. Sheet index still discovers the shifted, scrubbed, reworded revision & parses mixed units + retains_scope!
    idx = build_sheet_index(
        doc_p,
        None,
        known_bboxes=[[shift[0], shift[1], shift[0] + 20000.0, shift[1] + 10000.0]],
    )
    assert len(idx["revisions"]) == 1
    rev = idx["revisions"][0]
    assert rev["outside_known_frames"] is True
    assert set(rev["scope_floors"]) == {"F2", "F3", "F4"}
    assert rev["retains_scope"]["floors"] == ["F5"]
    assert rev["units_declared"] == {"elevation": "m", "dimension": "mm"}

    # 2. Render pair crops on the shifted & slot-swapped F4 detail (moved from Slot 1 -> Slot 0!)
    s0_shifted = [
        slots[0][0] + shift[0],
        slots[0][1] + shift[1],
        slots[0][2] + shift[0],
        slots[0][3] + shift[1],
    ]
    plan_shifted = [
        11000.0 + shift[0],
        -2000.0 + shift[1],
        16500.0 + shift[0],
        2000.0 + shift[1],
    ]
    target_outline = [
        [12850.0 + shift[0], -100.0 + shift[1]],
        [14350.0 + shift[0], -100.0 + shift[1]],
        [14350.0 + shift[0], 100.0 + shift[1]],
        [12850.0 + shift[0], 100.0 + shift[1]],
    ]
    pair = render_view_pair_pngs(
        doc_p,
        plan_bbox_mm=plan_shifted,
        target_outline_mm=target_outline,
        detail_bbox_mm=s0_shifted,
    )
    assert pair["rendered"] is True
    assert len(pair["plan_png"]) > 100 and len(pair["detail_png"]) > 100

    by_txt = {t["text"]: t["handle"] for t in pair["detail_tokens"]}
    plan_mark = next(t for t in pair["plan_tokens"] if t["text"] == "C1528B")
    assert "+11.700" in by_txt and "+15.550" in by_txt and "1000" in by_txt

    # 3. Production mode (expected_ids=None) read_views verifies full numeric chain after perturbation!
    item = {
        "packet_id": "PERTURBED_F4",
        "scope": {"storey_id": "F4", "axis_x_span_mm": [12200.0, 15000.0]},
        "plan": {"mark": plan_mark, "outline_handle": "OUT_F4"},
        "detail_tokens": pair["detail_tokens"],
        "schedule_row": [{"handle": by_txt["1500x2800"], "text": "1500x2800"}],
        "unit_note": {"handle": "U1", "text": "标高单位：m，尺寸单位：mm"},
        "revision_clauses": ["本变更单替换二至四层 A轴 3~4轴，五层维持原设计不变"],
    }
    bindings = {
        "plan_mark": plan_mark["handle"],
        "detail_title": by_txt["四层 C1528B 节点"],
        "schedule_size": by_txt["1500x2800"],
        "finish": by_txt["+11.700"],
        "sill_level": by_txt["+12.700"],
        "head_level": by_txt["+15.500"],
        "beam_soffit": by_txt["+15.550"],
        "sill_dimension": by_txt["1000"],
        "gap_note": by_txt["净距50"],
    }

    def _ok_tx(req, timeout_s):
        return 200, json.dumps({
            "choices": [{"message": {"content": json.dumps({
                "packet_id": "PERTURBED_F4",
                "decision": "link",
                "bindings": bindings,
            })}}]
        })

    client = MultiProviderClient(
        mode="openai_compatible",
        providers=[ProviderConfig(name="local", base_url="https://mock.invalid/v1", model="mock-vlm")],
        transport=_ok_tx,
        env={},
    )
    res = review_view_packet(client, item, plan_png=pair["plan_png"], detail_png=pair["detail_png"])
    assert res["status"] == "shadow_match"
    assert res["committed"] is False
    assert client.telemetry_counters()["vision_calls"] == 1
