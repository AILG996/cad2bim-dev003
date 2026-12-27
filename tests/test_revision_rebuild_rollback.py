# -*- coding: utf-8 -*-
"""Tests for Task 4: scoped revision rebuild, atomic rollback, soft rule override, and batch isolation."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import ezdxf
import pytest

from cad2bim import batch_v01
from cad2bim.agent import apply_revision_packet_trial
from cad2bim.elements.opening_detector import (
    detect_openings_in_view,
    infer_opening_dims,
    resolve_opening_dimensions,
)

PILOT_NODES_PATH = Path(
    r"C:\Users\lenovo\Documents\ChatGPT\deep seek\reports\dev003_ai_20261226\pilot\nodes.json"
)


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _make_coupled_fixture() -> tuple[list[dict], list[dict]]:
    storeys = [
        {"storey_id": "F4", "elevation_mm": 11700.0, "height_mm": 3900.0, "z_top_mm": 15600.0},
        {"storey_id": "F5", "elevation_mm": 15600.0, "height_mm": 3900.0, "z_top_mm": 19500.0},
    ]
    win_void = _rect(12850.0, -100.0, 14350.0, 100.0)
    win_body = _rect(12850.0, -30.0, 14350.0, 30.0)
    other_void = _rect(22850.0, -100.0, 24350.0, 100.0)
    elements = [
        {
            "element_id": "W-F4-HOST",
            "category": "wall",
            "ifc_class": "IfcWall",
            "storey_id": "F4",
            "unit": "mm",
            "geometry_type": "vertical_extrusion",
            "profile_mm": _rect(12200.0, -100.0, 12850.0, 100.0),
            "thickness_mm": 200.0,
            "z_bottom_mm": 11700.0,
            "z_top_mm": 15600.0,
            "provenance": {"file": "architecture.dxf", "view_id": "F4", "handles": ["WALL_SRC_1"]},
        },
        {
            "element_id": "W-F4-SL-01",
            "category": "wall",
            "ifc_class": "IfcWall",
            "storey_id": "F4",
            "unit": "mm",
            "geometry_type": "vertical_extrusion",
            "profile_mm": copy.deepcopy(win_void),
            "thickness_mm": 200.0,
            "z_bottom_mm": 11700.0,
            "z_top_mm": 12200.0,
            "host_id": "W-F4-HOST",
            "provenance": {
                "file": "architecture.dxf",
                "view_id": "F4",
                "handles": ["WALL_SRC_1", "WIN_H1"],
                "source_detail": "opening_infill_wall",
            },
        },
        {
            "element_id": "W-F4-LN-01",
            "category": "wall",
            "ifc_class": "IfcWall",
            "storey_id": "F4",
            "unit": "mm",
            "geometry_type": "vertical_extrusion",
            "profile_mm": copy.deepcopy(win_void),
            "thickness_mm": 200.0,
            "z_bottom_mm": 15000.0,
            "z_top_mm": 15600.0,
            "host_id": "W-F4-HOST",
            "provenance": {
                "file": "architecture.dxf",
                "view_id": "F4",
                "handles": ["WALL_SRC_1", "WIN_H1"],
                "source_detail": "opening_infill_wall",
            },
        },
        {
            "element_id": "W-F4-OTHER-LN",
            "category": "wall",
            "ifc_class": "IfcWall",
            "storey_id": "F4",
            "unit": "mm",
            "geometry_type": "vertical_extrusion",
            "profile_mm": copy.deepcopy(other_void),
            "thickness_mm": 200.0,
            "z_bottom_mm": 15000.0,
            "z_top_mm": 15600.0,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": "F4",
                "handles": ["OTHER_H"],
                "source_detail": "opening_infill_wall",
            },
        },
        {
            "element_id": "DW-F4-01",
            "category": "window",
            "ifc_class": "IfcWindow",
            "storey_id": "F4",
            "unit": "mm",
            "code": "C1528B",
            "width_mm": 1500.0,
            "height_mm": 2800.0,
            "sill_mm": 500.0,
            "thickness_mm": 60.0,
            "host_thickness_mm": 200.0,
            "host_id": "W-F4-HOST",
            "center_mm": [13600.0, 0.0],
            "profile_mm": copy.deepcopy(win_body),
            "void_profile_mm": copy.deepcopy(win_void),
            "z_bottom_mm": 12200.0,
            "z_top_mm": 15000.0,
            "fallback_reasons": ["opening_sill_default_900"],
            "provenance": {
                "file": "architecture.dxf",
                "view_id": "F4",
                "handles": ["WIN_H1"],
                "field_evidence": {
                    "sill_height_mm": {
                        "value": 500.0,
                        "source": "code_full_height_rule",
                        "tier": "T2",
                        "status": "inferred",
                        "handles": [],
                    }
                },
            },
        },
        {
            "element_id": "DW-F5-01",
            "category": "window",
            "ifc_class": "IfcWindow",
            "storey_id": "F5",
            "unit": "mm",
            "code": "C1528B",
            "width_mm": 1500.0,
            "height_mm": 2800.0,
            "sill_mm": 1800.0,
            "thickness_mm": 60.0,
            "host_thickness_mm": 200.0,
            "host_id": "W-F5-HOST",
            "center_mm": [13600.0, 0.0],
            "profile_mm": copy.deepcopy(win_body),
            "void_profile_mm": copy.deepcopy(win_void),
            "z_bottom_mm": 17400.0,
            "z_top_mm": 20200.0,
            "provenance": {"file": "architecture.dxf", "view_id": "F5", "handles": ["WIN_F5_H1"]},
        },
        {
            "element_id": "B-F5-01",
            "category": "beam",
            "ifc_class": "IfcBeam",
            "storey_id": "F5",
            "z_bottom_mm": 15750.0,
            "z_top_mm": 16450.0,
            "height_mm": 700.0,
            "section_h_mm": 700.0,
            "profile_mm": _rect(12200.0, -150.0, 15000.0, 150.0),
            "provenance": {"file": "structure.dxf", "view_id": "F5", "handles": ["BEAM_H1"]},
        },
        {
            "element_id": "B-F5-OTHER",
            "category": "beam",
            "ifc_class": "IfcBeam",
            "storey_id": "F5",
            "z_bottom_mm": 15750.0,
            "z_top_mm": 16450.0,
            "height_mm": 700.0,
            "section_h_mm": 700.0,
            "profile_mm": _rect(15000.0, -150.0, 20000.0, 150.0),
            "provenance": {"file": "structure.dxf", "view_id": "F5", "handles": ["BEAM_H2"]},
        },
    ]
    return elements, storeys


def _by_id(elements: list[dict]) -> dict[str, dict]:
    return {el["element_id"]: el for el in elements}


def test_coupled_revision_trial_updates_only_scoped_window_and_beam_segment():
    elements, storeys = _make_coupled_fixture()
    original_snapshot = copy.deepcopy(elements)
    binding = {
        "revision_id": "R1",
        "target_element_id": "DW-F4-01",
        "sill_mm": 1000.0,
        "z_bottom_mm": 12700.0,
        "z_top_mm": 15500.0,
        "beam_id": "B-F5-01",
        "beam_soffit_mm": 15550.0,
        "gap_mm": 50.0,
        "tolerance_mm": 1.0,
        "evidence_ids": ["ED7C", "EE7B", "EE7D"],
    }

    ok, reason, trial, info = apply_revision_packet_trial(elements, binding, storeys)
    assert ok is True, reason
    assert reason is None
    assert elements == original_snapshot, "Caller elements must never be mutated"

    m = _by_id(trial)
    assert m["DW-F4-01"]["z_bottom_mm"] == pytest.approx(12700.0)
    assert m["DW-F4-01"]["z_top_mm"] == pytest.approx(15500.0)
    assert m["DW-F4-01"]["sill_mm"] == pytest.approx(1000.0)
    assert m["DW-F4-01"]["height_mm"] == pytest.approx(2800.0)
    sill_fe = m["DW-F4-01"]["provenance"]["field_evidence"]["sill_height_mm"]
    assert sill_fe["source"] == "revision_detail"
    assert sill_fe["tier"] == "T1"
    assert sill_fe["status"] == "verified"
    assert sill_fe["revision_id"] == "R1"
    assert sill_fe["evidence_ids"] == ["ED7C", "EE7B", "EE7D"]
    assert "opening_sill_default_900" not in m["DW-F4-01"]["fallback_reasons"]

    assert m["B-F5-01"]["z_bottom_mm"] == pytest.approx(15550.0)
    assert m["B-F5-01"]["height_mm"] == pytest.approx(900.0)
    assert m["B-F5-01"]["section_h_mm"] == pytest.approx(900.0)
    assert m["B-F5-01"]["provenance"]["revision_soffit_override"]["source_ref"] == "R1"

    assert m["B-F5-OTHER"]["z_bottom_mm"] == pytest.approx(15750.0)
    assert m["B-F5-OTHER"]["height_mm"] == pytest.approx(700.0)
    assert m["DW-F5-01"]["z_bottom_mm"] == pytest.approx(17400.0)

    assert m["W-F4-SL-01"]["z_top_mm"] == pytest.approx(12700.0)
    assert m["W-F4-LN-01"]["z_bottom_mm"] == pytest.approx(15500.0)
    assert m["W-F4-OTHER-LN"]["z_bottom_mm"] == pytest.approx(15000.0)

    assert info["updated_sill_wall_ids"] == ["W-F4-SL-01"]
    assert info["updated_lintel_wall_ids"] == ["W-F4-LN-01"]
    assert info["beam_updated"] is True
    assert info["host_relink_status"] in {"verified", "held", "relink", "preserve_touching", "not_checked"}


def test_coupled_revision_trial_rolls_back_on_beam_clash():
    elements, storeys = _make_coupled_fixture()
    original_snapshot = copy.deepcopy(elements)
    binding = {
        "revision_id": "R1",
        "target_element_id": "DW-F4-01",
        "sill_mm": 1000.0,
        "z_bottom_mm": 12700.0,
        "z_top_mm": 15500.0,
        "beam_id": "B-F5-01",
        "beam_soffit_mm": 15400.0,
        "tolerance_mm": 1.0,
    }

    ok, reason, returned, info = apply_revision_packet_trial(elements, binding, storeys)
    assert ok is False
    assert reason == "beam_window_clash"
    assert elements == original_snapshot
    assert returned == original_snapshot
    assert info["gap_mm"] == pytest.approx(-100.0)


def test_coupled_revision_trial_rolls_back_on_gap_mismatch_and_inverted_lintel():
    elements, storeys = _make_coupled_fixture()
    original_snapshot = copy.deepcopy(elements)

    # Gap mismatch: 15700 - 15500 = 200 != 50
    ok_gap, reason_gap, ret_gap, _ = apply_revision_packet_trial(
        elements,
        {
            "revision_id": "R1",
            "target_element_id": "DW-F4-01",
            "sill_mm": 1000.0,
            "z_bottom_mm": 12700.0,
            "z_top_mm": 15500.0,
            "beam_id": "B-F5-01",
            "beam_soffit_mm": 15700.0,
            "gap_mm": 50.0,
            "tolerance_mm": 1.0,
        },
        storeys,
    )
    assert ok_gap is False
    assert reason_gap == "beam_window_gap_mismatch"
    assert elements == original_snapshot
    assert ret_gap == original_snapshot

    # Inverted lintel: lintel top is 15400 <= new opening top 15500
    lintel_elems = copy.deepcopy(elements)
    for el in lintel_elems:
        if el["element_id"] == "W-F4-LN-01":
            el["z_top_mm"] = 15400.0
    lintel_snapshot = copy.deepcopy(lintel_elems)
    ok_ln, reason_ln, ret_ln, _ = apply_revision_packet_trial(
        lintel_elems,
        {
            "revision_id": "R1",
            "target_element_id": "DW-F4-01",
            "sill_mm": 1000.0,
            "z_bottom_mm": 12700.0,
            "z_top_mm": 15500.0,
            "beam_id": "B-F5-01",
            "beam_soffit_mm": 15550.0,
            "gap_mm": 50.0,
        },
        storeys,
    )
    assert ok_ln is False
    assert reason_ln == "lintel_collapsed"
    assert lintel_elems == lintel_snapshot
    assert ret_ln == lintel_snapshot


def test_002_r1_isolated_nodes_fixture_1mm_tolerance():
    if not PILOT_NODES_PATH.is_file():
        pytest.skip(f"Pilot fixture not found: {PILOT_NODES_PATH}")

    data = json.loads(PILOT_NODES_PATH.read_text(encoding="utf-8"))
    items = data.get("items") or []
    assert len(items) == 3

    elements: list[dict] = []
    storeys: list[dict] = [
        {"storey_id": "F2", "elevation_mm": 3900.0, "height_mm": 3900.0, "z_top_mm": 7800.0},
        {"storey_id": "F3", "elevation_mm": 7800.0, "height_mm": 3900.0, "z_top_mm": 11700.0},
        {"storey_id": "F4", "elevation_mm": 11700.0, "height_mm": 3900.0, "z_top_mm": 15600.0},
        {"storey_id": "F5", "elevation_mm": 15600.0, "height_mm": 3900.0, "z_top_mm": 19500.0},
    ]

    expected_beams: dict[str, float] = {}
    expected_windows: dict[str, dict] = {}
    sibling_beam_ids: list[str] = []

    for it in items:
        plan = it["plan"]
        cur = it["current"]
        prop = it["proposed"]
        scope = it["scope"]
        sid = scope[0]
        win_id = plan["element_id"]
        beam_id = cur["beam_id"]
        (wx0, _wy0, wz0), (wx1, _wy1, wz1) = cur["window_box_mm"]
        win_void = _rect(wx0, -100.0, wx1, 100.0)
        win_body = _rect(wx0, -30.0, wx1, 30.0)
        elements.append({
            "element_id": win_id,
            "category": "window",
            "ifc_class": "IfcWindow",
            "storey_id": sid,
            "unit": "mm",
            "code": plan["mark"]["text"],
            "width_mm": wx1 - wx0,
            "height_mm": wz1 - wz0,
            "sill_mm": cur["sill_mm"],
            "thickness_mm": 60.0,
            "host_thickness_mm": 200.0,
            "host_id": plan["host_after_split"],
            "center_mm": list(plan["center_world_mm"]),
            "profile_mm": win_body,
            "void_profile_mm": win_void,
            "z_bottom_mm": wz0,
            "z_top_mm": wz1,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": sid,
                "handles": [plan["outline_handle"], plan["mark"]["handle"]],
            },
        })
        elements.append({
            "element_id": beam_id,
            "category": "beam",
            "ifc_class": "IfcBeam",
            "storey_id": f"F{int(sid[1:]) + 1}",
            "z_bottom_mm": cur["beam_bottom_mm"],
            "z_top_mm": cur["beam_top_mm"],
            "height_mm": cur["beam_top_mm"] - cur["beam_bottom_mm"],
            "provenance": {"file": "structure.dxf", "view_id": f"F{int(sid[1:]) + 1}", "handles": []},
        })
        sib_id = f"{beam_id}-SIBLING"
        sibling_beam_ids.append(sib_id)
        elements.append({
            "element_id": sib_id,
            "category": "beam",
            "ifc_class": "IfcBeam",
            "storey_id": f"F{int(sid[1:]) + 1}",
            "z_bottom_mm": cur["beam_bottom_mm"],
            "z_top_mm": cur["beam_top_mm"],
            "height_mm": cur["beam_top_mm"] - cur["beam_bottom_mm"],
            "provenance": {"file": "structure.dxf", "view_id": f"F{int(sid[1:]) + 1}", "handles": []},
        })
        expected_windows[win_id] = prop
        expected_beams[beam_id] = float(prop["beam_bottom_mm"])

    # Untouched F5 same-model window
    elements.append({
        "element_id": "DW-F5-UNTOUCHED",
        "category": "window",
        "ifc_class": "IfcWindow",
        "storey_id": "F5",
        "unit": "mm",
        "code": "C1528B",
        "width_mm": 1500.0,
        "height_mm": 2800.0,
        "sill_mm": 1800.0,
        "z_bottom_mm": 17400.0,
        "z_top_mm": 20200.0,
        "profile_mm": _rect(12850.0, -30.0, 14350.0, 30.0),
        "void_profile_mm": _rect(12850.0, -100.0, 14350.0, 100.0),
        "provenance": {"file": "architecture.dxf", "view_id": "F5", "handles": ["UNTOUCHED_F5"]},
    })

    orig_siblings = {el["element_id"]: el["z_bottom_mm"] for el in elements if el["element_id"] in sibling_beam_ids}
    cur_elements = elements
    for it in items:
        prop = it["proposed"]
        binding = {
            "revision_id": it["packet_id"],
            "target_element_id": it["plan"]["element_id"],
            "sill_mm": prop["sill_mm"],
            "z_bottom_mm": prop["z_bottom_mm"],
            "z_top_mm": prop["z_top_mm"],
            "beam_id": it["current"]["beam_id"],
            "beam_soffit_mm": prop["beam_bottom_mm"],
            "gap_mm": prop["clearance_mm"],
            "tolerance_mm": 1.0,
            "evidence_ids": [tok["handle"] for tok in it.get("arch_evidence") or []],
        }
        ok, reason, cur_elements, _ = apply_revision_packet_trial(cur_elements, binding, storeys)
        assert ok is True, f"{it['packet_id']}: {reason}"

    final_map = _by_id(cur_elements)
    for win_id, prop in expected_windows.items():
        w = final_map[win_id]
        assert abs(w["z_bottom_mm"] - prop["z_bottom_mm"]) <= 1.0
        assert abs(w["z_top_mm"] - prop["z_top_mm"]) <= 1.0
        assert abs(w["sill_mm"] - prop["sill_mm"]) <= 1.0

    for beam_id, exp_soffit in expected_beams.items():
        assert abs(final_map[beam_id]["z_bottom_mm"] - exp_soffit) <= 1.0
    assert sorted(final_map[bid]["z_bottom_mm"] for bid in expected_beams) == [6850.0, 10750.0, 15550.0]

    for sib_id, orig_zb in orig_siblings.items():
        assert final_map[sib_id]["z_bottom_mm"] == pytest.approx(orig_zb)
    assert final_map["DW-F5-UNTOUCHED"]["z_bottom_mm"] == pytest.approx(17400.0)


def test_opening_detector_revision_override_beats_full_height_rule():
    # Without override, >= 2400 mm uses soft T2/inferred code_full_height_rule
    base = infer_opening_dims("C1528B", {}, "window", 1500.0, 3900.0)
    assert base["sill_source"] == "code_full_height_rule"
    assert base["sill_tier"] == "T2"
    assert base["sill_status"] == "inferred"
    assert base["sill_mm"] == pytest.approx(0.0)
    assert base["sill_rule_overridable"] is True

    overrides = {
        "F4:C1528B": {
            "revision_id": "R1",
            "storey_id": "F4",
            "code": "C1528B",
            "axis_bbox_xy_mm": [12200.0, -500.0, 15000.0, 500.0],
            "sill_mm": 1000.0,
            "z_bottom_mm": 12700.0,
            "z_top_mm": 15500.0,
            "evidence_ids": ["EE7B", "EE7C"],
        }
    }

    overridden = resolve_opening_dimensions(
        "C1528B",
        {},
        "window",
        1500.0,
        3900.0,
        storey_id="F4",
        z_bottom_mm=11700.0,
        center_mm=[13600.0, 0.0],
        revision_overrides=overrides,
    )
    assert overridden["sill_source"] == "revision_override"
    assert overridden["sill_tier"] == "T1"
    assert overridden["sill_status"] == "verified"
    assert overridden["sill_mm"] == pytest.approx(1000.0)
    assert overridden["z_bottom_mm"] == pytest.approx(12700.0)
    assert overridden["z_top_mm"] == pytest.approx(15500.0)

    # Outside bbox or wrong storey must NOT be overridden
    out_bbox = resolve_opening_dimensions(
        "C1528B", {}, "window", 1500.0, 3900.0,
        storey_id="F4", z_bottom_mm=11700.0, center_mm=[25000.0, 0.0], revision_overrides=overrides,
    )
    assert out_bbox["sill_source"] == "code_full_height_rule"
    assert out_bbox["sill_tier"] == "T2"

    wrong_floor = resolve_opening_dimensions(
        "C1528B", {}, "window", 1500.0, 3900.0,
        storey_id="F5", z_bottom_mm=15600.0, center_mm=[13600.0, 0.0], revision_overrides=overrides,
    )
    assert wrong_floor["sill_source"] == "code_full_height_rule"
    assert wrong_floor["sill_tier"] == "T2"

    # End-to-end detect_openings_in_view with revision_overrides
    doc = ezdxf.new("R2010")
    blk = doc.blocks.new("WIN_BLOCK")
    blk.add_line((-0.5, -0.5), (0.5, 0.5))
    msp = doc.modelspace()
    msp.add_blockref(
        "WIN_BLOCK",
        (13600.0, 0.0),
        dxfattribs={"layer": "WINDOW", "xscale": 1500.0, "yscale": 200.0},
    )
    msp.add_text("C1528B", dxfattribs={"layer": "WINDOW_TEXT", "height": 250.0, "insert": (13600.0, 300.0)})
    view = {"view_id": "F4", "storey_name": "4F", "bbox_mm": [0.0, -5000.0, 30000.0, 5000.0]}
    frame = {"transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}
    walls = [
        {
            "element_id": "W-F4-001",
            "centerline_mm": [[10000.0, 0.0], [20000.0, 0.0]],
            "thickness_mm": 200.0,
            "profile_mm": _rect(10000.0, -100.0, 20000.0, 100.0),
            "provenance": {"handles": ["WH1"]},
        }
    ]
    dw, _ = detect_openings_in_view(
        doc, view, frame, walls, 11700.0, 15600.0, schedule={}, revision_overrides=overrides
    )
    assert len(dw) == 1
    win = dw[0]
    assert win["sill_mm"] == pytest.approx(1000.0)
    assert win["z_bottom_mm"] == pytest.approx(12700.0)
    assert win["z_top_mm"] == pytest.approx(15500.0)
    sill_fe = win["provenance"]["field_evidence"]["sill_height_mm"]
    assert sill_fe["source"] == "revision_override"
    assert sill_fe["tier"] == "T1"
    assert sill_fe["status"] == "verified"
    assert sill_fe["revision_id"] == "R1"
    assert sill_fe["evidence_ids"] == ["EE7B", "EE7C"]


def test_batch_v01_isolates_single_case_failure(tmp_path, monkeypatch):
    secret = "sk-testsecret9876543210"
    monkeypatch.setenv("DEEPSEEK_API_KEY", secret)

    pack_dir = tmp_path / "pack"
    out_root = tmp_path / "out"
    for cid in ("001", "002"):
        cdir = pack_dir / cid
        (cdir / "input").mkdir(parents=True)
        (cdir / "input" / "architecture.dxf").write_text("", encoding="utf-8")
        (cdir / "input" / "structure.dxf").write_text("", encoding="utf-8")
        (cdir / "instruction.md").write_text("# test\n", encoding="utf-8")

    def _fake_pipeline(cdir, odir, **kwargs):
        if Path(cdir).name == "001":
            raise RuntimeError(f"boom with token {secret}")
        return {
            "run_id": kwargs.get("run_id"),
            "generated_at": "2026-12-26T00:00:00+08:00",
            "ifc_mtime": "2026-12-26T00:00:00+08:00",
            "elapsed_seconds": 0.1,
            "views_detected": 1,
            "storeys": [{"storey_id": "F1", "elevation_mm": 0.0}],
            "verify_readback": {
                "valid_element_count": 5,
                "failed_element_count": 0,
                "total_watertight_volume_m3": 1.2,
            },
            "ifc_path": str(Path(odir) / "002.ifc"),
        }

    monkeypatch.setattr(batch_v01, "run_pipeline_v01", _fake_pipeline)
    summary = batch_v01.run_batch_v01(pack_dir, out_root, workers=1, timestamped=False)

    assert summary["total_cases"] == 2
    assert summary["ok_cases"] == 1
    assert summary["failed_cases"] == 1
    by_cid = {r["case_id"]: r for r in summary["cases"]}
    assert by_cid["001"]["status"] == "failed"
    assert secret not in by_cid["001"]["error"]
    assert secret not in by_cid["001"]["traceback"]
    assert by_cid["002"]["status"] == "ok"

    raw_batch = (out_root / batch_v01.BATCH_SUMMARY_FILENAME).read_text(encoding="utf-8")
    assert secret not in raw_batch


def test_real_apply_openings_to_walls_feeds_revision_packet_trial():
    from cad2bim.elements.opening_detector import apply_openings_to_walls

    # Case A: continuous wall split by opening (-SL / -LN)
    host_wall = {
        "element_id": "W-F4-CONT",
        "category": "wall",
        "ifc_class": "IfcWall",
        "storey_id": "F4",
        "storey_name": "4F",
        "geometry_type": "vertical_extrusion",
        "centerline_mm": [[10000.0, 0.0], [18000.0, 0.0]],
        "profile_mm": _rect(10000.0, -100.0, 18000.0, 100.0),
        "thickness_mm": 200.0,
        "length_mm": 8000.0,
        "z_bottom_mm": 11700.0,
        "z_top_mm": 15600.0,
        "provenance": {"file": "architecture.dxf", "view_id": "F4", "handles": ["WH_CONT"]},
    }
    win_split = {
        "element_id": "WN-F4-001",
        "category": "window",
        "ifc_class": "IfcWindow",
        "storey_id": "F4",
        "storey_name": "4F",
        "code": "C1528B",
        "width_mm": 1500.0,
        "height_mm": 2800.0,
        "sill_mm": 500.0,
        "angle_rad": 0.0,
        "thickness_mm": 60.0,
        "host_thickness_mm": 200.0,
        "host_id": "W-F4-CONT",
        "center_mm": [13600.0, 0.0],
        "profile_mm": _rect(12850.0, -30.0, 14350.0, 30.0),
        "void_profile_mm": _rect(12850.0, -100.0, 14350.0, 100.0),
        "z_bottom_mm": 12200.0,
        "z_top_mm": 15000.0,
        "provenance": {"file": "architecture.dxf", "view_id": "F4", "handles": ["OP_H1"]},
    }
    # Case B: disconnected opening (no intersecting wall)
    win_disc = {
        "element_id": "WN-F4-002",
        "category": "window",
        "ifc_class": "IfcWindow",
        "storey_id": "F4",
        "storey_name": "4F",
        "code": "C1528B",
        "width_mm": 1500.0,
        "height_mm": 2800.0,
        "sill_mm": 500.0,
        "angle_rad": 0.0,
        "thickness_mm": 60.0,
        "host_thickness_mm": 200.0,
        "host_id": "W-F4-MISSING",
        "center_mm": [23600.0, 0.0],
        "profile_mm": _rect(22850.0, -30.0, 24350.0, 30.0),
        "void_profile_mm": _rect(22850.0, -100.0, 24350.0, 100.0),
        "z_bottom_mm": 12200.0,
        "z_top_mm": 15000.0,
        "provenance": {"file": "architecture.dxf", "view_id": "F4", "handles": ["OP_H2"]},
    }

    walls_after = apply_openings_to_walls([host_wall], [win_split, win_disc], 11700.0, 15600.0)
    sl_split = next(w for w in walls_after if w["element_id"].startswith("W-F4-CONT-SL"))
    ln_split = next(w for w in walls_after if w["element_id"].startswith("W-F4-CONT-LN"))
    assert sl_split["host_id"] is None
    assert ln_split["host_id"] is None
    assert sl_split["provenance"]["source_detail"] == "opening_infill_wall"
    assert sl_split["provenance"]["sub_role"] == "sill"
    assert sl_split["provenance"]["opening_id"] == "WN-F4-001"
    assert sl_split["provenance"]["parent_wall_id"] == "W-F4-CONT"
    assert ln_split["provenance"]["sub_role"] == "lintel"
    assert ln_split["provenance"]["opening_id"] == "WN-F4-001"
    assert ln_split["provenance"]["parent_wall_id"] == "W-F4-CONT"

    sl_disc = next(w for w in walls_after if w["element_id"].startswith("W-F4-SL-"))
    ln_disc = next(w for w in walls_after if w["element_id"].startswith("W-F4-LN-"))
    assert sl_disc["host_id"] is None
    assert ln_disc["host_id"] is None
    assert sl_disc["provenance"]["source_detail"] == "opening_infill_wall"
    assert sl_disc["provenance"]["sub_role"] == "sill"
    assert sl_disc["provenance"]["opening_id"] == "WN-F4-002"
    assert sl_disc["provenance"]["parent_wall_id"] == "W-F4-MISSING"
    assert ln_disc["provenance"]["sub_role"] == "lintel"
    assert ln_disc["provenance"]["opening_id"] == "WN-F4-002"
    assert ln_disc["provenance"]["parent_wall_id"] == "W-F4-MISSING"

    storeys = [{"storey_id": "F4", "elevation_mm": 11700.0, "height_mm": 3900.0, "z_top_mm": 15600.0}]
    beam = {
        "element_id": "B-F5-01",
        "category": "beam",
        "ifc_class": "IfcBeam",
        "storey_id": "F5",
        "z_bottom_mm": 15750.0,
        "z_top_mm": 16450.0,
        "height_mm": 700.0,
    }
    elements = walls_after + [win_split, win_disc, beam]
    ok, reason, trial, info = apply_revision_packet_trial(
        elements,
        {
            "revision_id": "R1",
            "target_element_id": "WN-F4-001",
            "sill_mm": 1000.0,
            "z_bottom_mm": 12700.0,
            "z_top_mm": 15500.0,
            "beam_id": "B-F5-01",
            "beam_soffit_mm": 15550.0,
            "gap_mm": 50.0,
        },
        storeys,
    )
    assert ok is True, reason
    m = _by_id(trial)
    assert info["updated_sill_wall_ids"] == [sl_split["element_id"]]
    assert info["updated_lintel_wall_ids"] == [ln_split["element_id"]]
    assert m[sl_split["element_id"]]["z_top_mm"] == pytest.approx(12700.0)
    assert m[ln_split["element_id"]]["z_bottom_mm"] == pytest.approx(15500.0)
    # Disconnected opening infill walls remain untouched
    assert m[sl_disc["element_id"]]["z_top_mm"] == pytest.approx(12200.0)
    assert m[ln_disc["element_id"]]["z_bottom_mm"] == pytest.approx(15000.0)

    # Also update disconnected opening directly via opening_id match
    ok2, reason2, trial2, info2 = apply_revision_packet_trial(
        elements,
        {
            "revision_id": "R2",
            "target_element_id": "WN-F4-002",
            "z_bottom_mm": 12600.0,
            "z_top_mm": 15400.0,
        },
        storeys,
    )
    assert ok2 is True, reason2
    m2 = _by_id(trial2)
    assert info2["updated_sill_wall_ids"] == [sl_disc["element_id"]]
    assert info2["updated_lintel_wall_ids"] == [ln_disc["element_id"]]
    assert m2["WN-F4-002"]["sill_mm"] == pytest.approx(900.0)
    assert m2[sl_disc["element_id"]]["z_top_mm"] == pytest.approx(12600.0)
    assert m2[ln_disc["element_id"]]["z_bottom_mm"] == pytest.approx(15400.0)


def test_revision_trial_host_relink_clash_and_error_rollback(monkeypatch):
    import cad2bim.geo.host_relink as host_relink

    elements, storeys = _make_coupled_fixture()
    snap = copy.deepcopy(elements)
    binding = {
        "revision_id": "R1",
        "target_element_id": "DW-F4-01",
        "sill_mm": 1000.0,
        "z_bottom_mm": 12700.0,
        "z_top_mm": 15500.0,
    }

    # Non-empty clash_ids MUST roll back
    monkeypatch.setattr(
        host_relink,
        "restore_hosts",
        lambda trial, confirm=None, preview=False: (
            trial,
            [{"element_id": "DW-F4-01", "status": "clash", "clash_ids": ["COL-1"]}],
        ),
    )
    ok, reason, returned, info = apply_revision_packet_trial(elements, binding, storeys)
    assert ok is False
    assert reason == "host_relink_clash"
    assert returned == snap
    assert elements == snap
    assert info["host_relink_trace"]["clash_ids"] == ["COL-1"]

    # status=="held" with raw_dxf=="unchecked" and empty clash_ids MUST be allowed
    monkeypatch.setattr(
        host_relink,
        "restore_hosts",
        lambda trial, confirm=None, preview=False: (
            trial,
            [{"element_id": "DW-F4-01", "status": "held", "raw_dxf": "unchecked", "clash_ids": []}],
        ),
    )
    ok_held, reason_held, _, info_held = apply_revision_packet_trial(elements, binding, storeys)
    assert ok_held is True, reason_held
    assert info_held["host_relink_status"] == "held"

    # ValueError from restore_hosts MUST roll back
    def _boom(*args, **kwargs):
        raise ValueError("corrupt wall index")

    monkeypatch.setattr(host_relink, "restore_hosts", _boom)
    ok_err, reason_err, ret_err, _ = apply_revision_packet_trial(elements, binding, storeys)
    assert ok_err is False
    assert reason_err == "host_relink_error:ValueError"
    assert ret_err == snap


def test_revision_trial_missing_sill_synthesis_rollback_and_sill_consistency():
    storeys = [{"storey_id": "F4", "elevation_mm": 11700.0, "height_mm": 3900.0, "z_top_mm": 15600.0}]
    base_win = {
        "element_id": "DW-F4-FULL",
        "category": "window",
        "ifc_class": "IfcWindow",
        "storey_id": "F4",
        "storey_name": "4F",
        "width_mm": 1500.0,
        "height_mm": 2800.0,
        "sill_mm": 0.0,
        "thickness_mm": 60.0,
        "host_thickness_mm": 200.0,
        "host_id": "W-F4-HOST",
        "center_mm": [13600.0, 0.0],
        "profile_mm": _rect(12850.0, -30.0, 14350.0, 30.0),
        "void_profile_mm": _rect(12850.0, -100.0, 14350.0, 100.0),
        "z_bottom_mm": 11700.0,
        "z_top_mm": 14500.0,
        "provenance": {"file": "architecture.dxf", "view_id": "F4", "handles": ["WH_FULL"]},
    }

    # With void_profile_mm present -> synthesizes missing sill and lintel infill walls
    ok, reason, trial, info = apply_revision_packet_trial(
        [base_win],
        {
            "revision_id": "R1",
            "target_element_id": "DW-F4-FULL",
            "z_bottom_mm": 12700.0,
            "z_top_mm": 15400.0,
        },
        storeys,
    )
    assert ok is True, reason
    m = _by_id(trial)
    assert m["DW-F4-FULL"]["sill_mm"] == pytest.approx(1000.0)
    assert len(info["updated_sill_wall_ids"]) == 1
    assert len(info["updated_lintel_wall_ids"]) == 1
    sill_w = m[info["updated_sill_wall_ids"][0]]
    lintel_w = m[info["updated_lintel_wall_ids"][0]]
    assert sill_w["provenance"]["source_detail"] == "opening_infill_wall"
    assert sill_w["provenance"]["sub_role"] == "sill"
    assert sill_w["provenance"]["opening_id"] == "DW-F4-FULL"
    assert sill_w["z_bottom_mm"] == pytest.approx(11700.0)
    assert sill_w["z_top_mm"] == pytest.approx(12700.0)
    assert lintel_w["provenance"]["sub_role"] == "lintel"
    assert lintel_w["z_bottom_mm"] == pytest.approx(15400.0)
    assert lintel_w["z_top_mm"] == pytest.approx(15600.0)

    # Without void_profile_mm -> rolls back cleanly with missing_sill_wall
    win_no_void = copy.deepcopy(base_win)
    win_no_void.pop("void_profile_mm")
    ok_nv, reason_nv, ret_nv, _ = apply_revision_packet_trial(
        [win_no_void],
        {
            "revision_id": "R1",
            "target_element_id": "DW-F4-FULL",
            "sill_mm": 1000.0,
            "z_bottom_mm": 12700.0,
            "z_top_mm": 15500.0,
        },
        storeys,
    )
    assert ok_nv is False
    assert reason_nv == "missing_sill_wall"
    assert ret_nv == [win_no_void]

    # Contradictory sill_mm vs z_bottom_mm - storey_z -> rollback
    ok_bad, reason_bad, _, _ = apply_revision_packet_trial(
        [base_win],
        {
            "revision_id": "R1",
            "target_element_id": "DW-F4-FULL",
            "sill_mm": 800.0,
            "z_bottom_mm": 12700.0,
            "z_top_mm": 15500.0,
        },
        storeys,
    )
    assert ok_bad is False
    assert reason_bad == "inconsistent_sill_and_z_bottom"


def test_opening_detector_override_validation_clamp_door_and_evidence():
    # 1. Inverted pair (ov_zt <= ov_zb) MUST NOT fall through to ov_zb
    inv = infer_opening_dims(
        "C1528B", {}, "window", 1500.0, 3900.0,
        storey_id="F4", z_bottom_mm=11700.0,
        revision_overrides={"F4:C1528B": {"storey_id": "F4", "code": "C1528B", "z_bottom_mm": 13000.0, "z_top_mm": 12500.0}},
    )
    assert inv["sill_source"] == "code_full_height_rule"
    assert not inv.get("revision_override_applied")

    # 2. Contradictory ov_sill vs ov_zb - base_z (> 2 mm)
    contra = infer_opening_dims(
        "C1528B", {}, "window", 1500.0, 3900.0,
        storey_id="F4", z_bottom_mm=11700.0,
        revision_overrides={"F4:C1528B": {"storey_id": "F4", "code": "C1528B", "sill_mm": 900.0, "z_bottom_mm": 12700.0}},
    )
    assert contra["sill_source"] == "code_full_height_rule"
    assert not contra.get("revision_override_applied")

    # 3. Negative sill_mm
    neg = infer_opening_dims(
        "C1528B", {}, "window", 1500.0, 3900.0,
        storey_id="F4", z_bottom_mm=11700.0,
        revision_overrides={"F4:C1528B": {"storey_id": "F4", "code": "C1528B", "sill_mm": -100.0}},
    )
    assert neg["sill_source"] == "code_full_height_rule"
    assert not neg.get("revision_override_applied")

    # 4. Upper-slab clamp when ov_zt is NOT explicitly supplied
    clamped = infer_opening_dims(
        "C1528B", {}, "window", 1500.0, 3900.0,
        storey_id="F4", z_bottom_mm=11700.0,
        revision_overrides={"F4:C1528B": {"storey_id": "F4", "code": "C1528B", "sill_mm": 1800.0, "height_mm": 2800.0}},
    )
    assert clamped["revision_override_applied"] is True
    assert clamped["sill_mm"] + clamped["height_mm"] <= 3900.0 + 1e-6
    assert clamped["sill_mm"] == pytest.approx(1100.0)
    assert clamped["height_mm"] == pytest.approx(2800.0)

    # 5. Door with non-zero sill_mm MUST be rejected
    door_rej = infer_opening_dims(
        "M0921", {}, "door", 900.0, 3900.0,
        storey_id="F4", z_bottom_mm=11700.0,
        revision_overrides={"F4:M0921": {"storey_id": "F4", "code": "M0921", "sill_mm": 500.0}},
    )
    assert door_rej["sill_source"] == "door_ground_zero"
    assert door_rej["sill_mm"] == pytest.approx(0.0)
    assert not door_rej.get("revision_override_applied")

    # 6. width_mm / height_mm carry revision_id and evidence_ids in field_evidence
    doc = ezdxf.new("R2010")
    blk = doc.blocks.new("WIN_B2")
    blk.add_line((-0.5, -0.5), (0.5, 0.5))
    msp = doc.modelspace()
    msp.add_blockref("WIN_B2", (13600.0, 0.0), dxfattribs={"layer": "WINDOW", "xscale": 1500.0, "yscale": 200.0})
    msp.add_text("C1528B", dxfattribs={"layer": "WINDOW_TEXT", "height": 250.0, "insert": (13600.0, 300.0)})
    view = {"view_id": "F4", "storey_name": "4F", "bbox_mm": [0.0, -5000.0, 30000.0, 5000.0]}
    frame = {"transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}
    walls = [{
        "element_id": "W-F4-001",
        "centerline_mm": [[10000.0, 0.0], [20000.0, 0.0]],
        "thickness_mm": 200.0,
        "profile_mm": _rect(10000.0, -100.0, 20000.0, 100.0),
        "provenance": {"handles": ["WH1"]},
    }]
    dw, _ = detect_openings_in_view(
        doc, view, frame, walls, 11700.0, 15600.0, schedule={},
        revision_overrides={
            "F4:C1528B": {
                "revision_id": "R9",
                "storey_id": "F4",
                "code": "C1528B",
                "width_mm": 1600.0,
                "height_mm": 2600.0,
                "sill_mm": 900.0,
                "evidence_ids": ["EV1", "EV2"],
            }
        },
    )
    assert len(dw) == 1
    fe = dw[0]["provenance"]["field_evidence"]
    assert fe["width_mm"]["revision_id"] == "R9"
    assert fe["width_mm"]["evidence_ids"] == ["EV1", "EV2"]
    assert fe["height_mm"]["revision_id"] == "R9"
    assert fe["height_mm"]["evidence_ids"] == ["EV1", "EV2"]


def test_beam_scoped_soffit_override_guards():
    from cad2bim.elements.beam_detector import apply_scoped_beam_soffit_override

    mesh_beam = {
        "element_id": "B-MESH",
        "category": "beam",
        "geometry_type": "triangulated_mesh",
        "z_bottom_mm": 15750.0,
        "z_top_mm": 16450.0,
    }
    ok, err = apply_scoped_beam_soffit_override([mesh_beam], beam_id="B-MESH", beam_soffit_mm=15550.0)
    assert ok is False
    assert err == "unsupported_triangulated_mesh"

    dup_beams = [
        {"element_id": "B-DUP", "category": "beam", "z_bottom_mm": 15750.0, "z_top_mm": 16450.0},
        {"element_id": "B-DUP", "category": "beam", "z_bottom_mm": 15750.0, "z_top_mm": 16450.0},
    ]
    ok_dup, err_dup = apply_scoped_beam_soffit_override(dup_beams, beam_id="B-DUP", beam_soffit_mm=15550.0)
    assert ok_dup is False
    assert err_dup == "duplicate_beam_id:B-DUP"

    ok_oor, err_oor = apply_scoped_beam_soffit_override(
        [{"element_id": "B-1", "category": "beam", "z_bottom_mm": 15750.0, "z_top_mm": 16450.0}],
        beam_id="B-1",
        beam_soffit_mm=16400.0,  # height = 50 < 150
    )
    assert ok_oor is False
    assert "beam_height_out_of_range" in str(err_oor)


def test_ledger_malformed_axis_bbox_fails_closed():
    from cad2bim.agent.ledger import RelationLedger

    elements = [{
        "element_id": "WN-F4-001",
        "category": "window",
        "ifc_class": "IfcWindow",
        "storey_id": "F4",
        "code": "C1528B",
        "sill_mm": 900.0,
        "center_mm": [13600.0, 0.0],
        "profile_mm": _rect(12850.0, -100.0, 14350.0, 100.0),
        "provenance": {"handles": ["H1"]},
    }]
    for bad_bbox in (
        [0.0, 0.0, 100.0],
        [0.0, 0.0, float("nan"), 100.0],
        [100.0, 0.0, 100.0, 200.0],
        [200.0, 0.0, 100.0, 200.0],
        [0.0, 200.0, 100.0, 100.0],
    ):
        ledger = RelationLedger()
        issues = ledger.enqueue_field_evidence_issues(
            elements,
            revision_scopes=[{
                "revision_id": "R1",
                "scope_floors": ["F4"],
                "target_codes": ["C1528B"],
                "axis_bbox_xy_mm": bad_bbox,
            }],
        )
        assert [it for it in issues if it.get("code") == "REVISION_SCOPE_REVIEW"] == [], bad_bbox


def test_read_views_unit_scales_and_pipeline_unit_note_format():
    from cad2bim.agent.read_views import _extract_unit_scales
    from cad2bim.pipeline_v01 import _build_schedule_row_tokens, _format_unit_note_text

    assert _extract_unit_scales({"elevation": "m", "dimension": "mm"}) == (1000.0, 1.0)
    assert _extract_unit_scales({"handle": "U1", "text": json.dumps({"elevation": "m", "dimension": "mm"})}) == (1000.0, 1.0)
    zh_note = _format_unit_note_text({"elevation": "m", "dimension": "mm"})
    assert zh_note == "标高以米计，其余尺寸以毫米计"
    assert _extract_unit_scales({"handle": "U1", "text": zh_note}) == (1000.0, 1.0)

    sched_toks = _build_schedule_row_tokens(
        {"code": "C1528B", "provenance": {}},
        {"C1528B": {"code": "C1528B", "width_mm": 1500.0, "height_mm": 2800.0, "sill_mm": 1000.0}},
    )
    assert len(sched_toks) == 1
    assert sched_toks[0]["handle"] == "SCHED-C1528B"
    assert "1500x2800mm" in sched_toks[0]["text"]


def test_shadow_reviews_policy_off_and_doc_struct_and_revision_routing(monkeypatch, tmp_path):
    import cad2bim.pipeline_v01 as p01
    from cad2bim.agent import _scrub_secrets, run_relation_ledger_loop

    # 1. Secret scrubbing covers DEEPSEEK_API_KEY
    secret = "sk-deepseek-xyz987654"
    monkeypatch.setenv("DEEPSEEK_API_KEY", secret)
    assert secret not in _scrub_secrets({"msg": f"key={secret}"})["msg"]

    # 2. _write_jsonl writes atomically with no leftover temp files
    jl_path = tmp_path / "audit.jsonl"
    p01._write_jsonl(jl_path, [{"msg": f"leak={secret}"}])
    assert secret not in jl_path.read_text(encoding="utf-8")
    assert [p.name for p in tmp_path.iterdir()] == ["audit.jsonl"]

    # 3. ai_commit_policy="off" performs 0 calls; structure.dxf selects doc_struct; revision_id=None works
    seen_docs: list[object] = []
    seen_packets: list[dict] = []
    doc_arch = object()
    doc_struct = object()

    class _FakeClient:
        def __init__(self):
            self.call_history = []
            self.last_meta = {}

        def complete_json(self, *args, **kwargs):
            raise AssertionError("Should not be called when policy=off or mocked review")

    def _fake_render(doc, **kwargs):
        seen_docs.append(doc)
        return {
            "rendered": True,
            "plan_png": b"\x89PNG\r\n\x1a\nplan",
            "detail_png": b"\x89PNG\r\n\x1a\ndetail",
            "plan_tokens": [],
            "detail_tokens": [],
        }

    def _fake_review(client, packet, **kwargs):
        seen_packets.append(packet)
        return {"packet_id": packet["packet_id"], "committed": False, "status": "requery"}

    monkeypatch.setattr(p01, "render_view_pair_pngs", _fake_render)
    monkeypatch.setattr(p01, "review_view_packet", _fake_review)

    sheet_index = {
        "revisions": [
            {
                "view_id": "S_REV_1",
                "revision_id": None,
                "source_file": "structure.dxf",
                "scope_floors": ["F4"],
                "bbox_mm": [0.0, 0.0, 1000.0, 1000.0],
                "units_declared": {"elevation": "m", "dimension": "mm"},
            },
            {
                "view_id": "A_REV_2",
                "revision_id": "R1",
                "source_file": "architecture.dxf",
                "scope_floors": ["F4"],
                "bbox_mm": [0.0, 0.0, 1000.0, 1000.0],
            },
            {
                "view_id": "A_REV_3",
                "revision_id": "R1",
                "source_file": "architecture.dxf",
                "scope_floors": ["F5"],
                "bbox_mm": [0.0, 0.0, 1000.0, 1000.0],
            },
        ]
    }
    conflicts = [
        {"code": "REVISION_SCOPE_REVIEW", "element_ids": ["DW-F4-01"], "details": {"revision_id": None}},
        {"code": "REVISION_SCOPE_REVIEW", "element_ids": ["DW-F4-01"], "details": {"revision_id": "R1"}},
    ]
    elements = [{
        "element_id": "DW-F4-01",
        "category": "window",
        "ifc_class": "IfcWindow",
        "storey_id": "F4",
        "code": "C1528B",
        "sill_mm": 500.0,
        "z_bottom_mm": 12200.0,
        "z_top_mm": 15000.0,
        "profile_mm": _rect(12850.0, -30.0, 14350.0, 30.0),
        "void_profile_mm": _rect(12850.0, -100.0, 14350.0, 100.0),
        "provenance": {"handles": ["WH1"]},
    }]
    frames = {"F4": {"transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}}

    # Off policy -> 0 calls
    assert p01._run_dual_view_shadow_reviews(
        _FakeClient(), doc_arch, sheet_index, conflicts, elements, [], frames,
        ai_mode="openai_compatible", ai_commit_policy="off", doc_struct=doc_struct,
    ) == []
    assert seen_docs == []

    # Shadow policy -> uses doc_struct for structure.dxf detail and handles None + duplicate revision_id
    revs = p01._run_dual_view_shadow_reviews(
        _FakeClient(), doc_arch, sheet_index, conflicts, elements, [], frames,
        ai_mode="openai_compatible", ai_commit_policy="shadow", doc_struct=doc_struct,
        opening_schedule={"C1528B": {"code": "C1528B", "width_mm": 1500.0, "height_mm": 2800.0}},
        max_reviews=1,
    )
    assert len(revs) == 1
    assert doc_struct in seen_docs
    assert seen_packets[0]["unit_note"]["text"] == "标高以米计，其余尺寸以毫米计"
    assert seen_packets[0]["schedule_row"][0]["handle"] == "SCHED-C1528B"

    # 4. _prepare_revision_scopes_for_ledger resolves axis_bbox_xy_mm + target_codes
    frames_ax = {
        "F1": {
            "global_x_axes_mm": {"3": 12200.0, "4": 15000.0},
            "global_y_axes_mm": {"A": 0.0, "B": 6000.0},
        }
    }
    prepared = p01._prepare_revision_scopes_for_ledger(
        [{
            "revision_id": "R1",
            "scope_floors": ["F4"],
            "title": "F4 A轴 3-4轴 C1528B 窗台修订",
            "axis_span": {"letter_axes": ["A"], "number_range": ["3", "4"]},
        }],
        frames_ax,
    )
    assert prepared[0]["axis_bbox_xy_mm"] == [12200.0, -500.0, 15000.0, 500.0]
    assert prepared[0]["target_codes"] == ["C1528B"]

    # 5. run_relation_ledger_loop preserves REVISION_SCOPE_REVIEW and never invokes _trial_apply_opening_sill_group
    _, ledger_rep, _ = run_relation_ledger_loop(
        {"revision_scopes": prepared},
        elements,
        [{"storey_id": "F4", "elevation_mm": 11700.0, "height_mm": 3900.0, "z_top_mm": 15600.0}],
        mode="offline_deterministic",
        ai_commit_policy="commit",
    )
    rev_decisions = [d for d in ledger_rep["decisions_log"] if d.get("code") == "REVISION_SCOPE_REVIEW"]
    assert len(rev_decisions) == 1
    assert rev_decisions[0]["commit_status"] == "requires_beam_coupled_trial"
    assert ledger_rep["ai_stats"]["accepted_commits"] == 0
