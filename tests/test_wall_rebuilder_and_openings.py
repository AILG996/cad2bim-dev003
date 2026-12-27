# -*- coding: utf-8 -*-
"""
Unit and IFC-readback tests for Iso-Geometric Whole-Wall & Multi-Opening Consolidation
(`wall_rebuilder.py`), dual-mode IFC opening export (`builder.py`), and `codex_bridge.py`
perpendicular-door / T-junction merge fixes.

All synthetic fixtures are case-ID free and test both positive consolidations and hard
counterexample guardrails.
"""

from __future__ import annotations

import math
from pathlib import Path

import ifcopenshell
import pytest
from shapely.geometry import Polygon

from cad2bim.adapters.codex_bridge import (
    audit_batch_with_p08,
    merge_collinear_wall_runs_via_codex,
    normalize_provenance_for_p08,
)
from cad2bim.elements.wall_rebuilder import (
    consolidate_walls_with_openings,
    validate_wall_partition_v1_response,
)
from cad2bim.ifc_engine.builder import export_elements_to_ifc
from cad2bim.ifc_engine.verifier import verify_ifc_independent


def _rect_poly(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _make_wall(
    eid: str,
    x0: float,
    x1: float,
    y_center: float,
    thick: float,
    zb: float,
    zt: float,
    *,
    handles: list[str],
    storey_id: str = "F1",
    vertical: bool = False,
    source_detail: str = "computed_double_line",
    sub_role: str | None = None,
    opening_id: str | None = None,
    logical_wall_id: str | None = None,
    predefined_type: str | None = None,
    material: str | None = None,
) -> dict:
    ht = 0.5 * thick
    if vertical:
        prof = _rect_poly(y_center - ht, x0, y_center + ht, x1)
        cl = [[y_center, x0], [y_center, x1]]
    else:
        prof = _rect_poly(x0, y_center - ht, x1, y_center + ht)
        cl = [[x0, y_center], [x1, y_center]]
    prov = {
        "file": "architecture.dxf",
        "view_id": storey_id,
        "handles": list(handles),
        "insert_path": [],
        "layers": ["WALL"],
        "source_type": "computed" if source_detail == "opening_infill_wall" else "explicit_drawing",
        "source_detail": source_detail,
        "logical_wall_id": logical_wall_id or f"{storey_id}:{eid}",
    }
    if sub_role:
        prov["sub_role"] = sub_role
    if opening_id:
        prov["opening_id"] = opening_id
    return {
        "element_id": eid,
        "category": "wall",
        "ifc_class": "IfcWall",
        "predefined_type": predefined_type,
        "material": material,
        "storey_id": storey_id,
        "storey_name": storey_id,
        "unit": "mm",
        "geometry_type": "vertical_extrusion",
        "profile_mm": prof,
        "centerline_mm": cl,
        "thickness_mm": thick,
        "length_mm": round(abs(x1 - x0), 2),
        "z_bottom_mm": zb,
        "z_top_mm": zt,
        "host_id": None,
        "parent_id": None,
        "provenance": prov,
        "confidence": 0.8,
        "warnings": [],
    }


def _make_opening(
    eid: str,
    cat: str,
    x0: float,
    x1: float,
    y_center: float,
    wall_thick: float,
    zb: float,
    zt: float,
    host_id: str,
    *,
    handles: list[str],
    code: str = "C1",
    storey_id: str = "F1",
    vertical: bool = False,
    fallback_reasons: list[str] | None = None,
) -> dict:
    ht = 0.5 * wall_thick
    if vertical:
        prof = _rect_poly(y_center - ht, x0, y_center + ht, x1)
        center = [y_center, 0.5 * (x0 + x1)]
        ang = math.pi * 0.5
    else:
        prof = _rect_poly(x0, y_center - ht, x1, y_center + ht)
        center = [0.5 * (x0 + x1), y_center]
        ang = 0.0
    ifc_cls = {"door": "IfcDoor", "window": "IfcWindow", "curtain_wall": "IfcCurtainWall"}[cat]
    return {
        "element_id": eid,
        "category": cat,
        "ifc_class": ifc_cls,
        "predefined_type": None,
        "storey_id": storey_id,
        "storey_name": storey_id,
        "unit": "mm",
        "geometry_type": "vertical_extrusion",
        "profile_mm": prof,
        "void_profile_mm": prof,
        "center_mm": center,
        "angle_rad": ang,
        "width_mm": round(abs(x1 - x0), 2),
        "height_mm": round(zt - zb, 2),
        "thickness_mm": 60.0,
        "host_thickness_mm": wall_thick,
        "z_bottom_mm": zb,
        "z_top_mm": zt,
        "host_id": host_id,
        "parent_id": None,
        "provenance": {
            "file": "architecture.dxf",
            "view_id": storey_id,
            "handles": list(handles),
            "insert_path": [],
            "code": code,
            "source_type": "explicit_drawing",
            "source_detail": "insert_block",
            "fallback_reasons": list(fallback_reasons or []),
        },
        "fallback_reasons": list(fallback_reasons or []),
        "confidence": 0.8,
        "warnings": [],
    }


def _make_column(eid: str, cx: float, cy: float, size: float, zb: float, zt: float, storey_id: str = "F1") -> dict:
    hs = 0.5 * size
    return {
        "element_id": eid,
        "category": "column",
        "ifc_class": "IfcColumn",
        "predefined_type": None,
        "storey_id": storey_id,
        "storey_name": storey_id,
        "unit": "mm",
        "geometry_type": "vertical_extrusion",
        "profile_mm": _rect_poly(cx - hs, cy - hs, cx + hs, cy + hs),
        "width_mm": size,
        "thickness_mm": size,
        "height_mm": zt - zb,
        "z_bottom_mm": zb,
        "z_top_mm": zt,
        "host_id": None,
        "parent_id": None,
        "provenance": {
            "file": "structure.dxf",
            "view_id": storey_id,
            "handles": [f"H-{eid}"],
            "insert_path": [],
            "source_type": "explicit_drawing",
            "source_detail": "column_contour",
        },
        "confidence": 0.9,
        "warnings": [],
    }


@pytest.mark.parametrize("mode", ["elevation_extrusion", "ifc_native_void"])
def test_double_window_shared_pier_consolidates_iso_geometrically(tmp_path: Path, mode: str):
    """Equivalent synthetic double-window wall (1100 | 2400W | 1800 | 2400W | 800, H=4200, T=200)."""
    elems = [
        _make_wall("W-L", 0, 1100, 100, 200, 0, 4200, handles=["H1", "H2"]),
        _make_wall("W-M", 3500, 5300, 100, 200, 0, 4200, handles=["H3", "H4"]),
        _make_wall("W-R", 7700, 8500, 100, 200, 0, 4200, handles=["H5", "H6"]),
        _make_wall("W-S1", 1100, 3500, 100, 200, 0, 900, handles=["H1", "H2", "HW1"], source_detail="opening_infill_wall", sub_role="sill", opening_id="WIN-1"),
        _make_wall("W-L1", 1100, 3500, 100, 200, 2700, 4200, handles=["H1", "H2", "HW1"], source_detail="opening_infill_wall", sub_role="lintel", opening_id="WIN-1"),
        _make_wall("W-S2", 5300, 7700, 100, 200, 0, 900, handles=["H3", "H4", "HW2"], source_detail="opening_infill_wall", sub_role="sill", opening_id="WIN-2"),
        _make_wall("W-L2", 5300, 7700, 100, 200, 2700, 4200, handles=["H3", "H4", "HW2"], source_detail="opening_infill_wall", sub_role="lintel", opening_id="WIN-2"),
        _make_opening("WIN-1", "window", 1100, 3500, 100, 200, 900, 2700, "W-L", handles=["HW1"], code="C2418"),
        _make_opening("WIN-2", "window", 5300, 7700, 100, 200, 900, 2700, "W-M", handles=["HW2"], code="C2418"),
    ]
    updated, audit, edges = consolidate_walls_with_openings(elems)
    walls = [e for e in updated if e["category"] == "wall"]
    wins = [e for e in updated if e["category"] == "window"]

    assert len(walls) == 1
    assert audit["walls_before"] == 7 and audit["walls_after"] == 1
    assert audit["max_elevation_sym_diff_mm2"] == 0.0
    w = walls[0]
    assert w["element_id"] == "W-L"
    assert abs(w["length_mm"] - 8500.0) <= 0.1
    assert len(w["wall_openings"]) == 2
    # Both windows migrated to the single consolidated wall
    assert all(win["host_id"] == "W-L" for win in wins)
    assert abs(w["provenance"]["net_volume_m3"] - 5.412) <= 1e-6
    assert set(w["provenance"]["handles"]) == {"H1", "H2", "H3", "H4", "H5", "H6", "HW1", "HW2"}
    assert len(edges) == 1

    # Verify P08 compliance and IFC4 independent readback (exact volume & 100% watertight)
    storeys = [{"storey_id": "F1", "storey_name": "F1", "elevation_mm": 0.0}]
    normalize_provenance_for_p08(updated)
    p08 = audit_batch_with_p08(updated, storeys)
    assert p08["rejected_count"] == 0
    assert p08["missing_handle_count"] == 0

    ifc_path = tmp_path / f"double_win_{mode}.ifc"
    exp = export_elements_to_ifc(updated, storeys, ifc_path, wall_opening_mode=mode)
    ver = verify_ifc_independent(ifc_path, expected_count=len(updated))
    assert ver["failed_element_count"] == 0
    assert ver["count_matches_expected"] is True

    # Independently verify wall volume == 5.412 m3 (exact 1800 mm middle pier preserved)
    model = ifcopenshell.open(str(ifc_path))
    if mode == "ifc_native_void":
        assert exp["opening_void_count"] == 2
        assert exp["opening_fill_count"] == 2
        assert len(model.by_type("IfcRelVoidsElement")) == 2
        assert len(model.by_type("IfcRelFillsElement")) == 2
    else:
        assert len(model.by_type("IfcRelVoidsElement")) == 0

    wall_sample = next(s for s in ver["sample_elements"] if s["class"] == "IfcWall")
    assert wall_sample["watertight"] is True
    assert abs(wall_sample["volume_m3"] - 5.412) <= 1e-4


@pytest.mark.parametrize("mode", ["elevation_extrusion", "ifc_native_void"])
def test_single_window_preserves_300mm_pier_and_raft_extension(tmp_path: Path, mode: str):
    """Equivalent synthetic single-window wall (300 | 1200W | 600, z=-800..3900, T=240 -> 1.9368 m³)."""
    elems = [
        _make_wall("W-PIER-L", 0, 300, 120, 240, -800, 3900, handles=["E1", "E2"]),
        _make_wall("W-PIER-R", 1500, 2100, 120, 240, -800, 3900, handles=["E3", "E4"]),
        _make_wall("W-SILL", 300, 1500, 120, 240, -800, 1200, handles=["E1", "E2", "EW"], source_detail="opening_infill_wall", sub_role="sill", opening_id="WIN-1"),
        _make_wall("W-LINT", 300, 1500, 120, 240, 2700, 3900, handles=["E1", "E2", "EW"], source_detail="opening_infill_wall", sub_role="lintel", opening_id="WIN-1"),
        _make_opening("WIN-1", "window", 300, 1500, 120, 240, 1200, 2700, "W-PIER-L", handles=["EW"], code="C1215"),
    ]
    updated, audit, _ = consolidate_walls_with_openings(elems)
    walls = [e for e in updated if e["category"] == "wall"]
    assert len(walls) == 1
    assert audit["max_elevation_sym_diff_mm2"] == 0.0
    assert abs(walls[0]["provenance"]["net_volume_m3"] - 1.9368) <= 1e-6

    storeys = [{"storey_id": "F1", "storey_name": "F1", "elevation_mm": 0.0}]
    ifc_path = tmp_path / f"single_win_{mode}.ifc"
    export_elements_to_ifc(updated, storeys, ifc_path, wall_opening_mode=mode)
    ver = verify_ifc_independent(ifc_path, expected_count=len(updated))
    assert ver["failed_element_count"] == 0
    wall_sample = next(s for s in ver["sample_elements"] if s["class"] == "IfcWall")
    assert wall_sample["watertight"] is True
    assert abs(wall_sample["volume_m3"] - 1.9368) <= 1e-4


@pytest.mark.parametrize("mode", ["elevation_extrusion", "ifc_native_void"])
def test_door_flush_bottom_and_staggered_windows_and_wall_connections(tmp_path: Path, mode: str):
    """Door flush with wall bottom + corner L-wall emits watertight body + IfcRelConnectsPathElements."""
    elems = [
        _make_wall("W-DL", 0, 1500, 100, 200, 0, 3600, handles=["D1", "D2"]),
        _make_wall("W-DR", 2500, 5000, 100, 200, 0, 3600, handles=["D3", "D4"]),
        _make_wall("W-DLN", 1500, 2500, 100, 200, 2100, 3600, handles=["D1", "D2", "HD"], source_detail="opening_infill_wall", sub_role="lintel", opening_id="DOOR-1"),
        _make_opening("DOOR-1", "door", 1500, 2500, 100, 200, 0, 2100, "W-DL", handles=["HD"], code="M1021"),
        # Corner perpendicular wall touching at x=5000
        _make_wall("W-CORNER", 200, 3200, 4900, 200, 0, 3600, handles=["C1", "C2"], vertical=True),
    ]
    updated, audit, _ = consolidate_walls_with_openings(elems)
    walls = [e for e in updated if e["category"] == "wall"]
    assert len(walls) == 2
    assert audit["wall_connection_count"] == 1
    assert audit["wall_connection_types"] == {"corner": 1}

    storeys = [{"storey_id": "F1", "storey_name": "F1", "elevation_mm": 0.0}]
    ifc_path = tmp_path / f"door_corner_{mode}.ifc"
    exp = export_elements_to_ifc(
        updated, storeys, ifc_path,
        wall_opening_mode=mode,
        wall_connections=audit["wall_connections"],
    )
    assert exp["wall_connection_count"] == 1
    ver = verify_ifc_independent(ifc_path, expected_count=len(updated))
    assert ver["failed_element_count"] == 0

    model = ifcopenshell.open(str(ifc_path))
    assert len(model.by_type("IfcRelConnectsPathElements")) == 1
    door_wall = next(s for s in ver["sample_elements"] if s["name"] == "W-DL")
    assert door_wall["watertight"] is True
    # (5.0 * 3.6 - 1.0 * 2.1) * 0.2 = 3.18 m3
    assert abs(door_wall["volume_m3"] - 3.18) <= 1e-4


def test_counterexamples_reject_curtain_wall_transverse_abut_shear_boundary_and_column():
    """All hard counterexamples MUST refuse consolidation and keep baseline parts intact."""
    # 1. Suspected curtain wall code MQ4 + transverse partition wall hitting its interior
    elems_mq = [
        _make_wall("W-A", 0, 600, 100, 200, 0, 3900, handles=["A1", "A2"]),
        _make_wall("W-B", 7800, 8400, 100, 200, 0, 3900, handles=["B1", "B2"]),
        _make_wall("W-SL", 600, 7800, 100, 200, 0, 900, handles=["A1", "MQH"], source_detail="opening_infill_wall", sub_role="sill", opening_id="OP-MQ"),
        _make_wall("W-LN", 600, 7800, 100, 200, 2700, 3900, handles=["A1", "MQH"], source_detail="opening_infill_wall", sub_role="lintel", opening_id="OP-MQ"),
        _make_opening("OP-MQ", "window", 600, 7800, 100, 200, 900, 2700, "W-A", handles=["MQH"], code="MQ4", fallback_reasons=["opening_dim_fallback", "opening_sill_default_900"]),
        _make_wall("W-PART", 200, 1700, 4200, 200, 0, 3900, handles=["P1", "P2"], vertical=True),
    ]
    upd_mq, aud_mq, _ = consolidate_walls_with_openings(elems_mq)
    assert aud_mq["walls_after"] == aud_mq["walls_before"]
    assert aud_mq["rejected_opening_count"] == 1

    # 2. Ordinary window code C2418 WITHOUT MQ prefix, STILL rejected if transverse wall hits middle!
    elems_trans = [
        _make_wall("W-A", 0, 1000, 100, 200, 0, 3900, handles=["A1", "A2"]),
        _make_wall("W-B", 3400, 4400, 100, 200, 0, 3900, handles=["B1", "B2"]),
        _make_wall("W-SL", 1000, 3400, 100, 200, 0, 900, handles=["A1", "WH"], source_detail="opening_infill_wall", sub_role="sill", opening_id="OP-W"),
        _make_wall("W-LN", 1000, 3400, 100, 200, 2700, 3900, handles=["A1", "WH"], source_detail="opening_infill_wall", sub_role="lintel", opening_id="OP-W"),
        _make_opening("OP-W", "window", 1000, 3400, 100, 200, 900, 2700, "W-A", handles=["WH"], code="C2418"),
        _make_wall("W-HIT-MID", 200, 2200, 2200, 200, 0, 3900, handles=["P1", "P2"], vertical=True),
    ]
    _, aud_tr, _ = consolidate_walls_with_openings(elems_trans)
    assert aud_tr["walls_after"] == aud_tr["walls_before"]
    assert "transverse_wall_abutting_opening" in aud_tr["rejected_opening_reasons"]

    # 3. Structural concrete shear wall vs masonry infill wall MUST NOT merge even when touching
    elems_shear = [
        _make_wall("W-SHEAR", 0, 3000, 100, 200, 0, 3600, handles=["S1", "S2"], predefined_type="SHEAR", material="concrete", source_detail="struct_shear_wall"),
        _make_wall("W-MASON", 3000, 6000, 100, 200, 0, 3600, handles=["M1", "M2"], predefined_type=None, material=None, source_detail="computed_double_line"),
    ]
    upd_sh, aud_sh, _ = consolidate_walls_with_openings(elems_shear)
    assert len([e for e in upd_sh if e["category"] == "wall"]) == 2
    assert aud_sh["walls_reduced"] == 0

    # 4. Thickness change (200 mm vs 240 mm) MUST NOT merge
    elems_thk = [
        _make_wall("W-200", 0, 3000, 100, 200, 0, 3600, handles=["T1", "T2"]),
        _make_wall("W-240", 3000, 6000, 100, 240, 0, 3600, handles=["T3", "T4"]),
    ]
    _, aud_thk, _ = consolidate_walls_with_openings(elems_thk)
    assert aud_thk["walls_reduced"] == 0

    # 5. Structural column intruding opening interior MUST reject bridge
    elems_col = [
        _make_wall("W-L", 0, 1000, 100, 200, 0, 3600, handles=["C1", "C2"]),
        _make_wall("W-R", 3400, 4400, 100, 200, 0, 3600, handles=["C3", "C4"]),
        _make_wall("W-SL", 1000, 3400, 100, 200, 0, 900, handles=["C1", "WC"], source_detail="opening_infill_wall", sub_role="sill", opening_id="OP-C"),
        _make_wall("W-LN", 1000, 3400, 100, 200, 2700, 3600, handles=["C1", "WC"], source_detail="opening_infill_wall", sub_role="lintel", opening_id="OP-C"),
        _make_opening("OP-C", "window", 1000, 3400, 100, 200, 900, 2700, "W-L", handles=["WC"], code="C2418"),
        _make_column("COL-MID", 2200, 100, 400, 0, 3600),
    ]
    _, aud_col, _ = consolidate_walls_with_openings(elems_col)
    assert aud_col["walls_reduced"] == 0
    assert "column_intruding_opening_interior" in aud_col["rejected_opening_reasons"]


def test_codex_bridge_fixes_perpendicular_door_and_preserves_paired_tee_breakpoints():
    """
    1. Two vertical touching collinear walls (gap=0) MUST merge even if a horizontal door
       on a transverse wall abuts the junction (fixes 004 270-pair bug).
    2. Three substantial collinear walls (17.8m + 7.6m + 22.7m) separated by paired CAD
       breakpoints at two transverse T-junction walls MUST preserve the 3 architectural segments.
    3. Opening infill walls MUST NOT be stretched by L/T corner extension.
    """
    # 1. Vertical touching walls + horizontal perpendicular door at Y=1600
    w_v1 = _make_wall("W-V1", 500, 1600, 27400, 200, 0, 5100, handles=["V1A", "V1B"], vertical=True)
    w_v2 = _make_wall("W-V2", 1600, 8300, 27400, 200, 0, 5100, handles=["V2A", "V2B"], vertical=True)
    door_horiz = _make_opening("D-PERP", "door", 27500, 31700, 1600, 200, 0, 2100, "W-V1", handles=["DP1"], vertical=False)
    merged_v = merge_collinear_wall_runs_via_codex([w_v1, w_v2], openings=[door_horiz])
    assert len(merged_v) == 1
    assert abs(merged_v[0]["length_mm"] - 7800.0) <= 1.0

    # 2. Paired T-junction breakpoints preserved (prevents 48.1m mega-wall over-merge)
    w_s1 = _make_wall("W-S1", 20700, 38500, 0, 200, 9000, 12900, handles=["T1A", "T1B"], vertical=True)
    w_s2 = _make_wall("W-S2", 38500, 46100, 0, 200, 9000, 12900, handles=["T2A", "T2B"], vertical=True)
    w_s3 = _make_wall("W-S3", 46100, 68800, 0, 200, 9000, 12900, handles=["T3A", "T3B"], vertical=True)
    w_t1 = _make_wall("W-T1", 100, 45200, 38500, 200, 9000, 12900, handles=["B1A", "B1B"], vertical=False)
    w_t2 = _make_wall("W-T2", 100, 3200, 46100, 200, 9000, 12900, handles=["B2A", "B2B"], vertical=False)
    kept = merge_collinear_wall_runs_via_codex([w_s1, w_s2, w_s3, w_t1, w_t2], openings=[])
    vert_walls = [w for w in kept if abs(w["centerline_mm"][0][0] - w["centerline_mm"][1][0]) < 1.0]
    assert len(vert_walls) == 3
    assert sorted(round(w["length_mm"]) for w in vert_walls) == [7600, 17800, 22700]

    # 3. Opening infill lintel MUST NOT stretch by 300 mm to meet a nearby perpendicular wall
    w_lint = _make_wall("W-LN", 0, 900, 100, 200, 2100, 4200, handles=["L1", "HW"], source_detail="opening_infill_wall", sub_role="lintel", opening_id="WIN-X")
    w_perp = _make_wall("W-P", 200, 3000, 1200, 200, 2100, 4200, handles=["P1", "P2"], vertical=True)
    after_inf = merge_collinear_wall_runs_via_codex([w_lint, w_perp], openings=[])
    lint_out = next(w for w in after_inf if w["element_id"] == "W-LN")
    assert abs(lint_out["length_mm"] - 900.0) <= 1.0


def test_wall_partition_v1_pure_id_validator():
    packet = {
        "packet_id": "WALL-PKT-001",
        "partition_options": ["OPTION-A", "OPTION-B"],
        "wall_edge_sets": ["EDGE-SET-A"],
        "opening_sets": ["OPENING-SET-C"],
        "pier_sets": ["PIER-SET-D"],
        "scope_sets": ["NOTE-SET-E"],
    }
    ok_res = validate_wall_partition_v1_response(packet, {
        "packet_id": "WALL-PKT-001",
        "decision": "select",
        "bindings": {
            "partition": "OPTION-B",
            "wall_edges": "EDGE-SET-A",
            "openings": "OPENING-SET-C",
            "keep_piers": "PIER-SET-D",
            "scope": "NOTE-SET-E",
        },
    })
    assert ok_res["ok"] is True and ok_res["status"] == "selected"

    # Abstain with empty bindings passes; non-empty fails
    assert validate_wall_partition_v1_response(packet, {
        "packet_id": "WALL-PKT-001", "decision": "abstain", "bindings": {}
    })["ok"] is True
    assert validate_wall_partition_v1_response(packet, {
        "packet_id": "WALL-PKT-001", "decision": "abstain", "bindings": {"partition": "OPTION-A"}
    })["ok"] is False

    # Out-of-whitelist ID or forbidden coordinate key rejected
    assert validate_wall_partition_v1_response(packet, {
        "packet_id": "WALL-PKT-001", "decision": "select", "bindings": {"partition": "OPTION-Z"}
    })["ok"] is False
    assert validate_wall_partition_v1_response(packet, {
        "packet_id": "WALL-PKT-001", "decision": "select",
        "bindings": {"partition": "OPTION-A", "profile_mm": [[0, 0], [1, 0], [1, 1]]},
    })["ok"] is False


def test_sub_mm_bottom_precision_produces_exact_same_volume_in_both_ifc_modes(tmp_path: Path):
    """Sub-mm z_bottom jitter (0.01 mm) must NOT create a hairline spike or inflate Mode B void bounds."""
    elems = [
        _make_wall("W-L", 0.0, 150.0, 100.0, 200.0, 3900.0, 7500.0, handles=["H1", "H2"]),
        _make_wall("W-R", 950.0, 1250.0, 100.0, 200.0, 3900.01, 7500.0, handles=["H3", "H4"]),
        _make_wall("W-LN", 150.0, 950.0, 100.0, 200.0, 5700.0, 7500.0, handles=["H1", "HD"], source_detail="opening_infill_wall", sub_role="lintel", opening_id="D-1"),
        _make_opening("D-1", "door", 150.0, 950.0, 100.0, 200.0, 3900.0, 5700.0, "W-L", handles=["HD"], code="M0818"),
    ]
    updated, audit, _ = consolidate_walls_with_openings(elems)
    w = next(e for e in updated if e["category"] == "wall")
    assert len(w["wall_openings"]) == 1
    op = w["wall_openings"][0]
    assert op["is_rectangular"] is True
    assert abs(op["width_mm"] - 800.0) <= 0.1
    assert abs(op["s0_mm"] - 150.0) <= 0.1
    assert abs(op["s1_mm"] - 950.0) <= 0.1

    storeys = [{"storey_id": "F2", "storey_name": "F2", "elevation_mm": 3900.0}]
    for el in updated:
        el["storey_id"] = "F2"
        el["storey_name"] = "F2"
    p_a = tmp_path / "a.ifc"
    p_b = tmp_path / "b.ifc"
    export_elements_to_ifc(updated, storeys, p_a, wall_opening_mode="elevation_extrusion")
    export_elements_to_ifc(updated, storeys, p_b, wall_opening_mode="ifc_native_void")
    va = verify_ifc_independent(p_a, expected_count=len(updated))
    vb = verify_ifc_independent(p_b, expected_count=len(updated))
    wa = next(s for s in va["sample_elements"] if s["class"] == "IfcWall")
    wb = next(s for s in vb["sample_elements"] if s["class"] == "IfcWall")
    assert wa["watertight"] is True and wb["watertight"] is True
    assert abs(wa["volume_m3"] - wb["volume_m3"]) <= 1e-6


@pytest.mark.parametrize("mode", ["elevation_extrusion", "ifc_native_void"])
def test_jamb_clearance_sealing_eliminates_floating_door_lintel_and_preserves_rough_opening(tmp_path: Path, mode: str):
    """
    Standard CAD door block width (e.g. M1521 drawn at 1462.5 mm inside a 1500 mm masonry gap,
    leaving 18.75 mm jamb-frame clearance slits on both sides) must seal cleanly into flanking
    full piers, yielding a single watertight wall with exact 1500 mm rough opening and zero slit.
    """
    elems = [
        _make_wall("W-L", 0.0, 885.0, 100.0, 200.0, 0.0, 5100.0, handles=["J1", "J2"]),
        _make_wall("W-R", 2385.0, 4585.0, 100.0, 200.0, 0.0, 5100.0, handles=["J3", "J4"]),
        _make_wall("W-LN", 903.75, 2366.25, 100.0, 200.0, 2100.0, 5100.0, handles=["J1", "HD"], source_detail="opening_infill_wall", sub_role="lintel", opening_id="D-1521"),
        _make_opening("D-1521", "door", 903.75, 2366.25, 100.0, 200.0, 0.0, 2100.0, "W-L", handles=["HD"], code="M1521"),
    ]
    updated, audit, _ = consolidate_walls_with_openings(elems)
    walls = [e for e in updated if e["category"] == "wall"]
    assert len(walls) == 1
    assert audit["jamb_clearance_sealed_count"] == 2
    assert abs(audit["max_jamb_clearance_mm"] - 18.75) <= 0.05
    assert audit["max_elevation_sym_diff_mm2"] == 0.0
    wo = walls[0]["wall_openings"][0]
    assert abs(wo["width_mm"] - 1500.0) <= 0.1

    storeys = [{"storey_id": "F1", "storey_name": "F1", "elevation_mm": 0.0}]
    ifc_path = tmp_path / f"jamb_seal_{mode}.ifc"
    export_elements_to_ifc(updated, storeys, ifc_path, wall_opening_mode=mode)
    ver = verify_ifc_independent(ifc_path, expected_count=len(updated))
    assert ver["failed_element_count"] == 0
    ws = next(s for s in ver["sample_elements"] if s["class"] == "IfcWall")
    assert ws["watertight"] is True
    # (4.585 * 5.1 - 1.5 * 2.1) * 0.2 = 4.0467 m³
    assert abs(ws["volume_m3"] - 4.0467) <= 1e-4

    # Must NOT seal across a >25 mm gap (e.g., 80 mm expansion joint)
    elems_wide = [
        _make_wall("W-L", 0.0, 1000.0, 100.0, 200.0, 0.0, 3600.0, handles=["G1", "G2"]),
        _make_wall("W-LN", 1080.0, 2080.0, 100.0, 200.0, 2100.0, 3600.0, handles=["G1", "HD2"], source_detail="opening_infill_wall", sub_role="lintel", opening_id="D-2"),
        _make_opening("D-2", "door", 1080.0, 2080.0, 100.0, 200.0, 0.0, 2100.0, "W-L", handles=["HD2"], code="M1021"),
    ]
    _, aud_wide, _ = consolidate_walls_with_openings(elems_wide)
    assert aud_wide["walls_reduced"] == 0


def test_raft_extended_ground_floor_door_consolidates_while_missing_window_sill_still_rejects():
    """
    Ground-floor raft-extended piers (z=-800..3900) hosting a zero-sill F1 door (z=0..2400)
    must consolidate cleanly, whereas an upper-floor window missing its 900 mm sill MUST still reject.
    """
    w_l = _make_wall("W-DL", 0.0, 830.0, 60.0, 120.0, -800.0, 3900.0, handles=["R1", "R2"])
    w_r = _make_wall("W-DR", 3530.0, 4600.0, 60.0, 120.0, -800.0, 3900.0, handles=["R3", "R4"])
    w_l["provenance"]["z_bottom_extended_to_raft"] = -800.0
    w_r["provenance"]["z_bottom_extended_to_raft"] = -800.0
    w_ln = _make_wall("W-LN", 830.0, 3530.0, 60.0, 120.0, 2400.0, 3900.0, handles=["R1", "HD"], source_detail="opening_infill_wall", sub_role="lintel", opening_id="D-RAFT")
    door = _make_opening("D-RAFT", "door", 830.0, 3530.0, 60.0, 120.0, 0.0, 2400.0, "W-DL", handles=["HD"], code="TLM2724")

    updated, audit, _ = consolidate_walls_with_openings([w_l, w_r, w_ln, door])
    walls = [e for e in updated if e["category"] == "wall"]
    assert len(walls) == 1
    assert audit["rejected_group_count"] == 0
    assert audit["max_elevation_sym_diff_mm2"] == 0.0
    assert walls[0]["wall_openings"][0]["z0_mm"] == -800.0
    assert walls[0]["wall_openings"][0]["z1_mm"] == 2400.0

    # Upper-floor window missing its 900 mm sill MUST STILL be rejected by Guard 4!
    u_l = _make_wall("W-UL", 0.0, 1000.0, 100.0, 200.0, 3900.0, 7800.0, handles=["U1", "U2"], storey_id="F2")
    u_r = _make_wall("W-UR", 2500.0, 3700.0, 100.0, 200.0, 3900.0, 7800.0, handles=["U3", "U4"], storey_id="F2")
    u_ln = _make_wall("W-ULN", 1000.0, 2500.0, 100.0, 200.0, 6950.0, 7800.0, handles=["U1", "HW"], storey_id="F2", source_detail="opening_infill_wall", sub_role="lintel", opening_id="W-NOSILL")
    win = _make_opening("W-NOSILL", "window", 1000.0, 2500.0, 100.0, 200.0, 4800.0, 6950.0, "W-UL", handles=["HW"], storey_id="F2", code="C1521B")
    win["sill_height_mm"] = 900.0
    _, aud_u, _ = consolidate_walls_with_openings([u_l, u_r, u_ln, win])
    assert aud_u["walls_reduced"] == 0
    assert aud_u["rejected_group_count"] == 1


def test_boundary_jamb_column_allows_consolidation_while_interior_column_still_rejects():
    """Flanking structural column outside one jamb (<=200 mm corner overlap) allows merging with the opposite pier."""
    elems = [
        _make_wall("W-PIER", 0.0, 2350.0, 100.0, 200.0, 15000.0, 18600.0, handles=["B1", "B2"], storey_id="F5"),
        _make_wall("W-LN", 2350.0, 4150.0, 100.0, 200.0, 18450.0, 18600.0, handles=["B1", "HW"], storey_id="F5", source_detail="opening_infill_wall", sub_role="lintel", opening_id="WIN-C5"),
        _make_opening("WIN-C5", "window", 2350.0, 4150.0, 100.0, 200.0, 15000.0, 18450.0, "W-PIER", handles=["HW"], storey_id="F5", code="C5"),
        # Column sits outside right end [3950, 4850] -> overlaps only 200 mm at jamb corner
        _make_column("COL-END", 4400.0, 100.0, 900.0, 15000.0, 18600.0, storey_id="F5"),
    ]
    updated, audit, _ = consolidate_walls_with_openings(elems)
    assert audit["rejected_opening_count"] == 0
    assert len([e for e in updated if e["category"] == "wall"]) == 1


def test_codex_bridge_accumulated_run_length_preserves_major_tee_after_short_segment():
    """
    A run accumulated from 14.0 m + 0.8 m (total 14.8 m >= 1.5 m) meeting a 27.2 m continuation
    at a major transverse T-junction MUST preserve the T-junction breakpoint (fixes 004 W-F3-218).
    """
    w_a = _make_wall("W-A", 3200.0, 17200.0, 38500.0, 200.0, 9000.0, 12900.0, handles=["A1", "A2"], storey_id="F3")
    w_mid_short = _make_wall("W-MS", 17200.0, 18000.0, 38500.0, 200.0, 9000.0, 12900.0, handles=["M1", "M2"], storey_id="F3")
    w_b = _make_wall("W-B", 18000.0, 45200.0, 38500.0, 200.0, 9000.0, 12900.0, handles=["B1", "B2"], storey_id="F3")
    w_branch = _make_wall("W-TEE", 38600.0, 56300.0, 18000.0, 200.0, 9000.0, 12900.0, handles=["T1", "T2"], storey_id="F3", vertical=True)

    out = merge_collinear_wall_runs_via_codex([w_a, w_mid_short, w_b, w_branch], openings=[])
    horiz = [w for w in out if abs(w["centerline_mm"][0][1] - w["centerline_mm"][1][1]) < 1.0]
    assert len(horiz) == 2
    assert sorted(round(w["length_mm"]) for w in horiz) == [14800, 27200]


def test_tilted_wall_exact_thickness_and_zero_volume_delta_across_both_ifc_modes(tmp_path: Path):
    """Rotated wall with 2-decimal rounded profile_mm snaps exact thickness and achieves 0.000000 m³ A/B delta."""
    import math
    import ifcopenshell.validate

    ang = math.radians(58.4)
    ux, uy = math.cos(ang), math.sin(ang)
    nx, ny = -uy, ux

    def _rot_wall(eid, s0, s1, zb, zt, *, sd="computed_double_line", sub=None, oid=None):
        ht = 50.0
        pts = [
            [round(s0 * ux - ht * nx, 2), round(s0 * uy - ht * ny, 2)],
            [round(s1 * ux - ht * nx, 2), round(s1 * uy - ht * ny, 2)],
            [round(s1 * ux + ht * nx, 2), round(s1 * uy + ht * ny, 2)],
            [round(s0 * ux + ht * nx, 2), round(s0 * uy + ht * ny, 2)],
        ]
        prov = {"file": "architecture.dxf", "view_id": "F4", "handles": [f"H_{eid}"], "source_type": "explicit_drawing", "source_detail": sd}
        if sub:
            prov["sub_role"] = sub
        if oid:
            prov["opening_id"] = oid
        return {
            "element_id": eid,
            "category": "wall",
            "ifc_class": "IfcWall",
            "predefined_type": None,
            "storey_id": "F4",
            "storey_name": "F4",
            "geometry_type": "vertical_extrusion",
            "profile_mm": pts,
            "centerline_mm": [[round(s0 * ux, 2), round(s0 * uy, 2)], [round(s1 * ux, 2), round(s1 * uy, 2)]],
            "thickness_mm": 100.0,
            "length_mm": round(s1 - s0, 2),
            "z_bottom_mm": zb,
            "z_top_mm": zt,
            "provenance": prov,
            "evidence_tier": "T1_EXPLICIT",
        }

    ht_op = 30.0
    s0_op, s1_op = 164.56, 1164.56
    op = {
        "element_id": "DW-ROT-1",
        "category": "window",
        "ifc_class": "IfcWindow",
        "storey_id": "F4",
        "storey_name": "F4",
        "geometry_type": "vertical_extrusion",
        "profile_mm": [
            [round(s0_op * ux - ht_op * nx, 2), round(s0_op * uy - ht_op * ny, 2)],
            [round(s1_op * ux - ht_op * nx, 2), round(s1_op * uy - ht_op * ny, 2)],
            [round(s1_op * ux + ht_op * nx, 2), round(s1_op * uy + ht_op * ny, 2)],
            [round(s0_op * ux + ht_op * nx, 2), round(s0_op * uy + ht_op * ny, 2)],
        ],
        "width_mm": 1000.0,
        "height_mm": 4050.0,
        "thickness_mm": 60.0,
        "host_thickness_mm": 100.0,
        "angle_rad": ang,
        "z_bottom_mm": 11700.0,
        "z_top_mm": 15750.0,
        "host_id": "W-ROT-P",
        "provenance": {"file": "architecture.dxf", "view_id": "F4", "handles": ["H_OP"], "source_type": "explicit_drawing", "code": "C1040"},
    }
    elems = [
        _rot_wall("W-ROT-P", 0.0, 164.56, 11700.0, 16500.0),
        _rot_wall("W-ROT-LN", 164.56, 1164.56, 15750.0, 16500.0, sd="opening_infill_wall", sub="lintel", oid="DW-ROT-1"),
        op,
    ]
    updated, audit, _ = consolidate_walls_with_openings(elems)
    w = next(e for e in updated if e["category"] == "wall")
    assert w["thickness_mm"] == 100.0

    storeys = [{"storey_id": "F4", "storey_name": "F4", "elevation_mm": 11700.0}]
    p_a = tmp_path / "rot_a.ifc"
    p_b = tmp_path / "rot_b.ifc"
    export_elements_to_ifc(updated, storeys, p_a, wall_opening_mode="elevation_extrusion")
    export_elements_to_ifc(updated, storeys, p_b, wall_opening_mode="ifc_native_void")

    va = verify_ifc_independent(p_a, expected_count=len(updated))
    vb = verify_ifc_independent(p_b, expected_count=len(updated))
    wa = next(s for s in va["sample_elements"] if s["class"] == "IfcWall")
    wb = next(s for s in vb["sample_elements"] if s["class"] == "IfcWall")
    assert wa["watertight"] is True and wb["watertight"] is True
    assert abs(wa["volume_m3"] - wb["volume_m3"]) <= 1e-7

    # Also verify IFC4 schema validity & IfcOpeningElement.ObjectType
    mb = ifcopenshell.open(str(p_b))
    ops_ifc = mb.by_type("IfcOpeningElement")
    assert len(ops_ifc) == 1 and ops_ifc[0].ObjectType == "WindowOpening"
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(mb, logger)
    assert len(logger.statements) == 0
