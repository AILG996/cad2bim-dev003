# -*- coding: utf-8 -*-
"""Task 2 TDD tests: nested block virtual handle provenance + IFC4 aggregate_container & Plate/Member."""

from __future__ import annotations

from pathlib import Path

import ezdxf
import ifcopenshell
import pytest

from cad2bim.adapters.codex_bridge import (
    apply_evidence_policy,
    audit_batch_with_p08,
    normalize_provenance_for_p08,
)
from cad2bim.elements.opening_detector import apply_openings_to_walls, detect_openings_in_view
from cad2bim.elements.wall_detector import detect_walls_in_view
from cad2bim.ifc_engine.builder import ALLOWED_IFC_CLASSES, export_elements_to_ifc
from cad2bim.ifc_engine.verifier import verify_ifc_independent
from cad2bim.views.dxf_utils import (
    get_effective_handle,
    iter_filtered_entities,
    resolve_entity_handle_and_path,
)

_IDENT = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _build_wrapped_floor_doc() -> tuple[ezdxf.document.Drawing, str]:
    """Build an in-memory DXF where a whole floor (walls + door + window) is wrapped in AR_SHEET_WRAPPER."""
    doc = ezdxf.new("R2010")

    # Door block: 900 mm wide with swing arc
    door_blk = doc.blocks.new(name="DOOR_M0921")
    door_blk.add_line((0.0, 0.0), (900.0, 0.0), dxfattribs={"layer": "A-DOOR"})
    door_blk.add_line((0.0, 0.0), (0.0, 900.0), dxfattribs={"layer": "A-DOOR"})
    door_blk.add_arc((0.0, 0.0), radius=900.0, start_angle=0.0, end_angle=90.0, dxfattribs={"layer": "A-DOOR"})

    # Window block: 1500 x 200 mm frame
    win_blk = doc.blocks.new(name="WIN_C1518")
    win_blk.add_lwpolyline(
        [(0.0, -100.0), (1500.0, -100.0), (1500.0, 100.0), (0.0, 100.0)],
        close=True,
        dxfattribs={"layer": "A-WIND"},
    )

    # Whole-floor wrapper block containing walls + nested door & window INSERTs
    sheet_blk = doc.blocks.new(name="AR_SHEET_WRAPPER")
    # South continuous double-line wall (x=0..8000, y=0..200) -> door cuts it
    sheet_blk.add_line((0.0, 0.0), (8000.0, 0.0), dxfattribs={"layer": "A-WALL"})
    sheet_blk.add_line((0.0, 200.0), (8000.0, 200.0), dxfattribs={"layer": "A-WALL"})
    sheet_blk.add_blockref("DOOR_M0921", (2000.0, 100.0), dxfattribs={"layer": "A-DOOR"})
    sheet_blk.add_text("M0921", height=250.0, dxfattribs={"layer": "A-DOOR-TEXT", "insert": (2450.0, 450.0)})

    # North disconnected double-line wall with 1500 mm window opening gap (x=3000..4500, y=5000..5200)
    sheet_blk.add_line((0.0, 5000.0), (3000.0, 5000.0), dxfattribs={"layer": "A-WALL"})
    sheet_blk.add_line((0.0, 5200.0), (3000.0, 5200.0), dxfattribs={"layer": "A-WALL"})
    sheet_blk.add_line((4500.0, 5000.0), (8000.0, 5000.0), dxfattribs={"layer": "A-WALL"})
    sheet_blk.add_line((4500.0, 5200.0), (8000.0, 5200.0), dxfattribs={"layer": "A-WALL"})
    sheet_blk.add_blockref("WIN_C1518", (3000.0, 5100.0), dxfattribs={"layer": "A-WIND"})
    sheet_blk.add_text("C1518", height=250.0, dxfattribs={"layer": "A-WIND-TEXT", "insert": (3750.0, 5450.0)})

    wrapper_ins = doc.modelspace().add_blockref("AR_SHEET_WRAPPER", (0.0, 0.0), dxfattribs={"layer": "0"})
    return doc, str(wrapper_ins.dxf.handle)


def test_dxf_utils_resolve_virtual_entity_handle_and_path():
    """resolve_entity_handle_and_path & get_effective_handle recover handles for nested virtual entities."""
    doc, wrapper_h = _build_wrapped_floor_doc()
    wall_ents = [
        e for e in iter_filtered_entities(doc, lambda ly: "WALL" in ly.upper(), max_depth=3, min_hits=1)
        if e.dxftype() == "LINE"
    ]
    assert len(wall_ents) == 6
    for ve in wall_ents:
        assert getattr(ve, "_cad2bim_resolved_handle", None)
        h, ipath = resolve_entity_handle_and_path(ve)
        assert h is not None and h.strip() != ""
        assert wrapper_h in ipath
        assert get_effective_handle(ve) == h

    # Fallback handles work when a bare virtual entity has no handle or insert_path
    class _FakeDXF:
        def get(self, key, default=None):
            return default

    class _FakeEnt:
        dxf = _FakeDXF()

    fake = _FakeEnt()
    assert get_effective_handle(fake, fallback_handles=("", "FB_123")) == "FB_123"
    h_path, p_list = resolve_entity_handle_and_path(fake, insert_path=("INS_A", "INS_B"))
    assert h_path == "INS_B"
    assert p_list == ["INS_A", "INS_B"]


def test_wrapped_sheet_openings_and_infill_walls_have_valid_handles_and_zero_p08_missing():
    """Wrapped AR_SHEET_WRAPPER floor emits door, window, and opening_infill_wall with zero missing handles."""
    doc, wrapper_h = _build_wrapped_floor_doc()
    view = {
        "view_id": "F1",
        "storey_name": "首层",
        "bbox_mm": [-1000.0, -1000.0, 10000.0, 8000.0],
        "wrapper_block": "AR_SHEET_WRAPPER",
    }
    frame = {"transform_2d": _IDENT}
    storeys = [{"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0}]

    walls, _ = detect_walls_in_view(doc, view, frame, z_bottom_mm=0.0, z_top_mm=3600.0)
    assert len(walls) >= 3

    openings, _curtains = detect_openings_in_view(
        doc, view, frame, walls, z_bottom_mm=0.0, z_top_mm=3600.0
    )
    doors = [op for op in openings if op["category"] == "door"]
    windows = [op for op in openings if op["category"] == "window"]
    assert len(doors) >= 1, f"expected at least 1 door, got {openings}"
    assert len(windows) >= 1, f"expected at least 1 window, got {openings}"

    final_walls = apply_openings_to_walls(walls, openings, z_bottom_mm=0.0, z_top_mm=3600.0)
    infill_walls = [
        w for w in final_walls
        if (w.get("provenance") or {}).get("source_type") == "opening_infill_wall"
    ]
    assert len(infill_walls) >= 2, f"expected sill+lintel opening_infill_wall, got {final_walls}"

    # Verify every door, window, and opening_infill_wall has real non-empty handles
    for elem in doors + windows + infill_walls:
        handles = (elem.get("provenance") or {}).get("handles") or []
        valid_handles = [h for h in handles if isinstance(h, str) and h.strip() and h.strip().lower() != "none"]
        assert valid_handles, f"missing handles on {elem['element_id']}: {elem.get('provenance')}"

    # Verify sill and lintel infill walls carry merged host wall + opening handles and distinct provenance dicts
    assert infill_walls[0]["provenance"] is not infill_walls[1]["provenance"]
    win_host_id = windows[0].get("host_id")
    if win_host_id:
        host_w = next(w for w in walls if w["element_id"] == win_host_id)
        for hw_h in host_w["provenance"]["handles"]:
            assert hw_h in infill_walls[0]["provenance"]["handles"]

    # Verify wrapper insert_path was captured on nested openings
    for op in doors + windows:
        assert wrapper_h in (op.get("provenance") or {}).get("insert_path", [])

    all_elems = final_walls + openings
    normalize_provenance_for_p08(all_elems)
    audit = audit_batch_with_p08(all_elems, storeys)
    assert audit["missing_handle_count"] == 0, f"unexpected missing handles: {audit}"


def test_ifc4_aggregate_container_curtain_wall_with_plates_and_members(tmp_path: Path):
    """IfcCurtainWall aggregate_container + 2 IfcPlate + 2 IfcMember export, verify, and P08 audit cleanly."""
    assert "IfcPlate" in ALLOWED_IFC_CLASSES
    assert "IfcMember" in ALLOWED_IFC_CLASSES

    storeys = [{"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0}]
    cw_id = "CW-F1-001"
    elements = [
        {
            "element_id": cw_id,
            "category": "curtain_wall",
            "ifc_class": "IfcCurtainWall",
            "predefined_type": None,
            "storey_id": "F1",
            "storey_name": "首层",
            "geometry_type": "aggregate_container",
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "host_id": None,
            "parent_id": None,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": "F1",
                "handles": ["CW10"],
                "source_type": "curtain_double_line",
            },
            "confidence": 0.85,
            "warnings": [],
        },
        # 2 glass panels (IfcPlate)
        {
            "element_id": "CW-F1-001-P1",
            "category": "curtain_wall",
            "ifc_class": "IfcPlate",
            "predefined_type": "CURTAIN_PANEL",
            "storey_id": "F1",
            "storey_name": "首层",
            "geometry_type": "vertical_extrusion",
            "profile_mm": [[100.0, 0.0], [1900.0, 0.0], [1900.0, 30.0], [100.0, 30.0]],
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "host_id": None,
            "parent_id": cw_id,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": "F1",
                "handles": ["CW11"],
                "source_type": "curtain_double_line",
            },
            "confidence": 0.85,
            "warnings": [],
        },
        {
            "element_id": "CW-F1-001-P2",
            "category": "curtain_wall",
            "ifc_class": "IfcPlate",
            "predefined_type": "CURTAIN_PANEL",
            "storey_id": "F1",
            "storey_name": "首层",
            "geometry_type": "vertical_extrusion",
            "profile_mm": [[2100.0, 0.0], [3900.0, 0.0], [3900.0, 30.0], [2100.0, 30.0]],
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "host_id": None,
            "parent_id": cw_id,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": "F1",
                "handles": ["CW12"],
                "source_type": "curtain_double_line",
            },
            "confidence": 0.85,
            "warnings": [],
        },
        # 2 mullions (IfcMember)
        {
            "element_id": "CW-F1-001-M1",
            "category": "curtain_wall",
            "ifc_class": "IfcMember",
            "predefined_type": "MULLION",
            "storey_id": "F1",
            "storey_name": "首层",
            "geometry_type": "vertical_extrusion",
            "profile_mm": [[0.0, -40.0], [100.0, -40.0], [100.0, 70.0], [0.0, 70.0]],
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "host_id": None,
            "parent_id": cw_id,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": "F1",
                "handles": ["CW13"],
                "source_type": "curtain_double_line",
            },
            "confidence": 0.85,
            "warnings": [],
        },
        {
            "element_id": "CW-F1-001-M2",
            "category": "curtain_wall",
            "ifc_class": "IfcMember",
            "predefined_type": "MULLION",
            "storey_id": "F1",
            "storey_name": "首层",
            "geometry_type": "vertical_extrusion",
            "profile_mm": [[1900.0, -40.0], [2100.0, -40.0], [2100.0, 70.0], [1900.0, 70.0]],
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "host_id": None,
            "parent_id": cw_id,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": "F1",
                "handles": ["CW14"],
                "source_type": "curtain_double_line",
            },
            "confidence": 0.85,
            "warnings": [],
        },
    ]

    # 1. Provenance normalization, evidence policy, and P08 audit
    normalize_provenance_for_p08(elements)
    exp_strict, held_strict = apply_evidence_policy(elements, policy="strict")
    assert len(exp_strict) == 5 and held_strict == []

    audit = audit_batch_with_p08(elements, storeys)
    assert audit["missing_handle_count"] == 0
    assert audit["rejected_count"] == 0, f"unexpected P08 rejections: {audit}"
    assert audit["accepted_count"] == 5
    assert audit["aggregate_container_count"] == 1

    # 2. Export to IFC4 and verify IFC4 aggregation & spatial containment rules
    ifc_path = tmp_path / "curtain_wall_agg.ifc"
    export_summary = export_elements_to_ifc(elements, storeys, ifc_path)
    assert export_summary["element_count"] == 5

    f = ifcopenshell.open(str(ifc_path))
    cws = f.by_type("IfcCurtainWall")
    plates = f.by_type("IfcPlate")
    members = f.by_type("IfcMember")
    assert len(cws) == 1
    assert len(plates) == 2
    assert len(members) == 2

    cw = cws[0]
    assert cw.Representation is None

    # IfcRelAggregates links all 4 children to the IfcCurtainWall
    agg_rels = [r for r in (cw.IsDecomposedBy or ()) if r.is_a("IfcRelAggregates")]
    assert len(agg_rels) == 1
    related_names = sorted(obj.Name for obj in agg_rels[0].RelatedObjects)
    assert related_names == ["CW-F1-001-M1", "CW-F1-001-M2", "CW-F1-001-P1", "CW-F1-001-P2"]

    # IfcCurtainWall IS contained in IfcRelContainedInSpatialStructure; its 4 aggregated children MUST NOT be
    contained_names = {
        obj.Name
        for rel in f.by_type("IfcRelContainedInSpatialStructure")
        for obj in (rel.RelatedElements or ())
    }
    assert cw_id in contained_names
    for child_name in related_names:
        assert child_name not in contained_names

    # 3. Independent geometric verification
    rep = verify_ifc_independent(ifc_path, expected_count=5)
    assert rep["failed_element_count"] == 0, f"unexpected failed elements: {rep['failed_elements']}"
    assert rep["aggregate_container_count"] == 1
    assert rep["geometric_element_count"] == 4
    assert rep["valid_element_count"] == 5
    assert rep["count_matches_expected"] is True
    assert rep["total_watertight_volume_m3"] > 0.0


def test_verifier_still_flags_orphan_non_decomposed_empty_curtain_wall(tmp_path: Path):
    """An empty IfcCurtainWall WITHOUT aggregated children must still fail verification."""
    storeys = [{"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0}]
    cw_only = [
        {
            "element_id": "CW-ORPHAN",
            "category": "curtain_wall",
            "ifc_class": "IfcCurtainWall",
            "storey_id": "F1",
            "geometry_type": "aggregate_container",
            "provenance": {
                "file": "architecture.dxf",
                "view_id": "F1",
                "handles": ["CW99"],
                "source_type": "curtain_double_line",
            },
            "confidence": 0.8,
        }
    ]
    ifc_path = tmp_path / "orphan_cw.ifc"
    export_elements_to_ifc(cw_only, storeys, ifc_path)

    rep = verify_ifc_independent(ifc_path, expected_count=1)
    assert rep["aggregate_container_count"] == 0
    assert rep["failed_element_count"] == 1
    assert rep["failed_elements"][0]["name"] == "CW-ORPHAN"


def test_wrapped_sheet_channel_b_vectors_and_channel_c_curtain_and_infill_host_merge():
    """Channel B vector openings & Channel C curtain walls in a wrapper block resolve handles; infill merges host wall."""
    doc = ezdxf.new("R2010")
    blk = doc.blocks.new(name="AR_VEC_SHEET")
    # Wall lines
    blk.add_line((0.0, 0.0), (2000.0, 0.0), dxfattribs={"layer": "A-WALL"})
    blk.add_line((0.0, 200.0), (2000.0, 200.0), dxfattribs={"layer": "A-WALL"})
    blk.add_line((3500.0, 0.0), (6000.0, 0.0), dxfattribs={"layer": "A-WALL"})
    blk.add_line((3500.0, 200.0), (6000.0, 200.0), dxfattribs={"layer": "A-WALL"})
    # Channel B vector window in gap x=2000..3500
    blk.add_line((2000.0, 50.0), (3500.0, 50.0), dxfattribs={"layer": "A-WIND"})
    blk.add_line((2000.0, 150.0), (3500.0, 150.0), dxfattribs={"layer": "A-WIND"})
    blk.add_text("C1518", height=250.0, dxfattribs={"layer": "A-WIND-TEXT", "insert": (2750.0, 450.0)})
    # Channel C double-line curtain wall along y=4000..4150
    blk.add_line((0.0, 4000.0), (4000.0, 4000.0), dxfattribs={"layer": "A-CURT"})
    blk.add_line((0.0, 4150.0), (4000.0, 4150.0), dxfattribs={"layer": "A-CURT"})

    ins = doc.modelspace().add_blockref("AR_VEC_SHEET", (0.0, 0.0), dxfattribs={"layer": "0"})
    wrapper_h = str(ins.dxf.handle)

    view = {"view_id": "F1", "storey_name": "首层", "bbox_mm": [-1000.0, -1000.0, 8000.0, 6000.0]}
    frame = {"transform_2d": _IDENT}
    walls, _ = detect_walls_in_view(doc, view, frame, z_bottom_mm=0.0, z_top_mm=3600.0)
    openings, curtains = detect_openings_in_view(doc, view, frame, walls, z_bottom_mm=0.0, z_top_mm=3600.0)
    assert len(openings) >= 1
    assert len(curtains) >= 1
    for item in openings + curtains:
        assert item["provenance"]["handles"]
        assert wrapper_h in item["provenance"].get("insert_path", [])

    # Even if a synthetic disconnected opening had empty handles, apply_openings_to_walls merges host wall handles
    synthetic_op = dict(openings[0])
    synthetic_op["provenance"] = dict(openings[0]["provenance"], handles=[])
    synthetic_op["host_id"] = walls[0]["element_id"]
    merged_walls = apply_openings_to_walls(walls, [synthetic_op], z_bottom_mm=0.0, z_top_mm=3600.0)
    infill = [w for w in merged_walls if (w.get("provenance") or {}).get("source_type") == "opening_infill_wall"]
    assert infill
    for iw in infill:
        assert iw["provenance"]["handles"] == walls[0]["provenance"]["handles"]


def test_aggregate_children_before_parent_and_p08_catches_invalid_container_and_dangling_parent(tmp_path: Path):
    """Order independence for children before parent; P08 still rejects bad container or dangling parent_id."""
    storeys = [{"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0}]
    cw_id = "CW-F1-ORDER"
    child_first = [
        {
            "element_id": "CW-F1-ORDER-P1",
            "category": "window",
            "ifc_class": "IfcPlate",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": [[0.0, 0.0], [1000.0, 0.0], [1000.0, 40.0], [0.0, 40.0]],
            "z_bottom_mm": 0.0,
            "z_top_mm": 3000.0,
            "host_id": None,
            "parent_id": cw_id,
            "provenance": {"file": "architecture.dxf", "view_id": "F1", "handles": ["P1"], "source_type": "curtain_double_line"},
            "confidence": 0.8,
        },
        {
            "element_id": cw_id,
            "category": "window",
            "ifc_class": "IfcCurtainWall",
            "storey_id": "F1",
            "geometry_type": "aggregate_container",
            "z_bottom_mm": 0.0,
            "z_top_mm": 3000.0,
            "host_id": None,
            "parent_id": None,
            "provenance": {"file": "architecture.dxf", "view_id": "F1", "handles": ["C1"], "source_type": "curtain_double_line"},
            "confidence": 0.8,
        },
    ]
    normalize_provenance_for_p08(child_first)
    audit_ok = audit_batch_with_p08(child_first, storeys)
    assert audit_ok["rejected_count"] == 0
    assert audit_ok["accepted_count"] == 2
    assert audit_ok["aggregate_container_count"] == 1

    ifc_path = tmp_path / "order_indep.ifc"
    export_elements_to_ifc(child_first, storeys, ifc_path)
    rep = verify_ifc_independent(ifc_path, expected_count=2)
    assert rep["failed_element_count"] == 0
    assert rep["aggregate_container_count"] == 1
    assert rep["count_matches_expected"] is True

    # Missing handle on container + dangling parent_id on child must BOTH be caught by P08
    bad_elems = [
        {
            "element_id": "CW-BAD",
            "category": "curtain_wall",
            "ifc_class": "IfcCurtainWall",
            "storey_id": "F1",
            "geometry_type": "aggregate_container",
            "provenance": {"file": "architecture.dxf", "view_id": "F1", "handles": [], "source_type": "curtain_double_line"},
            "confidence": 0.8,
        },
        {
            "element_id": "CW-BAD-M1",
            "category": "curtain_wall",
            "ifc_class": "IfcMember",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": [[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]],
            "z_bottom_mm": 0.0,
            "z_top_mm": 3000.0,
            "host_id": None,
            "parent_id": "NON_EXISTENT_PARENT",
            "provenance": {"file": "architecture.dxf", "view_id": "F1", "handles": ["M1"], "source_type": "curtain_double_line"},
            "confidence": 0.8,
        },
    ]
    normalize_provenance_for_p08(bad_elems)
    audit_bad = audit_batch_with_p08(bad_elems, storeys)
    assert audit_bad["missing_handle_count"] == 1
    assert audit_bad["rejected_count"] == 2
    assert audit_bad["host_unresolved_count"] == 1

