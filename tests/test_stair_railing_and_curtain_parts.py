# -*- coding: utf-8 -*-
"""Task 7 TDD tests: nested '0'-layer 3-flight stairs, section mid-landing z_mid,
free slab-edge topological railings, MIF/nested curtain walls, embedded window deduplication,
and optional explicit curtain-wall aggregation."""

from __future__ import annotations

from pathlib import Path

import ezdxf
import pytest
from shapely.geometry import Polygon, box

from cad2bim.adapters.codex_bridge import (
    EVIDENCE_TIER_T2,
    apply_evidence_policy,
    audit_batch_with_p08,
    normalize_provenance_for_p08,
)
from cad2bim.elements.opening_detector import (
    build_curtain_wall_aggregate_from_parts,
    deduplicate_windows_in_curtain_walls,
    detect_openings_in_view,
)
from cad2bim.elements.stair_railing_detector import (
    build_stairs_and_railings_across_storeys,
    detect_free_slab_edge_railings,
    detect_stairs_in_view,
    extract_stair_landing_elevations_from_sections,
)
from cad2bim.ifc_engine.builder import export_elements_to_ifc
from cad2bim.ifc_engine.verifier import verify_ifc_independent

_IDENT = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _encode_gb18030_mif(text: str) -> str:
    """Encode Chinese text to AutoCAD \\M+5xxxx MIF escape sequences."""
    out: list[str] = []
    for ch in text:
        raw = ch.encode("gb18030")
        if len(raw) == 2:
            out.append(f"\\M+5{raw.hex().upper()}")
        else:
            out.append(ch)
    return "".join(out)


def test_nested_zero_layer_fstr_block_3_flight_stair_and_handles(tmp_path: Path):
    """Test 1: 3-flight stair + '上' marker inside nested '0'-layer block `fstr` recovers all 3 flights,
    preserves real DXF handles (zero P08 missing), and exports watertight IFC4 with 0 failed elements."""
    doc = ezdxf.new("R2010")

    # Inner stair block `fstr` with all treads & '上' text strictly on layer '0'
    fstr = doc.blocks.new(name="fstr")
    # Flight 1 (west, going +Y): x=0..1200, y=0..1400 (6 tread lines -> 5 treads)
    for i in range(6):
        y = i * 280.0
        fstr.add_line((0.0, y), (1200.0, y), dxfattribs={"layer": "0"})
    # Flight 2 (north cross flight, going +X): x=1400..2800, y=1600..2800 (6 tread lines -> 5 treads)
    for i in range(6):
        x = 1400.0 + i * 280.0
        fstr.add_line((x, 1600.0), (x, 2800.0), dxfattribs={"layer": "0"})
    # Flight 3 (east, going -Y): x=3000..4200, y=0..1400 (6 tread lines -> 5 treads)
    for i in range(6):
        y = i * 280.0
        fstr.add_line((3000.0, y), (4200.0, y), dxfattribs={"layer": "0"})
    # '上' marker on layer '0' inside `fstr`, near bottom of Flight 1
    fstr.add_text("上", height=200.0, dxfattribs={"layer": "0", "insert": (600.0, -150.0)})

    # Outer wrapper block on layer '0' inserting `fstr` on layer '0'
    outer = doc.blocks.new(name="STAIR_ASSEMBLY_WRAP")
    outer.add_blockref("fstr", (1000.0, 1000.0), dxfattribs={"layer": "0"})

    # Also add a cyclic block pair on layer '0' to verify cycle-guard safety
    cyc_a = doc.blocks.new(name="LT_CYC_A")
    cyc_b = doc.blocks.new(name="LT_CYC_B")
    cyc_a.add_blockref("LT_CYC_B", (0.0, 0.0), dxfattribs={"layer": "0"})
    cyc_b.add_blockref("LT_CYC_A", (0.0, 0.0), dxfattribs={"layer": "0"})

    msp = doc.modelspace()
    ins_outer = msp.add_blockref("STAIR_ASSEMBLY_WRAP", (0.0, 0.0), dxfattribs={"layer": "0"})
    msp.add_blockref("LT_CYC_A", (50000.0, 50000.0), dxfattribs={"layer": "0"})

    view = {"view_id": "F1", "storey_name": "首层", "bbox_mm": [-500.0, -500.0, 8000.0, 6000.0]}
    frame = {"transform_2d": _IDENT}
    storeys = [{"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0}]

    # Standalone single-view check: all 3 flights detected
    st_single, wells_single, finfos_single = detect_stairs_in_view(doc, view, frame, 0.0, 4500.0)
    assert len(finfos_single) == 3, f"expected 3 flights in detect_stairs_in_view, got {len(finfos_single)}"
    assert len(wells_single) == 1
    assert st_single

    # Cross-storey watertight mesh stair + railing check
    floor_entries = [{
        "view": view,
        "frame": frame,
        "storey_id": "F1",
        "storey_name": "首层",
        "z_bottom_mm": 0.0,
        "z_top_mm": 4500.0,
        "openings": [],
        "walls": [],
    }]
    st_map, well_map, rl_map = build_stairs_and_railings_across_storeys(doc, floor_entries)
    stairs_f1 = st_map["F1"]
    rails_f1 = rl_map["F1"]
    flights = [e for e in stairs_f1 if e["ifc_class"] == "IfcStairFlight"]
    landings = [e for e in stairs_f1 if e["ifc_class"] == "IfcSlab" and e.get("predefined_type") == "LANDING"]

    assert len(flights) == 3, f"expected 3 stair flights, got {len(flights)}: {[f['element_id'] for f in flights]}"
    assert len(landings) >= 2, f"expected >=2 landings for 3-flight stair, got {len(landings)}"
    assert len(well_map["F1"]) == 1

    # Flights climb monotonically from 0 -> 4500 mm
    z_spans = sorted((f["z_bottom_mm"], f["z_top_mm"]) for f in flights)
    assert z_spans[0][0] == pytest.approx(0.0, abs=1.0)
    assert z_spans[1][0] > z_spans[0][0] + 500.0
    assert z_spans[2][0] > z_spans[1][0] + 500.0
    assert z_spans[2][1] < 4500.0 and z_spans[2][1] > 3500.0

    # Every emitted stair/landing/railing element must have real non-empty DXF handles & pass P08
    all_elems = stairs_f1 + rails_f1
    for el in all_elems:
        handles = (el.get("provenance") or {}).get("handles") or []
        valid_h = [h for h in handles if isinstance(h, str) and h.strip() and h.strip().lower() != "none"]
        assert valid_h, f"missing handles on {el['element_id']}: {el.get('provenance')}"
        ipath = (el.get("provenance") or {}).get("insert_path") or []
        assert str(ins_outer.dxf.handle) in ipath, f"outer wrapper handle missing in insert_path on {el['element_id']}"

    normalize_provenance_for_p08(all_elems)
    audit = audit_batch_with_p08(all_elems, storeys)
    assert audit["missing_handle_count"] == 0, f"P08 missing handles: {audit}"
    assert audit["rejected_count"] == 0, f"P08 rejections: {audit}"

    # Export to IFC4 and independently verify 0 failed elements & positive watertight volume
    ifc_path = tmp_path / "three_flight_fstr.ifc"
    export_elements_to_ifc(all_elems, storeys, ifc_path, project_name="TEST_3FLIGHT")
    rep = verify_ifc_independent(ifc_path, expected_count=len(all_elems))
    assert rep["failed_element_count"] == 0, f"IFC verification failed: {rep['failed_elements']}"
    assert rep["valid_element_count"] == len(all_elems)
    assert rep["total_watertight_volume_m3"] > 0.0


def test_extract_stair_landing_elevations_from_sections_asymmetric_z_mid():
    """Test 2: Section view with storey marks 0.000 / 4.200 and asymmetric stair landing +1.800
    yields 1800.0 for F1 (not 2100.0), and drives stair mid-landing elevation."""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # Synthetic section view anchored at x=50000, y=0..4200
    msp.add_text("1-1剖面图", height=400.0, dxfattribs={"layer": "DIM_SYMB", "insert": (52000.0, -2000.0)})
    msp.add_text("楼梯剖面", height=300.0, dxfattribs={"layer": "TEXT", "insert": (52000.0, 2000.0)})
    msp.add_text("±0.000", height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (50000.0, 0.0)})
    msp.add_text("+1.800", height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (50000.0, 1800.0)})
    msp.add_text("+4.200", height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (50000.0, 4200.0)})
    # Noise: outdoor grade -0.300 & window sill +0.900(窗台) should NOT pollute landing elevation
    msp.add_text("-0.300", height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (50000.0, -300.0)})
    msp.add_text("+0.900(窗台)", height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (54000.0, 900.0)})

    # Plan view with a 2-flight stair on F1 (0..4200)
    for i in range(7):
        y = 1000.0 + i * 280.0
        msp.add_line((1000.0, y), (2200.0, y), dxfattribs={"layer": "STAIR"})
        msp.add_line((2400.0, y), (3600.0, y), dxfattribs={"layer": "STAIR"})
    msp.add_text("上", height=200.0, dxfattribs={"layer": "TEXT", "insert": (1600.0, 800.0)})

    storeys = [
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
        {"storey_id": "F2", "storey_name": "二层", "elevation_mm": 4200.0},
    ]
    landings_map = extract_stair_landing_elevations_from_sections(doc, storeys)
    assert "F1" in landings_map, f"expected F1 landing elevation, got {landings_map}"
    assert any(abs(z - 1800.0) <= 5.0 for z in landings_map["F1"]), f"expected 1800.0 in {landings_map['F1']}"
    assert not any(abs(z - 900.0) <= 5.0 for z in landings_map["F1"]), f"window sill leaked into {landings_map['F1']}"

    # Verify build_stairs_and_railings_across_storeys applies z_mid = 1800.0 to landing & railings
    floor_entries = [{
        "view": {"view_id": "F1", "storey_name": "首层", "bbox_mm": [0.0, 0.0, 6000.0, 5000.0]},
        "frame": {"transform_2d": _IDENT},
        "storey_id": "F1",
        "storey_name": "首层",
        "z_bottom_mm": 0.0,
        "z_top_mm": 4200.0,
        "openings": [],
        "walls": [],
    }]
    st_map, _, rl_map = build_stairs_and_railings_across_storeys(doc, floor_entries)
    landings = [e for e in st_map["F1"] if e["ifc_class"] == "IfcSlab" and e.get("predefined_type") == "LANDING"]
    assert len(landings) == 1
    assert landings[0]["z_top_mm"] == pytest.approx(1800.0, abs=1.0)
    assert landings[0]["z_bottom_mm"] == pytest.approx(1650.0, abs=1.0)
    land_rails = [r for r in rl_map["F1"] if r["provenance"]["source_type"] == "stair_landing_balustrade"]
    assert len(land_rails) == 1
    assert land_rails[0]["z_bottom_mm"] == pytest.approx(1800.0, abs=1.0)


def test_detect_free_slab_edge_railings_topological_and_anti_hallucination(tmp_path: Path):
    """Test 3: F2 balcony slab (6000x2000) walled on north, CAD railing on south, nothing on east/west.
    Emits watertight IfcRailing ONLY on south edge with real handle; zero phantom railings without CAD lines."""
    balcony_slab = box(0.0, 0.0, 6000.0, 2000.0)
    north_wall = {
        "element_id": "W-F2-N",
        "profile_mm": [[0.0, 1900.0], [6000.0, 1900.0], [6000.0, 2100.0], [0.0, 2100.0]],
        "thickness_mm": 200.0,
    }
    storey_f2 = {"storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 3600.0, "elevation_mm": 3600.0}
    cad_railing_lines = [
        ((100.0, 40.0), (5900.0, 40.0), "H_RAIL_SOUTH"),
        # A line right on top of the north wall must NOT produce a free-edge railing
        ((100.0, 1980.0), (5900.0, 1980.0), "H_RAIL_NORTH_WALLED"),
    ]

    rails = detect_free_slab_edge_railings(
        [balcony_slab],
        walls=[north_wall],
        openings=[],
        curtains=[],
        storey_info=storey_f2,
        rail_h_mm=1100.0,
        railing_lines_global=cad_railing_lines,
        existing_railings=[],
    )
    assert len(rails) == 1, f"expected exactly 1 south-edge railing, got {len(rails)}: {rails}"
    rl = rails[0]
    assert rl["ifc_class"] == "IfcRailing"
    assert rl["z_bottom_mm"] == pytest.approx(3600.0, abs=1.0)
    assert rl["z_top_mm"] == pytest.approx(4700.0, abs=1.0)
    assert rl["provenance"]["source_type"] == "free_slab_edge_railing"
    assert rl["provenance"]["handles"] == ["H_RAIL_SOUTH"]
    assert rl["evidence_tier"] == EVIDENCE_TIER_T2

    # Check position is along south edge (y near 0..80, x spanning ~100..5900), NOT north/east/west
    r_poly = Polygon(rl["profile_mm"])
    minx, miny, maxx, maxy = r_poly.bounds
    assert maxy < 200.0 and miny > -100.0
    assert (maxx - minx) >= 5500.0

    # Strict anti-hallucination: without railing_lines_global, ZERO phantom railings emitted
    no_cad_rails = detect_free_slab_edge_railings(
        [balcony_slab],
        walls=[north_wall],
        openings=[],
        curtains=[],
        storey_info=storey_f2,
        rail_h_mm=1100.0,
        railing_lines_global=None,
    )
    assert no_cad_rails == []

    # Ground floor exterior edge skipped (no drop-off)
    storey_f1 = {"storey_id": "F1", "storey_name": "首层", "z_bottom_mm": 0.0, "elevation_mm": 0.0}
    ground_rails = detect_free_slab_edge_railings(
        [balcony_slab],
        walls=[north_wall],
        openings=[],
        curtains=[],
        storey_info=storey_f1,
        rail_h_mm=1100.0,
        railing_lines_global=cad_railing_lines,
    )
    assert ground_rails == []

    # P08 audit + strict evidence policy + IFC4 watertight verification
    storeys = [{"storey_id": "F2", "storey_name": "二层", "elevation_mm": 3600.0}]
    normalize_provenance_for_p08(rails)
    assert rails[0]["evidence_tier"] == EVIDENCE_TIER_T2
    exp_strict, held_strict = apply_evidence_policy(rails, policy="strict")
    assert len(exp_strict) == 1 and held_strict == []
    audit = audit_batch_with_p08(rails, storeys)
    assert audit["missing_handle_count"] == 0 and audit["rejected_count"] == 0

    ifc_path = tmp_path / "free_edge_railing.ifc"
    export_elements_to_ifc(rails, storeys, ifc_path, project_name="TEST_FREE_EDGE_RAIL")
    rep = verify_ifc_independent(ifc_path, expected_count=1)
    assert rep["failed_element_count"] == 0
    assert rep["total_watertight_volume_m3"] > 0.0


def test_mif_nested_curtain_wall_dedup_embedded_windows_and_explicit_aggregation(tmp_path: Path):
    """Test 4:
    (a) MIF-encoded curtain wall layer inside nested INSERT block recalls IfcCurtainWall with real handles;
    (b) deduplicate_windows_in_curtain_walls drops overlapping embedded window, merges handles, keeps separate window;
    (c) build_curtain_wall_aggregate_from_parts exports & verifies cleanly with 0 failed elements."""
    # (a) MIF layer + nested block curtain wall recall
    doc = ezdxf.new("R2010")
    mif_curt_layer = _encode_gb18030_mif("玻璃幕墙")
    cw_blk = doc.blocks.new(name="CW_FACADE_BLK")
    cw_blk.add_line((0.0, 0.0), (4000.0, 0.0), dxfattribs={"layer": "0"})
    cw_blk.add_line((0.0, 150.0), (4000.0, 150.0), dxfattribs={"layer": "0"})

    msp = doc.modelspace()
    # Add >=10 direct walls so _maybe_flatten_sheet_msp stays in normal modelspace mode
    for i in range(12):
        msp.add_line((0.0, 4000.0 + i * 200.0), (500.0, 4000.0 + i * 200.0), dxfattribs={"layer": "A-WALL"})
    cw_ins = msp.add_blockref("CW_FACADE_BLK", (0.0, 0.0), dxfattribs={"layer": mif_curt_layer})

    view = {"view_id": "F1", "storey_name": "首层", "bbox_mm": [-500.0, -500.0, 9000.0, 8000.0]}
    frame = {"transform_2d": _IDENT}
    _, curtains = detect_openings_in_view(doc, view, frame, walls=[], z_bottom_mm=0.0, z_top_mm=3000.0)
    assert len(curtains) == 1, f"expected MIF nested curtain wall recall, got {curtains}"
    assert curtains[0]["ifc_class"] == "IfcCurtainWall"
    assert curtains[0]["provenance"]["handles"], "curtain wall lost DXF handles"
    assert str(cw_ins.dxf.handle) in (curtains[0]["provenance"].get("insert_path") or [])

    # (b) Embedded ordinary window deduplication + handle merging
    cw_elem = {
        "element_id": "CW-F1-001",
        "category": "window",
        "ifc_class": "IfcCurtainWall",
        "predefined_type": None,
        "storey_id": "F1",
        "storey_name": "首层",
        "geometry_type": "vertical_extrusion",
        "profile_mm": [[0.0, 0.0], [4000.0, 0.0], [4000.0, 150.0], [0.0, 150.0]],
        "z_bottom_mm": 0.0,
        "z_top_mm": 3000.0,
        "host_id": None,
        "parent_id": None,
        "provenance": {
            "file": "architecture.dxf",
            "view_id": "F1",
            "handles": ["CW_H1"],
            "source_type": "curtain_double_line",
        },
        "confidence": 0.75,
        "warnings": [],
    }
    embedded_win = {
        "element_id": "WN-F1-EMB",
        "category": "window",
        "ifc_class": "IfcWindow",
        "predefined_type": None,
        "storey_id": "F1",
        "storey_name": "首层",
        "geometry_type": "vertical_extrusion",
        "profile_mm": [[500.0, 45.0], [2000.0, 45.0], [2000.0, 105.0], [500.0, 105.0]],
        "z_bottom_mm": 900.0,
        "z_top_mm": 2400.0,
        "host_id": None,
        "parent_id": None,
        "provenance": {
            "file": "architecture.dxf",
            "view_id": "F1",
            "handles": ["WIN_EMB_H1"],
            "source_type": "vector_cluster",
        },
        "confidence": 0.7,
        "warnings": [],
    }
    separate_win = {
        "element_id": "WN-F1-SEP",
        "category": "window",
        "ifc_class": "IfcWindow",
        "predefined_type": None,
        "storey_id": "F1",
        "storey_name": "首层",
        "geometry_type": "vertical_extrusion",
        "profile_mm": [[6000.0, 45.0], [7500.0, 45.0], [7500.0, 105.0], [6000.0, 105.0]],
        "z_bottom_mm": 900.0,
        "z_top_mm": 2400.0,
        "host_id": None,
        "parent_id": None,
        "provenance": {
            "file": "architecture.dxf",
            "view_id": "F1",
            "handles": ["WIN_SEP_H1"],
            "source_type": "vector_cluster",
        },
        "confidence": 0.7,
        "warnings": [],
    }

    deduped = deduplicate_windows_in_curtain_walls([cw_elem, embedded_win, separate_win])
    ids = [e["element_id"] for e in deduped]
    assert "CW-F1-001" in ids
    assert "WN-F1-SEP" in ids
    assert "WN-F1-EMB" not in ids
    kept_cw = next(e for e in deduped if e["element_id"] == "CW-F1-001")
    assert "CW_H1" in kept_cw["provenance"]["handles"]
    assert "WIN_EMB_H1" in kept_cw["provenance"]["handles"]
    assert "WIN_SEP_H1" not in kept_cw["provenance"]["handles"]

    # (c) Optional explicit curtain-wall aggregation helper
    # Empty parts must NOT fabricate an orphan aggregate container
    no_parts = build_curtain_wall_aggregate_from_parts(kept_cw, [], [])
    assert len(no_parts) == 1 and no_parts[0]["geometry_type"] == "vertical_extrusion"

    explicit_members = [
        {
            "element_id": "CW-F1-001-M1",
            "profile_mm": [[0.0, 0.0], [80.0, 0.0], [80.0, 150.0], [0.0, 150.0]],
            "z_bottom_mm": 0.0,
            "z_top_mm": 3000.0,
            "provenance": {"handles": ["MULL_H1"]},
        },
        {
            "element_id": "CW-F1-001-M2",
            "profile_mm": [[3920.0, 0.0], [4000.0, 0.0], [4000.0, 150.0], [3920.0, 150.0]],
            "z_bottom_mm": 0.0,
            "z_top_mm": 3000.0,
            "provenance": {"handles": ["MULL_H2"]},
        },
    ]
    explicit_plates = [
        {
            "element_id": "CW-F1-001-P1",
            "profile_mm": [[80.0, 60.0], [3920.0, 60.0], [3920.0, 90.0], [80.0, 90.0]],
            "z_bottom_mm": 0.0,
            "z_top_mm": 3000.0,
            "provenance": {"handles": ["PLATE_H1"]},
        },
    ]
    agg_elems = build_curtain_wall_aggregate_from_parts(kept_cw, explicit_members, explicit_plates)
    assert len(agg_elems) == 4
    assert agg_elems[0]["geometry_type"] == "aggregate_container"
    assert agg_elems[0]["ifc_class"] == "IfcCurtainWall"
    assert {e["ifc_class"] for e in agg_elems[1:]} == {"IfcMember", "IfcPlate"}
    assert all(e["parent_id"] == "CW-F1-001" for e in agg_elems[1:])

    storeys = [{"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0}]
    normalize_provenance_for_p08(agg_elems)
    audit = audit_batch_with_p08(agg_elems, storeys)
    assert audit["missing_handle_count"] == 0
    assert audit["rejected_count"] == 0
    assert audit["aggregate_container_count"] == 1

    ifc_path = tmp_path / "curtain_explicit_agg.ifc"
    export_elements_to_ifc(agg_elems, storeys, ifc_path, project_name="TEST_CW_AGG")
    rep = verify_ifc_independent(ifc_path, expected_count=4)
    assert rep["failed_element_count"] == 0, f"IFC verification failed: {rep['failed_elements']}"
    assert rep["aggregate_container_count"] == 1
    assert rep["geometric_element_count"] == 3
    assert rep["valid_element_count"] == 4
    assert rep["total_watertight_volume_m3"] > 0.0


def test_lt01_block_english_up_dn_and_ground_atrium_void_railing_and_view_dedup():
    """Additional edge cases:
    - Nested '0'-layer block `LT01` with 'UP'/'DN' markers & MIF railing layer;
    - Ground floor slab skips exterior edges but protects >=500,000 mm² interior atrium void when CAD-backed;
    - detect_openings_in_view automatically wires deduplicate_windows_in_curtain_walls."""
    # 1. LT01 nested '0'-layer block with English 'UP' (F1) and 'DN' only (F2 top floor)
    doc = ezdxf.new("R2010")
    lt01 = doc.blocks.new(name="LT01")
    for i in range(6):
        y = i * 280.0
        lt01.add_line((0.0, y), (1200.0, y), dxfattribs={"layer": "0"})
        lt01.add_line((1400.0, y), (2600.0, y), dxfattribs={"layer": "0"})
    msp = doc.modelspace()
    msp.add_blockref("LT01", (1000.0, 1000.0), dxfattribs={"layer": "0"})
    msp.add_text("UP", height=200.0, dxfattribs={"layer": "0", "insert": (1600.0, 800.0)})
    # MIF-encoded Chinese railing layer
    mif_rail_layer = _encode_gb18030_mif("栏杆")
    msp.add_line((5000.0, 1000.0), (7000.0, 1000.0), dxfattribs={"layer": mif_rail_layer})

    # Top floor F2 shifted +20000 in X, with 'DN' only -> stops climbing
    msp.add_blockref("LT01", (21000.0, 1000.0), dxfattribs={"layer": "0"})
    msp.add_text("DN", height=200.0, dxfattribs={"layer": "0", "insert": (23000.0, 800.0)})

    entries = [
        {
            "view": {"view_id": "F1", "storey_name": "首层", "bbox_mm": [0.0, 0.0, 9000.0, 5000.0]},
            "frame": {"transform_2d": _IDENT},
            "storey_id": "F1", "storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 3600.0,
            "openings": [], "walls": [],
        },
        {
            "view": {"view_id": "F2", "storey_name": "二层", "bbox_mm": [20000.0, 0.0, 29000.0, 5000.0]},
            "frame": {"transform_2d": [[1.0, 0.0, -20000.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
            "storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 3600.0, "z_top_mm": 7200.0,
            "openings": [], "walls": [],
        },
    ]
    st_map, well_map, rl_map = build_stairs_and_railings_across_storeys(doc, entries)
    assert len([e for e in st_map["F1"] if e["ifc_class"] == "IfcStairFlight"]) == 2
    assert st_map["F2"] == [] and len(well_map["F2"]) == 1
    assert any(r["provenance"]["source_type"] == "railing_layer_line" for r in rl_map["F1"])

    # 2. Ground floor with >=500,000 mm² interior atrium void (2000x2000 = 4,000,000 mm²)
    outer_ring = [(0.0, 0.0), (10000.0, 0.0), (10000.0, 10000.0), (0.0, 10000.0)]
    atrium_hole = [(4000.0, 4000.0), (6000.0, 4000.0), (6000.0, 6000.0), (4000.0, 6000.0)]
    slab_with_atrium = Polygon(outer_ring, [atrium_hole])
    cad_lines = [
        ((4000.0, 4020.0), (6000.0, 4020.0), "H_ATRIUM_SOUTH"),
        ((0.0, 20.0), (10000.0, 20.0), "H_EXTERIOR_GROUND"),
    ]
    f1_rails = detect_free_slab_edge_railings(
        [slab_with_atrium], walls=[], openings=[], curtains=[],
        storey_info={"storey_id": "F1", "storey_name": "首层", "z_bottom_mm": 0.0},
        railing_lines_global=cad_lines,
    )
    assert len(f1_rails) == 1
    assert f1_rails[0]["provenance"]["handles"] == ["H_ATRIUM_SOUTH"]

    # 3. detect_openings_in_view wires deduplicate_windows_in_curtain_walls automatically
    doc_cw = ezdxf.new("R2010")
    msp_cw = doc_cw.modelspace()
    for i in range(12):
        msp_cw.add_line((0.0, 6000.0 + i * 200.0), (500.0, 6000.0 + i * 200.0), dxfattribs={"layer": "A-WALL"})
    # Double-line curtain wall along y=0..150, x=0..4000
    msp_cw.add_line((0.0, 0.0), (4000.0, 0.0), dxfattribs={"layer": "A-CURT"})
    msp_cw.add_line((0.0, 150.0), (4000.0, 150.0), dxfattribs={"layer": "A-CURT"})
    # Embedded vector window inside curtain wall at x=500..2000, y=45..105
    w_line_1 = msp_cw.add_line((500.0, 45.0), (2000.0, 45.0), dxfattribs={"layer": "A-WIND"})
    msp_cw.add_line((500.0, 105.0), (2000.0, 105.0), dxfattribs={"layer": "A-WIND"})
    msp_cw.add_text("C1518", height=200.0, dxfattribs={"layer": "A-WIND-TEXT", "insert": (1250.0, 300.0)})
    # Separate vector window outside curtain wall at x=6000..7500, y=45..105
    msp_cw.add_line((6000.0, 45.0), (7500.0, 45.0), dxfattribs={"layer": "A-WIND"})
    msp_cw.add_line((6000.0, 105.0), (7500.0, 105.0), dxfattribs={"layer": "A-WIND"})
    msp_cw.add_text("C1518", height=200.0, dxfattribs={"layer": "A-WIND-TEXT", "insert": (6750.0, 300.0)})

    dw_out, cw_out = detect_openings_in_view(
        doc_cw,
        {"view_id": "F1", "storey_name": "首层", "bbox_mm": [-500.0, -500.0, 9000.0, 9000.0]},
        {"transform_2d": _IDENT},
        walls=[],
        z_bottom_mm=0.0,
        z_top_mm=3000.0,
    )
    assert len(cw_out) == 1
    assert len(dw_out) == 1, f"embedded window should be deduplicated, remaining={dw_out}"
    assert dw_out[0]["center_mm"][0] > 5000.0
    assert str(w_line_1.dxf.handle) in cw_out[0]["provenance"]["handles"]

