# -*- coding: utf-8 -*-
"""Wave 2 Track B TDD tests: multi-candidate boundary interval competition
for `detect_free_slab_edge_railings` (pure synthetic geometry, zero case hardcoding)."""

from __future__ import annotations

import pytest
from shapely.geometry import Polygon, box

from cad2bim.elements.stair_railing_detector import detect_free_slab_edge_railings


def _rect_profile(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def test_boundary_competition_deducts_wall_curtain_and_existing_railing():
    """Scenario 1:
    6000 mm drop-off south edge [0, 6000]:
      - [0, 2000] occupied by a wall (including thick wall tolerance);
      - [2000, 4000] occupied by a curtain wall;
      - [4000, 6000] backed by a parallel CAD railing line -> emits 1 railing strictly in [4000, 6000]
        with `boundary_competition` audit provenance.
      - When [4000, 6000] already has an `existing_railing` -> emits 0 railings (zero duplication).
    """
    slab = box(0.0, 0.0, 6000.0, 3000.0)
    storey_f2 = {"storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 3600.0, "elevation_mm": 3600.0}

    wall_front = {
        "element_id": "W-F2-001",
        "ifc_class": "IfcWall",
        "profile_mm": _rect_profile(0.0, -100.0, 2000.0, 100.0),
        "thickness_mm": 200.0,
        "z_bottom_mm": 3600.0,
        "z_top_mm": 7200.0,
    }
    # A high lintel wall above [4000, 6000] (z=6400..7200) does NOT cover [3600, 4200] -> must NOT deduct
    wall_lintel_above = {
        "element_id": "W-F2-LINTEL",
        "ifc_class": "IfcWall",
        "profile_mm": _rect_profile(4000.0, -100.0, 6000.0, 100.0),
        "thickness_mm": 200.0,
        "z_bottom_mm": 6400.0,
        "z_top_mm": 7200.0,
    }
    curtain_mid = {
        "element_id": "CW-F2-001",
        "ifc_class": "IfcCurtainWall",
        "profile_mm": _rect_profile(2000.0, -75.0, 4000.0, 75.0),
        "z_bottom_mm": 3600.0,
        "z_top_mm": 6600.0,
    }
    cad_lines = [
        ((0.0, 40.0), (6000.0, 40.0), "H_CAD_FULL_EDGE"),
    ]

    rails = detect_free_slab_edge_railings(
        [slab],
        walls=[wall_front, wall_lintel_above],
        openings=[],
        curtains=[curtain_mid],
        storey_info=storey_f2,
        rail_h_mm=1100.0,
        railing_lines_global=cad_lines,
        existing_railings=[],
    )
    assert len(rails) == 1, f"expected 1 railing on [4000, 6000], got {len(rails)}: {rails}"
    rl = rails[0]
    minx, miny, maxx, maxy = Polygon(rl["profile_mm"]).bounds
    assert minx == pytest.approx(4000.0, abs=25.0)
    assert maxx == pytest.approx(6000.0, abs=25.0)
    assert -100.0 <= miny <= 100.0 and 0.0 <= maxy <= 150.0
    assert rl["provenance"]["handles"] == ["H_CAD_FULL_EDGE"]

    bc = rl["provenance"].get("boundary_competition")
    assert isinstance(bc, dict), f"missing boundary_competition provenance: {rl['provenance']}"
    assert bc["raw_edge_len_mm"] == pytest.approx(6000.0, abs=1.0)
    assert bc["deducted_by_wall_mm"] == pytest.approx(2000.0, abs=5.0)
    assert bc["deducted_by_curtain_mm"] == pytest.approx(2000.0, abs=5.0)
    assert bc["deducted_by_existing_railing_mm"] == pytest.approx(0.0, abs=1.0)
    assert bc["cad_line_overlap_mm"] == pytest.approx(2000.0, abs=5.0)

    # Now add an existing railing covering [4000, 6000] within normal <= 350 mm -> 0 new railings
    existing_rl = {
        "element_id": "RL-F2-EXIST",
        "ifc_class": "IfcRailing",
        "profile_mm": _rect_profile(4000.0, 120.0, 6000.0, 200.0),
        "z_bottom_mm": 3600.0,
        "z_top_mm": 4700.0,
    }
    rails_dedup = detect_free_slab_edge_railings(
        [slab],
        walls=[wall_front],
        openings=[],
        curtains=[curtain_mid],
        storey_info=storey_f2,
        rail_h_mm=1100.0,
        railing_lines_global=cad_lines,
        existing_railings=[existing_rl],
    )
    assert rails_dedup == [], f"expected 0 railings when existing railing covers [4000, 6000], got {rails_dedup}"


def test_boundary_competition_preserves_door_passage_and_clips_to_cad_line():
    """Scenario 2:
    4000 mm free edge [0, 4000] has a 1000 mm floor-level balcony door at [1200, 2200].
    - Floor-level door passage [1200, 2200] MUST remain completely clear;
    - A high-sill window (z_bottom = z_floor + 900) on [2200, 4000] is NOT a floor passage;
    - CAD railing line covers ONLY [300, 900] (600 mm) on the left sub-interval [0, 1200]:
      output railing is strictly clipped to [300, 900] (600 mm), NEVER stretched to 1200 mm or 4000 mm!
    """
    slab = box(0.0, 0.0, 4000.0, 2500.0)
    storey_f2 = {"storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 3600.0, "elevation_mm": 3600.0}

    balcony_door = {
        "element_id": "DR-F2-BALC",
        "category": "door",
        "ifc_class": "IfcDoor",
        "profile_mm": _rect_profile(1200.0, -80.0, 2200.0, 80.0),
        "z_bottom_mm": 3600.0,
        "z_top_mm": 5700.0,
    }
    high_sill_window = {
        "element_id": "WN-F2-HIGH",
        "category": "window",
        "ifc_class": "IfcWindow",
        "profile_mm": _rect_profile(2600.0, -80.0, 3600.0, 80.0),
        "z_bottom_mm": 4500.0,  # sill = 900 mm > 200 mm -> not a floor passage
        "z_top_mm": 6000.0,
    }
    # Part A: CAD line only covers 600 mm [300, 900] on left sub-interval [0, 1200]
    cad_lines_partial = [
        ((300.0, 30.0), (900.0, 30.0), "H_CAD_600"),
    ]
    rails_partial = detect_free_slab_edge_railings(
        [slab],
        walls=[],
        openings=[balcony_door, high_sill_window],
        curtains=[],
        storey_info=storey_f2,
        rail_h_mm=1100.0,
        railing_lines_global=cad_lines_partial,
        existing_railings=[],
    )
    assert len(rails_partial) == 1, f"expected 1 clipped 600 mm railing, got {rails_partial}"
    minx, _, maxx, _ = Polygon(rails_partial[0]["profile_mm"]).bounds
    assert minx == pytest.approx(300.0, abs=10.0)
    assert maxx == pytest.approx(900.0, abs=10.0)
    assert (maxx - minx) == pytest.approx(600.0, abs=15.0)
    assert rails_partial[0]["provenance"]["boundary_competition"]["cad_line_overlap_mm"] == pytest.approx(600.0, abs=5.0)

    # Part B: Full-edge CAD line [0, 4000] crosses the door -> door [1200, 2200] MUST stay clear,
    # while high-sill window on [2200, 4000] does NOT punch a floor-passage hole!
    cad_lines_full = [
        ((0.0, 30.0), (4000.0, 30.0), "H_CAD_FULL"),
    ]
    rails_full = detect_free_slab_edge_railings(
        [slab],
        walls=[],
        openings=[balcony_door, high_sill_window],
        curtains=[],
        storey_info=storey_f2,
        rail_h_mm=1100.0,
        railing_lines_global=cad_lines_full,
        existing_railings=[],
    )
    assert len(rails_full) == 2, f"expected 2 railings flanking the door passage, got {rails_full}"
    spans = sorted((Polygon(r["profile_mm"]).bounds[0], Polygon(r["profile_mm"]).bounds[2]) for r in rails_full)
    # Left segment [0, 1200], right segment [2200, 4000]; door [1200, 2200] is untouched
    assert spans[0][0] == pytest.approx(0.0, abs=10.0)
    assert spans[0][1] == pytest.approx(1200.0, abs=10.0)
    assert spans[1][0] == pytest.approx(2200.0, abs=10.0)
    assert spans[1][1] == pytest.approx(4000.0, abs=10.0)
    door_poly = box(1205.0, -500.0, 2195.0, 500.0)
    for r in rails_full:
        assert not Polygon(r["profile_mm"]).intersects(door_poly), "railing must not cross floor-level door passage"


def test_perpendicular_or_interior_line_does_not_trigger_free_edge_railing():
    """Scenario 3:
    (a) A perpendicular line crossing a free slab edge or an angled/short stray line must NOT trigger a railing;
    (b) An interior seam between two adjacent slabs (slab exists on BOTH +350 mm and -350 mm sides)
        must NOT trigger a free-edge railing even when a parallel CAD line runs along the seam;
    (c) A 300 mm-thick closed solid parapet strip box must NOT trigger a thin free-edge railing.
    """
    storey_f2 = {"storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 3600.0, "elevation_mm": 3600.0}

    # (a) Perpendicular crossing lines & too-short stub (< 50% of 3000 mm edge)
    slab_single = box(0.0, 0.0, 3000.0, 2500.0)
    bad_cad_lines = [
        # Perpendicular line crossing south edge y=0 at x=1500
        ((1500.0, -500.0), (1500.0, 500.0), "H_PERP"),
        # 45-degree oblique line
        ((1000.0, -200.0), (1800.0, 600.0), "H_OBLIQUE"),
        # Short stray parallel tick (350 mm < max(400, 0.5*3000))
        ((200.0, 30.0), (550.0, 30.0), "H_SHORT_STUB"),
        # Far parallel line (normal offset 300 mm > 220 mm)
        ((100.0, 300.0), (2900.0, 300.0), "H_FAR_PARALLEL"),
    ]
    rails_bad = detect_free_slab_edge_railings(
        [slab_single],
        walls=[],
        openings=[],
        curtains=[],
        storey_info=storey_f2,
        rail_h_mm=1100.0,
        railing_lines_global=bad_cad_lines,
    )
    assert rails_bad == [], f"perpendicular/oblique/short/far lines should emit 0 railings, got {rails_bad}"

    # (b) Two slabs separated by a 20 mm expansion joint at x=4000..4020 -> both ±350 mm inside slabs
    slab_left = box(0.0, 0.0, 4000.0, 3000.0)
    slab_right = box(4020.0, 0.0, 8000.0, 3000.0)
    seam_cad_lines = [
        ((4010.0, 100.0), (4010.0, 2900.0), "H_SEAM_LINE"),
    ]
    rails_seam = detect_free_slab_edge_railings(
        [slab_left, slab_right],
        walls=[],
        openings=[],
        curtains=[],
        storey_info=storey_f2,
        rail_h_mm=1100.0,
        railing_lines_global=seam_cad_lines,
    )
    assert rails_seam == [], f"interior slab seam should emit 0 railings, got {rails_seam}"

    # (c) 300 mm wide solid parapet box sharing one polyline handle along south edge
    solid_parapet_box = [
        ((100.0, 0.0), (2900.0, 0.0), "H_SOLID_PARAPET"),
        ((2900.0, 0.0), (2900.0, 300.0), "H_SOLID_PARAPET"),
        ((2900.0, 300.0), (100.0, 300.0), "H_SOLID_PARAPET"),
        ((100.0, 300.0), (100.0, 0.0), "H_SOLID_PARAPET"),
    ]
    rails_parapet = detect_free_slab_edge_railings(
        [slab_single],
        walls=[],
        openings=[],
        curtains=[],
        storey_info=storey_f2,
        rail_h_mm=1100.0,
        railing_lines_global=solid_parapet_box,
    )
    assert rails_parapet == [], f"300 mm solid parapet box should not produce thin IfcRailing, got {rails_parapet}"


def test_ground_floor_exterior_edge_not_treated_as_high_dropoff():
    """Scenario 4:
    Ground floor (z=0.0, F1 or generic L1 with |z|<=150 mm) exterior perimeter line
    is NOT treated as a high drop-off railing, whereas elevated F2 (z=3900 mm) balcony edge
    with parallel CAD railing line accurately emits a railing.
    """
    slab = box(0.0, 0.0, 5000.0, 2000.0)
    north_wall = {
        "element_id": "W-N",
        "ifc_class": "IfcWall",
        "profile_mm": _rect_profile(0.0, 1900.0, 5000.0, 2100.0),
        "thickness_mm": 200.0,
    }
    cad_lines = [
        ((100.0, 40.0), (4900.0, 40.0), "H_BALC_SOUTH"),
    ]

    # Ground floor F1 (z=0.0)
    f1_rails = detect_free_slab_edge_railings(
        [slab],
        walls=[north_wall],
        openings=[],
        curtains=[],
        storey_info={"storey_id": "F1", "storey_name": "首层", "z_bottom_mm": 0.0},
        rail_h_mm=1100.0,
        railing_lines_global=cad_lines,
    )
    assert f1_rails == []

    # Generic ground storey with |z_floor| <= 150 mm (even without 'F1' id)
    g0_rails = detect_free_slab_edge_railings(
        [slab],
        walls=[north_wall],
        openings=[],
        curtains=[],
        storey_info={"storey_id": "L0", "storey_name": "底层", "z_bottom_mm": 100.0},
        rail_h_mm=1100.0,
        railing_lines_global=cad_lines,
    )
    assert g0_rails == []

    # Elevated F2 (z=3900.0) -> emits exactly 1 south balcony railing
    f2_rails = detect_free_slab_edge_railings(
        [slab],
        walls=[north_wall],
        openings=[],
        curtains=[],
        storey_info={"storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 3900.0},
        rail_h_mm=1100.0,
        railing_lines_global=cad_lines,
    )
    assert len(f2_rails) == 1
    rl = f2_rails[0]
    assert rl["z_bottom_mm"] == pytest.approx(3900.0, abs=1.0)
    assert rl["z_top_mm"] == pytest.approx(5000.0, abs=1.0)
    assert rl["provenance"]["handles"] == ["H_BALC_SOUTH"]
    minx, miny, maxx, maxy = Polygon(rl["profile_mm"]).bounds
    assert minx == pytest.approx(100.0, abs=10.0)
    assert maxx == pytest.approx(4900.0, abs=10.0)
    assert maxy < 150.0


def test_thick_wall_offset_deduction_and_double_line_thin_railing_preserved():
    """Scenario 5:
    - A thick shear wall (thickness=400 mm) offset inward with centerline at 320 mm (face at 120 mm <= max(280, 0.5*400+140)=340 mm)
      still deducts its interval along the slab edge;
    - A genuine 60 mm-spaced thin double-line CAD railing on the remaining free sub-interval is preserved
      and merged with both real handles intact.
    """
    slab = box(0.0, 0.0, 5000.0, 3000.0)
    storey_f3 = {"storey_id": "F3", "storey_name": "三层", "z_bottom_mm": 7200.0}
    thick_wall = {
        "element_id": "W-F3-THICK",
        "ifc_class": "IfcWall",
        "profile_mm": _rect_profile(0.0, 120.0, 2000.0, 520.0),
        "thickness_mm": 400.0,
        "z_bottom_mm": 7200.0,
        "z_top_mm": 10800.0,
    }
    cad_lines = [
        ((2000.0, 20.0), (5000.0, 20.0), "H_THIN_A"),
        ((2000.0, 80.0), (5000.0, 80.0), "H_THIN_B"),
    ]
    rails = detect_free_slab_edge_railings(
        [slab],
        walls=[thick_wall],
        openings=[],
        curtains=[],
        storey_info=storey_f3,
        rail_h_mm=1100.0,
        railing_lines_global=cad_lines,
    )
    assert len(rails) == 1
    rl = rails[0]
    minx, _, maxx, _ = Polygon(rl["profile_mm"]).bounds
    assert minx == pytest.approx(2000.0, abs=15.0)
    assert maxx == pytest.approx(5000.0, abs=15.0)
    assert set(rl["provenance"]["handles"]) == {"H_THIN_A", "H_THIN_B"}
    bc = rl["provenance"]["boundary_competition"]
    assert bc["deducted_by_wall_mm"] == pytest.approx(2000.0, abs=5.0)
    assert bc["cad_line_overlap_mm"] == pytest.approx(3000.0, abs=5.0)
