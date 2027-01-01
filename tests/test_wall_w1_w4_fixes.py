# -*- coding: utf-8 -*-
"""
Unit & regression tests for Batch-1 cross-building Wall W1-W4 fixes:
- W1: Step/tread ladder rejection (>=4 equal-pitch lines on WALL layer) & enclosed air-cavity rejection
      (both faces already consumed on opposite sides -> pipe shafts / exhaust flues never plugged solid),
      while preserving legitimate stepped-thickness walls.
- W2: Unhosted/gap opening infill inherits true flanking collinear wall thickness (e.g. 250 mm instead
      of fallback 200 mm) and consolidates cleanly with flanking piers.
- W3: Layer-agnostic perimeter-guided roof parapet recovery (0+WALL, WINDOW, 300 mm coping cap snapped
      coaxially to underlying 200 mm exterior wall) + overhanging <=105 mm eave rejection + >=350 mm
      interior drainage gutter rejection (while preserving real >=350 mm supported penthouse walls).
- W4: Open-roof isolated thin (<=125 mm) exhaust/vent flue box filtering on partial-penthouse M1 storeys,
      while preserving penthouse walls under cap slabs and thick >=180 mm structural/machine-room walls.
"""

from __future__ import annotations

import ezdxf
from shapely.geometry import Polygon

from cad2bim.elements.opening_detector import apply_openings_to_walls
from cad2bim.elements.wall_detector import (
    detect_walls_in_view,
    refine_and_recover_rf_parapet_walls,
)
from cad2bim.elements.wall_rebuilder import consolidate_walls_with_openings
from cad2bim.pipeline_v01 import _filter_open_roof_vent_flue_walls


def _identity_frame() -> dict:
    return {"transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]}


def _view(vid: str = "F1", bbox=(0.0, 0.0, 50000.0, 50000.0)) -> dict:
    return {"view_id": vid, "storey_name": vid, "bbox_mm": list(bbox)}


def _rect_wall(
    eid: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    thick: float,
    zb: float = 0.0,
    zt: float = 3900.0,
    storey_id: str = "F1",
) -> dict:
    horiz = abs(x1 - x0) >= abs(y1 - y0)
    if horiz:
        ym = 0.5 * (y0 + y1)
        cl = [[min(x0, x1), ym], [max(x0, x1), ym]]
        ln = abs(x1 - x0)
    else:
        xm = 0.5 * (x0 + x1)
        cl = [[xm, min(y0, y1)], [xm, max(y0, y1)]]
        ln = abs(y1 - y0)
    return {
        "element_id": eid,
        "category": "wall",
        "ifc_class": "IfcWall",
        "predefined_type": None,
        "storey_id": storey_id,
        "storey_name": storey_id,
        "geometry_type": "vertical_extrusion",
        "profile_mm": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        "centerline_mm": cl,
        "thickness_mm": thick,
        "length_mm": ln,
        "z_bottom_mm": zb,
        "z_top_mm": zt,
        "provenance": {
            "file": "architecture.dxf",
            "view_id": storey_id,
            "handles": [f"H_{eid}"],
            "source_type": "computed_double_line",
            "source_detail": "computed_double_line",
        },
        "evidence_tier": "T1_EXPLICIT",
    }


def test_w1_rejects_step_ladder_and_pipe_shaft_cavity_while_keeping_stepped_wall():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # 1. Stair-tread ladder: 5 parallel lines spaced 280 mm on layer WALL (must produce 0 walls!)
    for k in range(5):
        y = 1000.0 + k * 280.0
        msp.add_line((1000.0, y), (2440.0, y), dxfattribs={"layer": "WALL"})

    # 2. Hollow exhaust/pipe shaft: two 100 mm walls enclosing a 300 mm air cavity
    #    y=5000..5100 (100mm wall), y=5100..5400 (300mm AIR CAVITY - must NOT be plugged!), y=5400..5500 (100mm wall)
    msp.add_line((5000.0, 5000.0), (6400.0, 5000.0), dxfattribs={"layer": "WALL"})
    msp.add_line((5000.0, 5100.0), (6400.0, 5100.0), dxfattribs={"layer": "WALL"})
    msp.add_line((5000.0, 5400.0), (6400.0, 5400.0), dxfattribs={"layer": "WALL"})
    msp.add_line((5000.0, 5500.0), (6400.0, 5500.0), dxfattribs={"layer": "WALL"})

    # 3. Legitimate stepped-thickness continuous wall: outer face x=10000..18000 (y=10000),
    #    inner face 200mm on [10000..14000] and 240mm on [14000..18000] -> BOTH segments MUST survive!
    msp.add_line((10000.0, 10000.0), (18000.0, 10000.0), dxfattribs={"layer": "WALL"})
    msp.add_line((10000.0, 10200.0), (14000.0, 10200.0), dxfattribs={"layer": "WALL"})
    msp.add_line((14000.0, 10240.0), (18000.0, 10240.0), dxfattribs={"layer": "WALL"})

    walls, _ = detect_walls_in_view(doc, _view("F1", (0, 0, 25000, 15000)), _identity_frame(), 0.0, 3900.0)
    # Zero 280mm ladder walls
    assert not any(abs(w["thickness_mm"] - 280.0) <= 5.0 for w in walls)
    # Zero 300mm air-cavity plugs; exactly two 100mm shaft walls
    shaft_walls = [w for w in walls if 4900.0 <= w["centerline_mm"][0][1] <= 5600.0]
    assert len(shaft_walls) == 2
    assert all(abs(w["thickness_mm"] - 100.0) <= 1.0 for w in shaft_walls)
    # Both stepped-thickness wall segments preserved (200 mm + 240 mm)
    stepped_walls = [w for w in walls if w["centerline_mm"][0][1] >= 9900.0]
    assert sorted(round(w["thickness_mm"]) for w in stepped_walls) == [200, 240]


def test_w2_unhosted_gap_opening_inherits_flanking_250mm_thickness_and_consolidates():
    w_l = _rect_wall("W-F1-062", 0.0, 0.0, 3000.0, 250.0, 250.0, 0.0, 3900.0)
    w_r = _rect_wall("W-F1-095", 4200.0, 0.0, 4450.0, 250.0, 250.0, 0.0, 3900.0)
    # Door in CAD wall gap (width 1170 mm, 15 mm jamb clearance each side) with unhosted default 200 mm!
    door = {
        "element_id": "DW-F1-028",
        "category": "door",
        "ifc_class": "IfcDoor",
        "storey_id": "F1",
        "storey_name": "F1",
        "geometry_type": "vertical_extrusion",
        "center_mm": [3600.0, 125.0],
        "width_mm": 1170.0,
        "height_mm": 2700.0,
        "thickness_mm": 60.0,
        "host_thickness_mm": 200.0,
        "angle_rad": 0.0,
        "profile_mm": [[3015.0, 95.0], [4185.0, 95.0], [4185.0, 155.0], [3015.0, 155.0]],
        "void_profile_mm": [[3015.0, 25.0], [4185.0, 25.0], [4185.0, 225.0], [3015.0, 225.0]],
        "z_bottom_mm": 0.0,
        "z_top_mm": 2700.0,
        "host_id": None,
        "provenance": {
            "file": "architecture.dxf",
            "view_id": "F1",
            "handles": ["HD1"],
            "code": "M1227",
            "field_evidence": {"host_wall": {"value": None, "source": "unhosted", "tier": "T3"}},
        },
    }

    voided = apply_openings_to_walls([w_l, w_r], [door], 0.0, 3900.0)
    lintels = [w for w in voided if (w.get("provenance") or {}).get("sub_role") == "lintel"]
    assert len(lintels) == 1
    assert lintels[0]["thickness_mm"] == 250.0
    assert door["host_thickness_mm"] == 250.0

    # And now wall_rebuilder consolidates all 3 pieces into 1 clean 250 mm whole wall!
    consolidated, audit, _ = consolidate_walls_with_openings(voided + [door])
    final_walls = [e for e in consolidated if e["category"] == "wall"]
    assert len(final_walls) == 1
    assert final_walls[0]["thickness_mm"] == 250.0
    assert audit["jamb_clearance_sealed_count"] == 2
    assert audit["max_elevation_sym_diff_mm2"] == 0.0


def test_w3_rf_parapet_recovers_cross_layer_coping_and_drops_eave_and_gutter():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # Below-floor F5 exterior walls: 200 mm perimeter box x=[0..20000], y=[0..10000]
    below_walls = [
        _rect_wall("W-F5-S", -100.0, -100.0, 20100.0, 100.0, 200.0, 15000.0, 18600.0, "F5"),
        _rect_wall("W-F5-N", -100.0, 9900.0, 20100.0, 10100.0, 200.0, 15000.0, 18600.0, "F5"),
        _rect_wall("W-F5-W", -100.0, 100.0, 100.0, 9900.0, 200.0, 15000.0, 18600.0, "F5"),
        _rect_wall("W-F5-E", 19900.0, 100.0, 20100.0, 9900.0, 200.0, 15000.0, 18600.0, "F5"),
    ]

    # RF drawing:
    # 1. South parapet split across layer '0' (y=-100) + layer 'WALL' (y=+100) -> 200 mm!
    msp.add_line((0.0, -100.0), (20000.0, -100.0), dxfattribs={"layer": "0"})
    msp.add_line((0.0, 100.0), (20000.0, 100.0), dxfattribs={"layer": "WALL"})
    # 2. Interior 400 mm gutter on WALL (y=100..500) -> MUST be filtered!
    msp.add_line((0.0, 500.0), (20000.0, 500.0), dxfattribs={"layer": "WALL"})
    # 3. Overhanging 80 mm eave outside south wall (y=-700..-620) -> MUST be filtered!
    msp.add_line((-600.0, -700.0), (20600.0, -700.0), dxfattribs={"layer": "WALL"})
    msp.add_line((-600.0, -620.0), (20600.0, -620.0), dxfattribs={"layer": "WALL"})
    # 4. North parapet drawn as 300 mm coping cap on layer 'W-屋顶' (y=9800..10100) -> recovered & snapped to 200 mm!
    msp.add_line((0.0, 9800.0), (20000.0, 9800.0), dxfattribs={"layer": "W-屋顶"})
    msp.add_line((0.0, 10100.0), (20000.0, 10100.0), dxfattribs={"layer": "W-屋顶"})
    # 5. East parapet drawn on layer 'WINDOW' (x=19900..20100) -> recovered at 200 mm!
    msp.add_line((19900.0, 100.0), (19900.0, 9900.0), dxfattribs={"layer": "WINDOW"})
    msp.add_line((20100.0, 100.0), (20100.0, 9900.0), dxfattribs={"layer": "WINDOW"})
    # 6. Stray double-line outside building on layer 'WINDOW' (x=28000..28200) -> MUST NOT be recovered!
    msp.add_line((28000.0, 0.0), (28000.0, 8000.0), dxfattribs={"layer": "WINDOW"})
    msp.add_line((28200.0, 0.0), (28200.0, 8000.0), dxfattribs={"layer": "WINDOW"})
    # 7. Interior partition double-line on layer '0' (x=10000..10200, aligned with an interior below-wall)
    #    -> MUST NOT be recovered as an exterior parapet!
    below_with_interior = below_walls + [
        _rect_wall("W-F5-INT", 9900.0, 100.0, 10100.0, 9900.0, 200.0, 15000.0, 18600.0, "F5"),
    ]
    msp.add_line((9900.0, 500.0), (9900.0, 9500.0), dxfattribs={"layer": "0"})
    msp.add_line((10100.0, 500.0), (10100.0, 9500.0), dxfattribs={"layer": "0"})

    rf_v = _view("RF", (-2000.0, -2000.0, 32000.0, 15000.0))
    raw_rf_walls, _ = detect_walls_in_view(doc, rf_v, _identity_frame(), 18600.0, 19900.0)
    # Before W3: raw WALL-layer detection produced the 80mm eave + 400mm gutter!
    assert any(abs(w["thickness_mm"] - 80.0) <= 1.0 for w in raw_rf_walls)
    assert any(abs(w["thickness_mm"] - 400.0) <= 1.0 for w in raw_rf_walls)

    refined = refine_and_recover_rf_parapet_walls(
        doc, rf_v, _identity_frame(), raw_rf_walls, below_with_interior, 18600.0, 19900.0
    )
    # 80 mm eave, 400 mm gutter, stray outer pair, AND interior partition line all excluded;
    # exactly 3 true 200 mm exterior perimeter parapets recovered!
    assert not any(w["thickness_mm"] <= 105.0 for w in refined)
    assert not any(w["thickness_mm"] >= 350.0 for w in refined)
    assert len(refined) == 3
    assert all(abs(w["thickness_mm"] - 200.0) <= 1.0 for w in refined)
    assert all(max(p[0] for p in w["profile_mm"]) <= 20200.0 for w in refined)
    assert not any(9000.0 <= min(p[0] for p in w["profile_mm"]) <= 11000.0 and max(p[0] for p in w["profile_mm"]) <= 11000.0 for w in refined)


def test_w4_filters_open_roof_m1_exhaust_flue_boxes_while_keeping_penthouse_walls():
    # M1 floor slab covering 50m x 20m, localized penthouse cap covering only 10m x 8m (< 55%)
    slabs = [
        {
            "element_id": "S-M1-FLOOR", "category": "slab", "ifc_class": "IfcSlab", "storey_id": "M1",
            "profile_mm": [[0, 0], [50000, 0], [50000, 20000], [0, 20000]],
            "z_bottom_mm": 28350.0, "z_top_mm": 28450.0,
        },
        {
            "element_id": "S-M1-CAP-1", "category": "slab", "ifc_class": "IfcSlab", "storey_id": "RF",
            "profile_mm": [[5000, 0], [15000, 0], [15000, 8000], [5000, 8000]],
            "z_bottom_mm": 31830.0, "z_top_mm": 31950.0,
        },
    ]
    walls = [
        # Real 200 mm penthouse wall under cap -> KEEP
        _rect_wall("W-M1-PH1", 5000, 0, 15000, 200, 200.0, 28500.0, 32400.0, "M1"),
        # Real 100 mm interior partition UNDER cap -> KEEP
        _rect_wall("W-M1-PART", 9000, 200, 9100, 4000, 100.0, 28500.0, 32400.0, "M1"),
        # Isolated open-roof 100 mm exhaust flue box (1400 x 500 mm) at y=12100..12600 -> FILTER!
        _rect_wall("W-M1-FLUE1", 30000, 12100, 31400, 12200, 100.0, 28500.0, 32400.0, "M1"),
        _rect_wall("W-M1-FLUE2", 30000, 12500, 31400, 12600, 100.0, 28500.0, 32400.0, "M1"),
        _rect_wall("W-M1-FLUE3", 30000, 12200, 30100, 12500, 100.0, 28500.0, 32400.0, "M1"),
        _rect_wall("W-M1-FLUE4", 31300, 12200, 31400, 12500, 100.0, 28500.0, 32400.0, "M1"),
    ]
    kept, n_drop = _filter_open_roof_vent_flue_walls(walls, slabs, [], [])
    assert n_drop == 4
    kept_ids = {w["element_id"] for w in kept}
    assert kept_ids == {"W-M1-PH1", "W-M1-PART"}
