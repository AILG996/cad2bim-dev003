# -*- coding: utf-8 -*-
"""
Unit tests for `cad2bim.elements.top_storey_solver` (M1 four-vote high-roof elevation arbitration,
verified parapet upgrade, tier-2 penthouse parapet synthesis, and M2 cross-discipline local struct
view re-anchoring). 100% pure synthetic fixtures — zero reference.ifc, zero case hardcoding.
"""

from __future__ import annotations

import ezdxf
from shapely.geometry import Polygon

from cad2bim.elements.top_storey_solver import (
    apply_top_storey_elevation_and_parapet_solver,
    reanchor_ambiguous_local_struct_views,
)


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]


def test_m1_high_roof_arbitration_fallback_parapet_and_tier2_parapet():
    storeys = [
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
        {"storey_id": "F5", "storey_name": "五层", "elevation_mm": 15000.0},
        {"storey_id": "RF", "storey_name": "屋顶层", "elevation_mm": 18600.0},
    ]
    # Low wings @ 18600 with 1100 mm fallback parapets (19700); center high span wrongly at 20400 (struct typo)
    all_slabs = [
        {"element_id": "S-RF-L", "category": "slab", "ifc_class": "IfcSlab", "storey_id": "RF", "profile_mm": _rect(0, 0, 10000, 18000), "z_bottom_mm": 18470.0, "z_top_mm": 18600.0, "provenance": {"handles": ["HL1"]}},
        {"element_id": "S-RF-HI", "category": "slab", "ifc_class": "IfcSlab", "storey_id": "RF", "profile_mm": _rect(10000, 0, 40000, 18000), "z_bottom_mm": 20270.0, "z_top_mm": 20400.0, "provenance": {"handles": ["HH1"]}},
    ]
    all_beams = [
        {"element_id": "B-RF-HI-1", "category": "beam", "storey_id": "RF", "profile_mm": _rect(10000, 0, 40000, 300), "z_bottom_mm": 19700.0, "z_top_mm": 20400.0, "provenance": {"handles": ["BH1"]}},
    ]
    all_columns = [
        {"element_id": "C-F5-1", "category": "column", "storey_id": "F5", "profile_mm": _rect(10000, 0, 10500, 500), "z_bottom_mm": 15000.0, "z_top_mm": 20400.0, "provenance": {"handles": ["CH1"]}},
    ]
    all_walls = [
        {"element_id": "W-RF-PP-1", "category": "wall", "storey_id": "RF", "profile_mm": _rect(0, 0, 200, 18000), "z_bottom_mm": 18600.0, "z_top_mm": 19700.0, "fallback_reasons": ["rf_parapet_default_1100"], "provenance": {"rf_wall_role": "parapet", "handles": ["WP1"]}},
        {"element_id": "W-RF-PH-1", "category": "wall", "storey_id": "RF", "profile_mm": _rect(10000, 0, 40000, 200), "z_bottom_mm": 18600.0, "z_top_mm": 20270.0, "provenance": {"rf_wall_role": "penthouse", "handles": ["WPH1"]}},
    ]
    # 5 verified 1:1 elevation columns confirm 18600, 19900 (low parapet), 21900 (high roof), 23500 (high parapet)
    vcols = [
        {"values": [{"elevation_mm": 0.0}, {"elevation_mm": 15000.0}, {"elevation_mm": 18600.0}, {"elevation_mm": 19900.0}, {"elevation_mm": 21900.0}, {"elevation_mm": 23500.0}]}
        for _ in range(5)
    ]

    res = apply_top_storey_elevation_and_parapet_solver(
        all_walls,
        all_columns,
        all_beams,
        all_slabs,
        storeys,
        verified_elev_columns=vcols,
        roof_plan_elevs_mm=[18600.0, 21900.0],
    )
    assert len(res["arbitrated_high_roofs"]) == 1
    assert res["arbitrated_high_roofs"][0]["delta_z_mm"] == 1500.0
    assert all_slabs[1]["z_top_mm"] == 21900.0
    assert all_slabs[1]["z_bottom_mm"] == 21770.0
    assert all_beams[0]["z_top_mm"] == 21900.0
    assert all_columns[0]["z_top_mm"] == 21900.0
    assert all_walls[1]["z_top_mm"] == 21770.0

    # Fallback main parapet upgraded from 19700 -> 19900
    assert res["upgraded_fallback_parapets"] == 1
    assert all_walls[0]["z_top_mm"] == 19900.0

    # Tier-2 high-span parapet synthesized at 21900 -> 23500 with valid source handles
    assert res["synthesized_tier2_parapets"] == 4
    pp2 = [w for w in all_walls if w["element_id"].startswith("W-RF-PP2-")]
    assert len(pp2) == 4
    for pw in pp2:
        assert pw["z_bottom_mm"] == 21900.0
        assert pw["z_top_mm"] == 23500.0
        assert pw["provenance"]["handles"] == ["HH1"]


def test_m1_does_not_arbitrate_without_corroboration():
    storeys = [{"storey_id": "F1", "elevation_mm": 0.0}, {"storey_id": "RF", "elevation_mm": 18600.0}]
    all_slabs = [{"element_id": "S-HI", "category": "slab", "ifc_class": "IfcSlab", "storey_id": "RF", "profile_mm": _rect(0, 0, 10000, 10000), "z_bottom_mm": 20270.0, "z_top_mm": 20400.0, "provenance": {"handles": ["H1"]}}]
    # Verified elevation columns ALREADY confirm 20400 -> must NOT touch!
    vcols = [{"values": [{"elevation_mm": 0.0}, {"elevation_mm": 18600.0}, {"elevation_mm": 20400.0}]} for _ in range(3)]
    res = apply_top_storey_elevation_and_parapet_solver([], [], [], all_slabs, storeys, verified_elev_columns=vcols, roof_plan_elevs_mm=[21900.0])
    assert res["arbitrated_high_roofs"] == []
    assert all_slabs[0]["z_top_mm"] == 20400.0


def test_m2_reanchor_ambiguous_local_struct_view_using_target_frame_and_doors():
    # Build synthetic struct DXF with a local penthouse view having labeled Y axes C, D (8800 apart)
    # and unlabeled X grid lines at 0, 9000, 18000 (matching BOTH 2-3-4 and 3-4-5!)
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    doc.layers.add("AXIS")
    doc.layers.add("AXIS_TEXT")
    # Local coords: X = 100000, 109000, 118000; Y = 50000 (C), 58800 (D)
    for vx in (100000.0, 109000.0, 118000.0):
        msp.add_line((vx, 48000.0), (vx, 61000.0), dxfattribs={"layer": "AXIS"})
    for hy, lbl in ((50000.0, "C"), (58800.0, "D")):
        msp.add_line((98000.0, hy), (120000.0, hy), dxfattribs={"layer": "AXIS"})
        msp.add_circle((97500.0, hy), 500.0, dxfattribs={"layer": "AXIS_TEXT"})
        msp.add_text(lbl, dxfattribs={"layer": "AXIS_TEXT", "height": 300.0}).set_placement((97500.0, hy))

    # F1 podium has D=19900 (so C-D=8400), while M1 tower has D=20300 (C-D=8800!)
    frames = {
        "F1": {
            "global_x_axes_mm": {"1": 0.0, "2": 9000.0, "3": 18000.0, "4": 27000.0, "5": 36000.0},
            "global_y_axes_mm": {"A": 0.0, "B": 8800.0, "C": 11500.0, "D": 19900.0},
            "transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        },
        "M1": {
            "global_x_axes_mm": {"1": 0.0, "2": 9000.0, "3": 18000.0, "4": 27000.0, "5": 36000.0},
            "global_y_axes_mm": {"A": 0.0, "B": 8800.0, "C": 11500.0, "D": 20300.0},
            "transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        },
    }
    # Wrong initial shift snapped onto X=[9000..27000], Y=[0..8800] (A..B instead of C..D!)
    wrong_sv = {
        "view_id": "ST-24",
        "target_storey_ids": ["RF"],
        "bbox_mm": [95000.0, 46000.0, 122000.0, 63000.0],
        "frame": {
            "alignment_mode": "grid_shift_from_F1",
            "shared_axis_max_err_mm": 0.0,
            "matched_axis_counts": {"x": 3, "y": 2},
            "transform_2d": [[1.0, 0.0, -91000.0], [0.0, 1.0, -50000.0], [0.0, 0.0, 1.0]],
        },
    }
    struct_info = {"column_plans": [], "beam_plans": [wrong_sv], "slab_plans": [wrong_sv]}
    storeys = [
        {"storey_id": "F1", "elevation_mm": 0.0},
        {"storey_id": "M1", "elevation_mm": 28500.0},
        {"storey_id": "RF", "elevation_mm": 32400.0},
    ]
    # Real arch M1 penthouse doors sit on North C axis (Y=11500) between X=18000..36000 (axes 3..5)!
    arch_data = {
        "all_openings": [
            {"element_id": "DW-M1-1", "category": "door", "storey_id": "M1", "center_mm": [22000.0, 11500.0]},
            {"element_id": "DW-M1-2", "category": "door", "storey_id": "M1", "center_mm": [32000.0, 11500.0]},
        ],
        "walls_by_storey": {
            "M1": [
                {"element_id": "W-M1-N", "category": "wall", "storey_id": "M1", "profile_mm": _rect(18000, 11400, 36000, 11600)},
            ]
        },
        "columns_by_storey": {},
    }

    audit = reanchor_ambiguous_local_struct_views(doc, struct_info, frames, arch_data, storeys)
    assert len(audit) == 1
    new_mat = wrong_sv["frame"]["transform_2d"]
    # Local X=100000 -> Global X=18000 (tx = -82000), Local Y=50000 -> Global Y=11500 (ty = -38500)
    assert abs(new_mat[0][2] - (-82000.0)) <= 1.0
    assert abs(new_mat[1][2] - (-38500.0)) <= 1.0
    assert wrong_sv["frame"]["alignment_mode"] == "grid_shift_cross_discipline_anchored"
