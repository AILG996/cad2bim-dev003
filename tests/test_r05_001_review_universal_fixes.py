# -*- coding: utf-8 -*-
"""
Unit tests for the 6 universal architectural fixes derived from 3D spatial review feedback:
1. Pitched-roof / open-terrace top cap guard (no lower-terrace copy onto RF roof cap)
2. Explicit foundation-plan raft outline extraction (rejects title-block frames)
3. Stairwell-scoped 3-4 line short turn-flight recovery + equal-riser 3-run landing heights
4. Beam local relative elevation tag (H-0.10)/(H-0.05) propagation
5. MLC/MC/MQ assembly height inheritance for adjacent fallback doors
6. Tier-1 legend drop-slab hatch completion over unclosed cantilever slab cells
"""

from __future__ import annotations

import math
import ezdxf
from shapely.geometry import Polygon

from cad2bim.elements.beam_detector import _apply_local_rel_elev_notes_to_beams
from cad2bim.elements.opening_detector import _inherit_mlc_assembly_door_heights
from cad2bim.elements.slab_detector import _extract_raft_outline_from_struct
from cad2bim.elements.stair_railing_detector import (
    _build_transition_landing_profile,
    _detect_flights_from_steps,
    _resolve_landing_elevations,
)


def _rect_poly(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def test_extract_raft_outline_from_struct_prefers_raft_layer_and_rejects_frame() -> None:
    doc = ezdxf.new()
    msp = doc.modelspace()
    # Huge title-block frame that must be ignored
    msp.add_lwpolyline(
        [(-5000, -5000), (30000, -5000), (30000, 30000), (-5000, 30000)],
        close=True,
        dxfattribs={"layer": "ZS-FR-LINE"},
    )
    # Real notched raft foundation outline on layer '筏板'
    raft_pts = [
        (0, 0), (12000, 0), (12000, 18000), (0, 18000),
        (0, 11000), (3500, 11000), (3500, 7000), (0, 7000),
    ]
    ent = msp.add_lwpolyline(raft_pts, close=True, dxfattribs={"layer": "筏板"})

    struct_info = {
        "foundation_plans": [{
            "view_id": "ST-11",
            "bbox_mm": [-10000.0, -10000.0, 40000.0, 40000.0],
            "frame": {"transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
        }]
    }
    ref_fp = Polygon([(300, 300), (11700, 300), (11700, 17700), (300, 17700)])
    poly, handles = _extract_raft_outline_from_struct(doc, struct_info, ref_fp)
    assert poly is not None
    # Area = 12*18 - 3.5*4 = 202 m²
    assert abs(poly.area - 202_000_000.0) < 1e5
    assert ent.dxf.handle in handles


def test_recover_short_turn_flight_upgrades_2run_to_3run_and_keeps_corner_landings() -> None:
    segs: list[dict] = []
    # Main run 1: X in [8000, 10240] (9 vertical tread lines at 280 mm pitch), Y in [8820, 9960]
    for k in range(9):
        x = 8000.0 + k * 280.0
        segs.append({
            "ang_deg": 90.0, "ux": 0.0, "uy": 1.0, "nx": -1.0, "ny": 0.0,
            "u0": 8820.0, "u1": 9960.0, "n": -x, "len": 1140.0,
            "handle": f"R1_{k}", "insert_path": [],
        })
    # Main run 2: X in [8000, 10520] (10 vertical tread lines at 280 mm pitch), Y in [6720, 7860]
    for k in range(10):
        x = 8000.0 + k * 280.0
        segs.append({
            "ang_deg": 90.0, "ux": 0.0, "uy": 1.0, "nx": -1.0, "ny": 0.0,
            "u0": 6720.0, "u1": 7860.0, "n": -x, "len": 1140.0,
            "handle": f"R2_{k}", "insert_path": [],
        })
    # Short intermediate turn flight: 4 horizontal tread lines (3 treads = 840 mm), X in [10550, 11690]
    for k in range(4):
        y = 7920.0 + k * 280.0
        segs.append({
            "ang_deg": 0.0, "ux": 1.0, "uy": 0.0, "nx": 0.0, "ny": 1.0,
            "u0": 10550.0, "u1": 11690.0, "n": y, "len": 1140.0,
            "handle": f"RM_{k}", "insert_path": [],
        })
    # Distractor 3-line parallel pattern far outside stairwell (must NOT be recovered)
    for k in range(3):
        y = 20000.0 + k * 280.0
        segs.append({
            "ang_deg": 0.0, "ux": 1.0, "uy": 0.0, "nx": 0.0, "ny": 1.0,
            "u0": 1000.0, "u1": 2140.0, "n": y, "len": 1140.0,
            "handle": f"DIST_{k}", "insert_path": [],
        })

    flights = _detect_flights_from_steps(segs)
    assert len(flights) == 3
    short_fls = [f for f in flights if f.get("is_short_turn")]
    assert len(short_fls) == 1
    assert short_fls[0]["step_count"] == 3
    assert abs(short_fls[0]["length_mm"] - 840.0) < 1.0

    # Equal-riser proportional elevations for [9, 3, 9] treads -> [10, 4, 10] risers = 24 risers over 3900 mm
    zs = _resolve_landing_elevations(3, 0.0, 3900.0, step_counts=[9, 3, 9])
    assert len(zs) == 2
    assert abs(zs[0] - 1625.0) < 2.0
    assert abs(zs[1] - 2275.0) < 2.0

    # Orthogonal transition landing stays strictly inside corner bounds (no stairwell overshoot)
    fl_a = {"ux": 1.0, "uy": 0.0, "nx": 0.0, "ny": 1.0, "u0": 10550.0, "u1": 11690.0, "n0": 7920.0, "n1": 8760.0, "width_mm": 1140.0}
    fl_b = {"ux": 0.0, "uy": 1.0, "nx": -1.0, "ny": 0.0, "u0": 6720.0, "u1": 7860.0, "n0": -10490.0, "n1": -7970.0, "width_mm": 1140.0}
    prof = _build_transition_landing_profile(fl_a, -1, fl_b, 1)
    xs = [p[0] for p in prof]
    ys = [p[1] for p in prof]
    assert min(xs) == 10490.0 and max(xs) == 11690.0
    assert min(ys) == 6720.0 and max(ys) == 7920.0


def test_apply_local_rel_elev_notes_shifts_matching_beam_only() -> None:
    doc = ezdxf.new()
    msp = doc.modelspace()
    t1 = msp.add_text("(H-0.10)", dxfattribs={"insert": (2300.0, -670.0)})
    t2 = msp.add_text("图中板顶标高为Hs-0.10", dxfattribs={"insert": (2300.0, 5000.0)})

    beams = [
        {
            "element_id": "B-F3-0026",
            "storey_id": "F3",
            "centerline_mm": [[120.0, -470.0], [7670.0, -470.0]],
            "width_mm": 300.0,
            "z_bottom_mm": 6700.0,
            "z_top_mm": 7100.0,
            "provenance": {},
        },
        {
            "element_id": "B-F3-0099",
            "storey_id": "F3",
            "centerline_mm": [[120.0, 5000.0], [7670.0, 5000.0]],
            "width_mm": 300.0,
            "z_bottom_mm": 6700.0,
            "z_top_mm": 7100.0,
            "provenance": {},
        },
    ]
    struct_info = {
        "slab_plans": [{
            "view_id": "ST-01",
            "target_storey_ids": ["F3"],
            "bbox_mm": [-2000.0, -2000.0, 15000.0, 20000.0],
            "frame": {"transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
        }]
    }
    n = _apply_local_rel_elev_notes_to_beams(beams, struct_info, [t1, t2])
    assert n == 1
    assert beams[0]["z_top_mm"] == 7000.0
    assert beams[0]["z_bottom_mm"] == 6600.0
    assert beams[0]["provenance"]["rel_elev_note"]["dz_mm"] == -100.0
    # Long prose note must NOT modify B-F3-0099
    assert beams[1]["z_top_mm"] == 7100.0


def test_inherit_mlc_assembly_door_heights_lifts_adjacent_fallback_door() -> None:
    elements_dw = [
        {
            "element_id": "DW-F1-001",
            "category": "window",
            "center_mm": [4630.0, 16580.0],
            "angle_rad": 0.0,
            "width_mm": 5200.0,
            "height_mm": 3000.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 3000.0,
            "provenance": {"code": "MLC6330", "dim_source": "schedule"},
            "fallback_reasons": [],
            "warnings": [],
        },
        {
            "element_id": "DW-F1-011",
            "category": "door",
            "center_mm": [1480.0, 16580.0],
            "angle_rad": 0.0,
            "width_mm": 1100.0,
            "height_mm": 2100.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 2100.0,
            "provenance": {
                "code": "",
                "dim_source": "fallback",
                "fallback_reasons": ["opening_dim_fallback"],
                "field_evidence": {"height_mm": {"value": 2100.0, "source": "fallback", "tier": "T3"}},
            },
            "fallback_reasons": ["opening_dim_fallback"],
            "warnings": ["fallback:opening_dim_fallback"],
        },
        {
            "element_id": "DW-F1-014",
            "category": "door",
            "center_mm": [9400.0, 7280.0],
            "angle_rad": math.pi / 2.0,
            "width_mm": 900.0,
            "height_mm": 2100.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 2100.0,
            "provenance": {"code": "", "dim_source": "fallback", "fallback_reasons": ["opening_dim_fallback"]},
            "fallback_reasons": ["opening_dim_fallback"],
            "warnings": [],
        },
    ]
    n = _inherit_mlc_assembly_door_heights(elements_dw)
    assert n == 1
    assert elements_dw[1]["z_top_mm"] == 3000.0
    assert elements_dw[1]["height_mm"] == 3000.0
    assert elements_dw[1]["fallback_reasons"] == []
    assert elements_dw[1]["provenance"]["height_inherited_from_mlc"] == "DW-F1-001"
    # Distant unrelated door untouched
    assert elements_dw[2]["z_top_mm"] == 2100.0


def test_rf_penthouse_refinement_rejects_tiny_chimney_flue_beside_stairwell() -> None:
    from cad2bim.pipeline_v01 import _refine_rf_penthouse_vs_parapet_walls

    rf_z = 10500.0
    roof_slab = {
        "element_id": "S-F3-CAP",
        "category": "slab",
        "ifc_class": "IfcSlab",
        "predefined_type": "ROOF",
        "storey_id": "ATTIC",
        "profile_mm": _rect_poly(-120.0, -120.0, 11930.0, 18100.0),
        "z_bottom_mm": 10380.0,
        "z_top_mm": rf_z,
        "provenance": {"source_type": "struct_beam_grid_roof_cap"},
    }
    # 780x780 mm (0.61 m²) chimney/flue box sitting right next to stairwell north wall Y=9960
    flue_walls = [
        {
            "element_id": "W-RF-FLUE-1", "category": "wall", "storey_id": "RF",
            "profile_mm": _rect_poly(11390.0, 10500.0, 11930.0, 10740.0),
            "centerline_mm": [[11390.0, 10620.0], [11930.0, 10620.0]],
            "thickness_mm": 240.0, "length_mm": 540.0,
            "z_bottom_mm": rf_z, "z_top_mm": rf_z + 1100.0,
            "provenance": {"rf_wall_role": "parapet", "handles": ["E0DD"]},
        },
        {
            "element_id": "W-RF-FLUE-2", "category": "wall", "storey_id": "RF",
            "profile_mm": _rect_poly(11390.0, 9960.0, 11930.0, 10200.0),
            "centerline_mm": [[11390.0, 10080.0], [11930.0, 10080.0]],
            "thickness_mm": 240.0, "length_mm": 540.0,
            "z_bottom_mm": rf_z, "z_top_mm": rf_z + 1100.0,
            "provenance": {"rf_wall_role": "parapet", "handles": ["E0E0"]},
        },
        {
            "element_id": "W-RF-FLUE-3", "category": "wall", "storey_id": "RF",
            "profile_mm": _rect_poly(11150.0, 10200.0, 11390.0, 10500.0),
            "centerline_mm": [[11270.0, 10200.0], [11270.0, 10500.0]],
            "thickness_mm": 240.0, "length_mm": 300.0,
            "z_bottom_mm": rf_z, "z_top_mm": rf_z + 1100.0,
            "provenance": {"rf_wall_role": "parapet", "handles": ["E0E3"]},
        },
    ]
    stairwell = Polygon(_rect_poly(7870.0, 6620.0, 11790.0, 10060.0))
    pp_out, ph_out = _refine_rf_penthouse_vs_parapet_walls(
        flue_walls,
        [],
        rf_z,
        all_slabs=[roof_slab],
        stairwells_by_storey={"F2": [stairwell]},
        storey_elev_map={
            "F2": {"storey_name": "二层", "z_bottom_mm": 3900.0, "z_top_mm": 7200.0},
            "F3": {"storey_name": "三层", "z_bottom_mm": 7200.0, "z_top_mm": 10500.0},
        },
    )
    assert ph_out == []
    assert len(pp_out) == 3
