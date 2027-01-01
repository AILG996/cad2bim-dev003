# -*- coding: utf-8 -*-
"""
Unit & regression tests for Batch-2 Stair & Railing N1-N2 fixes:
- N1a: Full-stairwell-width spanning boundary riser lines (e.g. L=3100..4000 mm spanning both flights
       + stair gap) are recovered on both n0 and n1 ends, restoring exact flight length, step_count,
       riser height, mid-landing attachment, and stair railing endpoints.
- N1b: Cross-storey stair arrival consistency: when an upper floor plan (e.g. M1) explicitly draws
       stair shafts elsewhere but has zero flights and zero stair markers above a top-floor shaft,
       that shaft terminates cleanly (keeps floor cutout, emits zero phantom rising flights/railings).
- N2: Multi-storey clamped windows (raw schedule height > storey height) and opposite-facade
      localized guard callout clusters do NOT emit false-positive inferred WG railings, while
      T1 verified low-sill windows on the same floor keep emitting WG railings.
"""

from __future__ import annotations

import ezdxf
import pytest
from shapely.geometry import Polygon

from cad2bim.elements.opening_detector import infer_opening_dims
from cad2bim.elements.stair_railing_detector import (
    _build_railings_for_storey,
    build_stairs_and_railings_across_storeys,
)

_IDENT = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def test_n1a_recovers_full_stairwell_width_boundary_risers_on_both_ends():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # Standard double-flight TArch stair:
    # - 11 interior split tread lines per flight (y = 2480..5280, step=280 -> 10 inner treads)
    # - Full-stairwell-width boundary riser lines at y = 2200 and y = 5560 (L = 4000 mm > 2800 mm!)
    for i in range(11):
        y = 2480.0 + i * 280.0
        msp.add_line((0.0, y), (1850.0, y), dxfattribs={"layer": "STAIR"})
        msp.add_line((2150.0, y), (4000.0, y), dxfattribs={"layer": "STAIR"})
    msp.add_line((0.0, 2200.0), (4000.0, 2200.0), dxfattribs={"layer": "STAIR"})
    msp.add_line((0.0, 5560.0), (4000.0, 5560.0), dxfattribs={"layer": "STAIR"})
    msp.add_text("上", height=200.0, dxfattribs={"insert": (900.0, 1900.0)})
    msp.add_text("下", height=200.0, dxfattribs={"insert": (3100.0, 1900.0)})

    entries = [{
        "view": {"view_id": "F2", "storey_name": "二层", "bbox_mm": [-500.0, 0.0, 6000.0, 8000.0]},
        "frame": {"transform_2d": _IDENT},
        "storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 3900.0, "z_top_mm": 7800.0,
        "openings": [], "walls": [],
    }]
    st_map, _, rl_map = build_stairs_and_railings_across_storeys(doc, entries)
    flights = [e for e in st_map["F2"] if e["ifc_class"] == "IfcStairFlight"]
    assert len(flights) == 2
    for fl in flights:
        minx, miny, maxx, maxy = Polygon(fl["profile_mm"]).bounds
        assert miny == pytest.approx(2200.0, abs=2.0), f"n0 not extended to 2200: {miny}"
        assert maxy == pytest.approx(5560.0, abs=2.0), f"n1 not extended to 5560: {maxy}"
        assert (maxy - miny) == pytest.approx(3360.0, abs=2.0)

    # Landing must attach cleanly at y = 5560 (not 5280!)
    landings = [e for e in st_map["F2"] if e.get("predefined_type") == "LANDING"]
    assert len(landings) == 1
    assert Polygon(landings[0]["profile_mm"]).bounds[1] == pytest.approx(5560.0, abs=2.0)

    # Sloped stair railings must span the full [2200, 5560] flight length too
    sloped_rails = [r for r in rl_map["F2"] if r["provenance"].get("source_type") == "stair_inner_sloped_balustrade"]
    assert len(sloped_rails) == 2
    for sr in sloped_rails:
        _, r_miny, _, r_maxy = Polygon(sr["profile_mm"]).bounds
        assert r_miny == pytest.approx(2200.0, abs=5.0)
        assert r_maxy == pytest.approx(5560.0, abs=5.0)


def test_n1b_cross_storey_arrival_stops_phantom_top_floor_shaft_under_open_roof():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # F7 (y=0..8000): TWO shafts — Shaft A at x=0..3100, Shaft B at x=30000..33100, BOTH marked '上'
    for sx in (0.0, 30000.0):
        for i in range(11):
            y = 1000.0 + i * 280.0
            msp.add_line((sx, y), (sx + 1400.0, y), dxfattribs={"layer": "STAIR"})
            msp.add_line((sx + 1700.0, y), (sx + 3100.0, y), dxfattribs={"layer": "STAIR"})
        msp.add_text("上", height=200.0, dxfattribs={"insert": (sx + 700.0, 700.0)})
        msp.add_text("下", height=200.0, dxfattribs={"insert": (sx + 2400.0, 700.0)})

    # M1 (shifted +50000 in Y): ONLY Shaft A reaches M1 (with '下' marker); Shaft B is open flat roof!
    for i in range(11):
        y = 51000.0 + i * 280.0
        msp.add_line((0.0, y), (1400.0, y), dxfattribs={"layer": "STAIR"})
        msp.add_line((1700.0, y), (3100.0, y), dxfattribs={"layer": "STAIR"})
    msp.add_text("下", height=200.0, dxfattribs={"insert": (2400.0, 50700.0)})

    entries = [
        {
            "view": {"view_id": "F7", "storey_name": "七层", "bbox_mm": [-500.0, 0.0, 40000.0, 8000.0]},
            "frame": {"transform_2d": _IDENT},
            "storey_id": "F7", "storey_name": "七层", "z_bottom_mm": 24600.0, "z_top_mm": 28500.0,
            "openings": [], "walls": [],
        },
        {
            "view": {"view_id": "M1", "storey_name": "机房层", "bbox_mm": [-500.0, 50000.0, 40000.0, 58000.0]},
            "frame": {"transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, -50000.0], [0.0, 0.0, 1.0]]},
            "storey_id": "M1", "storey_name": "机房层", "z_bottom_mm": 28500.0, "z_top_mm": 32400.0,
            "openings": [], "walls": [],
        },
    ]
    st_map, well_map, rl_map = build_stairs_and_railings_across_storeys(doc, entries)

    # F7 must emit flights ONLY for Shaft A (x < 5000), NOT phantom Shaft B (x > 25000)!
    f7_flights = [e for e in st_map["F7"] if e["ifc_class"] == "IfcStairFlight"]
    assert len(f7_flights) == 2
    assert all(Polygon(fl["profile_mm"]).centroid.x < 5000.0 for fl in f7_flights)
    # F7 must STILL keep BOTH stairwell cutouts so stairs from F6 below open cleanly into F7
    assert len(well_map["F7"]) == 2
    # And zero stair railings generated for phantom Shaft B on F7
    assert all(Polygon(r["profile_mm"]).centroid.x < 5000.0 for r in rl_map["F7"])


def test_n2_suppresses_multi_storey_clamped_and_opposite_facade_inferred_wg():
    # 1. Verify infer_opening_dims marks multi-storey clamped windows (e.g. 5100mm in 3600mm storey)
    schedule = {"C5": {"kind": "window", "width_mm": 1800.0, "height_mm": 5100.0, "sill_mm": None}}
    dims = infer_opening_dims("C5", schedule, "window", 1800.0, storey_height_mm=3600.0)
    assert dims["height_clamped_from_multi_storey"] is True
    assert dims["height_mm"] == pytest.approx(3450.0, abs=1.0)

    # 2. Opposite-facade localized callouts on north side (y=17480) MUST NOT trigger inferred windows
    #    on south side (y=0, 17.5 m away), nor multi-storey clamped windows even nearby,
    #    while T1 verified low-sill windows on the same floor MUST still receive WG railings.
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_text("窗台不足900做不锈钢护栏", height=200.0, dxfattribs={"insert": (15000.0, 17480.0)})
    msp.add_text("窗台不足900做不锈钢护栏", height=200.0, dxfattribs={"insert": (25000.0, 17480.0)})
    msp.add_text("窗台不足900做不锈钢护栏", height=200.0, dxfattribs={"insert": (35000.0, 17480.0)})

    def _win(eid, cx, cy, sill, h, *, status="inferred", tier="T2", src="code_full_height_rule", clamped=False):
        fe_sill = {"value": sill, "source": src, "tier": tier, "status": status}
        if clamped:
            fe_sill["height_clamped_from_multi_storey"] = True
        return {
            "element_id": eid, "category": "window", "ifc_class": "IfcWindow", "storey_id": "F5",
            "center_mm": [cx, cy], "angle_rad": 0.0, "width_mm": 1800.0, "height_mm": h, "sill_mm": sill,
            "z_bottom_mm": 15000.0 + sill, "z_top_mm": 15000.0 + sill + h,
            "profile_mm": [[cx - 900, cy - 30], [cx + 900, cy - 30], [cx + 900, cy + 30], [cx - 900, cy + 30]],
            "provenance": {"handles": [f"H_{eid}"], "code": "C5", "field_evidence": {"sill_height_mm": fe_sill}},
        }

    wins = [
        # Opposite south facade inferred C5 (clamped) -> SUPPRESS
        _win("DW-SOUTH-CLAMP", 25000.0, 0.0, 0.0, 3450.0, clamped=True),
        # Opposite south facade inferred non-clamped (17.5m away across building!) -> SUPPRESS
        _win("DW-SOUTH-FAR", 20000.0, 0.0, 0.0, 3450.0, clamped=False),
        # Same north facade clamped multi-storey clerestory -> SUPPRESS (clamped != proven low sill)
        _win("DW-NORTH-CLAMP", 25000.0, 19000.0, 0.0, 3450.0, clamped=True),
        # Same north facade genuine single-storey forced tall window -> KEEP
        _win("DW-NORTH-REAL", 15000.0, 19000.0, 0.0, 3200.0, clamped=False),
        # South facade T1 verified low-sill window -> KEEP (verified T1 stays floor-wide!)
        _win("DW-SOUTH-VER", 10000.0, 0.0, 300.0, 2400.0, status="verified", tier="T1", src="plan_annotation"),
    ]
    rails = _build_railings_for_storey(
        doc, {"view_id": "F5", "bbox_mm": [0.0, -1000.0, 50000.0, 20000.0]},
        {"transform_2d": _IDENT}, "F5", "五层", 15000.0, 18600.0,
        flight_infos=[], openings=wins, walls=[],
    )
    wg_hosts = {r["host_id"] for r in rails if "-WG" in r["element_id"]}
    assert wg_hosts == {"DW-NORTH-REAL", "DW-SOUTH-VER"}, f"unexpected WG hosts: {wg_hosts}"
