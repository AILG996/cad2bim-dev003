# -*- coding: utf-8 -*-
"""Phase 3 TDD tests: window guardrail precision & safety rules, wall-backed outer
landing/flight railing suppression, courtyard/corridor railing recovery & 300mm strip merge,
stair section rise-dimension extraction, stair-specific section priority, ceiling noise
rejection, and break-line truncated shaft template completion."""

from __future__ import annotations

import ezdxf
import pytest
from shapely.geometry import Polygon

from cad2bim.elements.stair_railing_detector import (
    _build_railings_for_storey,
    _merge_double_line_railing_segs,
    build_stairs_and_railings_across_storeys,
    extract_stair_landing_elevations_from_sections,
)

_IDENT = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _make_window(
    eid: str,
    storey_id: str,
    cx: float,
    cy: float,
    width_mm: float,
    height_mm: float,
    z_floor_mm: float,
    sill_mm: float,
    *,
    code: str = "C1524",
    sill_source: str = "plan_annotation",
    sill_tier: str = "T1",
    sill_status: str = "verified",
    handle: str = "HW1",
    insert_path: list[str] | None = None,
    omit_sill_evidence: bool = False,
) -> dict:
    prov: dict = {
        "handles": [handle],
        "code": code,
    }
    if insert_path is not None:
        prov["insert_path"] = list(insert_path)
    if not omit_sill_evidence:
        prov["field_evidence"] = {
            "sill_height_mm": {
                "value": sill_mm,
                "source": sill_source,
                "tier": sill_tier,
                "status": sill_status,
            }
        }
    return {
        "element_id": eid,
        "category": "window",
        "ifc_class": "IfcWindow",
        "storey_id": storey_id,
        "center_mm": [cx, cy],
        "angle_rad": 0.0,
        "width_mm": width_mm,
        "height_mm": height_mm,
        "sill_mm": sill_mm,
        "z_bottom_mm": z_floor_mm + sill_mm,
        "z_top_mm": z_floor_mm + sill_mm + height_mm,
        "profile_mm": _rect(cx - width_mm * 0.5, cy - 30.0, cx + width_mm * 0.5, cy + 30.0),
        "provenance": prov,
    }


def _make_wall(eid: str, x0: float, y0: float, x1: float, y1: float, z0: float, z1: float) -> dict:
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    dx, dy = x1 - x0, y1 - y0
    if dx >= dy:
        cl = [[x0, cy], [x1, cy]]
        thick = dy
    else:
        cl = [[cx, y0], [cx, y1]]
        thick = dx
    return {
        "element_id": eid,
        "category": "wall",
        "ifc_class": "IfcWall",
        "profile_mm": _rect(x0, y0, x1, y1),
        "centerline_mm": cl,
        "thickness_mm": thick,
        "z_bottom_mm": z0,
        "z_top_mm": z1,
    }


def test_wg_suppresses_ground_floor_general_note_unforced_inferred_and_layer_dup():
    """Ground floor F1, wrapped general-note fragments, legend/code citations, unforced inferred
    low sills, and windows already covered by explicit CAD railings must NOT emit WG railings;
    genuine upper-floor low-sill windows and physically-forced tall windows MUST emit WG seated
    on top of sill_z."""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # F1 bbox: 0..20000, 0..10000 -> only wrapped general-note fragment & legend title
    msp.add_text("的窗台均设护窗栏杆，做法详节点大样图。", height=200.0, dxfattribs={"insert": (2000.0, 2000.0)})
    msp.add_text("护窗栏杆做法", height=200.0, dxfattribs={"insert": (4000.0, 2000.0)})
    msp.add_text("5.室内凡窗台低于900mm的窗户加设护窗栏杆", height=200.0, dxfattribs={"insert": (6000.0, 2000.0)})

    # F2 bbox: 0..20000, 20000..30000 -> genuine short callout + explicit CAD railing near win 2
    msp.add_text("护窗栏杆，高1100mm", height=200.0, dxfattribs={"insert": (2000.0, 28000.0)})
    # Explicit CAD railing drawn 170 mm inside window DW-F2-DUP
    msp.add_line((6200.0, 20170.0), (7800.0, 20170.0), dxfattribs={"layer": "RAIL"})

    # F3 bbox: 0..20000, 40000..50000 -> wrapped fragment only, even with real callout on F2
    msp.add_text("的窗台均设护窗栏杆，做法详节点大样图。", height=200.0, dxfattribs={"insert": (2000.0, 48000.0)})

    # F1 window: even with verified low sill, ground floor has zero fall drop
    f1_wins = [_make_window("DW-F1-1", "F1", 3000.0, 0.0, 2000.0, 2700.0, 0.0, 300.0, handle="HF1")]
    f1_rails = _build_railings_for_storey(
        doc, {"view_id": "F1", "bbox_mm": [0.0, 0.0, 20000.0, 10000.0]},
        {"transform_2d": _IDENT}, "F1", "首层", 0.0, 3900.0,
        flight_infos=[], openings=f1_wins, walls=[],
    )
    assert [r for r in f1_rails if "-WG" in r["element_id"]] == []

    # F2 windows:
    #  - DW-F2-VER: verified plan_annotation sill=300 -> KEEP (z=4200..5000), preserves insert_path
    #  - DW-F2-DUP: physically-forced tall window (3150 in 3900), covered by RAIL at 170mm -> DEDUPE
    #  - DW-F2-INF: inferred sill=0, height=2200 in 3900 (3900-2200=1700 >= 600) -> DROP
    #  - DW-F2-FORCED: inferred sill=0, height=3450 in 3900 (3900-3450=450 < 600) -> KEEP (z=3900..5000)
    #  - DW-F2-MLC: inferred door-window combo MLC -> DROP
    #  - DW-F2-NOFE: missing field_evidence, unforced height=2200 -> DROP (MINOR #12)
    f2_view = {"view_id": "F2", "bbox_mm": [0.0, 20000.0, 20000.0, 30000.0]}
    f2_frame = {"transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, -20000.0], [0.0, 0.0, 1.0]]}
    f2_wins = [
        _make_window("DW-F2-VER", "F2", 3000.0, 0.0, 2000.0, 2400.0, 3900.0, 300.0, handle="HV", insert_path=["INS_WIN_1"]),
        _make_window(
            "DW-F2-DUP", "F2", 7000.0, 0.0, 1600.0, 3150.0, 3900.0, 0.0,
            code="C1631B", sill_source="code_full_height_rule", sill_tier="T2", sill_status="inferred", handle="HD",
        ),
        _make_window(
            "DW-F2-INF", "F2", 11000.0, 0.0, 1500.0, 2200.0, 3900.0, 0.0,
            code="C1522B", sill_source="code_full_height_rule", sill_tier="T2", sill_status="inferred", handle="HI",
        ),
        _make_window(
            "DW-F2-FORCED", "F2", 15000.0, 0.0, 1800.0, 3450.0, 3900.0, 0.0,
            code="C5", sill_source="code_full_height_rule", sill_tier="T2", sill_status="inferred", handle="HF",
        ),
        _make_window(
            "DW-F2-MLC", "F2", 18000.0, 0.0, 2400.0, 3450.0, 3900.0, 0.0,
            code="MLC2434", sill_source="code_full_height_rule", sill_tier="T2", sill_status="inferred", handle="HM",
        ),
        _make_window(
            "DW-F2-NOFE", "F2", 19500.0, 0.0, 1200.0, 2200.0, 3900.0, 300.0,
            handle="HN", omit_sill_evidence=True,
        ),
    ]
    # Add perimeter wall so explicit RAIL at y=170 passes wall_env filter
    f2_walls = [
        _make_wall("W-F2-S", 0.0, -100.0, 20000.0, 100.0, 3900.0, 7800.0),
        _make_wall("W-F2-N", 0.0, 4900.0, 20000.0, 5100.0, 3900.0, 7800.0),
    ]
    f2_rails = _build_railings_for_storey(
        doc, f2_view, f2_frame, "F2", "二层", 3900.0, 7800.0,
        flight_infos=[], openings=f2_wins, walls=f2_walls,
    )
    f2_wgs = {r["host_id"]: r for r in f2_rails if "-WG" in r["element_id"]}
    assert set(f2_wgs.keys()) == {"DW-F2-VER", "DW-F2-FORCED"}, f"unexpected WG hosts: {f2_wgs.keys()}"
    assert f2_wgs["DW-F2-VER"]["z_bottom_mm"] == pytest.approx(4200.0, abs=1.0)
    assert f2_wgs["DW-F2-VER"]["z_top_mm"] == pytest.approx(5000.0, abs=1.0)
    assert f2_wgs["DW-F2-VER"]["provenance"]["insert_path"] == ["INS_WIN_1"]
    assert f2_wgs["DW-F2-VER"]["provenance"]["handles"] == ["HV"]
    assert f2_wgs["DW-F2-FORCED"]["z_bottom_mm"] == pytest.approx(3900.0, abs=1.0)
    assert f2_wgs["DW-F2-FORCED"]["z_top_mm"] == pytest.approx(5000.0, abs=1.0)

    # F3: wrapped fragment only -> ZERO WG emitted
    f3_wins = [_make_window("DW-F3-1", "F3", 3000.0, 0.0, 2000.0, 2400.0, 7800.0, 300.0, handle="HF3")]
    f3_rails = _build_railings_for_storey(
        doc, {"view_id": "F3", "bbox_mm": [0.0, 40000.0, 20000.0, 50000.0]},
        {"transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, -40000.0], [0.0, 0.0, 1.0]]},
        "F3", "三层", 7800.0, 11700.0,
        flight_infos=[], openings=f3_wins, walls=[],
    )
    assert [r for r in f3_rails if "-WG" in r["element_id"]] == []

    # MAJOR #7: "护窗栏杆高900mm" must NOT raise sill limit to 890mm (rail height != sill limit),
    # whereas "窗台低于900护窗栏杆" MUST raise sill limit to 890mm.
    doc_sill = ezdxf.new("R2010")
    doc_sill.modelspace().add_text("护窗栏杆高900mm", height=200.0, dxfattribs={"insert": (2000.0, 2000.0)})
    w_750 = [_make_window("DW-S750", "F2", 3000.0, 0.0, 1800.0, 1600.0, 3900.0, 750.0, handle="H750")]
    r_rail_h_900 = _build_railings_for_storey(
        doc_sill, {"view_id": "F2", "bbox_mm": [0.0, 0.0, 10000.0, 5000.0]},
        {"transform_2d": _IDENT}, "F2", "二层", 3900.0, 7800.0,
        flight_infos=[], openings=w_750, walls=[],
    )
    assert [r for r in r_rail_h_900 if "-WG" in r["element_id"]] == []

    doc_sill2 = ezdxf.new("R2010")
    doc_sill2.modelspace().add_text("窗台低于900护窗栏杆", height=200.0, dxfattribs={"insert": (2000.0, 2000.0)})
    r_sill_900 = _build_railings_for_storey(
        doc_sill2, {"view_id": "F2", "bbox_mm": [0.0, 0.0, 10000.0, 5000.0]},
        {"transform_2d": _IDENT}, "F2", "二层", 3900.0, 7800.0,
        flight_infos=[], openings=w_750, walls=[],
    )
    assert [r["host_id"] for r in r_sill_900 if "-WG" in r["element_id"]] == ["DW-S750"]


def test_wg_allows_ground_floor_when_explicit_atrium_note_present():
    """Ground-floor WG is allowed ONLY within 6m of an explicit atrium/well callout; raised
    ground floor (z_bottom_mm <= 300) without atrium callout stays suppressed."""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_text("中庭护窗栏杆，高1100mm", height=200.0, dxfattribs={"insert": (2000.0, 2000.0)})
    wins = [
        _make_window("DW-F1-ATR", "F1", 3000.0, 0.0, 2000.0, 2400.0, 0.0, 200.0, handle="HA"),
        _make_window("DW-F1-FAR", "F1", 15000.0, 0.0, 2000.0, 2400.0, 0.0, 200.0, handle="HF"),
    ]
    rails = _build_railings_for_storey(
        doc, {"view_id": "F1", "bbox_mm": [0.0, 0.0, 20000.0, 5000.0]},
        {"transform_2d": _IDENT}, "F1", "首层", 0.0, 3900.0,
        flight_infos=[], openings=wins, walls=[],
    )
    wgs = [r for r in rails if "-WG" in r["element_id"]]
    assert [r["host_id"] for r in wgs] == ["DW-F1-ATR"]
    assert wgs[0]["z_bottom_mm"] == pytest.approx(200.0, abs=1.0)
    assert wgs[0]["z_top_mm"] == pytest.approx(1100.0, abs=1.0)

    # Raised ground floor (1F, z_bottom_mm=200 <= 300) with generic short callout -> suppressed
    doc_rf = ezdxf.new("R2010")
    doc_rf.modelspace().add_text("护窗栏杆，高1100mm", height=200.0, dxfattribs={"insert": (2000.0, 2000.0)})
    rf_wins = [_make_window("DW-1F-R", "1F", 3000.0, 0.0, 2000.0, 2400.0, 200.0, 200.0, handle="HR")]
    rf_rails = _build_railings_for_storey(
        doc_rf, {"view_id": "1F", "bbox_mm": [0.0, 0.0, 10000.0, 5000.0]},
        {"transform_2d": _IDENT}, "1F", "一层", 200.0, 4100.0,
        flight_infos=[], openings=rf_wins, walls=[],
    )
    assert [r for r in rf_rails if "-WG" in r["element_id"]] == []


def test_wall_backed_outer_stair_railings_suppressed_while_open_sides_kept():
    """Channel B uses collision-only suppression (buffer_mm=0.0):
    - Shaft 1 with flush stairwell walls beside the flights preserves wall-mounted ST-OUT/LD-S/LD-B;
    - Shaft 2 with solid walls genuinely overlapping >50% of ST-OUT and >30% of ST-IN suppresses them;
    - A low partial-height curb (<50% vertical overlap) does NOT suppress a full-height handrail."""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # Shaft 1 (flush enclosing walls along sides/back): x=0..1200 and x=1400..2600
    for i in range(11):
        y = i * 300.0
        msp.add_line((0.0, y), (1200.0, y), dxfattribs={"layer": "STAIR"})
        msp.add_line((1400.0, y), (2600.0, y), dxfattribs={"layer": "STAIR"})
    msp.add_text("上", height=200.0, dxfattribs={"insert": (600.0, -300.0)})

    # Shaft 2 (colliding walls overlapping ST-OUT >50% and ST-IN >30%, plus low curb on Shaft 2 flight 2)
    for i in range(11):
        y = i * 300.0
        msp.add_line((10000.0, y), (11200.0, y), dxfattribs={"layer": "STAIR"})
        msp.add_line((11400.0, y), (12600.0, y), dxfattribs={"layer": "STAIR"})
    msp.add_text("上", height=200.0, dxfattribs={"insert": (10600.0, -300.0)})

    walls = [
        # Flush walls beside Shaft 1 (outer faces stop at x=0, x=2600, y=4400 -> NOT embedded)
        _make_wall("W-S1-W", -200.0, -100.0, 0.0, 4600.0, 0.0, 3900.0),
        _make_wall("W-S1-E", 2600.0, -100.0, 2800.0, 4600.0, 0.0, 3900.0),
        _make_wall("W-S1-B", -200.0, 4400.0, 2800.0, 4600.0, 0.0, 3900.0),
        # Embedded collision walls for Shaft 2: swallow ST-OUT at x=10000 and x=12600, ST-IN at x=11200
        _make_wall("W-S2-W", 9900.0, -100.0, 10100.0, 4600.0, 0.0, 3900.0),
        _make_wall("W-S2-E", 12500.0, -100.0, 12700.0, 4600.0, 0.0, 3900.0),
        _make_wall("W-S2-IN1", 11180.0, -100.0, 11260.0, 3100.0, 0.0, 3900.0),
        # Low partial-height curb at flight 2 inner edge (x=11400, z=0..300 -> <50% of 950mm rail height)
        _make_wall("W-S2-CURB", 11350.0, -100.0, 11450.0, 3100.0, 0.0, 300.0),
        # Back wall only for Shaft 2 (outer landing back sits 25mm inside face)
        _make_wall("W-S2-B", 9800.0, 4400.0, 12800.0, 4600.0, 0.0, 3900.0),
    ]
    entries = [{
        "view": {"view_id": "F1", "storey_name": "首层", "bbox_mm": [-500.0, -500.0, 15000.0, 6000.0]},
        "frame": {"transform_2d": _IDENT},
        "storey_id": "F1", "storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 3900.0,
        "openings": [], "walls": walls,
    }]
    _, _, rl_map = build_stairs_and_railings_across_storeys(doc, entries)
    rails = rl_map["F1"]

    def _cx(el):
        return Polygon(el["profile_mm"]).centroid.x

    s1_rails = [r for r in rails if _cx(r) < 5000.0]
    s2_rails = [r for r in rails if _cx(r) > 8000.0]

    s1_srcs = {r["provenance"]["source_type"] for r in s1_rails}
    assert "stair_inner_sloped_balustrade" in s1_srcs
    assert "stair_landing_balustrade" in s1_srcs
    assert "stair_outer_sloped_handrail" in s1_srcs, f"flush wall-mounted ST-OUT must be kept: {s1_srcs}"
    assert "stair_outer_landing_side" in s1_srcs, f"flush wall-mounted LD-S must be kept: {s1_srcs}"
    assert "stair_outer_landing_back" in s1_srcs, f"flush wall-mounted LD-B must be kept: {s1_srcs}"

    s2_srcs = {r["provenance"]["source_type"] for r in s2_rails}
    assert "stair_outer_sloped_handrail" not in s2_srcs, f"embedded ST-OUT should be suppressed: {s2_srcs}"
    assert "stair_outer_landing_side" not in s2_srcs, f"embedded LD-S should be suppressed: {s2_srcs}"
    assert "stair_outer_landing_back" in s2_srcs, "non-embedded LD-B should be kept"
    # Flight 1 inner balustrade collides with full-height W-S2-IN1 -> suppressed;
    # Flight 2 inner balustrade only overlaps low curb (300 < 0.5*950) -> kept!
    s2_inner = [r for r in s2_rails if r["provenance"]["source_type"] == "stair_inner_sloped_balustrade"]
    assert len(s2_inner) == 1
    assert _cx(s2_inner[0]) > 11300.0


def test_corridor_railing_inside_concave_l_shape_and_long_span_recovered_and_merged():
    """Channel A tight_wall_env + 10m cap + multi-wing retention + local-frame merge + near_win:
    - Stray 16.2m line & 300mm double-line strip in courtyard notch outside tight_wall_env are rejected;
    - A <=10m 300mm double-line closed LWPOLYLINE (same handle) inside tight_wall_env merges to 1 centered railing;
    - Multi-wing disconnected building keeps railings in BOTH significant wings;
    - Slightly skewed (2 deg) parallel pair at large coordinates merges cleanly in local frame;
    - Distinct equal-length 250mm parallel railings (no wall) stay 2; wall-backed pair merges to 1;
    - Long railing barely touching a window buffer keeps default height (not win_rail_h)."""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # Stray 16.2m line in concave courtyard notch (outside tight_wall_env and >10m) -> REJECT
    msp.add_lwpolyline([(5000.0, 11400.0), (21200.0, 11400.0), (21200.0, 11700.0), (5000.0, 11700.0)], close=True, dxfattribs={"layer": "栏杆"})
    # Stray 300mm strip inside courtyard notch -> REJECT
    msp.add_lwpolyline([(8000.0, 13000.0), (8300.0, 13000.0), (8300.0, 13300.0), (8000.0, 13300.0)], close=True, dxfattribs={"layer": "栏杆"})
    # Legitimate 6.0m closed 300mm double-line railing inside wing 1 (y=200..500) -> KEEP & MERGE to 1
    msp.add_lwpolyline([(5000.0, 200.0), (11000.0, 200.0), (11000.0, 500.0), (5000.0, 500.0)], close=True, dxfattribs={"layer": "栏杆"})
    # Legitimate 2.0m railing inside separate wing 2 (x=50000..58000) -> KEEP (multi-wing)
    msp.add_line((52000.0, 2000.0), (54000.0, 2000.0), dxfattribs={"layer": "栏杆"})
    # Long 6.0m railing barely grazing a small window buffer at x=15000..15300 -> NOT near_win
    msp.add_line((15000.0, 5000.0), (21000.0, 5000.0), dxfattribs={"layer": "栏杆"})
    # Outdoor site fence far outside building -> REJECT
    msp.add_line((0.0, -5000.0), (10000.0, -5000.0), dxfattribs={"layer": "栏杆"})

    # Wing 1: L-shaped (south y=0..10000, east x=28000..40000 y=10000..30000)
    # Wing 2: disconnected wing at x=50000..58000, y=0..8000 (area > 5% of wing 1)
    walls = [
        _make_wall("W-S", 0.0, 0.0, 40000.0, 200.0, 3900.0, 7800.0),
        _make_wall("W-W1", 0.0, 0.0, 200.0, 10000.0, 3900.0, 7800.0),
        _make_wall("W-E", 39800.0, 0.0, 40000.0, 30000.0, 3900.0, 7800.0),
        _make_wall("W-N", 28000.0, 29800.0, 40000.0, 30000.0, 3900.0, 7800.0),
        _make_wall("W-NW", 28000.0, 10000.0, 28200.0, 30000.0, 3900.0, 7800.0),
        _make_wall("W-SW", 0.0, 9800.0, 28000.0, 10000.0, 3900.0, 7800.0),
        # Disconnected Wing 2
        _make_wall("W2-S", 50000.0, 0.0, 58000.0, 200.0, 3900.0, 7800.0),
        _make_wall("W2-N", 50000.0, 7800.0, 58000.0, 8000.0, 3900.0, 7800.0),
        _make_wall("W2-W", 50000.0, 0.0, 50200.0, 8000.0, 3900.0, 7800.0),
        _make_wall("W2-E", 57800.0, 0.0, 58000.0, 8000.0, 3900.0, 7800.0),
    ]
    wins = [_make_window("W-GRAZE", "F2", 14800.0, 5000.0, 1000.0, 1500.0, 3900.0, 900.0, handle="HWG")]
    rails = _build_railings_for_storey(
        doc, {"view_id": "F2", "bbox_mm": [-1000.0, -8000.0, 60000.0, 32000.0]},
        {"transform_2d": _IDENT}, "F2", "二层", 3900.0, 7800.0,
        flight_infos=[], openings=wins, walls=walls,
    )
    layer_rails = [r for r in rails if r["provenance"]["source_type"] == "railing_layer_line"]
    assert len(layer_rails) == 3, f"expected 3 layer railings (wing1 merged + wing2 + long), got {layer_rails}"
    assert not any(Polygon(r["profile_mm"]).centroid.y > 10500.0 for r in layer_rails), "courtyard stray leaked"
    wing1_merged = [r for r in layer_rails if Polygon(r["profile_mm"]).centroid.x < 12000.0][0]
    assert Polygon(wing1_merged["profile_mm"]).centroid.y == pytest.approx(350.0, abs=10.0)
    assert any(Polygon(r["profile_mm"]).centroid.x > 51000.0 for r in layer_rails), "wing 2 railing lost"
    graze_rail = [r for r in layer_rails if 14000.0 < Polygon(r["profile_mm"]).centroid.x < 22000.0][0]
    # Grazing window buffer (<50% overlap, midpoint outside) must keep default_rail_h (1100), not win_rail_h (900)
    assert (graze_rail["z_top_mm"] - graze_rail["z_bottom_mm"]) == pytest.approx(1100.0, abs=1.0)

    # MAJOR #4: Skewed (2 deg) parallel pair at large X coordinate merges accurately in local frame
    import math
    ang = math.radians(2.0)
    dx, dy = 2000.0 * math.cos(ang), 2000.0 * math.sin(ang)
    nx_a, ny_a = -math.sin(ang), math.cos(ang)
    x0, y0 = 100000.0, 50000.0
    skew_segs = [
        ((x0, y0), (x0 + 2000.0, y0), "H1", "RAIL", []),
        ((x0 + nx_a * 50.0, y0 + 50.0), (x0 + dx, y0 + dy + 50.0), "H2", "RAIL", []),
    ]
    skew_merged = _merge_double_line_railing_segs(skew_segs)
    assert len(skew_merged) == 1, f"skewed double-line at large coords failed to merge: {skew_merged}"

    # MINOR #18: Distinct equal-length parallel railings 250mm apart stay 2 without wall, merge with wall
    distinct_segs = [
        ((0.0, 0.0), (2000.0, 0.0), "HA", "RAIL", []),
        ((0.0, 250.0), (2000.0, 250.0), "HB", "RAIL", []),
    ]
    assert len(_merge_double_line_railing_segs(distinct_segs, wall_union=None)) == 2
    parapet_wall = Polygon(_rect(0.0, 0.0, 2000.0, 250.0))
    assert len(_merge_double_line_railing_segs(distinct_segs, wall_union=parapet_wall)) == 1


def test_section_landing_extraction_rise_dims_stair_priority_and_ceiling_filter():
    """Synthetic multi-case section test:
    - Generic/elevator section has 19.200 (near mid), stair-specific section has 18.750 -> pick 18750.0;
    - Section with riser x count = total strings ('150X17=2550', '164.5X15=2468', ignoring tread '280X16=4480')
      recovers asymmetric landing elevation (2468.0) and symmetric (2550.0);
    - Ceiling elevation mark adjacent to '吊顶' is rejected."""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # Stair section A (like 004 c-c): paired rise dimension strings, NO standalone landing elevation text
    msp.add_text("c-c剖面图", height=400.0, dxfattribs={"layer": "DIM_SYMB", "insert": (10000.0, 0.0)})
    msp.add_text("0.000", height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (5000.0, 2000.0)})
    msp.add_text("5.100", height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (5000.0, 7100.0)})
    msp.add_text("164.5X15=2468", height=200.0, dxfattribs={"layer": "PUB_DIM", "insert": (6500.0, 3200.0)})
    msp.add_text("164.5X16=2632", height=200.0, dxfattribs={"layer": "PUB_DIM", "insert": (6500.0, 5800.0)})
    # Tread run string (riser 280 > 210) and bad-sum typo (150*17=2550 != 2500) must be ignored
    msp.add_text("280X16=4480", height=200.0, dxfattribs={"layer": "PUB_DIM", "insert": (9000.0, 4000.0)})
    msp.add_text("150X17=2500", height=200.0, dxfattribs={"layer": "PUB_DIM", "insert": (9000.0, 3200.0)})
    # Ceiling noise near '吊顶' must be ignored
    msp.add_text("2.340", height=200.0, dxfattribs={"layer": "TEXT", "insert": (11000.0, 4340.0)})
    msp.add_text("吊顶", height=200.0, dxfattribs={"layer": "TEXT", "insert": (9800.0, 4340.0)})

    # Single upper-flight rise dim in a separate section on F2 (5100..10200) -> must compute z_hi - 2632 = 7568, NOT 7732
    msp.add_text("d-d剖面图", height=400.0, dxfattribs={"layer": "DIM_SYMB", "insert": (220000.0, 0.0)})
    msp.add_text("5.100", height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (218000.0, 5100.0)})
    msp.add_text("10.200", height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (218000.0, 10200.0)})
    msp.add_text("164.5X16=2632", height=200.0, dxfattribs={"layer": "PUB_DIM", "insert": (219000.0, 8800.0)})

    # Combined stair+elevator section on F3 (10200..14100) must NOT be treated as elevator-only
    msp.add_text("楼、电梯剖面图", height=400.0, dxfattribs={"layer": "PUB_TEXT", "insert": (300000.0, 0.0)})
    msp.add_text("10.200", height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (298000.0, 10200.0)})
    msp.add_text("11.950", height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (298000.0, 11950.0)})
    msp.add_text("14.100", height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (298000.0, 14100.0)})

    # Generic non-stair section with 19.200 (closer to mid 19175!) vs stair-specific section with 18.750 on F5 (16500..21850)
    msp.add_text("1-1剖面图", height=400.0, dxfattribs={"layer": "PUB_TEXT", "insert": (100000.0, 0.0)})
    msp.add_text("16.500", height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (98000.0, 16500.0)})
    msp.add_text("19.200", height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (98000.0, 19200.0)})
    msp.add_text("21.850", height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (98000.0, 21850.0)})

    msp.add_text("2#楼梯B-B剖面图", height=400.0, dxfattribs={"layer": "PUB_TEXT", "insert": (80000.0, 0.0)})
    msp.add_text("16.500", height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (78000.0, 16500.0)})
    msp.add_text("18.750", height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (78000.0, 18750.0)})
    msp.add_text("21.850", height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (78000.0, 21850.0)})

    # Explicit landing mark 409mm below a '吊顶' label (must NOT be killed by ceiling filter)
    msp.add_text("B1楼梯剖面图", height=400.0, dxfattribs={"layer": "PUB_TEXT", "insert": (160000.0, 0.0)})
    msp.add_text("-4.500", height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (158000.0, 0.0)})
    msp.add_text("0.000", height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (158000.0, 4500.0)})
    msp.add_text("-1.904", height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (158000.0, 2596.0)})
    msp.add_text("吊顶", height=200.0, dxfattribs={"layer": "TEXT", "insert": (156500.0, 3005.0)})
    msp.add_text("173.1X11=1904", height=200.0, dxfattribs={"layer": "A-Anno-Dims", "insert": (162000.0, 3200.0)})

    storeys = [
        {"storey_id": "B1", "z_bottom_mm": -4500.0, "z_top_mm": 0.0},
        {"storey_id": "F1", "z_bottom_mm": 0.0, "z_top_mm": 5100.0},
        {"storey_id": "F2", "z_bottom_mm": 5100.0, "z_top_mm": 10200.0},
        {"storey_id": "F3", "z_bottom_mm": 10200.0, "z_top_mm": 14100.0},
        {"storey_id": "F5", "z_bottom_mm": 16500.0, "z_top_mm": 21850.0},
    ]
    res = extract_stair_landing_elevations_from_sections(doc, storeys)
    assert "B1" in res and res["B1"][0] == pytest.approx(-1904.0, abs=5.0), f"B1 explicit mark displaced by rise dim or ceiling filter: {res}"
    assert "F1" in res and any(abs(z - 2468.0) <= 5.0 for z in res["F1"]), f"F1 rise dim missing: {res}"
    assert not any(abs(z - 2632.0) <= 5.0 for z in res["F1"]), f"phantom upper-flight 2632.0 leaked: {res['F1']}"
    assert not any(abs(z - 2500.0) <= 5.0 for z in res["F1"]), f"bad-sum rise dim 2500.0 leaked: {res['F1']}"
    assert not any(abs(z - 2340.0) <= 5.0 for z in res["F1"]), f"ceiling noise leaked: {res}"
    assert not any(abs(z - 4480.0) <= 5.0 for z in res["F1"]), f"tread dim leaked: {res}"
    assert res.get("F2") == [pytest.approx(7568.0, abs=5.0)], f"single upper-flight rise dim should yield z_hi - d = 7568.0: {res.get('F2')}"
    assert res.get("F3") == [pytest.approx(11950.0, abs=5.0)], f"combined 楼、电梯剖面图 should keep stair priority: {res.get('F3')}"
    # MAJOR #3: F5 must return ONLY tier-6 18750.0 so generic 19200.0 closer to mid-height cannot win downstream
    assert res.get("F5") == [pytest.approx(18750.0, abs=5.0)], f"stair section should exclusively outrank generic section: {res.get('F5')}"


def test_breakline_truncated_both_flights_inherit_full_shaft_template():
    """When both flights of a double-flight stair on F2 are cut short (5 treads -> impossible
    riser > 220mm for 3900mm storey height) while F3 in the same shaft has 10 full treads,
    F2 inherits the full 10-tread flight geometry from the shaft template with 1-to-1 handle
    merging, completed_from_template=True, warning, and downgraded confidence."""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # F2 (y=0..5000): truncated 5-step (6 lines) flights with distinct handles
    f2_w_handles: list[str] = []
    f2_e_handles: list[str] = []
    for i in range(6):
        y = 1000.0 + i * 280.0
        f2_w_handles.append(str(msp.add_line((0.0, y), (1400.0, y), dxfattribs={"layer": "STAIR"}).dxf.handle))
        f2_e_handles.append(str(msp.add_line((1600.0, y), (3000.0, y), dxfattribs={"layer": "STAIR"}).dxf.handle))
    msp.add_text("上", height=200.0, dxfattribs={"insert": (700.0, 800.0)})
    msp.add_text("下", height=200.0, dxfattribs={"insert": (2300.0, 800.0)})

    # F3 (shifted +20000 in X): full 10-step (11 lines) flights in same shaft
    for i in range(11):
        y = 1000.0 + i * 280.0
        msp.add_line((20000.0, y), (21400.0, y), dxfattribs={"layer": "STAIR"})
        msp.add_line((21600.0, y), (23000.0, y), dxfattribs={"layer": "STAIR"})
    msp.add_text("上", height=200.0, dxfattribs={"insert": (20700.0, 800.0)})
    msp.add_text("下", height=200.0, dxfattribs={"insert": (22300.0, 800.0)})

    entries = [
        {
            "view": {"view_id": "F2", "storey_name": "二层", "bbox_mm": [-500.0, 0.0, 5000.0, 6000.0]},
            "frame": {"transform_2d": _IDENT},
            "storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 5100.0, "z_top_mm": 9000.0,
            "openings": [], "walls": [],
        },
        {
            "view": {"view_id": "F3", "storey_name": "三层", "bbox_mm": [19500.0, 0.0, 25000.0, 6000.0]},
            "frame": {"transform_2d": [[1.0, 0.0, -20000.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
            "storey_id": "F3", "storey_name": "三层", "z_bottom_mm": 9000.0, "z_top_mm": 12900.0,
            "openings": [], "walls": [],
        },
    ]
    st_map, _, _ = build_stairs_and_railings_across_storeys(doc, entries)
    f2_flights = sorted(
        [e for e in st_map["F2"] if e["ifc_class"] == "IfcStairFlight"],
        key=lambda e: Polygon(e["profile_mm"]).centroid.x,
    )
    assert len(f2_flights) == 2
    for fl in f2_flights:
        p = Polygon(fl["profile_mm"])
        assert (p.bounds[3] - p.bounds[1]) >= 2700.0, f"F2 flight remained truncated: {p.bounds}"
        assert fl["z_top_mm"] >= 6800.0, f"F2 lower/upper flight z_top wrong: {fl['z_top_mm']}"
        assert fl["provenance"].get("completed_from_template") is True
        assert "completed_from_shaft_template" in (fl.get("warnings") or [])
        assert fl["confidence"] <= 0.55
    # Strict 1-to-1 handle pairing: west flight gets west local handles only, east gets east only
    w_hdls = set(f2_flights[0]["provenance"]["handles"])
    e_hdls = set(f2_flights[1]["provenance"]["handles"])
    assert w_hdls & set(f2_w_handles) and not (w_hdls & set(f2_e_handles))
    assert e_hdls & set(f2_e_handles) and not (e_hdls & set(f2_w_handles))

    # Also verify len(grp) == 1 branch marks ONLY the synthesized missing flight
    doc_one = ezdxf.new("R2010")
    m1 = doc_one.modelspace()
    f1_w_hdls = [str(m1.add_line((0.0, 1000.0 + i * 280.0), (1400.0, 1000.0 + i * 280.0), dxfattribs={"layer": "STAIR"}).dxf.handle) for i in range(11)]
    m1.add_text("上", height=200.0, dxfattribs={"insert": (700.0, 800.0)})
    for i in range(11):
        y = 1000.0 + i * 280.0
        m1.add_line((20000.0, y), (21400.0, y), dxfattribs={"layer": "STAIR"})
        m1.add_line((21600.0, y), (23000.0, y), dxfattribs={"layer": "STAIR"})
    m1.add_text("上", height=200.0, dxfattribs={"insert": (20700.0, 800.0)})
    m1.add_text("下", height=200.0, dxfattribs={"insert": (22300.0, 800.0)})
    st_one, _, _ = build_stairs_and_railings_across_storeys(doc_one, [
        {
            "view": {"view_id": "F1", "storey_name": "首层", "bbox_mm": [-500.0, 0.0, 5000.0, 6000.0]},
            "frame": {"transform_2d": _IDENT},
            "storey_id": "F1", "storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 3900.0,
            "openings": [], "walls": [],
        },
        {
            "view": {"view_id": "F2", "storey_name": "二层", "bbox_mm": [19500.0, 0.0, 25000.0, 6000.0]},
            "frame": {"transform_2d": [[1.0, 0.0, -20000.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
            "storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 3900.0, "z_top_mm": 7800.0,
            "openings": [], "walls": [],
        },
    ])
    f1_fl = sorted([e for e in st_one["F1"] if e["ifc_class"] == "IfcStairFlight"], key=lambda e: Polygon(e["profile_mm"]).centroid.x)
    assert len(f1_fl) == 2
    assert not f1_fl[0]["provenance"].get("completed_from_template")
    assert f1_fl[1]["provenance"].get("completed_from_template") is True
    assert "completed_from_shaft_template" in (f1_fl[1].get("warnings") or [])
    assert f1_fl[1]["confidence"] <= 0.55
    assert set(f1_fl[1]["provenance"]["handles"]) & set(f1_w_hdls)
