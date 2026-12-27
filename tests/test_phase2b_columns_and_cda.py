# -*- coding: utf-8 -*-
"""Phase 2B-2 unit tests: Z-span-aware column gap bridging and CDA calibration."""

from __future__ import annotations

from shapely.geometry import Polygon

from cad2bim.elements.column_detector import fill_vertical_column_gaps
from cad2bim.pipeline.cross_discipline_audit import audit_arch_struct_alignment


def _rect(cx: float, cy: float, w: float = 500.0, h: float = 500.0) -> list[list[float]]:
    hw, hh = 0.5 * w, 0.5 * h
    return [
        [cx - hw, cy - hh],
        [cx + hw, cy - hh],
        [cx + hw, cy + hh],
        [cx - hw, cy + hh],
    ]


def _make_col(
    eid: str,
    sid: str,
    cx: float,
    cy: float,
    zb: float,
    zt: float,
    *,
    w: float = 500.0,
    h: float = 500.0,
    handles: list[str] | None = None,
    view_id: str = "ST-01",
    storey_name: str | None = None,
) -> dict:
    return {
        "element_id": eid,
        "category": "column",
        "ifc_class": "IfcColumn",
        "predefined_type": None,
        "storey_id": sid,
        "storey_name": storey_name or sid,
        "geometry_type": "vertical_extrusion",
        "profile_mm": _rect(cx, cy, w, h),
        "z_bottom_mm": zb,
        "z_top_mm": zt,
        "provenance": {
            "file": "structure.dxf",
            "view_id": view_id,
            "handles": list(handles or []),
            "source_type": "column_contour",
        },
        "fallback_reasons": [],
        "confidence": 0.75,
        "warnings": [],
    }


def _make_wall(
    eid: str,
    sid: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    zb: float,
    zt: float,
    thick: float = 200.0,
) -> dict:
    if abs(y1 - y0) <= abs(x1 - x0):
        prof = [
            [min(x0, x1), y0 - 0.5 * thick],
            [max(x0, x1), y0 - 0.5 * thick],
            [max(x0, x1), y0 + 0.5 * thick],
            [min(x0, x1), y0 + 0.5 * thick],
        ]
    else:
        prof = [
            [x0 - 0.5 * thick, min(y0, y1)],
            [x0 + 0.5 * thick, min(y0, y1)],
            [x0 + 0.5 * thick, max(y0, y1)],
            [x0 - 0.5 * thick, max(y0, y1)],
        ]
    return {
        "element_id": eid,
        "category": "wall",
        "ifc_class": "IfcWall",
        "predefined_type": None,
        "storey_id": sid,
        "storey_name": sid,
        "geometry_type": "vertical_extrusion",
        "profile_mm": prof,
        "centerline_mm": [[x0, y0], [x1, y1]],
        "thickness_mm": thick,
        "z_bottom_mm": zb,
        "z_top_mm": zt,
        "provenance": {
            "file": "architecture.dxf",
            "view_id": sid,
            "handles": [f"W-{eid}"],
            "source_type": "computed_double_line",
        },
    }


def _make_slab(
    eid: str,
    sid: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    zb: float,
    zt: float,
    *,
    predef: str = "FLOOR",
) -> dict:
    return {
        "element_id": eid,
        "category": "slab",
        "ifc_class": "IfcSlab",
        "predefined_type": predef,
        "storey_id": sid,
        "storey_name": sid,
        "geometry_type": "vertical_extrusion",
        "profile_mm": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        "z_bottom_mm": zb,
        "z_top_mm": zt,
        "provenance": {
            "file": "structure.dxf",
            "view_id": sid,
            "handles": [f"S-{eid}"],
            "source_type": "beam_col_polygonize_slab",
        },
    }


def _make_beam(
    eid: str,
    sid: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    zb: float,
    zt: float,
    *,
    width: float = 250.0,
    z_source: str | None = None,
    label: str | None = None,
    view_title: str | None = None,
) -> dict:
    hw = 0.5 * width
    if abs(y1 - y0) <= abs(x1 - x0):
        prof = [[x0, y0 - hw], [x1, y0 - hw], [x1, y0 + hw], [x0, y0 + hw]]
    else:
        prof = [[x0 - hw, y0], [x0 + hw, y0], [x0 + hw, y1], [x0 - hw, y1]]
    prov: dict = {
        "file": "structure.dxf",
        "view_id": "ST-BM",
        "handles": [f"B-{eid}"],
        "source_type": "explicit_drawing",
        "source_detail": "struct_double_line_beam",
    }
    if z_source is not None:
        prov["z_source"] = z_source
    if label is not None:
        prov["label"] = label
    if view_title is not None:
        prov["view_title"] = view_title
    return {
        "element_id": eid,
        "category": "beam",
        "ifc_class": "IfcBeam",
        "predefined_type": None,
        "storey_id": sid,
        "storey_name": sid,
        "geometry_type": "vertical_extrusion",
        "profile_mm": prof,
        "centerline_mm": [[x0, y0], [x1, y1]],
        "width_mm": width,
        "z_bottom_mm": zb,
        "z_top_mm": zt,
        "provenance": prov,
    }


def _make_box_walls(sid: str, x0: float, y0: float, x1: float, y1: float, zb: float, zt: float) -> list[dict]:
    return [
        _make_wall(f"{sid}-S", sid, x0, y0, x1, y0, zb, zt),
        _make_wall(f"{sid}-N", sid, x0, y1, x1, y1, zb, zt),
        _make_wall(f"{sid}-W", sid, x0, y0, x0, y1, zb, zt),
        _make_wall(f"{sid}-E", sid, x1, y0, x1, y1, zb, zt),
    ]


# ---------------------------------------------------------------------------
# 1. Column penthouse gap bridge (Z-span aware)
# ---------------------------------------------------------------------------
def test_fill_vertical_column_gaps_bridges_penthouse_subcolumn_only_when_shaft_missing():
    elev_map = {
        "F4": {"storey_id": "F4", "storey_name": "四层", "z_bottom_mm": 11400.0, "z_top_mm": 15000.0},
        "F5": {"storey_id": "F5", "storey_name": "五层", "z_bottom_mm": 15000.0, "z_top_mm": 18600.0},
        "RF": {"storey_id": "RF", "storey_name": "屋顶层", "z_bottom_mm": 18600.0, "z_top_mm": 20400.0},
    }
    cols = {
        "F4": [
            # Aligned with F5 penthouse sub-column (missing F5 main shaft -> MUST bridge 15000..18600)
            _make_col("C-F4-001", "F4", 1000.0, 1000.0, 11400.0, 15000.0, handles=["H_F4_1"], storey_name="四层"),
            # Already has F5 main shaft + penthouse sub-column -> MUST NOT duplicate
            _make_col("C-F4-002", "F4", 5000.0, 1000.0, 11400.0, 15000.0, handles=["H_F4_2"], storey_name="四层"),
            # Offset 500 mm from lone penthouse column -> MUST leave untouched
            _make_col("C-F4-003", "F4", 9000.0, 1000.0, 11400.0, 15000.0, handles=["H_F4_3"], storey_name="四层"),
            # Inside negative zone (stairwell void) -> MUST block and hold out
            _make_col("C-F4-004", "F4", 13000.0, 1000.0, 11400.0, 15000.0, handles=["H_F4_4"], storey_name="四层"),
        ],
        "F5": [
            _make_col("C-F5-PENT-1", "F5", 1060.0, 1000.0, 18600.0, 20400.0, handles=["H_F5_P1"], view_id="ST-04", storey_name="五层"),
            _make_col("C-F5-MAIN-2", "F5", 5000.0, 1000.0, 15000.0, 18600.0, handles=["H_F5_M2"], view_id="ST-14", storey_name="五层"),
            _make_col("C-F5-PENT-2", "F5", 5000.0, 1000.0, 18600.0, 20400.0, handles=["H_F5_P2"], view_id="ST-04", storey_name="五层"),
            _make_col("C-F5-LONE", "F5", 9500.0, 1000.0, 18600.0, 20400.0, handles=["H_F5_L"], view_id="ST-04", storey_name="五层"),
            _make_col("C-F5-VOID", "F5", 13000.0, 1000.0, 18600.0, 20400.0, handles=["H_F5_V"], view_id="ST-04", storey_name="五层"),
        ],
    }
    neg_zones = {
        "F5": [(Polygon([(12500.0, 500.0), (13500.0, 500.0), (13500.0, 1500.0), (12500.0, 1500.0)]), "stairwell")]
    }
    held: list[dict] = []

    filled = fill_vertical_column_gaps(cols, elev_map, negative_zones_by_storey=neg_zones, held_out=held)
    assert filled == 1
    assert len(cols["F5"]) == 6

    bridged = cols["F5"][-1]
    assert bridged["storey_id"] == "F5"
    assert bridged["z_bottom_mm"] == 15000.0
    assert bridged["z_top_mm"] == 18600.0
    assert bridged["provenance"]["source_detail"] == "vertical_gap_filled_to_upper_segment"
    assert "column_vertical_gap_inferred" in bridged["fallback_reasons"]
    assert "column_vertical_gap_inferred" in bridged["provenance"]["fallback_reasons"]
    assert bridged["evidence_tier"] == "T3_HEURISTIC"
    assert set(bridged["provenance"]["handles"]) == {"H_F4_1", "H_F5_P1"}
    assert bridged["provenance"]["handles"]

    # Negative zone block recorded in held_out
    assert any(h["reason_code"] == "vertical_fill_blocked_stairwell" and h["storey_id"] == "F5" for h in held)


def test_fill_vertical_column_gaps_middle_storey_ignores_non_overlapping_subcolumn():
    elev_map = {
        "F1": {"storey_id": "F1", "storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 4000.0},
        "F2": {"storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 4000.0, "z_top_mm": 8000.0},
        "F3": {"storey_id": "F3", "storey_name": "三层", "z_bottom_mm": 8000.0, "z_top_mm": 12000.0},
    }
    cols = {
        "F1": [_make_col("C1", "F1", 1000.0, 1000.0, 0.0, 4000.0, handles=["H1"])],
        "F2": [_make_col("C2_SUB", "F2", 1000.0, 1000.0, 8000.0, 9800.0, handles=["H2S"])],
        "F3": [_make_col("C3", "F3", 1000.0, 1000.0, 8000.0, 12000.0, handles=["H3"])],
    }
    filled = fill_vertical_column_gaps(cols, elev_map)
    assert filled == 1
    assert any(c["z_bottom_mm"] == 4000.0 and c["z_top_mm"] == 8000.0 for c in cols["F2"])


# ---------------------------------------------------------------------------
# 2. CDA prefers contiguous Z-segment when upper storey has main + penthouse cols
# ---------------------------------------------------------------------------
def test_cda_vertical_continuity_prefers_contiguous_main_shaft_over_penthouse_segment():
    storeys = [
        {"storey_id": "F4", "storey_name": "四层", "elevation_mm": 11400.0},
        {"storey_id": "F5", "storey_name": "五层", "elevation_mm": 15000.0},
    ]
    elements = [
        *_make_box_walls("F4", 0.0, 0.0, 10000.0, 10000.0, 11400.0, 15000.0),
        *_make_box_walls("F5", 0.0, 0.0, 10000.0, 10000.0, 15000.0, 18600.0),
        _make_col("C-F4-001", "F4", 2000.0, 2000.0, 11400.0, 15000.0, handles=["L1"]),
        # Penthouse segment intentionally listed FIRST with identical XY/IoU
        _make_col("C-F5-PENT", "F5", 2000.0, 2000.0, 18600.0, 20400.0, handles=["P1"], view_id="ST-04"),
        _make_col("C-F5-MAIN", "F5", 2000.0, 2000.0, 15000.0, 18600.0, handles=["M1"], view_id="ST-14"),
        # Second column genuinely missing F5 main shaft -> MUST still report HIGH 3600 mm gap
        _make_col("C-F4-002", "F4", 8000.0, 2000.0, 11400.0, 15000.0, handles=["L2"]),
        _make_col("C-F5-PENT-ONLY", "F5", 8000.0, 2000.0, 18600.0, 20400.0, handles=["P2"], view_id="ST-04"),
    ]
    rep = audit_arch_struct_alignment(elements, storeys)
    gaps = [f for f in rep["review_queue"] if f["code"] == "COLUMN_VERTICAL_GAP"]
    assert len(gaps) == 1
    assert gaps[0]["severity"] == "HIGH"
    assert gaps[0]["element_ids"] == ["C-F4-002", "C-F5-PENT-ONLY"]
    assert abs(gaps[0]["metric_mm"] - 3600.0) < 1.0


# ---------------------------------------------------------------------------
# 3. CDA basement envelope calibration
# ---------------------------------------------------------------------------
def test_cda_basement_wider_garage_and_partial_basement_vs_stray_column():
    storeys = [
        {"storey_id": "B1", "storey_name": "地下室", "elevation_mm": -4500.0},
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
    ]
    elements = [
        # B1 basement garage slab & walls extend 12 m left of F1 tower (x = -12000..10000)
        *_make_box_walls("B1", -12000.0, 0.0, 10000.0, 10000.0, -4500.0, -50.0),
        _make_slab("S-B1-FLOOR", "B1", -12000.0, 0.0, 10000.0, 10000.0, -4620.0, -4500.0),
        # F1 tower only spans x = 0..10000
        *_make_box_walls("F1", 0.0, 0.0, 10000.0, 10000.0, 0.0, 3900.0),
        _make_slab("S-F1-FLOOR", "F1", 0.0, 0.0, 10000.0, 10000.0, -120.0, 0.0),
        # Garage column inside B1 slab/walls, 12 m outside F1 tower -> MUST NOT be flagged
        _make_col("C-B1-GARAGE", "B1", -11500.0, 5000.0, -4500.0, -50.0, handles=["BG"]),
        # Truly stray floating column 10 m outside B1 slab/walls -> MUST be flagged
        _make_col("C-B1-STRAY", "B1", 20000.0, 5000.0, -4500.0, -50.0, handles=["BS"]),
    ]
    rep = audit_arch_struct_alignment(elements, storeys)
    outside = [f for f in rep["review_queue"] if f["code"] == "COLUMN_OUTSIDE_ARCH_ENVELOPE"]
    outside_ids = [f["element_ids"][0] for f in outside]
    assert "C-B1-GARAGE" not in outside_ids
    assert "C-B1-STRAY" in outside_ids


def test_cda_partial_basement_columns_supporting_f1_tower_not_flagged():
    storeys = [
        {"storey_id": "B1", "storey_name": "地下室", "elevation_mm": -4500.0},
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
    ]
    elements = [
        # Partial basement encloses only north half (y = 13000..28000)
        *_make_box_walls("B1", 0.0, 13000.0, 22000.0, 28000.0, -4500.0, -50.0),
        _make_slab("S-B1-FLOOR", "B1", 0.0, 13000.0, 22000.0, 28000.0, -4620.0, -4500.0),
        # F1 tower spans full building (y = 0..28000)
        *_make_box_walls("F1", 0.0, 0.0, 22000.0, 28000.0, 0.0, 3900.0),
        _make_slab("S-F1-FLOOR", "F1", 0.0, 0.0, 22000.0, 28000.0, -120.0, 0.0),
        # B1 foundation column directly supporting F1 column in south half -> NOT flagged
        _make_col("C-B1-SUP", "B1", 4000.0, 1000.0, -4800.0, -50.0, handles=["B1S"]),
        _make_col("C-F1-SUP", "F1", 4000.0, 1000.0, -50.0, 3850.0, handles=["F1S"]),
        # B1 column inside F1 footprint with NO F1 column above it -> STILL flagged
        _make_col("C-B1-UNSUP", "B1", 12000.0, 1000.0, -4800.0, -50.0, handles=["B1U"]),
    ]
    rep = audit_arch_struct_alignment(elements, storeys)
    outside = [f for f in rep["review_queue"] if f["code"] == "COLUMN_OUTSIDE_ARCH_ENVELOPE"]
    outside_ids = [f["element_ids"][0] for f in outside]
    assert "C-B1-SUP" not in outside_ids
    assert "C-B1-UNSUP" in outside_ids


# ---------------------------------------------------------------------------
# 4. CDA ground grade beams below slab-on-grade vs upper-storey offsets
# ---------------------------------------------------------------------------
def test_cda_f1_grade_beams_below_sog_classified_low_while_f2_offset_stays_high():
    storeys = [
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
        {"storey_id": "F2", "storey_name": "二层", "elevation_mm": 3900.0},
    ]
    elements = [
        # F1 slab-on-grade at z=0.0 with explicit grade beam at z=-500.0
        _make_slab("S-F1-FLOOR", "F1", 0.0, 0.0, 10000.0, 10000.0, -110.0, 0.0),
        _make_beam(
            "B-F1-GB1", "F1", 0.0, 5000.0, 10000.0, 5000.0, -1000.0, -500.0,
            z_source="beam_plan_explicit_z", label="L7(2) 200x500",
        ),
        # F2 slab at z=3800.0 with overlapping beam offset by 100 mm (3700) and 150 mm (3650)
        _make_slab("S-F2-FLOOR", "F2", 0.0, 0.0, 10000.0, 10000.0, 3680.0, 3800.0),
        _make_beam(
            "B-F2-100", "F2", 0.0, 3000.0, 10000.0, 3000.0, 3200.0, 3700.0,
            z_source="beam_plan_explicit_z",
        ),
        _make_beam(
            "B-F2-150", "F2", 0.0, 7000.0, 10000.0, 7000.0, 3150.0, 3650.0,
            z_source="beam_plan_explicit_z",
        ),
    ]
    rep = audit_arch_struct_alignment(elements, storeys)
    queue = rep["review_queue"]

    grade_findings = [f for f in queue if f["code"] == "GROUND_GRADE_BEAM_BELOW_SOG"]
    assert len(grade_findings) == 1
    assert grade_findings[0]["severity"] == "LOW"
    assert grade_findings[0]["storey_id"] == "F1"
    assert abs(grade_findings[0]["metric_mm"] - 500.0) < 1.0

    # No HIGH SLAB_BEAM_TOP_OFFSET on F1
    f1_offsets = [f for f in queue if f["code"] == "SLAB_BEAM_TOP_OFFSET" and f["storey_id"] == "F1"]
    assert f1_offsets == []

    # F2 offsets MUST still be flagged as SLAB_BEAM_TOP_OFFSET (100 mm MEDIUM, 150 mm HIGH)
    f2_offsets = [f for f in queue if f["code"] == "SLAB_BEAM_TOP_OFFSET" and f["storey_id"] == "F2"]
    assert len(f2_offsets) == 2
    by_off = {round(f["metric_mm"]): f["severity"] for f in f2_offsets}
    assert by_off[100] == "MEDIUM"
    assert by_off[150] == "HIGH"


def test_cda_f1_small_offset_or_untagged_deep_beam_stays_slab_beam_top_offset():
    storeys = [{"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0}]
    elements = [
        _make_slab("S-F1-FLOOR", "F1", 0.0, 0.0, 10000.0, 10000.0, -110.0, 0.0),
        # 200 mm offset (within 50..250 mm range) even with explicit z_source -> STILL HIGH SLAB_BEAM_TOP_OFFSET
        _make_beam("B-F1-200", "F1", 0.0, 2000.0, 10000.0, 2000.0, -700.0, -200.0, z_source="beam_plan_explicit_z"),
        # 500 mm below slab WITHOUT grade/explicit provenance -> STILL HIGH SLAB_BEAM_TOP_OFFSET
        _make_beam("B-F1-UNEXPLAINED", "F1", 0.0, 7000.0, 10000.0, 7000.0, -1000.0, -500.0),
    ]
    rep = audit_arch_struct_alignment(elements, storeys)
    offsets = [f for f in rep["review_queue"] if f["code"] == "SLAB_BEAM_TOP_OFFSET"]
    assert len(offsets) == 2
    assert all(f["severity"] == "HIGH" for f in offsets)
    assert not any(f["code"] == "GROUND_GRADE_BEAM_BELOW_SOG" for f in rep["review_queue"])
