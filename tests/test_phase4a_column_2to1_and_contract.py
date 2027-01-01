# -*- coding: utf-8 -*-
"""Phase 4A unit tests: Generic PKPM 2:1 column reconciliation & contract RF roof calibration."""

from __future__ import annotations

import math

import pytest
from shapely.affinity import rotate as shp_rotate
from shapely.geometry import Polygon

from cad2bim.agent.contract_compiler import check_model_against_contract
from cad2bim.elements.column_detector import (
    fill_vertical_column_gaps,
    reconcile_2to1_enlarged_columns,
)


def _rect_bounds(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _rect_center(cx: float, cy: float, w: float, h: float, angle_deg: float = 0.0) -> list[list[float]]:
    poly = Polygon(_rect_bounds(cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h))
    if angle_deg:
        poly = shp_rotate(poly, angle_deg, origin=(cx, cy))
    return [[round(x, 2), round(y, 2)] for x, y in list(poly.exterior.coords)[:-1]]


def _make_col(
    eid: str,
    sid: str,
    profile_mm: list[list[float]],
    zb: float,
    zt: float,
    *,
    handles: list[str] | None = None,
    view_id: str = "ST-15",
) -> dict:
    return {
        "element_id": eid,
        "category": "column",
        "ifc_class": "IfcColumn",
        "predefined_type": None,
        "storey_id": sid,
        "storey_name": sid,
        "geometry_type": "vertical_extrusion",
        "profile_mm": profile_mm,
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


def _storey_elev_map() -> dict[str, dict]:
    return {
        "F1": {"storey_id": "F1", "storey_name": "F1", "z_bottom_mm": 0.0, "z_top_mm": 5050.0},
        "F2": {"storey_id": "F2", "storey_name": "F2", "z_bottom_mm": 5050.0, "z_top_mm": 8950.0},
        "F3": {"storey_id": "F3", "storey_name": "F3", "z_bottom_mm": 8950.0, "z_top_mm": 12850.0},
    }


def test_reconcile_1300_square_offcenter_225mm_to_650():
    # Matches real PKPM off-center anchoring: centroid offset 225 mm, full overlap = 1.0
    lo_prof = _rect_bounds(23050.0, 11300.0, 24350.0, 12600.0)
    hi_prof = _rect_bounds(23375.0, 11400.0, 24025.0, 12050.0)
    cols = {
        "F1": [_make_col("C-F1-001", "F1", lo_prof, -1850.0, 5050.0, handles=["8CE6"])],
        "F2": [_make_col("C-F2-096", "F2", hi_prof, 5050.0, 8950.0, handles=["9A10"], view_id="ST-32")],
    }

    changed = reconcile_2to1_enlarged_columns(cols, _storey_elev_map())
    assert changed == 1

    c_lo = cols["F1"][0]
    assert c_lo["element_id"] == "C-F1-001"
    assert c_lo["z_bottom_mm"] == -1850.0
    assert c_lo["z_top_mm"] == 5050.0
    assert c_lo["profile_mm"] == hi_prof
    assert c_lo["profile_mm"] is not cols["F2"][0]["profile_mm"]
    assert c_lo["provenance"]["handles"] == ["8CE6"]
    assert c_lo["provenance"]["downscaled_from_2to1"] is True
    assert c_lo["provenance"]["orig_2to1_size_mm"] == [1300.0, 1300.0]
    assert c_lo["provenance"]["ref_1to1_col_id"] == "C-F2-096"

    # Idempotent on repeated pass
    assert reconcile_2to1_enlarged_columns(cols, _storey_elev_map()) == 0


def test_reconcile_1000x800_rect_partial_overlap_075_to_500x400():
    # Centroid offset 300 mm in Y, intersection area / c_hi.area = 0.75 (>= 0.70)
    lo_prof = _rect_bounds(56300.0, 19300.0, 57300.0, 20100.0)
    hi_prof = _rect_bounds(56550.0, 19800.0, 57050.0, 20200.0)
    cols = {
        "F1": [_make_col("C-F1-010", "F1", lo_prof, -1850.0, 5050.0, handles=["8CFD"])],
        "F2": [_make_col("C-F2-106", "F2", hi_prof, 5050.0, 8950.0, handles=["9B02"], view_id="ST-32")],
    }

    changed = reconcile_2to1_enlarged_columns(cols, _storey_elev_map())
    assert changed == 1
    c_lo = cols["F1"][0]
    assert c_lo["profile_mm"] == hi_prof
    assert c_lo["provenance"]["handles"] == ["8CFD"]
    assert c_lo["provenance"]["downscaled_from_2to1"] is True
    assert c_lo["provenance"]["orig_2to1_size_mm"] == [1000.0, 800.0]
    assert c_lo["provenance"]["ref_1to1_col_id"] == "C-F2-106"


def test_reconcile_leaves_stepped_and_transfer_and_unsafe_cases_unchanged():
    # Stepped concrete column 850x850 over 750x750 (ratio 1.133)
    p_step_lo = _rect_center(1000.0, 1000.0, 850.0, 850.0)
    p_step_hi = _rect_center(1000.0, 1000.0, 750.0, 750.0)
    # Transfer column 1200x1200 over 400x400 (ratio 3.0)
    p_xfer_lo = _rect_center(5000.0, 1000.0, 1200.0, 1200.0)
    p_xfer_hi = _rect_center(5000.0, 1000.0, 400.0, 400.0)
    # Orientation mismatch: 1000x800 (X-long) over 400x500 (Y-long)
    p_rot_lo = _rect_center(9000.0, 1000.0, 1000.0, 800.0)
    p_rot_hi = _rect_center(9000.0, 1000.0, 400.0, 500.0)
    # Overlap < 0.70 (1000x800 vs 500x400 shifted +350mm in Y -> 250/400 = 0.625)
    p_lowov_lo = _rect_bounds(12500.0, 600.0, 13500.0, 1400.0)
    p_lowov_hi = _rect_bounds(12750.0, 1150.0, 13250.0, 1550.0)
    # Below 800 mm short side threshold (700x700 over 350x350)
    p_small_lo = _rect_center(17000.0, 1000.0, 700.0, 700.0)
    p_small_hi = _rect_center(17000.0, 1000.0, 350.0, 350.0)
    # No upper column match
    p_orphan_lo = _rect_center(21000.0, 1000.0, 1300.0, 1300.0)
    # Two separate 600x600 columns inside one 1300x1300 pier
    p_multi_lo = _rect_bounds(24000.0, 350.0, 25300.0, 1650.0)
    p_multi_hi1 = _rect_bounds(24020.0, 700.0, 24620.0, 1300.0)
    p_multi_hi2 = _rect_bounds(24680.0, 700.0, 25280.0, 1300.0)
    # Non-rectangular L-shaped column (rectangularity < 0.90)
    p_lshape_lo = [
        [28000.0, 0.0], [29200.0, 0.0], [29200.0, 400.0],
        [28400.0, 400.0], [28400.0, 1200.0], [28000.0, 1200.0],
    ]
    p_lshape_hi = _rect_bounds(28000.0, 0.0, 28600.0, 600.0)

    cols = {
        "F1": [
            _make_col("C-STEP", "F1", p_step_lo, 0.0, 5050.0),
            _make_col("C-XFER", "F1", p_xfer_lo, 0.0, 5050.0),
            _make_col("C-ROT", "F1", p_rot_lo, 0.0, 5050.0),
            _make_col("C-LOWOV", "F1", p_lowov_lo, 0.0, 5050.0),
            _make_col("C-SMALL", "F1", p_small_lo, 0.0, 5050.0),
            _make_col("C-ORPHAN", "F1", p_orphan_lo, 0.0, 5050.0),
            _make_col("C-MULTI", "F1", p_multi_lo, 0.0, 5050.0),
            _make_col("C-LSHAPE", "F1", p_lshape_lo, 0.0, 5050.0),
        ],
        "F2": [
            _make_col("U-STEP", "F2", p_step_hi, 5050.0, 8950.0),
            _make_col("U-XFER", "F2", p_xfer_hi, 5050.0, 8950.0),
            _make_col("U-ROT", "F2", p_rot_hi, 5050.0, 8950.0),
            _make_col("U-LOWOV", "F2", p_lowov_hi, 5050.0, 8950.0),
            _make_col("U-SMALL", "F2", p_small_hi, 5050.0, 8950.0),
            _make_col("U-MULTI-1", "F2", p_multi_hi1, 5050.0, 8950.0),
            _make_col("U-MULTI-2", "F2", p_multi_hi2, 5050.0, 8950.0),
            _make_col("U-LSHAPE", "F2", p_lshape_hi, 5050.0, 8950.0),
        ],
    }
    orig_profiles = {c["element_id"]: [list(p) for p in c["profile_mm"]] for c in cols["F1"]}

    changed = reconcile_2to1_enlarged_columns(cols, _storey_elev_map())
    assert changed == 0
    for c in cols["F1"]:
        assert c["profile_mm"] == orig_profiles[c["element_id"]]
        assert "downscaled_from_2to1" not in c["provenance"]


def test_reconcile_rotated_matching_orientation():
    lo_prof = _rect_center(3000.0, 3000.0, 1000.0, 800.0, angle_deg=30.0)
    hi_prof = _rect_center(3100.0, 3050.0, 500.0, 400.0, angle_deg=30.0)
    cols = {
        "F1": [_make_col("C-F1-R1", "F1", lo_prof, 0.0, 5050.0, handles=["R01"])],
        "F2": [_make_col("C-F2-R1", "F2", hi_prof, 5050.0, 8950.0, handles=["R02"])],
    }

    assert reconcile_2to1_enlarged_columns(cols, _storey_elev_map()) == 1
    assert cols["F1"][0]["profile_mm"] == hi_prof
    assert cols["F1"][0]["provenance"]["orig_2to1_size_mm"] == [1000.0, 800.0]
    assert math.isclose(Polygon(cols["F1"][0]["profile_mm"]).area, 500.0 * 400.0, rel_tol=1e-2)


def test_fill_vertical_column_gaps_triggers_reconcile_on_filled_upper_col():
    lo_prof = _rect_center(10000.0, 10000.0, 1300.0, 1300.0)
    top_prof = _rect_center(10200.0, 10150.0, 650.0, 650.0)
    cols = {
        "F1": [_make_col("C-F1-01", "F1", lo_prof, 0.0, 5050.0, handles=["H1"])],
        "F2": [],
        "F3": [_make_col("C-F3-01", "F3", top_prof, 8950.0, 12850.0, handles=["H3"])],
    }

    filled = fill_vertical_column_gaps(cols, _storey_elev_map())
    assert filled == 1
    assert len(cols["F2"]) == 1
    assert cols["F1"][0]["profile_mm"] == top_prof
    assert cols["F1"][0]["provenance"]["downscaled_from_2to1"] is True
    assert cols["F1"][0]["provenance"]["handles"] == ["H1"]


# ---------------------------------------------------------------------------
# Contract Compiler: RF Pitched-Roof Storey Satisfaction Calibration
# ---------------------------------------------------------------------------

def _rf_contract(req_storeys: list[str], elev_map: dict[str, float | None]) -> dict:
    expected = [
        {
            "storey_id": sid,
            "elevation_mm": elev_map.get(sid),
            "is_underground": False,
            "is_roof_or_attic": sid in {"ATTIC", "RF"},
        }
        for sid in req_storeys
    ]
    return {
        "invariants": [
            {
                "id": "INV-STOREYS-PRESENT",
                "kind": "required_storeys_present",
                "severity": "ERROR",
                "params": {"storey_ids": req_storeys},
            }
        ],
        "expected_storeys": expected,
    }


def test_contract_rf_satisfied_by_ifcroof_on_f3_and_attic_cap():
    contract = _rf_contract(
        ["F1", "F2", "F3", "ATTIC", "RF"],
        {"F1": 0.0, "F2": 3900.0, "F3": 7200.0, "ATTIC": 10500.0, "RF": None},
    )
    storeys = [
        {"storey_id": "F1", "elevation_mm": 0.0},
        {"storey_id": "F2", "elevation_mm": 3900.0},
        {"storey_id": "F3", "elevation_mm": 7200.0},
        {"storey_id": "ATTIC", "elevation_mm": 10500.0},
    ]
    elements = [
        {"element_id": "S-F3-CAP", "ifc_class": "IfcSlab", "predefined_type": "ROOF", "storey_id": "ATTIC", "z_bottom_mm": 10360.0, "z_top_mm": 10500.0},
        {"element_id": "RF-F3-FACET-01", "ifc_class": "IfcRoof", "predefined_type": "FREEFORM", "storey_id": "F3", "z_bottom_mm": 10280.0, "z_top_mm": 12055.0},
    ]

    res = check_model_against_contract(contract, elements, storeys)
    assert res["passed"] is True
    assert res["violations"] == []


def test_contract_rf_satisfied_by_roof_slab_at_or_above_top_floor():
    contract = _rf_contract(
        ["F1", "F2", "F3", "RF"],
        {"F1": 0.0, "F2": 3600.0, "F3": 7200.0, "RF": 10800.0},
    )
    storeys = [
        {"storey_id": "F1", "elevation_mm": 0.0},
        {"storey_id": "F2", "elevation_mm": 3600.0},
        {"storey_id": "F3", "elevation_mm": 7200.0},
    ]
    # Top-floor roof slab (predefined_type=ROOF sitting at F3 top >= 7200) satisfies RF
    ok_res = check_model_against_contract(
        contract,
        [{"element_id": "S-RF", "ifc_class": "IfcSlab", "predefined_type": "ROOF", "storey_id": "F3", "z_bottom_mm": 10680.0, "z_top_mm": 10800.0}],
        storeys,
    )
    assert ok_res["passed"] is True

    # Podium canopy ROOF slab on F1 (below F3) must NOT satisfy RF
    podium_res = check_model_against_contract(
        contract,
        [{"element_id": "S-PODIUM", "ifc_class": "IfcSlab", "predefined_type": "ROOF", "storey_id": "F1", "z_bottom_mm": 3480.0, "z_top_mm": 3600.0}],
        storeys,
    )
    assert podium_res["passed"] is False
    assert "Missing required storey(s): ['RF']" in podium_res["violations"][0]["message"]


@pytest.mark.parametrize(
    "storeys,elements,expected_missing",
    [
        (
            [
                {"storey_id": "F1", "elevation_mm": 0.0},
                {"storey_id": "F3", "elevation_mm": 7200.0},
                {"storey_id": "ATTIC", "elevation_mm": 10500.0},
            ],
            [{"element_id": "RF-1", "ifc_class": "IfcRoof", "storey_id": "F3", "z_bottom_mm": 10300.0, "z_top_mm": 12055.0}],
            "Missing required storey(s): ['F2']",
        ),
        (
            [
                {"storey_id": "F1", "elevation_mm": 0.0},
                {"storey_id": "F2", "elevation_mm": 3900.0},
                {"storey_id": "F3", "elevation_mm": 7200.0},
                {"storey_id": "ATTIC", "elevation_mm": 10500.0},
            ],
            [{"element_id": "S-ATTIC", "ifc_class": "IfcSlab", "predefined_type": "FLOOR", "storey_id": "ATTIC", "z_bottom_mm": 10360.0, "z_top_mm": 10500.0}],
            "Missing required storey(s): ['RF']",
        ),
    ],
)
def test_contract_still_flags_genuinely_missing_storey_or_roof(storeys, elements, expected_missing):
    contract = _rf_contract(
        ["F1", "F2", "F3", "ATTIC", "RF"],
        {"F1": 0.0, "F2": 3900.0, "F3": 7200.0, "ATTIC": 10500.0, "RF": None},
    )
    res = check_model_against_contract(contract, elements, storeys)
    assert res["passed"] is False
    assert expected_missing in res["violations"][0]["message"]


def test_reconcile_ignores_non_adjacent_stacked_segments_in_upper_storey():
    # Lower F1 column (1300x1300, z_top=5050) meets split F2 columns (5050..6950 and 6950..8950).
    # Only the adjacent lower segment of F2 should count toward substantial_overlaps.
    lo_prof = _rect_center(10000.0, 10000.0, 1300.0, 1300.0)
    hi_prof = _rect_center(10100.0, 10100.0, 650.0, 650.0)
    cols = {
        "F1": [_make_col("C-F1-01", "F1", lo_prof, 0.0, 5050.0, handles=["H1"])],
        "F2": [
            _make_col("C-F2-LOW", "F2", hi_prof, 5050.0, 6950.0, handles=["H2L"]),
            _make_col("C-F2-HIGH", "F2", hi_prof, 6950.0, 8950.0, handles=["H2H"]),
        ],
    }
    assert reconcile_2to1_enlarged_columns(cols, _storey_elev_map()) == 1
    assert cols["F1"][0]["profile_mm"] == hi_prof
    assert cols["F1"][0]["provenance"]["ref_1to1_col_id"] == "C-F2-LOW"


def test_reconcile_handles_none_elevations_in_storey_map():
    lo_prof = _rect_center(10000.0, 10000.0, 1300.0, 1300.0)
    hi_prof = _rect_center(10000.0, 10000.0, 650.0, 650.0)
    elev_map = {
        "F1": {"storey_id": "F1", "z_bottom_mm": None, "elevation_mm": 0.0},
        "F2": {"storey_id": "F2", "z_bottom_mm": None, "elevation_mm": 4000.0},
    }
    cols = {
        "F1": [_make_col("C-F1-01", "F1", lo_prof, 0.0, 4000.0)],
        "F2": [_make_col("C-F2-01", "F2", hi_prof, 4000.0, 8000.0)],
    }
    assert reconcile_2to1_enlarged_columns(cols, elev_map) == 1


def test_contract_rf_rejects_low_ifcroof_canopy_and_intermediate_terrace_slab():
    contract = _rf_contract(
        ["F1", "F2", "F3", "RF"],
        {"F1": 0.0, "F2": 3600.0, "F3": 7200.0, "RF": 10800.0},
    )
    storeys = [
        {"storey_id": "F1", "elevation_mm": 0.0},
        {"storey_id": "F2", "elevation_mm": 3600.0},
        {"storey_id": "F3", "elevation_mm": 7200.0},
    ]
    # Low F1 canopy IfcRoof must NOT satisfy RF
    canopy_res = check_model_against_contract(
        contract,
        [{"element_id": "CANOPY-1", "ifc_class": "IfcRoof", "storey_id": "F1", "z_bottom_mm": 3000.0, "z_top_mm": 3600.0}],
        storeys,
    )
    assert canopy_res["passed"] is False
    assert "Missing required storey(s): ['RF']" in canopy_res["violations"][0]["message"]

    # Intermediate F2 setback/terrace ROOF slab at F3 floor elevation (7200 < RF 10800) must NOT satisfy RF
    terrace_res = check_model_against_contract(
        contract,
        [{"element_id": "S-TERRACE", "ifc_class": "IfcSlab", "predefined_type": "ROOF", "storey_id": "F2", "z_bottom_mm": 7080.0, "z_top_mm": 7200.0}],
        storeys,
    )
    assert terrace_res["passed"] is False
    assert "Missing required storey(s): ['RF']" in terrace_res["violations"][0]["message"]
