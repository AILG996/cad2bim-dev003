# -*- coding: utf-8 -*-
"""
Unit tests for dual-track evaluation in `cad2bim.eval.compare_v01`:
- Test A: Merged vs split slab (pooled F1 vs 1-to-1 instance Hungarian F1 & legacy keys)
- Test B: Direct unit tests of `compute_instance_matching_50mm` (alignment, shift, empties, Hungarian 1-to-1)
- Test C: `bim_edit_3axis` bounds/keys and `per_storey_f1` on a 2-storey synthetic IFC pair
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import trimesh

from cad2bim.eval.compare_v01 import (
    ALL_CATS,
    compare_v01,
    compute_instance_matching_50mm,
)
from cad2bim.ifc_engine.builder import export_elements_to_ifc


def _rect_profile(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _make_box_mm(x0: float, y0: float, z0: float, x1: float, y1: float, z1: float) -> trimesh.Trimesh:
    extents = [x1 - x0, y1 - y0, z1 - z0]
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation([(x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5])
    return mesh


def test_merged_vs_split_slab_dual_metrics(tmp_path: Path) -> None:
    """Test A: 1 merged slab (6000x4000x120) vs 2 adjacent slabs (3000x4000x120)."""
    storeys = [{"storey_id": "F1", "storey_name": "F1", "elevation_mm": 0.0}]
    pred_elems = [
        {
            "element_id": "S_pred_merged",
            "ifc_class": "IfcSlab",
            "storey_id": "F1",
            "profile_mm": _rect_profile(0.0, 0.0, 6000.0, 4000.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 120.0,
        }
    ]
    ref_elems = [
        {
            "element_id": "S_ref_left",
            "ifc_class": "IfcSlab",
            "storey_id": "F1",
            "profile_mm": _rect_profile(0.0, 0.0, 3000.0, 4000.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 120.0,
        },
        {
            "element_id": "S_ref_right",
            "ifc_class": "IfcSlab",
            "storey_id": "F1",
            "profile_mm": _rect_profile(3000.0, 0.0, 6000.0, 4000.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 120.0,
        },
    ]

    pred_ifc = tmp_path / "pred.ifc"
    ref_ifc = tmp_path / "ref.ifc"
    work_dir = tmp_path / "work"
    export_elements_to_ifc(pred_elems, storeys, pred_ifc)
    export_elements_to_ifc(ref_elems, storeys, ref_ifc)

    report = compare_v01(pred_ifc, ref_ifc, work_dir)

    # 1. Legacy keys preserved
    for legacy_key in (
        "note",
        "pred_ifc",
        "ref_ifc",
        "approx_total_score_100",
        "involved_categories",
        "categories",
        "visuals",
    ):
        assert legacy_key in report
    assert report["involved_categories"] == 1
    slab_pooled = report["categories"]["slab"]
    for cat_key in (
        "involved",
        "precision",
        "recall",
        "f1",
        "pred_count",
        "ref_count",
        "p2r_median_mm",
        "r2p_median_mm",
    ):
        assert cat_key in slab_pooled
    assert slab_pooled["pred_count"] == 1
    assert slab_pooled["ref_count"] == 2
    assert slab_pooled["f1"] > 0.95

    # 2. Instance-level Hungarian matching accurately catches 1 vs 2 merge
    assert "instance_approx_score_100" in report
    assert "instance_categories" in report
    assert set(report["instance_categories"].keys()) == set(ALL_CATS)

    slab_inst = report["instance_categories"]["slab"]
    assert slab_inst["tp"] == 1
    assert slab_inst["fp"] == 0
    assert slab_inst["fn"] == 1
    assert slab_inst["pred_instance_count"] == 1
    assert slab_inst["ref_instance_count"] == 2
    assert slab_inst["instance_precision"] == pytest.approx(1.0, abs=0.01)
    assert slab_inst["instance_recall"] == pytest.approx(0.5, abs=0.01)
    assert slab_inst["instance_f1"] == pytest.approx(2.0 / 3.0, abs=0.01)
    assert slab_inst["fragmentation_ratio"] == pytest.approx(0.5, abs=0.01)
    assert slab_inst["mean_matched_f1"] >= 0.5
    assert report["instance_approx_score_100"] == pytest.approx(100.0 * (2.0 / 3.0), abs=1.0)

    # 3. Persisted JSON report matches returned dict
    saved = json.loads((work_dir / "eval_v01_report.json").read_text(encoding="utf-8"))
    assert saved["instance_categories"]["slab"]["tp"] == 1
    assert saved["approx_total_score_100"] == report["approx_total_score_100"]


def test_compute_instance_matching_50mm_direct() -> None:
    """Test B: aligned vs shifted (>50mm), empty inputs, and 1-to-1 Hungarian conflict resolution."""
    # Empty cases
    res_both_empty = compute_instance_matching_50mm([], [])
    assert res_both_empty["tp"] == 0
    assert res_both_empty["fp"] == 0
    assert res_both_empty["fn"] == 0
    assert res_both_empty["instance_f1"] == 0.0
    assert res_both_empty["mean_matched_f1"] == 0.0
    assert res_both_empty["fragmentation_ratio"] == 0.0

    b_ref = _make_box_mm(0, 0, 0, 1000, 200, 3000)
    res_pred_empty = compute_instance_matching_50mm([], [b_ref])
    assert res_pred_empty["tp"] == 0
    assert res_pred_empty["fp"] == 0
    assert res_pred_empty["fn"] == 1
    assert res_pred_empty["instance_f1"] == 0.0
    assert res_pred_empty["fragmentation_ratio"] == 0.0

    res_ref_empty = compute_instance_matching_50mm([b_ref], [])
    assert res_ref_empty["tp"] == 0
    assert res_ref_empty["fp"] == 1
    assert res_ref_empty["fn"] == 0
    assert res_ref_empty["instance_f1"] == 0.0
    assert res_ref_empty["fragmentation_ratio"] == 0.0

    # Aligned (<=50mm shift) vs shifted (>50mm shift)
    b_aligned = _make_box_mm(0, 30, 0, 1000, 230, 3000)  # shifted 30mm in Y (<= 50mm)
    b_shifted = _make_box_mm(0, 250, 0, 1000, 450, 3000)  # shifted 250mm in Y (> 50mm)

    res_aligned = compute_instance_matching_50mm([b_aligned], [b_ref], tol_mm=50.0)
    assert res_aligned["tp"] == 1
    assert res_aligned["fp"] == 0
    assert res_aligned["fn"] == 0
    assert res_aligned["instance_f1"] == pytest.approx(1.0, abs=0.01)
    assert res_aligned["mean_matched_f1"] > 0.95

    res_shifted = compute_instance_matching_50mm([b_shifted], [b_ref], tol_mm=50.0)
    assert res_shifted["tp"] == 0
    assert res_shifted["fp"] == 1
    assert res_shifted["fn"] == 1
    assert res_shifted["instance_f1"] == 0.0
    assert res_shifted["mean_matched_f1"] == 0.0

    # 1-to-1 conflict: 2 identical pred boxes competing for 1 ref box -> no double-counting
    p_dup_1 = _make_box_mm(0, 0, 0, 1000, 200, 3000)
    p_dup_2 = _make_box_mm(0, 10, 0, 1000, 210, 3000)
    res_dup = compute_instance_matching_50mm([p_dup_1, p_dup_2], [b_ref], tol_mm=50.0)
    assert res_dup["tp"] == 1
    assert res_dup["fp"] == 1
    assert res_dup["fn"] == 0
    assert res_dup["instance_precision"] == pytest.approx(0.5, abs=0.01)
    assert res_dup["instance_recall"] == pytest.approx(1.0, abs=0.01)
    assert res_dup["instance_f1"] == pytest.approx(2.0 / 3.0, abs=0.01)
    assert res_dup["fragmentation_ratio"] == pytest.approx(2.0, abs=0.01)

    # Hungarian global optimum vs greedy:
    # R1=[0..2000], R2=[1000..3000]
    # P1=[200..2200] overlaps R1 (~0.90) and R2 (~0.60)
    # P2=[-500..1500] overlaps R1 (~0.75) but NOT R2 (<0.5)
    # Greedy picks (P1, R1) -> tp=1; Hungarian picks (P1, R2) + (P2, R1) -> tp=2.
    r1 = _make_box_mm(0, 0, 0, 2000, 2000, 120)
    r2 = _make_box_mm(1000, 0, 0, 3000, 2000, 120)
    p1 = _make_box_mm(200, 0, 0, 2200, 2000, 120)
    p2 = _make_box_mm(-500, 0, 0, 1500, 2000, 120)
    res_hungarian = compute_instance_matching_50mm([p1, p2], [r1, r2], tol_mm=50.0, match_f1_thresh=0.5)
    assert res_hungarian["tp"] == 2
    assert res_hungarian["fp"] == 0
    assert res_hungarian["fn"] == 0
    assert res_hungarian["instance_f1"] == pytest.approx(1.0, abs=0.01)

    # High-poly mesh (>64 faces) exercises cKDTree-assisted exact triangle projection branch
    hp_ref = trimesh.creation.icosphere(subdivisions=3, radius=500.0)
    assert len(hp_ref.faces) > 64
    hp_aligned = hp_ref.copy()
    hp_aligned.apply_translation([20.0, 0.0, 0.0])  # 20mm <= 50mm
    hp_shifted = hp_ref.copy()
    hp_shifted.apply_translation([200.0, 0.0, 0.0])  # 200mm > 50mm
    res_hp_ok = compute_instance_matching_50mm([hp_aligned], [hp_ref], tol_mm=50.0)
    assert res_hp_ok["tp"] == 1
    assert res_hp_ok["instance_f1"] == pytest.approx(1.0, abs=0.01)
    res_hp_miss = compute_instance_matching_50mm([hp_shifted], [hp_ref], tol_mm=50.0)
    assert res_hp_miss["tp"] == 0
    assert res_hp_miss["instance_f1"] == 0.0


def test_bim_edit_3axis_and_per_storey_f1_two_storey(tmp_path: Path) -> None:
    """Test C: 2-storey synthetic IFC pair verifying bim_edit_3axis and per_storey_f1."""
    storeys = [
        {"storey_id": "F1", "storey_name": "F1", "elevation_mm": 0.0},
        {"storey_id": "F2", "storey_name": "F2", "elevation_mm": 3000.0},
    ]

    ref_elems = [
        # F1 slab + wall
        {
            "element_id": "S_F1",
            "ifc_class": "IfcSlab",
            "storey_id": "F1",
            "profile_mm": _rect_profile(0.0, 0.0, 4000.0, 3000.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 120.0,
        },
        {
            "element_id": "W_F1",
            "ifc_class": "IfcWall",
            "storey_id": "F1",
            "profile_mm": _rect_profile(0.0, 0.0, 4000.0, 200.0),
            "z_bottom_mm": 120.0,
            "z_top_mm": 3000.0,
        },
        # F2 slab + wall
        {
            "element_id": "S_F2",
            "ifc_class": "IfcSlab",
            "storey_id": "F2",
            "profile_mm": _rect_profile(0.0, 0.0, 4000.0, 3000.0),
            "z_bottom_mm": 3000.0,
            "z_top_mm": 3120.0,
        },
        {
            "element_id": "W_F2",
            "ifc_class": "IfcWall",
            "storey_id": "F2",
            "profile_mm": _rect_profile(0.0, 0.0, 4000.0, 200.0),
            "z_bottom_mm": 3120.0,
            "z_top_mm": 6000.0,
        },
    ]

    # Pred matches F1 completely and F2 slab, but shifts F2 wall by 1000mm in Y (>50mm)
    pred_elems = [
        ref_elems[0],
        ref_elems[1],
        ref_elems[2],
        {
            "element_id": "W_F2_shifted",
            "ifc_class": "IfcWall",
            "storey_id": "F2",
            "profile_mm": _rect_profile(0.0, 1000.0, 4000.0, 1200.0),
            "z_bottom_mm": 3120.0,
            "z_top_mm": 6000.0,
        },
    ]

    pred_ifc = tmp_path / "pred_2f.ifc"
    ref_ifc = tmp_path / "ref_2f.ifc"
    work_dir = tmp_path / "work_2f"
    export_elements_to_ifc(pred_elems, storeys, pred_ifc)
    export_elements_to_ifc(ref_elems, storeys, ref_ifc)

    report = compare_v01(pred_ifc, ref_ifc, work_dir)

    # 1. Verify bim_edit_3axis
    assert "bim_edit_3axis" in report
    axes = report["bim_edit_3axis"]
    for k in ("geometry_score", "semantic_score", "topology_score", "overall_3axis_score"):
        assert k in axes
        assert isinstance(axes[k], float)
        assert 0.0 <= axes[k] <= 100.0
    expected_overall = (axes["geometry_score"] + axes["semantic_score"] + axes["topology_score"]) / 3.0
    assert axes["overall_3axis_score"] == pytest.approx(expected_overall, abs=0.02)
    assert axes["geometry_score"] == pytest.approx(report["approx_total_score_100"], abs=0.05)

    # 2. Verify per_storey_f1
    assert "per_storey_f1" in report
    psf1 = report["per_storey_f1"]
    assert list(psf1.keys()) == ["F1", "F2"]
    for st_name in ("F1", "F2"):
        assert set(psf1[st_name].keys()) == set(ALL_CATS)

    assert psf1["F1"]["slab"] is not None and psf1["F1"]["slab"] > 0.95
    assert psf1["F1"]["wall"] is not None and psf1["F1"]["wall"] > 0.95
    assert psf1["F2"]["slab"] is not None and psf1["F2"]["slab"] > 0.95
    assert psf1["F2"]["wall"] is not None and psf1["F2"]["wall"] < 0.2
    for unused_cat in ("column", "beam", "door", "window", "stair", "railing"):
        assert psf1["F1"][unused_cat] is None
        assert psf1["F2"][unused_cat] is None
