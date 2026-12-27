# -*- coding: utf-8 -*-
"""Task 0 验收测试：评测确定性（排序 + 显式 seed 不污染全局 RNG）与面积加权覆盖率指标。"""

from __future__ import annotations

from pathlib import Path

import ifcopenshell
import numpy as np
import pytest
import trimesh

from cad2bim.eval.compare_v01 import (
    _build_mesh_strtree,
    _compute_coverage_categories,
    _compute_official_railing_prf1,
    _compute_prf1,
    compare_v01,
)


def _make_box_mm(x0: float, y0: float, z0: float, x1: float, y1: float, z1: float) -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=[x1 - x0, y1 - y0, z1 - z0])
    mesh.apply_translation([(x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5])
    return mesh


def _new_ifc_mm(storeys_spec: list[tuple[str, float]]):
    f = ifcopenshell.file(schema="IFC4")
    owner = f.create_entity("IfcOwnerHistory")
    origin = f.create_entity("IfcCartesianPoint", (0.0, 0.0, 0.0))
    z_dir = f.create_entity("IfcDirection", (0.0, 0.0, 1.0))
    x_dir = f.create_entity("IfcDirection", (1.0, 0.0, 0.0))
    world_axis = f.create_entity("IfcAxis2Placement3D", origin, z_dir, x_dir)
    ctx = f.create_entity("IfcGeometricRepresentationContext", None, "Model", 3, 1e-5, world_axis, None)
    mm_unit = f.create_entity("IfcSIUnit", None, "LENGTHUNIT", "MILLI", "METRE")
    units = f.create_entity("IfcUnitAssignment", [mm_unit])
    proj = f.create_entity(
        "IfcProject",
        ifcopenshell.guid.new(),
        owner,
        "DetCovTest",
        None,
        None,
        None,
        None,
        [ctx],
        units,
    )
    site_lp = f.create_entity("IfcLocalPlacement", None, world_axis)
    site = f.create_entity("IfcSite", ifcopenshell.guid.new(), owner, "Site", None, None, site_lp)
    bldg_lp = f.create_entity("IfcLocalPlacement", site_lp, world_axis)
    bldg = f.create_entity("IfcBuilding", ifcopenshell.guid.new(), owner, "Bldg", None, None, bldg_lp)
    f.create_entity("IfcRelAggregates", ifcopenshell.guid.new(), owner, None, None, proj, [site])
    f.create_entity("IfcRelAggregates", ifcopenshell.guid.new(), owner, None, None, site, [bldg])

    storey_map: dict[str, tuple[object, list]] = {}
    storey_ents = []
    for name, elev_mm in storeys_spec:
        st_ax = f.create_entity(
            "IfcAxis2Placement3D",
            f.create_entity("IfcCartesianPoint", (0.0, 0.0, float(elev_mm))),
            z_dir,
            x_dir,
        )
        st_lp = f.create_entity("IfcLocalPlacement", bldg_lp, st_ax)
        st = f.create_entity(
            "IfcBuildingStorey",
            ifcopenshell.guid.new(),
            owner,
            name,
            None,
            None,
            st_lp,
            None,
            None,
            "ELEMENT",
            float(elev_mm),
        )
        storey_map[name] = (st, [])
        storey_ents.append(st)
    f.create_entity("IfcRelAggregates", ifcopenshell.guid.new(), owner, None, None, bldg, storey_ents)
    return f, owner, ctx, bldg_lp, storey_map


def _add_box_element(
    f,
    owner,
    ctx,
    bldg_lp,
    storey_map: dict,
    *,
    ifc_class: str,
    name: str,
    storey_name: str,
    box_mm: tuple[float, float, float, float, float, float],
    predefined_type: str | None = None,
) -> None:
    x0, y0, z0, x1, y1, z1 = box_mm
    z_dir = f.create_entity("IfcDirection", (0.0, 0.0, 1.0))
    x_dir = f.create_entity("IfcDirection", (1.0, 0.0, 0.0))
    lp = f.create_entity(
        "IfcLocalPlacement",
        bldg_lp,
        f.create_entity("IfcAxis2Placement3D", f.create_entity("IfcCartesianPoint", (0.0, 0.0, 0.0)), z_dir, x_dir),
    )
    prof_pos = f.create_entity(
        "IfcAxis2Placement2D",
        f.create_entity("IfcCartesianPoint", (0.0, 0.0)),
        f.create_entity("IfcDirection", (1.0, 0.0)),
    )
    prof = f.create_entity("IfcRectangleProfileDef", "AREA", None, prof_pos, float(x1 - x0), float(y1 - y0))
    pos = f.create_entity(
        "IfcAxis2Placement3D",
        f.create_entity("IfcCartesianPoint", (0.5 * (x0 + x1), 0.5 * (y0 + y1), float(z0))),
        z_dir,
        x_dir,
    )
    solid = f.create_entity("IfcExtrudedAreaSolid", prof, pos, z_dir, float(z1 - z0))
    sr = f.create_entity("IfcShapeRepresentation", ctx, "Body", "SweptSolid", [solid])
    rep = f.create_entity("IfcProductDefinitionShape", None, None, [sr])
    ent = f.create_entity(
        ifc_class,
        GlobalId=ifcopenshell.guid.new(),
        OwnerHistory=owner,
        Name=name,
        ObjectPlacement=lp,
        Representation=rep,
    )
    if predefined_type is not None and hasattr(ent, "PredefinedType"):
        ent.PredefinedType = predefined_type
    storey_map[storey_name][1].append(ent)


def _finalize_ifc(f, owner, storey_map: dict, path: Path) -> Path:
    for st, elems in storey_map.values():
        if elems:
            f.create_entity("IfcRelContainedInSpatialStructure", ifcopenshell.guid.new(), owner, None, None, elems, st)
    path.parent.mkdir(parents=True, exist_ok=True)
    f.write(str(path))
    return path


def _rng_state_equal(s1: tuple, s2: tuple) -> bool:
    return (
        s1[0] == s2[0]
        and np.array_equal(s1[1], s2[1])
        and s1[2] == s2[2]
        and s1[3] == s2[3]
        and s1[4] == s2[4]
    )


def test_prf1_and_railing_are_deterministic_without_global_rng() -> None:
    pred_mesh = _make_box_mm(0.0, 0.0, 0.0, 3000.0, 200.0, 2800.0)
    ref_mesh = _make_box_mm(20.0, 15.0, 0.0, 3020.0, 215.0, 2800.0)

    np.random.seed(999)
    rng_before = np.random.get_state()
    st1, p1, r1, h1 = _compute_prf1(pred_mesh, ref_mesh, tol_mm=50.0, n_query=2000)
    rng_after = np.random.get_state()
    assert _rng_state_equal(rng_before, rng_after), "_compute_prf1 must not mutate global numpy RNG"

    np.random.seed(999)
    st2, p2, r2, h2 = _compute_prf1(pred_mesh, ref_mesh, tol_mm=50.0, n_query=2000)
    assert st1 == st2
    assert np.array_equal(p1, p2)
    assert np.array_equal(r1, r2)
    assert np.array_equal(h1, h2)

    # Confirm pred and ref use distinct explicit seeds (42 vs 1042)
    _, sp, sr, _ = _compute_prf1(pred_mesh, pred_mesh, tol_mm=50.0, n_query=500)
    assert not np.array_equal(sp, sr)

    rail_pred = _make_box_mm(0.0, 0.0, 0.0, 2000.0, 40.0, 1050.0)
    rail_ref = _make_box_mm(0.0, 60.0, 0.0, 2000.0, 100.0, 1050.0)
    idx_pred = _build_mesh_strtree(rail_pred)
    idx_ref = _build_mesh_strtree(rail_ref)

    np.random.seed(999)
    rng_rail_before = np.random.get_state()
    rs1 = _compute_official_railing_prf1(rail_pred, rail_ref, idx_pred, idx_ref, n_query=2000)
    rng_rail_after = np.random.get_state()
    assert _rng_state_equal(rng_rail_before, rng_rail_after), "_compute_official_railing_prf1 must not mutate global numpy RNG"

    np.random.seed(999)
    rs2 = _compute_official_railing_prf1(rail_pred, rail_ref, idx_pred, idx_ref, n_query=2000)
    assert rs1 == rs2


def test_area_weighted_coverage_not_swamped_by_small_footings() -> None:
    big_slab = _make_box_mm(0.0, 0.0, 0.0, 20000.0, 20000.0, 120.0)
    footings = [
        _make_box_mm(i * 2000.0, 0.0, -3000.0, i * 2000.0 + 1000.0, 1000.0, -2400.0)
        for i in range(10)
    ]

    pred_logical = {"slab": [big_slab, *footings]}
    ref_logical = {"slab": [big_slab]}
    pred_union_idx = {"slab": _build_mesh_strtree(trimesh.util.concatenate(pred_logical["slab"]))}
    ref_union_idx = {"slab": _build_mesh_strtree(big_slab)}

    cov_cats, score_100 = _compute_coverage_categories(
        pred_logical,
        ref_logical,
        pred_union_idx,
        ref_union_idx,
        tol_mm=50.0,
        cov_thresh=0.70,
    )
    assert isinstance(score_100, float)
    slab = cov_cats["slab"]
    expected_keys = {
        "involved",
        "pred_count",
        "ref_count",
        "covered_pred",
        "covered_ref",
        "pred_coverage_rate",
        "ref_coverage_rate",
        "coverage_f1",
        "mean_pred_cov",
        "mean_ref_cov",
        "area_weighted_pred_cov",
        "area_weighted_ref_cov",
        "area_weighted_coverage_f1",
    }
    assert expected_keys.issubset(slab.keys())
    assert slab["pred_coverage_rate"] < 0.2
    assert slab["area_weighted_pred_cov"] == slab["mean_pred_cov"]
    assert slab["area_weighted_ref_cov"] == slab["mean_ref_cov"]
    assert slab["area_weighted_pred_cov"] > 0.90
    assert slab["area_weighted_ref_cov"] == pytest.approx(1.0, abs=1e-4)
    assert slab["area_weighted_coverage_f1"] > 0.90


def test_area_weighted_coverage_score_100_empty_and_uninvolved(tmp_path: Path) -> None:
    # 1. Direct _compute_coverage_categories check: all uninvolved -> None, one-sided -> 0.0
    cov_empty, score_empty = _compute_coverage_categories({}, {}, {}, {})
    assert score_empty == 0.0
    for cat_info in cov_empty.values():
        assert cat_info["involved"] is False
        assert cat_info["area_weighted_pred_cov"] is None
        assert cat_info["area_weighted_ref_cov"] is None
        assert cat_info["area_weighted_coverage_f1"] is None

    slab = _make_box_mm(0.0, 0.0, 0.0, 4000.0, 4000.0, 120.0)
    cov_one_sided, score_one_sided = _compute_coverage_categories({"slab": [slab]}, {}, {}, {})
    assert score_one_sided == 0.0
    assert cov_one_sided["slab"]["involved"] is True
    assert cov_one_sided["slab"]["area_weighted_pred_cov"] == 0.0
    assert cov_one_sided["slab"]["area_weighted_ref_cov"] == 0.0
    assert cov_one_sided["slab"]["area_weighted_coverage_f1"] == 0.0
    assert cov_one_sided["wall"]["area_weighted_coverage_f1"] is None

    # 2. compare_v01 top-level key for empty/empty and slab/empty and big_slab+footings/big_slab
    f_e1, ow_e1, _, _, sm_e1 = _new_ifc_mm([("F1", 0.0)])
    empty1 = _finalize_ifc(f_e1, ow_e1, sm_e1, tmp_path / "empty1.ifc")
    f_e2, ow_e2, _, _, sm_e2 = _new_ifc_mm([("F1", 0.0)])
    empty2 = _finalize_ifc(f_e2, ow_e2, sm_e2, tmp_path / "empty2.ifc")

    rep_empty = compare_v01(empty1, empty2, tmp_path / "work_empty_empty")
    assert rep_empty["area_weighted_coverage_score_100"] == 0.0

    f_p, ow_p, ctx_p, lp_p, sm_p = _new_ifc_mm([("F1", 0.0)])
    _add_box_element(
        f_p, ow_p, ctx_p, lp_p, sm_p,
        ifc_class="IfcSlab",
        name="BIG-SLAB",
        storey_name="F1",
        box_mm=(0.0, 0.0, 0.0, 20000.0, 20000.0, 120.0),
        predefined_type="FLOOR",
    )
    for i in range(10):
        _add_box_element(
            f_p, ow_p, ctx_p, lp_p, sm_p,
            ifc_class="IfcSlab",
            name=f"FOOTING-{i}",
            storey_name="F1",
            box_mm=(i * 2000.0, 0.0, -3000.0, i * 2000.0 + 1000.0, 1000.0, -2400.0),
            predefined_type="FLOOR",
        )
    pred_ifc = _finalize_ifc(f_p, ow_p, sm_p, tmp_path / "pred_slab_footings.ifc")

    rep_one_sided = compare_v01(pred_ifc, empty2, tmp_path / "work_one_sided")
    assert rep_one_sided["area_weighted_coverage_score_100"] == 0.0

    f_r, ow_r, ctx_r, lp_r, sm_r = _new_ifc_mm([("F1", 0.0)])
    _add_box_element(
        f_r, ow_r, ctx_r, lp_r, sm_r,
        ifc_class="IfcSlab",
        name="REF-BIG-SLAB",
        storey_name="F1",
        box_mm=(0.0, 0.0, 0.0, 20000.0, 20000.0, 120.0),
        predefined_type="FLOOR",
    )
    ref_ifc = _finalize_ifc(f_r, ow_r, sm_r, tmp_path / "ref_big_slab.ifc")

    rep_slab = compare_v01(pred_ifc, ref_ifc, tmp_path / "work_slab_footings")
    assert rep_slab["coverage_categories"]["slab"]["pred_coverage_rate"] < 0.2
    assert rep_slab["coverage_categories"]["slab"]["area_weighted_coverage_f1"] > 0.90
    assert rep_slab["area_weighted_coverage_score_100"] == pytest.approx(
        round(100.0 * rep_slab["coverage_categories"]["slab"]["area_weighted_coverage_f1"], 2),
        abs=1e-6,
    )
