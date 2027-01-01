# -*- coding: utf-8 -*-
"""
Track E1 自动化验收测试：全面验证评价系统 (`compare_v01.py` + `three_inspector/*`) 修复精度与口径对齐。

覆盖 5 大核心场景：
1. `test_exact_p2mesh_dist_zero_blind_spot_on_large_sparse_mesh`:
   超大表面积 (>60,000 m²) 网格零采样盲区精确距离（0偏移 F1==1.0，80mm偏移 F1==0.0）。
2. `test_curtain_wall_aggregation_and_split_merge_coverage`:
   整体幕墙 vs 12件龙骨/玻璃板聚合，以及整层合并板 vs 4块分间板的 Many-to-Many 覆盖率与 `covered` 判定。
3. `test_official_aligned_door_window_and_railing_tolerances`:
   简化实体门块（沿墙厚偏移 70mm）与连续栏板（对比 180mm 净空立杆栏杆）在官方口径与 3D 检视器中不再误判。
4. `test_three_inspector_scale_aware_grading_and_bucket_consistency`:
   12 米大梁（IoU>=0.85, 中心距 0mm, dL=240mm, 截面标高零差）判 `exact`；`S-F3-CAP` 归 `slab`；
   跨类归桶账目守恒 `matched + covered_pred + extra == pred` 且 `matched_ref + covered_ref + missing == ref`。
5. `test_bim_edit_3axis_no_free_floor_and_aligned_topology`:
   空/全错模型语义分归 0（无 40 分保底）；合规无 `IfcRelVoidsElement` 且不拆龙骨的精准模型拓扑分 >= 90。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import ifcopenshell
import numpy as np
import pytest
import trimesh

from cad2bim.eval.compare_v01 import (
    _compute_prf1,
    _exact_p2mesh_dist,
    compare_v01,
)
from cad2bim.eval.three_inspector.extract import (
    _extract_ifc,
    _match_elements,
    build_inspector_html,
)


# ---------------------------------------------------------------------------
# 独立合成 IFC4 构造工具（毫米单位，与生成端解耦）
# ---------------------------------------------------------------------------

def _new_ifc_mm(storeys_spec: list[tuple[str, float]]):
    """创建标准 IFC4 毫米单位模型，返回 (f, ctx, storey_map)。"""
    f = ifcopenshell.file(schema="IFC4")
    owner = f.create_entity("IfcOwnerHistory")
    origin = f.create_entity("IfcCartesianPoint", (0.0, 0.0, 0.0))
    z_dir = f.create_entity("IfcDirection", (0.0, 0.0, 1.0))
    x_dir = f.create_entity("IfcDirection", (1.0, 0.0, 0.0))
    world_axis = f.create_entity("IfcAxis2Placement3D", origin, z_dir, x_dir)
    ctx = f.create_entity(
        "IfcGeometricRepresentationContext",
        None,
        "Model",
        3,
        1e-5,
        world_axis,
        None,
    )
    mm_unit = f.create_entity("IfcSIUnit", None, "LENGTHUNIT", "MILLI", "METRE")
    units = f.create_entity("IfcUnitAssignment", [mm_unit])
    proj = f.create_entity(
        "IfcProject",
        ifcopenshell.guid.new(),
        owner,
        "EvalTestProject",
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

    storey_map: dict[str, tuple[object, object, list]] = {}
    storey_ents = []
    for name, elev_mm in storeys_spec:
        st_pt = f.create_entity("IfcCartesianPoint", (0.0, 0.0, float(elev_mm)))
        st_ax = f.create_entity("IfcAxis2Placement3D", st_pt, z_dir, x_dir)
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
        storey_map[name] = (st, st_lp, [])
        storey_ents.append(st)
    f.create_entity("IfcRelAggregates", ifcopenshell.guid.new(), owner, None, None, bldg, storey_ents)
    return f, owner, ctx, bldg_lp, storey_map


def _make_boxes_shape(f, ctx, boxes_mm: Iterable[tuple[float, float, float, float, float, float]]):
    """为同一构件创建 1 个或多个全局坐标轴对齐长方体 IfcExtrudedAreaSolid 的形体表示。"""
    z_dir = f.create_entity("IfcDirection", (0.0, 0.0, 1.0))
    x_dir = f.create_entity("IfcDirection", (1.0, 0.0, 0.0))
    items = []
    for x0, y0, z0, x1, y1, z1 in boxes_mm:
        dx = float(x1 - x0)
        dy = float(y1 - y0)
        dz = float(z1 - z0)
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        prof_pos = f.create_entity(
            "IfcAxis2Placement2D",
            f.create_entity("IfcCartesianPoint", (0.0, 0.0)),
            f.create_entity("IfcDirection", (1.0, 0.0)),
        )
        prof = f.create_entity("IfcRectangleProfileDef", "AREA", None, prof_pos, dx, dy)
        pos = f.create_entity(
            "IfcAxis2Placement3D",
            f.create_entity("IfcCartesianPoint", (cx, cy, float(z0))),
            z_dir,
            x_dir,
        )
        solid = f.create_entity("IfcExtrudedAreaSolid", prof, pos, z_dir, dz)
        items.append(solid)
    sr = f.create_entity("IfcShapeRepresentation", ctx, "Body", "SweptSolid", items)
    return f.create_entity("IfcProductDefinitionShape", None, None, [sr])


def _add_ifc_element(
    f,
    owner,
    ctx,
    bldg_lp,
    storey_map: dict,
    *,
    ifc_class: str,
    name: str,
    storey_name: str | None,
    boxes_mm: list[tuple[float, float, float, float, float, float]] | None = None,
    predefined_type: str | None = None,
):
    z_dir = f.create_entity("IfcDirection", (0.0, 0.0, 1.0))
    x_dir = f.create_entity("IfcDirection", (1.0, 0.0, 0.0))
    lp = f.create_entity(
        "IfcLocalPlacement",
        bldg_lp,
        f.create_entity("IfcAxis2Placement3D", f.create_entity("IfcCartesianPoint", (0.0, 0.0, 0.0)), z_dir, x_dir),
    )
    rep = _make_boxes_shape(f, ctx, boxes_mm) if boxes_mm else None
    kwargs = {
        "GlobalId": ifcopenshell.guid.new(),
        "OwnerHistory": owner,
        "Name": name,
        "ObjectPlacement": lp,
        "Representation": rep,
    }
    ent = f.create_entity(ifc_class, **kwargs)
    if predefined_type is not None and hasattr(ent, "PredefinedType"):
        ent.PredefinedType = predefined_type
    if storey_name is not None and storey_name in storey_map:
        storey_map[storey_name][2].append(ent)
    return ent


def _finalize_ifc(f, owner, storey_map: dict, path: Path) -> Path:
    for st, _lp, elems in storey_map.values():
        if elems:
            f.create_entity(
                "IfcRelContainedInSpatialStructure",
                ifcopenshell.guid.new(),
                owner,
                None,
                None,
                elems,
                st,
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    f.write(str(path))
    return path


def _make_box_mm(x0: float, y0: float, z0: float, x1: float, y1: float, z1: float) -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=[x1 - x0, y1 - y0, z1 - z0])
    mesh.apply_translation([(x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5])
    return mesh


# ---------------------------------------------------------------------------
# Test 1: 超大面积稀疏网格零采样盲区精确距离
# ---------------------------------------------------------------------------

def test_exact_p2mesh_dist_zero_blind_spot_on_large_sparse_mesh() -> None:
    """构造总表面积 > 60,000 m² 的超大薄壁阵列，验证 STRtree 精确距离零盲区且严格区分 0mm 与 80mm 偏移。"""
    # 120 片薄壁：每片 50m × 5.2m × 0.01m -> 单片表面积 ≈ 521.1 m² -> 总面积 > 62,500 m²
    # 厚度仅 10mm，因此沿 Y 方向平移 80mm 后两网格间最小欧氏距离为 70mm (> 50mm)
    base_boxes = []
    shifted_boxes = []
    for i in range(120):
        row = i // 10
        col = i % 10
        x0 = col * 60000.0
        y0 = row * 10000.0
        base_boxes.append(_make_box_mm(x0, y0, 0.0, x0 + 50000.0, y0 + 10.0, 5200.0))
        shifted_boxes.append(_make_box_mm(x0, y0 + 80.0, 0.0, x0 + 50000.0, y0 + 90.0, 5200.0))

    large_mesh = trimesh.util.concatenate(base_boxes)
    shifted_mesh = trimesh.util.concatenate(shifted_boxes)
    total_area_m2 = float(large_mesh.area) / 1e6
    assert total_area_m2 > 60000.0, f"预期总面积 > 60,000 m²，实测 {total_area_m2:.1f} m²"

    # 1. 零偏移：旧版 120k 点采样在此尺度平均点距 >700mm 会虚低 >15%，新版 STRtree 必须 1.0000
    st_zero, pred_pts, _, _ = _compute_prf1(large_mesh, large_mesh, tol_mm=50.0, n_query=6000)
    assert st_zero["precision"] == 1.0
    assert st_zero["recall"] == 1.0
    assert st_zero["f1"] == 1.0
    assert st_zero["p2r_median_mm"] == 0.0

    # 直接验证 _exact_p2mesh_dist 对零偏移采样点误差为 0
    d_exact = _exact_p2mesh_dist(pred_pts[:500], large_mesh, tol_mm=50.0)
    assert float(np.max(d_exact)) < 1e-4

    # 2. 80 mm 平移（最小净距 70mm > 50mm）：必须严格为 0.0000
    st_shift, _, _, _ = _compute_prf1(shifted_mesh, large_mesh, tol_mm=50.0, n_query=4000)
    assert st_shift["precision"] == 0.0
    assert st_shift["recall"] == 0.0
    assert st_shift["f1"] == 0.0


# ---------------------------------------------------------------------------
# Test 2: 幕墙父构件聚合 + 整层板 vs 分间板 Many-to-Many 覆盖与 covered 状态
# ---------------------------------------------------------------------------

def test_curtain_wall_aggregation_and_split_merge_coverage(tmp_path: Path) -> None:
    """1 面整体 IfcCurtainWall vs 12 个龙骨/玻璃子件 + 1 块整层板 vs 4 块分间板。"""
    # Pred: 1 个整体幕墙 + 1 块整层楼板
    f_p, ow_p, ctx_p, lp_p, sm_p = _new_ifc_mm([("F1", 0.0)])
    _add_ifc_element(
        f_p, ow_p, ctx_p, lp_p, sm_p,
        ifc_class="IfcCurtainWall",
        name="CW-F1-001",
        storey_name="F1",
        boxes_mm=[(0.0, 0.0, 0.0, 6000.0, 120.0, 3000.0)],
    )
    _add_ifc_element(
        f_p, ow_p, ctx_p, lp_p, sm_p,
        ifc_class="IfcSlab",
        name="S-F1-MERGED",
        storey_name="F1",
        boxes_mm=[(0.0, 0.0, 0.0, 6000.0, 4000.0, 120.0)],
        predefined_type="FLOOR",
    )
    pred_ifc = _finalize_ifc(f_p, ow_p, sm_p, tmp_path / "pred_cw_slab.ifc")

    # Ref: 1 个父级 IfcCurtainWall 聚合 6 块 IfcPlate + 6 根 IfcMember（共 12 子件），加 4 块分间 IfcSlab
    f_r, ow_r, ctx_r, lp_r, sm_r = _new_ifc_mm([("F1", 0.0)])
    cw_parent = _add_ifc_element(
        f_r, ow_r, ctx_r, lp_r, sm_r,
        ifc_class="IfcCurtainWall",
        name="REF-CW-001",
        storey_name="F1",
        boxes_mm=None,
    )
    cw_children = []
    # 6 块玻璃嵌板 (3列 × 2行)
    for col in range(3):
        for row in range(2):
            x0, x1 = col * 2000.0 + 30.0, (col + 1) * 2000.0 - 30.0
            z0, z1 = row * 1500.0 + 30.0, (row + 1) * 1500.0 - 30.0
            cw_children.append(
                _add_ifc_element(
                    f_r, ow_r, ctx_r, lp_r, sm_r,
                    ifc_class="IfcPlate",
                    name=f"CW-PLATE-{col}-{row}",
                    storey_name=None,
                    boxes_mm=[(x0, 30.0, z0, x1, 90.0, z1)],
                )
            )
    # 4 根竖龙骨 + 2 根横梁 = 6 根 IfcMember
    for idx, mx in enumerate((0.0, 1970.0, 3970.0, 5940.0)):
        cw_children.append(
            _add_ifc_element(
                f_r, ow_r, ctx_r, lp_r, sm_r,
                ifc_class="IfcMember",
                name=f"CW-MULLION-V{idx}",
                storey_name=None,
                boxes_mm=[(mx, 0.0, 0.0, mx + 60.0, 120.0, 3000.0)],
            )
        )
    for idx, mz in enumerate((0.0, 1470.0)):
        cw_children.append(
            _add_ifc_element(
                f_r, ow_r, ctx_r, lp_r, sm_r,
                ifc_class="IfcMember",
                name=f"CW-TRANSOM-H{idx}",
                storey_name=None,
                boxes_mm=[(0.0, 0.0, mz, 6000.0, 120.0, mz + 60.0)],
            )
        )
    assert len(cw_children) == 12
    f_r.create_entity("IfcRelAggregates", ifcopenshell.guid.new(), ow_r, None, None, cw_parent, cw_children)

    # 4 块分间楼板（2×2 拼满 6000×4000×120）
    for ix in range(2):
        for iy in range(2):
            _add_ifc_element(
                f_r, ow_r, ctx_r, lp_r, sm_r,
                ifc_class="IfcSlab",
                name=f"S-REF-ROOM-{ix}-{iy}",
                storey_name="F1",
                boxes_mm=[(ix * 3000.0, iy * 2000.0, 0.0, (ix + 1) * 3000.0, (iy + 1) * 2000.0, 120.0)],
                predefined_type="FLOOR",
            )
    ref_ifc = _finalize_ifc(f_r, ow_r, sm_r, tmp_path / "ref_cw_slab.ifc")

    # 1. 验证 compare_v01 逻辑父构件聚合 + Many-to-Many 覆盖率
    report = compare_v01(pred_ifc, ref_ifc, tmp_path / "work_cw_slab")
    assert report["coverage_score_100"] > 95.0
    assert report["coverage_categories"]["slab"]["coverage_f1"] == pytest.approx(1.0, abs=0.01)
    assert report["coverage_categories"]["window"]["coverage_f1"] == pytest.approx(1.0, abs=0.01)

    win_inst = report["instance_categories"]["window"]
    assert win_inst["pred_instance_count"] == 1
    assert win_inst["ref_instance_count"] == 1  # 12 个龙骨/玻璃已聚合为 1 个逻辑 IfcCurtainWall
    assert win_inst["tp"] == 1
    assert win_inst["instance_f1"] == pytest.approx(1.0, abs=0.01)

    # 2. 验证 three_inspector 两阶段匹配：分间板与幕墙子件全判 covered，0 缺失 0 多出 0 假红灯
    pred_recs, canon = _extract_ifc(pred_ifc, role="pred")
    ref_recs, _ = _extract_ifc(ref_ifc, role="ref", canonical_storeys=canon)
    summary = _match_elements(pred_recs, ref_recs)

    assert summary["missing"] == 0
    assert summary["extra"] == 0
    assert summary["major"] == 0
    assert summary["covered_ref"] == 16  # 12 幕墙子件 + 4 分间板
    assert summary["covered_pred"] == 2  # 1 整体幕墙 + 1 整层楼板
    for r in ref_recs:
        assert r["match"]["status"] == "covered"
        assert r["match"]["covRatio"] >= 0.55
        assert len(r["match"]["cover_ids"]) >= 1


# ---------------------------------------------------------------------------
# Test 3: 官方口径下的门窗实体块法向容差 & 连续栏板 vs 180mm 净空立杆栏杆
# ---------------------------------------------------------------------------

def test_official_aligned_door_window_and_railing_tolerances(tmp_path: Path) -> None:
    """验证简化门块（沿墙厚偏 70mm）与连续栏板（对比 180mm 净空立杆栏杆）在官方口径与 3D 检视下不误判。"""
    f_p, ow_p, ctx_p, lp_p, sm_p = _new_ifc_mm([("F1", 0.0)])
    # 简化实体门块：宽 900mm，厚 60mm，高 2100mm（靠墙 y=[0, 60]）
    _add_ifc_element(
        f_p, ow_p, ctx_p, lp_p, sm_p,
        ifc_class="IfcDoor",
        name="D-F1-001",
        storey_name="F1",
        boxes_mm=[(1000.0, 0.0, 0.0, 1900.0, 60.0, 2100.0)],
    )
    # 连续栏板：长 2000mm，厚 40mm，高 1050mm
    _add_ifc_element(
        f_p, ow_p, ctx_p, lp_p, sm_p,
        ifc_class="IfcRailing",
        name="R-F1-001",
        storey_name="F1",
        boxes_mm=[(0.0, 2000.0, 0.0, 2000.0, 2040.0, 1050.0)],
    )
    pred_ifc = _finalize_ifc(f_p, ow_p, sm_p, tmp_path / "pred_door_rail.ifc")

    f_r, ow_r, ctx_r, lp_r, sm_r = _new_ifc_mm([("F1", 0.0)])
    # 参考门块：沿墙厚 Y 偏移 70mm（y=[70, 130]，仍在标准 200mm 墙厚内）
    _add_ifc_element(
        f_r, ow_r, ctx_r, lp_r, sm_r,
        ifc_class="IfcDoor",
        name="REF-D-001",
        storey_name="F1",
        boxes_mm=[(1000.0, 70.0, 0.0, 1900.0, 130.0, 2100.0)],
    )
    # 参考立杆栏杆：上下横杆 + 11 根 20mm 宽立杆（中心距 198mm -> 立杆净空 178mm <= 200mm）
    rail_boxes = [
        (0.0, 2000.0, 1010.0, 2000.0, 2040.0, 1050.0),  # 顶部扶手
        (0.0, 2000.0, 0.0, 2000.0, 2040.0, 40.0),        # 底部横杆
    ]
    for k in range(11):
        bx0 = k * 198.0
        rail_boxes.append((bx0, 2000.0, 40.0, bx0 + 20.0, 2040.0, 1010.0))
    _add_ifc_element(
        f_r, ow_r, ctx_r, lp_r, sm_r,
        ifc_class="IfcRailing",
        name="REF-R-001",
        storey_name="F1",
        boxes_mm=rail_boxes,
    )
    ref_ifc = _finalize_ifc(f_r, ow_r, sm_r, tmp_path / "ref_door_rail.ifc")

    # 1. compare_v01 official_aligned 口径验证
    report = compare_v01(pred_ifc, ref_ifc, tmp_path / "work_door_rail")
    off = report["official_aligned"]
    assert off["categories"]["door"]["f1"] > 0.95
    assert off["categories"]["railing"]["f1"] > 0.95
    assert off["official_approx_score_100"] > 95.0
    # 严格 50mm 表面 F1 对 70mm 门偏移显著更低，印证官方口径生效
    assert report["categories"]["door"]["f1"] < off["categories"]["door"]["f1"]

    # 2. three_inspector 逐件分级验证
    pred_recs, canon = _extract_ifc(pred_ifc, role="pred")
    ref_recs, _ = _extract_ifc(ref_ifc, role="ref", canonical_storeys=canon)
    summary = _match_elements(pred_recs, ref_recs)
    assert summary["major"] == 0
    assert summary["extra"] == 0
    assert summary["missing"] == 0
    by_name = {r["name"]: r for r in pred_recs}
    assert by_name["D-F1-001"]["match"]["status"] == "exact"
    assert by_name["R-F1-001"]["match"]["status"] == "exact"


# ---------------------------------------------------------------------------
# Test 4: three_inspector 尺度感知分级 + S-F3-CAP 归类 + 跨类账目守恒 + 打包验收
# ---------------------------------------------------------------------------

def test_three_inspector_scale_aware_grading_and_bucket_consistency(tmp_path: Path) -> None:
    """验证 12m 大梁 (IoU=0.98, dist=0, dL=240mm) 判 exact、S-F3-CAP 归 slab、跨类归桶账目守恒。"""
    f_p, ow_p, ctx_p, lp_p, sm_p = _new_ifc_mm([("BASE", -1000.0), ("F1", 0.0), ("F3", 6000.0)])
    # 12.24m 大梁（比 12m 参考梁两端各长 120mm，中心距 0，IoU=0.980，rel_l=0.02，截面标高 0 差）
    _add_ifc_element(
        f_p, ow_p, ctx_p, lp_p, sm_p,
        ifc_class="IfcBeam",
        name="B-F1-12M",
        storey_name="F1",
        boxes_mm=[(-120.0, 0.0, 3000.0, 12120.0, 300.0, 3600.0)],
    )
    # 闷顶平顶板 S-F3-CAP：不得误判为 roof
    _add_ifc_element(
        f_p, ow_p, ctx_p, lp_p, sm_p,
        ifc_class="IfcSlab",
        name="S-F3-CAP",
        storey_name="F3",
        boxes_mm=[(0.0, 0.0, 6000.0, 5000.0, 4000.0, 6120.0)],
        predefined_type="FLOOR",
    )
    # 预测用 IfcSlab(FLOOR) 表达筏板，参考用 IfcFooting（测试跨类 foundation->slab 归桶账目守恒）
    _add_ifc_element(
        f_p, ow_p, ctx_p, lp_p, sm_p,
        ifc_class="IfcSlab",
        name="S-BASE-SLAB",
        storey_name="BASE",
        boxes_mm=[(0.0, 0.0, -1000.0, 6000.0, 5000.0, -500.0)],
        predefined_type="FLOOR",
    )
    pred_ifc = _finalize_ifc(f_p, ow_p, sm_p, tmp_path / "pred_scale.ifc")

    f_r, ow_r, ctx_r, lp_r, sm_r = _new_ifc_mm([("BASE", -1000.0), ("F1", 0.0), ("F3", 6000.0)])
    _add_ifc_element(
        f_r, ow_r, ctx_r, lp_r, sm_r,
        ifc_class="IfcBeam",
        name="REF-B-12M",
        storey_name="F1",
        boxes_mm=[(0.0, 0.0, 3000.0, 12000.0, 300.0, 3600.0)],
    )
    _add_ifc_element(
        f_r, ow_r, ctx_r, lp_r, sm_r,
        ifc_class="IfcSlab",
        name="REF-S-F3-CAP",
        storey_name="F3",
        boxes_mm=[(0.0, 0.0, 6000.0, 5000.0, 4000.0, 6120.0)],
        predefined_type="FLOOR",
    )
    _add_ifc_element(
        f_r, ow_r, ctx_r, lp_r, sm_r,
        ifc_class="IfcFooting",
        name="REF-FOOTING-001",
        storey_name="BASE",
        boxes_mm=[(0.0, 0.0, -1000.0, 6000.0, 5000.0, -500.0)],
    )
    ref_ifc = _finalize_ifc(f_r, ow_r, sm_r, tmp_path / "ref_scale.ifc")

    pred_recs, canon = _extract_ifc(pred_ifc, role="pred")
    ref_recs, _ = _extract_ifc(ref_ifc, role="ref", canonical_storeys=canon)
    summary = _match_elements(pred_recs, ref_recs)

    by_name = {r["name"]: r for r in pred_recs}
    # 1. 12m 大梁必须是 exact 而非 major
    beam_rec = by_name["B-F1-12M"]
    assert beam_rec["match"]["status"] == "exact"
    assert beam_rec["match"]["iou"] >= 0.85
    assert beam_rec["match"]["dist"] == pytest.approx(0.0, abs=0.1)
    assert abs(beam_rec["match"]["dL"]) == pytest.approx(240.0, abs=0.5)

    # 2. S-F3-CAP 必须归入 slab 而非 roof
    cap_rec = by_name["S-F3-CAP"]
    assert cap_rec["cat"] == "slab"
    assert cap_rec["match"]["status"] == "exact"

    # 3. 跨类归桶每类账目严格守恒，杜绝 matched > ref 矛盾
    assert summary["major"] == 0
    assert summary["extra"] == 0
    assert summary["missing"] == 0
    for cat, bc in summary["by_cat"].items():
        assert bc["matched"] + bc["covered_pred"] + bc["extra"] == bc["pred"], f"pred 账目不守恒: {cat} -> {bc}"
        assert bc["matched_ref"] + bc["covered_ref"] + bc["missing"] == bc["ref"], f"ref 账目不守恒: {cat} -> {bc}"

    # 4. 实跑 build_inspector_html，验证 viewer.js (含 covered 第6状态 & 新评分字段) 可正常 esbuild 打包
    compare_v01(pred_ifc, ref_ifc, pred_ifc.parent)
    out_html, stats = build_inspector_html(
        pred_ifc=pred_ifc,
        ref_ifc=ref_ifc,
        out_html=tmp_path / "inspector_scale.html",
    )
    assert out_html.is_file()
    assert stats["exact_count"] == 3
    html_text = out_html.read_text(encoding="utf-8")
    assert "拆分/合并覆盖" in html_text
    assert "#2ea89b" in html_text
    assert "officialApproxScore100" in html_text
    assert "coverageScore100" in html_text


# ---------------------------------------------------------------------------
# Test 5: BIM-Edit 三轴校准（无 40 分保底 + 合规模型拓扑分 >= 90）
# ---------------------------------------------------------------------------

def test_bim_edit_3axis_no_free_floor_and_aligned_topology(tmp_path: Path) -> None:
    """验证空/全错模型语义分为 0（无 40 分保底），且合规无 IfcRelVoidsElement/不拆龙骨模型拓扑分 >= 90。"""
    # 5a. 空预测模型 vs 正常参考模型 -> 语义分与拓扑分均必须为 0（绝无 40 分保底）
    f_empty, ow_e, ctx_e, lp_e, sm_e = _new_ifc_mm([("F1", 0.0)])
    empty_ifc = _finalize_ifc(f_empty, ow_e, sm_e, tmp_path / "pred_empty.ifc")

    # 构造带 2 主体层 + 1 辅助屋脊层、墙、板、门、幕墙的参考模型
    f_ref, ow_r, ctx_r, lp_r, sm_r = _new_ifc_mm([("F1", 0.0), ("F2", 3000.0), ("屋顶", 6500.0)])
    for st_name, z0 in (("F1", 0.0), ("F2", 3000.0)):
        _add_ifc_element(
            f_ref, ow_r, ctx_r, lp_r, sm_r,
            ifc_class="IfcSlab", name=f"S-{st_name}", storey_name=st_name,
            boxes_mm=[(0.0, 0.0, z0, 6000.0, 4000.0, z0 + 120.0)],
            predefined_type="FLOOR",
        )
        _add_ifc_element(
            f_ref, ow_r, ctx_r, lp_r, sm_r,
            ifc_class="IfcWall", name=f"W1-{st_name}", storey_name=st_name,
            boxes_mm=[(0.0, 0.0, z0 + 120.0, 6000.0, 200.0, z0 + 3000.0)],
        )
        _add_ifc_element(
            f_ref, ow_r, ctx_r, lp_r, sm_r,
            ifc_class="IfcDoor", name=f"D1-{st_name}", storey_name=st_name,
            boxes_mm=[(1000.0, 40.0, z0 + 120.0, 1900.0, 160.0, z0 + 2220.0)],
        )
        _add_ifc_element(
            f_ref, ow_r, ctx_r, lp_r, sm_r,
            ifc_class="IfcColumn", name=f"C1-{st_name}", storey_name=st_name,
            boxes_mm=[(0.0, 3600.0, z0 + 120.0, 400.0, 4000.0, z0 + 3000.0)],
        )
    # 参考幕墙：父级 IfcCurtainWall 下挂 6 个 IfcPlate/IfcMember
    cw_p = _add_ifc_element(
        f_ref, ow_r, ctx_r, lp_r, sm_r,
        ifc_class="IfcCurtainWall", name="REF-CW", storey_name="F1", boxes_mm=None,
    )
    cw_kids = [
        _add_ifc_element(
            f_ref, ow_r, ctx_r, lp_r, sm_r,
            ifc_class="IfcPlate" if i < 3 else "IfcMember",
            name=f"CW-SUB-{i}",
            storey_name=None,
            boxes_mm=[(i % 3 * 1000.0, 3900.0, 120.0, (i % 3 + 1) * 1000.0, 4000.0, 3000.0)],
        )
        for i in range(6)
    ]
    f_ref.create_entity("IfcRelAggregates", ifcopenshell.guid.new(), ow_r, None, None, cw_p, cw_kids)
    ref_ifc = _finalize_ifc(f_ref, ow_r, sm_r, tmp_path / "ref_3axis.ifc")

    rep_empty = compare_v01(empty_ifc, ref_ifc, tmp_path / "work_empty")
    ax_empty = rep_empty["bim_edit_3axis"]
    assert ax_empty["semantic_score"] == pytest.approx(0.0, abs=0.01)
    assert ax_empty["topology_score"] == pytest.approx(0.0, abs=0.01)
    assert ax_empty["geometry_score"] == pytest.approx(0.0, abs=0.01)

    # 5b. 全错类别模型（仅含柱，无墙/板/门/窗，且柱位置完全错开）-> 语义分接近 0（无 40 分保底）
    f_wrong, ow_w, ctx_w, lp_w, sm_w = _new_ifc_mm([("F1", 0.0)])
    _add_ifc_element(
        f_wrong, ow_w, ctx_w, lp_w, sm_w,
        ifc_class="IfcRailing", name="WRONG-RAIL", storey_name="F1",
        boxes_mm=[(20000.0, 20000.0, 0.0, 21000.0, 20050.0, 1000.0)],
    )
    wrong_ifc = _finalize_ifc(f_wrong, ow_w, sm_w, tmp_path / "pred_wrong.ifc")
    rep_wrong = compare_v01(wrong_ifc, ref_ifc, tmp_path / "work_wrong")
    assert rep_wrong["bim_edit_3axis"]["semantic_score"] == pytest.approx(0.0, abs=0.01)

    # 5c. 合规精准预测模型：仅 2 主体层（无空屋脊层）、门窗与墙分别建模（0 IfcRelVoidsElement）、整体幕墙（不拆龙骨）
    f_ok, ow_o, ctx_o, lp_o, sm_o = _new_ifc_mm([("F1", 0.0), ("F2", 3000.0)])
    for st_name, z0 in (("F1", 0.0), ("F2", 3000.0)):
        _add_ifc_element(
            f_ok, ow_o, ctx_o, lp_o, sm_o,
            ifc_class="IfcSlab", name=f"S-{st_name}", storey_name=st_name,
            boxes_mm=[(0.0, 0.0, z0, 6000.0, 4000.0, z0 + 120.0)],
            predefined_type="FLOOR",
        )
        _add_ifc_element(
            f_ok, ow_o, ctx_o, lp_o, sm_o,
            ifc_class="IfcWall", name=f"W1-{st_name}", storey_name=st_name,
            boxes_mm=[(0.0, 0.0, z0 + 120.0, 6000.0, 200.0, z0 + 3000.0)],
        )
        _add_ifc_element(
            f_ok, ow_o, ctx_o, lp_o, sm_o,
            ifc_class="IfcDoor", name=f"D1-{st_name}", storey_name=st_name,
            boxes_mm=[(1000.0, 40.0, z0 + 120.0, 1900.0, 160.0, z0 + 2220.0)],
        )
        _add_ifc_element(
            f_ok, ow_o, ctx_o, lp_o, sm_o,
            ifc_class="IfcColumn", name=f"C1-{st_name}", storey_name=st_name,
            boxes_mm=[(0.0, 3600.0, z0 + 120.0, 400.0, 4000.0, z0 + 3000.0)],
        )
    _add_ifc_element(
        f_ok, ow_o, ctx_o, lp_o, sm_o,
        ifc_class="IfcCurtainWall", name="CW-MONO", storey_name="F1",
        boxes_mm=[(0.0, 3900.0, 120.0, 3000.0, 4000.0, 3000.0)],
    )
    ok_ifc = _finalize_ifc(f_ok, ow_o, sm_o, tmp_path / "pred_ok.ifc")

    rep_ok = compare_v01(ok_ifc, ref_ifc, tmp_path / "work_ok")
    ax_ok = rep_ok["bim_edit_3axis"]
    assert ax_ok["topology_score"] >= 90.0, f"合规模型拓扑分应 >= 90，实测 {ax_ok}"
    assert ax_ok["semantic_score"] >= 90.0, f"合规模型语义分应 >= 90，实测 {ax_ok}"
    assert ax_ok["geometry_score"] >= 90.0, f"合规模型几何分应 >= 90，实测 {ax_ok}"
    assert ax_ok["overall_3axis_score"] >= 90.0
