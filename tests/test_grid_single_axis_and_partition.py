# -*- coding: utf-8 -*-
"""单向共享轴缺失配准（跨层无标签轴线 + 柱心 1D-RANSAC）与轴跨序列门禁单元测试。"""

from __future__ import annotations

import ezdxf
import pytest

from cad2bim.exceptions import InvalidGeometryError
from cad2bim.geo.grid_aligner import (
    align_floor_view,
    apply_transform_2d,
    filter_axes_by_span_sequence,
)


def _add_labeled_v_axis(msp, x: float, y0: float, y1: float, label: str, bubble_y: float | None = None) -> None:
    msp.add_line((x, y0), (x, y1), dxfattribs={"layer": "AXIS"})
    by = (y0 - 800.0) if bubble_y is None else bubble_y
    msp.add_circle((x, by), radius=400.0, dxfattribs={"layer": "AXIS"})
    msp.add_text(label, height=250.0, dxfattribs={"layer": "AXIS_TEXT", "insert": (x - 50.0, by - 50.0)})


def _add_labeled_h_axis(msp, y: float, x0: float, x1: float, label: str, bubble_x: float | None = None) -> None:
    msp.add_line((x0, y), (x1, y), dxfattribs={"layer": "AXIS"})
    bx = (x0 - 800.0) if bubble_x is None else bubble_x
    msp.add_circle((bx, y), radius=400.0, dxfattribs={"layer": "AXIS"})
    msp.add_text(label, height=250.0, dxfattribs={"layer": "AXIS_TEXT", "insert": (bx - 50.0, y - 50.0)})


def _add_square_column(msp, cx: float, cy: float, size: float = 500.0, layer: str = "S_COL") -> None:
    h = size * 0.5
    msp.add_lwpolyline(
        [(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h)],
        close=True,
        dxfattribs={"layer": layer},
    )


def _build_f1_reference(msp, vx_map: dict[str, float], hy_map: dict[str, float], col_centers: list[tuple[float, float]] | None = None) -> dict:
    min_x, max_x = min(vx_map.values()), max(vx_map.values())
    min_y, max_y = min(hy_map.values()), max(hy_map.values())
    for lbl, x in vx_map.items():
        _add_labeled_v_axis(msp, x, min_y - 1000.0, max_y + 1000.0, lbl, bubble_y=min_y - 1800.0)
    for lbl, y in hy_map.items():
        _add_labeled_h_axis(msp, y, min_x - 1000.0, max_x + 1000.0, lbl, bubble_x=min_x - 1800.0)
    for cx, cy in (col_centers or []):
        _add_square_column(msp, cx, cy, size=500.0)
    return {
        "view_id": "F1",
        "storey_name": "首层",
        "discipline": "arch",
        "bbox_mm": [min_x - 4000.0, min_y - 4000.0, max_x + 4000.0, max_y + 4000.0],
    }


def test_single_axis_plus_unlabeled_ortho_grid_lines():
    """Test 1: F5 仅有竖向 1..6 轴号，横向仅有无标签长轴线（与 F1 A..D 间距一致），应以 Stage A 精确配准。"""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    vx_f1 = {"1": 0.0, "2": 3600.0, "3": 7800.0, "4": 11400.0, "5": 15600.0, "6": 19200.0}
    hy_f1 = {"A": 0.0, "B": 5400.0, "C": 9600.0, "D": 15600.0}
    f1_view = _build_f1_reference(msp, vx_f1, hy_f1)

    # F5 平移 (+50000, +80000)，保留 1..6 竖轴标签，但横向仅画无标签长轴线（零横轴气泡）
    dx, dy = 50000.0, 80000.0
    for lbl, x in vx_f1.items():
        _add_labeled_v_axis(msp, x + dx, dy - 1000.0, dy + 16600.0, lbl, bubble_y=dy - 1800.0)
    for y in hy_f1.values():
        msp.add_line((dx - 1000.0, y + dy), (dx + 20200.0, y + dy), dxfattribs={"layer": "AXIS"})

    spec = {
        "origin_axes": ["1", "A"],
        "pos_x_axes": ["1", "2"],
        "pos_y_axes": ["A", "B"],
        "axis_spacings_mm": [
            {"from_axis": "1", "to_axis": "2", "distance_mm": 3600.0},
            {"from_axis": "A", "to_axis": "B", "distance_mm": 5400.0},
        ],
    }
    f1_frame = align_floor_view(doc, f1_view, spec, reference_frame=None)
    assert f1_frame["alignment_mode"] == "spec_direct"

    f5_view = {
        "view_id": "F5",
        "storey_name": "五层",
        "discipline": "arch",
        "bbox_mm": [dx - 4000.0, dy - 4000.0, dx + 23200.0, dy + 19600.0],
    }
    f5_frame = align_floor_view(doc, f5_view, spec, reference_frame=f1_frame)

    assert f5_frame["alignment_mode"] == "single_axis_plus_ortho_ransac"
    assert f5_frame["ortho_anchor_method"] == "unlabeled_grid_lines"
    assert f5_frame["ortho_inlier_count"] == 4
    assert f5_frame["ortho_residual_mm"] <= 1.0
    assert f5_frame["det_r"] == pytest.approx(1.0, abs=1e-6)
    assert f5_frame["p07_qc"]["passed"] is True

    # 验证变换矩阵将 F5 局部坐标精确映射回 F1 全局坐标（误差 < 1.0 mm）
    for gx, gy in [(0.0, 0.0), (11400.0, 9600.0), (19200.0, 15600.0)]:
        mapped = apply_transform_2d((gx + dx, gy + dy), f5_frame["transform_2d"])
        assert mapped[0] == pytest.approx(gx, abs=1.0)
        assert mapped[1] == pytest.approx(gy, abs=1.0)


def test_single_axis_plus_column_centroid_ransac_and_refuses_reflection():
    """Test 2: F5 无任何横向轴线，仅凭 6 根跨层同位柱心 1D-RANSAC 精确锚定 Y 平移，且严格拒绝镜像反射。"""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    vx_f1 = {"1": 0.0, "2": 3600.0, "3": 7800.0, "4": 11400.0, "5": 15600.0, "6": 19200.0}
    hy_f1 = {"A": 0.0, "B": 5400.0, "C": 11400.0, "D": 15600.0}
    col_centers = [
        (0.0, 0.0), (7800.0, 0.0), (15600.0, 0.0),
        (0.0, 11400.0), (7800.0, 11400.0), (15600.0, 11400.0),
    ]
    f1_view = _build_f1_reference(msp, vx_f1, hy_f1, col_centers=col_centers)

    # F5：平移 (+50000, +80000)，仅竖轴 1..6 + 6 根 500x500 方柱，零横向轴线
    dx, dy = 50000.0, 80000.0
    for lbl, x in vx_f1.items():
        _add_labeled_v_axis(msp, x + dx, dy - 1000.0, dy + 16600.0, lbl, bubble_y=dy - 1800.0)
    for cx, cy in col_centers:
        _add_square_column(msp, cx + dx, cy + dy, size=500.0)

    # 构造非对称 Y 镜像反射视图（det_r = -1）：3 行非等距柱（Y=0, 5400, 15600，共 9 柱）在 Y 方向镜像翻转，必须被拒绝
    dx_m, dy_m = 120000.0, 80000.0
    mirror_cols_f1 = [
        (0.0, 0.0), (7800.0, 0.0), (15600.0, 0.0),
        (0.0, 5400.0), (7800.0, 5400.0), (15600.0, 5400.0),
        (0.0, 15600.0), (7800.0, 15600.0), (15600.0, 15600.0),
    ]
    for lbl, x in vx_f1.items():
        _add_labeled_v_axis(msp, x + dx_m, dy_m - 17000.0, dy_m + 5000.0, lbl, bubble_y=dy_m - 18000.0)
    for cx, cy in mirror_cols_f1:
        # Y 取反镜像：y_local = dy_m - cy（行距从下到上变为 10200, 5400，与正放 5400, 10200 相反）
        _add_square_column(msp, cx + dx_m, dy_m - cy, size=500.0)

    spec = {
        "origin_axes": ["1", "A"],
        "pos_x_axes": ["1", "2"],
        "pos_y_axes": ["A", "B"],
        "axis_spacings_mm": [
            {"from_axis": "1", "to_axis": "2", "distance_mm": 3600.0},
            {"from_axis": "A", "to_axis": "B", "distance_mm": 5400.0},
        ],
    }
    f1_frame = align_floor_view(doc, f1_view, spec, reference_frame=None)
    assert len(f1_frame.get("column_centroids_mm") or []) == 6

    f5_view = {
        "view_id": "F5",
        "storey_name": "五层",
        "discipline": "arch",
        "bbox_mm": [dx - 4000.0, dy - 4000.0, dx + 23200.0, dy + 19600.0],
    }
    f5_frame = align_floor_view(doc, f5_view, spec, reference_frame=f1_frame)

    assert f5_frame["alignment_mode"] == "single_axis_plus_ortho_ransac"
    assert f5_frame["ortho_anchor_method"] == "column_centroid_ransac"
    assert f5_frame["ortho_inlier_count"] == 6
    assert f5_frame["ortho_residual_mm"] <= 1.0
    assert f5_frame["det_r"] == pytest.approx(1.0, abs=1e-6)
    assert f5_frame["p07_qc"]["passed"] is True

    mapped = apply_transform_2d((7800.0 + dx, 11400.0 + dy), f5_frame["transform_2d"])
    assert mapped[0] == pytest.approx(7800.0, abs=1.0)
    assert mapped[1] == pytest.approx(11400.0, abs=1.0)

    f1_frame_9 = {**f1_frame, "column_centroids_mm": [[x, y] for x, y in mirror_cols_f1]}
    f5_mirrored_view = {
        "view_id": "F5_MIRROR",
        "storey_name": "五层镜像",
        "discipline": "arch",
        "bbox_mm": [dx_m - 4000.0, dy_m - 20000.0, dx_m + 23200.0, dy_m + 8000.0],
    }
    with pytest.raises(InvalidGeometryError, match="镜像反射"):
        align_floor_view(doc, f5_mirrored_view, spec, reference_frame=f1_frame_9)


def test_single_axis_anti_hallucination_rejects_insufficient_columns():
    """Test 3: F5 有 1..6 竖轴、零横向轴线、且仅有 1 根柱（< 4），必须硬拒收抛出 InvalidGeometryError。"""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    vx_f1 = {"1": 0.0, "2": 3600.0, "3": 7800.0, "4": 11400.0, "5": 15600.0, "6": 19200.0}
    hy_f1 = {"A": 0.0, "B": 5400.0, "C": 11400.0, "D": 15600.0}
    col_centers = [
        (0.0, 0.0), (7800.0, 0.0), (15600.0, 0.0),
        (0.0, 11400.0), (7800.0, 11400.0), (15600.0, 11400.0),
    ]
    f1_view = _build_f1_reference(msp, vx_f1, hy_f1, col_centers=col_centers)
    dx, dy = 50000.0, 80000.0
    for lbl, x in vx_f1.items():
        _add_labeled_v_axis(msp, x + dx, dy - 1000.0, dy + 16600.0, lbl, bubble_y=dy - 1800.0)
    # 仅 1 根柱（远小于 4 根门槛）
    _add_square_column(msp, 0.0 + dx, 0.0 + dy, size=500.0)

    spec = {
        "origin_axes": ["1", "A"],
        "pos_x_axes": ["1", "2"],
        "pos_y_axes": ["A", "B"],
        "axis_spacings_mm": [
            {"from_axis": "1", "to_axis": "2", "distance_mm": 3600.0},
            {"from_axis": "A", "to_axis": "B", "distance_mm": 5400.0},
        ],
    }
    f1_frame = align_floor_view(doc, f1_view, spec, reference_frame=None)

    f5_view = {
        "view_id": "F5",
        "storey_name": "五层",
        "discipline": "arch",
        "bbox_mm": [dx - 4000.0, dy - 4000.0, dx + 23200.0, dy + 19600.0],
    }
    with pytest.raises(InvalidGeometryError, match="1D-RANSAC"):
        align_floor_view(doc, f5_view, spec, reference_frame=f1_frame)


def test_axis_span_sequence_decoy_filter_same_labels_and_prefix_groups():
    """Test 4: 真实轴网 [3600, 4200, 3600, 4200] 与图例/分区诱饵 [3000, 3000, 3000, 3000] 并存时，筛选真实轴网并丢弃诱饵。"""
    spec_spacings = [
        {"from_axis": "1", "to_axis": "2", "distance_mm": 3600.0},
        {"from_axis": "2", "to_axis": "3", "distance_mm": 4200.0},
        {"from_axis": "3", "to_axis": "4", "distance_mm": 3600.0},
        {"from_axis": "4", "to_axis": "5", "distance_mm": 4200.0},
    ]

    # 4a. 直接单元测试：同名多候选（诱饵票数更高、排在前）
    dup_candidates = {
        "1": [(40000.0, 3, 2), (0.0, 1, 1)],
        "2": [(43000.0, 3, 2), (3600.0, 1, 1)],
        "3": [(46000.0, 3, 2), (7800.0, 1, 1)],
        "4": [(49000.0, 3, 2), (11400.0, 1, 1)],
        "5": [(52000.0, 3, 2), (15600.0, 1, 1)],
    }
    filtered = filter_axes_by_span_sequence(dup_candidates, spec_spacings, scale_mm_per_unit=1.0, tol_mm=10.0)
    assert filtered == {"1": 0.0, "2": 3600.0, "3": 7800.0, "4": 11400.0, "5": 15600.0}

    # 4b. 直接单元测试：分区前缀诱饵（D-1..D-5 为 3000 假轴网，1..5 为真实轴网）
    prefix_candidates = {
        "D-1": [40000.0], "D-2": [43000.0], "D-3": [46000.0], "D-4": [49000.0], "D-5": [52000.0],
        "1": [0.0], "2": [3600.0], "3": [7800.0], "4": [11400.0], "5": [15600.0],
    }
    filtered_pref = filter_axes_by_span_sequence(prefix_candidates, spec_spacings, scale_mm_per_unit=1.0, tol_mm=10.0)
    assert filtered_pref == {"1": 0.0, "2": 3600.0, "3": 7800.0, "4": 11400.0, "5": 15600.0}

    # 4c. 米制坐标（scale_mm_per_unit=1000.0）
    meter_candidates = {
        "1": [40.0, 0.0], "2": [43.0, 3.6], "3": [46.0, 7.8], "4": [49.0, 11.4], "5": [52.0, 15.6],
    }
    filtered_m = filter_axes_by_span_sequence(meter_candidates, spec_spacings, scale_mm_per_unit=1000.0, tol_mm=10.0)
    assert filtered_m == {"1": 0.0, "2": 3.6, "3": 7.8, "4": 11.4, "5": 15.6}

    # 4d. 端到端 align_floor_view：同一视图含真实轴网 1..5 与右侧诱饵迷你图例轴网 1..5（诱饵给 2 个气泡以测试不会按票数错选）
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    real_vx = {"1": 0.0, "2": 3600.0, "3": 7800.0, "4": 11400.0, "5": 15600.0}
    decoy_vx = {"1": 30000.0, "2": 33000.0, "3": 36000.0, "4": 39000.0, "5": 42000.0}
    real_hy = {"A": 0.0, "B": 6000.0, "C": 12000.0}

    for lbl, x in real_vx.items():
        _add_labeled_v_axis(msp, x, -1000.0, 13000.0, lbl, bubble_y=-1800.0)
    for lbl, x in decoy_vx.items():
        # 诱饵图例在上下两端都标气泡（2 票 > 真实轴网 1 票），旧版按票数必错选诱饵！
        _add_labeled_v_axis(msp, x, 0.0, 8000.0, lbl, bubble_y=-800.0)
        msp.add_circle((x, 8800.0), radius=400.0, dxfattribs={"layer": "AXIS"})
        msp.add_text(lbl, height=250.0, dxfattribs={"layer": "AXIS_TEXT", "insert": (x - 50.0, 8750.0)})
    for lbl, y in real_hy.items():
        _add_labeled_h_axis(msp, y, -1000.0, 16600.0, lbl, bubble_x=-1800.0)

    view = {
        "view_id": "F1",
        "storey_name": "首层",
        "discipline": "arch",
        "bbox_mm": [-4000.0, -4000.0, 46000.0, 16000.0],
    }
    spec = {
        "origin_axes": ["1", "A"],
        "pos_x_axes": ["1", "2"],
        "pos_y_axes": ["A", "B"],
        "axis_spacings_mm": spec_spacings + [
            {"from_axis": "A", "to_axis": "B", "distance_mm": 6000.0},
            {"from_axis": "B", "to_axis": "C", "distance_mm": 6000.0},
        ],
    }
    frame = align_floor_view(doc, view, spec, reference_frame=None)
    assert frame["spacing_all_ok_10mm"] is True
    assert frame["shared_axis_max_err_mm"] < 1.0
    assert frame["v_axes_dxf_mm"] == real_vx
    assert frame["origin_dxf_mm"] == pytest.approx([0.0, 0.0], abs=1.0)


def test_single_axis_180_deg_rotation_preserves_det_r_plus_one():
    """180° 旋转且仅单向标轴时，必须保持 det_r == +1.0（禁止镜像）并准确恢复正交平移。"""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    vx_f1 = {"1": 0.0, "2": 3600.0, "3": 7800.0, "4": 11400.0}
    hy_f1 = {"A": 0.0, "B": 5400.0, "C": 9600.0, "D": 15600.0}
    f1_view = _build_f1_reference(msp, vx_f1, hy_f1)
    # F2 绕全局原点旋转 180° 后再平移 (90000, 90000)：(x_loc, y_loc) = (90000 - gx, 90000 - gy)
    ox, oy = 90000.0, 90000.0
    for lbl, gx in vx_f1.items():
        _add_labeled_v_axis(msp, ox - gx, oy - 16600.0, oy + 1000.0, lbl, bubble_y=oy - 17400.0)
    for gy in hy_f1.values():
        msp.add_line((ox - 12400.0, oy - gy), (ox + 1000.0, oy - gy), dxfattribs={"layer": "AXIS"})

    spec = {
        "origin_axes": ["1", "A"],
        "pos_x_axes": ["1", "2"],
        "pos_y_axes": ["A", "B"],
        "axis_spacings_mm": [
            {"from_axis": "1", "to_axis": "2", "distance_mm": 3600.0},
            {"from_axis": "A", "to_axis": "B", "distance_mm": 5400.0},
        ],
    }
    f1_frame = align_floor_view(doc, f1_view, spec, reference_frame=None)

    f2_view = {
        "view_id": "F2",
        "storey_name": "二层",
        "discipline": "arch",
        "bbox_mm": [ox - 15000.0, oy - 20000.0, ox + 4000.0, oy + 4000.0],
    }
    f2_frame = align_floor_view(doc, f2_view, spec, reference_frame=f1_frame)
    assert f2_frame["alignment_mode"] == "single_axis_plus_ortho_ransac"
    assert f2_frame["det_r"] == pytest.approx(1.0, abs=1e-6)
    mapped = apply_transform_2d((ox - 7800.0, oy - 9600.0), f2_frame["transform_2d"])
    assert mapped[0] == pytest.approx(7800.0, abs=1.0)
    assert mapped[1] == pytest.approx(9600.0, abs=1.0)


def test_filter_axes_by_span_sequence_numeric_list_and_no_spec_compat():
    """验证无标签纯数字跨度序列输入及无 spec 时的向后兼容性。"""
    prefix_candidates = {
        "D-1": [40000.0], "D-2": [43000.0], "D-3": [46000.0], "D-4": [49000.0], "D-5": [52000.0],
        "1": [0.0], "2": [3600.0], "3": [7800.0], "4": [11400.0], "5": [15600.0],
    }
    res = filter_axes_by_span_sequence(prefix_candidates, [3600.0, 4200.0, 3600.0, 4200.0], tol_mm=10.0)
    assert res == {"1": 0.0, "2": 3600.0, "3": 7800.0, "4": 11400.0, "5": 15600.0}

    # 无 spec_spacings_mm 时保持既有行为（按票数优先）
    compat = filter_axes_by_span_sequence(
        {"1": [(100.0, 2, 1), (200.0, 1, 1)], "2": [(3700.0, 1, 1)]},
        None,
    )
    assert compat == {"1": 100.0, "2": 3700.0}

    # 大跨度建筑（50m 宽，1..9 轴）且题规仅约束 1-2 间距时，不得误杀远端高票真轴（如 6 轴）
    wide_cands = {
        "1": [(0.0, 2, 1), (20850.0, 1, 2)],
        "2": [(3600.0, 2, 1)],
        "3": [(10800.0, 2, 1)],
        "4": [(18000.0, 2, 1)],
        "5": [(25200.0, 2, 1), (16500.0, 1, 1)],
        "6": [(32400.0, 2, 1), (2500.0, 1, 1)],
        "7": [(39600.0, 2, 1)],
        "8": [(46800.0, 2, 1)],
        "9": [(50400.0, 2, 1)],
    }
    wide_res = filter_axes_by_span_sequence(
        wide_cands,
        [{"from_axis": "1", "to_axis": "2", "distance_mm": 3600.0}],
        tol_mm=10.0,
    )
    assert wide_res["1"] == 0.0
    assert wide_res["5"] == 25200.0
    assert wide_res["6"] == 32400.0


def test_filter_axes_meter_close_duplicates_and_invalid_scale():
    """Fix Round 1: 米制候选间距 < 5.0 m（如 [2.0, 0.0]）不得在去重阶段被误合并，且非正 scale 必须抛 ValueError。"""
    spec_spacings = [
        {"from_axis": "1", "to_axis": "2", "distance_mm": 3600.0},
        {"from_axis": "2", "to_axis": "3", "distance_mm": 4200.0},
        {"from_axis": "3", "to_axis": "4", "distance_mm": 3600.0},
    ]
    # 诱饵在每个轴号上仅偏移 < 5.0 m 且票数更高：旧版 5.0 原始单位去重会把真轴吞并
    close_meter_cands = {
        "1": [(2.0, 3, 2), (0.0, 1, 1)],
        "2": [(5.0, 3, 2), (3.6, 1, 1)],
        "3": [(8.0, 3, 2), (7.8, 1, 1)],
        "4": [(11.0, 3, 2), (11.4, 1, 1)],
    }
    # 显式 scale_mm_per_unit=1000.0
    res_explicit = filter_axes_by_span_sequence(
        close_meter_cands, spec_spacings, scale_mm_per_unit=1000.0, tol_mm=10.0
    )
    assert res_explicit == {"1": 0.0, "2": 3.6, "3": 7.8, "4": 11.4}

    # 自动米制识别（scale_mm_per_unit=1.0 但原始跨度 < 500）
    res_auto = filter_axes_by_span_sequence(
        close_meter_cands, spec_spacings, scale_mm_per_unit=1.0, tol_mm=10.0
    )
    assert res_auto == {"1": 0.0, "2": 3.6, "3": 7.8, "4": 11.4}

    # 非正 / 非有限 scale 必须抛出 ValueError
    for bad_scale in (0.0, -1.0, -1000.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            filter_axes_by_span_sequence(close_meter_cands, spec_spacings, scale_mm_per_unit=bad_scale)



