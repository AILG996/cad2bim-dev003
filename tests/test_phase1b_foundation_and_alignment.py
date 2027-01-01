# -*- coding: utf-8 -*-
"""
Phase 1B 单元测试：
1. extract_foundation_top_info：防“筏板”无关提及误判（清单/书名号/否定句），保留真正筏板与复合基础；
2. struct_splitter 角色纯化：编号施工说明含“墙柱”不得否决基础平面图 is_found；
   标题栏图名兜底 + 气泡锚定自定义图层轴网识别；
3. is_sloped_roof_beam_plan：ATTIC + 独立屋面层梁配筋图 / 折梁 高度随坡；
4. _infer_target_storeys_and_elevs：450 mm 结构降板偏移（31.95m vs RF 32.40m）安全匹配并保留 explicit_z_by_storey；
5. align_by_point_centroids_translation：无轴号平移视图精确配准（<1 mm）、噪声/镜像/平票安全拒收；
6. slab_detector 通道 5：通用标注锚定基础轮廓发现（非关键字图层、未闭合 5 点首尾重合矩形）；
7. column_detector extend_columns_z_extents：低层结构标高柱脚延伸至基础顶（不依赖 level_fallback_bottom）。
"""

from __future__ import annotations

import ezdxf

from cad2bim.elements.column_detector import extend_columns_z_extents
from cad2bim.elements.slab_detector import _extract_footings_from_struct, build_approx_slabs_from_walls
from cad2bim.geo.grid_aligner import align_by_point_centroids_translation, align_floor_view
from cad2bim.views.struct_splitter import (
    _infer_target_storeys_and_elevs,
    detect_and_align_struct_views,
    extract_foundation_top_info,
    extract_raft_thickness_mm,
)


def _base_spec():
    return {
        "origin_axes": ["1", "A"],
        "pos_x_axes": ["1", "2"],
        "pos_y_axes": ["A", "B"],
        "axis_spacings_mm": [
            {"from_axis": "1", "to_axis": "2", "distance_mm": 6000.0},
            {"from_axis": "2", "to_axis": "3", "distance_mm": 6000.0},
            {"from_axis": "A", "to_axis": "B", "distance_mm": 5000.0},
            {"from_axis": "B", "to_axis": "C", "distance_mm": 5000.0},
        ],
    }


def _add_grid(msp, ox: float, oy: float, xs=(0.0, 6000.0, 12000.0), ys=(0.0, 5000.0, 10000.0),
              x_lbls=("1", "2", "3"), y_lbls=("A", "B", "C"), line_ly="AXIS", bub_ly="AXIS_TEXT"):
    for x, lbl in zip(xs, x_lbls):
        msp.add_line((ox + x, oy - 1500.0), (ox + x, oy + max(ys) + 1500.0), dxfattribs={"layer": line_ly})
        for by in (oy - 2000.0, oy + max(ys) + 2000.0):
            msp.add_circle((ox + x, by), radius=400.0, dxfattribs={"layer": bub_ly})
            msp.add_text(lbl, dxfattribs={"height": 350.0, "layer": bub_ly, "insert": (ox + x - 100.0, by - 150.0)})
    for y, lbl in zip(ys, y_lbls):
        msp.add_line((ox - 1500.0, oy + y), (ox + max(xs) + 1500.0, oy + y), dxfattribs={"layer": line_ly})
        for bx in (ox - 2000.0, ox + max(xs) + 2000.0):
            msp.add_circle((bx, oy + y), radius=400.0, dxfattribs={"layer": bub_ly})
            msp.add_text(lbl, dxfattribs={"height": 350.0, "layer": bub_ly, "insert": (bx - 100.0, oy + y - 150.0)})


def _add_rect(msp, x0, y0, x1, y1, layer, closed=True):
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    if not closed:
        pts.append((x0, y0))
    msp.add_lwpolyline(pts, close=closed, dxfattribs={"layer": layer})


# ---------------------------------------------------------------------------
# 1. False-raft vs genuine raft classification
# ---------------------------------------------------------------------------
def test_extract_foundation_top_info_rejects_incidental_raft_mentions():
    doc = ezdxf.new("R2010")
    all_texts = [
        (0.0, 0.0, "基础形式采用机械成孔灌注桩基础。", "S-NOTE"),
        (0.0, 1000.0, "11.05 本工程采用旋挖成孔灌注桩，应进行沉降变形检测。", "S-NOTE"),
        (0.0, 2000.0, "(有承台或筏板时不设)", "S-NOTE"),
        (0.0, 3000.0, "11.02桩基础、独立基础、筏板基础、条形基础基槽开挖后应验槽。", "S-NOTE"),
        (0.0, 4000.0, "4.本图应结合22G101-3《独立基础、条形基础、筏板基础》施工。", "S-NOTE"),
        (0.0, 5000.0, "筏板、结构底板", "S-NOTE"),
        (0.0, 6000.0, "图中未注明基顶标高为：-0.500。", "S-NOTE"),
    ]
    z_mm, is_raft = extract_foundation_top_info(doc, lowest_storey_z_mm=0.0, all_texts=all_texts)
    assert z_mm == -500.0
    assert is_raft is False


def test_extract_foundation_top_info_accepts_genuine_raft():
    doc = ezdxf.new("R2010")
    all_texts = [
        (0.0, 0.0, "8.1 本工程地基基础为筏板基础。", "0"),
        (0.0, 1000.0, "说 明:1.未特殊注明处筏板厚度为600mm。", "WENZI"),
        (0.0, 2000.0, "2、筏板顶面标高______________，要求埋深不小于____。", "S-NOTE"),
        (6000.0, 2000.0, "-0.800", "S-NOTE"),
    ]
    z_mm, is_raft = extract_foundation_top_info(doc, lowest_storey_z_mm=0.0, all_texts=all_texts)
    assert z_mm == -800.0
    assert is_raft is True


def test_extract_foundation_top_info_accepts_combo_raft_and_pad():
    doc = ezdxf.new("R2010")
    all_texts = [
        (0.0, 0.0, "板面标高:-4.800", "筏板基础"),
        (0.0, 1000.0, "筏板范围内的独基顶标高同筏板板面", "筏板基础"),
        (0.0, 2000.0, "筏板底部通长钢筋，在独基处不截断", "基础总说明"),
    ]
    z_mm, is_raft = extract_foundation_top_info(doc, lowest_storey_z_mm=-4500.0, all_texts=all_texts)
    assert z_mm == -4800.0
    assert is_raft is True


# ---------------------------------------------------------------------------
# 2. Numbered construction note must not suppress is_found
# ---------------------------------------------------------------------------
def test_numbered_note_mentioning_wall_column_does_not_reject_foundation_plan():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    spec = _base_spec()
    _add_rect(msp, -6000.0, -6000.0, 20000.0, 18000.0, "TK")
    _add_grid(msp, 0.0, 0.0)
    # 4 closed footings on foundation layer
    for fx, fy in ((0.0, 0.0), (6000.0, 0.0), (0.0, 5000.0), (6000.0, 5000.0)):
        _add_rect(msp, fx - 1000.0, fy - 1000.0, fx + 1000.0, fy + 1000.0, "S-独立基础")
    msp.add_text("基础平面图", dxfattribs={"height": 500.0, "layer": "NUM", "insert": (2000.0, -4500.0)})
    msp.add_text(
        "4.基础图应结合上部墙柱定位图施工。",
        dxfattribs={"height": 300.0, "layer": "S-NOTE", "insert": (2000.0, -5200.0)},
    )
    arch_f1 = {
        "view_id": "F1",
        "storey_name": "首层",
        "discipline": "arch",
        "transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "global_x_axes_mm": {"1": 0.0, "2": 6000.0, "3": 12000.0},
        "global_y_axes_mm": {"A": 0.0, "B": 5000.0, "C": 10000.0},
    }
    arch_storeys = [
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
        {"storey_id": "F2", "storey_name": "二层", "elevation_mm": 3900.0},
    ]
    res = detect_and_align_struct_views(doc, arch_f1, arch_storeys, spec)
    assert len(res["foundation_plans"]) == 1
    assert res["foundation_plans"][0]["is_found"] is True
    assert res["foundation_plans"][0]["is_col"] is False


# ---------------------------------------------------------------------------
# 3. Sloped roof beam plan flag when ATTIC exists without RF
# ---------------------------------------------------------------------------
def test_sloped_roof_beam_plan_flag_with_attic_storey():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    spec = _base_spec()
    # Frame 1: flat ATTIC beam plan
    _add_rect(msp, -6000.0, -6000.0, 20000.0, 18000.0, "TK")
    _add_grid(msp, 0.0, 0.0)
    msp.add_text("闷顶层梁配筋图", dxfattribs={"height": 500.0, "layer": "NUM", "insert": (2000.0, -4500.0)})
    for i in range(4):
        msp.add_line((0.0, i * 2500.0), (12000.0, i * 2500.0), dxfattribs={"layer": "S-BEAM"})
        msp.add_text(f"KL{i+1} 200x400", dxfattribs={"height": 250.0, "layer": "S-TEXT", "insert": (2000.0, i * 2500.0 + 200.0)})

    # Frame 2: sloped roof beam plan
    ox = 35000.0
    _add_rect(msp, ox - 6000.0, -6000.0, ox + 20000.0, 18000.0, "TK")
    _add_grid(msp, ox, 0.0)
    msp.add_text("屋面层梁配筋图", dxfattribs={"height": 500.0, "layer": "NUM", "insert": (ox + 2000.0, -4500.0)})
    msp.add_text("折梁 高度随坡", dxfattribs={"height": 300.0, "layer": "S-TEXT", "insert": (ox + 2000.0, -5200.0)})
    for i in range(4):
        msp.add_line((ox, i * 2500.0), (ox + 12000.0, i * 2500.0), dxfattribs={"layer": "S-BEAM"})
        msp.add_text(f"WKL{i+1} 200x500", dxfattribs={"height": 250.0, "layer": "S-TEXT", "insert": (ox + 2000.0, i * 2500.0 + 200.0)})

    arch_f1 = {
        "view_id": "F1",
        "storey_name": "首层",
        "discipline": "arch",
        "transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "global_x_axes_mm": {"1": 0.0, "2": 6000.0, "3": 12000.0},
        "global_y_axes_mm": {"A": 0.0, "B": 5000.0, "C": 10000.0},
    }
    arch_storeys = [
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
        {"storey_id": "ATTIC", "storey_name": "闷顶层", "elevation_mm": 10500.0},
    ]
    res = detect_and_align_struct_views(doc, arch_f1, arch_storeys, spec)
    attic_plan = next(p for p in res["beam_plans"] if "闷顶层" in p["titles"][0])
    roof_plan = next(p for p in res["beam_plans"] if "屋面层" in p["titles"][0])
    assert not attic_plan.get("is_sloped_roof_beam_plan", False)
    assert roof_plan.get("is_sloped_roof_beam_plan") is True
    assert roof_plan["target_storey_ids"] == ["ATTIC"]


# ---------------------------------------------------------------------------
# 4. 450 mm roof structural elevation offset vs RF (and 650 mm podium stays separate)
# ---------------------------------------------------------------------------
def test_infer_target_storeys_matches_450mm_roof_offset_preserving_explicit_z():
    arch_storeys = [
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
        {"storey_id": "F4", "storey_name": "四层", "elevation_mm": 12900.0},
        {"storey_id": "M1", "storey_name": "夹层", "elevation_mm": 28500.0},
        {"storey_id": "RF", "storey_name": "屋面层", "elevation_mm": 32400.0},
    ]
    sids, ez, ez_map = _infer_target_storeys_and_elevs(["31.95m 梁结构平面图"], arch_storeys)
    assert sids == ["RF"]
    assert ez is None
    assert ez_map == {"RF": 31950.0}

    # 650 mm podium roof (13.55m vs F4 12.90m) must stay separate as explicit_z_top_mm
    sids_p, ez_p, ez_map_p = _infer_target_storeys_and_elevs(["13.55m 梁结构平面图"], arch_storeys)
    assert sids_p == []
    assert ez_p == 13550.0
    assert ez_map_p == {}


# ---------------------------------------------------------------------------
# 5. align_by_point_centroids_translation (exact + noise rejection)
# ---------------------------------------------------------------------------
def test_align_by_point_centroids_translation_exact_and_rejects_noise():
    ref_pts = [(0.0, 0.0), (6000.0, 0.0), (12000.0, 0.0), (0.0, 5000.0), (6000.0, 5000.0), (12000.0, 5000.0)]
    tx_true, ty_true = -42500.0, 18700.0
    local_pts = [(gx - tx_true, gy - ty_true) for gx, gy in ref_pts] + [(99999.0, 12345.0)]
    view = {"view_id": "FND-1", "storey_name": "基础图", "discipline": "struct"}
    frame = align_by_point_centroids_translation(view, local_pts, ref_pts, tol_mm=15.0, min_inliers=4)
    assert frame is not None
    assert frame["det_r"] == 1.0
    assert frame["is_mirrored"] is False
    assert abs(frame["transform_2d"][0][2] - tx_true) < 1.0
    assert abs(frame["transform_2d"][1][2] - ty_true) < 1.0
    assert frame["shared_axis_max_err_mm"] < 1.0
    assert frame["p07_qc"]["passed"] is True

    # Random non-consensus noise must be rejected cleanly
    noise_pts = [(1100.0, 2200.0), (8400.0, 1300.0), (15900.0, 7700.0), (3200.0, 9100.0), (19500.0, 3800.0)]
    assert align_by_point_centroids_translation(view, noise_pts, ref_pts, tol_mm=15.0, min_inliers=4) is None


# ---------------------------------------------------------------------------
# 6. Bubble-anchored custom numeric-layer grid + stamp title fallback (005-style)
# ---------------------------------------------------------------------------
def test_bubble_anchored_custom_layer_grid_and_stamp_title_recovery():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    spec = _base_spec()
    _add_rect(msp, -6000.0, -6000.0, 24000.0, 18000.0, "图框")
    _add_grid(msp, 0.0, 0.0, line_ly="层702", bub_ly="层702")
    # Footings as unclosed 5-pt polylines on arbitrary numeric layer 层1505 with DJ-* labels
    for i, (fx, fy) in enumerate(((0.0, 0.0), (6000.0, 0.0), (0.0, 5000.0), (6000.0, 5000.0)), start=1):
        _add_rect(msp, fx - 1200.0, fy - 1200.0, fx + 1200.0, fy + 1200.0, "层1505", closed=False)
        msp.add_text(f"DJ-{i}", dxfattribs={"height": 300.0, "layer": "PUB_TEXT", "insert": (fx + 100.0, fy + 100.0)})
    # Title only inside title-stamp corner on layer 图框
    msp.add_text("图 名:", dxfattribs={"height": 300.0, "layer": "图框", "insert": (20500.0, -3500.0)})
    msp.add_text("基础平面布置图", dxfattribs={"height": 400.0, "layer": "图框", "insert": (20500.0, -4200.0)})

    arch_f1 = {
        "view_id": "F1",
        "storey_name": "首层",
        "discipline": "arch",
        "transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "global_x_axes_mm": {"1": 0.0, "2": 6000.0, "3": 12000.0},
        "global_y_axes_mm": {"A": 0.0, "B": 5000.0, "C": 10000.0},
    }
    arch_storeys = [
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
        {"storey_id": "F2", "storey_name": "二层", "elevation_mm": 4200.0},
    ]
    res = detect_and_align_struct_views(doc, arch_f1, arch_storeys, spec)
    assert len(res["foundation_plans"]) == 1
    fp = res["foundation_plans"][0]
    assert fp["is_found"] is True
    assert fp["frame"]["p07_qc"]["passed"] is True

    footings = _extract_footings_from_struct(doc, res, "F1", "首层", 0.0, 120.0)
    assert len(footings) == 4
    assert all(f["ifc_class"] == "IfcFooting" for f in footings)
    assert all(f["provenance"]["footing_channel"] == "label_anchored_layer" for f in footings)


# ---------------------------------------------------------------------------
# 7. Column base extension to foundation_top_z_mm without level_fallback_bottom
# ---------------------------------------------------------------------------
def test_extend_columns_z_extents_extends_struct_top_column_without_fallback_flag():
    cols_by_storey = {
        "F1": [
            {
                "element_id": "C-F1-001",
                "profile_mm": [[0.0, 0.0], [500.0, 0.0], [500.0, 500.0], [0.0, 500.0]],
                "z_bottom_mm": -300.0,  # struct_top_z_mm = -300, >150mm away from arch 0.0
                "z_top_mm": 4200.0,
                "provenance": {},
                "fallback_reasons": [],
            }
        ]
    }
    storey_elev_map = {
        "F1": {
            "storey_id": "F1",
            "storey_name": "首层",
            "elevation_mm": 0.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 4200.0,
            "struct_top_z_mm": -300.0,
        }
    }
    stats = extend_columns_z_extents(cols_by_storey, storey_elev_map, foundation_top_z_mm=-2100.0)
    assert stats["extended_bottom"] == 1
    assert cols_by_storey["F1"][0]["z_bottom_mm"] == -2100.0


def test_fix_r1_ground_beam_bottom_vs_top_and_stray_note_and_parapet_rf():
    from cad2bim.views.struct_splitter import _infer_target_storeys_and_elevs, _match_nearest_storey

    arch_storeys = [
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
        {"storey_id": "F2", "storey_name": "二层", "elevation_mm": 3900.0},
        {"storey_id": "RF", "storey_name": "屋顶层", "elevation_mm": 7800.0},
    ]
    # 1) 女儿墙梁柱结构平面图 -> RF
    sids_pp, _, _ = _infer_target_storeys_and_elevs(["女儿墙梁柱结构平面图", "女儿墙框柱"], arch_storeys, is_col_only=True)
    assert sids_pp == ["RF"]

    # 2) 基础梁底标高-2.450 不得误作梁顶标高
    sids_gb, ez_gb, _ = _infer_target_storeys_and_elevs(
        ["基础梁配筋图"], arch_storeys, frame_texts=["基础梁底标高-2.450m"], foundation_top_z_mm=-1850.0
    )
    assert ez_gb == -1850.0

    # 3) 上层标准层含“基础梁”杂注不得劫持楼层
    sids_f2, ez_f2, _ = _infer_target_storeys_and_elevs(
        ["二层梁配筋图", "注：下层基础梁见基础图"], arch_storeys, foundation_top_z_mm=-1850.0
    )
    assert sids_f2 == ["F2"] and ez_f2 is None

    # 4) +450mm 高于完成面不得强行匹配为结构降标高
    assert _match_nearest_storey(8250.0, arch_storeys, tol_mm=550.0, strict_unambiguous_above_mm=400.0) is None
    assert _match_nearest_storey(7350.0, arch_storeys, tol_mm=550.0, strict_unambiguous_above_mm=400.0) == "RF"


def test_fix_r1_channel5_rejects_single_enclosing_box_with_multiple_labels():
    doc = ezdxf.new("R2018")
    doc.units = ezdxf.units.MM
    msp = doc.modelspace()
    # 单个大框同时包住 DJ-1 与 DJ-2；另有一个不含标签的无关矩形 -> 仅 1 个多边形命中标签，不得确认整层！
    msp.add_lwpolyline([(0, 0), (12000, 0), (12000, 10000), (0, 10000), (0, 0)], dxfattribs={"layer": "CUSTOM_WRAP"})
    msp.add_lwpolyline([(20000, 0), (22000, 0), (22000, 2000), (20000, 2000), (20000, 0)], dxfattribs={"layer": "CUSTOM_WRAP"})
    msp.add_text("DJ-1", dxfattribs={"insert": (2500, 2500), "height": 250})
    msp.add_text("DJ-2", dxfattribs={"insert": (8000, 7000), "height": 250})
    struct_info = {
        "foundation_plans": [
            {
                "view_id": "ST-F",
                "bbox_mm": [-1000.0, -1000.0, 25000.0, 12000.0],
                "frame": {"transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
                "titles": ["基础平面布置图"],
            }
        ],
        "foundation_top_z_mm": -1850.0,
    }
    footings = _extract_footings_from_struct(doc, struct_info, "F1", "首层", 0.0, 120.0)
    assert len(footings) == 0


def test_fix_r1_extend_columns_handles_none_struct_top():
    cols_by_storey = {
        "F1": [
            {
                "element_id": "C-F1-001",
                "profile_mm": [[0.0, 0.0], [500.0, 0.0], [500.0, 500.0], [0.0, 500.0]],
                "z_bottom_mm": 0.0,
                "z_top_mm": 3900.0,
                "provenance": {},
                "fallback_reasons": [],
            }
        ]
    }
    storey_elev_map = {
        "F1": {
            "storey_id": "F1",
            "storey_name": "首层",
            "elevation_mm": 0.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 3900.0,
            "struct_top_z_mm": None,
        }
    }
    stats = extend_columns_z_extents(cols_by_storey, storey_elev_map, foundation_top_z_mm=-1800.0)
    assert stats["extended_bottom"] == 1
    assert cols_by_storey["F1"][0]["z_bottom_mm"] == -1800.0


# ---------------------------------------------------------------------------
# 8. Raft top elevation (50-150 mm B1 screed drop) & bottom + thickness -> top
# ---------------------------------------------------------------------------
def test_extract_foundation_top_info_b1_100mm_screed_drop_and_raft_thickness():
    doc = ezdxf.new("R2010")
    all_texts = [
        (0.0, 0.0, "3.1 本工程基础形式为筏板基础，基础设计等级甲级。", "S-NOTE"),
        (0.0, 1000.0, "未注明筏板面标高为-5.600m(绝对标高23.800)，未注明筏板板厚800mm", "S_PLAN_TEXT"),
    ]
    z_mm, is_raft = extract_foundation_top_info(doc, lowest_storey_z_mm=-5500.0, all_texts=all_texts)
    assert z_mm == -5600.0
    assert is_raft is True
    assert extract_raft_thickness_mm(doc, all_texts=all_texts) == 800.0

    # Standalone inline note (without separate general-note adoption sentence) also works
    solo_texts = [(0.0, 0.0, "未注明筏板面标高为-5.600m，未注明筏板板厚800mm", "S_PLAN_TEXT")]
    z_solo, is_raft_solo = extract_foundation_top_info(doc, lowest_storey_z_mm=-5500.0, all_texts=solo_texts)
    assert z_solo == -5600.0
    assert is_raft_solo is True
    assert extract_raft_thickness_mm(doc, all_texts=solo_texts) == 800.0


def test_extract_foundation_top_info_raft_bottom_plus_explicit_thickness():
    doc = ezdxf.new("R2010")
    all_texts = [
        (0.0, 0.0, "2.根据地质报告，本工程2#楼主楼采用筏板基础；", "0"),
        (0.0, 1000.0, "3、基础筏板底标高为-1.900。筏板厚度500mm,配筋为双层双向%%13214@200。", "HZ"),
    ]
    z_mm, is_raft = extract_foundation_top_info(doc, lowest_storey_z_mm=0.0, all_texts=all_texts)
    assert z_mm == -1400.0
    assert is_raft is True
    assert extract_raft_thickness_mm(doc, all_texts=all_texts) == 500.0


def test_extract_foundation_top_info_guardrails_non_raft_drop_and_missing_thickness():
    doc = ezdxf.new("R2010")

    # Guardrail 1: Non-raft F1 -0.050 structural drop MUST NOT trigger a bogus raft or foundation Z
    non_raft_drop_texts = [
        (0.0, 0.0, "未注明板面标高为-0.050m", "S_TEXT"),
        (1000.0, 0.0, "-0.050", "S_TEXT"),
        (2000.0, 0.0, "-0.050", "S_TEXT"),
        (3000.0, 0.0, "-0.050", "S_TEXT"),
        (4000.0, 0.0, "-0.050", "S_TEXT"),
        (5000.0, 0.0, "-0.050", "S_TEXT"),
    ]
    z_drop, is_raft_drop = extract_foundation_top_info(doc, lowest_storey_z_mm=0.0, all_texts=non_raft_drop_texts)
    assert z_drop is None
    assert is_raft_drop is False

    # Guardrail 2: Raft bottom elevation WITHOUT explicit thickness MUST NOT fabricate top Z via 600 mm default
    no_thk_texts = [
        (0.0, 0.0, "本工程采用筏板基础。", "0"),
        (0.0, 1000.0, "3、基础筏板底标高为-1.900。", "HZ"),
    ]
    z_no_thk, is_raft_no_thk = extract_foundation_top_info(doc, lowest_storey_z_mm=0.0, all_texts=no_thk_texts)
    assert z_no_thk is None
    assert is_raft_no_thk is False

    # Guardrail 3: Book title and negated raft clauses MUST NOT produce a bogus raft
    neg_texts = [
        (0.0, 0.0, "本工程不采用筏板基础，筏板面标高为-0.100不适用。", "S-NOTE"),
        (0.0, 1000.0, "参见《独立基础、筏板基础》22G101-3。", "S-NOTE"),
        (0.0, 2000.0, "图中未注明基顶标高为：-0.600。", "S-NOTE"),
    ]
    z_neg, is_raft_neg = extract_foundation_top_info(doc, lowest_storey_z_mm=0.0, all_texts=neg_texts)
    assert z_neg == -600.0
    assert is_raft_neg is False


def test_build_approx_slabs_emits_baseslab_for_b1_100mm_and_coincident_raft():
    walls_b1 = [
        {
            "element_id": "W-B1-001",
            "category": "wall",
            "ifc_class": "IfcWall",
            "storey_id": "B1",
            "storey_name": "负一层",
            "profile_mm": [[0.0, 0.0], [10000.0, 0.0], [10000.0, 200.0], [0.0, 200.0]],
            "z_bottom_mm": -5500.0,
            "z_top_mm": 0.0,
            "provenance": {"file": "architecture.dxf", "handles": ["W1"]},
        },
        {
            "element_id": "W-B1-002",
            "category": "wall",
            "ifc_class": "IfcWall",
            "storey_id": "B1",
            "storey_name": "负一层",
            "profile_mm": [[9800.0, 0.0], [10000.0, 0.0], [10000.0, 8000.0], [9800.0, 8000.0]],
            "z_bottom_mm": -5500.0,
            "z_top_mm": 0.0,
            "provenance": {"file": "architecture.dxf", "handles": ["W2"]},
        },
        {
            "element_id": "W-B1-003",
            "category": "wall",
            "ifc_class": "IfcWall",
            "storey_id": "B1",
            "storey_name": "负一层",
            "profile_mm": [[0.0, 7800.0], [10000.0, 7800.0], [10000.0, 8000.0], [0.0, 8000.0]],
            "z_bottom_mm": -5500.0,
            "z_top_mm": 0.0,
            "provenance": {"file": "architecture.dxf", "handles": ["W3"]},
        },
        {
            "element_id": "W-B1-004",
            "category": "wall",
            "ifc_class": "IfcWall",
            "storey_id": "B1",
            "storey_name": "负一层",
            "profile_mm": [[0.0, 0.0], [200.0, 0.0], [200.0, 8000.0], [0.0, 8000.0]],
            "z_bottom_mm": -5500.0,
            "z_top_mm": 0.0,
            "provenance": {"file": "architecture.dxf", "handles": ["W4"]},
        },
    ]
    elev_map_100 = {
        "B1": {
            "storey_id": "B1",
            "storey_name": "负一层",
            "z_bottom_mm": -5500.0,
            "z_top_mm": 0.0,
            "struct_top_z_mm": -5500.0,
            "struct_level_fallback": True,
        }
    }
    slabs_100 = build_approx_slabs_from_walls(
        {"B1": walls_b1},
        elev_map_100,
        slab_thickness_mm=120.0,
        struct_info={
            "is_raft_foundation": True,
            "foundation_top_z_mm": -5600.0,
            "raft_thickness_mm": 800.0,
        },
        allow_auto_pad_footing=False,
    )
    rafts_100 = [s for s in slabs_100 if s.get("predefined_type") == "BASESLAB"]
    assert len(rafts_100) == 1
    assert rafts_100[0]["z_top_mm"] == -5600.0
    assert rafts_100[0]["z_bottom_mm"] == -6400.0
    assert rafts_100[0]["provenance"]["handles"]

    # When struct_top_z_mm coincides with raft top (-5600), BASESLAB must NOT be dropped by FLOOR dedupe
    elev_map_coinc = {
        "B1": {
            "storey_id": "B1",
            "storey_name": "负一层",
            "z_bottom_mm": -5500.0,
            "z_top_mm": 0.0,
            "struct_top_z_mm": -5600.0,
            "struct_level_fallback": False,
        }
    }
    slabs_coinc = build_approx_slabs_from_walls(
        {"B1": walls_b1},
        elev_map_coinc,
        slab_thickness_mm=120.0,
        struct_info={
            "is_raft_foundation": True,
            "foundation_top_z_mm": -5600.0,
            "raft_thickness_mm": 800.0,
        },
        allow_auto_pad_footing=False,
    )
    rafts_coinc = [s for s in slabs_coinc if s.get("predefined_type") == "BASESLAB"]
    assert len(rafts_coinc) == 1
    assert rafts_coinc[0]["z_top_mm"] == -5600.0
    assert rafts_coinc[0]["z_bottom_mm"] == -6400.0

