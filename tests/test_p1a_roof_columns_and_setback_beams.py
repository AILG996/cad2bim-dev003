# -*- coding: utf-8 -*-
"""
P1 Fixer A 单元测试：
1. 排除女儿墙梁柱/空调基座支撑柱专用图（防屋顶冒出假大柱），同时保留含女儿墙构造柱说明的主结构平面图与基础图；
2. 清除图签 `图 名 ...` 污染（含 `is_col_only=True`），并支持多翼/部分覆盖柱图无损合并去重与混合 2:1 放大柱图识别；
3. 柱图轴线柱顶标高附注覆盖（剥离条款编号 `4.`、支持列表与区间、仅按 `200 < delta <= 6000 mm` 向上延伸并合并同位冗余短柱）；
4. 梁图轴线区间梁顶标高覆盖（支持 CAD 拆碎文字拼接、±300 mm 轴距容差、记录 provenance）与共框/独立小屋面高标高子图发现（残差 >10 mm 严格 fail-closed）。
"""

from __future__ import annotations

import ezdxf
import pytest

from cad2bim.elements.beam_detector import detect_beams_from_struct
from cad2bim.elements.column_detector import (
    apply_axis_column_top_overrides,
    detect_columns_from_struct,
)
from cad2bim.views.struct_splitter import (
    _infer_column_storey_range_and_z,
    _infer_target_storeys_and_elevs,
    _is_parapet_or_pedestal_only_plan,
    detect_and_align_struct_views,
    extract_axis_column_top_overrides,
    extract_zone_beam_elev_overrides,
)


def _add_grid_frame(
    msp,
    x0: float,
    y0: float,
    w: float,
    h: float,
    x_axes: dict[str, float],
    y_axes: dict[str, float],
    *,
    frame_layer: str = "TK",
    add_border: bool = True,
) -> None:
    if add_border:
        msp.add_lwpolyline(
            [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)],
            close=True,
            dxfattribs={"layer": frame_layer},
        )
    ymin = min(y_axes.values())
    ymax = max(y_axes.values())
    xmin = min(x_axes.values())
    xmax = max(x_axes.values())
    for lbl, gx in x_axes.items():
        x = x0 + gx
        msp.add_line((x, y0 + ymin - 1500), (x, y0 + ymax + 1500), dxfattribs={"layer": "AXIS"})
        msp.add_circle((x, y0 + ymin - 2300), radius=400, dxfattribs={"layer": "AXIS"})
        msp.add_text(lbl, height=400, dxfattribs={"layer": "AXIS", "insert": (x, y0 + ymin - 2300)})
    for lbl, gy in y_axes.items():
        y = y0 + gy
        msp.add_line((x0 + xmin - 1500, y), (x0 + xmax + 1500, y), dxfattribs={"layer": "AXIS"})
        msp.add_circle((x0 + xmin - 2300, y), radius=400, dxfattribs={"layer": "AXIS"})
        msp.add_text(lbl, height=400, dxfattribs={"layer": "AXIS", "insert": (x0 + xmin - 2300, y)})


def _add_rect_col(msp, cx: float, cy: float, w: float, h: float, layer: str = "S_COL") -> None:
    hw, hh = 0.5 * w, 0.5 * h
    msp.add_lwpolyline(
        [(cx - hw, cy - hh), (cx + hw, cy - hh), (cx + hw, cy + hh), (cx - hw, cy + hh)],
        close=True,
        dxfattribs={"layer": layer},
    )


def _add_rect_col_lines(msp, cx: float, cy: float, w: float, h: float, layer: str = "砼柱") -> None:
    hw, hh = 0.5 * w, 0.5 * h
    pts = [(cx - hw, cy - hh), (cx + hw, cy - hh), (cx + hw, cy + hh), (cx - hw, cy + hh)]
    for a, b in zip(pts, pts[1:] + pts[:1]):
        msp.add_line(a, b, dxfattribs={"layer": layer})


def _add_double_line_beam(
    msp,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    width: float = 300.0,
    layer: str = "BEAM",
) -> None:
    hw = 0.5 * width
    if abs(y1 - y0) <= abs(x1 - x0):
        msp.add_line((x0, y0 - hw), (x1, y0 - hw), dxfattribs={"layer": layer})
        msp.add_line((x0, y0 + hw), (x1, y0 + hw), dxfattribs={"layer": layer})
    else:
        msp.add_line((x0 - hw, y0), (x0 - hw, y1), dxfattribs={"layer": layer})
        msp.add_line((x0 + hw, y0), (x0 + hw, y1), dxfattribs={"layer": layer})


def _base_spec_and_f1(gx: dict[str, float], gy: dict[str, float], ox: float = 5000.0, oy: float = 8000.0):
    x_keys = sorted(gx.keys(), key=lambda k: gx[k])
    y_keys = sorted(gy.keys(), key=lambda k: gy[k])
    spec = {
        "origin_axes": [x_keys[0], y_keys[0]],
        "origin_dxf_mm": [ox, oy],
        "pos_x_axes": [x_keys[0], x_keys[-1]],
        "pos_y_axes": [y_keys[0], y_keys[-1]],
        "unit": "mm",
        "elevations_mm": [],
        "axis_spacings": [],
    }
    f1_frame = {
        "global_x_axes_mm": dict(gx),
        "global_y_axes_mm": dict(gy),
        "origin_dxf_mm": [ox, oy],
        "transform_2d": [[1.0, 0.0, -ox], [0.0, 1.0, -oy], [0.0, 0.0, 1.0]],
    }
    return spec, f1_frame


# ===========================================================================
# Fix 1: Exclude parapet-column / equipment-pedestal plans
# ===========================================================================


def test_parapet_pedestal_plan_excluded_but_main_roof_and_foundation_kept():
    assert _is_parapet_or_pedestal_only_plan(
        ["女儿墙梁柱结构平面图", "女儿墙框柱", "预留空调机组基座支撑柱"],
        "女儿墙梁柱结构平面图",
    ) is True
    assert _is_parapet_or_pedestal_only_plan(
        ["女儿墙框柱", "预留空调机组基座支撑柱"],
        "女儿墙框柱",
    ) is True
    assert _is_parapet_or_pedestal_only_plan(
        ["屋面构架柱平面图"],
        "屋面构架柱平面图",
    ) is True
    # 含主楼层/屋面结构平面图主标题且附带女儿墙构造柱说明的图纸，绝不可误排
    assert _is_parapet_or_pedestal_only_plan(
        ["标高18.600结构平面图", "屋面女儿墙构造柱(GZ5),间距不大于2000"],
        "标高18.600结构平面图",
    ) is False
    assert _is_parapet_or_pedestal_only_plan(
        ["屋面层柱配筋平面图", "女儿墙构造柱"],
        "屋面层柱配筋平面图",
    ) is False
    assert _is_parapet_or_pedestal_only_plan(
        ["基础平面布置图"],
        "基础平面布置图",
    ) is False

    # End-to-end synthetic DXF: 3 sheets (parapet-col-beam, real roof beam, main roof w/ parapet note)
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    gx = {"1": 0.0, "2": 8000.0, "3": 16000.0}
    gy = {"A": 0.0, "B": 6000.0, "C": 12000.0}
    x_loc = {k: v + 5000.0 for k, v in gx.items()}
    y_loc = {k: v + 8000.0 for k, v in gy.items()}

    # Sheet 1 (x=0): 女儿墙梁柱结构平面图 (must be excluded from column_plans & beam_plans)
    _add_grid_frame(msp, 0.0, 0.0, 30000.0, 26000.0, x_loc, y_loc)
    msp.add_text("女儿墙梁柱结构平面图", height=600, dxfattribs={"layer": "TEXT", "insert": (10000, 2000)})
    msp.add_text("女儿墙框柱", height=300, dxfattribs={"layer": "TEXT", "insert": (8000, 12000)})
    msp.add_text("预留空调机组基座支撑柱", height=300, dxfattribs={"layer": "TEXT", "insert": (14000, 12000)})
    for lx in x_loc.values():
        for ly in y_loc.values():
            _add_rect_col(msp, lx, ly, 600, 600)
    for ly in y_loc.values():
        _add_double_line_beam(msp, 5000, ly, 21000, ly, 300)

    # Sheet 2 (x=40000): real roof beam plan 31.95m 梁结构平面图 (must be kept)
    _add_grid_frame(msp, 40000.0, 0.0, 30000.0, 26000.0, x_loc, y_loc)
    msp.add_text("31.95m 梁结构平面图", height=600, dxfattribs={"layer": "TEXT", "insert": (50000, 2000)})
    for ly in y_loc.values():
        _add_double_line_beam(msp, 45000, ly, 61000, ly, 300)
    msp.add_text("WKL1(2) 300x600", height=250, dxfattribs={"layer": "BEAM_TEXT", "insert": (49000, 8400)})
    msp.add_text("WKL2(2) 300x600", height=250, dxfattribs={"layer": "BEAM_TEXT", "insert": (49000, 14400)})

    # Sheet 3 (x=80000): main roof plan with parapet note (must be kept)
    _add_grid_frame(msp, 80000.0, 0.0, 30000.0, 26000.0, x_loc, y_loc)
    msp.add_text("标高32.400结构平面图", height=600, dxfattribs={"layer": "TEXT", "insert": (90000, 2000)})
    msp.add_text("屋面女儿墙构造柱(GZ5)", height=250, dxfattribs={"layer": "TEXT", "insert": (90000, 3500)})
    for lx in x_loc.values():
        for ly in y_loc.values():
            _add_rect_col(msp, 80000 + lx, ly, 600, 600)
    for ly in y_loc.values():
        _add_double_line_beam(msp, 85000, ly, 101000, ly, 300)
    for lx in x_loc.values():
        _add_double_line_beam(msp, 80000 + lx, 8000, 80000 + lx, 20000, 300)
    msp.add_text("WKL3(2) 300x600", height=250, dxfattribs={"layer": "BEAM_TEXT", "insert": (89000, 8400)})
    msp.add_text("WKL4(2) 300x600", height=250, dxfattribs={"layer": "BEAM_TEXT", "insert": (89000, 14400)})

    spec, f1_frame = _base_spec_and_f1(gx, gy)
    arch_storeys = [
        {"storey_id": "M1", "storey_name": "机房层", "elevation_mm": 28500.0},
        {"storey_id": "RF", "storey_name": "屋顶层", "elevation_mm": 32400.0},
    ]
    st = detect_and_align_struct_views(doc, f1_frame, arch_storeys, spec)
    col_titles = [" ".join(p["titles"]) for p in st["column_plans"]]
    beam_titles = [" ".join(p["titles"]) for p in st["beam_plans"]]
    assert not any("女儿墙梁柱" in t for t in col_titles)
    assert not any("女儿墙梁柱" in t for t in beam_titles)
    assert any("31.95m" in t for t in beam_titles)
    assert any("标高32.400结构平面图" in t for t in beam_titles)


# ===========================================================================
# Fix 2: Title-block `图 名` stripping & multi-wing / partial column merging
# ===========================================================================


def test_col_only_strips_title_block_contamination_before_range_inference():
    arch_storeys = [
        {"storey_id": "F6", "storey_name": "六层", "elevation_mm": 20700.0},
        {"storey_id": "F7", "storey_name": "七层", "elevation_mm": 24600.0},
        {"storey_id": "M1", "storey_name": "机房层", "elevation_mm": 28500.0},
        {"storey_id": "RF", "storey_name": "屋顶层", "elevation_mm": 32400.0},
    ]
    # 图签污染行排在第一条时，is_col_only=True 也必须跳过它而采纳真实主标题 28.45~31.95m -> M1
    titles = [
        "图 名 20.65~28.45m 柱结构平面图",
        "28.45~31.95m 柱结构平面图",
        "柱结构平面图",
    ]
    sids_direct, _ = _infer_column_storey_range_and_z(titles, arch_storeys)
    assert sids_direct == ["M1"]

    sids_all, ez_all, _ = _infer_target_storeys_and_elevs(titles, arch_storeys, is_col_only=True)
    assert sids_all == ["M1"]
    assert ez_all is None


def test_multi_wing_and_mixed_2to1_dedicated_column_plan_merging():
    """
    模拟多翼首层：
    - 翼 A 专用柱图（1:1 正常柱 6 根，X=0..16000, Y=0..6000）；
    - 翼 B 专用柱图（混合 2:1 放大：4 根 1700x1700 超面积 + 4 根 850x850，总计 8 根，位于 X=0..24000, Y=20000..26000）；
    - 翼 B 1:1 系梁图（全部 8 根真实 1:1 850x850 柱）。
    期望：两翼全部 6 + 8 = 14 根真实 1:1 柱全部合并保留，不漏柱、不误丢任一翼！
    """
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # Plan 1 (Wing A dedicated col plan, 1:1, 6 cols at y=0, 6000)
    for x in (0.0, 8000.0, 16000.0):
        for y in (0.0, 6000.0):
            _add_rect_col(msp, x, y, 700.0, 700.0)

    # Plan 2 (Wing B dedicated col plan, mixed 2:1 at offset x=50000: 4x 1700x1700 + 4x 850x850)
    wing_b_coords = [(x, y) for x in (0.0, 8000.0, 16000.0, 24000.0) for y in (20000.0, 26000.0)]
    for idx, (x, y) in enumerate(wing_b_coords):
        sz = 1700.0 if idx < 4 else 850.0
        _add_rect_col(msp, 50000.0 + x, y, sz, sz)

    # Plan 3 (Wing B tie-beam plan, true 1:1 at offset x=100000: all 8 cols 850x850)
    for x, y in wing_b_coords:
        _add_rect_col(msp, 100000.0 + x, y, 850.0, 850.0)

    struct_info = {
        "column_plans": [
            {
                "view_id": "ST-WING-A",
                "bbox_mm": [-2000.0, -2000.0, 20000.0, 10000.0],
                "frame": {"transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
                "titles": ["基础顶~5.05m 柱结构平面图"],
                "target_storey_ids": ["F1"],
                "is_dedicated_col_plan": True,
                "explicit_z_top_mm": None,
            },
            {
                "view_id": "ST-WING-B-2TO1",
                "bbox_mm": [48000.0, 18000.0, 78000.0, 30000.0],
                "frame": {"transform_2d": [[1.0, 0.0, -50000.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
                "titles": ["基础顶~5.05m 柱结构平面图"],
                "target_storey_ids": ["F1"],
                "is_dedicated_col_plan": True,
                "explicit_z_top_mm": None,
            },
            {
                "view_id": "ST-WING-B-TIE",
                "bbox_mm": [98000.0, 18000.0, 128000.0, 30000.0],
                "frame": {"transform_2d": [[1.0, 0.0, -100000.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
                "titles": ["-0.05m 系梁结构平面图"],
                "target_storey_ids": ["F1"],
                "is_dedicated_col_plan": False,
                "explicit_z_top_mm": None,
            },
        ]
    }
    elev_map = {
        "F1": {"storey_id": "F1", "storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 5100.0},
    }
    cols = detect_columns_from_struct(doc, struct_info, elev_map, {}, fill_gaps=False)
    f1_cols = cols.get("F1", [])
    assert len(f1_cols) == 14
    # 验证翼 A 全部 6 根与翼 B 全部 8 根均存在且无放大柱污染
    wing_a_cols = [c for c in f1_cols if c["provenance"]["view_id"] == "ST-WING-A"]
    wing_b_cols = [c for c in f1_cols if c["provenance"]["view_id"] == "ST-WING-B-TIE"]
    assert len(wing_a_cols) == 6
    assert len(wing_b_cols) == 8


# ===========================================================================
# Fix 3: Generic axis-specific column-top elevation override
# ===========================================================================


def test_parse_axis_col_top_override_strips_clause_number_and_supports_ranges():
    ovs = extract_axis_column_top_overrides(
        [
            ("4.3、4、5、6、7轴线柱顶标高为20.400。", 1000.0, 1000.0),
            ("3.柱纵筋连接采用焊接。", 1000.0, 500.0),
        ]
    )
    assert len(ovs) == 1
    assert ovs[0]["axes"] == ["3", "4", "5", "6", "7"]
    assert ovs[0]["z_top_mm"] == pytest.approx(20400.0)

    # 无条款号前缀时不得误吞第一个轴号 '3'
    ovs_no_clause = extract_axis_column_top_overrides(
        [("3、4、5轴柱顶标高:20.400m", 0.0, 0.0)]
    )
    assert len(ovs_no_clause) == 1
    assert ovs_no_clause[0]["axes"] == ["3", "4", "5"]

    # 区间表达与字母轴
    ovs_rng = extract_axis_column_top_overrides(
        [("2.B~D轴线柱顶标高为16.800m。", 0.0, 0.0)]
    )
    assert len(ovs_rng) == 1
    assert ovs_rng[0]["axis_ranges"] == [["B", "D"]]
    assert ovs_rng[0]["z_top_mm"] == pytest.approx(16800.0)


def test_apply_axis_col_top_overrides_extends_named_axes_and_guardrails():
    def _mk_col(eid: str, cx: float, cy: float, zb: float, zt: float, vid: str = "ST-14") -> dict:
        return {
            "element_id": eid,
            "category": "column",
            "storey_id": "F5",
            "storey_name": "五层",
            "profile_mm": [[cx - 250, cy - 250], [cx + 250, cy - 250], [cx + 250, cy + 250], [cx - 250, cy + 250]],
            "z_bottom_mm": zb,
            "z_top_mm": zt,
            "provenance": {"file": "structure.dxf", "view_id": vid, "handles": [f"H-{eid}"]},
        }

    cols_by_storey = {
        "F5": [
            _mk_col("C1", 0.0, 0.0, 15000.0, 18600.0),        # Axis 1 -> stays 18600
            _mk_col("C3", 9000.0, 0.0, 15000.0, 18600.0),     # Axis 3 -> extends to 20400
            _mk_col("C4", 18350.0, 0.0, 15000.0, 18600.0),    # 350mm from Axis 4 (<=600) -> extends to 20400
            _mk_col("C4_FAR", 19000.0, 0.0, 15000.0, 18600.0),  # 1000mm from Axis 4 (>600) -> stays 18600
            # Same-storey redundant upper stub on Axis 3 (18600..20400) -> subsumed when C3 extends!
            _mk_col("C3_STUB", 9000.0, 0.0, 18600.0, 20400.0, vid="ST-04"),
        ]
    }
    plans = [
        {
            "view_id": "ST-10",
            "target_storey_ids": ["F5"],
            "frame": {
                "global_x_axes_mm": {"1": 0.0, "3": 9000.0, "4": 18000.0, "9": 54000.0},
                "global_y_axes_mm": {"A": 0.0, "D": 19000.0},
            },
            "axis_col_top_overrides": [
                {"axes": ["3", "4"], "axis_ranges": [], "z_top_mm": 20400.0, "raw_text": "3、4轴线柱顶标高为20.400"},
                # Guardrail: delta > 6000 mm (26000 - 18600 = 7400) must be ignored!
                {"axes": ["1"], "axis_ranges": [], "z_top_mm": 26000.0, "raw_text": "1轴线柱顶标高为26.000"},
            ],
        }
    ]
    elev_map = {"F5": {"storey_id": "F5", "storey_name": "五层", "z_bottom_mm": 15000.0, "z_top_mm": 18600.0}}
    n_ext = apply_axis_column_top_overrides(cols_by_storey, plans, elev_map)
    assert n_ext == 2
    by_id = {c["element_id"]: c for c in cols_by_storey["F5"]}
    assert by_id["C1"]["z_top_mm"] == 18600.0
    assert by_id["C4_FAR"]["z_top_mm"] == 18600.0
    assert by_id["C3"]["z_top_mm"] == 20400.0
    assert by_id["C3"]["provenance"]["axis_note_z_top_mm"] == 20400.0
    assert "H-C3_STUB" in by_id["C3"]["provenance"]["handles"]
    assert "C3_STUB" not in by_id
    assert by_id["C4"]["z_top_mm"] == 20400.0
    assert by_id["C4"]["provenance"]["axis_note_z_top_mm"] == 20400.0


# ===========================================================================
# Fix 4a: Generic axis-zone beam elevation override
# ===========================================================================


def test_zone_beam_elev_override_parses_split_texts_and_shifts_only_zone_beams():
    # CAD 拆成多个同基线 TEXT 实体（模拟 004 ST-12 真实形态）
    ovs = extract_zone_beam_elev_overrides(
        [
            ("E", 1000.0, 100.0),
            ("~", 1120.0, 27.0),
            ("G", 1870.0, 100.0),
            ("轴范围的梁顶标高为", 1990.0, 27.0),
            ("9.55m", 5150.0, 27.0),
        ]
    )
    assert len(ovs) == 1
    assert ovs[0]["axis_start"] == "E"
    assert ovs[0]["axis_end"] == "G"
    assert ovs[0]["z_top_mm"] == pytest.approx(9550.0)

    # Full detect_beams_from_struct test: E~G beams shift to 9550, G~H / H~J beams stay at 13550
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # Beam 1 on axis E (y=21000) -> inside E~G -> 9550
    _add_double_line_beam(msp, 0.0, 21000.0, 9000.0, 21000.0, 300.0)
    msp.add_text("WKL1(1) 300x700", height=250, dxfattribs={"layer": "BEAM_TEXT", "insert": (4500.0, 21350.0)})
    # Beam 2 spanning E..G at x=0 (y=21000..38500, cy=29750) -> inside E~G -> 9550
    _add_double_line_beam(msp, 0.0, 21000.0, 0.0, 38500.0, 300.0)
    msp.add_text("WKL2(1) 300x600", height=250, dxfattribs={"layer": "BEAM_TEXT", "insert": (400.0, 29750.0)})
    # Beam 3 on axis H (y=46100) -> outside E~G -> stays 13550
    _add_double_line_beam(msp, 0.0, 46100.0, 9000.0, 46100.0, 300.0)
    msp.add_text("WKL3(1) 300x650", height=250, dxfattribs={"layer": "BEAM_TEXT", "insert": (4500.0, 46450.0)})

    struct_info = {
        "beam_plans": [
            {
                "view_id": "ST-12",
                "bbox_mm": [-2000.0, 18000.0, 12000.0, 50000.0],
                "frame": {
                    "transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    "global_x_axes_mm": {"1": 0.0, "2": 9000.0},
                    "global_y_axes_mm": {"E": 21000.0, "F": 29400.0, "G": 38500.0, "H": 46100.0},
                },
                "titles": ["13.55m 梁结构平面图", "E ~ G 轴范围的梁顶标高为 9.55m"],
                "target_storey_ids": [],
                "explicit_z_top_mm": 13550.0,
                "explicit_z_by_storey": {},
                "beam_label_count": 3,
                "zone_beam_elev_overrides": ovs,
            }
        ],
        "beam_struct_drop_mm": 0.0,
    }
    elev_map = {
        "F4": {"storey_id": "F4", "storey_name": "四层", "z_bottom_mm": 12900.0, "z_top_mm": 16800.0},
    }
    beams = detect_beams_from_struct(doc, struct_info, elev_map)
    assert len(beams) == 3
    eg_beams = [b for b in beams if b["z_top_mm"] == pytest.approx(9550.0)]
    hi_beams = [b for b in beams if b["z_top_mm"] == pytest.approx(13550.0)]
    assert len(eg_beams) == 2
    assert len(hi_beams) == 1
    for b in eg_beams:
        assert b["z_bottom_mm"] == pytest.approx(9550.0 - b["height_mm"])
        assert b["provenance"]["zone_beam_elev_override_mm"] == pytest.approx(9550.0)
    assert "zone_beam_elev_override_mm" not in hi_beams[0]["provenance"]
    assert hi_beams[0]["z_bottom_mm"] == pytest.approx(13550.0 - 650.0)


# ===========================================================================
# Fix 4b: Co-framed & standalone upper-roof sub-plan discovery (fail-closed)
# ===========================================================================


def test_coframed_upper_roof_beam_and_column_subplans_discovered_and_parent_trimmed():
    """
    模拟 002 形态：
    - 大屋面梁图与小屋面层结构梁配筋图 (H=24.650) 共框，小屋面位于主轴网右侧无独立轴号气泡，
      但含 4 根柱轮廓（散 LINE 组成）与双线梁；
    - 顶层竖向构件布置图与小屋面竖向构件平面布置图（大屋面板面~小屋面板面）共框；
    期望：
    - 发现小屋面梁图（explicit_z_top_mm=24650.0, residual<=10mm）与小屋面柱图（explicit_z_top_mm=24650.0）；
    - 父级大屋面图记录 excluded_sub_bboxes_mm，不再把偏移的小屋面梁/柱错放到大屋面外侧。
    """
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # 非均匀柱网（防止平移对称歧义），模拟真实建筑 4.4m / 7.0m × 3.2m / 6.0m 柱距
    gx = {"1": 0.0, "2": 4400.0, "3": 11400.0}
    gy = {"A": 0.0, "B": 3200.0, "C": 9200.0}
    x_loc = {k: v + 5000.0 for k, v in gx.items()}
    y_loc = {k: v + 8000.0 for k, v in gy.items()}
    spec, f1_frame = _base_spec_and_f1(gx, gy)
    arch_storeys = [
        {"storey_id": "F5", "storey_name": "五层", "elevation_mm": 16500.0},
        {"storey_id": "RF", "storey_name": "屋顶层", "elevation_mm": 21850.0},
    ]

    # Sheet 1 (x=0, y=0): 屋面层结构梁配筋图 (H=21.850) + co-framed 小屋面层结构梁配筋图 (H=24.650) on right
    _add_grid_frame(msp, 0.0, 0.0, 42000.0, 26000.0, x_loc, y_loc)
    msp.add_text("屋面层结构梁配筋图", height=600, dxfattribs={"layer": "NUM", "insert": (8000, 2500)})
    msp.add_text("除注明外，梁顶基准标高为H=21.850", height=400, dxfattribs={"layer": "NUM", "insert": (14000, 2000)})
    # Main grid columns (3x3 = 9 cols) and beams
    for lx in x_loc.values():
        for ly in y_loc.values():
            _add_rect_col_lines(msp, lx, ly, 500.0, 500.0, layer="砼柱")
    for ly in y_loc.values():
        _add_double_line_beam(msp, 5000, ly, 16400, ly, 300, layer="砼梁")
    msp.add_text("WKL1(2) 300x600", height=250, dxfattribs={"layer": "BEAM_TEXT", "insert": (8000, 8400)})
    msp.add_text("WKL2(2) 300x600", height=250, dxfattribs={"layer": "BEAM_TEXT", "insert": (8000, 11600)})

    # Co-framed 小屋面 inset on the right (shifted by dx=+18000, dy=+2000 from unique 7000x3200 bay 2..3 / A..B!)
    dx_in, dy_in = 18000.0, 2000.0
    sub_cols = [(9400.0 + dx_in, 8000.0 + dy_in), (16400.0 + dx_in, 8000.0 + dy_in),
                (9400.0 + dx_in, 11200.0 + dy_in), (16400.0 + dx_in, 11200.0 + dy_in)]
    for cx, cy in sub_cols:
        _add_rect_col_lines(msp, cx, cy, 500.0, 500.0, layer="砼柱")
    _add_double_line_beam(msp, sub_cols[0][0], sub_cols[0][1], sub_cols[1][0], sub_cols[1][1], 250, layer="砼梁")
    _add_double_line_beam(msp, sub_cols[2][0], sub_cols[2][1], sub_cols[3][0], sub_cols[3][1], 250, layer="砼梁")
    msp.add_text("WKL9(1) 250x700", height=250, dxfattribs={"layer": "BEAM_TEXT", "insert": (30500, 10400)})
    msp.add_text("小屋面层结构梁配筋图", height=500, dxfattribs={"layer": "NUM", "insert": (27500, 6800)})
    msp.add_text("除注明外，梁顶基准标高为H=24.650", height=350, dxfattribs={"layer": "NUM", "insert": (31500, 6300)})

    # Sheet 2 (x=0, y=-35000): 竖向构件平面布置图5 + co-framed 小屋面竖向构件平面布置图 on right
    _add_grid_frame(msp, 0.0, -35000.0, 42000.0, 26000.0, x_loc, y_loc)
    msp.add_text("竖向构件平面布置图5", height=600, dxfattribs={"layer": "NUM", "insert": (8000, -32500)})
    msp.add_text("除注明外，标高范围：16.450~大屋面板面", height=400, dxfattribs={"layer": "NUM", "insert": (14000, -33000)})
    for lx in x_loc.values():
        for ly in y_loc.values():
            _add_rect_col(msp, lx, -35000.0 + ly, 500.0, 500.0, layer="砼柱")
    for cx, cy in sub_cols:
        _add_rect_col(msp, cx, -35000.0 + cy, 500.0, 500.0, layer="砼柱")
    msp.add_text("小屋面竖向构件平面布置图", height=500, dxfattribs={"layer": "NUM", "insert": (27500, -28200)})
    msp.add_text("除注明外，标高范围：大屋面板面~小屋面板面", height=350, dxfattribs={"layer": "NUM", "insert": (31500, -28700)})

    st = detect_and_align_struct_views(doc, f1_frame, arch_storeys, spec)
    ur_beams = [p for p in st["beam_plans"] if p.get("explicit_z_top_mm") == pytest.approx(24650.0)]
    ur_cols = [p for p in st["column_plans"] if p.get("explicit_z_top_mm") == pytest.approx(24650.0) and p.get("is_dedicated_col_plan")]
    assert len(ur_beams) == 1
    assert ur_beams[0]["frame"]["shared_axis_max_err_mm"] <= 10.0
    assert len(ur_cols) == 1
    assert ur_cols[0]["frame"]["shared_axis_max_err_mm"] <= 10.0

    # Verify beams & columns extract cleanly at global X=4400..11400, Y=0..3200 and Z=24650 (and NOT displaced at X=22400!)
    elev_map = {
        "F5": {"storey_id": "F5", "storey_name": "五层", "z_bottom_mm": 16500.0, "z_top_mm": 21850.0},
        "RF": {"storey_id": "RF", "storey_name": "屋顶层", "z_bottom_mm": 21850.0, "z_top_mm": 23350.0},
    }
    beams = detect_beams_from_struct(doc, st, elev_map)
    high_beams = [b for b in beams if b["z_top_mm"] == pytest.approx(24650.0)]
    main_beams = [b for b in beams if b["z_top_mm"] == pytest.approx(21850.0)]
    assert len(high_beams) == 2
    assert all(4000.0 <= b["centerline_mm"][0][0] <= 12000.0 for b in high_beams)
    assert all(b["centerline_mm"][1][0] <= 12500.0 for b in main_beams)  # parent no longer leaks displaced inset beams!

    cols = detect_columns_from_struct(doc, st, elev_map, {}, fill_gaps=False)
    ur_col_elems = [c for c in cols.get("F5", []) if c["z_top_mm"] == pytest.approx(24650.0)]
    assert len(ur_col_elems) == 4
    assert all(c["z_bottom_mm"] == pytest.approx(21850.0) for c in ur_col_elems)


def test_upper_roof_subplan_fail_closed_when_alignment_residual_exceeds_10mm():
    """若小屋面子图几何间距相对主轴网存在 >10 mm 畸变（如 200 mm 偏差），必须 fail-closed 拒收。"""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    gx = {"1": 0.0, "2": 6000.0, "3": 12000.0}
    gy = {"A": 0.0, "B": 5000.0, "C": 10000.0}
    x_loc = {k: v + 5000.0 for k, v in gx.items()}
    y_loc = {k: v + 8000.0 for k, v in gy.items()}
    spec, f1_frame = _base_spec_and_f1(gx, gy)
    arch_storeys = [
        {"storey_id": "F5", "storey_name": "五层", "elevation_mm": 16500.0},
        {"storey_id": "RF", "storey_name": "屋顶层", "elevation_mm": 21850.0},
    ]

    # Main roof beam plan
    _add_grid_frame(msp, 0.0, 0.0, 42000.0, 26000.0, x_loc, y_loc)
    msp.add_text("屋面层结构梁配筋图", height=600, dxfattribs={"layer": "NUM", "insert": (8000, 2500)})
    msp.add_text("除注明外，梁顶基准标高为H=21.850", height=400, dxfattribs={"layer": "NUM", "insert": (14000, 2000)})
    for lx in x_loc.values():
        for ly in y_loc.values():
            _add_rect_col(msp, lx, ly, 500.0, 500.0)
    for ly in y_loc.values():
        _add_double_line_beam(msp, 5000, ly, 17000, ly, 300)
    msp.add_text("WKL1(2) 300x600", height=250, dxfattribs={"layer": "BEAM_TEXT", "insert": (8000, 8400)})
    msp.add_text("WKL2(2) 300x600", height=250, dxfattribs={"layer": "BEAM_TEXT", "insert": (8000, 13400)})

    # Badly distorted inset (Y spacing 5400 instead of 5000 -> residual 200mm > 10mm -> MUST reject!)
    bad_cols = [(29000.0, 10000.0), (35000.0, 10000.0), (29000.0, 15400.0), (35000.0, 15400.0)]
    for cx, cy in bad_cols:
        _add_rect_col(msp, cx, cy, 500.0, 500.0)
    _add_double_line_beam(msp, 29000.0, 10000.0, 35000.0, 10000.0, 250)
    msp.add_text("小屋面层结构梁配筋图", height=500, dxfattribs={"layer": "NUM", "insert": (28500, 6800)})
    msp.add_text("除注明外，梁顶基准标高为H=24.650", height=350, dxfattribs={"layer": "NUM", "insert": (32500, 6300)})

    st = detect_and_align_struct_views(doc, f1_frame, arch_storeys, spec)
    ur_beams = [p for p in st["beam_plans"] if p.get("explicit_z_top_mm") == pytest.approx(24650.0)]
    assert ur_beams == []


def test_detached_high_elev_inset_and_sibling_roof_beam_sheet_inherit_elevation():
    """
    模拟 003 形态：
    - 屋面层结构平面及板配筋图外侧脱网楼梯间屋面小图带 `H=22.500`；
    - 兄弟图 屋面层梁配筋图 外侧同位小图带 `WKL16(1) 250x500` 梁标注但未重复写 H=22.500；
    期望两者均通过 <=10mm 平移配准并在 Z=22500.0 合并出带正确截面高度 500mm 的屋面梁。
    """
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    gx = {"1": 0.0, "2": 4200.0, "3": 13200.0}
    gy = {"A": 0.0, "B": 8100.0, "C": 13000.0}
    x_loc = {k: v + 12000.0 for k, v in gx.items()}
    y_loc = {k: v + 12000.0 for k, v in gy.items()}
    spec, f1_frame = _base_spec_and_f1(gx, gy, ox=12000.0, oy=12000.0)
    arch_storeys = [
        {"storey_id": "F5", "storey_name": "五层", "elevation_mm": 15600.0},
        {"storey_id": "RF", "storey_name": "屋顶层", "elevation_mm": 19500.0},
    ]

    # Sheet 1 (x=0): 屋面层结构平面及板配筋图 + left-below H=22.500 inset (bay 1..2 / A..B, shifted -8000, -8000)
    _add_grid_frame(msp, 0.0, 0.0, 35000.0, 30000.0, x_loc, y_loc)
    msp.add_text("屋面层结构平面及板配筋图", height=600, dxfattribs={"layer": "NUM", "insert": (15000, 4000)})
    for lx in x_loc.values():
        for ly in y_loc.values():
            _add_rect_col(msp, lx, ly, 400.0, 400.0, layer="COLU")
    # Detached H=22.500 inset at x=4000..8200, y=2000..10100 (left of main grid x=12000)
    in1 = [(4000.0, 2000.0), (8200.0, 2000.0), (4000.0, 10100.0), (8200.0, 10100.0)]
    for cx, cy in in1:
        _add_rect_col(msp, cx, cy, 400.0, 400.0, layer="COLU")
    _add_double_line_beam(msp, 4000.0, 2000.0, 8200.0, 2000.0, 250.0, layer="BEAM")
    _add_double_line_beam(msp, 4000.0, 10100.0, 8200.0, 10100.0, 250.0, layer="BEAM")
    msp.add_text("H=22.500", height=350, dxfattribs={"layer": "S-PLAN-TEXT", "insert": (5000.0, 6000.0)})

    # Sheet 2 (x=50000): 屋面层梁配筋图 + matching detached inset with WKL16(1) 250x500
    _add_grid_frame(msp, 50000.0, 0.0, 35000.0, 30000.0, x_loc, y_loc)
    msp.add_text("屋面层梁配筋图", height=600, dxfattribs={"layer": "NUM", "insert": (65000, 4000)})
    for lx in x_loc.values():
        for ly in y_loc.values():
            _add_rect_col(msp, 50000.0 + lx, ly, 400.0, 400.0, layer="COLU")
    for ly in y_loc.values():
        _add_double_line_beam(msp, 62000.0, ly, 75200.0, ly, 300.0, layer="BEAM")
    msp.add_text("WKL1(2) 300x600", height=250, dxfattribs={"layer": "BEAM_TEXT", "insert": (65000, 12400)})
    msp.add_text("WKL2(2) 300x600", height=250, dxfattribs={"layer": "BEAM_TEXT", "insert": (65000, 20500)})

    for cx, cy in in1:
        _add_rect_col(msp, 50000.0 + cx, cy, 400.0, 400.0, layer="COLU")
    _add_double_line_beam(msp, 54000.0, 2000.0, 58200.0, 2000.0, 250.0, layer="BEAM")
    _add_double_line_beam(msp, 54000.0, 10100.0, 58200.0, 10100.0, 250.0, layer="BEAM")
    msp.add_text("WKL16(1) 250x500", height=250, dxfattribs={"layer": "BEAM_TEXT", "insert": (55500.0, 2350.0)})
    msp.add_text("WKL17(1) 250x500", height=250, dxfattribs={"layer": "BEAM_TEXT", "insert": (55500.0, 10450.0)})

    st = detect_and_align_struct_views(doc, f1_frame, arch_storeys, spec)
    ur_b = [p for p in st["beam_plans"] if p.get("explicit_z_top_mm") == pytest.approx(22500.0)]
    assert len(ur_b) == 2
    assert all(p["frame"]["shared_axis_max_err_mm"] <= 10.0 for p in ur_b)

    elev_map = {
        "F5": {"storey_id": "F5", "storey_name": "五层", "z_bottom_mm": 15600.0, "z_top_mm": 19500.0},
        "RF": {"storey_id": "RF", "storey_name": "屋顶层", "z_bottom_mm": 19500.0, "z_top_mm": 21000.0},
    }
    beams = detect_beams_from_struct(doc, st, elev_map)
    high_b = [b for b in beams if b["z_top_mm"] == pytest.approx(22500.0)]
    assert len(high_b) == 2
    assert all(b["height_mm"] == pytest.approx(500.0) for b in high_b)


def test_standalone_small_frame_upper_roof_plan_with_own_grid_bubbles_and_fail_closed():
    """
    独立小图幅（< 15m × 10m）的 `机房屋面层梁配筋图 H=22.500`：
    - 轴网尺寸精确匹配主轴网 -> 自动发现且残差 <= 10mm；
    - 轴网存在 200mm 误差 -> 严格 fail-closed 拒收。
    """
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    gx = {"1": 0.0, "2": 4200.0, "3": 13200.0}
    gy = {"A": 0.0, "B": 5000.0, "C": 12000.0}
    spec, f1_frame = _base_spec_and_f1(gx, gy)
    arch_storeys = [
        {"storey_id": "F5", "storey_name": "五层", "elevation_mm": 15600.0},
        {"storey_id": "RF", "storey_name": "屋顶层", "elevation_mm": 19500.0},
    ]

    # Small frame 1 (11m x 9m < 15m x 10m): exact 1..2 (4200) x A..B (5000) -> MUST be discovered!
    _add_grid_frame(msp, 0.0, 0.0, 11000.0, 9500.0, {"1": 3500.0, "2": 7700.0}, {"A": 3000.0, "B": 8000.0})
    msp.add_text("机房屋面层梁配筋图 H=22.500", height=350, dxfattribs={"layer": "NUM", "insert": (2500.0, 500.0)})
    _add_double_line_beam(msp, 3500.0, 3000.0, 7700.0, 3000.0, 250.0)
    _add_double_line_beam(msp, 3500.0, 8000.0, 7700.0, 8000.0, 250.0)
    msp.add_text("WKL20(1) 250x550", height=200, dxfattribs={"layer": "BEAM_TEXT", "insert": (5000.0, 3300.0)})

    # Small frame 2 (11m x 9m): distorted B-A = 5400 (residual 200mm > 10mm) -> MUST be rejected!
    _add_grid_frame(msp, 30000.0, 0.0, 11000.0, 9500.0, {"1": 3500.0, "2": 7700.0}, {"A": 3000.0, "B": 8400.0})
    msp.add_text("水箱间屋面梁配筋图 H=23.500", height=350, dxfattribs={"layer": "NUM", "insert": (32500.0, 500.0)})
    _add_double_line_beam(msp, 33500.0, 3000.0, 37700.0, 3000.0, 250.0)

    st = detect_and_align_struct_views(doc, f1_frame, arch_storeys, spec)
    ur_ok = [p for p in st["beam_plans"] if p.get("explicit_z_top_mm") == pytest.approx(22500.0)]
    ur_bad = [p for p in st["beam_plans"] if p.get("explicit_z_top_mm") == pytest.approx(23500.0)]
    assert len(ur_ok) == 1
    assert ur_ok[0]["frame"]["shared_axis_max_err_mm"] <= 10.0
    assert ur_bad == []
