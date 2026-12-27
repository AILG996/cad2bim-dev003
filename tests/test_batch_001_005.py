# -*- coding: utf-8 -*-
"""通用分幅、多层对齐、自动标高提取与 001–005 批量端到端回归测试。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import ezdxf
import pytest

from cad2bim.elements.opening_detector import apply_openings_to_walls, infer_opening_dims
from cad2bim.elements.stair_railing_detector import detect_railings_in_view, detect_stairs_in_view
from cad2bim.geo.elevation_extractor import extract_storey_elevations
from cad2bim.geo.grid_aligner import align_all_floor_views, apply_transform_2d
from cad2bim.ifc_engine.builder import export_elements_to_ifc
from cad2bim.ifc_engine.verifier import verify_ifc_independent
from cad2bim.views.plan_splitter import detect_floor_plan_views, parse_floor_plan_title


def test_parse_floor_plan_title_variants():
    assert parse_floor_plan_title("一层平面图")["storey_ids"] == ["F1"]
    assert parse_floor_plan_title("首层平面布置图 1:100")["storey_ids"] == ["F1"]
    assert parse_floor_plan_title("负一层平面图")["view_id"] == "B1"
    assert parse_floor_plan_title("地下一层平面图")["view_id"] == "B1"
    r35 = parse_floor_plan_title("三~五层平面图")
    assert r35["view_id"] == "F3-F5"
    assert r35["storey_ids"] == ["F3", "F4", "F5"]
    r46 = parse_floor_plan_title("四~六层平面图")
    assert r46["storey_ids"] == ["F4", "F5", "F6"]
    m1 = parse_floor_plan_title("机房层平面图")
    assert m1["view_id"] == "M1" and m1["is_roof"] is False
    rf = parse_floor_plan_title("屋顶平面布置图")
    assert rf["view_id"] == "RF" and rf["is_roof"] is True
    # 干扰标题应被排除
    assert parse_floor_plan_title("总平面布置图") is None
    assert parse_floor_plan_title("1#楼梯一层平面图") is None
    assert parse_floor_plan_title("标准层平面布置图") is None
    assert parse_floor_plan_title("底层平面布置图") is None


def test_split_multi_plan_frame_and_bubble_pair_alignment():
    """合成验证：一框竖向两图自动切分 + 省略长轴线时气泡对补全 + 共享轴对齐。"""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # 外框 0..50000 x 0..80000，竖向放 首层(下) 和 负一层(上, 缺 A 轴)
    msp.add_lwpolyline([(0, 0), (50000, 0), (50000, 80000), (0, 80000)], close=True, dxfattribs={"layer": "TK"})
    msp.add_text("首层平面图", height=500, dxfattribs={"layer": "DIM_SYMB", "insert": (25000, 4000)})
    msp.add_text("负一层平面图", height=500, dxfattribs={"layer": "DIM_SYMB", "insert": (25000, 44000)})

    # 首层气泡（无内部长轴线，纯靠气泡对补全）：1/2 轴距 5000, A/B 轴距 4000
    def _add_bubble(x, y, lbl):
        msp.add_circle((x, y), radius=400, dxfattribs={"layer": "AXIS"})
        msp.add_text(lbl, height=300, dxfattribs={"layer": "AXIS_TEXT", "insert": (x - 80, y - 80)})

    for x, lbl in [(10000, "1"), (15000, "2")]:
        _add_bubble(x, 8000, lbl)
        _add_bubble(x, 28000, lbl)
    for y, lbl in [(12000, "A"), (16000, "B")]:
        _add_bubble(6000, y, lbl)
        _add_bubble(26000, y, lbl)

    # 负一层（平移 +2000, +40000）：有 1/2 轴和 B/C 轴（缺 A 轴！）
    for x, lbl in [(12000, "1"), (17000, "2")]:
        _add_bubble(x, 48000, lbl)
        _add_bubble(x, 68000, lbl)
    for y, lbl in [(56000, "B"), (60000, "C")]:
        _add_bubble(8000, y, lbl)
        _add_bubble(28000, y, lbl)

    views = detect_floor_plan_views(doc, discipline="arch", min_grid_lines=4)
    assert [v["view_id"] for v in views] == ["B1", "F1"]

    spec = {
        "origin_axes": ["1", "A"],
        "pos_x_axes": ["1", "2"],
        "pos_y_axes": ["A", "B"],
        "axis_spacings_mm": [{"from_axis": "1", "to_axis": "2", "distance_mm": 5000.0}],
    }
    frames = align_all_floor_views(doc, views, spec)
    assert frames["F1"]["alignment_mode"] == "spec_direct"
    assert frames["B1"]["alignment_mode"] == "shared_axes_from_F1"
    assert frames["B1"]["shared_axis_max_err_mm"] < 1.0
    # 负一层 1×B 点 (12000, 56000) 变换后应精确落在全局 (0, 4000)
    gx, gy = apply_transform_2d((12000.0, 56000.0), frames["B1"]["transform_2d"])
    assert abs(gx - 0.0) < 1.0 and abs(gy - 4000.0) < 1.0


def test_elevation_extractor_rejects_scaled_and_outdoor_levels():
    """合成验证：拒绝 1:3 缩放列与 -0.450 室外地坪，接受 -4.500 地下室与 1:1 主楼层。"""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # 合格 1:1 列（X=10000）
    for val_m, y, txt in [
        (-4.5, 5500, "-4.500"),
        (-0.45, 9550, "-0.450"),
        (0.0, 10000, "%%p0.000"),
        (3.9, 13900, "3.900"),
        (7.8, 17800, "7.800"),
        (11.7, 21700, "11.700"),
        (15.6, 25600, "15.600"),
    ]:
        msp.add_text(txt, height=250, dxfattribs={"layer": "DIM_ELEV", "insert": (10000, y)})

    # 干扰 1:3 缩放楼梯列（X=30000）
    for val_m, y, txt in [
        (0.0, 10000, "%%p0.000"),
        (3.6, 20800, "3.600"),
        (7.2, 31600, "7.200"),
        (10.8, 42400, "10.800"),
    ]:
        msp.add_text(txt, height=250, dxfattribs={"layer": "DIM_ELEV", "insert": (30000, y)})

    views = [
        {"view_id": "B1", "storey_ids": ["B1"], "is_roof": False},
        {"view_id": "F1", "storey_ids": ["F1"], "is_roof": False},
        {"view_id": "F2", "storey_ids": ["F2"], "is_roof": False},
        {"view_id": "F3", "storey_ids": ["F3"], "is_roof": False},
        {"view_id": "F4", "storey_ids": ["F4"], "is_roof": False},
    ]
    elevs = extract_storey_elevations(doc, views, {"elevations_mm": []})
    got = {e["storey_id"]: e["elevation_mm"] for e in elevs}
    assert got == {
        "B1": -4500.0,
        "F1": 0.0,
        "F2": 3900.0,
        "F3": 7800.0,
        "F4": 11700.0,
        "RF": 15600.0,
    }


@pytest.mark.parametrize("cid", ["001", "002", "003", "004", "005"])
def test_batch_artifacts_valid_for_all_samples(cid: str):
    """核验 artifacts/sample/001..005 批量跑通产物合规性（零失败件、轴距达标、标高单调）。"""
    art_dir = Path(r"D:\开发003\artifacts\sample") / cid
    summary_path = art_dir / "pipeline_summary.json"
    if not summary_path.exists():
        pytest.skip(f"请先运行 batch_v01 生成 {cid} 产物")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert Path(summary["ifc_path"]).exists()
    vb = summary["verify_readback"]
    assert vb["failed_element_count"] == 0
    assert vb["count_matches_expected"] is True
    assert vb["valid_element_count"] > 10
    for sc in summary["f1_spacing_checks"]:
        assert sc["ok_10mm"] is True, f"{cid} F1 轴距超差: {sc}"
    for vid, al in summary["alignment_summary"].items():
        assert al["spacing_all_ok_10mm"] is True, f"{cid} {vid} 轴距超差: {al}"
        assert al["shared_axis_max_err_mm"] <= 15.0, f"{cid} {vid} 共享轴残差过大: {al}"
    elevs = [s["elevation_mm"] for s in summary["storeys"]]
    assert len(elevs) >= 2 and elevs == sorted(elevs) and len(set(elevs)) == len(elevs)
    if summary.get("category_counts"):
        active_cats = sum(1 for v in summary["category_counts"].values() if v > 0)
        assert active_cats >= 5, f"{cid} 有效构件类别过少: {summary['category_counts']}"


def test_ifc_slab_with_void_exact_volume(tmp_path: Path):
    """手算核验：10x10 m 楼板扣 2x3 m 楼梯井洞口，厚 120 mm -> 体积 = 11.28 m³。"""
    slab = {
        "element_id": "S-VOID-01",
        "category": "slab",
        "ifc_class": "IfcSlab",
        "predefined_type": "FLOOR",
        "storey_id": "F2",
        "profile_mm": [[0, 0], [10000, 0], [10000, 10000], [0, 10000]],
        "holes_mm": [[[3000, 3000], [5000, 3000], [5000, 6000], [3000, 6000]]],
        "z_bottom_mm": 3780.0,
        "z_top_mm": 3900.0,
        "provenance": {"source_type": "synthetic", "view_id": "SYN", "handles": []},
    }
    ifc_file = tmp_path / "void_slab.ifc"
    export_elements_to_ifc([slab], [{"storey_id": "F2", "storey_name": "二层", "elevation_mm": 3900.0}], ifc_file)
    rep = verify_ifc_independent(ifc_file, expected_count=1)
    assert rep["valid_element_count"] == 1
    assert rep["failed_element_count"] == 0
    assert abs(rep["total_watertight_volume_m3"] - 11.28) < 1e-3


def test_opening_dims_and_wall_voiding():
    sched = {"C1": {"code": "C1", "kind": "window", "width_mm": 2400.0, "height_mm": 1800.0}}
    d1 = infer_opening_dims("M1222", sched, "door", 1200.0, 3600.0)
    assert d1["kind"] == "door" and d1["width_mm"] == 1200.0 and d1["height_mm"] == 2200.0 and d1["sill_mm"] == 0.0
    d2 = infer_opening_dims("C1027.03", sched, "window", 1000.0, 3600.0)
    assert d2["kind"] == "window" and d2["width_mm"] == 1000.0 and d2["height_mm"] == 2700.0 and d2["sill_mm"] == 300.0
    d3 = infer_opening_dims("C1", sched, "window", 2400.0, 3600.0)
    assert d3["width_mm"] == 2400.0 and d3["height_mm"] == 1800.0 and d3["dim_source"] == "schedule"

    wall = {
        "element_id": "W-1",
        "category": "wall",
        "ifc_class": "IfcWall",
        "storey_id": "F1",
        "storey_name": "首层",
        "centerline_mm": [[0.0, 0.0], [5000.0, 0.0]],
        "profile_mm": [[0.0, -100.0], [5000.0, -100.0], [5000.0, 100.0], [0.0, 100.0]],
        "thickness_mm": 200.0,
        "length_mm": 5000.0,
        "z_bottom_mm": 0.0,
        "z_top_mm": 3600.0,
        "provenance": {"handles": []},
    }
    win = {
        "element_id": "WN-1",
        "category": "window",
        "center_mm": [2500.0, 0.0],
        "angle_rad": 0.0,
        "width_mm": 1800.0,
        "height_mm": 1500.0,
        "z_bottom_mm": 900.0,
        "z_top_mm": 2400.0,
        "profile_mm": [[1600.0, -100.0], [3400.0, -100.0], [3400.0, 100.0], [1600.0, 100.0]],
        "host_id": "W-1",
        "storey_id": "F1",
        "storey_name": "首层",
        "thickness_mm": 200.0,
        "provenance": {"handles": []},
    }
    out_walls = apply_openings_to_walls([wall], [win], 0.0, 3600.0)
    # 左右实墙 + 窗台墙 + 过梁墙 = 4 段
    assert len(out_walls) == 4


def test_stair_and_railing_detection_synthetic():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # 平行 8 条踏步（每级 280 mm，宽 1200 mm）
    for i in range(8):
        y = 1000.0 + i * 280.0
        msp.add_line((1000.0, y), (2200.0, y), dxfattribs={"layer": "STAIR"})
    msp.add_line((500.0, 500.0), (500.0, 3000.0), dxfattribs={"layer": "RAIL"})

    view = {"view_id": "F1", "storey_name": "首层", "bbox_mm": [0.0, 0.0, 5000.0, 5000.0]}
    frame = {"transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}
    stairs, wells, finfos = detect_stairs_in_view(doc, view, frame, 0.0, 3600.0)
    assert len(stairs) >= 5 and len(wells) == 1 and len(finfos) == 1
    rails = detect_railings_in_view(doc, view, frame, 0.0, 3600.0, flight_infos=finfos)
    assert len(rails) >= 1


def test_opening_body_vs_void_thickness_and_door_arcs_synthetic():
    """合成验证：双开门真实圆弧聚簇 + 单开门剔除开启扇方向 + 窗体厚80/门体厚60配满墙厚200留洞。"""
    from cad2bim.elements.opening_detector import detect_openings_in_view

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # 双开门：圆心 (2000, 0) 与 (3600, 0)，半径各 800 mm，两弧在中点 (2800, 800) 汇合
    msp.add_arc((2000.0, 0.0), radius=800.0, start_angle=0.0, end_angle=90.0, dxfattribs={"layer": "DOOR"})
    msp.add_arc((3600.0, 0.0), radius=800.0, start_angle=90.0, end_angle=180.0, dxfattribs={"layer": "DOOR"})
    msp.add_line((2000.0, 0.0), (2000.0, 800.0), dxfattribs={"layer": "DOOR"})
    msp.add_line((3600.0, 0.0), (3600.0, 800.0), dxfattribs={"layer": "DOOR"})

    # 单开门：圆心 (6000, 0)，半径 900 mm，门扇沿 90° (Y向) 打开，门洞沿 0° (X向宿主墙)
    msp.add_arc((6000.0, 0.0), radius=900.0, start_angle=0.0, end_angle=90.0, dxfattribs={"layer": "DOOR"})
    msp.add_line((6000.0, 0.0), (6000.0, 900.0), dxfattribs={"layer": "DOOR"})

    # 矢量窗：宽 1500 mm，画在墙 Y=0 外侧偏 +60 mm 处，应被锁死到墙中线 Y=0 且体厚=80 mm
    msp.add_line((8500.0, 20.0), (10000.0, 20.0), dxfattribs={"layer": "WINDOW"})
    msp.add_line((8500.0, 100.0), (10000.0, 100.0), dxfattribs={"layer": "WINDOW"})

    wall = {
        "element_id": "W-SYN-1",
        "category": "wall",
        "ifc_class": "IfcWall",
        "storey_id": "F1",
        "storey_name": "首层",
        "centerline_mm": [[0.0, 0.0], [12000.0, 0.0]],
        "profile_mm": [[0.0, -100.0], [12000.0, -100.0], [12000.0, 100.0], [0.0, 100.0]],
        "thickness_mm": 200.0,
        "length_mm": 12000.0,
        "z_bottom_mm": 0.0,
        "z_top_mm": 3600.0,
        "provenance": {"handles": []},
    }
    view = {"view_id": "F1", "storey_name": "首层", "bbox_mm": [-500.0, -500.0, 13000.0, 3000.0]}
    frame = {"transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}
    dw, _ = detect_openings_in_view(doc, view, frame, [wall], 0.0, 3600.0)
    doors = [e for e in dw if e["category"] == "door"]
    wins = [e for e in dw if e["category"] == "window"]
    assert len(doors) == 2
    assert all(d["thickness_mm"] == 60.0 and d["host_thickness_mm"] == 200.0 for d in doors)
    # 平开门实体贴合开启侧墙面（+Y 侧：y ∈ [40, 100]），而留洞轮廓保持满墙厚 [-100, 100]
    for d in doors:
        ys_body = [p[1] for p in d["profile_mm"]]
        ys_void = [p[1] for p in d["void_profile_mm"]]
        assert min(ys_body) >= 39.0 and max(ys_body) <= 101.0
        assert min(ys_void) <= -99.0 and max(ys_void) >= 99.0
    # 双开门精确中心 (2800, 0)，宽 1600
    dd = min(doors, key=lambda d: abs(d["center_mm"][0] - 2800.0))
    assert abs(dd["center_mm"][0] - 2800.0) < 2.0 and abs(dd["center_mm"][1]) < 2.0 and abs(dd["width_mm"] - 1600.0) < 5.0
    # 单开门中心 (6450, 0)，未偏到开启扇 (6000, 450)
    sd = min(doors, key=lambda d: abs(d["center_mm"][0] - 6450.0))
    assert abs(sd["center_mm"][1]) < 2.0 and abs(sd["center_mm"][0] - 6450.0) < 2.0
    # 窗锁死到宿主墙中心 Y=0，体厚 60，满墙留洞厚 200
    assert len(wins) == 1
    assert abs(wins[0]["center_mm"][1]) < 2.0
    assert wins[0]["thickness_mm"] == 60.0 and wins[0]["host_thickness_mm"] == 200.0
    voided = apply_openings_to_walls([wall], dw, 0.0, 3600.0)
    assert len(voided) > 4


def test_struct_multi_elev_list_and_s_cl_layer():
    """合成验证：多标高列表 `标高7.800、11.400处梁结构平面图` 解析 + `S_CL` 柱图层识别。"""
    from cad2bim.elements.column_detector import _is_column_layer
    from cad2bim.views.struct_splitter import _infer_target_storeys_and_explicit_z, _is_col_layer

    storeys = [
        {"storey_id": "F1", "elevation_mm": 0.0},
        {"storey_id": "F2", "elevation_mm": 4200.0},
        {"storey_id": "F3", "elevation_mm": 7800.0},
        {"storey_id": "F4", "elevation_mm": 11400.0},
        {"storey_id": "F5", "elevation_mm": 15000.0},
    ]
    sids, exp_z = _infer_target_storeys_and_explicit_z(["标高7.800、11.400处梁结构平面图"], storeys)
    assert sids == ["F3", "F4"] and exp_z is None
    assert _is_col_layer("S_CL") is True and _is_col_layer("S-CL") is True
    assert _is_column_layer("S_CL") is True and _is_column_layer("S-CL") is True


def test_main_building_envelope_filters_far_outlier():
    """合成验证：通用主楼包络保留主楼内构件并剔除楼外 15 m 孤柱。"""
    from cad2bim.pipeline_v01 import _build_main_building_envelope, _filter_elements_by_envelope

    f1_frame = {
        "global_x_axes_mm": {"1": 0.0, "2": 6000.0, "3": 12000.0},
        "global_y_axes_mm": {"A": 0.0, "B": 5000.0, "C": 10000.0},
    }
    env = _build_main_building_envelope(f1_frame, {})
    assert env is not None
    c_in = {"element_id": "C-IN", "profile_mm": [[5800, 4800], [6200, 4800], [6200, 5200], [5800, 5200]]}
    c_out = {"element_id": "C-OUT", "profile_mm": [[27000, 4800], [27400, 4800], [27400, 5200], [27000, 5200]]}
    kept = _filter_elements_by_envelope([c_in, c_out], env)
    assert [e["element_id"] for e in kept] == ["C-IN"]


def test_extract_foundation_top_elevation_variants():
    """合成验证：填空下划线模板（-0.80m）与行内说明（-0.500）提取基础顶标高。"""
    from cad2bim.views.struct_splitter import extract_foundation_top_elevation_mm

    doc1 = ezdxf.new("R2010")
    msp1 = doc1.modelspace()
    msp1.add_text("2、筏板顶面标高______________", height=300, dxfattribs={"insert": (1000.0, 5000.0)})
    msp1.add_text("-0.80m", height=300, dxfattribs={"insert": (4200.0, 5020.0)})
    assert extract_foundation_top_elevation_mm(doc1, lowest_storey_z_mm=0.0) == -800.0

    doc2 = ezdxf.new("R2010")
    msp2 = doc2.modelspace()
    msp2.add_text("标高详基础分项说明；图中未注明基顶标高为：-0.500。", height=300, dxfattribs={"insert": (0.0, 0.0)})
    assert extract_foundation_top_elevation_mm(doc2, lowest_storey_z_mm=0.0) == -500.0


def test_extend_columns_z_extents_foundation_and_pitched_roof():
    """合成验证：首层柱底延伸至基础顶；坡屋面屋脊柱顶延伸至 z_ridge - 300 mm 且外檐柱保持不变。"""
    from cad2bim.elements.column_detector import extend_columns_z_extents

    elev_map = {
        "F1": {"storey_id": "F1", "storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 3600.0},
        "F2": {"storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 3600.0, "z_top_mm": 7200.0},
    }
    cols = {
        "F1": [
            {"element_id": "C-F1-1", "profile_mm": [[0, 0], [400, 0], [400, 400], [0, 400]], "z_bottom_mm": 0.0, "z_top_mm": 3600.0},
        ],
        "F2": [
            {"element_id": "C-F2-EAVE", "profile_mm": [[0, 0], [400, 0], [400, 400], [0, 400]], "z_bottom_mm": 3600.0, "z_top_mm": 7200.0},
            {"element_id": "C-F2-RIDGE", "profile_mm": [[4800, 4800], [5200, 4800], [5200, 5200], [4800, 5200]], "z_bottom_mm": 3600.0, "z_top_mm": 7200.0},
        ],
    }
    roof_pts = [
        (0.0, 0.0, 7200.0),
        (10000.0, 0.0, 7200.0),
        (10000.0, 10000.0, 7200.0),
        (0.0, 10000.0, 7200.0),
        (5000.0, 5000.0, 8800.0),
    ]
    st = extend_columns_z_extents(cols, elev_map, foundation_top_z_mm=-800.0, roof_spot_pts_mm=roof_pts)
    assert st["extended_bottom"] == 1 and st["extended_top"] == 1
    assert cols["F1"][0]["z_bottom_mm"] == -800.0
    assert cols["F2"][0]["z_top_mm"] == 7200.0
    assert abs(cols["F2"][1]["z_top_mm"] - 8500.0) < 1.0


def test_skip_enlarged_2x_rebar_column_plan():
    """合成验证：2:1 放大柱配筋详图（1200x1200）被自动跳过，保留 1:1 真实柱截面（600x600）。"""
    from cad2bim.elements.column_detector import detect_columns_from_struct

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # 左框：2:1 放大柱配筋平面图（短边 1200 mm）
    for cx in (2000.0, 6000.0):
        msp.add_lwpolyline([(cx - 600, 2000 - 600), (cx + 600, 2000 - 600), (cx + 600, 2000 + 600), (cx - 600, 2000 + 600)], close=True, dxfattribs={"layer": "S_CL"})
    # 右框：1:1 结构平面图（短边 600 mm）
    for cx in (22000.0, 26000.0):
        msp.add_lwpolyline([(cx - 300, 2000 - 300), (cx + 300, 2000 - 300), (cx + 300, 2000 + 300), (cx - 300, 2000 + 300)], close=True, dxfattribs={"layer": "S_CL"})

    ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    struct_info = {
        "column_plans": [
            {"view_id": "ST-REBAR", "bbox_mm": [0, 0, 10000, 10000], "frame": {"transform_2d": ident}, "titles": ["基础~标高4.200柱配筋平面图"], "target_storey_ids": ["F1"], "is_dedicated_col_plan": True},
            {"view_id": "ST-PLAN", "bbox_mm": [20000, 0, 30000, 10000], "frame": {"transform_2d": ident}, "titles": ["标高4.200结构平面图"], "target_storey_ids": ["F2"], "is_dedicated_col_plan": False},
        ]
    }
    elev_map = {
        "F1": {"storey_id": "F1", "storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 4200.0},
        "F2": {"storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 4200.0, "z_top_mm": 7800.0},
    }
    res = detect_columns_from_struct(doc, struct_info, elev_map, {})
    assert "F1" in res and len(res["F1"]) == 2
    assert all(c["provenance"]["view_id"] == "ST-PLAN" for c in res["F1"])


def test_raft_flag_and_disconnected_opening_lintel_infill():
    """合成验证：筏板基础识别 is_raft=True + host_id=None 宽洞口仍补建窗台/过梁墙。"""
    from cad2bim.views.struct_splitter import extract_foundation_top_info

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_text("2、筏板顶面标高______________", height=300, dxfattribs={"insert": (0.0, 0.0)})
    msp.add_text("-0.80m", height=300, dxfattribs={"insert": (3500.0, 0.0)})
    z_f, is_raft = extract_foundation_top_info(doc, lowest_storey_z_mm=0.0)
    assert z_f == -800.0 and is_raft is True

    win = {
        "element_id": "WN-DISC-1",
        "category": "window",
        "center_mm": [2000.0, 0.0],
        "angle_rad": 0.0,
        "width_mm": 2400.0,
        "height_mm": 1800.0,
        "z_bottom_mm": 900.0,
        "z_top_mm": 2700.0,
        "profile_mm": [[800.0, -40.0], [3200.0, -40.0], [3200.0, 40.0], [800.0, 40.0]],
        "void_profile_mm": [[800.0, -100.0], [3200.0, -100.0], [3200.0, 100.0], [800.0, 100.0]],
        "thickness_mm": 80.0,
        "host_thickness_mm": 200.0,
        "host_id": None,
        "storey_id": "F1",
        "storey_name": "首层",
        "provenance": {"handles": []},
    }
    infilled = apply_openings_to_walls([], [win], 0.0, 3600.0)
    assert len(infilled) == 2
    assert all(w["thickness_mm"] == 200.0 for w in infilled)


def test_cross_storey_stair_shaft_and_low_sill_guardrail():
    """合成验证：跨层楼梯井 F1 单跑折断线补全双跑 + 顶层仅'下'停跑 + 低窗台护栏 & 过滤 >10m 散水线。"""
    from cad2bim.elements.stair_railing_detector import build_stairs_and_railings_across_storeys

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    # F1 (x: 0..10000): 仅画 1 跑（模拟折断线）+ '上' + 一条 15m 散水线（应被过滤）
    for i in range(6):
        y = 1000.0 + i * 280.0
        msp.add_line((1000.0, y), (2200.0, y), dxfattribs={"layer": "STAIR"})
    msp.add_text("上", height=200, dxfattribs={"insert": (1600.0, 900.0)})
    msp.add_line((0.0, 0.0), (15000.0, 0.0), dxfattribs={"layer": "RAIL"})

    # F2 (x: 20000..30000): 完整双跑 + '上' + '下'（平移 -20000 对齐全局）
    for i in range(6):
        y = 1000.0 + i * 280.0
        msp.add_line((21000.0, y), (22200.0, y), dxfattribs={"layer": "STAIR"})
        msp.add_line((22400.0, y), (23600.0, y), dxfattribs={"layer": "STAIR"})
    msp.add_text("上", height=200, dxfattribs={"insert": (21600.0, 900.0)})
    msp.add_text("下", height=200, dxfattribs={"insert": (23000.0, 900.0)})

    # F3 (x: 40000..50000): 顶层，仅画 '下' -> 不应生成向上梯段
    for i in range(6):
        y = 1000.0 + i * 280.0
        msp.add_line((41000.0, y), (42200.0, y), dxfattribs={"layer": "STAIR"})
        msp.add_line((42400.0, y), (43600.0, y), dxfattribs={"layer": "STAIR"})
    msp.add_text("下", height=200, dxfattribs={"insert": (43000.0, 900.0)})

    low_win = {
        "element_id": "WN-LOW-1", "category": "window", "sill_mm": 300.0,
        "width_mm": 1800.0, "height_mm": 2400.0, "center_mm": [6000.0, 5000.0], "angle_rad": 0.0,
        "provenance": {"handles": []},
    }
    floor_entries = [
        {"view": {"view_id": "F1", "bbox_mm": [-1000, -500, 16000, 8000]}, "frame": {"transform_2d": ident}, "storey_id": "F1", "storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 3600.0, "openings": [low_win], "walls": []},
        {"view": {"view_id": "F2", "bbox_mm": [19500, -500, 31000, 8000]}, "frame": {"transform_2d": [[1, 0, -20000], [0, 1, 0], [0, 0, 1]]}, "storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 3600.0, "z_top_mm": 7200.0, "openings": [], "walls": []},
        {"view": {"view_id": "F3", "bbox_mm": [39500, -500, 51000, 8000]}, "frame": {"transform_2d": [[1, 0, -40000], [0, 1, 0], [0, 0, 1]]}, "storey_id": "F3", "storey_name": "三层", "z_bottom_mm": 7200.0, "z_top_mm": 10800.0, "openings": [], "walls": []},
    ]
    st_map, well_map, rl_map = build_stairs_and_railings_across_storeys(doc, floor_entries)
    # F1 被补成双跑 + 休息平台（LANDING）
    assert any(e.get("predefined_type") == "LANDING" for e in st_map["F1"])
    # F3 顶层无 '上' -> 0 个向上梯段，但保留楼梯井扣洞
    assert st_map["F3"] == [] and len(well_map["F3"]) == 1
    # F1 过滤了 15m 散水线与低窗台误报护栏，生成双侧水密斜棱柱（内 2 + 外 2）+ 休息平台水平扶手 (1段)
    assert not any(r["provenance"]["source_type"] == "text_anchored_window_guardrail" for r in rl_map["F1"])
    assert not any(r["provenance"]["source_type"] == "railing_layer_line" for r in rl_map["F1"])
    assert sum(1 for r in rl_map["F1"] if r["provenance"]["source_type"] == "stair_inner_sloped_balustrade") == 2
    assert sum(1 for r in rl_map["F1"] if r["provenance"]["source_type"] == "stair_outer_sloped_handrail") == 2
    assert sum(1 for r in rl_map["F1"] if r["provenance"]["source_type"] == "stair_landing_balustrade") == 1


def test_dxf_mif_gbk_escape_decoding():
    """合成验证：AutoCAD MIF GB18030 转义与 Unicode 转义正确解码为中文。"""
    from cad2bim.views.dxf_utils import decode_dxf_escapes, get_text_content

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # '梁结构平面图' in GB18030 hex: C1BA BDE1 B9B9 C6BD C3E6 CDBC
    raw = r"\M+5C1BA\M+5BDE1\M+5B9B9\M+5C6BD\M+5C3E6\M+5CDBC"
    ent = msp.add_text(raw, height=300, dxfattribs={"insert": (0.0, 0.0)})
    assert get_text_content(ent) == "梁结构平面图"
    assert decode_dxf_escapes(r"\U+6881\U+7ED3\U+6784") == "梁结构"


def test_struct_splitter_side_by_side_2up_sheet_and_row_titles():
    """合成验证：同行相邻短标题合并、无“标高”独立标高解析及裙房柱区间上限。"""
    from cad2bim.views.struct_splitter import (
        _infer_target_storeys_and_explicit_z,
        _merge_same_row_titles,
        extract_raft_thickness_mm,
    )

    merged = _merge_same_row_titles([
        (1000.0, 2000.0, "5.05m"),
        (3500.0, 2050.0, "梁结构平面图"),
        (30000.0, 2000.0, "13.55m"),
        (33000.0, 2000.0, "梁结构平面图"),
    ])
    assert "5.05m 梁结构平面图" in merged
    assert "13.55m 梁结构平面图" in merged

    storeys = [
        {"storey_id": "F1", "elevation_mm": 0.0},
        {"storey_id": "F2", "elevation_mm": 5100.0},
        {"storey_id": "F3", "elevation_mm": 9000.0},
        {"storey_id": "F4", "elevation_mm": 12900.0},
        {"storey_id": "F5", "elevation_mm": 16800.0},
    ]
    sids_p, ez_p = _infer_target_storeys_and_explicit_z(["13.55m 梁结构平面图"], storeys)
    assert sids_p == [] and ez_p == 13550.0
    sids_2, ez_2 = _infer_target_storeys_and_explicit_z(["5.05m 梁结构平面图"], storeys)
    assert sids_2 == ["F2"] and ez_2 is None
    sids_g, ez_g = _infer_target_storeys_and_explicit_z(["地梁配筋图"], storeys, frame_texts=["未注明地梁顶标高均为-0.500m"])
    assert sids_g == [] and ez_g == -500.0
    c_sids, c_ez = _infer_target_storeys_and_explicit_z(["5.05~13.55m 柱结构平面图"], storeys, is_col_only=True)
    assert c_sids == ["F2", "F3"] and c_ez == 13550.0

    doc = ezdxf.new("R2010")
    doc.modelspace().add_text("未特殊注明处筏板厚度为600mm。", height=250)
    assert extract_raft_thickness_mm(doc) == 600.0


def test_door_leaf_body_thickness_and_full_wall_void():
    """合成验证：INSERT 门块体厚 ≤60 mm 且宿主满墙留洞厚度保持 200 mm；相邻独立单开门不粘连。"""
    from cad2bim.elements.opening_detector import _snap_to_host_wall, detect_openings_in_view

    doc = ezdxf.new("R2010")
    blk = doc.blocks.new(name="DOR_SYN_900")
    blk.add_lwpolyline([(-450, -30), (450, -30), (450, 30), (-450, 30)], close=True)
    msp = doc.modelspace()
    msp.add_blockref("DOR_SYN_900", (2000.0, 0.0), dxfattribs={"layer": "DOOR"})
    wall = {
        "element_id": "W-1", "category": "wall", "ifc_class": "IfcWall", "storey_id": "F1", "storey_name": "首层",
        "centerline_mm": [[0.0, 0.0], [8000.0, 0.0]],
        "profile_mm": [[0.0, -100.0], [8000.0, -100.0], [8000.0, 100.0], [0.0, 100.0]],
        "thickness_mm": 200.0, "length_mm": 8000.0, "z_bottom_mm": 0.0, "z_top_mm": 3600.0, "provenance": {"handles": []},
    }
    view = {"view_id": "F1", "storey_name": "首层", "bbox_mm": [-500, -500, 9000, 2000]}
    frame = {"transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}
    dw, _ = detect_openings_in_view(doc, view, frame, [wall], 0.0, 3600.0)
    assert len(dw) == 1 and dw[0]["thickness_mm"] == 60.0 and dw[0]["host_thickness_mm"] == 200.0

    # 分层墙体吸附：优先正对宿主墙，不误跳到外扩范围内的其他共线墙
    w_far = dict(wall, element_id="W-FAR", centerline_mm=[[0.0, 10.0], [1000.0, 10.0]],
                 profile_mm=[[0.0, -90.0], [1000.0, -90.0], [1000.0, 110.0], [0.0, 110.0]])
    w_near = dict(wall, element_id="W-NEAR", centerline_mm=[[2000.0, 80.0], [3600.0, 80.0]],
                  profile_mm=[[2000.0, -20.0], [3600.0, -20.0], [3600.0, 180.0], [2000.0, 180.0]])
    from shapely.geometry import Polygon
    from shapely.strtree import STRtree
    wlist = [w_far, w_near]
    wtree = STRtree([Polygon(w["profile_mm"]) for w in wlist])
    _, _, _, _, hid = _snap_to_host_wall(2800.0, 0.0, 0.0, 900.0, 200.0, wlist, wtree, max_dist_mm=500.0)
    assert hid == "W-NEAR"


def test_slab_zero_offset_and_raft_or_pad_footings():
    """合成验证：二层楼板无 -50 mm 偏移；筏板生成 BASESLAB；独基在无基础图时按柱生成 PAD_FOOTING。"""
    from cad2bim.elements.slab_detector import build_approx_slabs_from_walls

    walls = {
        "F1": [{"profile_mm": [[0, 0], [10000, 0], [10000, 200], [0, 200]]}, {"profile_mm": [[0, 6000], [10000, 6000], [10000, 6200], [0, 6200]]}],
        "F2": [{"profile_mm": [[0, 0], [10000, 0], [10000, 200], [0, 200]]}, {"profile_mm": [[0, 6000], [10000, 6000], [10000, 6200], [0, 6200]]}],
    }
    cols = {"F1": [{"profile_mm": [[0, 0], [500, 0], [500, 500], [0, 500]]}]}
    elev_map = {
        "F1": {"storey_id": "F1", "storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 3600.0},
        "F2": {"storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 3600.0, "z_top_mm": 7200.0, "add_top_cap_slab": True},
    }
    raft_slabs = build_approx_slabs_from_walls(
        walls, elev_map, slab_thickness_mm=120.0, columns_by_storey=cols,
        struct_info={"is_raft_foundation": True, "foundation_top_z_mm": -800.0, "raft_thickness_mm": 600.0},
    )
    f2_fl = [s for s in raft_slabs if s["element_id"].startswith("S-F2-FLOOR")][0]
    assert f2_fl["z_top_mm"] == 3600.0
    raft_base = [s for s in raft_slabs if s.get("predefined_type") == "BASESLAB"]
    assert len(raft_base) == 1 and raft_base[0]["z_top_mm"] == -800.0 and raft_base[0]["z_bottom_mm"] == -1400.0

    pad_slabs = build_approx_slabs_from_walls(
        walls, elev_map, slab_thickness_mm=120.0, columns_by_storey=cols,
        struct_info={"is_raft_foundation": False, "foundation_top_z_mm": -1200.0},
    )
    pads = [s for s in pad_slabs if s["ifc_class"] == "IfcFooting"]
    assert len(pads) == 1 and pads[0]["z_top_mm"] == -1200.0 and pads[0]["z_bottom_mm"] == -1950.0


def test_stair_n_plus_1_risers_and_slender_railing_no_window_fp():
    """合成验证：N 踏面按 N+1 踢步均分高差；扶手为 100 mm 高纤细横杆，且无低窗台误报护栏。"""
    from cad2bim.elements.stair_railing_detector import build_stairs_and_railings_across_storeys

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    for i in range(6):
        y = 1000.0 + i * 280.0
        msp.add_line((1000.0, y), (2200.0, y), dxfattribs={"layer": "STAIR"})
        msp.add_line((2400.0, y), (3600.0, y), dxfattribs={"layer": "STAIR"})
    msp.add_text("上", height=200, dxfattribs={"insert": (1600.0, 900.0)})
    # 重叠在墙内的栏杆杂线应被过滤
    msp.add_line((5000.0, 1000.0), (6500.0, 1000.0), dxfattribs={"layer": "RAIL"})
    wall_on_rail = {"profile_mm": [[4800.0, 900.0], [6700.0, 900.0], [6700.0, 1100.0], [4800.0, 1100.0]]}
    floor_entries = [{
        "view": {"view_id": "F1", "bbox_mm": [0, 0, 8000, 6000]},
        "frame": {"transform_2d": ident},
        "storey_id": "F1", "storey_name": "首层",
        "z_bottom_mm": 0.0, "z_top_mm": 3600.0,
        "openings": [{"element_id": "W1", "category": "window", "sill_mm": 200.0, "width_mm": 1800.0, "height_mm": 2200.0, "center_mm": [4000.0, 4000.0], "angle_rad": 0.0}],
        "walls": [wall_on_rail],
    }]
    st_map, _, rl_map = build_stairs_and_railings_across_storeys(doc, floor_entries)
    run1_steps = [s for s in st_map["F1"] if s["element_id"].startswith("ST-F1-1-1-")]
    # n_steps = 5 (6 tread lines -> 5 treads), z_mid = 1800, step_h = 1800 / 6 = 300 -> top tread at 1500
    assert len(run1_steps) == 1 and run1_steps[0]["geometry_type"] == "triangulated_mesh"
    max_zt = max(s["z_top_mm"] for s in run1_steps)
    expected_top = 1800.0 * 5 / 6
    assert abs(max_zt - expected_top) < 2.0
    handrails = [r for r in rl_map["F1"] if r["provenance"]["source_type"] == "stair_inner_sloped_balustrade"]
    outer_rails = [r for r in rl_map["F1"] if r["provenance"]["source_type"] == "stair_outer_sloped_handrail"]
    assert len(handrails) == 2
    assert len(outer_rails) == 2
    for r in handrails:
        assert r["geometry_type"] == "triangulated_mesh"
        assert len(r["vertices_mm"]) == 8 and len(r["faces"]) == 12
        assert abs(r["provenance"]["rail_height_mm"] - 950.0) < 1.0
    for r in outer_rails:
        assert r["geometry_type"] == "triangulated_mesh"
        assert len(r["vertices_mm"]) == 8 and len(r["faces"]) == 12
        assert abs(r["provenance"]["rail_height_mm"] - 950.0) < 1.0
    # 内侧护栏应向梯井间隙方向偏移（两跑内侧 X 坐标位于 2200..2400 间隙内）
    in_xs = sorted(sum(v[0] for v in r["vertices_mm"]) / 8.0 for r in handrails)
    assert 2200.0 < in_xs[0] < in_xs[1] < 2400.0
    assert not any(r["provenance"]["source_type"] == "text_anchored_window_guardrail" for r in rl_map["F1"])
    assert not any(r["provenance"]["source_type"] == "railing_layer_line" for r in rl_map["F1"])


def test_grid_aligner_inlier_ransac_with_expansion_joint():
    """合成验证：变形缝导致个别轴偏移 400 mm 时，RANSAC 内点共识仍可实现 0.000 mm 精确对齐。"""
    from cad2bim.geo.grid_aligner import _align_via_shared_axes

    ref_frame = {
        "global_x_axes_mm": {"1": 0.0, "2": 6000.0, "3": 12000.0, "4": 18000.0, "5": 24000.0, "6": 30000.0},
        "global_y_axes_mm": {"A": 0.0, "B": 6000.0, "C": 12000.0, "D": 18000.0, "E": 24000.0, "F": 30000.0, "G": 36000.0},
        "transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    }
    # 平移 (+100000, +50000)，并给轴 '4' 与 'D' 人为施加 400 mm 变形缝偏移
    v_axes = {"1": 100000.0, "2": 106000.0, "3": 112000.0, "4": 118400.0, "5": 124000.0, "6": 130000.0}
    h_axes = {"A": 50000.0, "B": 56000.0, "C": 62000.0, "D": 68400.0, "E": 74000.0, "F": 80000.0, "G": 86000.0}
    view = {"view_id": "SYN-EJ", "storey_name": "变形缝测试图", "discipline": "struct"}
    spec = {"origin_axes": ["1", "A"], "pos_x_axes": ["1", "2"], "pos_y_axes": ["A", "B"], "axis_spacings": []}
    fr = _align_via_shared_axes(view, v_axes, h_axes, ref_frame, spec)
    assert fr["alignment_mode"] == "shared_axes_inliers_from_F1"
    assert fr["shared_axis_max_err_mm"] == 0.0
    assert fr["shared_axes_used"]["x"] == ["1", "2", "3", "5", "6"]
    assert fr["shared_axes_used"]["y"] == ["A", "B", "C", "E", "F", "G"]


def test_skip_any_enlarged_column_plan_and_beam_struct_drop():
    """合成验证：任意标题的 2:1 放大柱图（短边中位数 ≥950 mm）均被跳过；结构基准降标高规则准确触发。"""
    from cad2bim.elements.column_detector import detect_columns_from_struct
    from cad2bim.views.struct_splitter import extract_beam_struct_drop_mm

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # 标题是“柱结构平面图”（非“柱配筋”）但截面 1200x1200 -> 应跳过
    for cx in (2000.0, 6000.0):
        msp.add_lwpolyline([(cx - 600, 1400), (cx + 600, 1400), (cx + 600, 2600), (cx - 600, 2600)], close=True, dxfattribs={"layer": "S_CL"})
    # 另一张 1:1 梁结构平面图上的 600x600 柱 -> 应作为 F1 兜底保留
    for cx in (22000.0, 26000.0):
        msp.add_lwpolyline([(cx - 300, 1700), (cx + 300, 1700), (cx + 300, 2300), (cx - 300, 2300)], close=True, dxfattribs={"layer": "S_CL"})

    ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    struct_info = {
        "column_plans": [
            {"view_id": "ST-BIG", "bbox_mm": [0, 0, 10000, 10000], "frame": {"transform_2d": ident}, "titles": ["基础顶~5.05m 柱结构平面图"], "target_storey_ids": ["F1"], "is_dedicated_col_plan": True},
            {"view_id": "ST-BEAM", "bbox_mm": [20000, 0, 30000, 10000], "frame": {"transform_2d": ident}, "titles": ["5.05m 梁结构平面图"], "target_storey_ids": ["F2"], "is_dedicated_col_plan": False},
        ]
    }
    elev_map = {
        "F1": {"storey_id": "F1", "storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 5100.0},
        "F2": {"storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 5100.0, "z_top_mm": 9000.0},
    }
    res = detect_columns_from_struct(doc, struct_info, elev_map, {})
    assert "F1" in res and len(res["F1"]) == 2
    assert all(c["provenance"]["view_id"] == "ST-BEAM" for c in res["F1"])

    storeys = [
        {"storey_id": "F1", "elevation_mm": 0.0},
        {"storey_id": "F2", "elevation_mm": 3900.0},
        {"storey_id": "F3", "elevation_mm": 7200.0},
        {"storey_id": "RF", "elevation_mm": 10500.0},
    ]
    txts_with_drop = [
        (0, 0, "除注明外，板面标高均为结构基准楼面标高Hs", "TEXT"),
        (0, 0, "3.800", "DIM"),
        (0, 0, "7.100", "DIM"),
    ]
    txts_no_note = [(0, 0, "3.800", "DIM"), (0, 0, "7.100", "DIM")]
    assert extract_beam_struct_drop_mm(txts_with_drop, storeys) == 100.0
    assert extract_beam_struct_drop_mm(txts_no_note, storeys) == 0.0


def test_vertical_column_continuity_and_beam_drop_fill_exclusion():
    """合成验证：中间层缺失的竖向贯通柱自动补齐；存在轻质填料说明时 beam_drop=0.0。"""
    from cad2bim.elements.column_detector import fill_vertical_column_gaps
    from cad2bim.views.struct_splitter import extract_beam_struct_drop_mm

    elev_map = {
        "F1": {"storey_id": "F1", "storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 4000.0},
        "F2": {"storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 4000.0, "z_top_mm": 8000.0},
        "F3": {"storey_id": "F3", "storey_name": "三层", "z_bottom_mm": 8000.0, "z_top_mm": 12000.0},
    }
    col_prof = [[1000.0, 2000.0], [1500.0, 2000.0], [1500.0, 2500.0], [1000.0, 2500.0]]
    cols = {
        "F1": [{"element_id": "C-F1-1", "storey_id": "F1", "storey_name": "首层", "profile_mm": col_prof, "z_bottom_mm": 0.0, "z_top_mm": 4000.0, "provenance": {}}],
        "F2": [],
        "F3": [{"element_id": "C-F3-1", "storey_id": "F3", "storey_name": "三层", "profile_mm": col_prof, "z_bottom_mm": 8000.0, "z_top_mm": 12000.0, "provenance": {}}],
    }
    filled = fill_vertical_column_gaps(cols, elev_map)
    assert filled == 1 and len(cols["F2"]) == 1
    assert cols["F2"][0]["z_bottom_mm"] == 4000.0 and cols["F2"][0]["z_top_mm"] == 8000.0
    assert cols["F2"][0]["provenance"]["source_type"] == "vertical_continuity_fill"

    storeys = [
        {"storey_id": "F1", "elevation_mm": 0.0},
        {"storey_id": "F2", "elevation_mm": 3900.0},
        {"storey_id": "F3", "elevation_mm": 7800.0},
    ]
    txts_fill_note = [
        (0, 0, "除注明外，板面标高均为结构基准楼面标高H=3.800", "TEXT"),
        (0, 0, "结构标高与建筑不符时用轻质填料填至建筑标高", "TEXT"),
        (0, 0, "3.800", "DIM"),
        (0, 0, "7.700", "DIM"),
    ]
    assert extract_beam_struct_drop_mm(txts_fill_note, storeys) == 0.0


def test_setback_podium_roof_cap_slab():
    """合成验证：二层退台收进后，首层露空裙房翼自动生成 ROOF 屋面盖板。"""
    from cad2bim.elements.slab_detector import build_approx_slabs_from_walls

    walls = {
        "F1": [
            {"profile_mm": [[0, 0], [10000, 0], [10000, 200], [0, 200]]},
            {"profile_mm": [[0, 20000], [10000, 20000], [10000, 20200], [0, 20200]]},
            {"profile_mm": [[0, 0], [200, 0], [200, 20200], [0, 20200]]},
            {"profile_mm": [[9800, 0], [10000, 0], [10000, 20200], [9800, 20200]]},
        ],
        "F2": [
            {"profile_mm": [[0, 0], [10000, 0], [10000, 200], [0, 200]]},
            {"profile_mm": [[0, 8000], [10000, 8000], [10000, 8200], [0, 8200]]},
            {"profile_mm": [[0, 0], [200, 0], [200, 8200], [0, 8200]]},
            {"profile_mm": [[9800, 0], [10000, 0], [10000, 8200], [9800, 8200]]},
        ],
    }
    elev_map = {
        "F1": {"storey_id": "F1", "storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 4000.0},
        "F2": {"storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 4000.0, "z_top_mm": 8000.0},
    }
    slabs = build_approx_slabs_from_walls(walls, elev_map, slab_thickness_mm=120.0)
    roofs = [s for s in slabs if s["element_id"].startswith("S-F1-SETBACK-ROOF")]
    assert len(roofs) == 1
    assert roofs[0]["predefined_type"] == "ROOF" and roofs[0]["z_top_mm"] == 4000.0


def test_triangulated_pitched_roof_ifc_export_and_watertight_readback(tmp_path):
    """合成验证：Delaunay 三维坡屋面导出 IfcTriangulatedFaceSet 并通过水密回读校验。"""
    from shapely.geometry import Polygon
    from cad2bim.elements.slab_detector import build_pitched_roof_from_spots
    from cad2bim.ifc_engine.builder import export_elements_to_ifc
    from cad2bim.ifc_engine.verifier import verify_ifc_independent

    fp = Polygon([[0.0, 0.0], [10000.0, 0.0], [10000.0, 10000.0], [0.0, 10000.0]])
    spots = [
        (0.0, 0.0, 10500.0),
        (10000.0, 0.0, 10500.0),
        (10000.0, 10000.0, 10500.0),
        (0.0, 10000.0, 10500.0),
        (5000.0, 5000.0, 12000.0),
    ]
    roof = build_pitched_roof_from_spots(spots, fp, "ATTIC", "屋顶", top_eave_z_mm=10500.0, roof_thickness_mm=150.0)
    assert roof is not None and roof["ifc_class"] == "IfcRoof" and roof["geometry_type"] == "triangulated_mesh"
    ifc_path = tmp_path / "pitched_roof.ifc"
    export_elements_to_ifc(
        elements=[roof],
        storeys=[{"storey_id": "ATTIC", "storey_name": "屋顶", "elevation_mm": 10500.0}],
        out_ifc_path=ifc_path,
        project_name="SYN_PITCHED",
    )
    rep = verify_ifc_independent(ifc_path, expected_count=1)
    assert rep["failed_element_count"] == 0 and rep["valid_element_count"] == 1
    assert rep["total_watertight_volume_m3"] > 0.0


def test_p01_door_flush_swing_and_block_schedule_sill():
    """合成验证 P0-1：块内门窗表（含多行表头/分列宽高/窗台高/前置丙FM/冲突优选）+ 通道 A 平开门开启侧齐平 + 编号防劫持。"""
    from cad2bim.elements.opening_detector import (
        detect_openings_in_view,
        infer_opening_dims,
        parse_opening_schedule,
    )

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # 1. 嵌套图块内的门窗表（0 层继承 + 多行表头 + 分列宽/高/窗台高 + 冲突行 + 前置丙FM + JYC/ZDM）
    tbl_blk = doc.blocks.new(name="SCHED_BLK_SYN")
    tbl_blk.add_text("门窗表", height=300, dxfattribs={"layer": "0", "insert": (2000.0, 5000.0)})
    tbl_blk.add_text("设计编号", height=220, dxfattribs={"layer": "0", "insert": (1000.0, 4400.0)})
    tbl_blk.add_text("洞口尺寸(mm)", height=220, dxfattribs={"layer": "0", "insert": (3000.0, 4400.0)})
    tbl_blk.add_text("宽", height=200, dxfattribs={"layer": "0", "insert": (2600.0, 4050.0)})
    tbl_blk.add_text("高", height=200, dxfattribs={"layer": "0", "insert": (3800.0, 4050.0)})
    tbl_blk.add_text("窗台高", height=200, dxfattribs={"layer": "0", "insert": (5200.0, 4050.0)})
    # 前置丙FM0617
    tbl_blk.add_text("丙FM0617", height=200, dxfattribs={"layer": "0", "insert": (1000.0, 3500.0)})
    tbl_blk.add_text("600", height=200, dxfattribs={"layer": "0", "insert": (2600.0, 3500.0)})
    tbl_blk.add_text("1700", height=200, dxfattribs={"layer": "0", "insert": (3800.0, 3500.0)})
    # 窗台高 1100 mm 的窗
    tbl_blk.add_text("C1515", height=200, dxfattribs={"layer": "0", "insert": (1000.0, 3000.0)})
    tbl_blk.add_text("1500", height=200, dxfattribs={"layer": "0", "insert": (2600.0, 3000.0)})
    tbl_blk.add_text("1500", height=200, dxfattribs={"layer": "0", "insert": (3800.0, 3000.0)})
    tbl_blk.add_text("1.10", height=200, dxfattribs={"layer": "0", "insert": (5200.0, 3000.0)})
    # 冲突行：FM乙1521 先出现错误 1200X2100，后出现符合国标的 1500X2100
    tbl_blk.add_text("FM乙1521", height=200, dxfattribs={"layer": "0", "insert": (1000.0, 2500.0)})
    tbl_blk.add_text("1200X2100", height=200, dxfattribs={"layer": "0", "insert": (2600.0, 2500.0)})
    tbl_blk.add_text("FM乙1521", height=200, dxfattribs={"layer": "0", "insert": (1000.0, 2000.0)})
    tbl_blk.add_text("1500X2100", height=200, dxfattribs={"layer": "0", "insert": (2600.0, 2000.0)})
    # ZDM1024 与 JYC1
    tbl_blk.add_text("ZDM1024", height=200, dxfattribs={"layer": "0", "insert": (1000.0, 1500.0)})
    tbl_blk.add_text("1000X2400", height=200, dxfattribs={"layer": "0", "insert": (2600.0, 1500.0)})
    tbl_blk.add_text("JYC1", height=200, dxfattribs={"layer": "0", "insert": (1000.0, 1000.0)})
    tbl_blk.add_text("2400X1800", height=200, dxfattribs={"layer": "0", "insert": (2600.0, 1000.0)})
    tbl_blk.add_text("0.90", height=200, dxfattribs={"layer": "0", "insert": (5200.0, 1000.0)})
    msp.add_blockref("SCHED_BLK_SYN", (50000.0, 0.0), dxfattribs={"layer": "TEXT"})

    sched = parse_opening_schedule(doc)
    assert sched["丙FM0617"]["kind"] == "door" and sched["丙FM0617"]["height_mm"] == 1700.0
    assert sched["FM乙1521"]["width_mm"] == 1500.0
    assert sched["ZDM1024"]["kind"] == "door" and sched["ZDM1024"]["height_mm"] == 2400.0
    assert sched["JYC1"]["kind"] == "window" and sched["JYC1"]["sill_mm"] == 900.0
    d_c1515 = infer_opening_dims("C1515", sched, "window", 1500.0, 3600.0)
    assert d_c1515["sill_mm"] == 1100.0 and d_c1515["height_mm"] == 1500.0
    d_fm = infer_opening_dims("丙FM0617", sched, "window", 600.0, 3600.0)
    assert d_fm["kind"] == "door" and d_fm["height_mm"] == 1700.0 and d_fm["sill_mm"] == 0.0

    # 2. 通道 A 平开门 INSERT：开启弧朝 -Y，实体厚 60 mm 贴合 [-100, -40]，留洞 [-100, +100]；
    #    附近 300 mm 处放不匹配宽度 FM乙0820，700 mm 处放匹配宽度 M1022，验证不劫持
    door_blk = doc.blocks.new(name="DOOR_SWING_SYN")
    door_blk.add_line((-500.0, 0.0), (-500.0, -1000.0))
    door_blk.add_arc(center=(-500.0, 0.0), radius=1000.0, start_angle=270.0, end_angle=360.0)
    msp.add_blockref("DOOR_SWING_SYN", (3000.0, 0.0), dxfattribs={"layer": "DOOR", "xscale": 1.0, "yscale": 1.0})
    msp.add_text("FM乙0820", height=200, dxfattribs={"layer": "TEXT", "insert": (3200.0, 200.0)})
    msp.add_text("M1022", height=200, dxfattribs={"layer": "TEXT", "insert": (3600.0, -300.0)})

    wall = {
        "element_id": "W-P01-1", "category": "wall", "ifc_class": "IfcWall", "storey_id": "F1", "storey_name": "首层",
        "centerline_mm": [[0.0, 0.0], [8000.0, 0.0]],
        "profile_mm": [[0.0, -100.0], [8000.0, -100.0], [8000.0, 100.0], [0.0, 100.0]],
        "thickness_mm": 200.0, "length_mm": 8000.0, "z_bottom_mm": 0.0, "z_top_mm": 3600.0, "provenance": {"handles": []},
    }
    view = {"view_id": "F1", "storey_name": "首层", "bbox_mm": [-500.0, -1500.0, 9000.0, 1500.0]}
    frame = {"transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}
    dw, _ = detect_openings_in_view(doc, view, frame, [wall], 0.0, 3600.0, schedule=sched)
    assert len(dw) == 1
    d0 = dw[0]
    assert d0["provenance"]["code"] == "M1022"
    assert d0["thickness_mm"] == 60.0 and d0["host_thickness_mm"] == 200.0
    ys_body = [p[1] for p in d0["profile_mm"]]
    ys_void = [p[1] for p in d0["void_profile_mm"]]
    assert min(ys_body) >= -101.0 and max(ys_body) <= -39.0
    assert min(ys_void) <= -99.0 and max(ys_void) >= 99.0
    assert abs(rep["global_bbox_max_mm"][2] - 12000.0) < 2.0


def test_basement_raft_foundation_and_penthouse_roof_cap():
    """合成验证：地下室板面标高 -4.800 正确识别为筏板基础；高标高梁组自动生成小屋面盖板。"""
    from cad2bim.elements.slab_detector import build_approx_slabs_from_walls
    from cad2bim.views.struct_splitter import extract_foundation_top_info

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_text("板面标高:-4.800", height=250, dxfattribs={"insert": (0.0, 0.0)})
    msp.add_text("筏板范围内的独基顶标高同筏板板面", height=250, dxfattribs={"insert": (0.0, 1000.0)})
    zf, is_raft = extract_foundation_top_info(doc, lowest_storey_z_mm=-4500.0)
    assert zf == -4800.0 and is_raft is True

    elev_map = {
        "F1": {"storey_id": "F1", "storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 4000.0},
        "RF": {"storey_id": "RF", "storey_name": "屋面", "z_bottom_mm": 18600.0, "z_top_mm": 20100.0},
    }
    hi_beams = {
        "RF": [
            {"profile_mm": [[0, 0], [6000, 0], [6000, 200], [0, 200]], "z_top_mm": 20400.0},
            {"profile_mm": [[0, 5800], [6000, 5800], [6000, 6000], [0, 6000]], "z_top_mm": 20400.0},
            {"profile_mm": [[0, 0], [200, 0], [200, 6000], [0, 6000]], "z_top_mm": 20400.0},
            {"profile_mm": [[5800, 0], [6000, 0], [6000, 6000], [5800, 6000]], "z_top_mm": 20400.0},
        ]
    }
    slabs = build_approx_slabs_from_walls({}, elev_map, slab_thickness_mm=120.0, beams_by_storey=hi_beams)
    ph = [s for s in slabs if s["element_id"].startswith("S-PENTHOUSE-ROOF-")]
    assert len(ph) == 1 and ph[0]["predefined_type"] == "ROOF" and ph[0]["z_top_mm"] == 20400.0


def test_straight_skeleton_pitched_roof_facets_watertight(tmp_path):
    """合成验证：四坡攒尖/歇山屋顶矢量坡线 -> 4 块水密平面 IfcRoof 导出并通过回读校验。"""
    from cad2bim.elements.slab_detector import build_pitched_roof_from_facets
    from cad2bim.ifc_engine.builder import export_elements_to_ifc
    from cad2bim.ifc_engine.verifier import verify_ifc_independent

    # 12m x 8m 四坡屋顶：屋脊 (4,4)->(8,4)，坡度 = 1.6 / 4.0 = 0.40
    roof_lines = [
        ((0.0, 0.0), (12000.0, 0.0)),
        ((12000.0, 0.0), (12000.0, 8000.0)),
        ((12000.0, 8000.0), (0.0, 8000.0)),
        ((0.0, 8000.0), (0.0, 0.0)),
        ((4000.0, 4000.0), (8000.0, 4000.0)),
        ((0.0, 0.0), (4000.0, 4000.0)),
        ((0.0, 8000.0), (4000.0, 4000.0)),
        ((12000.0, 0.0), (8000.0, 4000.0)),
        ((12000.0, 8000.0), (8000.0, 4000.0)),
    ]
    spots = [(6000.0, 4000.0, 12100.0), (0.0, 0.0, 10500.0), (12000.0, 8000.0, 10500.0)]
    facets = build_pitched_roof_from_facets(roof_lines, spots, "ATTIC", "屋顶", top_eave_z_mm=10500.0, roof_thickness_mm=220.0)
    assert len(facets) == 4
    ifc_path = tmp_path / "hip_roof.ifc"
    export_elements_to_ifc(
        elements=facets,
        storeys=[{"storey_id": "ATTIC", "storey_name": "屋顶", "elevation_mm": 10500.0}],
        out_ifc_path=ifc_path,
        project_name="SYN_HIP",
    )
    rep = verify_ifc_independent(ifc_path, expected_count=4)
    assert rep["failed_element_count"] == 0 and rep["valid_element_count"] == 4
    assert rep["total_watertight_volume_m3"] > 0.0


def test_p01_door_flush_swing_and_block_schedule_sill():
    """合成验证 P0-1：块内门窗表（含多行表头/分列宽高/窗台高/前置丙FM/冲突优选）+ 通道 A 平开门开启侧齐平 + 编号防劫持。"""
    from cad2bim.elements.opening_detector import (
        detect_openings_in_view,
        infer_opening_dims,
        parse_opening_schedule,
    )

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # 1. 嵌套图块内的门窗表（0 层继承 + 多行表头 + 分列宽/高/窗台高 + 冲突行 + 前置丙FM + JYC/ZDM）
    tbl_blk = doc.blocks.new(name="SCHED_BLK_SYN")
    tbl_blk.add_text("门窗表", height=300, dxfattribs={"layer": "0", "insert": (2000.0, 5000.0)})
    tbl_blk.add_text("设计编号", height=220, dxfattribs={"layer": "0", "insert": (1000.0, 4400.0)})
    tbl_blk.add_text("洞口尺寸(mm)", height=220, dxfattribs={"layer": "0", "insert": (3000.0, 4400.0)})
    tbl_blk.add_text("宽", height=200, dxfattribs={"layer": "0", "insert": (2600.0, 4050.0)})
    tbl_blk.add_text("高", height=200, dxfattribs={"layer": "0", "insert": (3800.0, 4050.0)})
    tbl_blk.add_text("窗台高", height=200, dxfattribs={"layer": "0", "insert": (5200.0, 4050.0)})
    # 前置丙FM0617
    tbl_blk.add_text("丙FM0617", height=200, dxfattribs={"layer": "0", "insert": (1000.0, 3500.0)})
    tbl_blk.add_text("600", height=200, dxfattribs={"layer": "0", "insert": (2600.0, 3500.0)})
    tbl_blk.add_text("1700", height=200, dxfattribs={"layer": "0", "insert": (3800.0, 3500.0)})
    # 窗台高 1100 mm 的窗
    tbl_blk.add_text("C1515", height=200, dxfattribs={"layer": "0", "insert": (1000.0, 3000.0)})
    tbl_blk.add_text("1500", height=200, dxfattribs={"layer": "0", "insert": (2600.0, 3000.0)})
    tbl_blk.add_text("1500", height=200, dxfattribs={"layer": "0", "insert": (3800.0, 3000.0)})
    tbl_blk.add_text("1.10", height=200, dxfattribs={"layer": "0", "insert": (5200.0, 3000.0)})
    # 冲突行：FM乙1521 先出现错误 1200X2100，后出现符合国标的 1500X2100
    tbl_blk.add_text("FM乙1521", height=200, dxfattribs={"layer": "0", "insert": (1000.0, 2500.0)})
    tbl_blk.add_text("1200X2100", height=200, dxfattribs={"layer": "0", "insert": (2600.0, 2500.0)})
    tbl_blk.add_text("FM乙1521", height=200, dxfattribs={"layer": "0", "insert": (1000.0, 2000.0)})
    tbl_blk.add_text("1500X2100", height=200, dxfattribs={"layer": "0", "insert": (2600.0, 2000.0)})
    # ZDM1024 与 JYC1
    tbl_blk.add_text("ZDM1024", height=200, dxfattribs={"layer": "0", "insert": (1000.0, 1500.0)})
    tbl_blk.add_text("1000X2400", height=200, dxfattribs={"layer": "0", "insert": (2600.0, 1500.0)})
    tbl_blk.add_text("JYC1", height=200, dxfattribs={"layer": "0", "insert": (1000.0, 1000.0)})
    tbl_blk.add_text("2400X1800", height=200, dxfattribs={"layer": "0", "insert": (2600.0, 1000.0)})
    tbl_blk.add_text("0.90", height=200, dxfattribs={"layer": "0", "insert": (5200.0, 1000.0)})
    msp.add_blockref("SCHED_BLK_SYN", (50000.0, 0.0), dxfattribs={"layer": "TEXT"})

    sched = parse_opening_schedule(doc)
    assert sched["丙FM0617"]["kind"] == "door" and sched["丙FM0617"]["height_mm"] == 1700.0
    assert sched["FM乙1521"]["width_mm"] == 1500.0
    assert sched["ZDM1024"]["kind"] == "door" and sched["ZDM1024"]["height_mm"] == 2400.0
    assert sched["JYC1"]["kind"] == "window" and sched["JYC1"]["sill_mm"] == 900.0
    d_c1515 = infer_opening_dims("C1515", sched, "window", 1500.0, 3600.0)
    assert d_c1515["sill_mm"] == 1100.0 and d_c1515["height_mm"] == 1500.0
    d_fm = infer_opening_dims("丙FM0617", sched, "window", 600.0, 3600.0)
    assert d_fm["kind"] == "door" and d_fm["height_mm"] == 1700.0 and d_fm["sill_mm"] == 0.0

    # 2. 通道 A 平开门 INSERT：开启弧朝 -Y，实体厚 60 mm 贴合 [-100, -40]，留洞 [-100, +100]；
    #    附近 300 mm 处放不匹配宽度 FM乙0820，700 mm 处放匹配宽度 M1022，验证不劫持
    door_blk = doc.blocks.new(name="DOOR_SWING_SYN")
    door_blk.add_line((-500.0, 0.0), (-500.0, -1000.0))
    door_blk.add_arc(center=(-500.0, 0.0), radius=1000.0, start_angle=270.0, end_angle=360.0)
    msp.add_blockref("DOOR_SWING_SYN", (3000.0, 0.0), dxfattribs={"layer": "DOOR", "xscale": 1.0, "yscale": 1.0})
    msp.add_text("FM乙0820", height=200, dxfattribs={"layer": "TEXT", "insert": (3200.0, 200.0)})
    msp.add_text("M1022", height=200, dxfattribs={"layer": "TEXT", "insert": (3600.0, -300.0)})

    wall = {
        "element_id": "W-P01-1", "category": "wall", "ifc_class": "IfcWall", "storey_id": "F1", "storey_name": "首层",
        "centerline_mm": [[0.0, 0.0], [8000.0, 0.0]],
        "profile_mm": [[0.0, -100.0], [8000.0, -100.0], [8000.0, 100.0], [0.0, 100.0]],
        "thickness_mm": 200.0, "length_mm": 8000.0, "z_bottom_mm": 0.0, "z_top_mm": 3600.0, "provenance": {"handles": []},
    }
    view = {"view_id": "F1", "storey_name": "首层", "bbox_mm": [-500.0, -1500.0, 9000.0, 1500.0]}
    frame = {"transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}
    dw, _ = detect_openings_in_view(doc, view, frame, [wall], 0.0, 3600.0, schedule=sched)
    assert len(dw) == 1
    d0 = dw[0]
    assert d0["provenance"]["code"] == "M1022"
    assert d0["thickness_mm"] == 60.0 and d0["host_thickness_mm"] == 200.0
    ys_body = [p[1] for p in d0["profile_mm"]]
    ys_void = [p[1] for p in d0["void_profile_mm"]]
    assert min(ys_body) >= -101.0 and max(ys_body) <= -39.0
    assert min(ys_void) <= -99.0 and max(ys_void) >= 99.0
    assert abs(rep["global_bbox_max_mm"][2] - 12100.0) < 2.0


def test_axis_vote_winner_and_reject_mirror_shared_axes():
    """合成验证：同轴号冲突按(票数, 线段数)胜出；共享轴对齐拒绝镜像翻转与双轴不足。"""
    from cad2bim.exceptions import InvalidGeometryError
    from cad2bim.geo.grid_aligner import _align_via_shared_axes, _extract_axes_in_view

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # 主 D 轴位于 Y=20300（2 条长线段 + 2 个气泡）
    msp.add_line((0.0, 20300.0), (10000.0, 20300.0), dxfattribs={"layer": "AXIS"})
    msp.add_line((10000.0, 20300.0), (20000.0, 20300.0), dxfattribs={"layer": "AXIS"})
    for bx in (0.0, 20000.0):
        msp.add_circle((bx, 20300.0), radius=400.0, dxfattribs={"layer": "AXIS"})
        msp.add_text("D", height=300.0, dxfattribs={"layer": "AXIS_TEXT", "insert": (bx - 50.0, 20300.0)})
    # 偏移杂线也标为 D 位于 Y=19900（仅 1 条线 + 1 个气泡，且在列表更后遍历）
    msp.add_line((0.0, 19900.0), (8000.0, 19900.0), dxfattribs={"layer": "AXIS"})
    msp.add_circle((8500.0, 19900.0), radius=400.0, dxfattribs={"layer": "AXIS"})
    msp.add_text("D", height=300.0, dxfattribs={"layer": "AXIS_TEXT", "insert": (8450.0, 19900.0)})

    _, h_axes = _extract_axes_in_view(doc, [-1000.0, 18000.0, 22000.0, 22000.0])
    assert h_axes["D"] == 20300.0

    # 镜像翻转应被拒绝
    ref_frame = {
        "global_x_axes_mm": {"1": 0.0, "2": 6000.0},
        "global_y_axes_mm": {"A": 0.0, "B": 5000.0},
        "transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    }
    view = {"view_id": "SYN-MIR", "storey_name": "镜像测试", "discipline": "struct"}
    spec = {"origin_axes": ["1", "A"], "pos_x_axes": ["1", "2"], "pos_y_axes": ["A", "B"], "axis_spacings": []}
    with pytest.raises(InvalidGeometryError):
        _align_via_shared_axes(view, {"1": 6000.0, "2": 0.0}, {"A": 0.0, "B": 5000.0}, ref_frame, spec)


def test_struct_vertical_split_vertical_elem_title_and_exact_drop_z():
    """合成验证：竖向双拼结构图拆分、‘竖向构件’标高范围解析、标题 -50mm 精确降标高保留。"""
    from cad2bim.elements.beam_detector import detect_beams_from_struct
    from cad2bim.views.struct_splitter import _infer_target_storeys_and_explicit_z, detect_and_align_struct_views

    storeys = [
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
        {"storey_id": "F2", "storey_name": "二层", "elevation_mm": 3900.0},
        {"storey_id": "F3", "storey_name": "三层", "elevation_mm": 7800.0},
        {"storey_id": "F4", "storey_name": "四层", "elevation_mm": 11700.0},
        {"storey_id": "F5", "storey_name": "五层", "elevation_mm": 16500.0},
    ]
    sids_v, _ = _infer_target_storeys_and_explicit_z(
        ["竖向构件平面布置图3 除注明外，标高范围：7.750~11.650"], storeys, is_col_only=True
    )
    assert sids_v == ["F3"]
    sids_d, ez_d = _infer_target_storeys_and_explicit_z(["-0.05m 系梁结构平面图"], storeys)
    assert sids_d == ["F1"] and ez_d is None

    # 竖向双拼图框测试
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (30000, 0), (30000, 50000), (0, 50000)], close=True, dxfattribs={"layer": "TK"})

    def _add_mini_plan(y_off: float, title: str):
        for gx in (5000.0, 15000.0, 25000.0):
            msp.add_line((gx, y_off + 5000.0), (gx, y_off + 18000.0), dxfattribs={"layer": "AXIS"})
        for gy, lbl in [(y_off + 6000.0, "A"), (y_off + 16000.0, "B")]:
            msp.add_line((3000.0, gy), (27000.0, gy), dxfattribs={"layer": "AXIS"})
            msp.add_circle((2500.0, gy), radius=400.0, dxfattribs={"layer": "AXIS"})
            msp.add_text(lbl, height=300.0, dxfattribs={"layer": "AXIS_TEXT", "insert": (2450.0, gy)})
        for gx, lbl in [(5000.0, "1"), (15000.0, "2"), (25000.0, "3")]:
            msp.add_circle((gx, y_off + 4500.0), radius=400.0, dxfattribs={"layer": "AXIS"})
            msp.add_text(lbl, height=300.0, dxfattribs={"layer": "AXIS_TEXT", "insert": (gx - 50.0, y_off + 4500.0)})
        # 双线梁（两条完整梁满足 struct_splitter 最小图元数 ≥4）
        msp.add_line((5000.0, y_off + 6000.0), (15000.0, y_off + 6000.0), dxfattribs={"layer": "S_BEAM"})
        msp.add_line((5000.0, y_off + 6250.0), (15000.0, y_off + 6250.0), dxfattribs={"layer": "S_BEAM"})
        msp.add_line((15000.0, y_off + 16000.0), (25000.0, y_off + 16000.0), dxfattribs={"layer": "S_BEAM"})
        msp.add_line((15000.0, y_off + 16250.0), (25000.0, y_off + 16250.0), dxfattribs={"layer": "S_BEAM"})
        msp.add_text("KL1(1) 250x500", height=250.0, dxfattribs={"layer": "S_BEAM_TEXT", "insert": (9000.0, y_off + 6500.0)})
        msp.add_text(title, height=500.0, dxfattribs={"layer": "DIM_SYMB", "insert": (10000.0, y_off + 2000.0)})

    _add_mini_plan(0.0, "-0.05m 梁结构平面图")
    _add_mini_plan(24000.0, "3.85m 梁结构平面图")

    spec = {
        "origin_axes": ["1", "A"],
        "pos_x_axes": ["1", "2"],
        "pos_y_axes": ["A", "B"],
        "axis_spacings_mm": [{"from_axis": "1", "to_axis": "2", "distance_mm": 10000.0}],
    }
    sinfo = detect_and_align_struct_views(doc, None, storeys, spec)
    assert len(sinfo["beam_plans"]) == 2
    elev_map = {
        "F1": {"storey_id": "F1", "storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 3900.0},
        "F2": {"storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 3900.0, "z_top_mm": 7800.0},
    }
    beams = detect_beams_from_struct(doc, sinfo, elev_map)
    z_tops = sorted({round(b["z_top_mm"], 1) for b in beams})
    assert z_tops == [0.0, 3900.0]


def test_snap_to_host_wall_wide_broken_wall_gap():
    """合成验证：2400 mm 宽断墙洞口中心可跨两侧缺口吸附到宿主墙中线 y=0。"""
    from shapely.geometry import Polygon
    from shapely.strtree import STRtree
    from cad2bim.elements.opening_detector import _snap_to_host_wall

    walls = [
        {
            "element_id": "W-L",
            "centerline_mm": [[0.0, 0.0], [1000.0, 0.0]],
            "profile_mm": [[0.0, -100.0], [1000.0, -100.0], [1000.0, 100.0], [0.0, 100.0]],
            "thickness_mm": 200.0,
        },
        {
            "element_id": "W-R",
            "centerline_mm": [[3400.0, 0.0], [5000.0, 0.0]],
            "profile_mm": [[3400.0, -100.0], [5000.0, -100.0], [5000.0, 100.0], [3400.0, 100.0]],
            "thickness_mm": 200.0,
        },
    ]
    tree = STRtree([Polygon(w["profile_mm"]) for w in walls])
    scx, scy, sang, sthick, host_id = _snap_to_host_wall(
        2200.0, 40.0, 0.0, 2400.0, 150.0, walls, tree, max_dist_mm=500.0
    )
    assert host_id in ("W-L", "W-R")
    assert abs(scy - 0.0) < 1e-3 and sthick == 200.0


def test_dxf_utils_layer_zero_inheritance_in_block():
    """合成验证：INSERT 位于 S_BEAM 且子图元在 0 层时，展开后继承父级图层 S_BEAM。"""
    from cad2bim.views.dxf_utils import iter_filtered_entities

    doc = ezdxf.new("R2010")
    blk = doc.blocks.new(name="BLK_BEAM_ZERO")
    blk.add_line((0.0, 0.0), (5000.0, 0.0), dxfattribs={"layer": "0"})
    blk.add_line((0.0, 250.0), (5000.0, 250.0), dxfattribs={"layer": "0"})
    doc.modelspace().add_blockref("BLK_BEAM_ZERO", (1000.0, 2000.0), dxfattribs={"layer": "S_BEAM"})

    lines = [e for e in iter_filtered_entities(doc, lambda ly: "BEAM" in ly.upper()) if e.dxftype() == "LINE"]
    assert len(lines) == 2
    assert all(e.dxf.layer == "S_BEAM" for e in lines)


def test_struct_asymmetric_grid_gap_split_and_stamp_exclusion():
    """合成验证：非对称竖向双拼图按轴网空隙切分、过滤右下角图签并左拼基线标高。"""
    from cad2bim.views.struct_splitter import _in_title_stamp, _join_baseline_titles, _split_multi_plan_sheet

    bbox = (0.0, 0.0, 60000.0, 60000.0)
    # 右下角图签应被识别
    assert _in_title_stamp(55000.0, 5000.0, "TK", bbox) is True
    assert _in_title_stamp(25000.0, 5000.0, "DIM_SYMB", bbox) is False

    frame_items = [
        (10000.0, 2000.0, "28.45m", "DIM_SYMB", 500.0),
        (13000.0, 2020.0, "梁结构平面图", "DIM_SYMB", 500.0),
        (10000.0, 22000.0, "31.95m", "DIM_SYMB", 500.0),
        (13000.0, 22200.0, "梁结构平面图", "DIM_SYMB", 500.0),
        (55000.0, 5000.0, "图名 屋面层梁结构平面图", "TK", 400.0),
    ]
    joined = _join_baseline_titles(frame_items, bbox)
    titles_txt = [t for _, _, t in joined]
    assert "28.45m 梁结构平面图" in titles_txt
    assert "31.95m 梁结构平面图" in titles_txt
    assert not any("图名" in t for t in titles_txt)

    v_xs = [5000.0, 15000.0, 25000.0]
    h_ys = [5000.0, 15000.0, 25000.0, 45000.0]
    grid_mids = [(x, 10000.0) for x in v_xs] + [(x, 35000.0) for x in v_xs] + [(15000.0, y) for y in h_ys]
    split = _split_multi_plan_sheet(bbox, "TK", joined, v_xs, h_ys, grid_mids, [])
    assert split is not None and len(split) == 2
    sub_ys = sorted([(round(f[1]), round(f[3])) for f in split])
    # 下框覆盖 0..20000，上框覆盖 20000..60000（切在 15000 和 25000 的轴网空隙中点 20000）
    assert sub_ys[0] == (0, 20000) and sub_ys[1] == (20000, 60000)


def test_struct_label_free_grid_shift_alignment():
    """合成验证：无轴号气泡的结构图仅靠轴距平移直方图与 F1 精确对齐（残差 ≤1 mm）。"""
    from cad2bim.views.struct_splitter import _try_grid_shift_alignment

    arch_f1 = {
        "global_x_axes_mm": {"1": 0.0, "2": 6000.0, "3": 15000.0, "4": 24000.0},
        "global_y_axes_mm": {"A": 0.0, "B": 5000.0, "C": 12000.0},
        "transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    }
    # 局部图平移 (+100000, +50000) 且省略 1 轴
    v_xs = [106000.0, 115000.0, 124000.0]
    h_ys = [50000.0, 55000.0, 62000.0]
    fr = _try_grid_shift_alignment({"view_id": "SYN-GS", "storey_name": "无轴号测试"}, v_xs, h_ys, arch_f1)
    assert fr is not None
    assert fr["alignment_mode"] == "grid_shift_from_F1"
    assert fr["shared_axis_max_err_mm"] <= 1.0
    m = fr["transform_2d"]
    assert abs(m[0][2] + 100000.0) <= 1.0 and abs(m[1][2] + 50000.0) <= 1.0


def test_join_baseline_titles_ignores_numbered_notes_and_small_callouts():
    """合成验证：编号说明、详注及显著小字号标注不会误触发多拼图切分。"""
    from cad2bim.views.struct_splitter import _join_baseline_titles, _split_multi_plan_sheet

    # 场景 1：单张图含主标题 (h=1000) 与编号小字说明 (h=400)，不得切分为双拼图
    bbox1 = (0.0, 0.0, 84000.0, 42000.0)
    items1 = [
        (50400.0, 8800.0, "标高4.200~标高15.000柱配筋平面图", "TEXT", 1000.0),
        (3400.0, 4200.0, "1.柱位置见平面图标注。", "TEXT", 400.0),
    ]
    joined1 = _join_baseline_titles(items1, bbox1)
    assert [t for _, _, t in joined1] == ["标高4.200~标高15.000柱配筋平面图"]
    assert _split_multi_plan_sheet(
        bbox1, "TK", joined1,
        [10000.0, 20000.0, 60000.0, 70000.0], [10000.0, 25000.0],
        [(15000.0, 15000.0)] * 4 + [(65000.0, 15000.0)] * 4, [],
    ) is None

    # 场景 2：双拼图含 2 个主标题 (h=1020) 与 1 个小字“详”注引出 (h=772)，仅保留 2 个主标题
    bbox2 = (0.0, 0.0, 126100.0, 59400.0)
    items2 = [
        (36000.0, 9500.0, "基础顶 ~5.05m 柱结构平面图", "DIM_SYMB", 1020.0),
        (98000.0, 9500.0, "5.05~13.55m 柱结构平面图", "DIM_SYMB", 1020.0),
        (60000.0, 38000.0, "详出屋面结构平面图", "DIM_SYMB", 772.0),
    ]
    joined2 = _join_baseline_titles(items2, bbox2)
    assert sorted(t for _, _, t in joined2) == sorted([
        "基础顶 ~5.05m 柱结构平面图",
        "5.05~13.55m 柱结构平面图",
    ])


def test_railing_sloped_prism_hdrl_and_text_guardrail_watertight(tmp_path):
    """合成验证：水密斜棱柱双侧扶手 + 墙体锚定平台 U 形护栏（远墙 >1950mm 拒绝误建）+ HDRL 块内 0 层继承双线合并 + 禁用虚拟窗中线误报。"""
    from cad2bim.elements.stair_railing_detector import build_stairs_and_railings_across_storeys
    from cad2bim.ifc_engine.builder import export_elements_to_ifc
    from cad2bim.ifc_engine.verifier import verify_ifc_independent

    doc = ezdxf.new("R2010")
    # 含 0 层平行双线的 HDRL 块（紧贴外窗 W-HDRL）
    blk = doc.blocks.new(name="BLK_HDRL_WIN")
    blk.add_line((0.0, -25.0), (1600.0, -25.0), dxfattribs={"layer": "0"})
    blk.add_line((0.0, 25.0), (1600.0, 25.0), dxfattribs={"layer": "0"})

    msp = doc.modelspace()
    ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    # 双跑楼梯（每跑 6 条踏步线 -> 5 踏面），上行 +Y
    for i in range(6):
        y = 1000.0 + i * 280.0
        msp.add_line((1000.0, y), (2200.0, y), dxfattribs={"layer": "STAIR"})
        msp.add_line((2400.0, y), (3600.0, y), dxfattribs={"layer": "STAIR"})
    msp.add_text("上", height=200.0, dxfattribs={"insert": (1600.0, 900.0)})
    # 楼梯井内的平面 `栏杆` 投影线应被通道 A 跳过
    msp.add_line((2200.0, 1100.0), (2200.0, 2300.0), dxfattribs={"layer": "栏杆"})
    # 非窗洞旁 400 mm 短杂线应被通道 A 跳过
    msp.add_line((7000.0, 3000.0), (7400.0, 3000.0), dxfattribs={"layer": "RAIL"})
    # 紧贴 W-HDRL 的 A-Hdrl 块（应保留且合并为 1 条中心线，不被墙过滤误杀）
    msp.add_blockref("BLK_HDRL_WIN", (5000.0, 0.0), dxfattribs={"layer": "A-Hdrl"})
    # 视图内短文字 `护窗栏杆` + 注释高度 `护窗栏杆，高1100mm`（不应虚构无显式线支撑的窗中线栏杆）
    msp.add_text("护窗栏杆", height=200.0, dxfattribs={"insert": (8000.0, 500.0)})
    msp.add_text("护窗栏杆，高1100mm", height=200.0, dxfattribs={"insert": (15000.0, 500.0)})

    walls = [
        # 楼梯间外侧封堵后墙（距离 n_end=2400 为 1400 mm，在 850..1950 mm 内）
        {
            "element_id": "W-BACK",
            "centerline_mm": [[800.0, 3800.0], [3800.0, 3800.0]],
            "profile_mm": [[800.0, 3700.0], [3800.0, 3700.0], [3800.0, 3900.0], [800.0, 3900.0]],
            "thickness_mm": 200.0,
        },
        # 承载两扇低窗的外墙
        {
            "element_id": "W-SOUTH",
            "centerline_mm": [[0.0, 0.0], [12000.0, 0.0]],
            "profile_mm": [[0.0, -100.0], [12000.0, -100.0], [12000.0, 100.0], [0.0, 100.0]],
            "thickness_mm": 200.0,
        },
    ]
    openings = [
        {
            "element_id": "W-HDRL",
            "category": "window",
            "ifc_class": "IfcWindow",
            "center_mm": [5800.0, 0.0],
            "angle_rad": 0.0,
            "width_mm": 1600.0,
            "height_mm": 2200.0,
            "z_bottom_mm": 3900.0,
            "z_top_mm": 6100.0,
            "profile_mm": [[5000.0, -100.0], [6600.0, -100.0], [6600.0, 100.0], [5000.0, 100.0]],
            "provenance": {
                "handles": ["H1"],
                "field_evidence": {"sill_height_mm": {"status": "verified", "tier": "T1", "source": "opening_schedule"}},
            },
        },
        {
            "element_id": "W-TEXT",
            "category": "window",
            "ifc_class": "IfcWindow",
            "center_mm": [8800.0, 0.0],
            "angle_rad": 0.0,
            "width_mm": 1800.0,
            "height_mm": 2200.0,
            "z_bottom_mm": 3900.0,
            "z_top_mm": 6100.0,
            "profile_mm": [[7900.0, -100.0], [9700.0, -100.0], [9700.0, 100.0], [7900.0, 100.0]],
            "provenance": {
                "handles": ["H2"],
                "field_evidence": {"sill_height_mm": {"status": "verified", "tier": "T1", "source": "opening_schedule"}},
            },
        },
        {
            "element_id": "W-HIGH",
            "category": "window",
            "ifc_class": "IfcWindow",
            "center_mm": [11000.0, 0.0],
            "angle_rad": 0.0,
            "width_mm": 1200.0,
            "height_mm": 1500.0,
            "z_bottom_mm": 4500.0,
            "z_top_mm": 6000.0,
            "profile_mm": [[10400.0, -100.0], [11600.0, -100.0], [11600.0, 100.0], [10400.0, 100.0]],
            "provenance": {
                "handles": ["H3"],
                "field_evidence": {"sill_height_mm": {"status": "verified", "tier": "T1", "source": "opening_schedule"}},
            },
        },
    ]
    floor_entries = [{
        "view": {"view_id": "F2", "bbox_mm": [-500.0, -500.0, 13000.0, 5000.0]},
        "frame": {"transform_2d": ident},
        "storey_id": "F2",
        "storey_name": "二层",
        "z_bottom_mm": 3600.0,
        "z_top_mm": 7200.0,
        "openings": openings,
        "walls": walls,
    }]

    _, _, rl_map = build_stairs_and_railings_across_storeys(doc, floor_entries)
    rails = rl_map["F2"]
    by_src = {}
    for r in rails:
        st = r["provenance"]["source_type"]
        by_src.setdefault(st, []).append(r)

    # 1. 内(950mm)/外(950mm完整护栏)水密斜棱柱 + 平台内侧与外圈 U 形（2 侧 + 1 后）
    assert len(by_src.get("stair_inner_sloped_balustrade", [])) == 2
    assert len(by_src.get("stair_outer_sloped_handrail", [])) == 2
    assert all(abs(r["provenance"]["rail_height_mm"] - 950.0) < 1.0 for r in by_src["stair_outer_sloped_handrail"])
    assert len(by_src.get("stair_landing_balustrade", [])) == 1
    assert len(by_src.get("stair_outer_landing_side", [])) == 2
    assert len(by_src.get("stair_outer_landing_back", [])) == 1

    # 2. A-Hdrl 块内 0 层继承双线合并为 1 件（高 1100 mm）；楼梯井内平面投影线与 400mm 短杂线均已跳过
    layer_rails = by_src.get("railing_layer_line", [])
    assert len(layer_rails) == 1
    assert layer_rails[0]["provenance"]["double_line_merged"] is True
    assert abs((layer_rails[0]["z_top_mm"] - layer_rails[0]["z_bottom_mm"]) - 1100.0) < 1.0

    # 3. 视图内短文字 `护窗栏杆` 仅对未覆盖的低窗台窗（W-TEXT, sill=300）补建护窗栏杆，不重复 W-HDRL 且不误加高窗台 W-HIGH
    wg_rails = by_src.get("text_anchored_window_guardrail", [])
    assert len(wg_rails) == 1
    assert wg_rails[0]["host_id"] == "W-TEXT"

    # 4. 远墙（距离 2200 mm > 1950 mm）不会触发误建平台外圈 U 形护栏
    far_walls = [dict(walls[0], centerline_mm=[[800.0, 4600.0], [3800.0, 4600.0]],
                      profile_mm=[[800.0, 4500.0], [3800.0, 4500.0], [3800.0, 4700.0], [800.0, 4700.0]])]
    far_entry = [dict(floor_entries[0], walls=far_walls)]
    _, _, rl_far = build_stairs_and_railings_across_storeys(doc, far_entry)
    assert not any(r["provenance"]["source_type"] in ("stair_outer_landing_side", "stair_outer_landing_back") for r in rl_far["F2"])

    # 5. 全部栏杆导出 IFC4 并经独立水密回读校验
    ifc_path = tmp_path / "syn_railings.ifc"
    export_elements_to_ifc(
        elements=rails,
        storeys=[{"storey_id": "F2", "storey_name": "二层", "elevation_mm": 3600.0}],
        out_ifc_path=ifc_path,
        project_name="SYN_RAILING",
    )
    rep = verify_ifc_independent(ifc_path, expected_count=len(rails))
    assert rep["failed_element_count"] == 0
    assert rep["valid_element_count"] == len(rails)
    assert rep["count_matches_expected"] is True
    assert rep["total_watertight_volume_m3"] > 0.0


def test_p01_door_flush_swing_and_block_schedule_sill():
    """合成验证 P0-1：块内门窗表（含多行表头/分列宽高/窗台高/前置丙FM/冲突优选）+ 通道 A 平开门开启侧齐平 + 编号防劫持。"""
    from cad2bim.elements.opening_detector import (
        detect_openings_in_view,
        infer_opening_dims,
        parse_opening_schedule,
    )

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # 1. 嵌套图块内的门窗表（0 层继承 + 多行表头 + 分列宽/高/窗台高 + 冲突行 + 前置丙FM + JYC/ZDM）
    tbl_blk = doc.blocks.new(name="SCHED_BLK_SYN")
    tbl_blk.add_text("门窗表", height=300, dxfattribs={"layer": "0", "insert": (2000.0, 5000.0)})
    tbl_blk.add_text("设计编号", height=220, dxfattribs={"layer": "0", "insert": (1000.0, 4400.0)})
    tbl_blk.add_text("洞口尺寸(mm)", height=220, dxfattribs={"layer": "0", "insert": (3000.0, 4400.0)})
    tbl_blk.add_text("宽", height=200, dxfattribs={"layer": "0", "insert": (2600.0, 4050.0)})
    tbl_blk.add_text("高", height=200, dxfattribs={"layer": "0", "insert": (3800.0, 4050.0)})
    tbl_blk.add_text("窗台高", height=200, dxfattribs={"layer": "0", "insert": (5200.0, 4050.0)})
    # 前置丙FM0617
    tbl_blk.add_text("丙FM0617", height=200, dxfattribs={"layer": "0", "insert": (1000.0, 3500.0)})
    tbl_blk.add_text("600", height=200, dxfattribs={"layer": "0", "insert": (2600.0, 3500.0)})
    tbl_blk.add_text("1700", height=200, dxfattribs={"layer": "0", "insert": (3800.0, 3500.0)})
    # 窗台高 1100 mm 的窗
    tbl_blk.add_text("C1515", height=200, dxfattribs={"layer": "0", "insert": (1000.0, 3000.0)})
    tbl_blk.add_text("1500", height=200, dxfattribs={"layer": "0", "insert": (2600.0, 3000.0)})
    tbl_blk.add_text("1500", height=200, dxfattribs={"layer": "0", "insert": (3800.0, 3000.0)})
    tbl_blk.add_text("1.10", height=200, dxfattribs={"layer": "0", "insert": (5200.0, 3000.0)})
    # 冲突行：FM乙1521 先出现错误 1200X2100，后出现符合国标的 1500X2100
    tbl_blk.add_text("FM乙1521", height=200, dxfattribs={"layer": "0", "insert": (1000.0, 2500.0)})
    tbl_blk.add_text("1200X2100", height=200, dxfattribs={"layer": "0", "insert": (2600.0, 2500.0)})
    tbl_blk.add_text("FM乙1521", height=200, dxfattribs={"layer": "0", "insert": (1000.0, 2000.0)})
    tbl_blk.add_text("1500X2100", height=200, dxfattribs={"layer": "0", "insert": (2600.0, 2000.0)})
    # ZDM1024 与 JYC1
    tbl_blk.add_text("ZDM1024", height=200, dxfattribs={"layer": "0", "insert": (1000.0, 1500.0)})
    tbl_blk.add_text("1000X2400", height=200, dxfattribs={"layer": "0", "insert": (2600.0, 1500.0)})
    tbl_blk.add_text("JYC1", height=200, dxfattribs={"layer": "0", "insert": (1000.0, 1000.0)})
    tbl_blk.add_text("2400X1800", height=200, dxfattribs={"layer": "0", "insert": (2600.0, 1000.0)})
    tbl_blk.add_text("0.90", height=200, dxfattribs={"layer": "0", "insert": (5200.0, 1000.0)})
    msp.add_blockref("SCHED_BLK_SYN", (50000.0, 0.0), dxfattribs={"layer": "TEXT"})

    sched = parse_opening_schedule(doc)
    assert sched["丙FM0617"]["kind"] == "door" and sched["丙FM0617"]["height_mm"] == 1700.0
    assert sched["FM乙1521"]["width_mm"] == 1500.0
    assert sched["ZDM1024"]["kind"] == "door" and sched["ZDM1024"]["height_mm"] == 2400.0
    assert sched["JYC1"]["kind"] == "window" and sched["JYC1"]["sill_mm"] == 900.0
    d_c1515 = infer_opening_dims("C1515", sched, "window", 1500.0, 3600.0)
    assert d_c1515["sill_mm"] == 1100.0 and d_c1515["height_mm"] == 1500.0
    d_fm = infer_opening_dims("丙FM0617", sched, "window", 600.0, 3600.0)
    assert d_fm["kind"] == "door" and d_fm["height_mm"] == 1700.0 and d_fm["sill_mm"] == 0.0

    # 2. 通道 A 平开门 INSERT：开启弧朝 -Y，实体厚 60 mm 贴合 [-100, -40]，留洞 [-100, +100]；
    #    附近 300 mm 处放不匹配宽度 FM乙0820，700 mm 处放匹配宽度 M1022，验证不劫持
    door_blk = doc.blocks.new(name="DOOR_SWING_SYN")
    door_blk.add_line((-500.0, 0.0), (-500.0, -1000.0))
    door_blk.add_arc(center=(-500.0, 0.0), radius=1000.0, start_angle=270.0, end_angle=360.0)
    msp.add_blockref("DOOR_SWING_SYN", (3000.0, 0.0), dxfattribs={"layer": "DOOR", "xscale": 1.0, "yscale": 1.0})
    msp.add_text("FM乙0820", height=200, dxfattribs={"layer": "TEXT", "insert": (3200.0, 200.0)})
    msp.add_text("M1022", height=200, dxfattribs={"layer": "TEXT", "insert": (3600.0, -300.0)})

    wall = {
        "element_id": "W-P01-1", "category": "wall", "ifc_class": "IfcWall", "storey_id": "F1", "storey_name": "首层",
        "centerline_mm": [[0.0, 0.0], [8000.0, 0.0]],
        "profile_mm": [[0.0, -100.0], [8000.0, -100.0], [8000.0, 100.0], [0.0, 100.0]],
        "thickness_mm": 200.0, "length_mm": 8000.0, "z_bottom_mm": 0.0, "z_top_mm": 3600.0, "provenance": {"handles": []},
    }
    view = {"view_id": "F1", "storey_name": "首层", "bbox_mm": [-500.0, -1500.0, 9000.0, 1500.0]}
    frame = {"transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}
    dw, _ = detect_openings_in_view(doc, view, frame, [wall], 0.0, 3600.0, schedule=sched)
    assert len(dw) == 1
    d0 = dw[0]
    assert d0["provenance"]["code"] == "M1022"
    assert d0["thickness_mm"] == 60.0 and d0["host_thickness_mm"] == 200.0
    ys_body = [p[1] for p in d0["profile_mm"]]
    ys_void = [p[1] for p in d0["void_profile_mm"]]
    assert min(ys_body) >= -101.0 and max(ys_body) <= -39.0
    assert min(ys_void) <= -99.0 and max(ys_void) >= 99.0
