"""公开样题 002–005 通用适配器（梁板/墙厚/短码门窗/楼梯栏杆/M1/Focus 补柱）单测。"""

from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# Task 1: framing_adapters.py
# ---------------------------------------------------------------------------

def test_parse_default_slab_thickness_variants():
    from cad2bim.geo.framing_adapters import parse_default_slab_thickness_mm

    cases = [
        ("图中未注明板厚均为120mm", 120),
        ("3.图中未注明板厚均为h=110mm。", 110),
        ("未特殊注明的结构均为120mm厚", 120),
        ("2.现浇板厚除标注外均为130。未注钢筋为%%13010@200。", 130),
        ("未注明板厚均为h=120", 120),
    ]
    for text, expected in cases:
        res = parse_default_slab_thickness_mm([{"id": "T1", "type": "TEXT", "text": text}])
        assert res is not None, text
        mm, row = res
        assert mm == expected
        assert row["id"] == "T1"

    # 缺失返回 None
    assert parse_default_slab_thickness_mm([{"id": "T2", "type": "TEXT", "text": "板面标高均为结构基准楼面标高"}]) is None

    # 相同数值多条说明不报错
    same = parse_default_slab_thickness_mm([
        {"id": "T1", "type": "TEXT", "text": "3.图中未注明板厚均为h=110mm。"},
        {"id": "T2", "type": "TEXT", "text": "未注明板厚均为110mm"},
    ])
    assert same is not None and same[0] == 110

    # 冲突数值必须抛 ValueError
    with pytest.raises(ValueError, match="冲突"):
        parse_default_slab_thickness_mm([
            {"id": "T1", "type": "TEXT", "text": "未注明板厚均为110mm"},
            {"id": "T2", "type": "TEXT", "text": "现浇板厚除标注外均为130。"},
        ])


def test_discover_framing_views_multi_storey_and_renamed():
    from cad2bim.geo.framing_adapters import discover_framing_views

    # 003 风格：共图多层 + 分图
    views_003 = [
        {"sheet_number": "GS-07", "kind": "柱墙至屋面", "storey_ids": ["F1", "F2", "F3", "F4", "F5"], "title": "基础顶~屋面层柱平面图"},
        {"sheet_number": "GS-08", "kind": "结构平面", "storey_ids": ["F2"], "title": "二层结构平面及板配筋图"},
        {"sheet_number": "GS-09", "kind": "结构平面", "storey_ids": ["F2"], "title": "二层梁配筋图"},
        {"sheet_number": "GS-10", "kind": "结构平面", "storey_ids": ["F3", "F4", "F5"], "title": "三层~五层结构平面及板配筋图"},
        {"sheet_number": "GS-11", "kind": "结构平面", "storey_ids": ["F3", "F4", "F5"], "title": "三层~五层梁配筋图"},
    ]
    sv, bv = discover_framing_views(views_003, "F2")
    assert sv and sv["sheet_number"] == "GS-08"
    assert bv and bv["sheet_number"] == "GS-09"
    sv3, bv3 = discover_framing_views(views_003, "F4")
    assert sv3 and sv3["sheet_number"] == "GS-10"
    assert bv3 and bv3["sheet_number"] == "GS-11"

    # 002 风格：空心板结构施工图 + 梁配筋图
    views_002 = [
        {"sheet_number": "P02-1", "kind": "结构平面", "storey_ids": ["F2", "F3", "F4"], "title": "二~四层结构平面图"},
        {"sheet_number": "P03-2", "kind": "结构平面", "storey_ids": ["F5"], "title": "五层空心板结构施工图"},
        {"sheet_number": "B02", "kind": "结构平面", "storey_ids": ["F2", "F3", "F4", "F5"], "title": "二~五层结构梁配筋图"},
    ]
    sv5, bv5 = discover_framing_views(views_002, "F5")
    assert sv5 and sv5["sheet_number"] == "P03-2"
    assert bv5 and bv5["sheet_number"] == "B02"

    # 004 风格：5.05m楼板结构平面图 + 5.05m梁结构平面图（排除详图/excluded）
    views_004 = [
        {"sheet_number": "10", "kind": "结构平面", "storey_ids": ["F2"], "title": "5.05m梁结构平面图"},
        {"sheet_number": "17", "kind": "结构平面", "storey_ids": ["F2"], "title": "5.05m楼板结构平面图"},
        {"sheet_number": "19", "kind": "结构平面", "storey_ids": ["M1"], "title": "28.45m屋面板结构平面图"},
        {"sheet_number": "16", "kind": "结构平面", "storey_ids": ["M1"], "title": "28.45m梁结构平面图"},
    ]
    sv4, bv4 = discover_framing_views(views_004, "F2")
    assert sv4 and sv4["sheet_number"] == "17"
    assert bv4 and bv4["sheet_number"] == "10"
    svm, bvm = discover_framing_views(views_004, "M1")
    assert svm and svm["sheet_number"] == "19"
    assert bvm and bvm["sheet_number"] == "16"

    # 005 风格：标高4.200结构平面图 + 标高4.200处梁结构平面图
    views_005 = [
        {"sheet_number": "10", "kind": "结构平面", "storey_ids": ["F2"], "title": "标高4.200结构平面图"},
        {"sheet_number": "11", "kind": "结构平面", "storey_ids": ["F2"], "title": "标高4.200处梁结构平面图"},
    ]
    sv05, bv05 = discover_framing_views(views_005, "F2")
    assert sv05 and sv05["sheet_number"] == "10"
    assert bv05 and bv05["sheet_number"] == "11"


def test_normalize_framing_roles_pkpm_and_cn_layers():
    from cad2bim.geo.framing_adapters import normalize_framing_roles

    rows = [
        {"id": "1", "layer": "砼梁", "type": "LINE", "insert_path": [], "paths": [[[0, 0], [4000, 0]]]},
        {"id": "2", "layer": "Pkpm_S_Beam", "type": "LINE", "insert_path": [], "paths": [[[0, 0], [4000, 0]]]},
        {"id": "3", "layer": "S_BEAM", "type": "LINE", "insert_path": [], "paths": [[[0, 0], [4000, 0]]]},
        {"id": "4", "layer": "砼柱", "type": "LWPOLYLINE", "closed": True, "insert_path": [], "paths": [[[0, 0], [400, 0], [400, 400], [0, 400], [0, 0]]]},
        {"id": "5", "layer": "Pkpm_S_Cl", "type": "LWPOLYLINE", "closed": True, "insert_path": [], "paths": [[[0, 0], [400, 0], [400, 400], [0, 400], [0, 0]]]},
        {"id": "6", "layer": "HOLE", "type": "LWPOLYLINE", "closed": True, "insert_path": [], "paths": [[[100, 100], [500, 100], [500, 500], [100, 500], [100, 100]]]},
        {"id": "7", "layer": "板洞边线", "type": "LWPOLYLINE", "closed": True, "insert_path": [], "paths": [[[100, 100], [500, 100], [500, 500], [100, 500], [100, 100]]]},
        {"id": "8", "layer": "Pkpm_S_Hole", "type": "LWPOLYLINE", "closed": True, "insert_path": [], "paths": [[[100, 100], [500, 100], [500, 500], [100, 500], [100, 100]]]},
        {"id": "9", "layer": "BEAM_HOR_TEXT_JZ", "type": "TEXT", "text": "KL1(2) 200x500", "insert_path": [], "paths": []},
        {"id": "10", "layer": "BEAM_VER_TEXT_JZ", "type": "TEXT", "text": "KL2(1) 200x400", "insert_path": [], "paths": []},
        {"id": "11", "layer": "Pkpm_S_BeamDimMass_H", "type": "TEXT", "text": "KL3(2) 250x600", "insert_path": [], "paths": []},
        {"id": "12", "layer": "S_BEAMDIMMASS_V", "type": "TEXT", "text": "KL4(3) 250x550", "insert_path": [], "paths": []},
    ]
    out = {r["id"]: r for r in normalize_framing_roles(rows, [])}
    for bid in ("1", "2", "3"):
        assert out[bid]["role"] == "BEAM"
    for cid in ("4", "5"):
        assert out[cid]["role"] == "COLU"
    for hid in ("6", "7", "8"):
        assert out[hid]["role"] == "S-HOLE"
    for tid in ("9", "10", "11", "12"):
        assert out[tid]["label_role"] == "BEAM_DIM_MASS"


# ---------------------------------------------------------------------------
# Task 2: framing.py / p12.py multi-storey unique IDs, h= slab, L* beams
# ---------------------------------------------------------------------------

def test_framing_slab_thickness_h_prefix_and_beam_mark_L():
    from cad2bim.geo.framing import beam_mark, slabs
    from cad2bim.geo.framing_adapters import parse_default_slab_thickness_mm
    from shapely import box

    # 默认行为不接受 L 次梁
    assert beam_mark("L4(2) 200x400") is None
    # 开启 allow_secondary_l=True 后接受 L 次梁
    assert beam_mark("L4(2) 200x400", allow_secondary_l=True) == ("L4", 2, "", (200, 400))
    assert beam_mark("WKL12(2) 300x700", allow_wkl=True, allow_secondary_l=True) == ("WKL12", 2, "", (300, 700))

    # h=110mm 默认板厚通过 default_slab_parser 传入 slabs()
    pts = list(box(0, 0, 4000, 3000).exterior.coords)
    rows = [
        {"id": f"B{i}", "type": "LINE", "layer": "BEAM", "role": "BEAM", "paths": [[a, b]], "insert_path": []}
        for i, (a, b) in enumerate(zip(pts, pts[1:]))
    ]
    rows.append({
        "id": "C0", "type": "LWPOLYLINE", "layer": "COLU", "role": "COLU", "closed": True,
        "paths": [list(box(-200, -200, 0, 0).exterior.coords)], "insert_path": [],
    })
    rows.append({"id": "N1", "type": "TEXT", "layer": "TEXT", "text": "3.图中未注明板厚均为h=110mm。", "at": [100, 100], "insert_path": []})
    ctx = dict(sid="F3", view="V1", sheet="GS-10", top=7700.0)
    out_slabs, skip, _ = slabs(rows, ctx, default_slab_parser=parse_default_slab_thickness_mm)
    assert not skip and len(out_slabs) == 1
    assert out_slabs[0]["thickness_mm"] == 110
    assert out_slabs[0]["z_top_mm"] == 7700.0
    assert out_slabs[0]["z_bottom_mm"] == 7590.0


def test_framing_multi_storey_shared_sheet_unique_ids():
    from cad2bim.geo.framing import beams, slabs
    from cad2bim.geo.framing_adapters import parse_default_slab_thickness_mm
    from shapely import box

    # 构造一张“三~五层共图”最小梁板图元
    c1 = list(box(-200, -200, 200, 200).exterior.coords)
    c2 = list(box(3800, -200, 4200, 200).exterior.coords)
    rows = [
        {"id": "C1", "type": "LWPOLYLINE", "layer": "COLU", "role": "COLU", "closed": True, "paths": [c1], "insert_path": []},
        {"id": "C2", "type": "LWPOLYLINE", "layer": "COLU", "role": "COLU", "closed": True, "paths": [c2], "insert_path": []},
        {"id": "E1", "type": "LINE", "layer": "BEAM", "role": "BEAM", "paths": [[[200, -100], [3800, -100]]], "insert_path": []},
        {"id": "E2", "type": "LINE", "layer": "BEAM", "role": "BEAM", "paths": [[[200, 100], [3800, 100]]], "insert_path": []},
        {"id": "E3", "type": "LINE", "layer": "BEAM", "role": "BEAM", "paths": [[[200, 100], [200, 3100]]], "insert_path": []},
        {"id": "E4", "type": "LINE", "layer": "BEAM", "role": "BEAM", "paths": [[[3800, 100], [3800, 3100]]], "insert_path": []},
        {"id": "E5", "type": "LINE", "layer": "BEAM", "role": "BEAM", "paths": [[[200, 3100], [3800, 3100]]], "insert_path": []},
        {"id": "LD1", "type": "LINE", "layer": "LEADER", "role": "LEADER", "paths": [[[2000, 0], [2000, 600]]], "insert_path": []},
        {"id": "LB1", "type": "TEXT", "layer": "BEAM_HOR_TEXT_JZ_JM", "text": "KL1(1) 200x500", "at": [2000, 500], "rotation_rad": 0.0, "insert_path": []},
        {"id": "N1", "type": "TEXT", "layer": "TEXT", "text": "3.图中未注明板厚均为h=110mm。", "at": [500, 500], "insert_path": []},
    ]
    cols = [
        {"element_id": "COL-1", "axis_point_mm": [0.0, 0.0]},
        {"element_id": "COL-2", "axis_point_mm": [4000.0, 0.0]},
    ]
    b3, _ = beams(rows, cols, dict(sid="F3", view="V1", sheet="GS-11", top=7700.0))
    s3, _, _ = slabs(rows, dict(sid="F3", view="V2", sheet="GS-10", top=7700.0), default_slab_parser=parse_default_slab_thickness_mm)
    b4, _ = beams(rows, cols, dict(sid="F4", view="V1", sheet="GS-11", top=11600.0))
    s4, _, _ = slabs(rows, dict(sid="F4", view="V2", sheet="GS-10", top=11600.0), default_slab_parser=parse_default_slab_thickness_mm)

    ids3 = {e["element_id"] for e in b3 + s3}
    ids4 = {e["element_id"] for e in b4 + s4}
    assert ids3 and ids4
    assert ids3.isdisjoint(ids4)
    assert all(e["z_top_mm"] == 7700.0 for e in b3 + s3)
    assert all(e["z_top_mm"] == 11600.0 for e in b4 + s4)


# ---------------------------------------------------------------------------
# Task 3: wall_adapters.py
# ---------------------------------------------------------------------------

def test_parse_wall_thickness_rules_all_formats():
    from cad2bim.geo.wall_adapters import parse_wall_thickness_rules

    # 001 标准句式
    r1 = parse_wall_thickness_rules([
        {"id": "W1", "type": "TEXT", "text": "未注明的墙体厚度为240，窄的为120", "insert_path": [], "at": [0, 0]}
    ])
    assert r1["mode"] == "explicit_note"
    assert r1["widths_mm"] == [240, 120]

    # 002 句式：未标注墙厚为100mm或200mm
    r2 = parse_wall_thickness_rules([
        {"id": "W2", "type": "TEXT", "text": "2.未标注墙厚为100mm或200mm；图中未注明的门垛为100mm或", "insert_path": [], "at": [0, 0]}
    ])
    assert r2["mode"] == "explicit_note"
    assert sorted(r2["widths_mm"]) == [100, 200]

    # 003 句式：均为200厚 + 消火栓暗装 300mm
    r3 = parse_wall_thickness_rules([
        {"id": "W3", "type": "TEXT", "text": "2、本图除外墙、地下室外墙和特殊标明宽度的墙体外，均为200厚；", "insert_path": [], "at": [0, 0]}
    ])
    assert r3["mode"] == "explicit_note"
    assert 200 in r3["widths_mm"]

    # 005 句式：外墙200 / 内墙200 / 管井60厚
    r5 = parse_wall_thickness_rules([
        {"id": "W5a", "type": "TEXT", "text": "外墙体采用200厚煤矸石多孔砖,内墙除标注外均采用200厚煤矸石多孔砖", "insert_path": [], "at": [0, 0]},
        {"id": "W5b", "type": "TEXT", "text": "井壁未注明用材者均为60厚页岩砖墙。", "insert_path": [], "at": [0, -200]},
    ])
    assert r5["mode"] == "explicit_note"
    assert sorted(r5["widths_mm"]) == [60, 200]

    # 004 无明示句式 -> measured_no_note
    r4 = parse_wall_thickness_rules([
        {"id": "W4", "type": "TEXT", "text": "2.非承重的外围护墙，内隔墙详见建筑做法表。", "insert_path": [], "at": [0, 0]}
    ])
    assert r4["mode"] == "measured_no_note"
    assert r4["widths_mm"] == []


def test_no_brick_hatch_filters_window_frames_and_columns():
    from shapely import box
    from cad2bim.geo.wall_adapters import extract_wall_layer_lines, filter_parallel_wall_pairs

    rows = [
        # 真实 200 mm 墙双线
        {"id": "L1", "layer": "WALL", "type": "LINE", "paths": [[[0, 0], [4000, 0]]]},
        {"id": "L2", "layer": "WALL", "type": "LINE", "paths": [[[0, 200], [4000, 200]]]},
        # 窗框薄双线（间距 40 mm，非允许墙厚）
        {"id": "F1", "layer": "WINDOW", "type": "LINE", "paths": [[[1000, 0], [2500, 0]]]},
        {"id": "F2", "layer": "WINDOW", "type": "LINE", "paths": [[[1000, 40], [2500, 40]]]},
        # 填充图案杂线（REF_*$*Patt 须被排除）
        {"id": "P1", "layer": "REF_6379E3$0$A-Wall-Patt", "type": "LINE", "paths": [[[0, 1000], [4000, 1000]]]},
        # 柱边重合同位置 200 mm 线（须被柱边排除）
        {"id": "C1", "layer": "A-Wall", "type": "LINE", "paths": [[[5000, 0], [5400, 0]]]},
        {"id": "C2", "layer": "A-Wall", "type": "LINE", "paths": [[[5000, 200], [5400, 200]]]},
    ]
    wall_lines = extract_wall_layer_lines(rows)
    assert {ln["id"] for ln in wall_lines} == {"L1", "L2", "C1", "C2"}

    cols = [("COL-1", box(5000, 0, 5400, 400))]
    pairs = filter_parallel_wall_pairs(wall_lines, cols, allowed_widths_mm=[200])
    assert len(pairs) == 1
    assert pairs[0]["thickness_mm"] == 200.0
    assert pairs[0]["provenance"]["wall_source"] == "parallel_wall_layer_no_hatch"


# ---------------------------------------------------------------------------
# Task 4: openings.py short codes & PUB_TAB schedule
# ---------------------------------------------------------------------------

def test_short_code_schedule_accepts_C1_FM1_MLC1_and_rejects_axes_and_beams():
    from cad2bim.geo.openings import parse_schedule

    rows = [
        # 合法短码 + 同行尺寸（在 PUB_TAB / 门窗表 层）
        {"id": "1", "type": "TEXT", "layer": "PUB_TAB", "text": "C1", "anchor_mm": [0, 0]},
        {"id": "2", "type": "TEXT", "layer": "PUB_TAB", "text": "1500x1500", "anchor_mm": [600, 0]},
        {"id": "3", "type": "TEXT", "layer": "PUB_TAB", "text": "M1", "anchor_mm": [0, -500]},
        {"id": "4", "type": "TEXT", "layer": "PUB_TAB", "text": "900x2100", "anchor_mm": [600, -500]},
        {"id": "5", "type": "TEXT", "layer": "门窗表", "text": "FM1", "anchor_mm": [0, -1000]},
        {"id": "6", "type": "TEXT", "layer": "门窗表", "text": "1200x2100", "anchor_mm": [600, -1000]},
        {"id": "7", "type": "TEXT", "layer": "PUB_TAB", "text": "MLC1", "anchor_mm": [0, -1500]},
        {"id": "8", "type": "TEXT", "layer": "PUB_TAB", "text": "2400x2700", "anchor_mm": [600, -1500]},
        {"id": "9", "type": "TEXT", "layer": "PUB_TAB", "text": "D1", "anchor_mm": [0, -2000]},
        {"id": "10", "type": "TEXT", "layer": "PUB_TAB", "text": "1000x2200", "anchor_mm": [600, -2000]},
        # 必须被拒绝的轴号/普通字母数字/梁号（即便在 PUB_TAB 层且同行有尺寸）
        {"id": "11", "type": "TEXT", "layer": "PUB_TAB", "text": "1", "anchor_mm": [0, -2500]},
        {"id": "12", "type": "TEXT", "layer": "PUB_TAB", "text": "1000x1000", "anchor_mm": [600, -2500]},
        {"id": "13", "type": "TEXT", "layer": "PUB_TAB", "text": "A", "anchor_mm": [0, -3000]},
        {"id": "14", "type": "TEXT", "layer": "PUB_TAB", "text": "1000x1000", "anchor_mm": [600, -3000]},
        {"id": "15", "type": "TEXT", "layer": "PUB_TAB", "text": "L1", "anchor_mm": [0, -3500]},
        {"id": "16", "type": "TEXT", "layer": "PUB_TAB", "text": "1000x1000", "anchor_mm": [600, -3500]},
        {"id": "17", "type": "TEXT", "layer": "PUB_TAB", "text": "H2", "anchor_mm": [0, -4000]},
        {"id": "18", "type": "TEXT", "layer": "PUB_TAB", "text": "1000x1000", "anchor_mm": [600, -4000]},
    ]
    sched = parse_schedule(rows, allow_any_layer=True, allow_short_codes=True)
    codes = set(sched["by_code"].keys())
    assert {"C1", "M1", "FM1", "MLC1", "D1"}.issubset(codes)
    assert codes.isdisjoint({"1", "2", "A", "B", "L1", "H2"})
    assert sched["by_code"]["C1"]["category"] == "window"
    assert sched["by_code"]["M1"]["category"] == "door"
    assert sched["by_code"]["FM1"]["category"] == "door"
    assert sched["by_code"]["MLC1"]["category"] == "door"
    assert sched["by_code"]["D1"]["category"] == "door"


# ---------------------------------------------------------------------------
# Task 5: stairs.py vertical double flight & extended layers
# ---------------------------------------------------------------------------

def test_stairs_vertical_double_flight_and_extended_layers():
    from cad2bim.geo.stairs import _is_rail_layer, _is_stair_layer, storey_flights

    assert _is_stair_layer("S_E_STAIR")
    assert _is_stair_layer("A-Strs")
    assert _is_rail_layer("无障碍扶手")
    assert _is_rail_layer("栏杆")

    # 构造旋转 90° 的竖向双跑楼梯（踏面为水平短线，步距 280 mm，梯段宽 1140 mm）
    rows = []
    # 西跑：x in [1000, 2140], y = 0, 280, ..., 2240 (9 根线 = 8 步, 2240 mm)
    for k in range(9):
        y = float(k * 280)
        rows.append({
            "id": f"W{k}", "layer": "S_E_STAIR", "type": "LINE",
            "bbox_mm": [1000.0, y, 2140.0, y],
            "paths_mm": [[[1000.0, y], [2140.0, y]]],
        })
    # 东跑：x in [3100, 4240], y = 0, 280, ..., 2240
    for k in range(9):
        y = float(k * 280)
        rows.append({
            "id": f"E{k}", "layer": "S_E_STAIR", "type": "LINE",
            "bbox_mm": [3100.0, y, 4240.0, y],
            "paths_mm": [[[3100.0, y], [4240.0, y]]],
        })
    # 平台北端边线
    rows.append({
        "id": "LTOP", "layer": "S_E_STAIR", "type": "LINE",
        "bbox_mm": [1000.0, 3440.0, 4240.0, 3440.0],
        "paths_mm": [[[1000.0, 3440.0], [4240.0, 3440.0]]],
    })
    fl = storey_flights(rows)
    assert fl["south"]["visible_treads"] == 8
    assert fl["north"]["visible_treads"] == 8
    assert fl["south"]["run_mm"] == pytest.approx(2240.0)
    assert fl["orientation"] == "vertical"


# ---------------------------------------------------------------------------
# Task 6: p11 M1 storey regex & metric_columns focus+hoop fallback
# ---------------------------------------------------------------------------

def test_p11_accepts_M1_and_rejects_bad_storey():
    from cad2bim.p11 import sources
    from pathlib import Path

    # 无效层号仍须被正则拦截（不能因为放行 M1 就放行任意字符串）
    with pytest.raises(ValueError, match="不合法"):
        sources(Path("nonexistent/report.json"), "004", "X1")
    with pytest.raises(ValueError, match="不合法"):
        sources(Path("nonexistent/report.json"), "004", "M0")
    # M1 须通过层号正则检查（随后因 report 不存在抛 FileNotFoundError，而非“不合法”）
    with pytest.raises((FileNotFoundError, OSError)):
        sources(Path("nonexistent/report.json"), "004", "M1")


def test_focus_hoop_column_plan_respects_2x_scale_and_skips_existing():
    from cad2bim.geo.metric_columns import recognize_focus_text_columns

    # 2.0x 放大柱详图：500x500 柱，保护层 30 mm => 箍筋 2*(500-60) = 880x880
    rows = [
        # 轴交点 (0, 0) 处的 KZ-2 500x500（已有柱，应跳过）
        {"id": "T1", "layer": "S_COLUMFOCUS", "type": "TEXT", "text": "KZ-2", "anchor_mm": [200, 700]},
        {"id": "T2", "layer": "S_COLUMFOCUS", "type": "TEXT", "text": "500x500", "anchor_mm": [200, 500]},
        {"id": "H1", "layer": "S_PCOLUMHOOPBAR", "type": "LWPOLYLINE", "bbox_mm": [-440, -440, 440, 440], "paths_mm": [[[-440, -440], [440, -440], [440, 440], [-440, 440]]]},
        # 轴交点 (5000, 0) 处的 KZ-2（省略了 WxH，靠同图 KZ-2 字典 + 880x880 箍筋校验还原）
        {"id": "T3", "layer": "S_COLUMFOCUS", "type": "TEXT", "text": "KZ-2", "anchor_mm": [5200, 700]},
        {"id": "H2", "layer": "S_PCOLUMHOOPBAR", "type": "LWPOLYLINE", "bbox_mm": [4560, -440, 5440, 440], "paths_mm": [[[4560, -440], [5440, -440], [5440, 440], [4560, 440]]]},
    ]
    grid = {
        "hold_reason": None,
        "axes": [
            {"id": "AX1", "label": "1", "status": "已绑定", "pieces": [{"id": "L_AX1"}]},
            {"id": "AX2", "label": "2", "status": "已绑定", "pieces": [{"id": "L_AX2"}]},
            {"id": "AXA", "label": "A", "status": "已绑定", "pieces": [{"id": "L_AXA"}]},
        ],
        "bubbles": [
            {"axis_id": "AX1", "label": "1", "texts": [{"id": "BT1", "label": "1"}]},
            {"axis_id": "AX2", "label": "2", "texts": [{"id": "BT2", "label": "2"}]},
            {"axis_id": "AXA", "label": "A", "texts": [{"id": "BTA", "label": "A"}]},
        ],
        "intersections": [
            {"labels": ["1", "A"], "axis_ids": ["AX1", "AXA"], "point_mm": [0.0, 0.0]},
            {"labels": ["2", "A"], "axis_ids": ["AX2", "AXA"], "point_mm": [5000.0, 0.0]},
        ],
    }
    view = {"sheet_number": "08", "source": {"id": "V1"}}
    pair = {
        "storey_id": "F2", "structure": "V1", "pair_id": "P1", "xy_status": "通过",
        "struct_to_global": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    }
    levels = {
        "floors": [
            {"storey_id": "F2", "struct_top_z_mm": 4200.0, "arch_finish_z_mm": 4200.0, "issues": []},
            {"storey_id": "F3", "struct_top_z_mm": 7800.0, "arch_finish_z_mm": 7800.0, "issues": []},
        ]
    }
    found, held = recognize_focus_text_columns(
        rows, grid, view, pair, levels, ["1", "A"], existing_crosses=[("1", "A")]
    )
    assert len(found) == 1
    assert not held
    col = found[0]
    assert col["width_mm"] == 500.0 and col["thickness_mm"] == 500.0
    assert col["provenance"]["adapter"] == "focus_hoop_column_plan"
    assert col["provenance"]["detail_scale"] == 2.0
    assert col["center_mm"] == [5000.0, 0.0]





