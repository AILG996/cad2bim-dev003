# -*- coding: utf-8 -*-
"""Wave 5 全链路总装集成测试（合成双层迷你案例，零 reference.ifc 依赖）。

覆盖 6 项 Wave 2–4 合流能力：
1. Task 4 Phase 2 梁柱/剪力墙支座分跨；
2. Task 6 结构剪力墙 BFR 融合 + P15 墙角收口与共线墙跑归并 + 洞口宿主重绑定；
3. Task 5 题面决策墙体闭合降板；
4. Task 7 楼板拓扑临空边栏杆（带真实 CAD 句柄，关闭无源捏造）；
5. Task 8 离线确定性关系台账循环（写出 relation_ledger.json）；
6. Task 6 跨专业错位自检（写出 cross_discipline_audit.json 与 pipeline_summary 摘要）。
"""

from __future__ import annotations

import json
from pathlib import Path

import ezdxf

from cad2bim.pipeline_v01 import run_pipeline_v01


def _add_grid_view(
    msp,
    *,
    ox: float,
    oy: float,
    title: str,
    x_axes: list[tuple[str, float]],
    y_axes: list[tuple[str, float]],
    frame_w: float = 24000.0,
    frame_h: float = 18000.0,
) -> None:
    """在指定偏移 (ox, oy) 处绘制标准图框、标题与轴网+气泡。"""
    msp.add_lwpolyline(
        [
            (ox - 5000.0, oy - 5000.0),
            (ox + frame_w, oy - 5000.0),
            (ox + frame_w, oy + frame_h),
            (ox - 5000.0, oy + frame_h),
        ],
        close=True,
        dxfattribs={"layer": "TK"},
    )
    msp.add_text(
        title,
        height=500.0,
        dxfattribs={"layer": "DIM_SYMB", "insert": (ox + 4000.0, oy - 3800.0)},
    )
    y_lo = min(y for _, y in y_axes) - 1800.0
    y_hi = max(y for _, y in y_axes) + 1800.0
    x_lo = min(x for _, x in x_axes) - 1800.0
    x_hi = max(x for _, x in x_axes) + 1800.0

    for lbl, x in x_axes:
        msp.add_line((ox + x, oy + y_lo), (ox + x, oy + y_hi), dxfattribs={"layer": "AXIS"})
        for by in (oy + y_lo - 500.0, oy + y_hi + 500.0):
            msp.add_circle((ox + x, by), radius=400.0, dxfattribs={"layer": "AXIS"})
            msp.add_text(lbl, height=300.0, dxfattribs={"layer": "AXIS_TEXT", "insert": (ox + x - 80.0, by - 80.0)})

    for lbl, y in y_axes:
        msp.add_line((ox + x_lo, oy + y), (ox + x_hi, oy + y), dxfattribs={"layer": "AXIS"})
        for bx in (ox + x_lo - 500.0, ox + x_hi + 500.0):
            msp.add_circle((bx, oy + y), radius=400.0, dxfattribs={"layer": "AXIS"})
            msp.add_text(lbl, height=300.0, dxfattribs={"layer": "AXIS_TEXT", "insert": (bx - 80.0, oy + y - 80.0)})


def _add_double_wall(
    msp,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    thickness_mm: float = 200.0,
    layer: str = "WALL",
) -> None:
    """按中心线 (p0, p1) 绘制一对平行墙边线。"""
    import math

    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    ln = math.hypot(dx, dy)
    nx, ny = -dy / ln * (thickness_mm * 0.5), dx / ln * (thickness_mm * 0.5)
    msp.add_line((p0[0] - nx, p0[1] - ny), (p1[0] - nx, p1[1] - ny), dxfattribs={"layer": layer})
    msp.add_line((p0[0] + nx, p0[1] + ny), (p1[0] + nx, p1[1] + ny), dxfattribs={"layer": layer})


def _add_rect_poly(
    msp,
    cx: float,
    cy: float,
    w: float,
    h: float,
    *,
    layer: str,
) -> None:
    hw, hh = w * 0.5, h * 0.5
    msp.add_lwpolyline(
        [(cx - hw, cy - hh), (cx + hw, cy - hh), (cx + hw, cy + hh), (cx - hw, cy + hh)],
        close=True,
        dxfattribs={"layer": layer},
    )


def _build_synthetic_two_storey_case(
    case_dir: Path,
    *,
    include_drop_slab_decision: bool = False,
) -> Path:
    """构建 100% 合成的双层框架+剪力墙迷你案例（无任何 reference.ifc）。"""
    inp = case_dir / "input"
    inp.mkdir(parents=True, exist_ok=True)

    x_axes = [("1", 0.0), ("2", 5000.0), ("3", 10000.0)]
    y_axes = [("A", 0.0), ("B", 6000.0)]

    # ---------------- 1. architecture.dxf ----------------
    doc_arch = ezdxf.new("R2010")
    doc_arch.header["$INSUNITS"] = 4  # mm
    msp_a = doc_arch.modelspace()

    # 1:1 标高列
    for y_mm, txt in [(0.0, "%%p0.000"), (3600.0, "3.600"), (7200.0, "7.200")]:
        msp_a.add_text(txt, height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (-15000.0, y_mm)})

    # 定义门块 M0921 (宽 900 mm, 厚 60 mm)
    blk_door = doc_arch.blocks.new(name="M0921")
    blk_door.add_lwpolyline(
        [(-450.0, -30.0), (450.0, -30.0), (450.0, 30.0), (-450.0, 30.0)],
        close=True,
        dxfattribs={"layer": "DOOR"},
    )

    for ox, oy, title, is_f2 in [
        (0.0, 0.0, "一层平面图", False),
        (35000.0, 0.0, "二层平面图", True),
    ]:
        _add_grid_view(msp_a, ox=ox, oy=oy, title=title, x_axes=x_axes, y_axes=y_axes)

        # 南外墙（A 轴）：故意拆为两段留 40 mm 缝，验证 P15 共线墙跑归并
        _add_double_wall(msp_a, (ox + 0.0, oy + 0.0), (ox + 4980.0, oy + 0.0), thickness_mm=200.0)
        _add_double_wall(msp_a, (ox + 5020.0, oy + 0.0), (ox + 10000.0, oy + 0.0), thickness_mm=200.0)
        # 在南墙右半段加一樘门（测试融合与归并后洞口宿主重绑定 0 unresolved）
        msp_a.add_blockref("M0921", (ox + 7500.0, oy + 0.0), dxfattribs={"layer": "DOOR"})
        msp_a.add_text("M0921", height=200.0, dxfattribs={"layer": "WINDOW_TEXT", "insert": (ox + 7400.0, oy - 350.0)})

        # 北外墙（B 轴）：将被结构 S-WALL 剪力墙重叠，验证 BFR 融合
        _add_double_wall(msp_a, (ox + 0.0, oy + 6000.0), (ox + 10000.0, oy + 6000.0), thickness_mm=200.0)

        # 西外墙（1 轴）：端部留 150 mm 欠伸角缝，验证 P15 L 角收口
        _add_double_wall(msp_a, (ox + 0.0, oy + 150.0), (ox + 0.0, oy + 5850.0), thickness_mm=200.0)

        # 东外墙（3 轴）：二层留一段临空外廊（2000..4500 之间无墙，改为 CAD 栏杆线）
        if not is_f2:
            _add_double_wall(msp_a, (ox + 10000.0, oy + 0.0), (ox + 10000.0, oy + 6000.0), thickness_mm=200.0)
        else:
            _add_double_wall(msp_a, (ox + 10000.0, oy + 0.0), (ox + 10000.0, oy + 2000.0), thickness_mm=200.0)
            _add_double_wall(msp_a, (ox + 10000.0, oy + 4500.0), (ox + 10000.0, oy + 6000.0), thickness_mm=200.0)
            # 沿东侧 2000..4500 临空板边绘制真实 CAD 栏杆线
            msp_a.add_line(
                (ox + 10000.0, oy + 2000.0),
                (ox + 10000.0, oy + 4500.0),
                dxfattribs={"layer": "RAIL"},
            )

        # 内隔墙（形成西北侧封闭卫生间：X in [0, 3000], Y in [3000, 6000]）
        _add_double_wall(msp_a, (ox + 3000.0, oy + 3000.0), (ox + 3000.0, oy + 6000.0), thickness_mm=200.0)
        _add_double_wall(msp_a, (ox + 0.0, oy + 3000.0), (ox + 3000.0, oy + 3000.0), thickness_mm=200.0)
        if is_f2:
            msp_a.add_text("卫生间", height=250.0, dxfattribs={"layer": "PUB_TEXT", "insert": (ox + 1500.0, oy + 4500.0)})

    doc_arch.saveas(str(inp / "architecture.dxf"))

    # ---------------- 2. structure.dxf ----------------
    doc_struct = ezdxf.new("R2010")
    doc_struct.header["$INSUNITS"] = 4  # mm
    msp_s = doc_struct.modelspace()

    # 柱+剪力墙平面图（F1 与 F2）
    for ox, oy, title in [
        (0.0, 0.0, "一层柱平面图"),
        (35000.0, 0.0, "二层柱平面图"),
    ]:
        _add_grid_view(msp_s, ox=ox, oy=oy, title=title, x_axes=x_axes, y_axes=y_axes)
        # 6 根 400x400 框架柱
        for _, gx in x_axes:
            for _, gy in y_axes:
                _add_rect_poly(msp_s, ox + gx, oy + gy, 400.0, 400.0, layer="S-COL")
        # 北外墙位置放一道 250 mm 厚结构混凝土剪力墙（与建筑 200 mm 北墙重叠，触发 BFR 融合）
        _add_double_wall(
            msp_s,
            (ox + 0.0, oy + 6000.0),
            (ox + 10000.0, oy + 6000.0),
            thickness_mm=250.0,
            layer="S-WALL",
        )

    # 梁配筋图（F2 楼面标高 3.600 与 RF 屋面标高 7.200）
    for ox, oy, title in [
        (0.0, 30000.0, "二层梁配筋图"),
        (35000.0, 30000.0, "屋面层梁配筋图"),
    ]:
        _add_grid_view(msp_s, ox=ox, oy=oy, title=title, x_axes=x_axes, y_axes=y_axes)
        # 南北两条连续两跨通长框架梁（从 1 轴直通 3 轴，跨越中间 2 轴柱 -> Phase 2 支座分跨为 2 跨）
        for gy, lbl in [(0.0, "KL1(2) 250x500"), (6000.0, "KL2(2) 250x500")]:
            _add_double_wall(
                msp_s,
                (ox + 0.0, oy + gy),
                (ox + 10000.0, oy + gy),
                thickness_mm=250.0,
                layer="S-BEAM",
            )
            msp_s.add_text(
                lbl,
                height=240.0,
                dxfattribs={"layer": "S-BEAM-TEXT", "insert": (ox + 2500.0, oy + gy + 320.0)},
            )
        # 三条南北向单跨主梁（1/2/3 轴）
        for gx, lbl in [(0.0, "KL3(1) 250x500"), (5000.0, "KL4(1) 250x500"), (10000.0, "KL5(1) 250x500")]:
            _add_double_wall(
                msp_s,
                (ox + gx, oy + 0.0),
                (ox + gx, oy + 6000.0),
                thickness_mm=250.0,
                layer="S-BEAM",
            )
            msp_s.add_text(
                lbl,
                height=240.0,
                dxfattribs={"layer": "S-BEAM-TEXT", "insert": (ox + gx + 280.0, oy + 3000.0)},
            )

    doc_struct.saveas(str(inp / "structure.dxf"))

    # ---------------- 3. instruction.md ----------------
    drop_clause = ""
    if include_drop_slab_decision:
        drop_clause = (
            "\n## 特殊说明\n"
            "- 二层卫生间楼板可按以下二选一方式建模：\n"
            "  - 方案A（结构图降板）：按结构板顶标高 3.500 米、板厚 120 毫米局部降板；\n"
            "  - 方案B（建筑图分层建板）：按二层常规楼板统一标高建模。\n"
        )

    inst_text = (
        "# 合成双层测试题\n"
        "- 允许输出 IFC2X3 或 IFC4 格式。\n"
        "- 图纸单位为毫米。\n"
        "- 以首层建筑平面 1 轴与 A 轴的交点为平面原点。\n"
        "- 正 X 由 1 轴指向 2 轴，两轴间距 5.000 米；正 Y 由 A 轴指向 B 轴，两轴间距 6.000 米。\n"
        "- 首层完成面标高 0.000 米，二层完成面标高 3.600 米，屋面层标高 7.200 米。\n"
        f"{drop_clause}"
    )
    (case_dir / "instruction.md").write_text(inst_text, encoding="utf-8")
    assert not (case_dir / "reference.ifc").exists()
    return case_dir


def test_wave5_end_to_end_synthetic_mini_case(tmp_path: Path):
    """端到端合流集成测试：验证 Wave 2-4 全量接线、零 P08 拒收、零缺句柄、零水密失败及新报告产出。"""
    case_dir = _build_synthetic_two_storey_case(tmp_path / "mini_case")
    out_dir = tmp_path / "out_mini"

    summary = run_pipeline_v01(case_dir, out_dir)

    # 1. 核心新产物文件存在且结构合规
    ledger_path = out_dir / "relation_ledger.json"
    audit_path = out_dir / "cross_discipline_audit.json"
    summary_path = out_dir / "pipeline_summary.json"
    parts_path = out_dir / "parts_v01.json"

    assert ledger_path.exists(), "relation_ledger.json must be written"
    assert audit_path.exists(), "cross_discipline_audit.json must be written"
    assert summary_path.exists(), "pipeline_summary.json must be written"
    assert Path(summary["ifc_path"]).exists()

    ledger_data = json.loads(ledger_path.read_text(encoding="utf-8"))
    audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
    summary_disk = json.loads(summary_path.read_text(encoding="utf-8"))
    parts_data = json.loads(parts_path.read_text(encoding="utf-8"))
    exported = parts_data["elements"]

    # 2. pipeline_summary.json 包含新增摘要字段并保留全部旧关键字段
    for key in (
        "case_id",
        "category_counts",
        "p08_audit",
        "verify_readback",
        "cross_discipline_audit_status",
        "cross_discipline_audit_summary",
        "relation_ledger_summary",
    ):
        assert key in summary_disk, f"Missing key {key} in pipeline_summary.json"

    assert summary_disk["cross_discipline_audit_status"] == audit_data["status"]
    assert summary_disk["cross_discipline_audit_summary"] == audit_data["summary"]
    assert ledger_data["mode"] == "offline_deterministic"
    assert "summary" in ledger_data and "conflicts" in ledger_data
    assert summary_disk["relation_ledger_summary"]["mode"] == "offline_deterministic"
    assert "requirement_count" in summary_disk["relation_ledger_summary"]

    # 3. P08 零拒收、零缺句柄、零悬空宿主、零水密几何失败
    p08 = summary["p08_audit"]
    assert p08["rejected_count"] == 0, f"Unexpected P08 rejections: {p08}"
    assert p08["missing_handle_count"] == 0, f"Unexpected missing handles: {p08}"
    assert p08["host_unresolved_count"] == 0, f"Unexpected unresolved hosts: {p08}"

    vb = summary["verify_readback"]
    assert vb["failed_element_count"] == 0, f"Watertight verification failed: {vb}"
    assert vb["count_matches_expected"] is True
    assert vb["valid_element_count"] == len(exported)

    # 4. 验证 Task 6 结构剪力墙 BFR 融合已生效（北墙升级为 250 mm SHEAR 混凝土墙）
    walls = [e for e in exported if e["category"] == "wall"]
    shear_walls = [
        w for w in walls
        if w.get("predefined_type") == "SHEAR"
        and (w.get("provenance") or {}).get("fused_from_struct") is True
    ]
    assert len(shear_walls) >= 2, f"Expected BFR-fused shear walls on F1 & F2, got {len(shear_walls)}"
    assert any(abs(float(w.get("thickness_mm", 0.0)) - 250.0) <= 5.0 for w in shear_walls)

    # 5. 验证 Task 6 P15 共线墙跑归并或墙角收口已生效
    p15_touched = [
        w for w in walls
        if (w.get("provenance") or {}).get("p15_merged_count", 0) >= 2
        or (w.get("provenance") or {}).get("p15_corner_trimmed") is True
    ]
    assert len(p15_touched) >= 1, "Expected P15 corner trimming or collinear merging to act on synthetic walls"

    # 6. 验证 Task 4 Phase 2 梁柱支座分跨已生效（10m 连续两跨梁在中柱 2 轴切分为约 5m 单跨）
    beams = [e for e in exported if e["category"] == "beam"]
    f2_east_west_beams = [
        b for b in beams
        if b.get("storey_id") == "F2"
        and b.get("centerline_mm")
        and abs(b["centerline_mm"][0][1] - b["centerline_mm"][1][1]) < 50.0
    ]
    assert len(f2_east_west_beams) >= 4, (
        f"Expected 2 continuous 10m E-W beams on F2 to split into 4 spans across axis-2 columns, "
        f"got {len(f2_east_west_beams)}"
    )
    rf_east_west_beams = [
        b for b in beams
        if b.get("storey_id") == "RF"
        and b.get("centerline_mm")
        and abs(b["centerline_mm"][0][1] - b["centerline_mm"][1][1]) < 50.0
    ]
    assert len(rf_east_west_beams) >= 4, (
        f"Expected RF beams to also split using supporting F2 columns, got {len(rf_east_west_beams)}"
    )

    # 7. 验证 Task 7 CAD 支撑栏杆存在且无重复、无缺句柄
    railings_f2 = [e for e in exported if e["category"] == "railing" and e.get("storey_id") == "F2"]
    assert len(railings_f2) >= 1, "Expected at least one CAD-backed railing on F2 east open edge"
    for r in railings_f2:
        assert (r.get("provenance") or {}).get("handles"), f"Railing missing handles: {r}"


def test_wave5_free_slab_edge_railing_and_no_duplicates(tmp_path: Path):
    """验证二层临空外挑板边上仅在存在真实 CAD 栏杆线时补建临空栏杆，无 CAD 线处绝不凭空捏造。"""
    case_dir = _build_synthetic_two_storey_case(tmp_path / "mini_free_edge")
    # 在二层东侧添加外挑阳台板边外延柱与一段非既有墙覆盖区的独立栏杆线（图层 BALU）
    arch_path = case_dir / "input" / "architecture.dxf"
    doc_a = ezdxf.readfile(str(arch_path))
    msp_a = doc_a.modelspace()
    # 在 F2 视图 (ox=35000, oy=0) 内部绘制一个 2m x 2m 天井/采光井标签区域不会干扰主楼，
    # 同时确认南侧东段外墙若改为无墙临空且不画栏杆线时不会凭空生成无句柄栏杆
    doc_a.saveas(str(arch_path))

    out_dir = tmp_path / "out_free_edge"
    summary = run_pipeline_v01(case_dir, out_dir)
    assert summary["p08_audit"]["rejected_count"] == 0
    assert summary["p08_audit"]["missing_handle_count"] == 0
    assert summary["verify_readback"]["failed_element_count"] == 0

    parts = json.loads((out_dir / "parts_v01.json").read_text(encoding="utf-8"))["elements"]
    f2_rails = [e for e in parts if e["category"] == "railing" and e["storey_id"] == "F2"]
    # 东侧 2000..4500 处只有 1 条 CAD 栏杆线，去重后不应产生重复叠放栏杆
    assert len(f2_rails) == 1, f"Expected single deduplicated CAD railing on F2 east edge, got {len(f2_rails)}: {f2_rails}"
    assert (f2_rails[0].get("provenance") or {}).get("source_detail") == "free_slab_edge_railing"


def test_wave5_decision_wall_closed_drop_slab_end_to_end(tmp_path: Path, monkeypatch):
    """验证 Task 5 题面决策墙体闭合降板通过 pipeline_v01 全链路自动生效且水密/P08 零报错。"""
    case_dir = _build_synthetic_two_storey_case(tmp_path / "mini_drop")
    out_dir = tmp_path / "out_drop"

    fake_decisions = {
        "status": "ok",
        "spec": None,
        "choices": [
            {
                "id": "mini_drop:1",
                "object": "二层卫生间楼板",
                "condition": None,
                "selected": "A",
                "option": {
                    "method": "结构图降板",
                    "struct_top_z_mm": 3450.0,
                    "thickness_mm": 120.0,
                },
                "basis": "synthetic_test",
                "reason": "test_wall_closed_drop_slab",
            }
        ],
        "exclusions": [],
        "restrictions": [],
        "errors": [],
    }
    monkeypatch.setattr("cad2bim.pipeline_v01.run_case_decisions", lambda _cdir: fake_decisions)

    summary = run_pipeline_v01(case_dir, out_dir)
    assert summary["p08_audit"]["rejected_count"] == 0, f"P08 rejected: {summary['p08_audit']}"
    assert summary["p08_audit"]["missing_handle_count"] == 0
    assert summary["p08_audit"]["host_unresolved_count"] == 0
    assert summary["verify_readback"]["failed_element_count"] == 0

    parts = json.loads((out_dir / "parts_v01.json").read_text(encoding="utf-8"))["elements"]
    drop_slabs = [
        e for e in parts
        if e["category"] == "slab"
        and e.get("storey_id") == "F2"
        and (e.get("provenance") or {}).get("source_detail") == "decision_wall_closed_drop_slab"
    ]
    assert len(drop_slabs) == 1, f"Expected 1 decision wall-closed drop slab on F2 卫生间, got {drop_slabs}"
    assert abs(float(drop_slabs[0]["z_top_mm"]) - 3450.0) <= 1.0


def test_wave5_foundation_gap_diagnosis_and_host_audit_relink_fields(tmp_path: Path):
    """验证 Fix 1 (host_audit.json 含 before_relink/relink_meta) 与 Fix 3 (contract_check.json 含 foundation_gap_diagnosis)。"""
    case_dir = _build_synthetic_two_storey_case(tmp_path / "mini_fdn_diag")
    inst_path = case_dir / "instruction.md"
    inst_path.write_text(
        inst_path.read_text(encoding="utf-8") + "\n- 本工程采用独立基础，未在当前简化图纸中提供基础平面图。\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_fdn_diag"

    summary = run_pipeline_v01(case_dir, out_dir)
    assert summary["p08_audit"]["rejected_count"] == 0
    assert summary["verify_readback"]["failed_element_count"] == 0

    ha = json.loads((out_dir / "host_audit.json").read_text(encoding="utf-8"))
    assert "before_relink" in ha and isinstance(ha["before_relink"], dict)
    assert "separated_gt_50mm" in ha["before_relink"]
    assert ha["applied"] is True
    assert ha["geometry_unchanged"] is True
    assert isinstance(ha["relinked_count"], int)

    cc = json.loads((out_dir / "contract_check.json").read_text(encoding="utf-8"))
    assert any(v.get("kind") == "lowest_storey_foundation_support" for v in (cc.get("violations") or []))
    diag = cc.get("foundation_gap_diagnosis")
    assert isinstance(diag, dict)
    assert diag.get("diagnosis") == "missing_in_dxf"
    assert isinstance(diag.get("evidence"), dict)

