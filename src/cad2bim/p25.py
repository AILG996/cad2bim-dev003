"""P25 多层结构补齐与证据清单。覆盖 BASE/F1/F2/F3/ATTIC 及局部 RF 坡屋面，不读参考模型。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import hashlib
from multiprocessing import get_context
from pathlib import Path
import sys

from cad2bim import p08, p09, p10, p11, p12
from cad2bim.geo.column_sections import require
from cad2bim.geo.p25_structure import to_component, validate_structure, verify_delta
from cad2bim.p02 import dump, load

# 批次不再写死某一次本机跑批的时间戳目录：留空即取该模块最新合法批次，
# 题号只在该批次唯一时自动推断。详见 cad2bim.io.runs。
DEFAULT_P07 = None
DEFAULT_P13 = None


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _export_framing(folder, items, refs, root, worker, p07_report, cid, sid, *, use_p07=True):
    """把扩展 P12 梁板交付走 P08 -> P09 -> P10 独立进程回读。"""
    if use_p07:
        return p12.pipeline(folder, items, refs, root, worker, p07_report, cid, sliver_tol_mm=0.01)
    # 闷顶层 ATTIC 无建筑平面图对，使用显式标高表经 P08 -> P09 -> P10 闭环。
    from shapely import Polygon
    from cad2bim.geo.column_sections import one
    from cad2bim.geo.framing_audit import verify_slice

    folder.mkdir(parents=True)
    require(items and len(items) == len(refs), "无可交付构件或缺少预期")
    shapes = [Polygon(e["profile_mm"], e.get("holes_mm") or []) for e in items]
    for i, a in enumerate(shapes):
        for j, b in enumerate(shapes[:i]):
            inter = a.intersection(b)
            if inter.area >= 0.01:
                depth = (2.0 * inter.area / inter.length) if inter.length > 0 else inter.area
                if depth > 0.01:
                    raise ValueError(f"同层梁板轮廓重叠 ({inter.area:.2f} mm², 贯入 {depth:.4f} mm)")
    lv = load(p07_report.parent / cid / "elevations.json")["floors"]
    fl = next(f for f in lv if f["storey_id"] == sid)
    require(not fl["issues"] and fl["struct_top_z_mm"] is not None, f"{sid} 标高未就绪")
    storeys = [dict(storey_id=sid, storey_name=sid, elevation_mm=fl["arch_finish_z_mm"])]
    doc = dict(unit="mm", storeys=storeys, elements=items)
    source = folder / "parts.json"
    table = folder / "expected.json"
    dump(source, doc)
    for key in ("beam", "slab"):
        group = [e for e in items if e["category"] == key]
        if group:
            dump(folder / f"parts_{key}s.json", dict(doc, elements=group))
    dump(table, dict(unit="mm", basis="原始图纸复量（P06 主轴对齐）", elements=refs))
    p8, r8 = p08.process(source, root / "p08")
    require(not r8["rejected"] and r8["accepted"] == len(items), f"P08 退回 {p8}")
    p9 = p09.process(p8, root)
    run, status = worker.submit(p10.process, p9, root, table).result()
    require(status["ok"] and status["count"] == len(items), f"P10 退回 {run}")
    actual = load(run / "original.json")["elements"]
    links = load(p9 / "mapping.json")
    checks = []
    for e, ref in zip(items, refs, strict=True):
        obj = one((a for a in actual if a["element_id"] == e["element_id"]), "回读编号")
        link = one((m for m in links if m["global_id"] == obj["global_id"]), "导出映射")
        require(
            link["element_id"] == e["element_id"] and link["provenance"] == e["provenance"],
            "来源链不一致",
        )
        checks.append(verify_slice(e, ref, obj, max_shift_mm=0.01))
    dump(folder / "sections.json", checks)
    return dict(
        p08=str(p8),
        p09=str(p9),
        p10=str(run),
        ifc=str(p9 / "model.ifc"),
        count=len(items),
        beams=sum(e["category"] == "beam" for e in items),
        slabs=sum(e["category"] == "slab" for e in items),
        max_delta_mm2=max(c["delta_mm2"] for c in checks),
        volume_m3=sum(c["volume_m3"] for c in checks),
    )


def process(p07_report=None, p13_report=None, cid=None, root=Path("artifacts")):
    """P25 结构合拢。批次留空取最新，`cid` 留空只在 P07∩P13 唯一时推断。"""
    from cad2bim.io import runs

    root = Path(root).resolve()
    p07_report = (
        Path(p07_report).resolve() if p07_report else runs.latest_report("p07", root=root)
    )
    p13_report = (
        Path(p13_report).resolve() if p13_report else runs.latest_report("p13", root=root)
    )
    p07_meta = load(p07_report)
    p13_meta = load(p13_report)
    require(p07_meta.get("version") == "P07.1" and p07_meta.get("unit") == "mm", "P07 批次无效")
    require(p13_meta.get("version") == "P13.1" and p13_meta.get("ok"), "P13 批次未放行")
    require(Path(p13_meta["p07"]).resolve() == p07_report, "串批: P13 与当前 P07 不一致")
    p13_key = p13_meta.get("case_key") or ""
    p13_cid = p13_key.split(":", 1)[1] if ":" in p13_key else None
    cands = [c for c in runs.case_ids_from_report_meta(p07_meta) if p13_cid is None or c == p13_cid]
    cid = runs.pick(cid, cands, "题号 cid", "P07 complete_cases 与 P13 case_key 的交集")
    case_key = p07_meta["pack_id"] + ":" + cid
    require(p13_meta["case_key"] == case_key, f"异题: P13 属于 {p13_meta['case_key']}，当前 {case_key}")

    elev_doc = load(p07_report.parent / cid / "elevations.json")
    floors_meta = elev_doc["floors"]

    run = root / "p25" / p07_meta["pack_id"] / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    require(
        run.resolve() == run
        and not any(run.is_relative_to(p) for p in (p07_report.parent, p13_report.parent, Path("data").resolve())),
        "输出与输入冲突",
    )
    run.mkdir(parents=True)

    # 1. 逐层运行扩展 P11 柱识别（F1 GS-08 / F2 GS-09 / F3 GS-10），各自独立走 P08-P10 回读
    p11_runs = {}
    p11_status = {}
    p11_held = {}
    for sid in ("F1", "F2", "F3"):
        r_dir, st = p11.process(p07_report, cid, sid, root=run / "sub", extended=True)
        p11_runs[sid] = r_dir
        p11_status[sid] = st
        p11_held[sid] = load(r_dir / "held.json")

    # 2. 逐层提取并回读梁板：F2（15柱支座）、F3（F2 15柱支座 + 露台7000降板 + WKL）、ATTIC（F3 12柱支座 + GS-13/21 主轴对齐）
    framing_items = {}
    framing_ev = {}
    framing_runs = {}
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:
        # F2
        items2, refs2, ev2, _ = p12.sample_frame_storey(
            p07_report, cid, "F2", p11_runs["F2"], prefer_matching_column_block=True
        )
        framing_runs["F2"] = _export_framing(
            run / "framing_F2", items2, refs2, run / "sub", worker, p07_report, cid, "F2", use_p07=True
        )
        framing_items["F2"] = items2
        framing_ev["F2"] = ev2

        # F3（使用 F2 15 柱作为力学支座）
        items3, refs3, ev3, _ = p12.sample_frame_storey(
            p07_report,
            cid,
            "F3",
            p11_runs["F2"],
            support_drop_hatch=True,
            allow_wkl=True,
            allow_width_change=True,
            prefer_matching_column_block=True,
        )
        framing_runs["F3"] = _export_framing(
            run / "framing_F3", items3, refs3, run / "sub", worker, p07_report, cid, "F3", use_p07=True
        )
        framing_items["F3"] = items3
        framing_ev["F3"] = ev3

        # ATTIC 闷顶层（10500 mm，使用 F3 12 柱作为支座）
        items_a, refs_a, ev_a, _ = p12.sample_frame_storey(
            p07_report,
            cid,
            "ATTIC",
            p11_runs["F3"],
            sheet_slab="GS-13",
            sheet_beam="GS-21",
            use_grid_alignment=True,
            support_drop_hatch=True,
            allow_wkl=True,
            allow_width_change=True,
            prefer_matching_column_block=True,
        )
        framing_runs["ATTIC"] = _export_framing(
            run / "framing_ATTIC", items_a, refs_a, run / "sub", worker, p07_report, cid, "ATTIC", use_p07=False
        )
        framing_items["ATTIC"] = items_a
        framing_ev["ATTIC"] = ev_a

    # 3. 汇总全部真实结构件（严格排除 P13 steps / gable TEST 手算件）
    components = []
    for sid in ("F1", "F2", "F3"):
        col_path = p11_runs[sid] / "batch" / "parts_columns.json"
        for item in load(col_path)["elements"]:
            components.append(to_component(item, col_path, group_name=f"p11_{sid}"))
    for sid in ("F2", "F3", "ATTIC"):
        part_path = run / f"framing_{sid}" / "parts.json"
        for item in framing_items[sid]:
            components.append(to_component(item, part_path, group_name=f"p12_{sid}"))

    raft_path = p13_report.parent / "raft" / "parts.json"
    roof_path = p13_report.parent / "roof" / "parts.json"
    for item in load(raft_path)["elements"]:
        components.append(to_component(item, raft_path, group_name="raft"))
    for item in load(roof_path)["elements"]:
        components.append(to_component(item, roof_path, group_name="roof"))

    rf_status = dict(
        storey_id="RF",
        ready_3d=False,
        local_meshes=len(load(roof_path)["elements"]),
        note="屋面仅按局部 6 片坡屋面证据放行（ROOF-1..6，含 140 mm 竖厚假设），严禁外推为 RF 整层放行",
    )
    summary = validate_structure(components, floors_meta, rf_status)

    # 4. 自检错例（内存中副本，不修改真实产出）
    shifted_copy = [dict(c) for c in components]
    shifted_copy[0] = dict(shifted_copy[0], z0_mm=shifted_copy[0]["z0_mm"] + 100.0, z1_mm=shifted_copy[0]["z1_mm"] + 100.0)
    fault_shift = verify_delta(components, shifted_copy)
    fault_drop = verify_delta(components, components[1:])
    replaced = [dict(c) for c in components]
    replaced[0] = dict(replaced[0], component_id=replaced[0]["component_id"] + "-SWAP")
    fault_swap = verify_delta(components, replaced)
    require(
        not fault_shift["ok"] and len(fault_shift["shifted"]) == 1
        and not fault_drop["ok"] and len(fault_drop["missing"]) == 1
        and not fault_swap["ok"] and len(fault_swap["missing"]) == 1 and len(fault_swap["extra"]) == 1,
        "P25 错例自检失败",
    )

    # 5. 分层图纸证据表与未决/暂缓项清单
    evidence = [
        dict(
            storey_id="BASE",
            sheets=["GS-06", "GS-07"],
            status="已放行(局部筏板)",
            z_range_mm=[-1400.0, -800.0],
            counts=dict(foundation=1),
            basis="GS-06 [52B9] 筏板轮廓 + 厚 600 mm + GS-07 [538A] 顶标高 -0.80 m",
        ),
        dict(
            storey_id="F1",
            sheets=["GS-08", "A-02", "A-03", "A-09"],
            status="部分放行(仅柱；无结构楼板)",
            z_range_mm=[-800.0, 3800.0],
            struct_top_z_mm=None,
            counts=dict(column=p11_status["F1"]["accepted"], beam=0, slab=0),
            basis="GS-08 基顶~二层板面 (-800..3800)；GS-00/S-层高表/A-02地面2 四重印证首层无悬空结构楼板与无地梁",
        ),
        dict(
            storey_id="F2",
            sheets=["GS-09", "GS-11", "GS-15", "GS-19"],
            status="已放行(含释放3根原暂缓柱)",
            z_range_mm=[3800.0, 7100.0],
            struct_top_z_mm=3800.0,
            counts=dict(
                column=p11_status["F2"]["accepted"],
                beam=framing_runs["F2"]["beams"],
                slab=framing_runs["F2"]["slabs"],
            ),
            basis="GS-09 全部 15 柱（释放 A64/A66 辅助轴 G010 与 A6D 顶边 DIM 层标注）+ GS-11/GS-19",
        ),
        dict(
            storey_id="F3",
            sheets=["GS-10", "GS-12", "GS-16", "GS-20"],
            status="已放行(12柱+梁板含露台降板)",
            z_range_mm=[7100.0, 10500.0],
            struct_top_z_mm=7100.0,
            counts=dict(
                column=p11_status["F3"]["accepted"],
                beam=framing_runs["F3"]["beams"],
                slab=framing_runs["F3"]["slabs"],
            ),
            basis="GS-10 三层板面~闷顶层板面 (7100..10500)；GS-12/GS-20 支座采用 F2 15 柱，露台降板 41D6/55AB -> 7000 mm",
        ),
        dict(
            storey_id="ATTIC",
            sheets=["GS-13", "GS-17", "GS-21"],
            status="已放行(P06 主轴对齐)",
            z_range_mm=[10500.0, 10500.0],
            struct_top_z_mm=10500.0,
            counts=dict(
                beam=framing_runs["ATTIC"]["beams"],
                slab=framing_runs["ATTIC"]["slabs"],
            ),
            basis="15 张 S-层高表均为闷顶层 10.50 m（与 F3 7.20 m 相差 3300 mm 系正常三层层高）；GS-13/GS-21 主轴误差 < 1e-8 mm",
        ),
        dict(
            storey_id="RF",
            sheets=["GS-14", "A-06"],
            status="局部放行(ready_3d=False)",
            z_range_mm=[10360.0, 12055.0],
            struct_top_z_mm=None,
            counts=dict(roof=rf_status["local_meshes"]),
            basis="沿用 P13 局部 6 片等坡屋面，檐口 10500 / 次脊 11698 / 主脊 12055；140 mm 竖厚假设保留告警",
        ),
    ]

    pending = [
        dict(storey_id="F1", item="首层结构板顶", status="确认无结构楼板", note="A-02 地面2 明文无结构底板，严禁用建筑 0 mm 代填"),
        dict(storey_id="F1", item="建筑地坪垫层/面层板", status="待核", note="面层详二次深化设计且含未注明厚度的地暖层"),
        dict(storey_id="F1", item="地下 C30 挡板/基础墙 (-0.100..-0.800)", status="待核", note="GS-06 [5F8E] 与 GS-24~28 有详图，完整平面分布待核"),
        dict(storey_id="F1", item="楼梯首跑 -0.050 起步支承", status="待核", note="GS-23 未注下方是否有独立梯基"),
        dict(storey_id="F2", item="P12 暂缓梁跨", status="待核", held=framing_ev["F2"]["held"]),
        dict(storey_id="F3", item="GS-10 4657/A4F (KZ5 梁上柱)", status="暂缓", held=p11_held["F3"], note="标高直贯屋面且缺 X 向轴边分标注"),
        dict(storey_id="F3", item="P12 暂缓梁跨与留空", status="待核", held=framing_ev["F3"]["held"], voids=framing_ev["F3"]["voids"]),
        dict(storey_id="ATTIC", item="P12 暂缓梁跨", status="待核", held=framing_ev["ATTIC"]["held"]),
        dict(storey_id="RF", item="屋面整层及附属构造", status="未放行(仅局部6片坡屋面)", note="140 mm 竖厚假设、10.000 天沟、烟道屋盖、GS-22 随坡斜梁、闷顶至坡屋面短柱均待核"),
        dict(storey_id="TEST", item="P13 steps/gable 手算 TEST 件", status="已排除", note="非实图构件，禁止进入结构模型"),
    ]

    meta = dict(
        version="P25.1",
        unit="mm",
        case_key=case_key,
        run_id=run.name,
        p07_report=str(p07_report),
        p13_report=str(p13_report),
        p11_runs={k: str(v) for k, v in p11_runs.items()},
        framing_runs=framing_runs,
        rf_status=rf_status,
        excluded_p13_groups=["steps", "gable"],
        roof_gap_explanation="RF 10500 mm 与 F3 7200 mm 相差 3300 mm 为正常三层建筑层高（F3 7200 -> ATTIC 10500）；闷顶层结构标高实为 10500 mm",
        hashes=dict(
            p07_elevations=sha256(p07_report.parent / cid / "elevations.json"),
            p07_frames=sha256(p07_report.parent / cid / "frames.json"),
            p13_report=sha256(p13_report),
            p13_raft=sha256(raft_path),
            p13_roof=sha256(roof_path),
            **{f"p11_{k}_columns": sha256(v / "batch" / "parts_columns.json") for k, v in p11_runs.items()},
            **{f"p12_{k}_parts": sha256(run / f"framing_{k}" / "parts.json") for k in ("F2", "F3", "ATTIC")},
        ),
        reference_read=False,
    )

    dump(run / "structure_full.json", dict(meta, elements=components))
    dump(run / "evidence.json", dict(meta, layers=evidence))
    dump(run / "pending.json", dict(meta, items=pending))
    report = dict(
        meta,
        summary=summary,
        p11_summary={
            k: dict(accepted=v["accepted"], held=v["held"], max_error_mm=v["max_error_mm"], snap_delta_mm=v["snap_delta_mm"])
            for k, v in p11_status.items()
        },
        fault_checks=dict(shift_detected=not fault_shift["ok"], drop_detected=not fault_drop["ok"], swap_detected=not fault_swap["ok"]),
        ok=True,
    )
    dump(run / "report.json", report)
    return run, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p07", type=Path, default=None, help="P07 report.json，默认取最新 p07/sample 批次")
    parser.add_argument("--p13", type=Path, default=None, help="P13 report.json，默认取最新 p13/sample 批次")
    parser.add_argument("--case", default=None, help="题号；P07∩P13 仅一题时可省略，多题必须显式指定")
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    try:
        run, report = process(args.p07, args.p13, args.case, args.root)
    except Exception as exc:
        print("P25 失败", type(exc).__name__, exc, file=sys.stderr)
        return 2
    s = report["summary"]
    print(
        f"P25 {report['case_key']} 结构总计 {s['total']} "
        f"分类 {s['by_category']} 分层 {s['by_storey']} "
        f"输出 {run / 'report.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
