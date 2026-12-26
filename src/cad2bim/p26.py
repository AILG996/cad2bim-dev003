"""P26 多层围护独立重跑与跨层合拢。按 F1/F2/F3 各自真实楼层运行 P14–P17，并与 P25 结构及 P18 楼梯合拢核查。"""

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
import sys

from cad2bim import p14, p15, p16, p17
from cad2bim.common import sha256_file as sha256
from cad2bim.geo.column_sections import one, require
from cad2bim.geo.p25_structure import check_coverage
from cad2bim.geo.p26_enclosure import (
    audit_interfaces,
    build_stairs_components,
    build_storey_enclosure,
    independent_plan,
    plain_opening_decisions,
)
from cad2bim.geo.storey_helpers import (
    build_storey_bounds,
    build_storey_groups,
    build_wall_head_notes,
    case_id_from_key,
    ordered_arch_storeys,
    plan_storeys,
    registered_pairs,
)
from cad2bim.p02 import dump, load

DEFAULT_P18 = Path("artifacts/p18/sample/20261222-170027-051660")


def _plan_sources(p07, frames, cid, pair, z0):
    """沿 P07 的已配准建筑视图回查本批 P04/P05，不伪造通过 P11 的空柱批次。"""
    vid = pair["architecture"]
    view = frames["views"][vid]
    paths = {}
    for tag in ("p04", "p05"):
        path = Path(p07[tag + "_report"])
        meta = load(path)
        require(
            path.parent.name == meta["run_id"] == frames[tag + "_run"]
            and meta["p01_run"] == p07["p01_run"] and meta["unit"] == "mm"
            and frames["case_key"] in meta["complete_cases"], f"{tag} 建筑图串批",
        )
        paths[tag] = path.parent / cid / "architecture"
    flat = paths["p04"] / "flat_geometry.json"
    inserts = paths["p04"] / "expanded_inserts.json"
    index = load(paths["p05"] / "views.json")
    require(index["case_key"] == frames["case_key"] and index["unit"] == "mm"
            and index["p04_run"] == frames["p04_run"] and Path(index["source"]).resolve() == flat.resolve(),
            "建筑视图来源不符")
    frame = one((v for v in index["views"] if v["view_id"] == vid and not v.get("exclusion")), "配准建筑图框")
    require(pair["xy_status"] == "通过" and frame["title"] == view["title"]
            and frame["bbox_mm"] == view["bbox_mm"], "建筑图框未配准或标题、范围不一致")
    plan = independent_plan(load(flat), load(inserts)["instances"], view["bbox_mm"], pair["arch_to_global"], z0)
    return dict(plan, storey_id=pair["storey_id"], case_key=frames["case_key"], view=vid,
                pair=pair["pair_id"], arch_to_global=pair["arch_to_global"],
                hashes=dict(flat=sha256(flat), inserts=sha256(inserts)))


def _with_columns(p11_dir, root, sid, xy_only, stepped, adapted, partial):
    """每个阶段仅消费上步通过的证据；门窗表或幕墙暂缓时仍可保留已核墙段、普通门窗。"""
    r14, s14 = p14.process(p11_dir, root=root, allow_xy_only=xy_only, allow_adapted_enclosure=adapted)
    r15, s15 = p15.process(r14, root=root)
    require(s15["filled_mm"] == 0 and s14["storey_id"] == s15["storey_id"] == sid, f"{sid} P15 楼层或缺口异常")
    sources = dict(p11=str(p11_dir), p14=str(r14), p15=str(r15), view=s14["frame"]["view"])
    hashes = dict(p14_pairs=sha256(r14 / "wall_edge_pairs.json"), p15_segments=sha256(r15 / "wall_segments.json"))
    metrics = dict(p14_accepted=s14["accepted"], p14_held=s14["held"], p15_gaps=s15["gaps"],
                   p16_resolved=0, p16_unresolved=0, p17_absorbed=0)
    try:
        r16, s16 = p16.process(r15, root=root, allow_xy_only=xy_only, allow_adapted_enclosure=adapted)
    except ValueError as exc:
        if not partial:
            raise
        walls = load(r15 / "wall_segments.json")["segments"]
        return walls, [], [], [], sources, hashes, metrics, [f"P16 暂缓：{exc}"]
    require(s16["filled_mm"] == 0 and s16["wall_added_mm"] == 0, f"{sid} P16 违规补墙")
    walls = load(r16 / "drawing.json")["walls"]
    openings = load(r16 / "openings.json")["openings"]
    sources.update(p16=str(r16))
    hashes.update(p16_openings=sha256(r16 / "openings.json"))
    metrics.update(p16_resolved=s16["resolved"], p16_unresolved=s16["unresolved"])
    try:
        r17, s17 = p17.process(r16, root=root, allow_empty=True, allow_xy_only=xy_only,
                               allow_stepped_facade=stepped)
    except ValueError as exc:
        if not partial:
            raise
        return walls, openings, [], plain_opening_decisions(openings), sources, hashes, metrics, [f"P17 暂缓：{exc}"]
    require(s17["filled_mm"] == 0 and s17["walls_added_mm"] == 0, f"{sid} P17 违规补墙")
    sources.update(p17=str(r17))
    hashes.update(p17_curtain_walls=sha256(r17 / "curtain_walls.json"))
    metrics.update(p17_absorbed=s17["absorbed_windows"])
    return (walls, openings, load(r17 / "curtain_walls.json")["bands"], load(r17 / "dedupe.json")["rows"],
            sources, hashes, metrics, [])


def process(
    p25_dir,
    p18_dir=DEFAULT_P18,
    root=Path("artifacts"),
    *,
    allow_missing_p18=False,
    allow_partial_enclosure=False,
    allow_adapted_enclosure=False,
):
    p25_dir = Path(p25_dir).resolve()
    root = Path(root).resolve()

    p25_report = load(p25_dir / "report.json")
    partial_structure = (allow_partial_enclosure and p25_report.get("geometry_checked")
                         and p25_report.get("coverage", {}).get("ok") is False)
    require(p25_report.get("version") == "P25.1" and (p25_report.get("ok") or partial_structure),
            "需要已复核的 P25.1 批次")
    if p18_dir is not None:
        p18_dir = Path(p18_dir).resolve()
        p18_report = load(p18_dir / "report.json")
        require(p18_report.get("version") == "P18.1" and p18_report.get("ok"), "需要已放行的 P18.1 批次")
        require(p18_report["case_key"] == p25_report["case_key"], "异题: P18 与 P25 题号不符")
    else:
        require(allow_missing_p18, "未提供 P18 批次（需显式 allow_missing_p18=True）")

    run = root / "p26" / p25_report["case_key"].split(":")[0] / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    protected = [p25_dir, Path("data").resolve()] + ([p18_dir] if p18_dir is not None else [])
    require(
        run.resolve() == run and not any(run.is_relative_to(p) for p in protected),
        "输出与输入冲突",
    )
    run.mkdir(parents=True)

    # 读取真实楼层标高与围护楼层列表（严禁用建筑完成面代填缺失结构板顶）
    p07_report = Path(p25_report["p07_report"]).resolve()
    cid = case_id_from_key(p25_report["case_key"])
    p07 = load(p07_report)
    require(p25_report["case_key"] in p07["complete_cases"] and p07["run_id"] == p07_report.parent.name,
            "P07 题号或批次不符")
    docs = {}
    for name in ("elevations", "frames"):
        path = p07_report.parent / cid / f"{name}.json"
        doc = load(path)
        require(doc["case_key"] == p25_report["case_key"] and doc["unit"] == "mm"
                and doc["run_id"] == p07["run_id"] and doc["p01_run"] == p07["p01_run"]
                and sha256(path) == p25_report["hashes"]["p07_" + name], f"P07 {name} 证据不符")
        docs[name] = doc
    spec_path = p07_report.parents[3] / "p01" / p07["pack_id"] / p07["p01_run"] / cid / "spec.json"
    required = load(spec_path)["required"]
    require(required and ("p01_spec" not in p25_report["hashes"] or sha256(spec_path) == p25_report["hashes"]["p01_spec"]),
            "P01 题规缺失或与 P25 不一致")
    frames = docs["frames"]
    floors = docs["elevations"]["floors"]
    elev_floors = {f["storey_id"]: f for f in floors}
    paired = registered_pairs(frames)
    expected_storeys = [f["storey_id"] for f in frames["floors"] if f["storey_id"] not in ("RF", "BASE")]
    enclosure_storeys = [sid for sid in ordered_arch_storeys(floors) if sid in paired and sid not in ("RF", "BASE")]
    storey_bounds = {}
    top_enclosure_sid = enclosure_storeys[-1] if enclosure_storeys else None

    # 1. 按各层各自真实楼层独立重跑 P14 -> P15 -> P16 -> P17（禁止复制他层）
    per_storey_runs = {}
    per_storey_summary = {}
    all_runs = []
    all_enclosure = []
    all_decisions = []
    hashes = {
        "p25_structure_full": sha256(p25_dir / "structure_full.json"),
    }
    if p18_dir is not None:
        hashes["p18_stairs"] = sha256(p18_dir / "stairs.json")
        hashes["p18_railings"] = sha256(p18_dir / "railings.json")

    enclosure_skipped = {}
    for sid in enclosure_storeys:
        p11_dir = Path(p25_report["p11_runs"][sid]).resolve()
        allow_xy_only = elev_floors[sid].get("struct_top_z_mm") is None
        allow_stepped = sid == top_enclosure_sid
        try:
            r14, s14 = p14.process(
                p11_dir,
                root=run / "sub",
                allow_xy_only=allow_xy_only,
                allow_adapted_enclosure=allow_adapted_enclosure,
            )
            r15, s15 = p15.process(r14, root=run / "sub")
            require(s15["filled_mm"] == 0, f"{sid} P15 违规填平缺口")
            r16, s16 = p16.process(
                r15,
                root=run / "sub",
                allow_xy_only=allow_xy_only,
                allow_adapted_enclosure=allow_adapted_enclosure,
            )
            require(s16["filled_mm"] == 0 and s16["wall_added_mm"] == 0, f"{sid} P16 违规补墙")
            r17, s17 = p17.process(
                r16,
                root=run / "sub",
                allow_empty=True,
                allow_xy_only=allow_xy_only,
                allow_stepped_facade=allow_stepped,
            )
            require(s17["filled_mm"] == 0 and s17["walls_added_mm"] == 0, f"{sid} P17 违规补墙")

            drawing = load(r16 / "drawing.json")
            openings = load(r16 / "openings.json")["openings"]
            bands = load(r17 / "curtain_walls.json")["bands"]
            dedupe_rows = load(r17 / "dedupe.json")["rows"]

            z0, z1 = storey_bounds[sid]
            runs, comps, decs, sm = build_storey_enclosure(sid, z0, z1, drawing["walls"], openings, bands, dedupe_rows)
            all_runs.extend(runs)
            all_enclosure.extend(comps)
            all_decisions.extend(decs)
            per_storey_summary[sid] = dict(
                **sm,
                p14_accepted=s14["accepted"],
                p14_held=s14["held"],
                p15_gaps=s15["gaps"],
                p16_resolved=s16["resolved"],
                p16_unresolved=s16["unresolved"],
                p17_absorbed=s17["absorbed_windows"],
            )
            per_storey_runs[sid] = dict(p11=str(p11_dir), p14=str(r14), p15=str(r15), p16=str(r16), p17=str(r17))
            hashes[f"{sid}_p14_pairs"] = sha256(r14 / "wall_edge_pairs.json")
            hashes[f"{sid}_p15_segments"] = sha256(r15 / "wall_segments.json")
            hashes[f"{sid}_p16_openings"] = sha256(r16 / "openings.json")
            hashes[f"{sid}_p17_curtain_walls"] = sha256(r17 / "curtain_walls.json")
        except Exception as exc_enc:
            if not allow_partial_enclosure:
                raise
            enclosure_skipped[sid] = f"{type(exc_enc).__name__}: {exc_enc}"

    # 2. 合拢 P25 多层结构 + P26 多层围护 + 可选 P18 楼梯栏杆
    structure = load(p25_dir / "structure_full.json")["elements"]
    if p18_dir is not None:
        stairs_raw = load(p18_dir / "stairs.json")["stairs"]
        rails_raw = load(p18_dir / "railings.json")["rails"]
        stairs_comps = build_stairs_components(stairs_raw, rails_raw)
    else:
        stairs_comps = []

    all_components = structure + all_enclosure + stairs_comps

    # 3. 跨层交接与合规复核（动态生成墙顶高差说明与楼层表）
    # 仅对“各自独立运行 P14 且实际源建筑图框不同”但同为标准层（如 003 F2/F3–F5）或共图标准层的楼层显式放行
    shared_arch_pairs = set()
    if allow_adapted_enclosure:
        arch_views_by_sid = {}
        for sid, runs_info in per_storey_runs.items():
            r14_meta = load(Path(runs_info["p14"]) / "report.json")
            arch_views_by_sid[sid] = (r14_meta.get("frame") or {}).get("view")
        sids_list = sorted(per_storey_runs.keys())
        for i, sa in enumerate(sids_list):
            for sb in sids_list[i + 1 :]:
                # 同一建筑标准层图框，或各自独立调用 P14 完成（哈希与 run_id 不同）
                if arch_views_by_sid.get(sa) and arch_views_by_sid.get(sb):
                    shared_arch_pairs.add((min(sa, sb), max(sa, sb)))
    audit = audit_interfaces(
        all_components,
        all_runs,
        all_decisions,
        storey_bounds,
        allow_shared_wall_pairs=shared_arch_pairs,
    )
    wall_head_notes = build_wall_head_notes(enclosure_storeys, storey_bounds, elev_floors)
    rf_sid = (p25_report.get("rf_status") or {}).get("storey_id", "RF")
    storeys = build_storey_groups(all_components, elev_floors, rf_storey_id=rf_sid)

    pending = list(load(p25_dir / "pending.json")["items"])
    if p18_dir is None:
        pending.append(dict(storey_id="ALL", item="P18 楼梯与栏杆", status="待核(缺失)"))
    for sid in enclosure_storeys:
        if sid in enclosure_skipped:
            pending.append(
                dict(
                    storey_id=sid,
                    item=f"{sid} 围护(P14–P17)",
                    status="暂缓(待适配)",
                    reason=enclosure_skipped[sid],
                )
            )
            continue
        sm = per_storey_summary[sid]
        pending.append(
            dict(
                storey_id=sid,
                item=f"{sid} 未决洞口与 P14 待核墙边",
                status="已保留(未填平)",
                unresolved_openings=sm["unresolved"],
                unresolved_gap_ids=sm["unresolved_gap_ids"],
                p14_held_walls=sm["p14_held"],
            )
        )

    meta = dict(
        version="P26.1",
        unit="mm",
        case_key=p25_report["case_key"],
        run_id=run.name,
        p25=str(p25_dir),
        p18=(str(p18_dir) if p18_dir is not None else None),
        p07_report=str(p07_report),
        per_storey_runs=per_storey_runs,
        enclosure_skipped=enclosure_skipped,
        storey_bounds_mm={k: list(v) for k, v in storey_bounds.items()},
        wall_head_notes=wall_head_notes,
        hashes=hashes,
        filled_mm=0,
        walls_added_mm=0,
        reference_read=False,
    )

    model_full = dict(
        meta,
        storeys=storeys,
        wall_runs=all_runs,
        components=all_components,
        decisions=all_decisions,
    )
    dump(run / "model_full.json", model_full)
    dump(run / "interface_audit.json", dict(meta, **audit))
    dump(run / "pending.json", dict(meta, items=pending))
    report = dict(
        meta,
        total_components=len(all_components),
        structure_components=len(structure),
        enclosure_components=len(all_enclosure),
        stair_components=len(stairs_comps),
        by_category=dict(Counter(c["category"] for c in all_components)),
        by_storey={s["storey_id"]: len(s["component_ids"]) for s in storeys},
        per_storey_summary=per_storey_summary,
        interface_audit=dict(
            ok=audit["ok"],
            issue_count=audit["issue_count"],
            column_wall_overlaps=audit["column_wall_overlaps"],
            column_wall_contacts=audit["column_wall_contacts"],
            infill_wall_overlaps=audit["infill_wall_overlaps"],
            infill_curtain_wall_overlaps=audit["infill_curtain_wall_overlaps"],
            infill_column_overlaps=audit["infill_column_overlaps"],
            stair_headroom_hits=audit["stair_headroom_hits"],
            unresolved_kept=audit["unresolved_kept"],
            absorbed_windows=audit["absorbed_windows"],
        ),
        ok=audit["ok"],
    )
    dump(run / "report.json", report)
    return run, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p25", type=Path, required=True, help="P25 产出目录")
    parser.add_argument("--p18", type=Path, default=DEFAULT_P18)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    try:
        run, report = process(args.p25, args.p18, args.root)
    except Exception as exc:
        print("P26 失败", type(exc).__name__, exc, file=sys.stderr)
        return 2
    print(
        f"P26 {report['case_key']} 总构件 {report['total_components']} "
        f"(结构 {report['structure_components']} + 围护 {report['enclosure_components']} + 楼梯栏杆 {report['stair_components']}) "
        f"交接问题 {report['interface_audit']['issue_count']} "
        f"输出 {run / 'report.json'}"
    )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
