"""P26 多层围护独立重跑与跨层合拢。按 F1/F2/F3 各自真实楼层运行 P14–P17，并与 P25 结构及 P18 楼梯合拢核查。"""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
from pathlib import Path
import sys

from cad2bim import p14, p15, p16, p17
from cad2bim.geo.column_sections import require
from cad2bim.geo.p26_enclosure import (
    audit_interfaces,
    build_stairs_components,
    build_storey_enclosure,
)
from cad2bim.p02 import dump, load

DEFAULT_P18 = Path("artifacts/p18/sample/20261222-170027-051660")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def process(p25_dir, p18_dir=DEFAULT_P18, root=Path("artifacts")):
    p25_dir = Path(p25_dir).resolve()
    p18_dir = Path(p18_dir).resolve()
    root = Path(root).resolve()

    p25_report = load(p25_dir / "report.json")
    require(p25_report.get("version") == "P25.1" and p25_report.get("ok"), "需要已放行的 P25.1 批次")
    p18_report = load(p18_dir / "report.json")
    require(p18_report.get("version") == "P18.1" and p18_report.get("ok"), "需要已放行的 P18.1 批次")
    require(p18_report["case_key"] == p25_report["case_key"], "异题: P18 与 P25 题号不符")

    run = root / "p26" / p25_report["case_key"].split(":")[0] / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    require(
        run.resolve() == run and not any(run.is_relative_to(p) for p in (p25_dir, p18_dir, Path("data").resolve())),
        "输出与输入冲突",
    )
    run.mkdir(parents=True)

    # 读取真实楼层标高（严禁用建筑完成面 0 mm 代填 F1 结构板顶）
    p07_report = Path(p25_report["p07_report"]).resolve()
    cid = p25_report["case_key"].split(":")[1]
    elev_floors = {f["storey_id"]: f for f in load(p07_report.parent / cid / "elevations.json")["floors"]}
    storey_bounds = {
        "F1": (float(elev_floors["F1"]["arch_finish_z_mm"]), float(elev_floors["F2"]["arch_finish_z_mm"])),
        "F2": (float(elev_floors["F2"]["arch_finish_z_mm"]), float(elev_floors["F3"]["arch_finish_z_mm"])),
        "F3": (float(elev_floors["F3"]["arch_finish_z_mm"]), float(elev_floors["ATTIC"]["arch_finish_z_mm"])),
    }

    # 1. 按 F1 / F2 / F3 各自真实楼层独立重跑 P14 -> P15 -> P16 -> P17（禁止复制二层）
    per_storey_runs = {}
    per_storey_summary = {}
    all_runs = []
    all_enclosure = []
    all_decisions = []
    hashes = {
        "p25_structure_full": sha256(p25_dir / "structure_full.json"),
        "p18_stairs": sha256(p18_dir / "stairs.json"),
        "p18_railings": sha256(p18_dir / "railings.json"),
    }

    for sid in ("F1", "F2", "F3"):
        p11_dir = Path(p25_report["p11_runs"][sid]).resolve()
        r14, s14 = p14.process(p11_dir, root=run / "sub", allow_xy_only=(sid == "F1"))
        r15, s15 = p15.process(r14, root=run / "sub")
        require(s15["filled_mm"] == 0, f"{sid} P15 违规填平缺口")
        r16, s16 = p16.process(r15, root=run / "sub", allow_xy_only=(sid == "F1"))
        require(s16["filled_mm"] == 0 and s16["wall_added_mm"] == 0, f"{sid} P16 违规补墙")
        r17, s17 = p17.process(
            r16,
            root=run / "sub",
            allow_empty=True,
            allow_xy_only=(sid == "F1"),
            allow_stepped_facade=(sid == "F3"),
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

    # 2. 合拢 P25 多层结构 + P26 三层围护 + P18 楼梯栏杆
    structure = load(p25_dir / "structure_full.json")["elements"]
    stairs_raw = load(p18_dir / "stairs.json")["stairs"]
    rails_raw = load(p18_dir / "railings.json")["rails"]
    stairs_comps = build_stairs_components(stairs_raw, rails_raw)

    all_components = structure + all_enclosure + stairs_comps

    # 3. 跨层交接与合规复核
    audit = audit_interfaces(all_components, all_runs, all_decisions, storey_bounds)
    # 记录墙顶与上层结构板顶/底的交接净空说明（供 P27 导出/评测明确边界）
    wall_head_notes = [
        dict(storey_id="F1", wall_z_mm=[0.0, 3900.0], upper_struct_top_mm=3800.0, note="墙顶 3900 高于 F2 结构板顶 3800（100 mm 建筑面层厚），沿用 P19 层高口径"),
        dict(storey_id="F2", wall_z_mm=[3900.0, 7200.0], upper_struct_top_mm=7100.0, note="墙顶 7200 高于 F3 结构板顶 7100（100 mm 建筑面层厚），沿用 P19 层高口径"),
        dict(storey_id="F3", wall_z_mm=[7200.0, 10500.0], upper_struct_top_mm=10500.0, note="墙顶 10500 与闷顶层结构板顶 10500 齐平"),
    ]

    # 按 BASE / F1 / F2 / F3 / ATTIC / RF 分组楼层表
    storey_order = [
        ("BASE", -800.0),
        ("F1", 0.0),
        ("F2", 3900.0),
        ("F3", 7200.0),
        ("ATTIC", 10500.0),
        ("RF", 10500.0),
    ]
    storeys = [
        dict(
            storey_id=sid,
            z_mm=z_mm,
            ready_3d=(False if sid in ("F1", "RF") else True),
            component_ids=[c["component_id"] for c in all_components if c.get("storey_id") == sid],
        )
        for sid, z_mm in storey_order
    ]

    pending = list(load(p25_dir / "pending.json")["items"])
    for sid in ("F1", "F2", "F3"):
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
        p18=str(p18_dir),
        p07_report=str(p07_report),
        per_storey_runs=per_storey_runs,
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
