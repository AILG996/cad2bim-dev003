"""P16 门窗定位与开洞。只消费 P15 门洞、洞口候选，回查建筑图门窗表与图块。"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import webbrowser

from cad2bim.common import sha256_file as sha256
from cad2bim.geo.column_sections import one, require
from cad2bim.geo.framing_sources import DrawingSet
from cad2bim.geo.openings import build, block_record, demos, parse_schedule
from cad2bim.p02 import dump, embedded, load
from cad2bim.p15 import delivery, read_pairs


def read_handoff(p15):
    """按 P14 原始交付复算，避免把异批墙段、错位缺口或错改分类用于开洞。"""
    report = load(p15 / "report.json")
    require(report.get("version") == "P15.1" and report.get("ok"), "需要 P15.1 批次")
    require(report.get("run_id") == p15.name, "P15 批次目录不符")
    p14 = Path(report["p14"]).resolve()
    wall = read_pairs(p14)
    _, _, summary, walls, gaps = delivery(p14, wall, p15.name)
    require(report == summary, "P15 报告与 P14 复算不一致")
    # JSON 数组对应内存中的列表或元组，统一后逐字段对照。
    for filename, expected in (("wall_segments.json", walls), ("gaps.json", gaps)):
        actual = load(p15 / filename)
        require(actual == json.loads(json.dumps(expected, allow_nan=False)),
                f"P15 {filename} 与 P14 复算不一致")
    return report, wall, gaps["gaps"], {row["id"]: row for row in walls["segments"]}


def process(p15, root=Path("artifacts"), *, allow_xy_only=False, allow_adapted_enclosure=False):
    p15 = p15.resolve()
    p15_report, p14_wall, gaps, walls = read_handoff(p15)
    p14 = Path(p15_report["p14"]).resolve()
    p11 = load(Path(p14_wall["p11"]) / "report.json")
    storey_id = p14_wall["storey_id"]
    ds = DrawingSet(
        Path(p11["p07_report"]),
        p14_wall["case_key"].split(":")[1],
        storey_id,
        allow_xy_only=allow_xy_only,
    )
    pair = one(
        (row for row in ds.fr["pairs"] if row["pair_id"] == p14_wall["frame"]["pair"]),
        "门窗图",
    )
    _, ctx = ds.view(ds.fr["views"][pair["structure"]]["title"], "architecture")
    require(
        ctx["pair"] == pair["pair_id"]
        and ctx["view"] == pair["architecture"]
        and ctx["title"] == ds.fr["views"][pair["architecture"]]["title"],
        "门窗图串批",
    )
    p04 = ds.roots["p04"] / "architecture"
    flat = load(p04 / "flat_geometry.json")
    instances = load(p04 / "expanded_inserts.json")["instances"]
    schedule = parse_schedule(flat, allow_short_codes=allow_adapted_enclosure)
    if not allow_adapted_enclosure:
        require(schedule["note"] is not None, "缺少门窗编号说明")
    view = ds.fr["views"][pair["architecture"]]["bbox_mm"]
    matrix = pair["arch_to_global"]
    blocks = [
        item
        for item in (block_record(instance, matrix, view, schedule) for instance in instances)
        if item is not None
    ]
    raw_blocks = [
        item
        for item in instances
        if item["name"].startswith(("$DorLib2D", "$WINLIB2D", "$TCHSYS$WIN2D", "$TCHSYS$DOOR2D", "$TCHSYS$APDOOR2D"))
        or (allow_adapted_enclosure and any(k in item["name"] for k in ("门", "窗")))
    ]
    if not allow_adapted_enclosure:
        require(blocks, "没有可用的门窗块")
    storey_z = ds.floor["arch_finish_z_mm"]
    require(storey_z is not None, "建筑完成面标高未就绪")
    openings, summary = build(gaps, blocks, schedule, storey_z, walls)
    expected = p15_report["gap_types"].get("door", 0) + p15_report["gap_types"].get(
        "opening", 0
    )
    require(
        summary["eligible"] == expected
        and summary["resolved"] + summary["unresolved"] == expected,
        "门窗候选数量不符",
    )
    changes = []
    for row in openings:
        if row["gap_type"] != row["category"] and row["category"] != "unresolved":
            changes.append(dict(gap=row["gap_id"], before=row["gap_type"], after=row["category"]))
    summary.update(
        version="P16.1",
        unit="mm",
        case_key=p15_report["case_key"],
        storey_id=p15_report["storey_id"],
        storey_base_z_mm=storey_z,
        struct_top_z_mm=ds.floor["struct_top_z_mm"],
        blocks_scanned=len(raw_blocks),
        blocks_in_view=len(blocks),
        blocks_matched=sum(row["block"] is not None for row in openings),
        schedule_rows=len(schedule["entries"]),
        schedule_codes=len(schedule["by_code"]),
        schedule_issues=schedule["issues"],
        schedule_note=schedule["note"],
        category_changes=changes,
        door_ids=[row["opening_id"] for row in openings if row["category"] == "door"],
        window_ids=[row["opening_id"] for row in openings if row["category"] == "window"],
        unresolved_ids=[row["opening_id"] for row in openings if row["category"] == "unresolved"],
        heights_known=sum(row["height_mm"] is not None for row in openings),
        ok=True,
    )
    run = (
        root.resolve()
        / "p16"
        / p15_report["case_key"].split(":")[0]
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    require(
        run.resolve() == run
        and not any(
            run.is_relative_to(path)
            for path in (p15, p14, Path("data").resolve(), Path("src").resolve())
        ),
        "输出与输入冲突",
    )
    run.mkdir(parents=True)
    meta = dict(
        version="P16.1",
        unit="mm",
        case_key=p15_report["case_key"],
        storey_id=p15_report["storey_id"],
        run_id=run.name,
        p15=str(p15),
        p15_run_id=p15_report["run_id"],
        p14=str(p14),
        p14_run_id=p14_wall["run_id"],
        p11=str(Path(p14_wall["p11"])),
        p07=str(Path(p11["p07_report"])),
        p04=str(ds.roots["p04"]),
        frame=p15_report["frame"],
        origin_mm=p15_report["origin_mm"],
        storey_base_z_mm=storey_z,
        hashes=dict(
            p15_gaps=sha256(p15 / "gaps.json"),
            p15_walls=sha256(p15 / "wall_segments.json"),
            p14_pairs=sha256(p14 / "wall_edge_pairs.json"),
            p04_flat=sha256(p04 / "flat_geometry.json"),
            p04_inserts=sha256(p04 / "expanded_inserts.json"),
        ),
        note=schedule["note"],
    )
    report = dict(meta, **{key: value for key, value in summary.items() if key != "version"})
    dump(run / "openings.json", dict(meta, openings=openings))
    dump(
        run / "schedule.json",
        dict(meta, entries=schedule["entries"], note=schedule["note"], issues=schedule["issues"]),
    )
    dump(
        run / "drawing.json",
        dict(meta, walls=list(walls.values()), gaps=gaps, blocks=blocks, frame=ctx),
    )
    demo = demos()
    dump(run / "demo.json", demo)
    dump(run / "report.json", report)
    web = dict(
        report=report,
        openings=openings,
        walls=list(walls.values()),
        gaps=gaps,
        blocks=blocks,
        schedule=dict(entries=schedule["entries"], note=schedule["note"]),
        demo=demo,
    )
    template = Path(__file__).with_suffix(".html").read_text("utf8")
    (run / "index.html").write_text(template.replace("/*DATA*/", embedded(web)), "utf8")
    return run, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p15", type=Path)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    try:
        folder = args.p15 or max(
            (
                path.parent
                for path in Path("artifacts/p15").glob("*/*/report.json")
                if load(path).get("ok")
            ),
            key=lambda path: path.name,
        )
        run, status = process(folder, args.root)
    except (ValueError, TypeError, KeyError, IndexError, RuntimeError, OSError) as exc:
        print("P16 暂缓", exc, file=sys.stderr)
        return 2
    print(
        "P16",
        status["case_key"],
        "门窗",
        status["resolved"],
        "门",
        status["doors"],
        "窗",
        status["windows"],
        "未决",
        status["unresolved"],
        "开洞",
        status["voids"],
        run / "index.html",
    )
    if args.open:
        webbrowser.open((run / "index.html").as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
