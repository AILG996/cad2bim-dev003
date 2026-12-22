"""P19 整楼合并去重。把 P16 门窗、P17 幕墙、P18 楼梯栏杆并入同一模型。"""

import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import sys
import webbrowser

from cad2bim.geo.column_sections import require
from cad2bim.geo.merge import build, demos
from cad2bim.p02 import dump, embedded, load


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def process(p18, root=Path("artifacts")):
    p18 = p18.resolve()
    p18_report = load(p18 / "report.json")
    require(p18_report.get("version") == "P18.1" and p18_report.get("ok"), "需要 P18.1 批次")
    require(p18_report.get("run_id") == p18.name, "P18 批次目录不符")
    stairs = load(p18 / "stairs.json")["stairs"]
    rails = load(p18 / "railings.json")["rails"]
    require(len(stairs) == 2 and len(rails) == 8, "P18 楼梯或栏杆数量不符")
    p17 = Path(p18_report["p17"]).resolve()
    p17_report = load(p17 / "report.json")
    bands = load(p17 / "curtain_walls.json")["bands"]
    dedupe_rows = load(p17 / "dedupe.json")["rows"]
    require(len(bands) == 4 and len(dedupe_rows) == 22, "P17 幕墙或去重数量不符")
    p16 = Path(p18_report["p16"]).resolve()
    p16_report = load(p16 / "report.json")
    openings = load(p16 / "openings.json")["openings"]
    drawing = load(p16 / "drawing.json")
    require(len(openings) == 22 and len(drawing["walls"]) == 80, "P16 门窗或墙数量不符")
    p15 = Path(p16_report["p15"]).resolve()
    p15_report = load(p15 / "report.json")
    require(p15_report.get("runs") == 66 and p15_report.get("segments") == 80, "P15 墙跑数量不符")
    levels = {row["storey_id"]: row["z_mm"] for row in p18_report["storeys"]}
    require(levels == {"F1": 0, "F2": 3900, "F3": 7200}, "楼层标高不符")
    runs, components, decisions, summary = build(
        drawing["walls"],
        openings,
        bands,
        dedupe_rows,
        stairs,
        rails,
        levels,
    )
    require(summary["wall_runs"] == 66 and summary["wall_segments"] == 80, "合并墙跑不符")
    require(summary["lintels"] == 17 and summary["sills"] == 4, "补洞数量不符")
    require(summary["doors"] == 12 and summary["windows"] == 3, "门窗合并数量不符")
    require(summary["components"] == 154, "合并构件数量不符")
    summary.update(
        version="P19.1",
        unit="mm",
        case_key=p18_report["case_key"],
        storey_id=p18_report["storey_id"],
        levels_mm=levels,
        walls_added_mm=0,
        ifc_generated=False,
        reference_read=False,
        ok=True,
    )
    summary["warnings"] = [
        "只合并 001 二层建筑围护与一层至三层楼梯；F1/F3 暂无墙、门窗和幕墙",
        "墙高按 3900–7200 的 3300 mm 暂定，未并入梁板柱",
        "门窗洞由墙段、过梁、窗下墙围合；6 个未决洞口不补",
    ]
    run = (
        root.resolve()
        / "p19"
        / p18_report["case_key"].split(":")[0]
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    require(
        run.resolve() == run
        and not any(
            run.is_relative_to(path)
            for path in (p18, p17, p16, Path("data").resolve(), Path("src").resolve())
        ),
        "输出与输入冲突",
    )
    run.mkdir(parents=True)
    meta = dict(
        version="P19.1",
        unit="mm",
        case_key=p18_report["case_key"],
        storey_id=p18_report["storey_id"],
        run_id=run.name,
        p18=str(p18),
        p18_run_id=p18_report["run_id"],
        p17=str(p17),
        p17_run_id=p17_report["run_id"],
        p16=str(p16),
        p16_run_id=p16_report["run_id"],
        p15=str(p15),
        p15_run_id=p15_report["run_id"],
        hashes=dict(
            p18_stairs=sha256(p18 / "stairs.json"),
            p18_railings=sha256(p18 / "railings.json"),
            p17_walls=sha256(p17 / "curtain_walls.json"),
            p17_dedupe=sha256(p17 / "dedupe.json"),
            p16_openings=sha256(p16 / "openings.json"),
            p16_drawing=sha256(p16 / "drawing.json"),
        ),
        note="整楼合并只做父级归并与同区去重；墙洞由墙段、过梁和窗下墙围合，未生成 IFC。",
    )
    storeys = []
    for storey_id in ("F1", "F2", "F3"):
        storeys.append(
            dict(
                storey_id=storey_id,
                z_mm=levels[storey_id],
                component_ids=[
                    item["component_id"] for item in components if item["storey_id"] == storey_id
                ],
            )
        )
    report = dict(meta, **summary)
    report["storey_counts"] = [
        dict(storey_id=row["storey_id"], z_mm=row["z_mm"], components=len(row["component_ids"]))
        for row in storeys
    ]
    model = dict(meta, storeys=storeys, wall_runs=runs, components=components, decisions=decisions)
    dump(run / "model.json", model)
    dump(run / "dedupe.json", dict(meta, decisions=decisions))
    demo = demos()
    dump(run / "demo.json", demo)
    dump(run / "report.json", report)
    web = dict(report=report, model=model, decisions=decisions, demo=demo)
    template = Path(__file__).with_suffix(".html").read_text("utf8")
    (run / "index.html").write_text(template.replace("/*DATA*/", embedded(web)), "utf8")
    return run, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p18", type=Path)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    try:
        folder = args.p18 or max(
            (
                path.parent
                for path in Path("artifacts/p18").glob("*/*/report.json")
                if load(path).get("ok")
            ),
            key=lambda path: path.name,
        )
        run, status = process(folder, args.root)
    except (ValueError, TypeError, KeyError, IndexError, RuntimeError, OSError) as exc:
        print("P19 暂缓", exc, file=sys.stderr)
        return 2
    print(
        "P19",
        status["case_key"],
        "墙跑",
        status["wall_runs"],
        "构件",
        status["components"],
        "补洞",
        status["lintels"] + status["sills"],
        "去重",
        status["decisions"],
        run / "index.html",
    )
    if args.open:
        webbrowser.open((run / "index.html").resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
