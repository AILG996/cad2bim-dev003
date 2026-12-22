"""P20 多建、漏建与版本对比。只对照已放行批次，不读取参考模型。"""

import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import sys
import webbrowser

from cad2bim.geo.column_sections import require
from cad2bim.geo.compare import build, demos, expected_inventory, actual_inventory
from cad2bim.p02 import dump, embedded, load


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def latest(pattern):
    folders = [
        path.parent
        for path in Path(".").glob(pattern)
        if load(path).get("ok")
    ]
    require(folders, "缺少批次 " + pattern)
    return max(folders, key=lambda path: path.name).resolve()


def process(p19, root=Path("artifacts")):
    p19 = p19.resolve()
    p19_report = load(p19 / "report.json")
    require(p19_report.get("version") == "P19.1" and p19_report.get("ok"), "需要 P19.1 批次")
    require(p19_report.get("run_id") == p19.name, "P19 批次目录不符")
    model = load(p19 / "model.json")
    components = model["components"]
    runs = model["wall_runs"]
    require(len(components) == 154 and len(runs) == 66, "P19 合并模型数量不符")
    p18 = Path(p19_report["p18"])
    p17 = Path(p19_report["p17"])
    p16 = Path(p19_report["p16"])
    p15 = Path(p19_report["p15"])
    p11 = Path(load(p16 / "report.json")["p11"])
    p12 = latest("artifacts/p12/*/*/report.json")
    p13 = latest("artifacts/p13/*/*/report.json")
    p11_report = load(p11 / "report.json")
    p12_report = load(p12 / "report.json")
    p13_report = load(p13 / "report.json")
    p15_report = load(p15 / "report.json")
    p16_report = load(p16 / "report.json")
    p17_report = load(p17 / "report.json")
    p18_report = load(p18 / "report.json")
    expected = expected_inventory(
        p11_report,
        p12_report,
        p13_report,
        p15_report,
        p16_report,
        p17_report,
        p18_report,
    )
    actual = actual_inventory(components)
    walls = load(p16 / "drawing.json")["walls"]
    openings = load(p16 / "openings.json")["openings"]
    bands = load(p17 / "curtain_walls.json")["bands"]
    stairs = load(p18 / "stairs.json")["stairs"]
    rails = load(p18 / "railings.json")["rails"]
    before = dict(
        wall_segment=p15_report["segments"],
        door=p16_report["doors"],
        window=p16_report["windows"],
        curtain_wall=p17_report["bands"],
        curtain_panel=p17_report["panels"],
        stair=p18_report["stairs"],
        stair_flight=p18_report["flights"],
        stair_landing=p18_report["landings"],
        railing=p18_report["stair_rails"] + p18_report["terrace_rails"],
    )
    rows, issues, versions, summary = build(
        expected,
        actual,
        components,
        runs,
        walls,
        openings,
        bands,
        stairs,
        rails,
        before,
    )
    require(summary["missing_structure"] == 45, "漏建结构数量不符")
    require(summary["overbuilt_total"] == 0, "不应有多建构件")
    require(summary["parent_errors"] == 0 and summary["duplicates"] == 0, "父级或编号异常")
    require(summary["shifts"] == 0, "合并几何相对上游发生位移")
    summary.update(
        version="P20.1",
        unit="mm",
        case_key=p19_report["case_key"],
        storey_id=p19_report["storey_id"],
        expected_total=summary["expected_total"],
        ifc_generated=False,
        reference_read=False,
        ok=True,
    )
    summary["warnings"] = [
        "P19 只合并围护与楼梯，P11–P13 的 45 个结构构件未进入模型",
        "F1/F3 围护没有上游批次，不列为漏建",
        "版本对比以 P18 交付为基准，P19 新增 17 过梁、4 窗下墙并移除 1 扇并入幕墙的窗",
    ]
    run = (
        root.resolve()
        / "p20"
        / p19_report["case_key"].split(":")[0]
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    require(
        run.resolve() == run
        and not any(
            run.is_relative_to(path)
            for path in (p19, p18, p17, p16, p15, Path("data").resolve(), Path("src").resolve())
        ),
        "输出与输入冲突",
    )
    run.mkdir(parents=True)
    meta = dict(
        version="P20.1",
        unit="mm",
        case_key=p19_report["case_key"],
        storey_id=p19_report["storey_id"],
        run_id=run.name,
        p19=str(p19),
        p19_run_id=p19_report["run_id"],
        p18=str(p18),
        p17=str(p17),
        p16=str(p16),
        p15=str(p15),
        p13=str(p13),
        p12=str(p12),
        p11=str(p11),
        hashes=dict(
            p19_model=sha256(p19 / "model.json"),
            p19_dedupe=sha256(p19 / "dedupe.json"),
            p11_report=sha256(p11 / "report.json"),
            p12_report=sha256(p12 / "report.json"),
            p13_report=sha256(p13 / "report.json"),
        ),
        note="多建、漏建只对照 P11–P18 已放行批次；版本对比以 P18 交付为基准，不读参考模型。",
    )
    report = dict(meta, **summary)
    dump(run / "inventory.json", dict(meta, rows=rows, expected=expected, actual=actual))
    dump(run / "issues.json", dict(meta, issues=issues))
    dump(run / "versions.json", dict(meta, rows=versions))
    demo = demos()
    dump(run / "demo.json", demo)
    dump(run / "report.json", report)
    web = dict(report=report, rows=rows, issues=issues, versions=versions, demo=demo)
    template = Path(__file__).with_suffix(".html").read_text("utf8")
    (run / "index.html").write_text(template.replace("/*DATA*/", embedded(web)), "utf8")
    return run, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p19", type=Path)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    try:
        folder = args.p19 or max(
            (
                path.parent
                for path in Path("artifacts/p19").glob("*/*/report.json")
                if load(path).get("ok")
            ),
            key=lambda path: path.name,
        )
        run, status = process(folder, args.root)
    except (ValueError, TypeError, KeyError, IndexError, RuntimeError, OSError) as exc:
        print("P20 暂缓", exc, file=sys.stderr)
        return 2
    print(
        "P20",
        status["case_key"],
        "漏建",
        status["missing_total"],
        "结构",
        status["missing_structure"],
        "多建",
        status["overbuilt_total"],
        "问题",
        status["issues"],
        "版本新增",
        len(status["version_added"]),
        "移除",
        len(status["version_removed"]),
        run / "index.html",
    )
    if args.open:
        webbrowser.open((run / "index.html").resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
