"""P20 多建、漏建与版本对比。显式绑定已放行上游批次，排除 TEST 与异题分组，不读取参考模型。"""

import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import sys
import webbrowser

from cad2bim.geo.column_sections import require
from cad2bim.geo.compare import (
    actual_inventory,
    build,
    collect_structure_expected,
    demos,
    expected_inventory,
)
from cad2bim.p02 import dump, embedded, load


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_bound_dir(explicit, report_value, label):
    chosen = explicit or (Path(report_value) if report_value else None)
    require(chosen is not None, f"P20 必须显式绑定 {label} 批次（传入 --{label.lower()} 或在 P19 报告中绑定）")
    folder = Path(chosen).resolve()
    require(folder.is_dir() and (folder / "report.json").is_file(), f"{label} 批次目录或 report.json 不存在: {folder}")
    return folder


def process(p19, root=Path("artifacts"), *, p12=None, p13=None, p11=None):
    p19 = Path(p19).resolve()
    p19_report = load(p19 / "report.json")
    require(
        p19_report.get("version") in ("P19.1", "P19.2") and p19_report.get("ok"),
        "需要已放行的 P19 批次",
    )
    require(p19_report.get("run_id") == p19.name, "P19 批次目录不符")
    case_key = p19_report["case_key"]
    model = load(p19 / "model.json")
    components = model["components"]
    runs = model["wall_runs"]
    require(len(components) == p19_report["components"], "P19 model.json 构件数与 report.json 不符")
    require(len(runs) == p19_report["wall_runs"], "P19 model.json 墙跑数与 report.json 不符")

    p18 = Path(p19_report["p18"]).resolve()
    p17 = Path(p19_report["p17"]).resolve()
    p16 = Path(p19_report["p16"]).resolve()
    p15 = Path(p19_report["p15"]).resolve()
    p15_report = load(p15 / "report.json")
    p16_report = load(p16 / "report.json")
    p17_report = load(p17 / "report.json")
    p18_report = load(p18 / "report.json")
    for label, folder, rep in (("P15", p15, p15_report), ("P16", p16, p16_report), ("P17", p17, p17_report), ("P18", p18, p18_report)):
        require(rep.get("ok") and rep.get("run_id") == folder.name, f"{label} 批次未放行或目录不符")
        require(rep.get("case_key") == case_key, f"异题: {label} 属于 {rep.get('case_key')}，与 P19 {case_key} 不符")

    p11_dir = _resolve_bound_dir(p11, p19_report.get("p11") or p16_report.get("p11"), "P11")
    p12_dir = _resolve_bound_dir(p12, p19_report.get("p12"), "P12")
    p13_dir = _resolve_bound_dir(p13, p19_report.get("p13"), "P13")

    p11_report = load(p11_dir / "report.json")
    p12_report = load(p12_dir / "report.json")
    p13_report = load(p13_dir / "report.json")

    structure_pack = collect_structure_expected(p11_dir, p12_dir, p13_dir, case_key)
    expected = expected_inventory(
        p11_report,
        p12_report,
        p13_report,
        p15_report,
        p16_report,
        p17_report,
        p18_report,
        case_key=case_key,
    )
    for cat, cnt in structure_pack["counts"].items():
        require(expected.get(cat, 0) == cnt, f"结构清单数量与报告不一致: {cat} ({cnt} != {expected.get(cat, 0)})")

    actual = actual_inventory(components)
    walls = load(p16 / "drawing.json")["walls"]
    openings = load(p16 / "openings.json")["openings"]
    bands = load(p17 / "curtain_walls.json")["bands"]
    stairs = load(p18 / "stairs.json")["stairs"]
    rails = load(p18 / "railings.json")["rails"]
    absorbed_windows = p17_report.get("absorbed_windows") or []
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
        absorbed_windows=absorbed_windows,
        case_key=case_key,
        structure_items=structure_pack["items"],
    )
    require(summary["parent_errors"] == 0 and summary["duplicates"] == 0, "父级或编号异常")
    require(summary["test_leaks"] == 0 and summary["wrong_case"] == 0, "模型混入 TEST 或异题构件")
    require(summary["overbuilt_total"] == 0, "存在多建或编号替换构件")
    require(summary["shifts"] == 0, "合并几何相对上游发生位移")
    summary.update(
        version="P20.2",
        unit="mm",
        case_key=case_key,
        storey_id=p19_report["storey_id"],
        expected_total=summary["expected_total"],
        excluded_groups=structure_pack["excluded_groups"],
        lineage_notes=structure_pack["lineage_notes"],
        structure_sources=structure_pack["sources"],
        ifc_generated=False,
        reference_read=False,
        ok=True,
    )
    warnings = []
    if summary["missing_structure"] > 0:
        warnings.append(
            f"P19 模型尚缺 {summary['missing_structure']} 个实图结构构件（已排除 P13 steps/gable TEST 件与 P12 002 降板/模拟组）"
        )
    warnings.append("F1/F3 围护若无上游批次，不计入本轮围护漏建")
    warnings.append("版本对比以 P18 交付为基准，记录 P19 补洞新增与幕墙并窗变化")
    for note in structure_pack["lineage_notes"]:
        warnings.append(note["note"])
    summary["warnings"] = warnings

    run = (
        Path(root).resolve()
        / "p20"
        / case_key.split(":")[0]
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    require(
        run.resolve() == run
        and not any(
            run.is_relative_to(path)
            for path in (p19, p18, p17, p16, p15, p11_dir, p12_dir, p13_dir, Path("data").resolve(), Path("src").resolve())
        ),
        "输出与输入冲突",
    )
    run.mkdir(parents=True)
    meta = dict(
        version="P20.2",
        unit="mm",
        case_key=case_key,
        storey_id=p19_report["storey_id"],
        run_id=run.name,
        p19=str(p19),
        p19_run_id=p19_report["run_id"],
        p18=str(p18),
        p17=str(p17),
        p16=str(p16),
        p15=str(p15),
        p13=str(p13_dir),
        p12=str(p12_dir),
        p11=str(p11_dir),
        p07=structure_pack["p07"],
        hashes=dict(
            p19_model=sha256(p19 / "model.json"),
            p19_dedupe=sha256(p19 / "dedupe.json"),
            p11_report=sha256(p11_dir / "report.json"),
            p12_report=sha256(p12_dir / "report.json"),
            p13_report=sha256(p13_dir / "report.json"),
        ),
        note="多建、漏建按显式绑定的 P11–P18 实图批次做集合差与几何核对，排除 TEST 与异题组，不读参考模型。",
    )
    report = dict(meta, **summary)
    dump(
        run / "inventory.json",
        dict(
            meta,
            rows=rows,
            expected=expected,
            actual=actual,
            excluded_groups=structure_pack["excluded_groups"],
            structure_expected_ids=structure_pack["expected_ids"],
        ),
    )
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
    parser.add_argument("--p19", type=Path, required=True)
    parser.add_argument("--p12", type=Path)
    parser.add_argument("--p13", type=Path)
    parser.add_argument("--p11", type=Path)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    try:
        run, status = process(args.p19, args.root, p12=args.p12, p13=args.p13, p11=args.p11)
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
