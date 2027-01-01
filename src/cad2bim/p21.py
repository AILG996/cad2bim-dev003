"""P21 批跑与复赛交接。按显式下游链路只读现有批次，输出矩阵、输入校验与交接清单。"""

import argparse
from datetime import datetime
from pathlib import Path
import sys
import webbrowser

from cad2bim.common import sha256_file as sha256
from cad2bim.geo.column_sections import require
from cad2bim.geo.handoff import build, demos, verify_inputs
from cad2bim.p02 import dump, embedded, load


def latest(pattern):
    folders = [path.parent for path in Path(".").glob(pattern) if load(path)]
    require(folders, "缺少批次 " + pattern)
    return max(folders, key=lambda path: path.name).resolve()


def _trace_downstream_from_p20(p20_dir):
    p20_dir = Path(p20_dir).resolve()
    p20_report = load(p20_dir / "report.json")
    require(p20_report.get("ok") and p20_report.get("run_id") == p20_dir.name, "P20 批次未放行或目录不符")
    case_key = p20_report["case_key"]
    pack = case_key.split(":", 1)[0]

    folders = {"P20": p20_dir}
    reports = {"P20": p20_report}
    for key in ("P19", "P18", "P17", "P16", "P15", "P13", "P12", "P11"):
        raw_path = p20_report.get(key.lower())
        require(raw_path, f"P20 缺少显式上游绑定 {key}")
        folder = Path(raw_path).resolve()
        rep = load(folder / "report.json")
        require(rep.get("ok") and rep.get("run_id") == folder.name, f"{key} 批次未放行或目录不符")
        if rep.get("case_key"):
            require(rep["case_key"] == case_key, f"异题: {key} 属于 {rep['case_key']}，与 P20 {case_key} 不符")
        elif rep.get("case_id"):
            require(f"{pack}:{rep['case_id']}" == case_key, f"异题: {key} 属于 {rep['case_id']}，与 P20 {case_key} 不符")
        folders[key] = folder
        reports[key] = rep

    p14_raw = reports["P15"].get("p14")
    require(p14_raw, "P15 缺少显式上游绑定 P14")
    p14_folder = Path(p14_raw).resolve()
    p14_rep = load(p14_folder / "report.json")
    require(p14_rep.get("ok") and p14_rep.get("run_id") == p14_folder.name, "P14 批次未放行或目录不符")
    if p14_rep.get("case_key"):
        require(p14_rep["case_key"] == case_key, f"异题: P14 属于 {p14_rep['case_key']}，与 P20 {case_key} 不符")
    folders["P14"] = p14_folder
    reports["P14"] = p14_rep
    return folders, reports


def _load_p27_info(p27_dir):
    p27_dir = Path(p27_dir).resolve()
    frozen = load(p27_dir / "frozen.json")
    require(frozen.get("status") == "frozen" and frozen.get("ifc_readback_ok") and frozen.get("adversarial_ok"), "P27 批次未封存或回读/对抗未通过")
    model_path = (p27_dir / frozen["model_path"]).resolve()
    ifc_path = (p27_dir / frozen["ifc_path"]).resolve()
    require(sha256(model_path) == frozen["sha256"], "P27 封存模型哈希不符")
    require(sha256(ifc_path) == frozen["ifc_sha256"], "P27 封存 IFC 哈希不符")
    p26_rep = load(p27_dir / "p26_report.json")
    p25_rep = load(p27_dir / "p25_report.json")
    pending = load(p27_dir / "pending.json")
    unresolved_openings = sum(
        len(item["unresolved_openings"]) if isinstance(item["unresolved_openings"], list) else int(item["unresolved_openings"])
        for item in pending.get("items", [])
        if "unresolved_openings" in item
    )
    return dict(
        dir=str(p27_dir),
        p27_run_id=p27_dir.name,
        p26_run_id=p26_rep.get("run_id"),
        p25_run_id=p25_rep.get("run_id"),
        version=frozen["version"],
        case_key=frozen["case_key"],
        components=frozen["components"],
        structure=p26_rep["structure_components"],
        enclosure=p26_rep["enclosure_components"],
        vertical=p26_rep["stair_components"],
        geometric_elements=frozen["geometric_elements"],
        closed_elements=frozen["closed_elements"],
        model_sha256=frozen["sha256"],
        ifc_sha256=frozen["ifc_sha256"],
        unresolved_openings=unresolved_openings,
        pending_items=len(pending.get("items", [])),
    )


def process(root=Path("artifacts"), *, p20=None, p01=None, p07=None, p27=None):
    p01_dir = Path(p01).resolve() if p01 else latest("artifacts/p01/*/*/manifest.json")
    manifest = load(p01_dir / "manifest.json")
    cases = manifest["cases"]
    require(len(cases) > 0, "P01 题包为空")
    reports = {"P01": manifest}
    folders = {"P01": p01_dir}
    p20_dir = Path(p20).resolve() if p20 else latest("artifacts/p20/*/*/report.json")
    p20_p07 = load(p20_dir / "report.json").get("p07") if p20_dir is not None else None
    if p07 is not None:
        p07_folder = Path(p07).resolve()
        if p07_folder.is_file():
            p07_folder = p07_folder.parent
    elif p20_p07:
        p07_folder = Path(p20_p07).resolve().parent
    else:
        p07_folder = latest("artifacts/p07/*/*/report.json")
    folders["P07"] = p07_folder
    reports["P07"] = load(p07_folder / "report.json")
    require(
        len(reports["P07"].get("complete_cases", [])) == len(cases),
        "P07 未覆盖题包全部题目",
    )
    for number in range(6, 1, -1):
        parent_key = f"p0{number}_report"
        parent_path = reports[f"P0{number + 1}"].get(parent_key)
        folder = Path(parent_path).resolve().parent if parent_path else latest(f"artifacts/p0{number}/*/*/report.json")
        folders[f"P0{number}"] = folder
        reports[f"P0{number}"] = load(folder / "report.json")
        require(
            len(reports[f"P0{number}"].get("complete_cases", [])) == len(cases),
            f"P0{number} 未覆盖题包全部题目",
        )

    downstream_folders, downstream = _trace_downstream_from_p20(p20_dir)
    p20_report = downstream["P20"]
    if p20_report.get("p07"):
        require(
            Path(p20_report["p07"]).resolve() == (folders["P07"] / "report.json").resolve(),
            "串批: P20 的 P07 定位批次与当前 P07 不一致",
        )
    require(
        p20_report.get("parent_errors", 0) == 0
        and p20_report.get("duplicates", 0) == 0
        and p20_report.get("test_leaks", 0) == 0
        and p20_report.get("wrong_case", 0) == 0,
        "P20 存在父级、重复、TEST 混入或异题异常",
    )

    p27_info = _load_p27_info(p27) if p27 is not None else None
    if p27_info:
        require(p27_info["case_key"] == p20_report["case_key"], "异题: P27 与 P20 题号不一致")
    input_checks = verify_inputs(cases)
    matrix, checks, gaps, commands, summary, handoff = build(
        cases, reports, downstream, p20_report, input_checks, p27=p27_info
    )
    require(summary["cases"] == len(cases) and summary["full_chain"] >= 1, "题包矩阵全链路异常")
    require(
        summary["input_files"] == len(cases) * 3 and summary["input_errors"] == 0,
        "输入校验不符",
    )
    summary.update(
        version="P21.3" if p27_info else "P21.2",
        unit="mm",
        pack_id=manifest["pack_id"],
        ifc_generated=bool(p27_info or p20_report.get("ifc_generated", False)),
        reference_read=False,
        ok=True,
    )
    if p27_info:
        summary["warnings"] = [
            f"{p27_info['case_key']} P25–P27 整楼已封存（{p27_info['components']} 构件，{p27_info['closed_elements']}/{p27_info['geometric_elements']} 闭合 IFC4，待人工验收）",
            f"其余 {summary['upstream_only']} 题只到 P07，P11 起缺失",
            "RF 仅局部 6 片坡屋面放行，F1 确认无结构楼板；未代签人工验收",
        ]
    else:
        summary["warnings"] = [
            f"{p20_report['case_key']} 全链路到 P20，当前实图结构漏建 {p20_report['missing_structure']} 项",
            f"其余 {summary['upstream_only']} 题只到 P07，P11 起缺失",
            "未跨批次拼凑下游，已校验 P20→P11 显式来源链",
        ]
    run = (
        Path(root).resolve()
        / "p21"
        / manifest["pack_id"]
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    require(
        run.resolve() == run
        and not any(
            run.is_relative_to(path)
            for path in (p01_dir, p20_dir, Path("data").resolve(), Path("src").resolve())
        ),
        "输出与输入冲突",
    )
    run.mkdir(parents=True)
    meta = dict(
        version="P21.3" if p27_info else "P21.2",
        unit="mm",
        pack_id=manifest["pack_id"],
        run_id=run.name,
        p01=str(p01_dir),
        p01_run=manifest["run_id"],
        p07=str(folders["P07"]),
        p20=str(downstream_folders["P20"]),
        p19=str(downstream_folders["P19"]),
        p27=p27_info["dir"] if p27_info else None,
        p27_run_id=p27_info["p27_run_id"] if p27_info else None,
        hashes=dict(
            p01_manifest=sha256(p01_dir / "manifest.json"),
            p20_report=sha256(downstream_folders["P20"] / "report.json"),
            **(
                dict(
                    p27_model=p27_info["model_sha256"],
                    p27_ifc=p27_info["ifc_sha256"],
                )
                if p27_info
                else {}
            ),
        ),
        note="只读显式链路的现有批次，校验输入并输出矩阵、缺口和复现命令；不重跑上游，不读参考模型。",
    )
    report = dict(meta, **summary)
    batch_paths = {
        **{key: reports[key].get("run_id") for key in ("P01", "P02", "P03", "P04", "P05", "P06", "P07")},
        **{key: downstream[key].get("run_id") for key in downstream},
    }
    dump(run / "matrix.json", dict(meta, matrix=matrix, inputs=checks, batches=batch_paths))
    dump(run / "handoff.json", dict(meta, **handoff))
    dump(run / "report.json", report)
    demo = demos()
    dump(run / "demo.json", demo)
    script = "\n".join(commands) + "\n"
    (run / "commands.ps1").write_text(script, "utf8")
    web = dict(report=report, matrix=matrix, inputs=checks, gaps=gaps, commands=commands, demo=demo)
    template = Path(__file__).with_suffix(".html").read_text("utf8")
    (run / "index.html").write_text(template.replace("/*DATA*/", embedded(web)), "utf8")
    return run, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p20", type=Path)
    parser.add_argument("--p01", type=Path)
    parser.add_argument("--p07", type=Path)
    parser.add_argument("--p27", type=Path)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    try:
        run, status = process(args.root, p20=args.p20, p01=args.p01, p07=args.p07, p27=args.p27)
    except (ValueError, TypeError, KeyError, IndexError, RuntimeError, OSError) as exc:
        print("P21 暂缓", exc, file=sys.stderr)
        return 2
    print(
        "P21",
        status["pack_id"],
        "题",
        status["cases"],
        "全链路",
        status["full_chain"],
        "仅上游",
        status["upstream_only"],
        "漏建",
        status["p20_missing"],
        "输入",
        status["input_files"],
        run / "index.html",
    )
    if args.open:
        webbrowser.open((run / "index.html").resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
