"""P21 批跑与复赛交接。只读现有批次，输出五题矩阵、输入校验与交接清单。"""

import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import sys
import webbrowser

from cad2bim.geo.column_sections import require
from cad2bim.geo.handoff import build, demos, verify_inputs
from cad2bim.p02 import dump, embedded, load


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def latest(pattern):
    folders = [path.parent for path in Path(".").glob(pattern) if load(path)]
    require(folders, "缺少批次 " + pattern)
    return max(folders, key=lambda path: path.name).resolve()


def process(root=Path("artifacts")):
    p01 = latest("artifacts/p01/*/*/manifest.json")
    manifest = load(p01 / "manifest.json")
    require(len(manifest["cases"]) == 5, "P01 题包数量不符")
    reports = {"P01": manifest}
    folders = {"P01": p01}
    for number in range(2, 8):
        folder = latest(f"artifacts/p0{number}/*/*/report.json")
        folders[f"P0{number}"] = folder
        reports[f"P0{number}"] = load(folder / "report.json")
        require(len(reports[f"P0{number}"].get("complete_cases", [])) == 5, f"P0{number} 未覆盖五题")
    downstream = {}
    downstream_folders = {}
    for number in range(11, 21):
        folder = latest(f"artifacts/p{number}/*/*/report.json")
        downstream_folders[f"P{number}"] = folder
        downstream[f"P{number}"] = load(folder / "report.json")
        require(downstream[f"P{number}"].get("ok"), f"P{number} 未放行")
    p20 = downstream["P20"]
    require(p20["missing_structure"] == 45, "P20 结构漏建数量不符")
    input_checks = verify_inputs(manifest["cases"])
    matrix, checks, gaps, commands, summary, handoff = build(
        manifest["cases"], reports, downstream, p20, input_checks
    )
    require(summary["cases"] == 5 and summary["full_chain"] == 1, "五题矩阵不符")
    require(summary["upstream_only"] == 4, "上游覆盖题数不符")
    require(summary["input_files"] == 15 and summary["input_errors"] == 0, "输入校验不符")
    summary.update(
        version="P21.1",
        unit="mm",
        pack_id=manifest["pack_id"],
        ifc_generated=False,
        reference_read=False,
        ok=True,
    )
    summary["warnings"] = [
        "001 全链路到 P20，但仍有 45 个结构漏建",
        "002–005 只到 P07，P11 起缺失",
        "F1/F3 围护没有上游批次；P19/P20 未生成 IFC",
    ]
    run = (
        root.resolve()
        / "p21"
        / manifest["pack_id"]
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    require(
        run.resolve() == run
        and not any(
            run.is_relative_to(path)
            for path in (p01, Path("data").resolve(), Path("src").resolve())
        ),
        "输出与输入冲突",
    )
    run.mkdir(parents=True)
    meta = dict(
        version="P21.1",
        unit="mm",
        pack_id=manifest["pack_id"],
        run_id=run.name,
        p01=str(p01),
        p01_run=manifest["run_id"],
        p07=str(folders["P07"]),
        p20=str(downstream_folders["P20"]),
        hashes=dict(
            p01_manifest=sha256(p01 / "manifest.json"),
            p20_report=sha256(downstream_folders["P20"] / "report.json"),
        ),
        note="只读现有批次，校验五题输入并输出矩阵、缺口和复现命令；不重跑上游，不生成 IFC。",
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
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    try:
        run, status = process(args.root)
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
