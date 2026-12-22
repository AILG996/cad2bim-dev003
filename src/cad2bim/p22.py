"""P22 初赛打包。汇总 P19–P21 交付物与 P23 合拢模型，生成清单、校验和与压缩包。"""

import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import sys
import webbrowser

from cad2bim.geo.column_sections import require
from cad2bim.geo.packaging import (
    checklist,
    collect,
    copy_tree,
    demos,
    source_files,
    verify,
    write_manifest,
    zip_package,
)
from cad2bim.p02 import dump, embedded, load


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def latest(pattern):
    folders = [path.parent for path in Path(".").glob(pattern) if load(path)]
    require(folders, "缺少批次 " + pattern)
    return max(folders, key=lambda path: path.name).resolve()


def readme(meta, p19, p20, p21, p23, gaps):
    lines = [
        "# 开发003 · 初赛提交包",
        "",
        f"生成批次：`{meta['run_id']}`；题包：`{meta['pack_id']}`；单位：mm。",
        "",
        "## 交付范围",
        "",
        f"- 001：P01–P23 全链路，P19 围护与楼梯 {p19['components']} + P23 结构 {p23['structure']} = {p23['components']} 个构件。",
        "- 002–005：只到 P07，P11 起缺失；P21 矩阵记录阻塞点。",
        f"- 五题输入校验 {p21['input_files']}/15 通过，错误 {p21['input_errors']}。",
        f"- P23 合拢：应有 {p23['expected_total']}、实有 {p23['components']}、漏建 {p23['missing']}、多建 {p23['overbuilt']}；屋面 RF 10500 待核。",
        "",
        "## 包含内容",
        "",
        "- `data/`：P19 合并模型与去重、P20 清单/问题/版本、P21 矩阵/交接、P23 完整模型/结构/报告。",
        "- `screenshots/`：P19 合并平面、P20 漏建、P21 矩阵、P23 轴测与仅结构截图。",
        "- `source/`：P01–P23 白盒源码、测试与 pyproject。",
        "- `docs/`：README、PROGRESS、ARCHITECTURE 与 P19–P21、P23 验收说明。",
        "- `3d/`：P23 结构合拢 3D 验收页（离线单文件）。",
        "- `manifest.json` / `checksums.sha256`：逐文件 SHA-256。",
        "",
        "## 已知缺口",
        "",
    ]
    lines += [f"- {row['id']} {row['kind']}：{row['count']}，{row['note']}" for row in gaps]
    lines += [
        "",
        "> G1–G6 为 P21 交接时点记录：G1 的 45 件结构已由 P23 合拢（当前漏建 0）；P11–P23 仍只有 001；IFC 仍待后续导出。",
        "",
        "## 复现",
        "",
        "```powershell",
        "$env:PYTHONUTF8='1'",
        "$env:PYTHONPATH='src'",
        "python -m pytest -q",
        "python -m cad2bim.p21 --check",
        "```",
        "",
        "## 合规",
        "",
        "本包不含 `reference.ifc`、原始图纸输入或 `data/sample`；只读白盒输出与源码，未生成 IFC。",
    ]
    return "\n".join(lines) + "\n"


def process(p21, root=Path("artifacts")):
    p21 = p21.resolve()
    p21_report = load(p21 / "report.json")
    require(p21_report.get("version") == "P21.1" and p21_report.get("ok"), "需要 P21.1 批次")
    require(p21_report.get("run_id") == p21.name, "P21 批次目录不符")
    require(p21_report.get("cases") == 5 and p21_report.get("input_files") == 15, "P21 五题输入不符")
    p20 = Path(p21_report["p20"]).resolve()
    p20_report = load(p20 / "report.json")
    p19 = Path(p20_report["p19"]).resolve()
    p19_report = load(p19 / "report.json")
    p23_folder = latest("artifacts/p23/*/*/report.json")
    p23_report = load(p23_folder / "report.json")
    require(p23_report.get("version") == "P23.1" and p23_report.get("ok"), "需要 P23.1 批次")
    require(p23_report.get("components") == 199 and p23_report.get("missing") == 0, "P23 合拢未完成")
    model = load(p19 / "model.json")
    require(p19_report.get("ok") and p20_report.get("ok"), "P19/P20 未放行")
    require(len(model["components"]) == 154, "P19 构件数量不符")
    gaps = load(p21 / "handoff.json")["known_gaps"]
    commands = load(p21 / "handoff.json")["commands"]
    tests_file = Path("artifacts/p22/verified-tests.txt")
    if not tests_file.is_file():
        tests_file = Path("artifacts/p21/verified-tests.txt")
    tests = tests_file.read_text("utf8").strip().splitlines()[-1] if tests_file.is_file() else "未记录"
    run = (
        root.resolve()
        / "p22"
        / p21_report["pack_id"]
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    require(
        run.resolve() == run
        and not any(
            run.is_relative_to(path)
            for path in (p21, p20, p19, Path("data").resolve(), Path("src").resolve())
        ),
        "输出与输入冲突",
    )
    run.mkdir(parents=True)
    package = run / "package"
    entries = source_files(".")
    data_files = [
        (p19 / "model.json", "data/p19_model.json", "data"),
        (p19 / "dedupe.json", "data/p19_dedupe.json", "data"),
        (p20 / "inventory.json", "data/p20_inventory.json", "data"),
        (p20 / "issues.json", "data/p20_issues.json", "data"),
        (p20 / "versions.json", "data/p20_versions.json", "data"),
        (p21 / "matrix.json", "data/p21_matrix.json", "data"),
        (p21 / "handoff.json", "data/p21_handoff.json", "data"),
        (p19 / "report.json", "data/p19_report.json", "data"),
        (p20 / "report.json", "data/p20_report.json", "data"),
        (p21 / "report.json", "data/p21_report.json", "data"),
        (p23_folder / "model_full.json", "data/p23_model_full.json", "data"),
        (p23_folder / "structure.json", "data/p23_structure.json", "data"),
        (p23_folder / "report.json", "data/p23_report.json", "data"),
    ]
    shots = [
        (p19 / "overview.png", "screenshots/p19_overview.png", "screenshot"),
        (p20 / "issues.png", "screenshots/p20_issues.png", "screenshot"),
        (p21 / "overview.png", "screenshots/p21_overview.png", "screenshot"),
        (p23_folder / "iso.png", "screenshots/p23_iso.png", "screenshot"),
        (p23_folder / "structure.png", "screenshots/p23_structure.png", "screenshot"),
    ]
    entries += data_files + shots + [(p23_folder / "index.html", "3d/index.html", "3d")]
    rows = collect(entries)
    copy_tree(rows, package)
    meta = dict(
        version="P22.1",
        unit="mm",
        pack_id=p21_report["pack_id"],
        run_id=run.name,
        p19=str(p19),
        p19_run_id=p19_report["run_id"],
        p20=str(p20),
        p20_run_id=p20_report["run_id"],
        p21=str(p21),
        p21_run_id=p21_report["run_id"],
        p23=str(p23_folder),
        p23_run_id=p23_report["run_id"],
        note="只收白盒交付物；排除参考模型、原始图纸与 data/sample。",
    )
    (package / "提交说明.md").write_text(
        readme(dict(meta, run_id=run.name), p19_report, p20_report, p21_report, p23_report, gaps), "utf8"
    )
    (package / "commands.ps1").write_text("\n".join(commands) + "\n", "utf8")
    rows = collect(
        entries
        + [
            (package / "提交说明.md", "提交说明.md", "doc"),
            (package / "commands.ps1", "commands.ps1", "doc"),
        ]
    )
    manifest = write_manifest(package, rows, dict(meta, created=datetime.now().isoformat(timespec="seconds")))
    verification = verify(package)
    require(verification["ok"], "包内校验失败 " + str(verification["rows"][:3]))
    archive = zip_package(package, run / "submission.zip")
    checks = checklist(p19_report, p20_report, p21_report, tests, verification, manifest["files"], p23_report)
    require(all(row["ok"] for row in checks), "打包检查未通过 " + str([row["key"] for row in checks if not row["ok"]]))
    summary = dict(
        package_files=manifest["count"],
        package_bytes=manifest["total_bytes"],
        zip_bytes=archive.stat().st_size,
        zip_sha256=sha256(archive),
        checks=len(checks),
        checks_passed=sum(1 for row in checks if row["ok"]),
        known_gaps=len(gaps),
        missing_structure=p23_report["missing"],
        p19_missing_structure=p20_report["missing_structure"],
        structure=p23_report["structure"],
        p23_components=p23_report["components"],
        cases=p21_report["cases"],
        inputs=p21_report["input_files"],
        forbidden=len(verification["forbidden"]),
        hashes_ok=verification["ok"],
        ifc_generated=False,
        reference_read=False,
        ok=True,
    )
    summary["warnings"] = [
        "P23 已把 45 个结构件并入完整模型；F1/F3 围护仍缺，屋面 RF 10500 待人工确认",
        "包内不含 reference.ifc、原始图纸输入或 data/sample",
        "P19/P23 未生成 IFC，初赛包只含白盒 JSON、源码、文档、3D 页与截图",
    ]
    report = dict(meta, **summary)
    dump(
        run / "report.json",
        report,
    )
    dump(
        run / "files.json",
        dict(meta, manifest=manifest, checks=checks, gaps=gaps, commands=commands),
    )
    demo = demos()
    dump(run / "demo.json", demo)
    web = dict(
        report=report,
        manifest=manifest,
        checks=checks,
        gaps=gaps,
        commands=commands,
        demo=demo,
    )
    template = Path(__file__).with_suffix(".html").read_text("utf8")
    (run / "index.html").write_text(template.replace("/*DATA*/", embedded(web)), "utf8")
    return run, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p21", type=Path)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    try:
        folder = args.p21 or latest("artifacts/p21/*/*/report.json")
        run, status = process(folder, args.root)
    except (ValueError, TypeError, KeyError, IndexError, RuntimeError, OSError) as exc:
        print("P22 暂缓", exc, file=sys.stderr)
        return 2
    print(
        "P22",
        status["pack_id"],
        "文件",
        status["package_files"],
        "检查",
        status["checks_passed"],
        "/",
        status["checks"],
        "压缩",
        status["zip_bytes"],
        run / "index.html",
    )
    if args.open:
        webbrowser.open((run / "index.html").resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
