"""P22 初赛打包。按显式链路汇总 P19–P21（及可选显式 P23）交付物，生成清单、校验和与压缩包。"""

import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import sys
import webbrowser

from cad2bim.geo.column_sections import require
from cad2bim.geo.compare import is_test_element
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


def readme(meta, p19, p20, p21, gaps, p23=None, p27=None):
    lines = [
        "# 开发003 · 交付打包",
        "",
        f"生成批次：`{meta['run_id']}`；题包：`{meta['pack_id']}`；单位：mm。",
        "",
        "## 交付范围",
        "",
    ]
    if p27:
        lines += [
            f"- {p27['case_key']}：P01–P27 封存交付链路，共 **{p27['components']}** 条记录（{p27['aggregate_parents']} 聚合父项 + {p27['geometric_elements']} 几何体）。",
            f"- 封存模型 SHA-256：`{p27['sha256']}`",
            f"- 导出 IFC4 SHA-256：`{p27['ifc_sha256']}`（独立回读闭合体 {p27['closed_elements']}/{p27['geometric_elements']}，副本对抗 4/4 检出）",
            "- 四项独立验收口径：结构清单归零（001 内部已放行清单归零）/ 整楼图纸覆盖（F1 确认无结构楼板，RF 仅局部 6 片坡屋面放行，002–005 仅到 P07）/ IFC 几何合格（闭合体回读通过）/ 人工验收（待人工验收，未代签 `[已验收]`）。",
            "- 诊断说明：包内 `data/p27_eval_report.json` 与 `3d/evaluation_index.html` 为封存后 50 mm 双向几何近距诊断，**不是官方竞赛成绩**。",
        ]
    elif p23:
        lines.append(
            f"- {p19['case_key']}：P01–P23 显式链路，P19 {p19['components']} + 结构 {p23['structure']} = {p23['components']} 个构件。"
        )
        lines.append(
            f"- 结构核对：应有 {p23['expected_total']}、实有 {p23['components']}、漏建 {p23['missing']}、多建 {p23['overbuilt']}。"
        )
    else:
        lines.append(
            f"- {p19['case_key']}：P01–P21 显式链路，P19 构件 {p19['components']}；P20 应有 {p20['expected_total']}、实有 {p20['actual_total']}、实图结构漏建 {p20['missing_structure']}、多建 {p20['overbuilt_total']}。"
        )
    lines += [
        f"- 题包输入校验 {p21['input_files']}/{p21['cases'] * 3} 通过，错误 {p21['input_errors']}。",
        "",
        "## 包含内容",
        "",
        "- `data/`：P19–P21 显式链路记录及 P27 封存/回读/对抗/待核与隔离诊断摘要。" if p27 else "- `data/`：P19 合并模型与去重、P20 清单/问题/版本、P21 矩阵/交接（及可选显式 P23 模型）。",
        "- `ifc/`：本轮导出的 `model.ifc`（不含 `reference.ifc`）。" if p27 else "- `screenshots/`：存在的验收截图。",
        "- `3d/`：离线交互 3D 查看页与同坐标双栏诊断验收页（无视频动画）。" if p27 else "- `source/`：Codex 白盒源码、测试与 pyproject。",
        "- `source/`：Codex 白盒源码、测试与 pyproject。" if p27 else "- `docs/`：README、PROGRESS、ARCHITECTURE 与验收说明。",
        "- `docs/`：README、PROGRESS、ARCHITECTURE 与验收说明。" if p27 else "- `manifest.json` / `checksums.sha256`：逐文件 SHA-256。",
        "- `manifest.json` / `checksums.sha256`：逐文件 SHA-256。" if p27 else "",
        "",
        "## 已知缺口与待核",
        "",
    ]
    lines += [f"- {row['id']} {row['kind']}：{row['count']}，{row['note']}" for row in gaps]
    lines += [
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
        "本包不含 `reference.ifc`、原始图纸输入或 `data/sample`；只读白盒输出与源码。",
    ]
    return "\n".join(lines) + "\n"


def process(p21, root=Path("artifacts"), *, p23=None, p27=None):
    p21 = Path(p21).resolve()
    p21_report = load(p21 / "report.json")
    require(p21_report.get("version") in ("P21.1", "P21.2", "P21.3") and p21_report.get("ok"), "需要已放行的 P21 批次")
    require(p21_report.get("run_id") == p21.name, "P21 批次目录不符")
    require(
        p21_report.get("cases", 0) > 0
        and p21_report.get("input_files") == p21_report["cases"] * 3
        and p21_report.get("input_errors") == 0,
        "P21 题包输入校验不符",
    )
    p20 = Path(p21_report["p20"]).resolve()
    p20_report = load(p20 / "report.json")
    require(p20_report.get("ok") and p20_report.get("run_id") == p20.name, "P20 批次未放行或目录不符")
    p19 = Path(p20_report["p19"]).resolve()
    p19_report = load(p19 / "report.json")
    require(p19_report.get("ok") and p19_report.get("run_id") == p19.name, "P19 批次未放行或目录不符")
    require(p19_report.get("case_key") == p20_report.get("case_key"), "异题: P19 与 P20 题号不一致")
    model = load(p19 / "model.json")
    require(len(model["components"]) == p19_report["components"] > 0, "P19 构件数与模型不一致")
    require(
        len({item["component_id"] for item in model["components"]}) == len(model["components"]),
        "P19 模型存在重复编号",
    )
    require(not any(is_test_element(item) for item in model["components"]), "P19 模型混入 TEST 测试件")

    p23_folder = None
    p23_report = None
    if p23 is not None:
        p23_folder = Path(p23).resolve()
        p23_report = load(p23_folder / "report.json")
        require(p23_report.get("ok") and p23_report.get("run_id") == p23_folder.name, "P23 批次未放行或目录不符")
        require(Path(p23_report["p19"]).resolve() == p19, "串批: P23 引用的 P19 与 P21/P20 不一致")
        require(Path(p23_report["p20"]).resolve() == p20, "串批: P23 引用的 P20 与 P21 不一致")
        struct_data = load(p23_folder / "structure.json")
        require(
            not any(is_test_element(item) for item in struct_data.get("elements", [])),
            "TEST 混入: P23 结构清单包含测试件",
        )

    p27_folder = None
    p27_frozen = None
    if p27 is not None:
        p27_folder = Path(p27).resolve()
        p27_frozen = load(p27_folder / "frozen.json")
        require(
            p27_frozen.get("status") == "frozen"
            and p27_frozen.get("ifc_readback_ok")
            and p27_frozen.get("adversarial_ok"),
            "P27 批次未封存或回读/对抗未通过",
        )
        require(
            sha256(p27_folder / p27_frozen["model_path"]) == p27_frozen["sha256"]
            and sha256(p27_folder / p27_frozen["ifc_path"]) == p27_frozen["ifc_sha256"],
            "P27 封存文件哈希不一致",
        )
        require(p27_frozen["case_key"] == p20_report["case_key"], "异题: P27 与 P20 题号不一致")
        if p21_report.get("p27"):
            require(Path(p21_report["p27"]).resolve() == p27_folder, "串批: P21 引用的 P27 与打包参数不一致")

    gaps = load(p21 / "handoff.json")["known_gaps"]
    commands = load(p21 / "handoff.json")["commands"]
    tests_file = Path("artifacts/p22/verified-tests.txt")
    if not tests_file.is_file():
        tests_file = Path("artifacts/p21/verified-tests.txt")
    tests = tests_file.read_text("utf8").strip().splitlines()[-1] if tests_file.is_file() else "未记录"
    run = (
        Path(root).resolve()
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
    ]
    if p23_folder is not None:
        data_files += [
            (p23_folder / "model_full.json", "data/p23_model_full.json", "data"),
            (p23_folder / "structure.json", "data/p23_structure.json", "data"),
            (p23_folder / "report.json", "data/p23_report.json", "data"),
        ]
    if p27_folder is not None:
        for src_name, pkg_name in (
            ("model_full.json", "data/p27_model_full.json"),
            ("frozen.json", "data/p27_frozen.json"),
            ("readback.json", "data/p27_readback.json"),
            ("adversarial.json", "data/p27_adversarial.json"),
            ("mapping.json", "data/p27_mapping.json"),
            ("export_report.json", "data/p27_export_report.json"),
            ("interface_audit.json", "data/p27_interface_audit.json"),
            ("pending.json", "data/p27_pending.json"),
            ("p25_evidence.json", "data/p27_p25_evidence.json"),
            ("evaluation/report.json", "data/p27_eval_report.json"),
            ("evaluation/audit.txt", "data/p27_eval_audit.txt"),
        ):
            src_path = p27_folder / src_name
            if src_path.is_file():
                data_files.append((src_path, pkg_name, "data"))
        entries.append((p27_folder / "model.ifc", "ifc/model.ifc", "ifc"))
    shot_candidates = [
        (p19 / "overview.png", "screenshots/p19_overview.png", "screenshot"),
        (p20 / "issues.png", "screenshots/p20_issues.png", "screenshot"),
        (p21 / "overview.png", "screenshots/p21_overview.png", "screenshot"),
    ]
    if p23_folder is not None:
        shot_candidates += [
            (p23_folder / "iso.png", "screenshots/p23_iso.png", "screenshot"),
            (p23_folder / "structure.png", "screenshots/p23_structure.png", "screenshot"),
        ]
    shots = [item for item in shot_candidates if item[0].is_file()]
    entries += data_files + shots
    if p27_folder is not None:
        if (p27_folder / "viewer3d.html").is_file():
            entries.append((p27_folder / "viewer3d.html", "3d/p27_viewer3d.html", "3d"))
        if (p27_folder / "evaluation/index.html").is_file():
            entries.append((p27_folder / "evaluation/index.html", "3d/evaluation_index.html", "3d"))
    elif p23_folder is not None and (p23_folder / "index.html").is_file():
        entries.append((p23_folder / "index.html", "3d/index.html", "3d"))
    rows = collect(entries)
    copy_tree(rows, package)
    meta = dict(
        version="P22.3" if p27_folder else "P22.2",
        unit="mm",
        pack_id=p21_report["pack_id"],
        run_id=run.name,
        p19=str(p19),
        p19_run_id=p19_report["run_id"],
        p20=str(p20),
        p20_run_id=p20_report["run_id"],
        p21=str(p21),
        p21_run_id=p21_report["run_id"],
        p23=str(p23_folder) if p23_folder else None,
        p23_run_id=p23_report["run_id"] if p23_report else None,
        p27=str(p27_folder) if p27_folder else None,
        p27_run_id=p27_folder.name if p27_folder else None,
        p27_model_sha256=p27_frozen["sha256"] if p27_frozen else None,
        p27_ifc_sha256=p27_frozen["ifc_sha256"] if p27_frozen else None,
        note="只收显式链路白盒交付物；排除参考模型、原始图纸与 data/sample。",
    )
    (package / "提交说明.md").write_text(
        readme(dict(meta, run_id=run.name), p19_report, p20_report, p21_report, gaps, p23=p23_report, p27=p27_frozen),
        "utf8",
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
    verification = verify(package, allow_export_ifc=(p27_folder is not None))
    require(verification["ok"], "包内校验失败 " + str(verification["rows"][:3]))
    archive = zip_package(package, run / "submission.zip")
    checks = checklist(p19_report, p20_report, p21_report, tests, verification, manifest["files"], p23_report, p27=p27_frozen)
    require(all(row["ok"] for row in checks), "打包检查未通过 " + str([row["key"] for row in checks if not row["ok"]]))
    summary = dict(
        package_files=manifest["count"],
        package_bytes=manifest["total_bytes"],
        zip_bytes=archive.stat().st_size,
        zip_sha256=sha256(archive),
        checks=len(checks),
        checks_passed=sum(1 for row in checks if row["ok"]),
        known_gaps=len(gaps),
        missing_structure=0 if p27_frozen else (p23_report["missing"] if p23_report else p20_report["missing_structure"]),
        p19_missing_structure=p20_report["missing_structure"],
        structure=p23_report["structure"] if p23_report else 0,
        p23_components=p27_frozen["components"] if p27_frozen else (p23_report["components"] if p23_report else p19_report["components"]),
        cases=p21_report["cases"],
        inputs=p21_report["input_files"],
        forbidden=len(verification["forbidden"]),
        hashes_ok=verification["ok"],
        ifc_generated=bool(p27_frozen or p19_report.get("ifc_generated", False)),
        reference_read=False,
        ok=True,
    )
    summary["warnings"] = [
        f"显式链路 P21→P20→P19 打包完成；当前实图结构漏建 {summary['missing_structure']} 项",
        "包内不含 reference.ifc、原始图纸输入或 data/sample",
    ]
    report = dict(meta, **summary)
    dump(run / "report.json", report)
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
    parser.add_argument("--p21", type=Path, required=True)
    parser.add_argument("--p23", type=Path)
    parser.add_argument("--p27", type=Path)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    try:
        run, status = process(args.p21, args.root, p23=args.p23, p27=args.p27)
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
