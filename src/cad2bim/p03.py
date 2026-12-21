"""P03 读 P02 成对快照和同批 P01 单位证据，输出毫米直线、量距记录和离线预览。"""

import argparse
import csv
import gc
import re
import sys
import webbrowser
from datetime import datetime
from pathlib import Path

import ezdxf

from cad2bim import p02
from cad2bim.exceptions import Cad2BimError, UnitConflictError, AlreadyConvertedError
from cad2bim.geo.grid_aligner import _extract_axes_in_view
from cad2bim.geo.measure import (
    AXIS_TOLERANCE_MM,
    check_axis_evidence,
    compute_line_metrics,
    convert_geometry_to_mm,
    resolve_unit_factor,
    spacing_checks,
    summarize_length_stats,
)
from cad2bim.geo.measure_preview import render_handle_preview
from cad2bim.io.lines import read_dxf_header, snapshot_modelspace
from cad2bim.io.requirements import read_spec
from cad2bim.p02 import DRAWINGS, checked_path, dump, embedded, load, validate_manifest
from cad2bim.p03_demo import demo_data
from cad2bim.views.dxf_utils import iter_grid_entities
from cad2bim.views.plan_splitter import _collect_candidate_frames, detect_floor_plan_views

FAILURES = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    AttributeError,
    RuntimeError,
    OverflowError,
    ezdxf.DXFError,
    Cad2BimError,
)


def latest_sample():
    folder = Path("artifacts/p02/sample")
    batches = sorted(p for p in folder.iterdir() if re.fullmatch(r"\d{8}-\d{6}-\d{6}", p.name))
    if not batches:
        raise ValueError("请先运行 P02 生成公开题批次")
    return batches[-1] / "report.json"


def inputs(report_path, case_ids):
    if report_path.name != "report.json":
        raise ValueError("请选择 P02 的 report.json")
    report = load(report_path)
    if (
        report["version"] != "P02.1"
        or report["run_id"] != report_path.parent.name
        or report["pack_id"] != report_path.parent.parent.name
    ):
        raise ValueError("P02 版本、题包或批次不符")
    manifest = Path(report["p01_manifest"]).resolve()
    if manifest.name != "manifest.json":
        raise ValueError("P02 未指定 P01 清单")
    p01 = validate_manifest(manifest)
    if report["p01_run"] != p01["run_id"] or report["pack_id"] != p01["pack_id"]:
        raise ValueError("P02 与 P01 批次不匹配")
    complete = report["complete_cases"]
    cases = [c for c in p01["cases"] if c["case_key"] in complete]
    if not cases or len(cases) != len(complete) or len(set(complete)) != len(complete):
        raise ValueError("P02 成对题号缺失、重复或不在 P01 合格清单中")
    for case in cases:
        rows = [d for d in report["drawings"] if d["case_key"] == case["case_key"]]
        if (
            len(rows) != 2
            or {r["discipline"] for r in rows} != set(DRAWINGS)
            or any(d["case_id"] != case["case_id"] for d in rows)
            or any(e["case_key"] == case["case_key"] for e in report["errors"])
        ):
            raise ValueError(f"{case['case_key']} 的建筑、结构快照未成对通过")
    if case_ids:
        if set(case_ids) - {c["case_id"] for c in cases}:
            raise ValueError("指定题号不在 P02 完整清单中")
        cases = [c for c in cases if c["case_id"] in case_ids]
    return report, manifest.parent, cases


def verified_spec(parent, case):
    cid = case["case_id"]
    path = parent / cid / "spec.json"
    if Path(case["spec_path"]) != path or path.resolve() != path:
        raise ValueError("题规路径与 P01 题号不匹配")
    spec = read_spec(checked_path(parent, case, "instruction_md"), cid)
    if spec != load(path):
        raise ValueError("P01 单位依据与原始题规不一致")
    return spec


def axis_evidence(doc, name, spec, factor):
    """按视图顺序取首个有同名轴对的图框，不根据距离是否合格挑选。"""
    spacings = spec.get("axis_spacings_mm", [])
    # 现有分幅与轴号识别的几何阈值均按毫米定义，其他单位不可直接套用。
    if not spacings or factor != 1:
        return [], None
    views = detect_floor_plan_views(doc) if name == "architecture" else []
    boxes = [v["bbox_mm"] for v in sorted(views, key=lambda v: "F1" not in v["storey_ids"])]
    if not boxes:
        boxes = [list(box[:4]) for box in _collect_candidate_frames(doc.modelspace(), 15000, 10000)]
        # 优先检查轴号齐全的图框，排序时不读取任何距离数值。
        labels = {s[key] for s in spacings for key in ("from_axis", "to_axis")}
        marks = [
            (attr.dxf.text.strip(), ent.dxf.insert)
            for ent in iter_grid_entities(doc)
            if ent.dxftype() == "INSERT"
            for attr in ent.attribs
            if attr.dxf.text.strip() in labels
        ]

        def coverage(box):
            return len({label for label, p in marks if box[0] <= p.x <= box[2] and box[1] <= p.y <= box[3]})

        boxes.sort(key=coverage, reverse=True)
    for box in boxes[:12]:
        checks = spacing_checks(spacings, _extract_axes_in_view(doc, box), factor)
        if checks:
            return checks, box
    return [], None


def verify_drawing(case, folder, parent, drawing):
    name = drawing["discipline"]
    key = DRAWINGS[name]
    source = checked_path(parent, case, key)
    meta = load(folder / f"raw_meta_{name}.json")
    if meta.get("unit_converted") is not False:
        raise AlreadyConvertedError("P02 元数据缺少未换算标志或已换算")
    if (
        any(meta[k] != drawing[k] for k in ("case_id", "case_key", "discipline", "header"))
        or meta["coordinate_system"] != "WCS"
        or Path(meta["source"]) != source
        or meta["sha256"] != case["sha256"][key]
        or drawing["file"] != source.name
    ):
        raise ValueError("P02 图纸身份、坐标系或校验值不匹配")
    doc = ezdxf.readfile(source, errors="strict")
    if meta["header"] != read_dxf_header(doc) or meta["insunits"] != meta["header"]["$INSUNITS"]:
        raise UnitConflictError("P02 文件头与原图不一致")
    lines = load(folder / f"raw_lines_{name}.json")
    stats, original = snapshot_modelspace(doc.modelspace(), source.name)
    previous = load(folder / f"entity_stats_{name}.json")
    if any(previous[k] != value for k, value in stats.items()) or drawing["total"] != stats["total"]:
        raise ValueError("P02 图元统计与原图不一致")
    if (
        len(lines) != drawing["line_count"]
        or lines != original
        or any(drawing[k] != n for k, n in stats["line_counts"].items())
    ):
        raise ValueError("P02 直线记录、顺序或分类与原图不一致")
    return doc, lines


def write_results(folder, converted, metrics, stats, preview):
    dump(folder / "lines.json", converted)
    dump(folder / "lines_metrics.json", metrics)
    with (folder / "length_stats.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(stats))
        writer.writeheader()
        writer.writerow(stats)
    if preview:
        if not re.fullmatch(r"[0-9A-Fa-f]+", preview):
            raise ValueError("预览句柄须为十六进制")
        (folder / "preview").mkdir()
        render_handle_preview(metrics, preview, folder / "preview" / f"{preview}.png")


def measure_drawing(case, p2_folder, parent, drawing, spec, folder, audit, preview):
    name = drawing["discipline"]
    doc, raw = verify_drawing(case, p2_folder, parent, drawing)
    code = drawing["header"]["$INSUNITS"]
    info = spec["unit_info"]
    audit.update(insunits=code, instruction=info, sha256=case["sha256"][DRAWINGS[name]])
    factor, source, warning = resolve_unit_factor(code, spec["unit"])
    if info["unit"] != spec["unit"] or info["factor_to_mm"] != factor:
        raise UnitConflictError("题规单位和换算因子不一致")
    checks, box = axis_evidence(doc, name, spec, factor)
    del doc
    warnings = [warning] if warning else []
    if not checks:
        warnings.append("WARNING 本图未核到同名轴对，轴距待复核")
    audit.update(
        factor_to_mm=factor,
        unit_source=source,
        warnings=warnings,
        axis_tolerance_mm=AXIS_TOLERANCE_MM,
        axis_checks=checks,
        axis_bbox_mm=box,
    )
    check_axis_evidence(checks)
    converted = convert_geometry_to_mm(raw, factor, source)
    metrics = compute_line_metrics(converted)
    stats = summarize_length_stats(metrics)
    if not preview:
        preview = next((r["handle"] for r in metrics if r["planar_valid"]), None)
    if preview and not any(r["handle"] == preview and r["planar_valid"] for r in metrics):
        raise ValueError(f"{preview} 不存在或不属于可预览平面线")
    write_results(folder, converted, metrics, stats, preview)
    audit.update(status="WARNING" if warnings else "OK", converted_count=len(converted), unit_converted=True)
    return {**drawing, "audit": audit, "stats": stats, "preview": preview}


def process(report_path, output, case_ids=None, focus=""):
    report_path, output = report_path.resolve(), output.resolve()
    p2, parent, cases = inputs(report_path, case_ids)
    if any(output.is_relative_to(path) for path in (report_path.parent, parent)):
        raise ValueError("禁止写入 P01 或 P02 批次")
    target = focus.split(":") if focus else []
    if target and (
        len(target) != 3
        or target[0] not in {c["case_id"] for c in cases}
        or target[1] not in DRAWINGS
        or not re.fullmatch(r"[0-9A-F]+", target[2])
    ):
        raise ValueError("指定预览须使用批次内的 题号:专业:十六进制句柄")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run = output / p2["pack_id"] / stamp
    if run.resolve() != run:
        raise ValueError("输出路径发生重定向")
    run.mkdir(parents=True)
    report: dict = {
        "version": "P03.1",
        "run_id": stamp,
        "pack_id": p2["pack_id"],
        "focus": focus,
        "p01_run": p2["p01_run"],
        "p02_report": str(report_path),
        "p02_run": p2["run_id"],
        "ezdxf_version": p2["ezdxf_version"],
        "complete_cases": [],
        "drawings": [],
        "errors": [],
    }
    for case in cases:
        cid = case["case_id"]
        complete = True
        for drawing in p2["drawings"]:
            if drawing["case_key"] != case["case_key"]:
                continue
            name = drawing["discipline"]
            folder = run / cid / name
            folder.mkdir(parents=True)
            audit = {k: drawing[k] for k in ("case_id", "case_key", "discipline")}
            audit.update(p01_run=p2["p01_run"], p02_run=p2["run_id"], unit_converted=False)
            try:
                spec = verified_spec(parent, case)
                chosen = target[2] if target[:2] == [cid, name] else None
                result = measure_drawing(
                    case, report_path.parent / cid, parent, drawing, spec, folder, audit, chosen
                )
                report["drawings"].append(result)
                print(
                    cid,
                    name,
                    audit["status"],
                    "有效平面线",
                    result["stats"]["count"],
                    "轴距",
                    len(audit["axis_checks"]),
                    " ".join(audit["warnings"]),
                    flush=True,
                )
            except FAILURES as exc:
                complete = False
                audit.update(status="BLOCKED", error=f"{type(exc).__name__} {exc}")
                report["errors"].append(audit)
                print(cid, name, "拦截", audit["error"], flush=True)
            dump(folder / "unit_audit.json", audit)
            gc.collect()
        if complete:
            report["complete_cases"].append(case["case_key"])
    dump(run / "report.json", report)
    return run, report


def viewer_payload(run, report, drawing):
    cid, name = drawing["case_id"], drawing["discipline"]
    payload = p02.viewer_data(Path(report["p02_report"]).parent / cid, name)
    lines = load(run / cid / name / "lines_metrics.json")
    for screen, r in zip(payload["lines"], lines, strict=True):
        if screen[0] != r["handle"] or screen[3:5] != [r["raw_start"], r["raw_end"]]:
            raise ValueError("预览与 P02 端点不一致")
        screen[3:5] = [r["mm_start"], r["mm_end"]]
        screen.append(
            [
                r[k]
                for k in (
                    "raw_start",
                    "raw_end",
                    "dx_mm",
                    "dy_mm",
                    "dz_mm",
                    "length_mm",
                    "length_3d_mm",
                    "angle_rad",
                )
            ]
        )
    return payload


def build_viewer(run, report):
    demo = run / "demo"
    demo.mkdir()
    synthetic, payload, metrics = demo_data()
    dump(demo / "unit_audit.json", synthetic["demo"])
    dump(demo / "lines_metrics.json", metrics)
    write_page(demo, synthetic, lambda *_: payload)
    write_page(run, report, viewer_payload)


def write_page(run, report, payload_fn):
    template = Path(__file__).with_name("p02.html").read_text(encoding="utf8")
    plugin = Path(__file__).with_name("p03.js").read_text(encoding="utf8")
    before, after = template.split("<!--DATA-->")
    with (run / "index.html").open("x", encoding="utf8") as page:
        page.write(before)
        page.write('<script id="report" type="application/json">' + embedded(report) + "</script>\n")
        for drawing in report["drawings"]:
            cid, name = drawing["case_id"], drawing["discipline"]
            page.write(f'<script type="application/json" id="d-{cid}-{name}">')
            page.write(embedded(payload_fn(run, report, drawing)))
            page.write("</script>\n")
        page.write(after.replace("/*VIEWER_EXTENSION*/", plugin))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="P02 批次 report.json，默认读取最新公开批次")
    parser.add_argument("--output", type=Path, default=Path("artifacts/p03"))
    parser.add_argument("--cases", nargs="+", help="只读指定完整题号")
    parser.add_argument("--focus", default="", help="初始定位和 PNG 预览，格式为 题号:专业:句柄")
    parser.add_argument("--open", action="store_true", help="完成后打开离线量距工具")
    args = parser.parse_args(argv)
    # 只读预览不向原 DXF 写回代理对象，库的复制告警不混入单位告警。
    import logging

    logging.getLogger("ezdxf").setLevel(logging.ERROR)
    try:
        run, report = process(args.report or latest_sample(), args.output, args.cases, args.focus)
        build_viewer(run, report)
    except FAILURES as exc:
        print(f"P03 失败 {type(exc).__name__} {exc}", file=sys.stderr)
        return 2
    print("P03 完整题数", len(report["complete_cases"]), "拦截", len(report["errors"]), run / "index.html")
    if args.open:
        webbrowser.open((run / "index.html").as_uri())
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
