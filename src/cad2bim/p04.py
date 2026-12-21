"""P04 图块与标注读取器。从完整 P03 批次回到同源 DXF，只读生成新的离线批次。"""

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
import gc
import logging
from pathlib import Path
import re
import sys
import webbrowser

from cad2bim import p03
from cad2bim.geo.measure import resolve_unit_factor, check_axis_evidence
from cad2bim.geo.spatial import SpatialIndex
from cad2bim.io.blocks import BlockReader, MARKS, CURVE_TOL_MM
from cad2bim.p02 import DRAWINGS, load, dump, embedded
from cad2bim.p04_demo import sample_document


def latest_sample():
    candidates = sorted(
        p for p in Path("artifacts/p03/sample").iterdir() if re.fullmatch(r"\d{8}-\d{6}-\d{6}", p.name)
    )
    if not candidates:
        raise ValueError("请先运行 P03")
    return candidates[-1] / "report.json"


def inputs(path, case_ids=None):
    if path.name != "report.json":
        raise ValueError("需要 P03 的 report.json")
    report = load(path)
    if (
        report["version"] != "P03.1"
        or report["run_id"] != path.parent.name
        or report["pack_id"] != path.parent.parent.name
    ):
        raise ValueError("P03 版本、题包或批次不符")
    p2 = Path(report["p02_report"]).resolve()
    prior, parent, cases = p03.inputs(p2, None)
    if (
        report["p02_run"] != prior["run_id"]
        or report["pack_id"] != prior["pack_id"]
        or report["p01_run"] != prior["p01_run"]
    ):
        raise ValueError("跨批次图纸或题包")
    complete = report["complete_cases"]
    cases = [c for c in cases if c["case_key"] in complete]
    if not cases or len(cases) != len(complete) or len(set(complete)) != len(complete):
        raise ValueError("P03 没有可用的完整题目或题号不一致")
    if case_ids:
        if set(case_ids) - {c["case_id"] for c in cases}:
            raise ValueError("指定题号未通过 P03")
        cases = [c for c in cases if c["case_id"] in case_ids]
    for case in cases:
        rows = [d for d in report["drawings"] if d["case_key"] == case["case_key"]]
        if (
            len(rows) != 2
            or {r["discipline"] for r in rows} != set(DRAWINGS)
            or any(r["case_key"] == case["case_key"] for r in report["errors"])
        ):
            raise ValueError("P03 双图未成对通过")
    return report, p2.parent, prior, parent, cases


def read_source(case, drawing, p3_folder, p2_folder, prior, parent):
    name = drawing["discipline"]
    old = next(d for d in prior["drawings"] if d["case_key"] == case["case_key"] and d["discipline"] == name)
    if any(old[k] != drawing[k] for k in old):
        raise ValueError("P03 与 P02 图纸信息不符")
    spec = p03.verified_spec(parent, case)
    code = old["header"]["$INSUNITS"]
    factor, source, _ = resolve_unit_factor(code, spec["unit"])
    audit = load(p3_folder / name / "unit_audit.json")
    if (
        audit != drawing["audit"]
        or audit["status"] not in ("OK", "WARNING")
        or audit["unit_converted"] is not True
        or audit["factor_to_mm"] != factor
        or audit["unit_source"] != source
        or audit["instruction"] != spec["unit_info"]
        or audit["sha256"] != case["sha256"][DRAWINGS[name]]
        or audit["insunits"] != code
        or audit["discipline"] != name
        or audit["case_key"] != case["case_key"]
        or audit["p02_run"] != prior["run_id"]
        or audit["p01_run"] != prior["p01_run"]
    ):
        raise ValueError("P03 单位证据与同题原始文件不一致")
    check_axis_evidence(audit["axis_checks"])
    doc, raw = p03.verify_drawing(case, p2_folder, parent, old)
    # 只将 P03 毫米线用作对照，变换的输入始终是原图。
    mm = load(p3_folder / name / "lines.json")
    for row, other in zip(raw, mm, strict=True):
        if (
            row["handle"] != other["handle"]
            or other["unit_converted"] is not True
            or any([v * factor for v in row["raw_" + end]] != other["mm_" + end] for end in ("start", "end"))
        ):
            raise ValueError("P03 顶层毫米线与原图不一致")
    return doc, factor, audit["warnings"]


def screen_row(row):
    # 浏览器仅取画图与核验必需字段，完整 WCS 三维坐标保存在交接表。
    return [
        row["id"],
        row["type"],
        row["layer"],
        [[v for p in line for v in p[:2]] for line in row["paths_mm"]],
        row.get("text", ""),
        row["is_mirrored"],
        {
            k: row[k]
            for k in (
                "raw_text",
                "rotation_rad",
                "tag",
                "align",
                "invisible",
                "text_x_mm",
                "text_y_mm",
                "raw_measurement",
                "measurement_mm",
                "definition_points_mm",
                "reversed",
            )
            if k in row
        },
    ]


def choose_window(example, synthetic):
    if synthetic:
        return [345, -49, 475, 111]
    x, y = example["paths_mm"][0][0][:2]
    radius = min(2200, max(420, example.get("height_mm", 120) * 4))
    return [x - radius, y - radius * 0.66, x + radius, y + radius * 0.66]


def write_drawing(folder, doc, file, factor, synthetic=False):
    """流式写三份表，每次只保留一张图的空间索引。"""
    folder.mkdir(parents=True, exist_ok=False)
    spatial = SpatialIndex()
    example = None
    best = -1
    nested = 0
    with ExitStack() as stack:

        def stream(name, start):
            out = stack.enter_context((folder / name).open("x", encoding="utf8"))
            out.write(start)
            return out

        flat = stream("flat_geometry.json", "[")
        expanded = stream("expanded_inserts.json", '{"entities":[')
        view = stream("view.js", "showDrawing([")

        def emit(row):
            nonlocal example, best, nested
            payload = embedded(row)
            sep = ",\n" if spatial.ids else ""
            flat.write(sep + payload)
            view.write(sep + embedded(screen_row(row)))
            if row["insert_path"]:
                expanded.write((",\n" if nested else "") + payload)
                nested += 1
            spatial.add(row)
            score = 0
            if row["type"] in MARKS and row.get("text", "").strip() and not row.get("invisible"):
                score = (
                    1
                    + 2 * bool(row["insert_path"])
                    + int(row["type"] == "ATTRIB")
                    + int(2 <= len(row["text"]) <= 8)
                    + int(80 <= row.get("height_mm", 0) <= 350)
                    + int(bool(re.search("[一-龥]", row["text"])))
                )
            if synthetic:
                score = (
                    10 if row["type"] == "TEXT" and row.get("text") == "门" and not row["is_mirrored"] else 0
                )
            if score > best:
                best, example = score, row

        reader = BlockReader(emit, file, factor)
        reader.read(doc)
        flat.write("]")
        expanded.write(
            '],"instances":'
            + embedded(reader.instances)
            + ',"attribute_definitions":'
            + embedded(reader.templates)
            + "}"
        )
        view.write("]," + embedded(reader.instances) + ",")
        types = Counter(r["type"] for r in reader.unsupported)
        unsupported = {"counts": dict(types), "objects": reader.unsupported}
        dump(folder / "unsupported.json", unsupported)
        dump(folder / "block_issues.json", reader.issues)
        dump(folder / "spatial_index.json", spatial.export())
        window = choose_window(example, synthetic) if example else [0, 0, 100, 100]
        hits = spatial.query(window)
        if hits != spatial.query(window, scan=True):
            raise ValueError("空间索引与逐条查询结果不一致")
        query = {"window_mm": window, "ids": hits, "focus": example["id"] if example else None}

        dump(folder / "query.json", query)
        view.write(embedded({"issues": reader.issues, "unsupported": unsupported, **query}) + ");")
    return {
        "file": file,
        "factor_to_mm": factor,
        "counts": dict(reader.counts),
        "objects": len(spatial.ids),
        "expanded": nested,
        "instances": len(reader.instances),
        "nested": sum(len(r["insert_path"]) > 1 for r in reader.instances),
        "mirrored": sum(r.get("is_mirrored", False) for r in reader.instances),
        "templates": len(reader.templates),
        "unsupported": dict(types),
        "issues": dict(Counter(r.get("status", "GEOMETRY") for r in reader.issues)),
        "sample_hits": len(hits),
        "sample_focus": query["focus"],
    }


def process(path, output, case_ids=None):
    path, output = path.resolve(), output.resolve()
    report, p2, prior, parent, cases = inputs(path, case_ids)
    if any(output.is_relative_to(x) for x in (path.parent, p2, parent)):
        raise ValueError("输出目录不能在上游批次中")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run = output / report["pack_id"] / stamp
    if run.resolve() != run:
        raise ValueError("输出目录重定向")
    run.mkdir(parents=True)
    result: dict = {
        "version": "P04.1",
        "pack_id": report["pack_id"],
        "run_id": stamp,
        "p03_report": str(path),
        "p02_run": report["p02_run"],
        "p01_run": report["p01_run"],
        "unit": "mm",
        "coordinate_system": "WCS",
        "curve_tolerance_mm": CURVE_TOL_MM,
        "drawings": [],
        "errors": [],
        "complete_cases": [],
    }
    demo = sample_document()
    result["demo"] = write_drawing(run / "demo", demo, "合成自测.dxf", 1.0, True)
    demo.saveas(run / "demo" / "synthetic.dxf")
    for case in cases:
        cid = case["case_id"]
        ok = True
        for item in report["drawings"]:
            if item["case_key"] != case["case_key"]:
                continue
            name = item["discipline"]
            tag = {"case_key": case["case_key"], "case_id": cid, "discipline": name}
            try:
                doc, factor, warnings = read_source(case, item, path.parent / cid, p2 / cid, prior, parent)
                stats = write_drawing(run / cid / name, doc, item["file"], factor)
                result["drawings"].append({**tag, **stats, "warnings": warnings})
                print(
                    cid,
                    name,
                    "对象",
                    stats["objects"],
                    "实例",
                    stats["instances"],
                    "框选",
                    stats["sample_hits"],
                    "异常",
                    stats["issues"],
                    "未支持",
                    sum(stats["unsupported"].values()),
                    flush=True,
                )
            except p03.FAILURES as exc:
                msg = f"{type(exc).__name__} {exc}"
                ok = False
                result["errors"].append({**tag, "error": msg})
                print(cid, name, "已拦截", msg, flush=True)
            finally:
                doc = None
                gc.collect()
        if ok:
            result["complete_cases"].append(case["case_key"])
    dump(run / "report.json", result)
    return run, result


def build_viewer(run, report):
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    with (run / "index.html").open("x", encoding="utf8") as out:
        out.write(page.replace("/*REPORT*/", embedded(report)))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, help="P03 批次 report.json，默认最新公开批次")
    cli.add_argument("--cases", nargs="+", help="指定完整题号")
    cli.add_argument("--output", type=Path, default=Path("artifacts/p04"))
    cli.add_argument("--open", action="store_true", help="生成后打开离线查看器")
    args = cli.parse_args(argv)
    logging.getLogger("ezdxf").setLevel(logging.ERROR)
    try:
        run, result = process(args.report or latest_sample(), args.output, args.cases)
        build_viewer(run, result)
    except p03.FAILURES as exc:
        print(f"P04 失败 {type(exc).__name__} {exc}", file=sys.stderr)
        return 2
    print(
        "P04 完整题数", len(result["complete_cases"]), "拦截图数", len(result["errors"]), run / "index.html"
    )
    if args.open:
        webbrowser.open((run / "index.html").as_uri())
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
