"""P06 轴线与轴号识别器。只读取 P05 完整题目，保留单张视图的毫米世界坐标。"""

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
import re
import sys
import webbrowser

from cad2bim import p03, p05
from cad2bim.geo.axes import Drawing, RULES, check_spacing
from cad2bim.p02 import DRAWINGS, dump, embedded, load
from cad2bim.p06_demo import demo
from cad2bim.views.catalog import flat_records


def latest_sample():
    folders = sorted(
        d for d in Path("artifacts/p05/sample").iterdir() if re.fullmatch(r"\d{8}-\d{6}-\d{6}", d.name)
    )
    if not folders:
        raise ValueError("请先运行 P05")
    return folders[-1] / "report.json"


def inputs(path, case_ids):
    report = load(path)
    if (
        path.name != "report.json"
        or report["version"] != "P05.1"
        or report["run_id"] != path.parent.name
        or report["pack_id"] != path.parent.parent.name
        or report["unit"] != "mm"
        or report["coordinate_system"] != "WCS"
    ):
        raise ValueError("P05 版本、批次或坐标系不符")
    p4 = Path(report["p04_report"]).resolve()
    prev, p1, cases, chain = p05.inputs(p4)
    if report["p01_run"] != prev["p01_run"] or report["pack_id"] != prev["pack_id"]:
        raise ValueError("P05 上游批次不一致")
    keys = report["complete_cases"]
    cases = [c for c in cases if c["case_key"] in keys]
    if (
        not cases
        or len(cases) != len(keys)
        or len(set(keys)) != len(keys)
        or {c["case_key"] for c in report["cases"]} != set(keys)
        or any(e["case_key"] in keys for e in report["errors"])
    ):
        raise ValueError("P05 完整题目不一致")
    if case_ids:
        if set(case_ids) - {c["case_id"] for c in cases}:
            raise ValueError("指定题号未通过 P05")
        cases = [c for c in cases if c["case_id"] in case_ids]
    return report, prev, p1, cases, chain


def checked(path):
    if path.resolve() != path:
        raise ValueError("上游文件路径重定向")
    return load(path)


def views_for(folder, p4, index, case, name):
    cid = case["case_id"]
    doc = checked(folder / cid / name / "views.json")
    source = p4 / cid / name / "flat_geometry.json"
    if (
        doc["case_key"] != case["case_key"]
        or doc["discipline"] != name
        or doc["source"] != str(source)
        or source.resolve() != source
        or doc["p04_run"] != p4.name
        or doc["unit"] != "mm"
        or doc["coordinate_system"] != "WCS"
    ):
        raise ValueError("P05 视图与 P04 图源不符")
    index_rows = [v for v in index["views"] if v["discipline"] == name]
    if len(doc["views"]) != len(index_rows):
        raise ValueError("目录视图数不一致")
    frames = {f["frame_id"]: f for f in doc["frames"]}
    allowed = {vid for f in index["floors"] for vid in f[name]}
    result = []
    for v, row in zip(doc["views"], index_rows):
        if (
            v["case_key"] != case["case_key"]
            or any(v[k] != row[k] for k in row)
            or v["view_id"] not in frames[v["frame_id"]]["view_ids"]
        ):
            raise ValueError("视图题号、位置或专业不符")
        f = frames[v["frame_id"]]
        if (
            v["view_id"] not in allowed
            or v["view_id"] in index["review"]
            or not v["storey_ids"]
            or v["exclusion"]
            or f["exclusion"]
            or f["kind"] != "平面"
            or v.get("review")
        ):
            continue
        a, b, r, t = v["bbox_mm"]
        x, y, c, d = f["bbox_mm"]
        if not (x <= a < r <= c and y <= b < t <= d):
            raise ValueError("视图超出原图框")
        result.append(dict(v, paper_mm=f["bbox_mm"]))
    return source, result


def read_drawing(source, item, p2, p3):
    """校验批次、图纸、线段来源和单位，不再换算已展开的坐标。"""
    cid, name = item["case_id"], item["discipline"]
    old = next(d for d in p3["drawings"] if d["case_key"] == item["case_key"] and d["discipline"] == name)
    meta = checked(p2 / cid / f"raw_meta_{name}.json")
    if (
        meta["sha256"] != old["audit"]["sha256"]
        or meta["case_key"] != item["case_key"]
        or meta["discipline"] != name
    ):
        raise ValueError("P02 线型与 P03 图源不匹配")
    raw = checked(p2 / cid / f"raw_lines_{name}.json")
    lt = {r["handle"]: r["linetype"] for r in raw}
    if len(lt) != len(raw) or len(raw) != old["line_count"] or any(r["file"] != item["file"] for r in raw):
        raise ValueError("P02 直线文件或数量不符")
    return Drawing(flat_records(source, item), meta, lt)


def summarize(view, checks):
    view["checks"] = check_spacing(view["axes"], checks, view["bubbles"])
    bad = [c["pair"] for c in view["checks"] if c["status"] == "超差"]
    if bad:
        reason = "同名轴距与题面不符，需核对 " + "、".join(bad)
    elif not view["intersections"]:
        reason = "可确认的实体轴交点不足"
    else:
        reason = None
    view["hold_reason"] = reason
    return dict(
        **{
            k: view[k]
            for k in (
                "view_id",
                "frame_id",
                "discipline",
                "sheet_number",
                "title",
                "storey_ids",
                "bbox_mm",
                "hold_reason",
            )
        },
        intersections=[] if reason else view["intersections"],
        **(
            {"raw_intersections": view["intersections"]}
            if reason and "同名轴距与题面不符" in reason and view.get("intersections")
            else {}
        ),
    )


def run_case(run, case, report, prev, p1, chain):
    cid = case["case_id"]
    key = case["case_key"]
    p4, p3, p2, _ = chain
    p5 = Path(report["p05_report"]).parent
    index = checked(p5 / cid / "view_index.json")
    if (
        index["case_key"] != key
        or index["p04_run"] != p4.name
        or index["p01_run"] != p1.name
        or index["unit"] != "mm"
        or index["coordinate_system"] != "WCS"
        or len({v["view_id"] for v in index["views"]}) != len(index["views"])
    ):
        raise ValueError("P05 楼层目录不一致")
    spec = p03.verified_spec(p1, case)
    prior = checked(p3 / "report.json")
    summary: dict = dict(
        case_id=cid, case_key=key, drawings=[], holds=[], views=0, held=0, points=0, usable=0
    )
    handoff: dict = dict(case_key=key, unit="mm", coordinate_system="WCS", p05_run=p5.name, views=[])
    for name in DRAWINGS:
        item = next(r for r in prev["drawings"] if r["case_key"] == key and r["discipline"] == name)
        source, views = views_for(p5, p4, index, case, name)
        if not views:
            raise ValueError("缺少有楼层依据的平面视图")
        data = read_drawing(source, item, p2, prior)
        payload: dict = dict(
            case_key=key,
            discipline=name,
            unit="mm",
            coordinate_system="WCS",
            file=item["file"],
            p05_run=p5.name,
            p04_run=p4.name,
            p02_run=p2.name,
            rules=RULES,
            views=[],
        )
        total: Counter[str] = Counter()
        held = 0
        for v in views:
            g = data.extract(v)
            g["preferred_for"] = [
                f["storey_id"] for f in index["floors"] if f["pairs"] and f["pairs"][0][name] == v["view_id"]
            ]
            transfer = summarize(g, spec["axis_spacings_mm"])
            if transfer["hold_reason"]:
                summary["holds"].append(
                    {
                        k: transfer[k]
                        for k in (
                            "view_id",
                            "discipline",
                            "title",
                            "sheet_number",
                            "storey_ids",
                            "hold_reason",
                        )
                    }
                )
            handoff["views"].append(transfer)
            held += int(bool(transfer["hold_reason"]))
            summary["usable"] += len(transfer["intersections"])
            payload["views"].append(g)
            total.update(g["counts"])
        folder = run / cid / name
        folder.mkdir(parents=True)
        dump(folder / "grids.json", payload)
        with (folder / "drawing.js").open("x", encoding="utf8") as stream:
            stream.write("receive(" + embedded(payload) + "," + embedded(data.background) + ");")
        summary["views"] += len(views)
        summary["held"] += held
        summary["points"] += total["points"]
        summary["drawings"].append(dict(discipline=name, counts=dict(total), held=held, views=len(views)))
        print(
            cid,
            name,
            "视图",
            len(views),
            "已绑轴",
            total["named"],
            "交点",
            total["points"],
            "暂缓",
            held,
            flush=True,
        )
        del data
    dump(run / cid / "grids.json", handoff)
    return summary


def process(path, output, case_ids=None):
    path, output = path.resolve(), output.resolve()
    p5, prev, p1, cases, chain = inputs(path, case_ids)
    if any(output.is_relative_to(d) for d in (*chain, path.parent)):
        raise ValueError("输出不能写入上游批次")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run = output / p5["pack_id"] / stamp
    if run.resolve() != run:
        raise ValueError("输出目录重定向")
    run.mkdir(parents=True)
    report: dict = dict(
        version="P06.1",
        run_id=stamp,
        pack_id=p5["pack_id"],
        p05_report=str(path),
        p04_report=p5["p04_report"],
        p01_run=p1.name,
        coordinate_system="WCS",
        unit="mm",
        rules=RULES,
        cases=[],
        errors=[],
        complete_cases=[],
    )
    for case in cases:
        try:
            summary = run_case(run, case, report, prev, p1, chain)
            report["cases"].append(summary)
            report["complete_cases"].append(case["case_key"])
        except p03.FAILURES as exc:
            report["errors"].append(dict(case_key=case["case_key"], error=f"{type(exc).__name__} {exc}"))
            print(case["case_key"], "已拦截", exc, flush=True)
    dump(run / "report.json", report)
    dump(run / "demo.json", demo())
    return run, report


def build_viewer(run, report):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    with (run / "index.html").open("x", encoding="utf8") as out:
        out.write(
            template.replace("/*REPORT*/", embedded(report)).replace(
                "/*DEMO*/", embedded(load(run / "demo.json"))
            )
        )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, help="P05 的 report.json，默认最新公开批次")
    cli.add_argument("--cases", nargs="+", help="指定完整题号")
    cli.add_argument("--output", type=Path, default=Path("artifacts/p06"))
    cli.add_argument("--open", action="store_true", help="生成后打开查看器")
    args = cli.parse_args(argv)
    try:
        run, result = process(args.report or latest_sample(), args.output, args.cases)
        build_viewer(run, result)
    except p03.FAILURES as exc:
        print(f"P06 失败 {type(exc).__name__} {exc}", file=sys.stderr)
        return 2
    print("P06 完整题数", len(result["complete_cases"]), "拦截", len(result["errors"]), run / "index.html")
    if args.open:
        webbrowser.open((run / "index.html").as_uri())
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
