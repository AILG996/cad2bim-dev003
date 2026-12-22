"""P05 图纸分区与楼层目录。读取同批次 P04 全图和 P01 题规，生成双图对照页。"""

import argparse
import os
from datetime import datetime
import logging
from pathlib import Path
import re
import sys
import webbrowser

from PIL import Image, ImageDraw, ImageFont

from cad2bim import p03, p04
from cad2bim.p02 import DRAWINGS, load, dump, embedded
from cad2bim.views.catalog import catalog, flat_records
from cad2bim.views.view_index import build_index, demo

COLORS = {"目录": "#9365b7", "平面": "#087f76", "详图": "#326cbc", "排除": "#d3483b", "其他": "#657787"}


def latest_sample():
    candidates = sorted(
        p for p in Path("artifacts/p04/sample").iterdir() if re.fullmatch(r"\d{8}-\d{6}-\d{6}", p.name)
    )
    if not candidates:
        raise ValueError("请先运行 P04")
    return candidates[-1] / "report.json"


def inputs(path, case_ids=None):
    report = load(path)
    if (
        path.name != "report.json"
        or report["version"] != "P04.1"
        or report["run_id"] != path.parent.name
        or report["pack_id"] != path.parent.parent.name
        or report["unit"] != "mm"
        or report["coordinate_system"] != "WCS"
    ):
        raise ValueError("P04 版本、批次、单位或坐标系不符")
    prev = Path(report["p03_report"]).resolve()
    p3, p2, _, p1, cases = p04.inputs(prev)
    if any(p3[k] != report[k] for k in ("pack_id", "p02_run", "p01_run")):
        raise ValueError("P04 跨批次")
    complete = report["complete_cases"]
    cases = [c for c in cases if c["case_key"] in complete]
    if not cases or len(cases) != len(complete) or len(set(complete)) != len(complete):
        raise ValueError("P04 完整题号不符")
    if case_ids:
        if set(case_ids) - {c["case_id"] for c in cases}:
            raise ValueError("指定题号未通过 P04")
        cases = [c for c in cases if c["case_id"] in case_ids]
    for case in cases:
        rows = [d for d in report["drawings"] if d["case_key"] == case["case_key"]]
        if (
            len(rows) != 2
            or {r["discipline"] for r in rows} != set(DRAWINGS)
            or any(r["case_key"] == case["case_key"] for r in report["errors"])
        ):
            raise ValueError("P04 双图未成对通过")
        for row in rows:
            old = next(
                d
                for d in p3["drawings"]
                if d["case_key"] == case["case_key"] and d["discipline"] == row["discipline"]
            )
            if (
                any(row[k] != old[k] for k in ("file", "case_id"))
                or row["factor_to_mm"] != old["audit"]["factor_to_mm"]
            ):
                raise ValueError("文件或换算依据已改变")
    return report, p1, cases, (path.parent, prev.parent, p2, p1)


def exclusion_rules(spec):
    lines = Path(spec["source_path"]).read_text(encoding="utf-8-sig").splitlines()
    # 普通构件排除项不构成整纸排除条件。
    return [
        dict(keyword=term.removeprefix("独立"), term=term, line=i, raw_text=line)
        for term in spec["exclusions"]
        if term.startswith("独立") or term.endswith("工艺详图")
        for i, line in enumerate(lines, 1)
        if term in line
    ]


def draw_boxes(folder, doc, paths):
    frames = doc["frames"]
    bounds = [f["bbox_mm"] for f in frames]
    left = min(r[0] for r in bounds)
    bottom = min(r[1] for r in bounds)
    right = max(r[2] for r in bounds)
    top = max(r[3] for r in bounds)
    scale = min(4600 / (right - left), 3400 / (top - bottom))
    width = max(1600, round((right - left) * scale) + 96)
    height = round((top - bottom) * scale) + 165
    img = Image.new("RGB", (width, height), "#f7f9fc")
    paint = ImageDraw.Draw(img, "RGBA")
    candidates = [
        os.environ.get("CAD2BIM_CJK_FONT", ""),
        "C:/Windows/Fonts/msyh.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
    ]
    face = next((f for f in candidates if f and Path(f).is_file()), None)
    if face is None:
        raise RuntimeError(
            "未找到可用中文字体；请设置环境变量 CAD2BIM_CJK_FONT 指向 .ttf/.ttc 字体文件"
        )

    def xy(x, y):
        return round((x - left) * scale) + 48, round((top - y) * scale) + 110

    for p in paths:
        paint.line([xy(x, y) for x, y in zip(p[::2], p[1::2])], fill="#9ba9b7", width=1)
    for v in doc["views"]:
        x, y, r, t = v["bbox_mm"]
        if v["storey_ids"]:
            paint.rectangle([xy(x, t), xy(r, y)], outline="#e49431", width=2)
    for f in frames:
        x, y, r, t = f["bbox_mm"]
        a, b = xy(x, t)
        c, d = xy(r, y)
        color = COLORS[f["kind"]]
        paint.rectangle((a, b, c, d), fill="#ed403436" if f["exclusion"] else None, outline=color, width=4)
        label = f["frame_id"] + " " + (f["sheet_number"] or "") + " " + f["title"]
        size = max(10, min(23, int((c - a - 10) / max(1, len(label) * 0.84))))
        font = ImageFont.truetype(face, size)
        while paint.textlength(label, font=font) > c - a - 8 and len(label) > 4:
            label = label[:-1]
        paint.rectangle((a, b, a + round(paint.textlength(label, font=font)) + 8, b + size + 9), fill=color)
        paint.text((a + 4, b + 1), label, fill="white", font=font)
    name = "建筑" if doc["discipline"] == "architecture" else "结构"
    font = ImageFont.truetype(face, 30)
    paint.text(
        (48, 25), f"P05   {doc['case_key']}   {name}图   /   {len(frames)} 框", font=font, fill="#1b344c"
    )
    for i, (kind, color) in enumerate(COLORS.items()):
        paint.text((720 + 135 * i, 25), "■ " + kind, font=font, fill=color)
    img.save(folder / "view_boxes.png")


def process(path, output, case_ids=None):
    path, output = path.resolve(), output.resolve()
    report, p1, cases, upstream = inputs(path, case_ids)
    if any(output.is_relative_to(d) for d in upstream):
        raise ValueError("输出不能写入上游批次")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run = output / report["pack_id"] / stamp
    if run.resolve() != run:
        raise ValueError("输出目录重定向")
    run.mkdir(parents=True)
    result: dict = dict(
        version="P05.1",
        pack_id=report["pack_id"],
        run_id=stamp,
        p04_report=str(path),
        p01_run=report["p01_run"],
        unit="mm",
        coordinate_system="WCS",
        colors=COLORS,
        complete_cases=[],
        cases=[],
        errors=[],
    )
    dump(run / "demo.json", demo())
    for case in cases:
        key = case["case_key"]
        cid = case["case_id"]
        try:
            spec = p03.verified_spec(p1, case)
            rules = exclusion_rules(spec)
            docs = {}
            for name in DRAWINGS:
                item = next(d for d in report["drawings"] if d["case_key"] == key and d["discipline"] == name)
                source = path.parent / cid / name / "flat_geometry.json"
                if source.resolve() != source or not source.is_relative_to(path.parent):
                    raise ValueError("P04 图源路径不匹配")
                folder = run / cid / name
                folder.mkdir(parents=True)
                doc, paths, labels = catalog(flat_records(source, item), key, name, rules)
                doc.update(file=item["file"], p04_run=report["run_id"], source=str(source))
                docs[name] = doc
                draw_boxes(folder, doc, paths)
                with (folder / "geometry.js").open("x", encoding="utf8") as stream:
                    stream.write(
                        "registerGeometry("
                        + embedded(cid)
                        + ","
                        + embedded(name)
                        + ","
                        + embedded(paths)
                        + ","
                        + embedded(labels)
                        + ");"
                    )
                del paths, labels
            idx = build_index(**docs)
            idx.update(p04_run=report["run_id"], p01_run=report["p01_run"])
            for name, doc in docs.items():
                dump(run / cid / name / "views.json", doc)
            dump(run / cid / "view_index.json", idx)
            with (run / cid / "catalog.js").open("x", encoding="utf8") as stream:
                stream.write(
                    "registerCatalog(" + embedded(cid) + "," + embedded(dict(index=idx, docs=docs)) + ");"
                )
            total = sum(len(d["frames"]) for d in docs.values())
            pairs = sum(bool(f["pairs"]) for f in idx["floors"])
            stats = dict(
                case_id=cid,
                case_key=key,
                frames=total,
                paired=pairs,
                storeys=len(idx["floors"]),
                unresolved=len(idx["unresolved"]),
                excluded=sum(bool(f["exclusion"]) for d in docs.values() for f in d["frames"]),
            )
            result["complete_cases"].append(key)
            result["cases"].append(stats)
            print(
                cid,
                "图框",
                total,
                "楼层配对",
                pairs,
                "/",
                stats["storeys"],
                "排除",
                stats["excluded"],
                "待查引用",
                stats["unresolved"],
                flush=True,
            )
        except p03.FAILURES as exc:
            result["errors"].append(dict(case_key=key, error=f"{type(exc).__name__} {exc}"))
            print(cid, "已拦截", exc, flush=True)
    dump(run / "report.json", result)
    return run, result


def build_viewer(run, report):
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    with (run / "index.html").open("x", encoding="utf8") as out:
        out.write(
            page.replace("/*REPORT*/", embedded(report)).replace(
                "/*DEMO*/", embedded(load(run / "demo.json"))
            )
        )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, help="P04 的 report.json，默认最新公开批次")
    cli.add_argument("--cases", nargs="+", help="指定完整题号")
    cli.add_argument("--output", type=Path, default=Path("artifacts/p05"))
    cli.add_argument("--open", action="store_true", help="完成后打开双图对照")
    args = cli.parse_args(argv)
    logging.getLogger("ezdxf").setLevel(logging.ERROR)
    try:
        run, result = process(args.report or latest_sample(), args.output, args.cases)
        build_viewer(run, result)
    except p03.FAILURES as exc:
        print(f"P05 失败 {type(exc).__name__} {exc}", file=sys.stderr)
        return 2
    print("P05 完整题数", len(result["complete_cases"]), "拦截", len(result["errors"]), run / "index.html")
    if args.open:
        webbrowser.open((run / "index.html").as_uri())
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
