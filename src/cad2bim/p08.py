"""P08 构件记录检查器。无输入时运行四条模拟记录，有输入时逐件检查并隔离错误。"""

import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
import webbrowser

from cad2bim.ifc_engine.record_schema import SCHEMA, RULES, example
from cad2bim.ifc_engine.records import finite, problem, validate_batch
from cad2bim.p02 import dump, embedded, load

VERSION = "P08.1"


def strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON 同一对象含重复字段 {key}，请先消除歧义")
        result[key] = value
    return result


def unpack(doc):
    if isinstance(doc, list):
        return doc, {}
    if not isinstance(doc, dict):
        raise ValueError("输入须为单件、记录数组或含 elements 的汇总")
    if "elements" not in doc:
        return [doc], {}
    if not isinstance(doc["elements"], list) or "element_id" in doc:
        raise ValueError("汇总须用 elements 数组，不得与单件混写")
    if "unit" in doc and doc["unit"] != "mm":
        raise ValueError("汇总单位必须为 mm")
    return doc["elements"], {k: v for k, v in doc.items() if k != "elements"}


def storey_ids(rows):
    if rows is None:
        return None
    if not isinstance(rows, list):
        raise ValueError("楼层表须为数组")
    ids = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("楼层表条目不是对象")
        sid = row.get("storey_id")
        if not isinstance(sid, str) or not sid.strip() or sid in ids or not finite(row.get("elevation_mm")):
            raise ValueError("楼层编号缺失、重号或标高无效")
        if not isinstance(row.get("storey_name"), str) or not row["storey_name"].strip():
            raise ValueError("楼层表缺楼层名称")
        ids.add(sid)
    return ids


def p07_check(path, cid, *, allow_base_columns=False):
    """可选的上游来源检查。逐件核视图与图对，不用楼层高度替代构件高度。"""
    report = load(path)
    if (
        path.name != "report.json"
        or report["version"] != "P07.1"
        or report["unit"] != "mm"
        or report["run_id"] != path.parent.name
        or report["pack_id"] != path.parent.parent.name
    ):
        raise ValueError("P07 版本、批次或单位不符")
    if not isinstance(cid, str) or not re.fullmatch(r"[\w-]+", cid):
        raise ValueError("联查 P07 时请指定题号")
    matches = [c for c in report["cases"] if c["case_id"] == cid]
    if len(matches) != 1 or matches[0]["case_key"] not in report["complete_cases"]:
        raise ValueError("题号不在 P07 完整题目中")
    key = matches[0]["case_key"]
    folder = path.parent / cid
    frames, levels = [load(folder / f) for f in ["frames.json", "elevations.json"]]
    if (
        any(
            d["case_key"] != key
            or d["run_id"] != path.parent.name
            or d["unit"] != "mm"
            or d["version"] != "P07.1"
            for d in (frames, levels)
        )
        or frames["p06_run"] != levels["p06_run"]
        or frames["p01_run"] != levels["p01_run"]
    ):
        raise ValueError("P07 坐标与标高来源不一致")
    floors = {f["storey_id"]: f for f in levels["floors"]}

    def check(e):
        sid = e["storey_id"]
        prov = e["provenance"]
        vid = prov["view_id"]
        pairs = [
            p for p in frames["pairs"] if p["storey_id"] == sid and vid in (p["architecture"], p["structure"])
        ]
        if sid not in floors:
            return [problem("storey_id", "p07_storey", "P07 没有该楼层")]
        if not pairs:
            return [problem("provenance.view_id", "p07_view", "P07 该层无匹配来源视图")]
        if "pair_id" in e:
            pairs = [p for p in pairs if p["pair_id"] == e["pair_id"]]
            if not pairs:
                return [problem("pair_id", "p07_pair", "图纸组合与来源视图或楼层不符")]
        usable = [
            p for p in pairs if p["xy_status"] == "通过" and p["arch_to_global"] and p["struct_to_global"]
        ]
        if not usable:
            return [problem("provenance.view_id", "p07_xy", "P07 图纸对齐暂缓，不能传给建模")]
        if floors[sid]["issues"] or not any(p["ready_3d"] for p in usable):
            if (
                allow_base_columns
                and sid == "F1"
                and e.get("category") == "column"
                and floors[sid].get("arch_finish_z_mm") is not None
                and e.get("z_bottom_mm") is not None
            ):
                base_notes = [
                    n
                    for n in levels.get("notes", [])
                    if n.get("source", {}).get("kind") == "结构层高表"
                    and n.get("source", {}).get("title", "").startswith("基顶")
                    and n.get("mm") == e["z_bottom_mm"]
                ]
                base_src = prov.get("base_level_source")
                has_verified_note = (
                    isinstance(base_src, dict)
                    and bool(base_src.get("id"))
                    and "基顶" in str(base_src.get("text") or "")
                    and base_src.get("mm") == e["z_bottom_mm"]
                )
                if not base_notes and not has_verified_note:
                    return [problem("z_bottom_mm", "p07_z", "F1 柱底标高未获基顶附注支持")]
                return []
            return [problem("storey_id", "p07_z", "P07 本层两套标高尚未核齐")]
        return []

    return check


def safe_view(v):
    """非有限 JSON 数值仅在原始记录视图中按文字显示，合格数组永远不含此类数。"""
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    if isinstance(v, dict):
        return {k: safe_view(t) for k, t in v.items()}
    if isinstance(v, list):
        return [safe_view(t) for t in v]
    return v


def process(source, output, p07_report=None, case_id=None, *, allow_base_columns=False):
    demo = source is None
    if demo:
        if p07_report or case_id:
            raise ValueError("模拟批次独立运行。联查题目时请提供 --input")
        doc = example()
    else:
        source = source.resolve()
        doc = json.loads(source.read_text(encoding="utf-8-sig"), object_pairs_hook=strict_object)
    items, meta = unpack(doc)
    if not items:
        raise ValueError("输入没有构件记录")
    cid = meta.get("case_id") or case_id
    if case_id and cid != case_id:
        raise ValueError("指定题号与输入题号不一致")
    if cid is not None and not isinstance(cid, str):
        raise ValueError("题号须为文本")
    check = None
    storeys = meta.get("storeys")
    if p07_report:
        p07_report = p07_report.resolve()
        check = p07_check(p07_report, cid, allow_base_columns=allow_base_columns)
        # 仅采用已核齐的建筑完成面作楼层原点。结构标高留给构件计算。
        floors = load(p07_report.parent / cid / "elevations.json")["floors"]
        known = {
            f["storey_id"]: f["arch_finish_z_mm"]
            for f in floors
            if not f["issues"]
            or (allow_base_columns and f["storey_id"] == "F1" and f.get("arch_finish_z_mm") is not None)
        }
        if storeys is None:
            storeys = [dict(storey_id=k, storey_name=k, elevation_mm=v) for k, v in known.items()]
        else:
            storey_ids(storeys)
            if any(known.get(row["storey_id"]) != row["elevation_mm"] for row in storeys):
                raise ValueError("输入楼层与 P07 建筑完成面不一致")
        if output.resolve().is_relative_to(p07_report.parent):
            raise ValueError("禁止写入 P07 来源批次")
    accepted, entries = validate_batch(
        items, unit=meta.get("unit"), storeys=storey_ids(storeys), source_check=check
    )
    rejected = [row for row in entries if row["issues"]]
    if demo:
        expected = [[], ["missing"], ["exclusiveMinimum"], ["self_intersection"]]
        if [[issue["code"] for issue in row["issues"]] for row in entries] != expected or len(accepted) != 1:
            raise ValueError("模拟校验与手算预期不符")
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run = output.resolve() / ("demo" if demo else "input") / run_id
    if run.resolve() != run:
        raise ValueError("输出目录重定向")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    run.mkdir(parents=True)
    report = dict(
        version=VERSION,
        run_id=run_id,
        case_id=cid,
        demo=demo,
        unit="mm",
        source=str(source) if source else "模拟柱",
        p07_report=str(p07_report) if p07_report else None,
        total=len(entries),
        accepted=len(accepted),
        rejected=len(rejected),
        issue_counts=dict(Counter(t["code"] for row in rejected for t in row["issues"])),
        rules=RULES,
    )
    for name, content in [
        ("canonical_elements", accepted),
        ("errors", rejected),
        ("validation", entries),
        ("schema", SCHEMA),
        ("input", doc),
    ]:
        dump(run / (name + ".json"), safe_view(content))
    if storeys is not None:
        dump(run / "storeys.json", storeys)
    report["sha256"] = {f.name: sha256(f.read_bytes()).hexdigest() for f in run.glob("*.json")}
    dump(run / "report.json", report)
    payload = dict(report=report, records=items, entries=entries, schema=SCHEMA, unit=meta.get("unit"))
    with (run / "index.html").open("x", encoding="utf8") as page:
        page.write(template.replace("/*DATA*/", embedded(safe_view(payload))))
    return run, report


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, help="单件 JSON、记录数组或汇总 parts.json")
    cli.add_argument("--p07-report", type=Path, help="可选，按 P07 批次核对楼层、图纸组合和视图")
    cli.add_argument("--case", help="联查 P07 的题号，汇总文件可用 case_id")
    cli.add_argument("--output", type=Path, default=Path("artifacts/p08"))
    cli.add_argument("--open", action="store_true", help="打开离线查看器")
    args = cli.parse_args(argv)
    try:
        run, report = process(args.input, args.output, args.p07_report, args.case)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        print(f"P08 失败 {type(exc).__name__} {exc}", file=sys.stderr)
        return 2
    print(
        "P08",
        "模拟" if report["demo"] else "输入",
        "共",
        report["total"],
        "通过",
        report["accepted"],
        "退回",
        report["rejected"],
        run / "index.html",
    )
    if args.open:
        webbrowser.open((run / "index.html").as_uri())
    return 1 if report["rejected"] and not report["demo"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
