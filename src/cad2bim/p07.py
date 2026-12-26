"""P07 图纸对齐与楼层标高工具。逐对核对平面，按楼层独立追溯两类高度。"""

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
import re
import sys
import webbrowser

import numpy as np
from ezdxf.lldxf.encoding import decode_mif_to_unicode

from cad2bim import p03, p06
from cad2bim.geo.levels import ARCH, STRUCT, extract, resolve
from cad2bim.geo.registration import (
    LIMIT,
    RULES,
    apply,
    demonstration,
    match_renumbered_grid,
    origin_frame,
    points,
    register_robust,
)
from cad2bim.p02 import DRAWINGS, dump, embedded, load
from cad2bim.views.catalog import flat_records


def latest_sample():
    folders = sorted(
        d for d in Path("artifacts/p06/sample").iterdir() if re.fullmatch(r"\d{8}-\d{6}-\d{6}", d.name)
    )
    if not folders:
        raise ValueError("请先运行 P06")
    return folders[-1] / "report.json"


def inputs(path, case_ids):
    report = load(path)
    if (
        path.name != "report.json"
        or report["version"] != "P06.1"
        or report["run_id"] != path.parent.name
        or report["pack_id"] != path.parent.parent.name
        or report["unit"] != "mm"
        or report["coordinate_system"] != "WCS"
    ):
        raise ValueError("P06 版本、批次或坐标系不符")
    p5 = Path(report["p05_report"]).resolve()
    prev, p4, p1, cases, chain = p06.inputs(p5, None)
    if any(report[k] != prev[k] for k in ("pack_id", "p04_report", "p01_run")):
        raise ValueError("P06 与上游批次不符")
    keys = report["complete_cases"]
    cases = [c for c in cases if c["case_key"] in keys]
    if (
        not cases
        or len(cases) != len(keys)
        or len(set(keys)) != len(keys)
        or len(report["cases"]) != len(keys)
        or {(r["case_id"], r["case_key"]) for r in report["cases"]}
        != {(c["case_id"], c["case_key"]) for c in cases}
        or any(e["case_key"] in keys for e in report["errors"])
    ):
        raise ValueError("P06 完整题目不一致")
    if case_ids:
        if set(case_ids) - {c["case_id"] for c in cases}:
            raise ValueError("指定题号未通过 P06")
        cases = [c for c in cases if c["case_id"] in case_ids]
    return report, p4, p1, cases, (p5.parent, *chain)


def drawing(source, item):
    texts = []
    paths = []
    for r in flat_records(source, item):
        if r.get("invisible"):
            continue
        if r["type"] in ("TEXT", "MTEXT", "ATTRIB"):
            s = re.sub(r"\s+", "", decode_mif_to_unicode(r["text"])).replace("%%p", "±").replace("%%P", "±")
            x, y = r["anchor_mm"][:2]
            texts.append(dict(id=r["id"], layer=r["layer"], x=x, y=y, text=s))
        elif r["type"] in ("LINE", "LWPOLYLINE", "POLYLINE"):
            for line in r["paths_mm"]:
                if len(line) >= 2:
                    paths.append([round(v, 2) for p in line for v in p[:2]])
    return texts, paths


def read_inputs(case, p6, chain, p4_report, summary):
    p5, p4, _, _, p1 = chain
    cid, key = case["case_id"], case["case_key"]
    index = p06.checked(p5 / cid / "view_index.json")
    grid = p06.checked(p6 / cid / "grids.json")
    views = {v["view_id"]: v for v in grid["views"]}
    if (
        any(
            d["case_key"] != key or d["unit"] != "mm" or d["coordinate_system"] != "WCS"
            for d in [grid, index]
        )
        or grid["p05_run"] != p5.name
        or index["p04_run"] != p4.name
        or index["p01_run"] != p1.name
        or len(views) != len(grid["views"])
        or len(views) != summary["views"]
        or sum(len(v["intersections"]) for v in views.values()) != summary["usable"]
        or sum(bool(v["hold_reason"]) for v in views.values()) != summary["held"]
    ):
        raise ValueError("P06 交点目录与批次不符")
    docs: dict = {}
    texts, paths = {}, {}
    for name in DRAWINGS:
        source, allowed = p06.views_for(p5, p4, index, case, name)
        docs[name] = p06.checked(p5 / cid / name / "views.json")
        full = p06.checked(p6 / cid / name / "grids.json")
        if (
            full["case_key"] != key
            or full["discipline"] != name
            or full["p05_run"] != p5.name
            or full["p04_run"] != p4.name
            or full["unit"] != "mm"
            or full["coordinate_system"] != "WCS"
            or len(allowed) != len(full["views"])
            or {v["view_id"] for v in allowed} != {k for k, v in views.items() if v["discipline"] == name}
        ):
            raise ValueError("P06 视图来源不符")
        for v, original in zip(allowed, full["views"]):
            g = views[v["view_id"]]
            for k in ("view_id", "title", "frame_id", "discipline", "sheet_number", "bbox_mm", "storey_ids"):
                if v[k] != g[k] or g[k] != original[k]:
                    raise ValueError("P05 与 P06 视图不符")
            if g["hold_reason"] != original["hold_reason"] or g["intersections"] != (
                [] if g["hold_reason"] else original["intersections"]
            ):
                raise ValueError("P06 暂缓状态或交点与原识别结果不一致")
            points(g)
        item = next(d for d in p4_report["drawings"] if d["case_key"] == key and d["discipline"] == name)
        texts[name], paths[name] = drawing(source, item)
    return index, views, docs, texts, paths


def reference(views, spec):
    arch = [v for v in views.values() if v["discipline"] == "architecture"]
    ref = next((v for v in arch if "F1" in v["storey_ids"] and not v["hold_reason"]), None)
    if ref is None:
        return dict(status="暂缓", notes=["无可用的首层建筑图"], matrix=None, view_id=None), {}
    origin = origin_frame(ref, spec)
    links = {v["view_id"]: register_robust(v, ref) for v in arch if v != ref}
    if origin["status"] == "待核方向":
        # 首层缺指定 Y 轴时，用已独立复核的其他建筑层核方向与题面轴距，绝不补造首层交点。
        m, n = origin["positive_y"]
        spacing = next(
            (a["distance_mm"] for a in spec["axis_spacings_mm"] if [a["from_axis"], a["to_axis"]] == [m, n]),
            None,
        )
        checks = []
        for vid, link in links.items():
            if link["status"] != "通过" or spacing is None:
                continue
            coords = points(views[vid])
            to_global = np.asarray(origin["matrix"]) @ link["matrix"]
            for i, j in coords:
                if j != m or (i, n) not in coords:
                    continue
                a, b = [apply(to_global, coords[i, z]) for z in (m, n)]
                checks.append(
                    dict(
                        view_id=vid,
                        labels=[[i, m], [i, n]],
                        dx_mm=b[0] - a[0],
                        dy_mm=b[1] - a[1],
                        expected_mm=spacing,
                    )
                )
        origin["y_cross_checks"] = checks
        if checks and all(abs(t["dx_mm"]) <= LIMIT and abs(t["dy_mm"] - spacing) <= LIMIT for t in checks):
            origin["status"] = "通过"
            origin["notes"] = ["首层缺指定正 Y 交点，已用其他通过复核的建筑层验证方向和轴距"]
    return origin, links


def transforms(index, views, spec, heights):
    origin, links = reference(views, spec)
    frames: dict = dict(origin=origin, architecture_links={}, pairs=[], floors=[])
    qc: dict = dict(architecture_links=links, pairs=[])
    for vid, link in links.items():
        frames["architecture_links"][vid] = {
            k: link[k] for k in ("source", "target", "matrix", "inverse", "status", "reasons")
        }
    for f, h in zip(index["floors"], heights["floors"], strict=True):
        sid = f["storey_id"]
        records = []
        for idx, p in enumerate(f["pairs"], 1):
            a, s = views[p["architecture"]], views[p["structure"]]
            if (
                sid != p["storey_id"]
                or sid != h["storey_id"]
                or any(
                    v["discipline"] != n or sid not in v["storey_ids"] or v["view_id"] not in f[n]
                    for v, n in [(a, "architecture"), (s, "structure")]
                )
            ):
                raise ValueError("同层双图与楼层目录不符")
            result = register_robust(s, a)
            if result["status"] != "通过" and "同名轴距与题面不符" in str(s.get("hold_reason") or ""):
                remapped = match_renumbered_grid(s, a)
                if remapped is not None:
                    result = remapped
            pid = f"{sid}-{idx:02d}"
            qc["pairs"].append(dict(pair_id=pid, storey_id=sid, **result))
            link = links.get(a["view_id"])
            reasons = list(result["reasons"])
            if origin["status"] != "通过":
                reasons.extend(origin["notes"])
            if link and link["status"] != "通过":
                reasons.append("建筑图对首层暂缓 · " + "、".join(link["reasons"]))
            usable = not reasons
            frame = dict(
                pair_id=pid,
                storey_id=sid,
                architecture=a["view_id"],
                structure=s["view_id"],
                basis=p["reason"],
                matrix=result["matrix"],
                inverse=result["inverse"],
                angle_deg=result["angle_deg"],
                local_status=result["status"],
                xy_status="通过" if usable else "暂缓",
                reasons=reasons,
                arch_to_global=None,
                struct_to_global=None,
                global_to_arch=None,
                global_to_struct=None,
                ready_3d=usable and not h["issues"],
                **({"outlier_axes": result["outlier_axes"]} if result.get("outlier_axes") else {}),
                **({"axis_remap": result["axis_remap"]} if result.get("axis_remap") else {}),
                **({"warnings": result["warnings"]} if result.get("warnings") else {}),
            )
            if usable:
                world = np.array(origin["matrix"]) @ (np.array(link["matrix"]) if link else np.eye(3))
                structural = world @ result["matrix"]
                frame.update(
                    arch_to_global=world.tolist(),
                    struct_to_global=structural.tolist(),
                    global_to_arch=np.linalg.inv(world).tolist(),
                    global_to_struct=np.linalg.inv(structural).tolist(),
                )
            records.append(frame)
            frames["pairs"].append(frame)
        selected = next((r["pair_id"] for r in records if r["xy_status"] == "通过"), None)
        reason = (
            "按 P05 顺序取首个通过全部平面检查的组合"
            if selected
            else ("全部组合暂缓" if records else "P05 缺同层配对")
        )
        frames["floors"].append(
            dict(storey_id=sid, selected=selected, reason=reason, ready_3d=bool(selected and not h["issues"]))
        )
    return frames, qc


def run_case(run, case, path, p6_report, p4_report, p1, chain):
    cid, key = case["case_id"], case["case_key"]
    info = next(v for v in p6_report["cases"] if v["case_key"] == key)
    spec = p03.verified_spec(p1, case)
    index, views, docs, texts, paths = read_inputs(case, path.parent, chain, p4_report, info)
    levels = extract(spec, index, docs, texts)
    frames, qc = transforms(index, views, spec, levels)
    folder = run / cid
    folder.mkdir()
    meta = dict(
        version="P07.1",
        unit="mm",
        case_key=key,
        p06_run=path.parent.name,
        p05_run=chain[0].name,
        p04_run=chain[1].name,
        p01_run=p1.name,
        run_id=run.name,
    )
    simple = {k: {t: x for t, x in v.items() if t != "intersections"} for k, v in views.items()}
    frames.update(**meta, coordinate_system="WCS → 首层建筑题面 XY", views=simple)
    qc.update(**meta, rules=RULES, coordinate_system="同层建筑 WCS")
    levels.update(**meta, datum_mm=spec["datum_mm"])
    for name, doc in (("frames", frames), ("align_qc", qc), ("elevations", levels)):
        dump(folder / (name + ".json"), doc)
    with (folder / "drawing.js").open("x", encoding="utf8") as stream:
        stream.write(
            "receive(" + embedded(dict(cid=cid, frames=frames, qc=qc, levels=levels, paths=paths)) + ");"
        )
    summary = dict(
        case_id=cid,
        case_key=key,
        pairs=len(frames["pairs"]),
        xy=sum(r["xy_status"] == "通过" for r in frames["pairs"]),
        floors=len(frames["floors"]),
        aligned=sum(bool(f["selected"]) for f in frames["floors"]),
        ready=sum(f["ready_3d"] for f in frames["floors"]),
        levels=sum(not f["issues"] for f in levels["floors"]),
        status_counts=dict(Counter(r["xy_status"] for r in frames["pairs"])),
    )
    print(
        cid,
        "平面通过",
        summary["xy"],
        "/",
        summary["pairs"],
        "可定位楼层",
        summary["aligned"],
        "双标高齐全",
        summary["levels"],
        "两项均齐",
        summary["ready"],
        flush=True,
    )
    return summary


def demo():
    evidence = [dict(storey_id="F2", field=ARCH, mm=3900), dict(storey_id="F2", field=STRUCT, mm=3800)]
    return dict(
        align=demonstration(),
        levels={
            mode: resolve(["F2"], rows)[0]
            for mode, rows in [
                ("原始双值", evidence),
                ("删除结构值", evidence[:1]),
                ("结构值冲突", evidence + [dict(evidence[1], mm=3850)]),
            ]
        },
    )


def process(path, output, case_ids=None):
    path, output = path.resolve(), output.resolve()
    prev, p4, p1, cases, chain = inputs(path, case_ids)
    if any(output.is_relative_to(d) for d in (*chain, path.parent)):
        raise ValueError("输出不能写入上游批次")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run = output / prev["pack_id"] / stamp
    if run.resolve() != run:
        raise ValueError("输出目录重定向")
    run.mkdir(parents=True)
    report: dict = dict(
        version="P07.1",
        run_id=stamp,
        pack_id=prev["pack_id"],
        p06_report=str(path),
        p05_report=prev["p05_report"],
        p04_report=prev["p04_report"],
        p01_run=p1.name,
        unit="mm",
        rules=RULES,
        cases=[],
        errors=[],
        complete_cases=[],
    )
    for case in cases:
        try:
            summary = run_case(run, case, path, prev, p4, p1, chain)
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
    cli.add_argument("--report", type=Path, help="P06 的 report.json，默认最新公开批次")
    cli.add_argument("--cases", nargs="+", help="指定完整题号")
    cli.add_argument("--output", type=Path, default=Path("artifacts/p07"))
    cli.add_argument("--open", action="store_true", help="生成后打开查看器")
    args = cli.parse_args(argv)
    try:
        run, result = process(args.report or latest_sample(), args.output, args.cases)
        build_viewer(run, result)
    except p03.FAILURES as exc:
        print(f"P07 失败 {type(exc).__name__} {exc}", file=sys.stderr)
        return 2
    print("P07 完整题数", len(result["complete_cases"]), "拦截", len(result["errors"]), run / "index.html")
    if args.open:
        webbrowser.open((run / "index.html").as_uri())
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
