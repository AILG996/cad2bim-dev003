"""P11 从墙柱平面、柱表和结构层高表提取实柱，交 P08–P10 独立重开。"""

import argparse
from datetime import datetime
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import re
import sys
import webbrowser

import ezdxf
import ifcopenshell

from cad2bim import p08, p09, p10 as reader
from cad2bim.geo.column_adapters import (
    parse_base_elevation_note,
    recognize_whole_building_columns,
    survey_whole_building,
)
from cad2bim.geo.column_sections import recognize, one, require, close
from cad2bim.geo.metric_columns import (
    recognize_exploded_dim_columns,
    recognize_focus_text_columns,
    recognize_pkpm_columns,
    survey_metric_column,
)
from cad2bim.geo.plan_columns import recognize_plan_columns, survey_plan_column
from cad2bim.geo.column_audit import survey, check_readback
from cad2bim.ifc_engine.readback import digest, compare
from cad2bim.p02 import load, dump, embedded


def sources(report, cid, sid, *, allow_base_xy_only=False, allow_roof_kind=False):
    """按上游报告追溯全部批次，不混用最新与先前成果。"""
    require(re.fullmatch(r"[\w-]+", cid) and re.fullmatch(r"(?:B[1-9]\d*|F[1-9]\d*|M[1-9]\d*)", sid), "题号或层号不合法")
    report = report.resolve()
    p = load(report)
    pack = p["pack_id"]
    key = pack + ":" + cid
    require(
        report.name == "report.json"
        and report.parent.parent.name == pack
        and report.parent.name == p["run_id"]
        and p["version"] == "P07.1"
        and p["unit"] == "mm"
        and key in p["complete_cases"],
        "非完整 P07 批次",
    )
    parent = report.parent / cid
    fr, lv = (load(parent / f) for f in ("frames.json", "elevations.json"))
    for doc in (fr, lv):
        require(
            doc["version"] == "P07.1"
            and doc["case_key"] == key
            and doc["run_id"] == p["run_id"]
            and doc["unit"] == "mm"
            and doc["p01_run"] == p["p01_run"],
            "定位、标高与题号不符",
        )
    roots = {}
    for n in ("04", "05", "06"):
        tag = "p" + n
        root = Path(p[tag + "_report"]).resolve().parent
        r = load(root / "report.json")
        require(
            root.name == r["run_id"] == fr[tag + "_run"] == lv[tag + "_run"]
            and r["version"] == "P" + n + ".1"
            and r["pack_id"] == pack
            and r["p01_run"] == p["p01_run"]
            and r["unit"] == "mm",
            "上游批次不一致 " + tag,
        )
        roots[tag] = root / cid / "structure"
    index = load(roots["p05"] / "views.json")
    grid = load(roots["p06"] / "grids.json")
    for doc in (index, grid):
        require(
            doc["case_key"] == key
            and doc["discipline"] == "structure"
            and doc["unit"] == "mm"
            and doc["p04_run"] == fr["p04_run"]
            and doc["coordinate_system"] == "WCS",
            "视图或轴网来源不一致",
        )
    require(
        grid["p05_run"] == fr["p05_run"]
        and Path(index["source"]).resolve() == roots["p04"] / "flat_geometry.json",
        "分图来源有误",
    )
    allowed_kinds = ("柱墙区段", "柱墙至屋面", "柱墙标高区段") if allow_roof_kind else ("柱墙区段",)
    primary_views = [
        s
        for s in index["views"]
        if sid in s["storey_ids"] and s["kind"] in allowed_kinds and not s["exclusion"]
    ]
    if len(primary_views) == 1:
        view = primary_views[0]
    elif allow_roof_kind and len(primary_views) > 1 and all(v["kind"] == "柱墙标高区段" for v in primary_views):
        # 多幅同名区段图并存时（如 004 首层图 5 与详图 22），优先选已配准交点最多者
        grid_by_vid = {gv["view_id"]: gv for gv in grid["views"]}
        pair_vids = {t["structure"] for t in fr["pairs"] if t["storey_id"] == sid and t["xy_status"] == "通过"}
        candidates_v = [v for v in primary_views if v["view_id"] in pair_vids] or primary_views
        candidates_v.sort(
            key=lambda v: (-len((grid_by_vid.get(v["view_id"]) or {}).get("intersections") or []), v["view_id"])
        )
        view = candidates_v[0]
    elif primary_views:
        view = one(primary_views, "墙柱区段")
    elif allow_roof_kind:
        # 回退通道：无独立墙柱图时按优先级选结构平面图（仅限 extended=True）
        plan_cands = [
            s
            for s in index["views"]
            if sid in s["storey_ids"] and s["kind"] == "结构平面" and not s["exclusion"]
        ]
        def _plan_prio(v):
            t = str(v.get("title") or "")
            if "结构平面图" in t:
                return 0
            if "空心板结构" in t:
                return 1
            if "梁配筋" in t:
                return 2
            return 3
        plan_cands.sort(key=lambda v: (_plan_prio(v), v["view_id"]))
        require(plan_cands, "墙柱区段或结构平面视图")
        view = plan_cands[0]
    else:
        view = one(primary_views, "墙柱区段")
    vid = view["view_id"]
    pair = one((t for t in fr["pairs"] if t["storey_id"] == sid and t["structure"] == vid), "对应 P07 图对")
    xy_ready = pair["xy_status"] == "通过" and (
        pair["ready_3d"]
        or (
            allow_base_xy_only
            and sid == "F1"
            and (
                view["title"].startswith("基顶~")
                or view["title"].startswith("基础顶~")
                or view["title"].startswith("基础~")
            )
        )
    )
    require(xy_ready, "该墙柱视图 P07 暂缓，禁止建模")
    g = one((s for s in grid["views"] if s["view_id"] == vid), "对应 P06 轴网")
    require(
        all(
            s["frame_id"] == view["frame_id"]
            and s["title"] == view["title"]
            and s["bbox_mm"] == view["bbox_mm"]
            for s in (g, fr["views"][vid])
        ),
        "图框、标题或视图不符",
    )
    base = report.parents[3] / "p01" / pack / p["p01_run"]
    manifest = load(base / "manifest.json")
    require(manifest["run_id"] == p["p01_run"] and manifest["pack_id"] == pack, "隔离来源不符")
    case = one((c for c in manifest["cases"] if c["case_key"] == key), "P01 题包")
    source = base / cid / "source"
    dxf = source / "input/structure.dxf"
    require(
        source.resolve() == Path(case["case_dir"]).resolve()
        and digest(dxf) == case["sha256"]["struct_dxf"]
        and digest(source / "instruction.md") == case["sha256"]["instruction_md"],
        "原始输入指纹变动",
    )
    spec = load(base / cid / "spec.json")
    require(spec["origin_axes"] == fr["origin"]["origin_axes"] and spec["unit"] == "mm", "题面基准不符")
    x, y, u, v = view["bbox_mm"]
    rows = [
        e
        for e in load(roots["p04"] / "flat_geometry.json")
        if x <= e["bbox_mm"][0] <= u and y <= e["bbox_mm"][1] <= v
    ]
    require(len({e["id"] for e in rows}) == len(rows), "图元编号重复")
    return rows, g, view, pair, lv, spec["origin_axes"], dxf


def pipeline(folder, records, expected, report, cid, root, *, allow_base_columns=False):
    source = folder / "parts_columns.json"
    table = folder / "expected.json"
    dump(source, dict(case_id=cid, unit="mm", elements=records))
    dump(table, dict(unit="mm", basis="P01 隔离结构 DXF 原始顶点、原图轴线和层高表复量", elements=expected))
    p8, r8 = p08.process(source, root / "p08", report, cid, allow_base_columns=allow_base_columns)
    require(r8["accepted"] == len(records) and not r8["rejected"], f"P08 退回，见 {p8}")
    p9 = p09.process(p8, root)
    # 在独立进程中读盘，预期只来自原图复量。
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:
        p10, status = worker.submit(reader.process, p9, root, table).result()
    require(status["ok"], f"P10 退回，见 {p10}")
    r10 = load(p10 / "report.json")
    require(
        Path(r10["model"]) == p9 / "model.ifc" and r10["ok"] and r10["count"] == len(records),
        "下游复核批次不符",
    )
    measured = load(p10 / "original.json")["elements"]
    links = load(p9 / "mapping.json")
    checks = []
    for e, ref in zip(records, expected, strict=True):
        obj = one((m for m in measured if m["element_id"] == e["element_id"]), "模型对象")
        link = one((m for m in links if m["global_id"] == obj["global_id"]), "来源映射")
        require(
            link["provenance"] == e["provenance"] and link["element_id"] == e["element_id"], "模型来源不符"
        )
        check = check_readback(ref, obj)
        checks.append(
            dict(
                **check,
                element_id=e["element_id"],
                global_id=obj["global_id"],
                min_mm=obj["min_mm"],
                max_mm=obj["max_mm"],
                volume_m3=obj["volume_m3"],
                step_id=obj["step_id"],
                source_profile_mm=ref["source_profile_mm"],
            )
        )
    dump(folder / "edge_checks.json", checks)
    paths = dict(p08=str(p8), p09=str(p9), p10=str(p10), ifc=str(p9 / "model.ifc"))
    return paths, checks


def snap_test(folder, paths, record):
    """仅在独立 IFC 错例中将柱中心移到轴交点，检测截面没变但位置错误的情况。"""
    src = Path(paths["ifc"])
    before = digest(src)
    model = ifcopenshell.open(str(src))
    obj = one(model.by_type("IfcColumn"), "单柱测试")
    p = obj.ObjectPlacement.RelativePlacement.Location
    x, y, z = p.Coordinates
    dx, dy = record["offset_mm"]
    require(max(abs(dx), abs(dy)) > 10, "需偏心超过 10 mm 的实柱")
    p.Coordinates = (x - dx, y - dy, z)
    copy = folder / "snapped.ifc"
    model.write(str(copy))
    ref = load(folder / "expected.json")
    mapping = load(Path(paths["p09"]) / "mapping.json")
    bad = compare(copy, ref, mapping)
    row = bad["elements"][0]
    require(
        not bad["ok"]
        and row["issues"]
        and close(row["delta_min_mm"], [-dx, -dy, 0])
        and close(row["delta_max_mm"], [-dx, -dy, 0])
        and close(row["delta_size_mm"], [0, 0, 0])
        and abs(row["delta_volume_m3"]) < 1e-12,
        "吸附错例未准确检出",
    )
    restored = compare(src, ref, mapping)
    require(restored["ok"] and before == digest(src), "原件复查失败")
    dump(folder / "snap_test.json", dict(fault=bad, restored=restored))
    return row["delta_min_mm"]


def _resolve_ids(report: Path, cid, sid) -> tuple[str, str]:
    """把「忘传就静默跑 001/F2」改成显式解析。

    规则（见 `cad2bim.io.runs.pick`）：传了就用（但必须在可用集合里）；
    没传且候选唯一才自动；候选多于一个直接报错列出可选值。
    """
    from cad2bim.io import runs

    meta = load(report)
    cid = runs.pick(cid, runs.case_ids_from_report_meta(meta), "题号 cid", "P07 report.json 的 complete_cases")
    elev = report.parent / cid / "elevations.json"
    require(elev.is_file(), f"缺少 P07 层高表 {elev}")
    sid = runs.pick(sid, runs.storey_ids_from_elevations(load(elev)), "层号 sid", "该题 P07 elevations.json 的 floors")
    return cid, sid


def process(report, cid=None, sid=None, root=Path("artifacts"), focus=None, *, extended=False):
    """识别某题某层的实柱。`cid`/`sid` 不传时按上述规则解析，绝不静默挑一题一层。"""
    root = root.resolve()
    report = report.resolve()
    cid, sid = _resolve_ids(report, cid, sid)
    rows, g, view, pair, levels, origin, dxf = sources(
        report, cid, sid, allow_base_xy_only=extended, allow_roof_kind=extended
    )
    if extended and view["kind"] == "柱墙至屋面":
        base_note = None
        if sid == "F1":
            p04_rep = Path(load(report)["p04_report"]).resolve().parent
            all_struct_rows = load(p04_rep / cid / "structure" / "flat_geometry.json")
            base_note = parse_base_elevation_note(all_struct_rows)
        cols, held = recognize_whole_building_columns(
            rows, g, view, pair, levels, origin, base_note=base_note
        )
    elif extended and view["kind"] == "柱墙标高区段":
        base_note = None
        if sid == "F1":
            p04_rep = Path(load(report)["p04_report"]).resolve().parent
            all_struct_rows = load(p04_rep / cid / "structure" / "flat_geometry.json")
            base_note = parse_base_elevation_note(all_struct_rows)
        if any(r.get("layer") == "Pkpm_S_Cl" for r in rows):
            cols, held = recognize_pkpm_columns(
                rows, g, view, pair, levels, origin, base_note=base_note
            )
        else:
            cols, held = recognize_exploded_dim_columns(
                rows, g, view, pair, levels, origin, base_note=base_note
            )
            existing_crosses = [
                tuple(a["label"] for a in c["provenance"]["axes"])
                for c in cols
                if isinstance(c["provenance"].get("axes"), list)
            ]
            extra_cols, extra_held = recognize_focus_text_columns(
                rows, g, view, pair, levels, origin, existing_crosses=existing_crosses, base_note=base_note
            )
            cols.extend(extra_cols)
            held.extend(extra_held)
    elif extended and view["kind"] == "结构平面":
        cols, held = recognize_plan_columns(rows, g, view, pair, levels, origin)
    else:
        cols, held = recognize(
            rows,
            g,
            view,
            pair,
            levels,
            origin,
            allow_aux_axes=extended,
            allow_top_dim_fallback=extended,
            allow_base_span=extended,
            allow_attic_upper=extended,
            wide_span_col=extended,
        )
    require(cols, "没有通过截面、柱表与轴边检查的候选")
    if focus:
        target = one((e for e in cols if e["provenance"]["profile_id"] == focus), "指定轮廓")
        cols.remove(target)
        cols.insert(0, target)
    doc = ezdxf.readfile(dxf)
    def _survey_one(e):
        ad = e["provenance"].get("adapter")
        if ad == "whole_building_column_plan":
            return survey_whole_building(doc, e)
        if ad == "framing_plan_column":
            return survey_plan_column(doc, e)
        if ad in ("pkpm_scaled_column_plan", "exploded_dim_column_plan", "focus_hoop_column_plan"):
            return survey_metric_column(doc, e)
        return survey(doc, e)

    refs = [_survey_one(e) for e in cols]
    for record, ref in zip(cols, refs, strict=True):
        require(
            close(ref["axis_point_mm"], record["axis_point_mm"])
            and close(ref["edge_distances_mm"], record["edge_distances_mm"]),
            "原图复量与 P06/P07 轴线或边距不符",
        )

    run = root / "p11" / cid / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    require(not run.is_relative_to(report.parent) and run.resolve() == run, "输出路径不允许")
    run.mkdir(parents=True)
    dump(run / "held.json", held)
    single, checks = pipeline(
        run, cols[:1], refs[:1], report, cid, root, allow_base_columns=(extended and sid == "F1")
    )
    if max(abs(cols[0]["offset_mm"][0]), abs(cols[0]["offset_mm"][1])) > 10.0:
        fault = snap_test(run, single, cols[0])
    else:
        fault = None
    batch = run / "batch"
    batch.mkdir()
    many, all_checks = pipeline(
        batch, cols, refs, report, cid, root, allow_base_columns=(extended and sid == "F1")
    )
    summary = dict(
        version="P11.1",
        run_id=run.name,
        case_id=cid,
        storey_id=sid,
        sheet=view["sheet_number"],
        title=view["title"],
        view_id=view["view_id"],
        pair_id=pair["pair_id"],
        unit="mm",
        p07_report=str(report),
        dxf=str(dxf),
        sha256=digest(dxf),
        selected=cols[0]["element_id"],
        single=single,
        batch=many,
        candidates=len(cols) + len(held),
        accepted=len(cols),
        held=len(held),
        snap_delta_mm=fault,
        max_error_mm=max(c["max_error_mm"] for c in checks + all_checks),
        ok=True,
    )
    from cad2bim.p11_review import prepare

    data = prepare(run, summary, rows, g, pair["struct_to_global"], cols, held, checks[0], all_checks)
    page = Path(__file__).with_suffix(".html").read_text("utf8")
    (run / "index.html").write_text(page.replace("/*DATA*/", embedded(data)), "utf8")
    dump(run / "report.json", summary)
    return run, summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, help="P07 report.json，默认最近的公开样题批次")
    cli.add_argument("--case", default=None, help="题号；该批次仅一题时可省略，多题必须显式指定")
    cli.add_argument("--storey", default=None, help="层号；该题仅一层时可省略，多层必须显式指定")
    cli.add_argument("--profile", help="指定柱轮廓的完整块路径与句柄")
    cli.add_argument("--root", type=Path, default=Path("artifacts"))
    cli.add_argument("--open", action="store_true")
    args = cli.parse_args()
    try:
        report = args.report
        if report is None:
            choices = sorted(
                d
                for d in Path("artifacts/p07/sample").iterdir()
                if re.fullmatch(r"\d{8}-\d{6}-\d{6}", d.name)
            )
            require(choices, "请先完成 P07")
            report = choices[-1] / "report.json"
        run, r = process(report, args.case, args.storey, args.root, args.profile)
    except (
        ValueError,
        RuntimeError,
        OSError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        ezdxf.DXFError,
    ) as exc:
        print("P11 暂缓", exc, file=sys.stderr)
        return 2
    print(
        "P11",
        r["selected"],
        "通过",
        r["accepted"],
        "暂缓",
        r["held"],
        "最大偏差 mm",
        r["max_error_mm"],
        run / "index.html",
    )
    if args.open:
        webbrowser.open((run / "index.html").as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
