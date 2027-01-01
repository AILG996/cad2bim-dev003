"""P12 真实梁板、结构降板及独立手算验收，复用 P08–P10。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
import sys
import webbrowser

import ezdxf
from shapely import Polygon, box

from cad2bim import p08, p09, p10
from cad2bim.geo.column_sections import require, one
from cad2bim.geo.storey_helpers import storey_cn_name
from cad2bim.views.catalog import floor_ids
from cad2bim.geo.framing import drawing_roles, beams, slabs, part, beam_polygon, span_section, cut_holes
from cad2bim.geo.framing_adapters import normalize_framing_roles
from cad2bim.geo.framing_sources import DrawingSet, choose_drop, bathrooms
from cad2bim.geo.framing_audit import raw_expectations, verify_slice, reference
from cad2bim.p02 import load, dump, embedded

PLAN = Path("artifacts/decisions/sample/development/20261220-175428-505434/plan.json")


def pipeline(folder, items, refs, root, worker, report=None, cid=None, *, sliver_tol_mm=0.0):
    folder.mkdir(parents=True)
    require(items and len(items) == len(refs), "无可交付构件或缺少预期")
    shapes = [Polygon(e["profile_mm"], e["holes_mm"]) for e in items]
    for i, a in enumerate(shapes):
        for j, b in enumerate(shapes[:i]):
            inter = a.intersection(b)
            if inter.area >= 0.01:
                depth = (2.0 * inter.area / inter.length) if inter.length > 0 else inter.area
                if sliver_tol_mm <= 0.0 or depth > sliver_tol_mm:
                    raise ValueError(f"同层梁板轮廓重叠 ({inter.area:.2f} mm², 贯入 {depth:.4f} mm)")
    doc = dict(unit="mm", elements=items)
    if cid:
        doc["case_id"] = cid
    else:
        doc["storeys"] = [dict(storey_id="T1", storey_name="独立模拟层", elevation_mm=0)]
    source = folder / "parts.json"
    dump(source, doc)
    for key in ("beam", "slab"):
        group = [e for e in items if e["category"] == key]
        if group:
            dump(folder / f"parts_{key}s.json", dict(doc, elements=group))
    table = folder / "expected.json"
    dump(table, dict(unit="mm", basis="原始图纸复量" if cid else "手算", elements=refs))
    p8, r8 = p08.process(source, root / "p08", report, cid)
    require(not r8["rejected"] and r8["accepted"] == len(items), f"P08 退回 {p8}")
    p9 = p09.process(p8, root)
    run, status = worker.submit(p10.process, p9, root, table).result()
    require(status["ok"] and status["count"] == len(items), f"P10 退回 {run}")
    actual = load(run / "original.json")["elements"]
    links = load(p9 / "mapping.json")
    checks = []
    for e, ref in zip(items, refs, strict=True):
        obj = one((a for a in actual if a["element_id"] == e["element_id"]), "回读编号")
        link = one((m for m in links if m["global_id"] == obj["global_id"]), "导出映射")
        require(
            link["element_id"] == e["element_id"] and link["provenance"] == e["provenance"], "来源链不一致"
        )
        checks.append(verify_slice(e, ref, obj, max_shift_mm=(sliver_tol_mm if sliver_tol_mm > 0 else None)))
    dump(folder / "sections.json", checks)
    return dict(
        p08=str(p8),
        p09=str(p9),
        p10=str(run),
        ifc=str(p9 / "model.ifc"),
        count=len(items),
        beams=sum(e["category"] == "beam" for e in items),
        slabs=sum(e["category"] == "slab" for e in items),
        max_delta_mm2=max(c["delta_mm2"] for c in checks),
        volume_m3=sum(c["volume_m3"] for c in checks),
    )


def demo(edit) -> tuple[list, list]:
    ctx = dict(sid="T1", view="测试跨", sheet="模拟", file="demo.json")
    items = []
    refs = []
    for i in range(2):
        local = [dict(text="250x650")] if edit and i == 0 else []
        w, h = span_section((250, 500), local)
        a, b = 4000 * i, 4000 * (i + 1)
        beam = part(
            "TEST-B" + str(i + 1),
            "beam",
            beam_polygon((a, 4500), (b, 4500), w),
            3000,
            h,
            ctx,
            "B" + str(i + 1),
            name="模拟两跨梁",
            ordinal=i + 1,
            count=2,
            global_text="250x500",
            local_id="局部" if local else None,
        )
        beam.update(width_mm=w, length_mm=b - a)
        items.append(beam)
        depth = 650 if edit and not i else 500
        refs.append(
            reference(
                beam, [[a, 4375], [b, 4375], [b, 4625], [a, 4625]], 3000, depth, 0.65 if depth == 650 else 0.5
            )
        )
    slant = part(
        "TEST-D", "beam", beam_polygon((5000, 0), (8000, 4000), 200), 3000, 400, ctx, "D", name="平面斜梁"
    )
    slant.update(width_mm=200, length_mm=5000)
    items.append(slant)
    refs.append(reference(slant, [[4920, 60], [7920, 4060], [8080, 3940], [5080, -60]], 3000, 400, 0.4))
    hole = box(1500, 1000, 2500, 2000)
    plate = part(
        "TEST-S", "slab", cut_holes(box(0, 0, 4000, 3000), [hole, hole]), 3000, 120, ctx, "S", removed_mm2=1e6
    )
    items.append(plate)
    ref = reference(plate, [[0, 0], [4000, 0], [4000, 3000], [0, 3000]], 3000, 120, 1.32)
    ref["holes_mm"] = [[[1500, 1000], [2500, 1000], [2500, 2000], [1500, 2000]]]
    refs.append(ref)
    return items, refs


def sample_frame(p11, report):
    saved = load(p11 / "report.json")
    require(saved["version"] == "P11.1" and saved["ok"] and saved["run_id"] == p11.name, "P11 批次无效")
    ds = DrawingSet(report, saved["case_id"], saved["storey_id"])
    require(ds.hashes["struct_dxf"] == saved["sha256"], "P11 结构图不一致")
    cols = load(p11 / "batch/parts_columns.json")["elements"]
    checks = load(p11 / "batch/edge_checks.json")
    require(
        cols == load(Path(saved["batch"]["p08"]) / "canonical_elements.json")
        and len(cols) == len(checks) == saved["accepted"]
        and all(
            e["element_id"] == t["element_id"] and t["max_error_mm"] <= 0.01 for e, t in zip(cols, checks)
        ),
        "P11 未放行的柱不得作支座",
    )
    sr, sc = ds.view("结构平面布置图")
    br, bc = ds.view("梁配筋图")
    sr, br = drawing_roles(sr, cols), drawing_roles(br, cols)
    for context in (sc, bc):
        context["z_source"] = one(
            (
                t["source"]
                for t in ds.floor["sources"]["struct_top_z_mm"]
                if t["source"]["sheet_number"] == context["sheet"] and t["mm"] == context["top"]
            ),
            "结构层标高",
        )
    s, skip, zones = slabs(sr, sc)
    b, held = beams(br, cols, bc, zones)
    require(s and b, "缺少已定位梁或板")
    height_note = one((e for e in br if "楼面梁顶标高Hs" in e.get("text", "")), "梁顶规则")
    default_note = one((e for e in sr if "板面标高均为结构基准楼面标高" in e.get("text", "")), "板顶规则")
    for e in b + s:
        e["provenance"]["level_note"] = (height_note if e["category"] == "beam" else default_note)["id"]
    doc = ezdxf.readfile(ds.dxf)
    refs = raw_expectations(doc, b, bc) + raw_expectations(doc, s, sc)
    evidence = dict(
        columns=[dict(id=e["element_id"], ring=e["profile_mm"]) for e in cols],
        faces=[dict(id=r["id"], ring=r["paths"][0]) for r in br if r["role"] == "COLU"],
        reinforcement=[
            dict(id=e["id"], text=e["text"])
            for e in br
            if e["type"] == "TEXT"
            and "@" in e.get("text", "")
            and len(e["text"]) < 30
            and e["text"].startswith("%%")
        ],
        held=held,
        voids=skip,
        sheets=[bc, sc],
        beam_note=height_note["text"],
        slab_note=default_note["text"],
    )
    return b + s, refs, evidence, ds.cid


def sample_frame_storey(
    report,
    cid,
    sid,
    support_p11,
    *,
    sheet_slab=None,
    sheet_beam=None,
    slab_view_id=None,
    beam_view_id=None,
    use_grid_alignment=False,
    support_drop_hatch=False,
    allow_wkl=False,
    allow_width_change=False,
    prefer_matching_column_block=False,
    allow_adjacent_special_slab=False,
    allow_secondary_l=False,
    allow_missing_level_note=False,
    default_slab_parser=None,
    use_extended_roles=False,
):
    """按显式支座 P11 批次与指定结构图框提取任意已具备标高楼层的梁板（如 F2、F3、ATTIC）。"""
    support_p11 = Path(support_p11).resolve()
    saved = load(support_p11 / "report.json")
    require(saved["version"] == "P11.1" and saved["ok"] and saved["run_id"] == support_p11.name, "支座 P11 批次无效")
    ds = DrawingSet(report, cid, sid)
    require(ds.hashes["struct_dxf"] == saved["sha256"], "支座 P11 结构图不一致")
    cols = load(support_p11 / "batch/parts_columns.json")["elements"]
    checks = load(support_p11 / "batch/edge_checks.json")
    require(
        cols == load(Path(saved["batch"]["p08"]) / "canonical_elements.json")
        and len(cols) == len(checks) == saved["accepted"]
        and all(
            e["element_id"] == t["element_id"] and t["max_error_mm"] <= 0.01 for e, t in zip(cols, checks)
        ),
        "支座 P11 未放行的柱不得作支座",
    )
    if slab_view_id and beam_view_id:
        sr, sc = ds.view_by_id(slab_view_id)
        br, bc = ds.view_by_id(beam_view_id)
    elif use_grid_alignment:
        require(sheet_slab and sheet_beam, "辅助对齐需显式指定板图与梁图号")
        sr, sc = ds.view_by_sheet(sheet_slab)
        br, bc = ds.view_by_sheet(sheet_beam)
    else:
        cn_name = storey_cn_name(sid)
        sr, sc = ds.view(f"{cn_name}结构平面布置图")
        br, bc = ds.view(f"{cn_name}梁配筋图")
    if use_extended_roles:
        sr = normalize_framing_roles(sr, cols)
        br = normalize_framing_roles(br, cols)
        if not (any(r.get("role") == "BEAM" for r in sr) and any(r.get("role") == "COLU" for r in sr)):
            sr = drawing_roles(sr, cols, prefer_matching_column_block=prefer_matching_column_block)
            sr = normalize_framing_roles(sr, cols)
        if not (any(r.get("role") == "BEAM" for r in br) and any(r.get("role") == "COLU" for r in br)):
            br = drawing_roles(br, cols, prefer_matching_column_block=prefer_matching_column_block)
            br = normalize_framing_roles(br, cols)
    else:
        sr = drawing_roles(sr, cols, prefer_matching_column_block=prefer_matching_column_block)
        br = drawing_roles(br, cols, prefer_matching_column_block=prefer_matching_column_block)
    for context in (sc, bc):
        matching_z = [
            t["source"]
            for t in ds.floor["sources"]["struct_top_z_mm"]
            if t["source"].get("sheet_number") == context["sheet"] and t["mm"] == context["top"]
        ]
        if matching_z:
            context["z_source"] = matching_z[0]
        elif allow_missing_level_note:
            context["z_source"] = dict(kind="elevations_json", storey_id=sid, mm=context["top"])
        else:
            context["z_source"] = one(matching_z, "结构层标高 " + context["sheet"])
    s, skip, zones = slabs(
        sr,
        sc,
        support_drop_hatch=support_drop_hatch,
        snap_tol=1e-6,
        default_slab_parser=default_slab_parser,
    )
    b, held = beams(
        br,
        cols,
        bc,
        zones,
        allow_wkl=allow_wkl,
        allow_width_change=allow_width_change,
        allow_adjacent_special_slab=allow_adjacent_special_slab,
        allow_secondary_l=allow_secondary_l,
    )
    height_hits = [e for e in br if "楼面梁顶标高Hs" in e.get("text", "")]
    default_hits = [e for e in sr if "板面标高均为结构基准楼面标高" in e.get("text", "")]
    if allow_missing_level_note:
        height_note = height_hits[0] if len(height_hits) == 1 else None
        default_note = default_hits[0] if len(default_hits) == 1 else None
    else:
        height_note = one(height_hits, "梁顶规则")
        default_note = one(default_hits, "板顶规则")
    for e in b + s:
        chosen = height_note if e["category"] == "beam" else default_note
        e["provenance"]["level_note"] = chosen["id"] if chosen is not None else None
        if chosen is None:
            e.setdefault("warnings", []).append("未检索到显式梁/板顶规则附注，按 elevations.json 已核 struct_top_z_mm 暂列")
    doc = ezdxf.readfile(ds.dxf)
    refs = raw_expectations(doc, b, bc) + raw_expectations(doc, s, sc)
    evidence = dict(
        storey_id=sid,
        support_p11=str(support_p11),
        support_storey=saved["storey_id"],
        support_count=len(cols),
        use_grid_alignment=use_grid_alignment,
        columns=[dict(id=e["element_id"], ring=e["profile_mm"]) for e in cols],
        held=held,
        voids=skip,
        sheets=[bc, sc],
        beam_note=height_note["text"] if height_note is not None else None,
        slab_note=default_note["text"] if default_note is not None else None,
    )
    return b + s, refs, evidence, ds.cid


def sample_drop(report, plan):
    matches = []
    for key in load(report)["complete_cases"]:
        case_id = key.split(":")[-1]
        for rule in load(report.parent / case_id / "elevations.json")["local_options"]:
            if rule["method"] == "结构图降板" and "卫生间" in rule["scope"]:
                matches.append((case_id, one(floor_ids(rule["scope"].split("卫生间")[0]), "题面楼层")))
    cid, sid = one(matches, "题面卫生间降板")
    ds = DrawingSet(report, cid, sid)
    choice = choose_drop(ds, plan)
    sr, ctx = ds.view("空心板结构施工图")
    arch, ac = ds.view("空心板结构施工图", "architecture")
    ctx["z_source"] = one(
        (c["source"] for c in ds.lv["local_options"] if c["scope"] == choice["object"]), "题面降板"
    )
    items = bathrooms(sr, arch, ctx, choice)
    refs = raw_expectations(ezdxf.readfile(ds.dxf), items, ctx, choice["option"])
    return items, refs, dict(choice=choice, structure=ctx, architecture=ac), ds.cid


def process(p11, plan=None, root=Path("artifacts")):
    p11 = p11.resolve()
    root = root.resolve()
    report = Path(load(p11 / "report.json")["p07_report"])
    plan_path = Path(plan).resolve() if plan is not None else (PLAN.resolve() if PLAN.is_file() else None)
    run = root / "p12" / "sample" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    protected = [p11, report.parent] + ([plan_path.parent] if plan_path is not None else [])
    require(
        run.resolve() == run
        and not any(run.is_relative_to(p) for p in protected),
        "输出与上游冲突",
    )
    frame, refs, diag, cid = sample_frame(p11, report)
    drop_result = sample_drop(report, plan_path) if plan_path is not None else None
    run.mkdir(parents=True)
    dump(run / "framing.json", diag)
    if drop_result is not None:
        drop, water_refs, water_info, wcid = drop_result
        dump(run / "decision.json", water_info)
    else:
        dump(run / "decision.json", dict(status="skipped_no_plan"))
    groups = {}
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:
        groups["frame"] = pipeline(run / "frame", frame, refs, root, worker, report, cid)
        if drop_result is not None:
            groups["drop"] = pipeline(run / "drop", drop, water_refs, root, worker, report, wcid)
        groups["before"] = pipeline(run / "before", *demo(False), root, worker)
        groups["demo"] = pipeline(run / "demo", *demo(True), root, worker)
        slope = p09.slope_demo(run)
        path = run / "slope_expected.json"
        dump(
            path,
            dict(
                unit="mm",
                elements=[
                    dict(
                        element_id="B-SLOPE",
                        ifc_class="IfcBeam",
                        storey_id="F1",
                        min_mm=[-40, -100, -30],
                        max_mm=[3040, 100, 4030],
                        volume_m3=0.1,
                    )
                ],
            ),
        )
        ramp, status = worker.submit(p10.process, None, root, path, run / "slope.ifc").result()
        require(status["ok"], "空间斜梁回读失败")
    before, after = (load(run / k / "sections.json") for k in ("before", "demo"))
    for a, b in zip(before[1:], after[1:]):
        require(
            all(a[k] == b[k] for k in ("section_mm", "bottom_mm", "top_mm", "volume_m3")),
            "局部改动波及相邻构件",
        )
    require(
        before[0]["bottom_mm"] == 2500
        and after[0]["bottom_mm"] == 2350
        and after[-1]["holes"] == 1
        and abs(after[-1]["volume_m3"] - 1.32) < 1e-12,
        "手算试验不一致",
    )
    summary = dict(
        version="P12.1",
        run_id=run.name,
        p11=str(p11),
        p07=str(report),
        plan=(str(plan_path) if plan_path is not None else None),
        unit="mm",
        groups=groups,
        slope_p10=str(ramp),
        slope_centres_mm=slope["centres_mm"],
        ok=True,
    )
    dump(run / "checks.json", summary)
    render(run, summary)
    dump(run / "report.json", summary)
    return run, summary


def render(run, summary):
    data = dict(
        report=summary,
        framing=load(run / "framing.json"),
        decision=load(run / "decision.json"),
        slope=(Path(summary["slope_p10"]) / "index.html").as_uri(),
    )
    for label, group in summary["groups"].items():
        data[label] = dict(
            items=load(run / label / "parts.json")["elements"],
            checks=load(run / label / "sections.json"),
            links={key: (Path(group[key]) / "index.html").as_uri() for key in ("p08", "p09", "p10")},
            ifc=Path(group["ifc"]).as_uri(),
        )
    page = Path(__file__).with_suffix(".html").read_text("utf8")
    (run / "index.html").write_text(page.replace("/*DATA*/", embedded(data)), "utf8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--p11", type=Path, help="P11 批次目录，默认最近成功批次")
    cli.add_argument("--plan", type=Path, default=PLAN, help="五层卫生间结构方案开发计划")
    cli.add_argument("--root", type=Path, default=Path("artifacts"))
    cli.add_argument("--open", action="store_true")
    args = cli.parse_args()
    try:
        p11 = args.p11 or max(
            (p.parent for p in Path("artifacts/p11").glob("*/*/report.json") if load(p).get("ok")),
            key=lambda p: p.name,
        )
        run, r = process(p11, args.plan, args.root)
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
        print("P12 暂缓", exc, file=sys.stderr)
        return 2
    print(
        "P12 梁段",
        r["groups"]["frame"]["beams"],
        "板区",
        r["groups"]["frame"]["slabs"],
        "降板",
        r["groups"]["drop"]["count"],
        "手算与回读通过",
        run / "index.html",
    )
    if args.open:
        webbrowser.open((run / "index.html").as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
