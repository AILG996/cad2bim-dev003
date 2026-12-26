"""P25 多层结构补齐与证据清单。覆盖 BASE/F1/F2/F3/ATTIC 及局部 RF 坡屋面，不读参考模型。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
import sys

import ezdxf

from cad2bim import p08, p09, p10, p11, p12
from cad2bim.common import sha256_file as sha256
from cad2bim.geo.column_sections import require
from cad2bim.geo.framing import slabs
from cad2bim.geo.framing_adapters import discover_framing_views, normalize_framing_roles, parse_default_slab_thickness_mm
from cad2bim.geo.framing_audit import raw_expectations
from cad2bim.geo.framing_sources import DrawingSet
from cad2bim.geo.p25_structure import REQUIRED_CATEGORIES, check_coverage, to_component, validate_structure, verify_delta
from cad2bim.geo.storey_helpers import ordered_arch_storeys, plan_storeys, registered_pairs
from cad2bim.p02 import dump, load

DEFAULT_P07 = Path("artifacts/p07/sample/20261221-131153-721764/report.json")
DEFAULT_P13 = Path("artifacts/p13/sample/20261222-123818-687302/report.json")


def _discover_struct_views(p07_meta: dict, cid: str) -> list[dict]:
    p05_report = Path(p07_meta["p05_report"])
    sv_path = p05_report.parent / cid / "structure" / "views.json"
    if not sv_path.is_file():
        return []
    return list(load(sv_path).get("views") or [])


def _discover_column_storeys(floors_meta: list[dict], frames_doc: dict) -> list[str]:
    ordered = ordered_arch_storeys(floors_meta)
    paired = registered_pairs(frames_doc)
    # 有独立柱图和仅有结构平面的楼层可以共存，逐层交给 P11 复核。
    return [sid for sid in ordered if sid in paired and sid not in ("ATTIC", "RF", "BASE")]


def _discover_framing_specs(
    floors_meta: list[dict],
    frames_doc: dict,
    struct_views: list[dict],
    column_storeys: list[str],
) -> list[dict]:
    paired_storeys = registered_pairs(frames_doc)
    ordered = ordered_arch_storeys(floors_meta)
    finish = {f["storey_id"]: f.get("arch_finish_z_mm") for f in floors_meta}
    struct_views = [dict(v, storey_ids=plan_storeys(v, floors_meta)) for v in struct_views]
    ordered_struct = sorted(
        [row for row in floors_meta if row.get("struct_top_z_mm") is not None],
        key=lambda row: (float(row["struct_top_z_mm"]), str(row["storey_id"])),
    )
    specs: list[dict] = []
    for idx, row in enumerate(ordered_struct):
        sid = str(row["storey_id"])
        # 支座取实际下一层，不跨过缺柱楼层借用其他层。首个有板层保留原来的同层支座策略。
        z = finish[sid] if finish[sid] is not None else row["struct_top_z_mm"]
        below = [s for s in ordered if s not in ("ATTIC", "RF", "BASE") and finish[s] < z]
        support_sid = sid if (idx == 0 and sid in column_storeys) or not below else below[-1]
        use_grid_align = sid not in paired_storeys
        slab_view, beam_view = discover_framing_views(struct_views, sid)
        sheet_slab = slab_view.get("sheet_number") if slab_view else None
        sheet_beam = beam_view.get("sheet_number") if beam_view else None
        slab_view_id = slab_view.get("view_id") if slab_view else None
        beam_view_id = beam_view.get("view_id") if beam_view else None
        specs.append(
            dict(
                storey_id=sid,
                support_storey=support_sid,
                use_grid_alignment=use_grid_align,
                sheet_slab=sheet_slab,
                sheet_beam=sheet_beam,
                slab_view_id=slab_view_id,
                beam_view_id=beam_view_id,
                support_drop_hatch=(idx > 0),
                allow_wkl=(idx > 0),
                allow_width_change=(idx > 0),
                prefer_matching_column_block=True,
            )
        )
    return specs


def _independent_slabs(report, cid, spec):
    """只复量板图上有独立闭合边界的板，不生成无支座依据的梁。"""
    ds = DrawingSet(report, cid, spec["storey_id"])
    require(spec.get("slab_view_id"), "缺少独立板图")
    rows, ctx = ds.view_by_id(spec["slab_view_id"])
    ctx["z_source"] = dict(kind="elevations_json", storey_id=ds.sid, mm=ctx["top"])
    items, voids, _ = slabs(
        normalize_framing_roles(rows, []), ctx, support_drop_hatch=spec.get("support_drop_hatch", False),
        snap_tol=1e-6, default_slab_parser=parse_default_slab_thickness_mm,
    )
    require(items, "未复量到独立楼板")
    for item in items:
        item["provenance"]["level_note"] = None
        item.setdefault("warnings", []).append("仅按已核结构标高和板图复量，梁支座待核")
    refs = raw_expectations(ezdxf.readfile(ds.dxf), items, ctx)
    return items, refs, dict(voids=voids, sheets=[ctx], held=[])


def _sheets_for_storey(struct_views: list[dict], sid: str) -> list[str]:
    sheets = []
    for view in struct_views:
        if sid in (view.get("storey_ids") or []) and view.get("sheet_number"):
            sh = str(view["sheet_number"])
            if sh not in sheets:
                sheets.append(sh)
    return sheets


def _export_framing(folder, items, refs, root, worker, p07_report, cid, sid, *, use_p07=True):
    """把扩展 P12 梁板交付走 P08 -> P09 -> P10 独立进程回读。"""
    if use_p07:
        return p12.pipeline(folder, items, refs, root, worker, p07_report, cid, sliver_tol_mm=0.01)
    # 闷顶层 ATTIC 无建筑平面图对，使用显式标高表经 P08 -> P09 -> P10 闭环。
    from shapely import Polygon
    from cad2bim.geo.column_sections import one
    from cad2bim.geo.framing_audit import verify_slice

    folder.mkdir(parents=True)
    require(items and len(items) == len(refs), "无可交付构件或缺少预期")
    shapes = [Polygon(e["profile_mm"], e.get("holes_mm") or []) for e in items]
    for i, a in enumerate(shapes):
        for j, b in enumerate(shapes[:i]):
            inter = a.intersection(b)
            if inter.area >= 0.01:
                depth = (2.0 * inter.area / inter.length) if inter.length > 0 else inter.area
                if depth > 0.01:
                    raise ValueError(f"同层梁板轮廓重叠 ({inter.area:.2f} mm², 贯入 {depth:.4f} mm)")
    lv = load(p07_report.parent / cid / "elevations.json")["floors"]
    fl = next(f for f in lv if f["storey_id"] == sid)
    require(not fl["issues"] and fl["struct_top_z_mm"] is not None, f"{sid} 标高未就绪")
    storeys = [dict(storey_id=sid, storey_name=sid, elevation_mm=fl["arch_finish_z_mm"])]
    doc = dict(unit="mm", storeys=storeys, elements=items)
    source = folder / "parts.json"
    table = folder / "expected.json"
    dump(source, doc)
    for key in ("beam", "slab"):
        group = [e for e in items if e["category"] == key]
        if group:
            dump(folder / f"parts_{key}s.json", dict(doc, elements=group))
    dump(table, dict(unit="mm", basis="原始图纸复量（P06 主轴对齐）", elements=refs))
    p8, r8 = p08.process(source, root / "p08")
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
            link["element_id"] == e["element_id"] and link["provenance"] == e["provenance"],
            "来源链不一致",
        )
        checks.append(verify_slice(e, ref, obj, max_shift_mm=0.01))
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


def _fault_checks(components):
    if not components:
        return dict(skipped="无结构件，不能执行结构错例自检")
    first = components[0]
    shifted = dict(first, z0_mm=first["z0_mm"] + 100.0, z1_mm=first["z1_mm"] + 100.0)
    swapped = dict(first, component_id=first["component_id"] + "-SWAP")
    shift = verify_delta(components, [shifted, *components[1:]])
    drop = verify_delta(components, components[1:])
    swap = verify_delta(components, [swapped, *components[1:]])
    checks = dict(
        shift_detected=not shift["ok"] and len(shift["shifted"]) == 1,
        drop_detected=not drop["ok"] and len(drop["missing"]) == 1,
        swap_detected=not swap["ok"] and len(swap["missing"]) == len(swap["extra"]) == 1,
    )
    require(all(checks.values()), "P25 错例自检失败")
    return checks


def process(
    p07_report=DEFAULT_P07,
    p13_report=DEFAULT_P13,
    cid="001",
    root=Path("artifacts"),
    *,
    column_storeys=None,
    framing_specs=None,
    rf_storey_id="RF",
    allow_partial_framing=False,
):
    p07_report = Path(p07_report).resolve()
    p13_report = Path(p13_report).resolve() if p13_report is not None else None
    root = Path(root).resolve()

    p07_meta = load(p07_report)
    require(p07_meta.get("version") == "P07.1" and p07_meta.get("unit") == "mm", "P07 批次无效")
    case_key = p07_meta["pack_id"] + ":" + cid
    require(case_key in p07_meta["complete_cases"], "该题未通过 P07")
    protected = [p07_report.parent, Path("data").resolve()]
    if p13_report is not None:
        p13_meta = load(p13_report)
        require(p13_meta.get("version") == "P13.1" and p13_meta.get("ok"), "P13 批次未放行")
        require(Path(p13_meta["p07"]).resolve() == p07_report, "串批: P13 与当前 P07 不一致")
        require(p13_meta["case_key"] == case_key, f"异题: P13 属于 {p13_meta['case_key']}，当前 {case_key}")
        protected.append(p13_report.parent)
    else:
        require(allow_partial_framing, "缺少 P13 批次")

    spec_path = p07_report.parents[3] / "p01" / p07_meta["pack_id"] / p07_meta["p01_run"] / cid / "spec.json"
    required = load(spec_path)["required"]
    require(required, "题面要求类别缺失")

    elev_doc = load(p07_report.parent / cid / "elevations.json")
    frames_doc = load(p07_report.parent / cid / "frames.json")
    for doc in (frames_doc, elev_doc):
        require(doc["case_key"] == case_key and doc["run_id"] == p07_meta["run_id"]
                and doc["unit"] == "mm" and doc["p01_run"] == p07_meta["p01_run"], "P07 视图或标高串批")
    floors_meta = elev_doc["floors"]
    floors_by_id = {row["storey_id"]: row for row in floors_meta}
    struct_views = _discover_struct_views(p07_meta, cid)

    col_storeys = list(column_storeys) if column_storeys is not None else _discover_column_storeys(floors_meta, frames_doc)
    require(col_storeys or allow_partial_framing, "未发现可用墙柱楼层")
    f_specs = (
        list(framing_specs)
        if framing_specs is not None
        else _discover_framing_specs(floors_meta, frames_doc, struct_views, col_storeys)
    )
    framing_sids = [spec["storey_id"] for spec in f_specs]

    run = root / "p25" / p07_meta["pack_id"] / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    require(
        run.resolve() == run
        and not any(run.is_relative_to(p) for p in protected),
        "输出与输入冲突",
    )
    run.mkdir(parents=True)

    # 1. 逐层运行扩展 P11 柱识别（楼层清单由上游视图动态推导），各自独立走 P08-P10 回读
    p11_runs = {}
    p11_status = {}
    p11_held = {}
    p11_skipped = {}
    for sid in col_storeys:
        try:
            r_dir, st = p11.process(p07_report, cid, sid, root=run / "sub", extended=True)
            require(st.get("ok") and st["accepted"] > 0, f"{sid} P11 未放行任何柱")
            p11_held[sid] = load(r_dir / "held.json")
            p11_runs[sid] = r_dir
            p11_status[sid] = st
        except Exception as exc_p11:
            if not allow_partial_framing:
                raise
            p11_skipped[sid] = f"{type(exc_p11).__name__}: {exc_p11}"
    require(p11_runs or allow_partial_framing, f"所有柱层均未通过 P11: {p11_skipped}")
    active_col_storeys = [sid for sid in col_storeys if sid in p11_runs]

    # 2. 逐层提取并回读梁板（楼层、图号、对齐方式均由上游元数据或显式配置推导）
    framing_items = {}
    framing_ev = {}
    framing_runs = {}
    framing_skipped = {}
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:
        for spec in f_specs:
            sid = spec["storey_id"]
            support_sid = spec["support_storey"]
            use_p07 = not spec.get("use_grid_alignment", False)
            try:
                require(support_sid in p11_runs, f"{sid} 支座柱层 {support_sid} 未通过 P11")
                items, refs, ev, _ = p12.sample_frame_storey(
                    p07_report,
                    cid,
                    sid,
                    p11_runs[support_sid],
                    sheet_slab=spec.get("sheet_slab"),
                    sheet_beam=spec.get("sheet_beam"),
                    slab_view_id=spec.get("slab_view_id"),
                    beam_view_id=spec.get("beam_view_id"),
                    use_grid_alignment=bool(spec.get("use_grid_alignment", False)),
                    support_drop_hatch=bool(spec.get("support_drop_hatch", False)),
                    allow_wkl=bool(spec.get("allow_wkl", False)),
                    allow_width_change=bool(spec.get("allow_width_change", False)),
                    prefer_matching_column_block=bool(spec.get("prefer_matching_column_block", True)),
                    allow_adjacent_special_slab=True,
                    allow_secondary_l=True,
                    allow_missing_level_note=True,
                    default_slab_parser=parse_default_slab_thickness_mm,
                    use_extended_roles=True,
                )
                framing_runs[sid] = _export_framing(
                    run / f"framing_{sid}", items, refs, run / "sub", worker, p07_report, cid, sid, use_p07=use_p07
                )
                framing_items[sid] = items
                framing_ev[sid] = ev
            except Exception as exc_fr:
                if not allow_partial_framing:
                    raise
                framing_skipped[sid] = f"{type(exc_fr).__name__}: {exc_fr}"
                # 支座失效只阻断梁。板仍须从本层真实图框独立复量并通过同一套回读。
                if support_sid not in p11_runs:
                    try:
                        items, refs, ev = _independent_slabs(p07_report, cid, spec)
                        framing_runs[sid] = _export_framing(
                            run / f"framing_{sid}", items, refs, run / "sub", worker,
                            p07_report, cid, sid, use_p07=use_p07,
                        )
                        framing_items[sid], framing_ev[sid] = items, ev
                        framing_skipped[sid] += "，仅梁暂缓，板已独立回读"
                    except Exception as exc_slab:
                        framing_skipped[sid] += f"；独立板复量失败 {type(exc_slab).__name__}: {exc_slab}"
    active_framing_sids = [sid for sid in framing_sids if sid in framing_items]

    # 3. 汇总全部真实结构件（严格排除 P13 steps / gable TEST 手算件）
    components = []
    for sid in active_col_storeys:
        col_path = p11_runs[sid] / "batch" / "parts_columns.json"
        for item in load(col_path)["elements"]:
            components.append(to_component(item, col_path, group_name=f"p11_{sid}"))
    for sid in active_framing_sids:
        part_path = run / f"framing_{sid}" / "parts.json"
        for item in framing_items[sid]:
            components.append(to_component(item, part_path, group_name=f"p12_{sid}"))

    raft_path = p13_report.parent / "raft" / "parts.json" if p13_report else None
    roof_path = p13_report.parent / "roof" / "parts.json" if p13_report else None
    raft_elems = load(raft_path)["elements"] if raft_path and raft_path.is_file() else []
    roof_elems = load(roof_path)["elements"] if roof_path and roof_path.is_file() else []
    for item in raft_elems:
        components.append(to_component(item, raft_path, group_name="raft"))
    for item in roof_elems:
        components.append(to_component(item, roof_path, group_name="roof"))

    rf_status = dict(
        storey_id=rf_storey_id,
        ready_3d=False,
        local_meshes=len(roof_elems),
        note=(
            f"屋面仅按局部 {len(roof_elems)} 片坡屋面证据放行（保留竖厚假设），严禁外推为 {rf_storey_id} 整层放行"
            if roof_elems
            else f"{rf_storey_id} 无坡屋面实图证据，按平屋顶或待核处理"
        ),
    )
    no_struct_slab_storeys = tuple(
        sid for sid in col_storeys if sid not in framing_sids and floors_by_id.get(sid, {}).get("struct_top_z_mm") is None
    )
    summary = validate_structure(
        components,
        floors_meta,
        rf_status,
        no_struct_slab_storeys=no_struct_slab_storeys,
        allow_empty=allow_partial_framing,
    )

    # 4. 自检错例（内存中副本，不修改真实产出）
    fault_checks = _fault_checks(components)
    all_struct_sids = list(dict.fromkeys(col_storeys + framing_sids))
    struct_required = [REQUIRED_CATEGORIES.get(k, k) for k in required
                       if REQUIRED_CATEGORIES.get(k, k) in ("column", "beam", "slab")]
    expected = {
        sid: [cat for cat in struct_required if sid in (col_storeys if cat == "column" else framing_sids)]
        for sid in all_struct_sids
    }
    coverage = check_coverage(
        components, all_struct_sids, struct_required, per_storey=expected,
        skipped={sid: "；".join(s[sid] for s in (p11_skipped, framing_skipped) if sid in s)
                 for sid in all_struct_sids},
    )

    # 5. 分层图纸证据表与未决/暂缓项清单（全部从实测数据动态生成）
    evidence = []
    if raft_elems:
        base_z0 = min(float(item["z_bottom_mm"]) for item in raft_elems)
        base_z1 = max(float(item["z_top_mm"]) for item in raft_elems)
        base_sheets = sorted({str((item.get("provenance") or {}).get("sheet") or "") for item in raft_elems} - {""})
        evidence.append(
            dict(
                storey_id="BASE",
                sheets=base_sheets,
                status="已放行(局部基础)",
                z_range_mm=[base_z0, base_z1],
                counts=dict(foundation=len(raft_elems)),
                basis="来自 P13 基础批次实图轮廓与标高证据",
            )
        )
    for sid in all_struct_sids:
        fl = floors_by_id.get(sid) or {}
        st_top = fl.get("struct_top_z_mm")
        s_comps = [c for c in components if c.get("storey_id") == sid]
        z_range = (
            [min(float(c["z0_mm"]) for c in s_comps), max(float(c["z1_mm"]) for c in s_comps)]
            if s_comps
            else None
        )
        counts = {}
        if sid in p11_status:
            counts["column"] = p11_status[sid]["accepted"]
        if sid in framing_runs:
            counts["beam"] = framing_runs[sid]["beams"]
            counts["slab"] = framing_runs[sid]["slabs"]
        status_label = "已放行"
        if not s_comps:
            status_label = "未放行(缺层)"
        elif sid in coverage["missing_by_storey"]:
            status_label = "部分放行(缺" + "、".join(coverage["missing_by_storey"][sid]) + ")"
        elif sid in p11_status and sid not in framing_runs and st_top is None:
            status_label = "部分放行(仅柱；无结构楼板)"
        evidence.append(
            dict(
                storey_id=sid,
                sheets=_sheets_for_storey(struct_views, sid),
                status=status_label,
                z_range_mm=z_range,
                struct_top_z_mm=st_top,
                counts=counts,
                basis="由 P05/P07/P11/P12 上游证据动态汇总",
            )
        )
    if roof_elems:
        roof_z0 = min(float(item["z_bottom_mm"]) for item in roof_elems)
        roof_z1 = max(float(item["z_top_mm"]) for item in roof_elems)
        evidence.append(
            dict(
                storey_id=rf_storey_id,
                sheets=_sheets_for_storey(struct_views, rf_storey_id),
                status="局部放行(ready_3d=False)",
                z_range_mm=[roof_z0, roof_z1],
                struct_top_z_mm=None,
                counts=dict(roof=rf_status["local_meshes"]),
                basis=f"沿用 P13 局部 {rf_status['local_meshes']} 片坡屋面，保留厚度假设告警",
            )
        )

    pending = []
    if not p13_report:
        pending.append(dict(storey_id="ALL", item="P13 基础与屋面", status="暂缓", reason="缺少可复核的锚点柱层"))
    for sid in all_struct_sids:
        fl = floors_by_id.get(sid) or {}
        if sid in p11_skipped:
            pending.append(dict(storey_id=sid, item=f"{sid} P11 柱", status="暂缓", reason=p11_skipped[sid]))
        if sid in p11_status and sid not in framing_runs and fl.get("struct_top_z_mm") is None:
            pending.append(dict(storey_id=sid, item=f"{sid} 结构板顶", status="缺结构板顶/确认无结构楼板", note="严禁用建筑完成面代填"))
        if sid in p11_held and p11_held[sid]:
            pending.append(dict(storey_id=sid, item=f"{sid} P11 暂缓柱", status="暂缓", held=p11_held[sid]))
        if sid in framing_skipped:
            pending.append(dict(storey_id=sid, item=f"{sid} P12 梁板", status="暂缓(待适配)", reason=framing_skipped[sid]))
        if sid in framing_ev and framing_ev[sid].get("held"):
            pending.append(
                dict(
                    storey_id=sid,
                    item=f"{sid} P12 暂缓梁跨",
                    status="待核",
                    held=framing_ev[sid]["held"],
                    **({"voids": framing_ev[sid]["voids"]} if framing_ev[sid].get("voids") else {}),
                )
            )
    if roof_elems:
        pending.append(
            dict(
                storey_id=rf_storey_id,
                item="屋面整层及附属构造",
                status=f"未放行(仅局部{rf_status['local_meshes']}片坡屋面)",
                note="厚度假设、天沟及斜梁等附属构造待人工复核",
            )
        )
    pending.append(dict(storey_id="TEST", item="P13 steps/gable 手算 TEST 件", status="已排除", note="非实图构件，禁止进入结构模型"))

    top_framing_sid = framing_sids[-1] if framing_sids else None
    prev_arch_sid = col_storeys[-1] if col_storeys else None
    if top_framing_sid and prev_arch_sid and floors_by_id.get(top_framing_sid, {}).get("struct_top_z_mm") is not None and floors_by_id.get(prev_arch_sid, {}).get("arch_finish_z_mm") is not None:
        top_z = float(floors_by_id[top_framing_sid]["struct_top_z_mm"])
        prev_z = float(floors_by_id[prev_arch_sid]["arch_finish_z_mm"])
        roof_gap_explanation = f"{rf_storey_id}/{top_framing_sid} {top_z:g} mm 与 {prev_arch_sid} {prev_z:g} mm 相差 {top_z - prev_z:g} mm"
    else:
        roof_gap_explanation = f"{rf_storey_id} 仅按局部坡屋面保留，不外推整层标高"

    meta = dict(
        version="P25.1",
        unit="mm",
        case_key=case_key,
        run_id=run.name,
        p07_report=str(p07_report),
        p13_report=str(p13_report) if p13_report else None,
        required=required,
        expected_column_storeys=col_storeys,
        expected_framing_storeys=framing_sids,
        coverage=coverage,
        column_storeys=active_col_storeys,
        p11_skipped=p11_skipped,
        framing_storeys=active_framing_sids,
        framing_skipped=framing_skipped,
        p11_runs={k: str(v) for k, v in p11_runs.items()},
        framing_runs=framing_runs,
        rf_status=rf_status,
        excluded_p13_groups=["steps", "gable"],
        roof_gap_explanation=roof_gap_explanation,
        hashes=dict(
            p07_elevations=sha256(p07_report.parent / cid / "elevations.json"),
            p07_frames=sha256(p07_report.parent / cid / "frames.json"),
            p01_spec=sha256(spec_path),
            **({"p13_report": sha256(p13_report)} if p13_report else {}),
            **({"p13_raft": sha256(raft_path)} if raft_path and raft_path.is_file() else {}),
            **({"p13_roof": sha256(roof_path)} if roof_path and roof_path.is_file() else {}),
            **{f"p11_{k}_columns": sha256(v / "batch" / "parts_columns.json") for k, v in p11_runs.items()},
            **{f"p12_{k}_parts": sha256(run / f"framing_{k}" / "parts.json") for k in active_framing_sids},
        ),
        reference_read=False,
    )

    dump(run / "structure_full.json", dict(meta, elements=components))
    dump(run / "evidence.json", dict(meta, layers=evidence))
    dump(run / "pending.json", dict(meta, items=pending))
    report = dict(
        meta,
        summary=summary,
        p11_summary={
            k: dict(accepted=v["accepted"], held=v["held"], max_error_mm=v["max_error_mm"], snap_delta_mm=v["snap_delta_mm"])
            for k, v in p11_status.items()
        },
        fault_checks=fault_checks,
        geometry_checked=True,
        ok=coverage["ok"] and bool(components),
    )
    dump(run / "report.json", report)
    return run, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p07", type=Path, default=DEFAULT_P07)
    parser.add_argument("--p13", type=Path, default=DEFAULT_P13)
    parser.add_argument("--case", default="001")
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    try:
        run, report = process(args.p07, args.p13, args.case, args.root)
    except Exception as exc:
        print("P25 失败", type(exc).__name__, exc, file=sys.stderr)
        return 2
    s = report["summary"]
    print(
        f"P25 {report['case_key']} 结构总计 {s['total']} "
        f"分类 {s['by_category']} 分层 {s['by_storey']} "
        f"输出 {run / 'report.json'}"
    )
    if not report["ok"]:
        print("P25 不完整", report["coverage"]["reasons"], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
