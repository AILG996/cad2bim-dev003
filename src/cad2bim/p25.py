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

# 批次不再写死某一次本机跑批的时间戳目录：留空即取该模块最新合法批次，
# 题号只在该批次唯一时自动推断。详见 cad2bim.io.runs。
DEFAULT_P07 = None
DEFAULT_P13 = None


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
    p07_report=None,
    p13_report=None,
    cid=None,
    root=Path("artifacts"),
    *,
    column_storeys=None,
    framing_specs=None,
    rf_storey_id="RF",
    allow_partial_framing=False,
):
    """P25 结构合拢。批次留空取最新，cid 留空只在 P07∩P13 唯一时推断。"""
    from cad2bim.io import runs


