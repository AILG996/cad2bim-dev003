# -*- coding: utf-8 -*-
"""
CAD2BIM v0.5 八类全构件端到端主程序。

合规铁律：
- 仅读取 `<case_dir>/input/architecture.dxf`、`<case_dir>/input/structure.dxf`
  与 `<case_dir>/instruction.md`；
- 代码内严禁出现对 `reference.ifc` 的任何读取逻辑。

命令行示例：
    python -m cad2bim.pipeline_v01 --case-dir d:\\开发003\\data\\sample\\001 --out-dir d:\\开发003\\artifacts\\sample\\001
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import ezdxf
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

from cad2bim.adapters.codex_bridge import (
    audit_batch_with_p08,
    normalize_provenance_for_p08,
    run_case_decisions,
)

from cad2bim.defaults import REQUIRED_INPUT_FILES, SPEC_UNIT_TO_MM_MAP
from cad2bim.elements.beam_detector import detect_beams_from_struct
from cad2bim.elements.column_detector import (
    detect_columns_from_struct,
    detect_columns_in_arch_view,
    extend_columns_z_extents,
)
from cad2bim.elements.opening_detector import (
    apply_openings_to_walls,
    detect_openings_in_view,
    parse_opening_schedule,
)
from cad2bim.elements.slab_detector import build_approx_slabs_from_walls
from cad2bim.elements.stair_railing_detector import build_stairs_and_railings_across_storeys
from cad2bim.elements.wall_detector import detect_walls_in_view
from cad2bim.exceptions import MissingInputError, UnitConflictError
from cad2bim.geo.elevation_extractor import extract_storey_elevations
from cad2bim.geo.grid_aligner import align_all_floor_views, apply_transform_2d
from cad2bim.ifc_engine.builder import export_elements_to_ifc
from cad2bim.ifc_engine.verifier import verify_ifc_independent
from cad2bim.io.spec_parser import parse_instruction
from cad2bim.views.dxf_utils import get_text_anchor_xy, get_text_content, is_grid_bubble_layer, iter_grid_entities
from cad2bim.views.plan_splitter import detect_floor_plan_views
from cad2bim.views.struct_splitter import detect_and_align_struct_views

ROOF_SPOT_Z_RE = re.compile(r"^(?:%%[pP]|±|\+)?(\d+\.\d{2,3})$")
ROOF_SLOPE_PCT_RE = re.compile(r"(\d{2}(?:\.\d+)?)\s*%")


def _is_pitched_roof_building(
    doc_arch,
    doc_struct,
    views: list[dict],
    roof_spot_pts_mm: list[tuple[float, float, float]],
    top_eave_z_mm: float,
    roof_lines_mm: list[tuple[tuple[float, float], tuple[float, float]]] | None = None,
) -> bool:
    """
    通用坡屋面判定（零题号硬编码）：
    必须同时具备真实几何斜线/坡度证据，严禁仅因总说明引用《坡屋面工程技术规范》而误判平屋顶：
    1. 高程点跨度特征：≥6 点、≥3 个高程台阶、含檐口与高于檐口 >500 mm 的屋脊；
    2. 几何斜线证据：屋顶 `ROOF` 图层存在 ≥2 条非水平/非竖直的斜坡脊线（10°..80°），
       或屋顶平面图内含 15%..80% 的真实坡度百分比标注；
    3. 排除“规范/图集/GB”等纯文字引用。
    """
    if len(roof_spot_pts_mm) < 6:
        return False
    zs = [float(p[2]) for p in roof_spot_pts_mm]
    if max(zs) <= float(top_eave_z_mm) + 800.0:
        return False
    if not any(abs(z - float(top_eave_z_mm)) <= 600.0 for z in zs):
        return False
    if len({round(z / 100.0) for z in zs}) < 3:
        return False

    # 几何强证据 1：屋顶矢量层含 ≥2 条真实斜脊线（角度 10°..80° 且长度 ≥1000 mm）
    diag_cnt = 0
    for (ax, ay), (bx, by) in (roof_lines_mm or []):
        dx, dy = float(bx) - float(ax), float(by) - float(ay)
        ln = math.hypot(dx, dy)
        if ln < 1000.0:
            continue
        ang_deg = abs(math.degrees(math.atan2(abs(dy), abs(dx))))
        if 10.0 <= ang_deg <= 80.0:
            diag_cnt += 1
    if diag_cnt >= 2:
        return True

    # 几何强证据 2：屋顶平面图内存在 15%..80% 真实坡度标注
    roof_views = [v for v in views if v.get("is_roof") or v.get("view_id") == "RF"]
    for rv in roof_views:
        x0, y0, x1, y1 = rv["bbox_mm"]
        for ent in doc_arch.modelspace().query("TEXT MTEXT"):
            tx, ty = get_text_anchor_xy(ent)
            if not (x0 <= tx <= x1 and y0 <= ty <= y1):
                continue
            txt = get_text_content(ent)
            for m in ROOF_SLOPE_PCT_RE.finditer(txt):
                val = float(m.group(1))
                if 15.0 <= val <= 80.0:
                    return True
    return False


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _check_required_inputs(case_dir: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for key, rel in REQUIRED_INPUT_FILES.items():
        p = case_dir / rel
        if not p.exists() or p.stat().st_size == 0:
            raise MissingInputError(f"缺少必需输入文件或文件为空：{p}")
        paths[key] = p
    return paths


def _check_dxf_unit_compat(doc, spec_unit: str, label: str) -> dict:
    insunits = doc.header.get("$INSUNITS", 0)
    expected_factor = SPEC_UNIT_TO_MM_MAP[spec_unit]
    if insunits == 0:
        return {
            "file": label,
            "insunits": 0,
            "spec_unit": spec_unit,
            "factor_to_mm": expected_factor,
            "status": "warning_insunits_zero",
            "message": "DXF 文件头 $INSUNITS=0（未指定），按题规声明采用毫米，由轴距自检复核。",
        }
    ins_map = {1: 25.4, 2: 304.8, 4: 1.0, 5: 10.0, 6: 1000.0}
    actual_factor = ins_map.get(insunits)
    if actual_factor is not None and abs(actual_factor - expected_factor) > 1e-6:
        raise UnitConflictError(f"{label} 文件头 $INSUNITS={insunits} 与题规单位 {spec_unit} 冲突！")
    return {
        "file": label,
        "insunits": int(insunits),
        "spec_unit": spec_unit,
        "factor_to_mm": expected_factor,
        "status": "confirmed",
        "message": "文件头与题规单位一致。",
    }


def _resolve_storey_elevations(views: list[dict], elevations: list[dict]) -> tuple[list[dict], dict[str, dict]]:
    """根据完整完成面标高表（题规或自动提取）为各楼层视图建立底/顶标高映射。"""
    finish_elevs = [e for e in elevations if e.get("kind", "arch_finish") == "arch_finish"]
    finish_elevs.sort(key=lambda e: e["elevation_mm"])
    elev_by_id = {e["storey_id"]: e for e in finish_elevs}

    storeys = [
        {"storey_id": e["storey_id"], "storey_name": e["storey_name"], "elevation_mm": e["elevation_mm"]}
        for e in finish_elevs
    ]

    storey_elev_map: dict[str, dict] = {}
    for i, e in enumerate(finish_elevs):
        sid = e["storey_id"]
        zb = float(e["elevation_mm"])
        if i + 1 < len(finish_elevs):
            nxt = finish_elevs[i + 1]
            zt = float(nxt["elevation_mm"])
            storey_elev_map[sid] = {
                "storey_name": e["storey_name"],
                "z_bottom_mm": zb,
                "z_top_mm": zt,
                "add_top_cap_slab": (i + 1 == len(finish_elevs) - 1),
                "cap_storey_id": nxt["storey_id"],
                "cap_storey_name": nxt["storey_name"],
            }
        else:
            storey_elev_map[sid] = {
                "storey_name": e["storey_name"],
                "z_bottom_mm": zb,
                "z_top_mm": zb + 1500.0,
                "add_top_cap_slab": False,
            }

    for v in views:
        vid = v["view_id"]
        if vid not in elev_by_id and v.get("is_roof") and finish_elevs:
            top_e = finish_elevs[-1]
            storey_elev_map[vid] = {
                "storey_name": top_e["storey_name"],
                "z_bottom_mm": float(top_e["elevation_mm"]),
                "z_top_mm": float(top_e["elevation_mm"]) + 1500.0,
                "add_top_cap_slab": False,
            }
    return storeys, storey_elev_map


def _build_main_building_envelope(
    f1_frame: dict | None,
    walls_by_storey: dict[str, list[dict]],
    grid_margin_mm: float = 3000.0,
    wall_margin_mm: float = 2500.0,
) -> Polygon | None:
    """
    基于首层主轴网外接框与全楼层墙体主要连通块（兼容 T 型/裙房+主楼多翼建筑）构建通用建筑主包络，
    自动剔除飘落在建筑外的图签、节点大样与杂线误检构件（零依赖 reference.ifc）。
    """
    parts: list[Polygon] = []
    if f1_frame:
        gx = f1_frame.get("global_x_axes_mm") or {}
        gy = f1_frame.get("global_y_axes_mm") or {}
        if len(gx) >= 2 and len(gy) >= 2:
            x0, x1 = min(gx.values()), max(gx.values())
            y0, y1 = min(gy.values()), max(gy.values())
            if (x1 - x0) >= 2000.0 and (y1 - y0) >= 2000.0:
                parts.append(box(x0 - grid_margin_mm, y0 - grid_margin_mm, x1 + grid_margin_mm, y1 + grid_margin_mm))

    w_polys = []
    for storey_walls in walls_by_storey.values():
        for w in storey_walls:
            prof = w.get("profile_mm")
            if prof and len(prof) >= 3:
                p = Polygon(prof)
                if p.is_valid and p.area > 0:
                    w_polys.append(p.buffer(wall_margin_mm, join_style=2))
    if w_polys:
        u = unary_union(w_polys)
        if not u.is_empty:
            if u.geom_type == "MultiPolygon":
                max_area = max(g.area for g in u.geoms)
                for g in u.geoms:
                    if g.area >= max(15_000_000.0, 0.10 * max_area):
                        parts.append(Polygon(g.exterior))
            else:
                parts.append(Polygon(u.exterior))

    if not parts:
        return None
    env = unary_union(parts)
    return env if not env.is_empty else None


def _is_roof_line_layer(layer_name: str) -> bool:
    u = layer_name.upper()
    if not (("ROOF" in u) or ("屋" in layer_name)):
        return False
    return not any(
        s in u for s in ("TEXT", "DIM", "SYMB", "HATCH", "NOTE", "GRID", "DRNG", "DRAIN", "SLOPE")
    ) and not any(s in layer_name for s in ("标注", "文字", "填充", "排水", "坡度", "找坡"))


def _extract_roof_skeleton_lines(
    doc_arch,
    views: list[dict],
    frames: dict[str, dict],
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """
    从已对齐的屋顶平面图（`is_roof=True` 或 `view_id == 'RF'`）提取屋面坡线/屋脊/檐口 `LINE` 骨架，
    返回全局坐标系下的线段列表 `[((x1, y1), (x2, y2)), ...]`（过滤 <300 mm 短线）。
    """
    roof_views = [v for v in views if (v.get("is_roof") or v.get("view_id") == "RF") and v["view_id"] in frames]
    if not roof_views:
        return []

    out_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for rv in roof_views:
        x0, y0, x1, y1 = rv["bbox_mm"]
        mat = frames[rv["view_id"]]["transform_2d"]
        for ent in doc_arch.modelspace().query("LINE"):
            if not _is_roof_line_layer(ent.dxf.layer):
                continue
            s, t = ent.dxf.start, ent.dxf.end
            mx, my = (float(s.x) + float(t.x)) * 0.5, (float(s.y) + float(t.y)) * 0.5
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            ga = apply_transform_2d((float(s.x), float(s.y)), mat)
            gb = apply_transform_2d((float(t.x), float(t.y)), mat)
            if math.hypot(gb[0] - ga[0], gb[1] - ga[1]) >= 300.0:
                out_segs.append(((float(ga[0]), float(ga[1])), (float(gb[0]), float(gb[1]))))
    return out_segs


def _extract_roof_spot_elevations(
    doc_arch,
    views: list[dict],
    frames: dict[str, dict],
    top_eave_z_mm: float,
) -> list[tuple[float, float, float]]:
    """
    从已对齐的屋顶平面图（`is_roof=True` 或 `view_id == 'RF'`）提取全局坐标系下的屋面高程点
    `[(gx, gy, z_mm), ...]`，自动排除轴号圆圈内数字及坡度百分数文字。
    """
    roof_views = [v for v in views if (v.get("is_roof") or v.get("view_id") == "RF") and v["view_id"] in frames]
    if not roof_views:
        return []

    axis_circles: list[tuple[float, float, float]] = []
    for ent in iter_grid_entities(doc_arch):
        if ent.dxftype() == "CIRCLE" and is_grid_bubble_layer(ent.dxf.layer):
            r = float(ent.dxf.radius)
            if 120.0 <= r <= 1500.0:
                c = ent.dxf.center
                axis_circles.append((float(c.x), float(c.y), r))

    z_lo = float(top_eave_z_mm) - 500.0
    z_hi = float(top_eave_z_mm) + 6000.0
    spot_pts: list[tuple[float, float, float]] = []

    for rv in roof_views:
        x0, y0, x1, y1 = rv["bbox_mm"]
        mat = frames[rv["view_id"]]["transform_2d"]
        local_circles = [
            (cx, cy, r) for cx, cy, r in axis_circles
            if (x0 - r) <= cx <= (x1 + r) and (y0 - r) <= cy <= (y1 + r)
        ]
        for ent in doc_arch.modelspace().query("TEXT MTEXT"):
            tx, ty = get_text_anchor_xy(ent)
            if not (x0 <= tx <= x1 and y0 <= ty <= y1):
                continue
            txt = get_text_content(ent).strip()
            if not txt or "%" in txt:
                continue
            m = ROOF_SPOT_Z_RE.match(txt)
            if not m:
                continue
            zm = float(m.group(1)) * 1000.0
            if not (z_lo <= zm <= z_hi):
                continue
            if any(math.hypot(tx - cx, ty - cy) <= r * 1.15 for cx, cy, r in local_circles):
                continue
            gx, gy = apply_transform_2d((tx, ty), mat)
            spot_pts.append((float(gx), float(gy), float(zm)))
    return spot_pts


def _filter_elements_by_envelope(elems: list[dict], env_poly: Polygon | None) -> list[dict]:
    """仅保留平面质心落在主楼有效包络内的构件。"""
    if env_poly is None or not elems:
        return elems
    kept: list[dict] = []
    for el in elems:
        prof = el.get("profile_mm")
        if not prof or len(prof) < 3:
            continue
        p = Polygon(prof)
        if not p.is_valid:
            continue
        if env_poly.contains(p.centroid):
            kept.append(el)
    return kept


def _rebind_opening_hosts(openings: list[dict], walls: list[dict]) -> int:
    """
    通用宿主重绑定：在标准层展开（重写 element_id）与墙体留洞切分（-P1/-SL1/-LN1）之后，
    确保门窗/幕墙的 host_id 指向当层真实存在的墙体 ID，消除跨名/断链引用。
    返回重绑定数量。
    """
    if not openings or not walls:
        return 0
    wall_by_storey: dict[str, list[dict]] = {}
    for w in walls:
        wall_by_storey.setdefault(str(w.get("storey_id", "")), []).append(w)

    tree_cache: dict[str, tuple[list[dict], list[Polygon], STRtree]] = {}
    rebound = 0
    for op in openings:
        sid = str(op.get("storey_id", ""))
        swalls = wall_by_storey.get(sid)
        if not swalls:
            continue
        id_set = {w["element_id"] for w in swalls}
        hid = op.get("host_id")
        if hid in id_set:
            continue
        prof = op.get("void_profile_mm") or op.get("profile_mm")
        if not prof or len(prof) < 3:
            op["host_id"] = None
            continue
        op_poly = Polygon(prof)
        if not op_poly.is_valid or op_poly.area <= 0:
            op["host_id"] = None
            continue
        if sid not in tree_cache:
            w_list: list[dict] = []
            w_polys: list[Polygon] = []
            for w in swalls:
                wp = Polygon(w["profile_mm"]) if w.get("profile_mm") else None
                if wp is not None and wp.is_valid and wp.area > 0:
                    w_list.append(w)
                    w_polys.append(wp)
            if not w_polys:
                op["host_id"] = None
                continue
            tree_cache[sid] = (w_list, w_polys, STRtree(w_polys))
        w_list, w_polys, w_tree = tree_cache[sid]
        query_geom = op_poly.buffer(80.0)
        best_id = None
        best_score = None
        for idx in w_tree.query(query_geom):
            idx = int(idx)
            wp = w_polys[idx]
            inter_a = op_poly.buffer(30.0).intersection(wp).area
            dist_v = op_poly.distance(wp)
            if dist_v > 150.0 and inter_a <= 0.0:
                continue
            # 优先实体段（非窗台/过梁碎片），其次相交面积大、距离近
            wid = w_list[idx]["element_id"]
            is_infill = 1 if ("-SL" in wid or "-LN" in wid) else 0
            score = (is_infill, -inter_a, dist_v)
            if best_score is None or score < best_score:
                best_score = score
                best_id = wid
        if best_id is not None:
            op["host_id"] = best_id
            rebound += 1
        else:
            op["host_id"] = None
    return rebound


def _clone_to_storey(
    elems: list[dict],
    prefix: str,
    sid: str,
    elev: dict,
    base_zb: float,
    view_id: str,
    is_expanded: bool,
) -> list[dict]:
    """将标准层识别出的构件平移复制到指定楼层标高并分配全局唯一 element_id。"""
    dz = float(elev["z_bottom_mm"]) - base_zb
    cloned: list[dict] = []
    for idx, el in enumerate(elems, start=1):
        ce = dict(el)
        ce["element_id"] = f"{prefix}-{sid}-{idx:03d}"
        ce["storey_id"] = sid
        ce["storey_name"] = elev["storey_name"]
        ce["z_bottom_mm"] = round(float(el["z_bottom_mm"]) + dz, 2)
        ce["z_top_mm"] = round(float(el["z_top_mm"]) + dz, 2)
        if is_expanded:
            ce["provenance"] = {**el.get("provenance", {}), "expanded_from_view": view_id}
        cloned.append(ce)
    return cloned


def run_pipeline_v01(case_dir: str | Path, out_dir: str | Path) -> dict:
    """
    执行 v0.2 八类全构件端到端转化闭环，输出中间 JSON、<case_id>.ifc 与独立回读报告。
    """
    t0 = time.perf_counter()
    cdir = Path(case_dir).resolve()
    odir = Path(out_dir).resolve()
    odir.mkdir(parents=True, exist_ok=True)
    case_id = cdir.name

    # 1. 白名单输入检查（绝不触碰 reference.ifc）
    inputs = _check_required_inputs(cdir)

    # 2. 解析题规 instruction.md + 只读调用 Codex 方案决策（无盘薄适配）
    spec = parse_instruction(inputs["instruction_md"])
    _write_json(odir / "spec.json", spec)
    decisions_res = run_case_decisions(cdir)
    _write_json(odir / "decisions_summary.json", {
        "status": decisions_res["status"],
        "choices": decisions_res["choices"],
        "exclusions": decisions_res["exclusions"],
        "restrictions": decisions_res["restrictions"],
        "errors": decisions_res["errors"],
    })

    # 3. 读取建筑与结构 DXF 并核对单位
    doc_arch = ezdxf.readfile(str(inputs["arch_dxf"]))
    doc_struct = ezdxf.readfile(str(inputs["struct_dxf"]))
    unit_audit = [
        _check_dxf_unit_compat(doc_arch, spec["unit"], "architecture.dxf"),
        _check_dxf_unit_compat(doc_struct, spec["unit"], "structure.dxf"),
    ]
    _write_json(odir / "unit_audit.json", unit_audit)

    # 4. 建筑图自动分幅
    views = detect_floor_plan_views(doc_arch, discipline="arch")
    _write_json(odir / "views.json", views)

    # 5. 建筑图轴网识别与多层对齐（首层优先）
    frames = align_all_floor_views(doc_arch, views, spec)
    _write_json(odir / "frames.json", frames)

    # 6. 自动提取/复用楼层标高表
    elevations = extract_storey_elevations(doc_arch, views, spec, doc_struct=doc_struct)
    _write_json(odir / "elevations.json", elevations)
    storeys, storey_elev_map = _resolve_storey_elevations(views, elevations)

    # 7. 解析建筑图门窗表
    opening_schedule = parse_opening_schedule(doc_arch)

    # 8. 建筑图全楼层识别：墙 + 门窗 + 幕墙 + 留洞 + 柱（屋顶 RF 仅提女儿墙）
    walls_by_storey: dict[str, list[dict]] = {}
    columns_by_storey: dict[str, list[dict]] = {}
    stairwells_by_storey: dict[str, list] = {}
    stair_floor_entries: list[dict] = []
    roof_parapet_walls: list[dict] = []
    raw_wall_segs_f1: list[dict] = []

    all_walls: list[dict] = []
    all_columns: list[dict] = []
    all_openings: list[dict] = []
    all_curtains: list[dict] = []
    all_stairs: list[dict] = []
    all_railings: list[dict] = []

    for v in views:
        vid = v["view_id"]
        if v.get("is_roof") or vid == "RF":
            rf_elev = storey_elev_map.get("RF")
            if rf_elev is not None and vid in frames:
                rf_z = float(rf_elev["z_bottom_mm"])
                rw, _ = detect_walls_in_view(doc_arch, v, frames[vid], z_bottom_mm=rf_z, z_top_mm=rf_z + 1100.0)
                for idx_rw, w in enumerate(rw, start=1):
                    w["element_id"] = f"W-RF-PP-{idx_rw:03d}"
                    w["storey_id"] = "RF"
                    w["storey_name"] = rf_elev["storey_name"]
                    w.setdefault("provenance", {})["source_type"] = "roof_parapet_wall"
                roof_parapet_walls.extend(rw)
            continue
        target_sids = [sid for sid in v.get("storey_ids", [vid]) if sid in storey_elev_map]
        if not target_sids:
            continue

        base_elev = storey_elev_map[target_sids[0]]
        b_zb = float(base_elev["z_bottom_mm"])
        b_zt = float(base_elev["z_top_mm"])

        # 8.1 双线墙
        raw_walls, raw_segs = detect_walls_in_view(
            doc_arch, v, frames[vid], z_bottom_mm=b_zb, z_top_mm=b_zt
        )
        # 8.2 门、窗、幕墙
        base_dw, base_cw = detect_openings_in_view(
            doc_arch, v, frames[vid], raw_walls, b_zb, b_zt, schedule=opening_schedule
        )
        # 8.3 墙体留洞 + 窗台/过梁墙
        voided_walls = apply_openings_to_walls(raw_walls, base_dw, b_zb, b_zt)
        # 8.4 建筑图柱（默认关闭通用填充层避免误采墙体短段）
        base_cols = detect_columns_in_arch_view(doc_arch, v, frames[vid], b_zb, b_zt, include_hatch=False)

        expanded = len(target_sids) > 1
        for sid in target_sids:
            elev = storey_elev_map[sid]
            cw = _clone_to_storey(voided_walls, "W", sid, elev, b_zb, vid, expanded)
            cc = _clone_to_storey(base_cols, "C", sid, elev, b_zb, vid, expanded)
            cdw = _clone_to_storey(base_dw, "DW", sid, elev, b_zb, vid, expanded)
            ccw = _clone_to_storey(base_cw, "CW", sid, elev, b_zb, vid, expanded)

            walls_by_storey.setdefault(sid, []).extend(cw)
            columns_by_storey.setdefault(sid, []).extend(cc)
            _rebind_opening_hosts(cdw, cw)
            stair_floor_entries.append({
                "view": v,
                "frame": frames[vid],
                "storey_id": sid,
                "storey_name": elev["storey_name"],
                "z_bottom_mm": float(elev["z_bottom_mm"]),
                "z_top_mm": float(elev["z_top_mm"]),
                "openings": cdw,
                "walls": cw,
            })

            all_walls.extend(cw)
            all_columns.extend(cc)
            all_openings.extend(cdw)
            all_curtains.extend(ccw)

        if "F1" in target_sids:
            raw_wall_segs_f1 = [
                {"handle": s["handle"], "layer": s["layer"], "seg_mm": [list(s["seg_mm"][0]), list(s["seg_mm"][1])]}
                for s in raw_segs
            ]

    # 8.5 跨楼层竖向楼梯井筒对齐 + 首层双跑补全 + 顶层停跑过滤 + 三通道栏杆生成
    stairs_by_storey, stairwells_by_storey, railings_by_storey = build_stairs_and_railings_across_storeys(
        doc_arch, stair_floor_entries
    )
    all_stairs = [e for lst in stairs_by_storey.values() for e in lst]
    all_railings = [e for lst in railings_by_storey.values() for e in lst]

    # 9. 结构图分幅对齐 -> 补齐柱 + 识别平法梁 + 默认板厚
    f1_frame = frames.get("F1")
    struct_info = detect_and_align_struct_views(doc_struct, f1_frame, storeys, spec)
    _write_json(odir / "struct_views.json", {
        "beam_plans": [
            {"view_id": p["view_id"], "target_storey_ids": p["target_storey_ids"], "titles": p["titles"][:3]}
            for p in struct_info["beam_plans"]
        ],
        "column_plans": [
            {"view_id": p["view_id"], "target_storey_ids": p["target_storey_ids"], "titles": p["titles"][:3]}
            for p in struct_info["column_plans"]
        ],
        "foundation_plans": [
            {"view_id": p["view_id"], "titles": p["titles"][:3]}
            for p in struct_info["foundation_plans"]
        ],
        "default_slab_thickness_mm": struct_info["default_slab_thickness_mm"],
        "foundation_top_z_mm": struct_info.get("foundation_top_z_mm"),
        "is_raft_foundation": struct_info.get("is_raft_foundation", False),
        "raft_thickness_mm": struct_info.get("raft_thickness_mm", 600.0),
        "beam_struct_drop_mm": struct_info.get("beam_struct_drop_mm", 0.0),
        "warnings": struct_info["warnings"],
    })

    # 结构柱优先：若某楼层从已对齐的结构柱图检出 ≥4 根柱，直接采用结构柱（精度最高且无墙体填充误采）
    struct_cols_by_storey = detect_columns_from_struct(doc_struct, struct_info, storey_elev_map, columns_by_storey)
    final_columns_by_storey: dict[str, list[dict]] = {}
    all_sids_cols = set(columns_by_storey) | set(struct_cols_by_storey)
    for sid in sorted(all_sids_cols):
        scols = struct_cols_by_storey.get(sid, [])
        acols = columns_by_storey.get(sid, [])
        final_columns_by_storey[sid] = scols if len(scols) >= 4 else (acols if acols else scols)
    all_columns = [c for lst in final_columns_by_storey.values() for c in lst]
    columns_by_storey = final_columns_by_storey

    all_beams = detect_beams_from_struct(doc_struct, struct_info, storey_elev_map)
    beams_by_storey: dict[str, list[dict]] = {}
    for b in all_beams:
        beams_by_storey.setdefault(b["storey_id"], []).append(b)

    # 10. 通用建筑主包络过滤（清零飘出主楼外的大样杂墙/杂柱/杂梁/杂梯/杂栏杆）
    rebound_hosts = 0
    rebound_rail_hosts = 0
    main_env = _build_main_building_envelope(f1_frame, walls_by_storey)
    if main_env is not None:
        walls_by_storey = {
            sid: _filter_elements_by_envelope(lst, main_env)
            for sid, lst in walls_by_storey.items()
        }
        all_walls = [w for lst in walls_by_storey.values() for w in lst]
        columns_by_storey = {
            sid: _filter_elements_by_envelope(lst, main_env)
            for sid, lst in columns_by_storey.items()
        }
        all_beams = _filter_elements_by_envelope(all_beams, main_env)
        beams_by_storey = {}
        for b in all_beams:
            beams_by_storey.setdefault(b["storey_id"], []).append(b)
        all_stairs = _filter_elements_by_envelope(all_stairs, main_env)
        all_railings = _filter_elements_by_envelope(all_railings, main_env)
        all_openings = _filter_elements_by_envelope(all_openings, main_env)
        all_curtains = _filter_elements_by_envelope(all_curtains, main_env)
        roof_parapet_walls = _filter_elements_by_envelope(roof_parapet_walls, main_env)
        stairwells_by_storey = {
            sid: [w for w in ws if w.is_valid and main_env.contains(w.centroid)]
            for sid, ws in stairwells_by_storey.items()
        }

    # 包络过滤后二次确认门窗宿主重绑定，确保零悬空引用
    rebound_hosts = _rebind_opening_hosts(all_openings, all_walls)
    valid_host_ids = {w["element_id"] for w in all_walls} | {o["element_id"] for o in all_openings}
    for r in all_railings:
        if r.get("host_id") and r["host_id"] not in valid_host_ids:
            r["host_id"] = None
            rebound_rail_hosts += 1

    # 10.5 通用柱 Z 轴延伸（底：基础顶标高；顶：仅确认为坡屋面时才按屋面高程曲面延伸）
    col_non_roof_sids = sorted(
        [s for s in storey_elev_map if s != "RF" and columns_by_storey.get(s)],
        key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]),
    )
    top_eave_z = float(storey_elev_map[col_non_roof_sids[-1]]["z_top_mm"]) if col_non_roof_sids else 0.0
    roof_spot_pts = _extract_roof_spot_elevations(doc_arch, views, frames, top_eave_z)
    roof_lines = _extract_roof_skeleton_lines(doc_arch, views, frames)
    is_pitched_roof = _is_pitched_roof_building(
        doc_arch, doc_struct, views, roof_spot_pts, top_eave_z, roof_lines_mm=roof_lines
    )
    f_top_z = struct_info.get("foundation_top_z_mm")
    extend_columns_z_extents(
        columns_by_storey,
        storey_elev_map,
        foundation_top_z_mm=f_top_z,
        roof_spot_pts_mm=(roof_spot_pts if is_pitched_roof else []),
    )
    all_columns = [c for lst in columns_by_storey.values() for c in lst]

    # 10.6 筏板基础建筑：最低层贴地墙向下延伸至筏板顶标高（独基+地梁建筑保持原位不动）
    if struct_info.get("is_raft_foundation") and f_top_z is not None and walls_by_storey:
        wall_sids_sorted = sorted(
            [s for s in walls_by_storey if s in storey_elev_map],
            key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]),
        )
        if wall_sids_sorted:
            low_sid = wall_sids_sorted[0]
            low_z = float(storey_elev_map[low_sid]["z_bottom_mm"])
            if float(f_top_z) < low_z - 50.0:
                for w in walls_by_storey[low_sid]:
                    if abs(float(w["z_bottom_mm"]) - low_z) <= 50.0:
                        w["z_bottom_mm"] = round(float(f_top_z), 2)
                        w.setdefault("provenance", {})["z_bottom_extended_to_raft"] = round(float(f_top_z), 1)
    if roof_parapet_walls and not is_pitched_roof:
        all_walls = all_walls + roof_parapet_walls

    # 11. 生成扣楼梯井洞口的楼板、屋顶盖板（含 3D 坡屋面与出屋面小屋面）与结构基础
    slab_thick = float(struct_info.get("default_slab_thickness_mm", 120.0))
    all_slabs = build_approx_slabs_from_walls(
        walls_by_storey,
        storey_elev_map,
        slab_thickness_mm=slab_thick,
        columns_by_storey=columns_by_storey,
        stairwells_by_storey=stairwells_by_storey,
        struct_info=struct_info,
        doc_struct=doc_struct,
        beams_by_storey=beams_by_storey,
        roof_spot_pts_mm=roof_spot_pts,
        is_pitched_roof=is_pitched_roof,
        top_eave_z_mm=top_eave_z,
        roof_lines_mm=(roof_lines if is_pitched_roof else []),
    )

    all_elements = (
        all_walls
        + all_columns
        + all_beams
        + all_slabs
        + all_openings
        + all_curtains
        + all_stairs
        + all_railings
    )
    # 统一补齐 P08 溯源字段并执行只读前置体检
    normalize_provenance_for_p08(all_elements)
    p08_audit = audit_batch_with_p08(all_elements, storeys)
    p08_audit["rebound_opening_hosts"] = rebound_hosts
    p08_audit["rebound_railing_hosts"] = rebound_rail_hosts

    _write_json(odir / "parts_v01.json", {
        "case_id": case_id,
        "version": "v1.0",
        "elements": all_elements,
    })
    _write_json(odir / "debug_f1_raw_wall_segs.json", raw_wall_segs_f1)

    # 11. 导出合规 IFC4（毫米单位，闭合 Body 几何）
    ifc_path = odir / f"{case_id}.ifc"
    export_summary = export_elements_to_ifc(
        elements=all_elements,
        storeys=storeys,
        out_ifc_path=ifc_path,
        project_name=f"CAD2BIM_v09_{case_id}",
    )

    # 12. 独立几何回读校验
    verify_report = verify_ifc_independent(ifc_path, expected_count=len(all_elements))
    _write_json(odir / "verify_readback.json", verify_report)

    elapsed_s = round(time.perf_counter() - t0, 2)
    alignment_summary = {
        vid: {
            "alignment_mode": fr.get("alignment_mode", "spec_direct"),
            "shared_axis_max_err_mm": fr.get("shared_axis_max_err_mm", 0.0),
            "spacing_max_abs_err_mm": max(
                (abs(sc["error_mm"]) for sc in fr.get("spacing_checks", [])),
                default=0.0,
            ),
            "spacing_all_ok_10mm": all(sc["ok_10mm"] for sc in fr.get("spacing_checks", [])),
        }
        for vid, fr in frames.items()
    }
    category_counts = {
        "wall": len(all_walls),
        "column": len(all_columns),
        "beam": len(all_beams),
        "slab": len(all_slabs),
        "door": sum(1 for e in all_openings if e["category"] == "door"),
        "window": sum(1 for e in all_openings if e["category"] == "window") + len(all_curtains),
        "stair": len(all_stairs),
        "railing": len(all_railings),
    }
    elevation_source = elevations[0].get("source_type", "unknown") if elevations else "none"
    summary = {
        "case_id": case_id,
        "version": "v0.9",
        "elapsed_seconds": elapsed_s,
        "views_detected": [v["view_id"] for v in views],
        "storeys": storeys,
        "elevation_source": elevation_source,
        "alignment_summary": alignment_summary,
        "category_counts": category_counts,
        "f1_origin_dxf_mm": frames.get("F1", {}).get("origin_dxf_mm"),
        "f1_spacing_checks": frames.get("F1", {}).get("spacing_checks", []),
        "export_summary": export_summary,
        "p08_audit": p08_audit,
        "decisions_status": decisions_res["status"],
        "decisions_choices_count": len(decisions_res["choices"]),
        "verify_readback": {
            "valid_element_count": verify_report["valid_element_count"],
            "failed_element_count": verify_report["failed_element_count"],
            "count_matches_expected": verify_report["count_matches_expected"],
            "total_watertight_volume_m3": verify_report["total_watertight_volume_m3"],
            "global_bbox_min_mm": verify_report["global_bbox_min_mm"],
            "global_bbox_max_mm": verify_report["global_bbox_max_mm"],
        },
        "ifc_path": str(ifc_path),
    }
    _write_json(odir / "pipeline_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="CAD2BIM v0.5 八类全构件端到端程序（严禁读取 reference.ifc）")
    parser.add_argument("--case-dir", required=True, help="单题目录（含 input/ 和 instruction.md）")
    parser.add_argument("--out-dir", required=True, help="中间产物与输出 IFC 目录")
    args = parser.parse_args()
    summary = run_pipeline_v01(args.case_dir, args.out_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
