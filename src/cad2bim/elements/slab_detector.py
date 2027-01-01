# -*- coding: utf-8 -*-
"""
楼板、屋面板与基础生成模块（v0.2：融合柱墙外框 + 扣楼梯井洞口 + 结构基础承台）。
"""

from __future__ import annotations

import math
import re

import numpy as np
from scipy.spatial import Delaunay
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points, polygonize, unary_union

from cad2bim.agent.slab_elevation_resolver import SurfaceRole, resolve_slab_zone_z
from cad2bim.geo.grid_aligner import apply_transform_2d
from cad2bim.views.dxf_utils import (
    decode_dxf_escapes,
    decode_layer_name,
    get_text_anchor_xy,
    get_text_content,
    iter_filtered_entities,
    resolve_entity_handle_and_path,
)
from cad2bim.views.plan_splitter import _FLOOR_TOKEN_EXT, _parse_floor_num_ext

_FOOTING_BLOCK_NAME_RE = re.compile(r"^(?:CT|DJ|J-|JC|ZJ|独基|承台)", re.IGNORECASE)
_FOOTING_MARK_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])((?:CT|DJ|JC|ZJ|J)-?\d+[A-Za-z]?)(?![A-Za-z0-9])", re.IGNORECASE)
_FOOTING_INLINE_THK_RE = re.compile(
    r"(?<![A-Za-z0-9])((?:CT|DJ|JC|ZJ|J)-?\d+[A-Za-z]?)\s*[,，\s]\s*(?:[hH]\s*=\s*)?(\d{3,4})(?:\s*(?:mm|MM))?(?!\s*[xX×\*]|\d)",
    re.IGNORECASE,
)
_FOOTING_DIM_RE = re.compile(r"(?<!\d)(\d{3,5})\s*[xX×\*]\s*(\d{3,5})(?!\d)")
_FOOTING_H_RE = re.compile(r"(?:[hH]\s*=\s*|厚(?:度)?(?:为)?\s*)(\d{3,4})\s*(?:mm|MM)?\b")
_FOOTING_DEFAULT_MARK_RE = re.compile(
    r"未注明(?:的)?(?:承台|独基|独立基础)均为\s*((?:CT|DJ|JC|ZJ|J)-?\d+[A-Za-z]?)",
    re.IGNORECASE,
)
_FOOTING_SCHED_HEADER_RE = re.compile(r"(?:承台|独立基础|桩承台|基础)(?:尺寸|配筋|大样)?表")
_DETAIL_SCALE_RE = re.compile(r"^1\s*[:：]\s*(?:10|15|20|25|30|40|50|60|75|100)$")
_STANDALONE_FOOTING_MARK_RE = re.compile(r"^\s*((?:CT|DJ|JC|ZJ|J)-?\d+[A-Za-z]?)\s*$", re.IGNORECASE)
_STANDALONE_NEG_ELEV_M_RE = re.compile(r"^\s*[−\-]\s*(\d+\.\d{2,3})\s*[mM米]?\s*$")
_TOP_NEG_ELEV_M_RE = re.compile(
    r"^\s*(?:(?:承台|独基|基础)?顶(?:面)?(?:标高)?\s*[=:：]?\s*)[−\-]\s*(\d+\.\d{2,3})\s*[mM米]?\s*$"
)
_DROP_EXPLICIT_REL_ELEV_RE = re.compile(r"(?:[hH]\s*-\s*|[\(（]\s*-\s*)(0\.\d{2,3})\s*[mM米]?[\)）]?")
_DROP_BARE_NEG_ELEV_RE = re.compile(r"(?<![\dA-Za-z\(（])-\s*(0\.\d{2,3})\s*[mM米]?")
_DROP_MM_RE = re.compile(r"(?:降板|板面降|标高降)\s*(\d{2,3})\s*(?:mm|MM)?")
_STOREY_CN_RE = re.compile(rf"({_FLOOR_TOKEN_EXT})\s*层")


def _is_foundation_layer(layer_name: str) -> bool:
    dec = decode_layer_name(layer_name)
    u = dec.upper()
    if any(s in u for s in ("TEXT", "DIM", "REIN", "LABEL", "HATCH")):
        return False
    if any(s in dec for s in ("文字", "标注", "说明", "填充", "垫层")):
        return False
    return (
        any(k in u for k in ("FOUN", "FOOT", "PILE", "CTSLAB", "BASE-JZ", "BASE-DJ", "BASE-CT"))
        or bool(re.search(r"(?:^|[-_])(?:CT|DJ|JC)(?:$|[-_])", u))
        or any(k in dec for k in ("基础", "承台", "独基", "桩基"))
    )


def _is_slab_hole_layer(layer_name: str) -> bool:
    dec = decode_layer_name(layer_name)
    u = dec.upper()
    if any(s in u for s in ("TEXT", "DIM", "LABEL")):
        return False
    if any(s in dec for s in ("文字", "标注", "说明", "门洞", "窗洞", "墙洞")):
        return False
    return ("HOLE" in u) or any(k in dec for k in ("板洞", "楼板洞", "洞口"))


def _extract_polys(geom) -> list[Polygon]:
    """递归提取任意 Shapely 几何体中的有效非空 Polygon 列表。"""
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom] if (geom.is_valid and geom.area > 0.0) else []
    out: list[Polygon] = []
    for sub in getattr(geom, "geoms", ()):
        out.extend(_extract_polys(sub))
    return out


def _hatch_to_polygons(hatch_ent) -> list[Polygon]:
    """将 DXF HATCH 的 PolylinePath / EdgePath 边界还原为有效 Shapely Polygon 列表。"""
    polys: list[Polygon] = []
    try:
        paths = list(hatch_ent.paths)
    except Exception:
        return []
    for path in paths:
        pts: list[tuple[float, float]] = []
        if hasattr(path, "vertices") and path.vertices:
            for v in path.vertices:
                pts.append((float(v[0]), float(v[1])))
        elif hasattr(path, "edges") and path.edges:
            for ed in path.edges:
                if hasattr(ed, "start") and hasattr(ed, "end"):
                    sx, sy = float(ed.start[0]), float(ed.start[1])
                    ex, ey = float(ed.end[0]), float(ed.end[1])
                    if not pts or math.hypot(pts[-1][0] - sx, pts[-1][1] - sy) > 1.0:
                        pts.append((sx, sy))
                    pts.append((ex, ey))
                elif hasattr(ed, "center") and hasattr(ed, "radius"):
                    cx, cy = float(ed.center[0]), float(ed.center[1])
                    r = float(ed.radius)
                    a0 = math.radians(float(getattr(ed, "start_angle", 0.0)))
                    a1 = math.radians(float(getattr(ed, "end_angle", 360.0)))
                    if a1 <= a0:
                        a1 += 2.0 * math.pi
                    steps = max(8, int(abs(a1 - a0) / (math.pi / 12.0)))
                    for k in range(steps + 1):
                        ang = a0 + (a1 - a0) * (k / steps)
                        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
        if len(pts) < 3:
            continue
        try:
            pg = Polygon(pts).buffer(0)
        except Exception:
            continue
        polys.extend(_extract_polys(pg))
    return polys


def _normalize_footing_mark(mark: str) -> str:
    """将 CT01 / CT-1 / CT1 或 DJ-01 / DJ1 规范化为统一大写键，兼容连字符与前导零差异。"""
    s = re.sub(r"[\s\-]+", "", str(mark or "")).upper()
    m = re.match(r"^([A-Z]+?)0*(\d+[A-Z]?)$", s)
    if m:
        return f"{m.group(1)}{m.group(2)}"
    return s


def _is_non_footing_contour_layer(layer_name: str) -> bool:
    dec = decode_layer_name(layer_name)
    u = dec.upper().strip()
    if u in ("0", "DEFPOINTS"):
        return True
    if any(k in u for k in ("TK", "FRAME", "TITLE", "AXIS", "GRID", "DIM", "REIN", "TEXT", "COL", "WALL", "WINDOW", "DOOR", "HATCH", "BEAM", "SLAB", "STAIR")):
        return True
    if any(k in dec for k in ("图框", "轴", "标注", "文字", "钢筋", "柱", "墙", "门", "窗", "说明", "垫层", "填充", "梁", "楼板", "楼梯")):
        return True
    return False


def _parse_foundation_schedule(doc_struct) -> tuple[dict[str, dict], str | None]:
    """
    通道 4：解析基础/承台表（承台表 / 独立基础表 / 基础表）、行内标注（CT01,1000）及
    默认承台条款（未注明承台均为CT1）。返回 `(schedule_by_norm_mark, default_norm_mark)`。
    """
    if doc_struct is None:
        return {}, None
    texts: list[tuple[float, float, str, str | None, float]] = []
    header_pts: list[tuple[float, float]] = []
    for ent in doc_struct.modelspace().query("TEXT MTEXT"):
        t = get_text_content(ent)
        if not t:
            continue
        tx, ty = get_text_anchor_xy(ent)
        h, _ = resolve_entity_handle_and_path(ent)
        et = ent.dxftype()
        th = float(ent.dxf.get("height", 0.0) or 0.0) if et == "TEXT" else float(ent.dxf.get("char_height", 0.0) or 0.0)
        texts.append((tx, ty, t, h, th))
        if len(t) <= 32 and _FOOTING_SCHED_HEADER_RE.search(t):
            header_pts.append((tx, ty))

    # 扫描被引用说明块内的未注明承台默认条款与表项
    ref_blks = {
        str(ins.dxf.get("name", "") or "")
        for ins in doc_struct.modelspace().query("INSERT")
        if str(ins.dxf.get("name", "") or "") and not str(ins.dxf.get("name", "")).startswith("*")
    }
    blk_texts: list[str] = []
    for bn in sorted(ref_blks):
        try:
            blk = doc_struct.blocks.get(bn)
        except Exception:
            continue
        if blk is None:
            continue
        for ent in blk:
            if ent.dxftype() in ("TEXT", "MTEXT"):
                t = get_text_content(ent)
                if t and any(k in t for k in ("承台", "独基", "独立基础", "CT", "DJ")):
                    blk_texts.append(t)

    schedule: dict[str, dict] = {}
    default_mark: str | None = None

    def _upsert(
        mark_raw: str,
        *,
        width_mm: float | None = None,
        length_mm: float | None = None,
        thk_mm: float | None = None,
        raw: str = "",
        handle: str | None = None,
        priority: int = 1,
    ) -> None:
        key = _normalize_footing_mark(mark_raw)
        if not key:
            return
        rec = schedule.setdefault(key, {"mark": mark_raw.upper()})
        if width_mm is not None and 400.0 <= width_mm <= 15000.0:
            if priority >= int(rec.get("_dim_prio", 0)):
                rec["width_mm"] = float(width_mm)
                rec["_dim_prio"] = priority
        if length_mm is not None and 400.0 <= length_mm <= 15000.0:
            if priority >= int(rec.get("_dim_prio", 0)):
                rec["length_mm"] = float(length_mm)
                rec["_dim_prio"] = priority
        if thk_mm is not None and 250.0 <= thk_mm <= 3000.0:
            if priority > int(rec.get("_thk_prio", 0)) or (
                priority == int(rec.get("_thk_prio", 0)) and "thickness_mm" not in rec
            ):
                rec["thickness_mm"] = float(thk_mm)
                rec["_thk_prio"] = priority
        if raw and ("raw_text" not in rec or priority > int(rec.get("_raw_prio", 0))):
            rec["raw_text"] = raw[:120]
            rec["_raw_prio"] = priority
        if handle:
            rec.setdefault("handles", [])
            if handle not in rec["handles"]:
                rec["handles"].append(handle)

    # 1. 默认条款 + 单图元行内标注（如 CT01,1000 或 CT1 1200x1200 h=800），优先级 2
    for _, _, t, h, _ in texts:
        m_def = _FOOTING_DEFAULT_MARK_RE.search(t)
        if m_def and default_mark is None:
            default_mark = _normalize_footing_mark(m_def.group(1))
        m_inl = _FOOTING_INLINE_THK_RE.search(t)
        if m_inl:
            _upsert(m_inl.group(1), thk_mm=float(m_inl.group(2)), raw=t, handle=h, priority=2)
        m_mk = _FOOTING_MARK_TOKEN_RE.search(t)
        if m_mk:
            mk = m_mk.group(1)
            md = _FOOTING_DIM_RE.search(t)
            mh = _FOOTING_H_RE.search(t)
            if md or mh:
                _upsert(
                    mk,
                    width_mm=float(md.group(1)) if md else None,
                    length_mm=float(md.group(2)) if md else None,
                    thk_mm=float(mh.group(1)) if mh else None,
                    raw=t,
                    handle=h,
                    priority=2,
                )
    for bt in blk_texts:
        m_def = _FOOTING_DEFAULT_MARK_RE.search(bt)
        if m_def and default_mark is None:
            default_mark = _normalize_footing_mark(m_def.group(1))

    # 2. 同行表格解析（严控 Y 容差 <= 150 mm 与 X 间距 <= 6000 mm，遇第二承台编号自动切分，
    #    表头邻近行优先级 3，非表头行优先级 1 且绝不覆盖高优先级结果）
    if texts:
        ordered = sorted(texts, key=lambda it: (it[1], it[0]))
        rows: list[list[tuple[float, float, str, str | None, float]]] = []
        for it in ordered:
            if rows:
                ref_y = rows[-1][0][1]
                ref_th = rows[-1][0][4]
                y_tol = min(150.0, max(60.0, 0.5 * ref_th)) if ref_th > 0.0 else 150.0
                if abs(it[1] - ref_y) <= y_tol:
                    rows[-1].append(it)
                    continue
            rows.append([it])

        for row in rows:
            row.sort(key=lambda it: it[0])
            segs: list[list[tuple[float, float, str, str | None, float]]] = []
            for it in row:
                if segs and (it[0] - segs[-1][-1][0]) <= 6000.0:
                    segs[-1].append(it)
                else:
                    segs.append([it])
            for seg in segs:
                if len(seg) < 2:
                    continue
                # 同一水平段内若出现多个承台编号，按新编号切分防止串行污染
                sub_entries: list[list[tuple[float, float, str, str | None, float]]] = []
                for cell in seg:
                    has_mark = bool(_FOOTING_MARK_TOKEN_RE.search(cell[2]))
                    if has_mark and sub_entries and any(_FOOTING_MARK_TOKEN_RE.search(c[2]) for c in sub_entries[-1]):
                        sub_entries.append([cell])
                    elif sub_entries:
                        sub_entries[-1].append(cell)
                    else:
                        sub_entries.append([cell])
                for sub in sub_entries:
                    if len(sub) < 2:
                        continue
                    joined = " ".join(it[2] for it in sub)
                    m_mk = _FOOTING_MARK_TOKEN_RE.search(joined)
                    if not m_mk:
                        continue
                    mk = m_mk.group(1)
                    md = _FOOTING_DIM_RE.search(joined)
                    mh = _FOOTING_H_RE.search(joined)
                    if not (md or mh):
                        continue
                    rx, ry = sub[0][0], sub[0][1]
                    near_header = any(
                        abs(rx - hx) <= 15000.0 and -25000.0 <= (ry - hy) <= 3000.0
                        for hx, hy in header_pts
                    )
                    if not near_header and not _FOOTING_MARK_TOKEN_RE.match(sub[0][2].strip()):
                        continue
                    prio = 3 if near_header else 1
                    hs = [it[3] for it in sub if it[3]]
                    _upsert(
                        mk,
                        width_mm=float(md.group(1)) if md else None,
                        length_mm=float(md.group(2)) if md else None,
                        thk_mm=float(mh.group(1)) if mh else None,
                        raw=joined,
                        handle=hs[0] if hs else None,
                        priority=prio,
                    )

    for rec in schedule.values():
        rec.pop("_dim_prio", None)
        rec.pop("_thk_prio", None)
        rec.pop("_raw_prio", None)

    return schedule, default_mark


def _parse_footing_section_details(doc_struct) -> dict[str, dict]:
    """
    通用解析基础详图剖面中的竖向负标高对 `(z_bottom_mm, z_top_mm, thickness_mm)`：
    仅当独立基础编号文本（如 `DJ-1`、`CT-2`）右侧同行紧跟详图比例（`1:30`/`1:50` 等）
    或正下方紧跟比例构成剖面标题锚点，且其正上方对应详图单元内存在唯一的同列负标高对
    （`dx <= 400 mm`, `200 <= dy <= 5000 mm`, `250 <= dz <= 3000 mm`）时采纳；
    同单元冲突或同编号跨详图冲突时标记 `conflicted_marks` 并丢弃以防猜错。
    模型空间缺失详图时，继续扫描被引用非匿名 `INSERT` 包装图块（深度 <= 3，防环）。
    """
    if doc_struct is None:
        return {}
    marks: list[tuple[float, float, str, str, str | None]] = []
    scales: list[tuple[float, float, int]] = []
    neg_elevs: list[tuple[float, float, float, str | None]] = []
    blk_text_cache: dict[str, bool] = {}

    def _blk_has_detail_text(bname: str, visiting: frozenset[str] = frozenset(), depth: int = 0) -> bool:
        if bname in blk_text_cache:
            return blk_text_cache[bname]
        if not bname or bname.startswith("*") or bname in visiting or depth > 3:
            return False
        try:
            blk = doc_struct.blocks.get(bname)
        except Exception:
            blk_text_cache[bname] = False
            return False
        if blk is None:
            blk_text_cache[bname] = False
            return False
        next_v = visiting | {bname}
        found = False
        hit_cycle = False
        for bent in blk:
            bet = bent.dxftype()
            if bet in ("TEXT", "MTEXT"):
                bt = (get_text_content(bent) or "").strip()
                if bt and len(bt) <= 24 and (
                    _STANDALONE_FOOTING_MARK_RE.match(bt)
                    or _DETAIL_SCALE_RE.match(bt)
                    or _STANDALONE_NEG_ELEV_M_RE.match(bt)
                ):
                    found = True
                    break
            elif bet == "INSERT":
                sub_name = str(bent.dxf.get("name", "") or "")
                if not sub_name or sub_name.startswith("*"):
                    continue
                if sub_name in next_v or depth >= 3:
                    hit_cycle = True
                    continue
                if _blk_has_detail_text(sub_name, next_v, depth + 1):
                    found = True
                    break
        if found or not hit_cycle:
            blk_text_cache[bname] = found
        return found

    def _collect_tokens(
        container,
        *,
        include_inserts: bool,
        cur_path: tuple[str, ...] = (),
        depth: int = 0,
        active_blocks: frozenset[str] = frozenset(),
    ) -> None:
        for ent in container:
            et = ent.dxftype()
            if et in ("TEXT", "MTEXT"):
                t = get_text_content(ent)
                if not t or len(t) > 24:
                    continue
                tx, ty = get_text_anchor_xy(ent)
                s = t.strip()
                m_mk = _STANDALONE_FOOTING_MARK_RE.match(s)
                if m_mk:
                    raw_mk = m_mk.group(1).upper()
                    h, _ = resolve_entity_handle_and_path(ent, cur_path)
                    marks.append((tx, ty, _normalize_footing_mark(raw_mk), raw_mk, h))
                    continue
                if _DETAIL_SCALE_RE.match(s):
                    m_sc = re.search(r"(\d+)$", s)
                    scales.append((tx, ty, int(m_sc.group(1)) if m_sc else 50))
                    continue
                m_el = _STANDALONE_NEG_ELEV_M_RE.match(s)
                if m_el:
                    z_mm = -float(m_el.group(1)) * 1000.0
                    if -30000.0 <= z_mm <= -100.0:
                        h, _ = resolve_entity_handle_and_path(ent, cur_path)
                        neg_elevs.append((tx, ty, z_mm, h))
            elif include_inserts and et == "INSERT" and depth < 3:
                bname = str(ent.dxf.get("name", "") or "")
                if not bname or bname.startswith("*") or bname in active_blocks:
                    continue
                if not _blk_has_detail_text(bname):
                    continue
                ih, ipath = resolve_entity_handle_and_path(ent, cur_path)
                next_path = tuple(ipath) if ipath else ((*cur_path, ih) if ih else cur_path)
                try:
                    sub_ents = list(ent.virtual_entities())
                except Exception:
                    continue
                _collect_tokens(
                    sub_ents,
                    include_inserts=True,
                    cur_path=next_path,
                    depth=depth + 1,
                    active_blocks=active_blocks | {bname},
                )

    def _resolve_from_collected() -> dict[str, dict]:
        if not marks or not scales or len(neg_elevs) < 2:
            return {}

        # 仅保留右侧同行或正下方紧邻比例标注的详图标题锚点（排除平面编号）
        anchors: list[tuple[float, float, str, str, str | None, int]] = []
        for mx, my, mk_norm, raw_mk, mh in marks:
            best_sc: int | None = None
            best_d = math.inf
            for sx, sy, s_val in scales:
                is_right = 0.0 < (sx - mx) <= 6000.0 and abs(sy - my) <= 1000.0
                is_below = abs(sx - mx) <= 1500.0 and 0.0 < (my - sy) <= 2500.0
                if is_right or is_below:
                    d = math.hypot(sx - mx, sy - my)
                    if d < best_d:
                        best_d = d
                        best_sc = s_val
            if best_sc is not None:
                anchors.append((mx, my, mk_norm, raw_mk, mh, best_sc))
        if not anchors:
            return {}

        # 构造同列竖向标高对（每个底标高仅绑定其正上方最近的有效顶标高）
        elev_pairs: list[tuple[float, float, float, float, float, list[str]]] = []
        for i, (x1, y1, z1, h1) in enumerate(neg_elevs):
            best_j = None
            best_dy = math.inf
            for j, (x2, y2, z2, _h2) in enumerate(neg_elevs):
                if i == j or z2 <= z1:
                    continue
                dy = y2 - y1
                dz = z2 - z1
                if abs(x1 - x2) <= 400.0 and 200.0 <= dy <= 5000.0 and 250.0 <= dz <= 3000.0:
                    if dy < best_dy:
                        best_dy = dy
                        best_j = j
            if best_j is not None:
                x2, y2, z2, h2 = neg_elevs[best_j]
                hs = _clean_handles_list([h1, h2])
                elev_pairs.append((0.5 * (x1 + x2), y1, y2, z1, z2, hs))
        if not elev_pairs:
            return {}

        # 按行分组详图标题锚点（同列 X 间距 >= 8000 mm 且 Y 差 <= 15000 mm 归为同一行），划分互不重叠的上方剖面单元格
        anchors.sort(key=lambda a: (a[1], a[0]))
        rows: list[list[tuple[float, float, str, str, str | None, int]]] = []
        for anc in anchors:
            if (
                rows
                and abs(anc[1] - rows[-1][0][1]) <= 15000.0
                and all(abs(anc[0] - prev[0]) >= 8000.0 for prev in rows[-1])
            ):
                rows[-1].append(anc)
            else:
                rows.append([anc])
        for row in rows:
            row.sort(key=lambda a: a[0])

        row_ys = [sum(a[1] for a in r) / len(r) for r in rows]
        row_steps = [row_ys[k + 1] - row_ys[k] for k in range(len(row_ys) - 1) if row_ys[k + 1] > row_ys[k]]
        med_row_step = float(np.median(row_steps)) if row_steps else 0.0

        resolved_by_mark: dict[str, dict] = {}
        conflicted_marks: set[str] = set()
        for r_idx, row in enumerate(rows):
            row_max_y = max(a[1] for a in row)
            if r_idx + 1 < len(rows):
                next_row_min_y = min(a[1] for a in rows[r_idx + 1])
                y_hi_row = min(next_row_min_y - 1000.0, row_max_y + 30000.0)
            elif len(rows) >= 2 and med_row_step > 0.0:
                y_hi_row = row_max_y + min(max(12000.0, med_row_step - 1000.0), 30000.0)
            else:
                y_hi_row = None

            for c_idx, (ax, ay, mk_norm, raw_mk, mh, sc_val) in enumerate(row):
                if mk_norm in conflicted_marks:
                    continue
                y_lo = ay + 2000.0
                y_cap = max(12000.0, min(28000.0, 850.0 * float(sc_val)))
                y_hi = y_hi_row if y_hi_row is not None else (row_max_y + y_cap)
                if y_hi <= y_lo:
                    continue
                x_cap = max(8000.0, min(18000.0, 400.0 * float(sc_val)))
                x_lo = (
                    max(ax - 3000.0, 0.5 * (row[c_idx - 1][0] + ax))
                    if c_idx > 0
                    else (ax - 3000.0)
                )
                x_hi = (
                    min(row[c_idx + 1][0] - 3500.0, ax + x_cap)
                    if (c_idx + 1 < len(row))
                    else (ax + x_cap)
                )
                if x_hi <= x_lo:
                    continue
                hits = [p for p in elev_pairs if x_lo <= p[0] <= x_hi and y_lo <= p[1] <= y_hi]
                if not hits:
                    continue
                # 同一详图单元内多组标高对必须一致（容差 5 mm）；冲突时毒化 mark 防其他单元绕过
                z_sigs = {(round(p[3] / 5.0) * 5.0, round(p[4] / 5.0) * 5.0) for p in hits}
                if len(z_sigs) != 1:
                    resolved_by_mark.pop(mk_norm, None)
                    conflicted_marks.add(mk_norm)
                    continue
                zb_mm, zt_mm = float(hits[0][3]), float(hits[0][4])
                thk_mm = round(zt_mm - zb_mm, 2)
                det_hs = _clean_handles_list([mh] + hits[0][5])
                if mk_norm in resolved_by_mark:
                    prev = resolved_by_mark[mk_norm]
                    if abs(prev["z_bottom_mm"] - zb_mm) > 5.0 or abs(prev["z_top_mm"] - zt_mm) > 5.0:
                        del resolved_by_mark[mk_norm]
                        conflicted_marks.add(mk_norm)
                    continue
                resolved_by_mark[mk_norm] = {
                    "mark": raw_mk,
                    "z_bottom_mm": round(zb_mm, 2),
                    "z_top_mm": round(zt_mm, 2),
                    "thickness_mm": thk_mm,
                    "handles": det_hs,
                }
        return resolved_by_mark

    _collect_tokens(doc_struct.modelspace(), include_inserts=False)
    resolved = _resolve_from_collected()
    if resolved:
        return resolved

    # 模型空间未命中有效详图时，展开被引用非匿名 INSERT（深度 <= 3，防环）补扫包装图纸
    marks.clear()
    scales.clear()
    neg_elevs.clear()
    _collect_tokens(doc_struct.modelspace(), include_inserts=True)
    return _resolve_from_collected()


def _footing_in_bbox(poly: Polygon, bbox: list[float]) -> bool:
    x0, y0, x1, y1 = bbox
    c = poly.centroid
    return x0 <= c.x <= x1 and y0 <= c.y <= y1


def _is_valid_footing_poly(poly: Polygon) -> bool:
    if poly is None or poly.is_empty or not poly.is_valid:
        return False
    if not (160_000.0 <= poly.area <= 225_000_000.0):
        return False
    minx, miny, maxx, maxy = poly.bounds
    w, h = maxx - minx, maxy - miny
    if min(w, h) < 400.0 or max(w, h) > 15000.0:
        return False
    try:
        mrr_area = float(poly.minimum_rotated_rectangle.area)
        if mrr_area > 0.0 and (poly.area / mrr_area) < 0.45:
            return False
    except Exception:
        pass
    return True


_RAFT_OUTLINE_LAYER_KWS = ("筏板", "RAFT", "基础", "FDN", "JCB", "BASESLAB", "DIBAN")
_RAFT_EXCLUDED_LAYER_KWS = ("ZS-FR", "FRAME", "TK", "图框", "DIM", "AXIS", "GRID", "TEXT", "REIN", "大样", "标注", "轴", "DETAIL", "LINK")


def _extract_raft_outline_from_struct(
    doc_struct,
    struct_info: dict | None,
    ref_footprint_geom: Polygon | None,
) -> tuple[Polygon | None, list[str]]:
    """
    从已对齐的结构基础平面图提取真实闭合筏板外轮廓（Tier-1 显式几何）：
    - 优先采纳明确位于筏板/基础图层（如 `筏板`、`RAFT`、`JCB`、`FDN`）的闭合多段线；
    - 严禁误取图框线（如 `ZS-FR-LINE`）或局部承台/详图小框，强制要求面积在底层参考包络的
      `0.60x..2.20x` 之间且与参考包络双向重叠合理（覆盖参考 `>= 0.70` 且自身重叠 `>= 0.55`）。
    """
    if doc_struct is None or not struct_info or ref_footprint_geom is None or ref_footprint_geom.is_empty:
        return None, []
    f_plans = struct_info.get("foundation_plans") or []
    if not f_plans:
        return None, []
    ref_area = float(ref_footprint_geom.area)
    if ref_area < 1_000_000.0:
        return None, []
    ref_buf = ref_footprint_geom.buffer(600.0, join_style=2)

    candidates: list[tuple[int, float, Polygon, list[str]]] = []
    msp = doc_struct.modelspace()

    for fp in f_plans:
        mat = (fp.get("frame") or {}).get("transform_2d")
        bbox = fp.get("bbox_mm")
        if not mat or not bbox or len(bbox) < 4:
            continue
        bx0, by0, bx1, by1 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))

        for ent in msp:
            et = ent.dxftype()
            if et not in ("LWPOLYLINE", "POLYLINE"):
                continue
            raw_ly = str(ent.dxf.get("layer", "") or "")
            dly = decode_layer_name(raw_ly)
            u_ly = dly.upper()
            if any(ek in u_ly or ek in dly for ek in _RAFT_EXCLUDED_LAYER_KWS):
                continue
            try:
                pts_raw = (
                    [(float(p[0]), float(p[1])) for p in ent.get_points("xy")]
                    if et == "LWPOLYLINE"
                    else [(float(p.x), float(p.y)) for p in ent.points()]
                )
            except Exception:
                continue
            if len(pts_raw) < 4:
                continue
            is_closed = bool(getattr(ent, "closed", False)) or (
                math.hypot(pts_raw[0][0] - pts_raw[-1][0], pts_raw[0][1] - pts_raw[-1][1]) <= 50.0
            )
            if not is_closed:
                continue
            if not any(bx0 <= px <= bx1 and by0 <= py <= by1 for px, py in pts_raw):
                continue
            gpts = [apply_transform_2d(p, mat) for p in pts_raw]
            try:
                poly = Polygon(gpts).buffer(0)
            except Exception:
                continue
            polys = [p for p in _extract_polys(poly) if p.area >= 0.60 * ref_area]
            if not polys:
                continue
            cand = max(polys, key=lambda p: p.area)
            if cand.area > 2.20 * ref_area:
                continue
            ov_ref = cand.intersection(ref_footprint_geom).area / ref_area
            ov_self = cand.intersection(ref_buf).area / cand.area
            if ov_ref < 0.70 or ov_self < 0.55:
                continue
            is_raft_layer = 1 if any(rk in u_ly or rk in dly for rk in _RAFT_OUTLINE_LAYER_KWS) else 0
            # 非显式基础/筏板图层时要求与参考包络 IoU 更高，避免误取普通辅助框
            iou_buf = cand.intersection(ref_buf).area / max(1.0, cand.union(ref_buf).area)
            if not is_raft_layer and iou_buf < 0.65:
                continue
            hdl, _ = resolve_entity_handle_and_path(ent)
            candidates.append((is_raft_layer, iou_buf, cand, _clean_handles_list([hdl])))

    if not candidates:
        return None, []
    candidates.sort(key=lambda it: (it[0], it[1]), reverse=True)
    _, _, best_poly, best_hs = candidates[0]
    return best_poly, best_hs


def _extract_footings_from_struct(
    doc_struct,
    struct_info: dict | None,
    lowest_storey_id: str,
    lowest_storey_name: str,
    lowest_z_mm: float,
    slab_thickness_mm: float,
    b1_footprint: Polygon | None = None,
    f1_z_mm: float = 0.0,
    held_out: list[dict] | None = None,
) -> list[dict]:
    """
    四通道从结构基础平面图提取真实基础轮廓（全面支持 MIF 解码图层）：
    1. 封闭 `LWPOLYLINE` / `POLYLINE`（含块内展开）；
    2. 基础 `INSERT` 图块（块名 `CT*`/`DJ*`/`J-*`/`JC*` 或位于基础图层，展开虚拟图元并继承真实句柄）；
    3. 基础图层松散 `LINE` 经 `shapely.ops.polygonize()` 闭环成面（过滤 400..15000 mm）；
    4. 基础/承台表（`承台表`/`独立基础表`/`基础表` + `未注明承台均为CT1`）反查厚度与编号。

    分阶基础（P1 反幻觉，参考只读 `geo/subroof.foundation()`）：
    - 面积降序，若后者被前者（容差 30 mm）完全包含且面积 < 85% => 上阶；
    - 自下而上累计层高（每阶 = 总厚 / 阶数，记录 `foundation_step_height_equal_split`），无重叠叠放；
    - 与已收录轮廓重叠 > 50% 但“上阶越出下阶” => 转入 held（`foundation_step_not_contained`）。
    """
    if doc_struct is None or not struct_info:
        return []
    f_plans = struct_info.get("foundation_plans") or []
    if not f_plans:
        return []

    plans = [
        p for p in f_plans
        if any(k in " ".join(p.get("titles", [])) for k in ("基础", "承台"))
    ]
    if not plans:
        return []

    schedule_by_mark, default_sched_mark = _parse_foundation_schedule(doc_struct)
    section_details_by_mark = _parse_footing_section_details(doc_struct)

    # 收集模型空间基础编号/厚度标注与独立/顶面负标高标注（供与候选基础按近邻匹配）
    plan_labels: list[tuple[float, float, str, float | None, str | None]] = []
    plan_elevs: list[tuple[float, float, float, bool, str | None]] = []
    for ent in doc_struct.modelspace().query("TEXT MTEXT"):
        t = get_text_content(ent)
        if not t or len(t) > 48:
            continue
        t_s = t.strip()
        m_el = _STANDALONE_NEG_ELEV_M_RE.match(t_s)
        is_top_elev = False
        if not m_el:
            m_el = _TOP_NEG_ELEV_M_RE.match(t_s)
            is_top_elev = m_el is not None
        if m_el:
            z_mm = -float(m_el.group(1)) * 1000.0
            if -30000.0 <= z_mm <= -100.0:
                tx, ty = get_text_anchor_xy(ent)
                th, _ = resolve_entity_handle_and_path(ent)
                plan_elevs.append((tx, ty, z_mm, is_top_elev, th))
            continue
        m_mk = _FOOTING_MARK_TOKEN_RE.search(t)
        if not m_mk:
            continue
        mk_norm = _normalize_footing_mark(m_mk.group(1))
        m_inl = _FOOTING_INLINE_THK_RE.search(t)
        m_h = _FOOTING_H_RE.search(t)
        thk_inline = (
            float(m_inl.group(2)) if m_inl
            else (float(m_h.group(1)) if m_h else None)
        )
        tx, ty = get_text_anchor_xy(ent)
        th, _ = resolve_entity_handle_and_path(ent)
        plan_labels.append((tx, ty, mk_norm, thk_inline, th))

    # 通道 1（封闭 LWPOLYLINE / POLYLINE，兼容 3 顶点闭合三角形承台）与通道 3（基础图层松散 LINE）
    f_lwpolys = []
    f_lines = []
    for e in iter_filtered_entities(doc_struct, _is_foundation_layer, min_hits=1):
        et = e.dxftype()
        if et == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in e.get_points()]
            is_closed_loop = (e.closed and len(pts) >= 3) or (
                len(pts) >= 4 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 10.0
            )
            if is_closed_loop:
                f_lwpolys.append((e, pts))
        elif et == "LINE":
            s, t = e.dxf.start, e.dxf.end
            ln = math.hypot(float(t.x) - float(s.x), float(t.y) - float(s.y))
            if 200.0 <= ln <= 20000.0:
                f_lines.append((e, (float(s.x), float(s.y)), (float(t.x), float(t.y))))
    for e in doc_struct.modelspace().query("POLYLINE"):
        if not _is_foundation_layer(e.dxf.layer):
            continue
        try:
            pts = [(float(v.dxf.location.x), float(v.dxf.location.y)) for v in e.vertices]
        except Exception:
            continue
        is_closed_loop = (getattr(e, "is_closed", False) and len(pts) >= 3) or (
            len(pts) >= 4 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 10.0
        )
        if is_closed_loop:
            f_lwpolys.append((e, pts))

    cands: list[dict] = []
    for plan in plans:
        mat = plan["frame"]["transform_2d"]
        bbox = plan["bbox_mm"]
        vid = plan["view_id"]

        # 通道 1：封闭多段线
        for ent, pts in f_lwpolys:
            mx = sum(p[0] for p in pts) / len(pts)
            my = sum(p[1] for p in pts) / len(pts)
            if not (bbox[0] <= mx <= bbox[2] and bbox[1] <= my <= bbox[3]):
                continue
            try:
                poly = Polygon([apply_transform_2d(p, mat) for p in pts]).buffer(0)
            except Exception:
                continue
            for pg in _extract_polys(poly):
                if not _is_valid_footing_poly(pg):
                    continue
                h, ipath = resolve_entity_handle_and_path(ent)
                cands.append({
                    "poly": pg,
                    "dxf_center": (mx, my),
                    "handles": [h] if h else [],
                    "handle": h,
                    "view_id": vid,
                    "insert_path": ipath,
                    "channel": "lwpolyline",
                    "block_mark": None,
                })

        # 通道 2：基础 INSERT 图块（CT* / DJ* / J-* / JC* 或位于基础图层）
        for ins in doc_struct.modelspace().query("INSERT"):
            ix, iy = float(ins.dxf.insert.x), float(ins.dxf.insert.y)
            if not (bbox[0] <= ix <= bbox[2] and bbox[1] <= iy <= bbox[3]):
                continue
            dec_bname = decode_layer_name(str(ins.dxf.get("name", "") or ""))
            is_f_blk = bool(_FOOTING_BLOCK_NAME_RE.match(dec_bname)) or _is_foundation_layer(ins.dxf.layer)
            if not is_f_blk:
                continue
            ins_h, ins_path = resolve_entity_handle_and_path(ins)
            base_path = tuple(ins_path) if ins_path else ((ins_h,) if ins_h else ())
            m_bmk = _FOOTING_MARK_TOKEN_RE.search(dec_bname)
            blk_mark = _normalize_footing_mark(m_bmk.group(1)) if m_bmk else None

            def _is_footing_block_child_skip_layer(child_ly: str) -> bool:
                dec_c = decode_layer_name(child_ly)
                u_c = dec_c.upper()
                if any(s in u_c for s in ("TEXT", "DIM", "REIN", "LABEL", "HATCH")):
                    return True
                if any(s in dec_c for s in ("文字", "标注", "说明", "填充", "垫层")):
                    return True
                return False

            def _walk_footing_block(ents, cur_path: tuple[str, ...], depth: int, out_polys: list, out_lines: list) -> None:
                for ce in ents:
                    cet = ce.dxftype()
                    if cet in ("LWPOLYLINE", "LINE") and _is_footing_block_child_skip_layer(ce.dxf.layer):
                        continue
                    ch, cpath = resolve_entity_handle_and_path(ce, cur_path)
                    if cet == "LWPOLYLINE":
                        cpts = [(float(p[0]), float(p[1])) for p in ce.get_points()]
                        is_closed_loop = (ce.closed and len(cpts) >= 3) or (
                            len(cpts) >= 4 and math.hypot(cpts[0][0] - cpts[-1][0], cpts[0][1] - cpts[-1][1]) <= 10.0
                        )
                        if is_closed_loop:
                            out_polys.append((cpts, ch or ins_h, cpath or list(cur_path)))
                    elif cet == "LINE":
                        cs, ct = ce.dxf.start, ce.dxf.end
                        if 200.0 <= math.hypot(float(ct.x) - float(cs.x), float(ct.y) - float(cs.y)) <= 20000.0:
                            out_lines.append(((float(cs.x), float(cs.y)), (float(ct.x), float(ct.y)), ch or ins_h, cpath or list(cur_path)))
                    elif cet == "INSERT" and depth < 2:
                        try:
                            sub_ents = list(ce.virtual_entities())
                        except Exception:
                            continue
                        next_p = (*cur_path, ch) if (ch and (not cur_path or cur_path[-1] != ch)) else cur_path
                        _walk_footing_block(sub_ents, next_p, depth + 1, out_polys, out_lines)

            try:
                v_ents = list(ins.virtual_entities())
            except Exception:
                v_ents = []
            blk_polys: list = []
            blk_lines: list = []
            _walk_footing_block(v_ents, base_path, 0, blk_polys, blk_lines)

            for cpts, ch, cpath in blk_polys:
                cmx = sum(p[0] for p in cpts) / len(cpts)
                cmy = sum(p[1] for p in cpts) / len(cpts)
                try:
                    pg_raw = Polygon([apply_transform_2d(p, mat) for p in cpts]).buffer(0)
                except Exception:
                    continue
                for pg in _extract_polys(pg_raw):
                    if not _is_valid_footing_poly(pg):
                        continue
                    hs = [x for x in dict.fromkeys([ch, ins_h]) if x]
                    cands.append({
                        "poly": pg,
                        "dxf_center": (cmx, cmy),
                        "handles": hs,
                        "handle": hs[0] if hs else None,
                        "view_id": vid,
                        "insert_path": cpath or ([ins_h] if ins_h else []),
                        "channel": "insert_block",
                        "block_mark": blk_mark,
                    })

            if blk_lines and not blk_polys:
                ls_pairs = [
                    (LineString([(round(p1[0], 0), round(p1[1], 0)), (round(p2[0], 0), round(p2[1], 0))]), lh)
                    for p1, p2, lh, _ in blk_lines
                ]
                for p_dxf in polygonize(unary_union([lp[0] for lp in ls_pairs])):
                    if not p_dxf.is_valid or p_dxf.area < 160_000.0:
                        continue
                    try:
                        pg_g = Polygon([apply_transform_2d((float(x), float(y)), mat) for x, y in list(p_dxf.exterior.coords)[:-1]]).buffer(0)
                    except Exception:
                        continue
                    for pg in _extract_polys(pg_g):
                        if not _is_valid_footing_poly(pg):
                            continue
                        hs = [x for x in dict.fromkeys([lh for lg, lh in ls_pairs if lh and lg.distance(p_dxf.exterior) <= 15.0] + ([ins_h] if ins_h else [])) if x][:8]
                        dc = p_dxf.centroid
                        cands.append({
                            "poly": pg,
                            "dxf_center": (float(dc.x), float(dc.y)),
                            "handles": hs,
                            "handle": hs[0] if hs else None,
                            "view_id": vid,
                            "insert_path": list(base_path),
                            "channel": "insert_block_lines",
                            "block_mark": blk_mark,
                        })

        # 通道 3：基础图层松散 LINE 经 polygonize 闭环成面
        view_line_items: list[tuple[LineString, str | None, list[str]]] = []
        for ent, p1, p2 in f_lines:
            mx, my = 0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])
            if not (bbox[0] <= mx <= bbox[2] and bbox[1] <= my <= bbox[3]):
                continue
            sp1 = (round(p1[0], 0), round(p1[1], 0))
            sp2 = (round(p2[0], 0), round(p2[1], 0))
            if math.hypot(sp2[0] - sp1[0], sp2[1] - sp1[1]) < 200.0:
                continue
            h, ipath = resolve_entity_handle_and_path(ent)
            view_line_items.append((LineString([sp1, sp2]), h, ipath))
        if len(view_line_items) >= 4:
            line_geoms = [it[0] for it in view_line_items]
            line_tree = STRtree(line_geoms)
            for p_dxf in polygonize(unary_union(line_geoms)):
                if not p_dxf.is_valid or p_dxf.area < 160_000.0:
                    continue
                try:
                    pg_g = Polygon([apply_transform_2d((float(x), float(y)), mat) for x, y in list(p_dxf.exterior.coords)[:-1]]).buffer(0)
                except Exception:
                    continue
                for pg in _extract_polys(pg_g):
                    if not _is_valid_footing_poly(pg):
                        continue
                    touch_hs: list[str] = []
                    touch_ipath: list[str] = []
                    ext_buf = p_dxf.exterior.buffer(15.0)
                    for idx_l in line_tree.query(ext_buf):
                        lg, lh, lip = view_line_items[int(idx_l)]
                        if lg.distance(p_dxf.exterior) <= 15.0:
                            if lh and lh not in touch_hs:
                                touch_hs.append(lh)
                            if not touch_ipath and lip:
                                touch_ipath = list(lip)
                    if not touch_hs:
                        continue
                    dc = p_dxf.centroid
                    cands.append({
                        "poly": pg,
                        "dxf_center": (float(dc.x), float(dc.y)),
                        "handles": touch_hs[:8],
                        "handle": touch_hs[0],
                        "view_id": vid,
                        "insert_path": touch_ipath,
                        "channel": "line_polygonize",
                        "block_mark": None,
                    })

        # 通道 5：通用标注锚定基础轮廓发现（兼容数字层/审计层且含首尾重合未闭合 5 点矩形的真实独立基础图）
        if sum(1 for c in cands if c.get("view_id") == vid) < 4:
            view_labels = [
                (lx, ly, mk_norm)
                for lx, ly, mk_norm, _, _ in plan_labels
                if bbox[0] <= lx <= bbox[2] and bbox[1] <= ly <= bbox[3]
            ]
            if len(view_labels) >= 2:
                raw_by_layer: dict[str, list[tuple[object, list[tuple[float, float]], Polygon, float, float]]] = {}
                matched_poly_count_by_layer: dict[str, int] = {}
                for ent in doc_struct.modelspace().query("LWPOLYLINE"):
                    ly = ent.dxf.layer
                    if _is_non_footing_contour_layer(ly):
                        continue
                    pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
                    is_closed_loop = (ent.closed and len(pts) >= 4) or (
                        len(pts) >= 4 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 10.0
                    )
                    if not is_closed_loop:
                        continue
                    mx = sum(p[0] for p in pts) / len(pts)
                    my = sum(p[1] for p in pts) / len(pts)
                    if not (bbox[0] <= mx <= bbox[2] and bbox[1] <= my <= bbox[3]):
                        continue
                    try:
                        pg_dxf = Polygon(pts).buffer(0)
                    except Exception:
                        continue
                    valid_dxf = [g for g in _extract_polys(pg_dxf) if _is_valid_footing_poly(g)]
                    if not valid_dxf:
                        continue
                    g_dxf = valid_dxf[0]
                    raw_by_layer.setdefault(ly, []).append((ent, pts, g_dxf, mx, my))
                    hit_buf = g_dxf.buffer(500.0)
                    # 要求同一图层至少有 2 个独立多边形各自命中基础标注，防单个大外框框住多标签误确认整层
                    if any(hit_buf.covers(Point(lx, ly_p)) for lx, ly_p, _mk in view_labels):
                        matched_poly_count_by_layer[ly] = matched_poly_count_by_layer.get(ly, 0) + 1
                confirmed_layers = [ly for ly, pcnt in matched_poly_count_by_layer.items() if pcnt >= 2]
                for ly in confirmed_layers:
                    for ent, pts, _g_dxf, mx, my in raw_by_layer.get(ly, ()):
                        try:
                            pg_g = Polygon([apply_transform_2d(p, mat) for p in pts]).buffer(0)
                        except Exception:
                            continue
                        for pg in _extract_polys(pg_g):
                            if not _is_valid_footing_poly(pg):
                                continue
                            h, ipath = resolve_entity_handle_and_path(ent)
                            cands.append({
                                "poly": pg,
                                "dxf_center": (mx, my),
                                "handles": [h] if h else [],
                                "handle": h,
                                "view_id": vid,
                                "insert_path": ipath,
                                "channel": "label_anchored_layer",
                                "block_mark": None,
                            })

    # 通道优先级：insert_block 带块编号时优先保留元信息，同时按面积降序做去重与分阶包含校验
    cands.sort(key=lambda c: (-c["poly"].area, 0 if c.get("block_mark") else 1))
    kept: list[dict] = []
    for c in cands:
        poly = c["poly"]
        parent = None
        skip = False
        for k in kept:
            kp = k["poly"]
            if not kp.intersects(poly):
                continue
            inter = kp.intersection(poly).area
            if inter / min(kp.area, poly.area) <= 0.5:
                continue
            if poly.area >= 0.85 * kp.area:
                # 近似重复轮廓：合并块编号与溯源句柄，不重复造件
                if not k.get("block_mark") and c.get("block_mark"):
                    k["block_mark"] = c["block_mark"]
                for h in c.get("handles") or []:
                    if h not in k["handles"]:
                        k["handles"].append(h)
                if not k.get("handle") and k["handles"]:
                    k["handle"] = k["handles"][0]
                skip = True
                break
            if kp.buffer(30.0).covers(poly):
                if parent is None or k["level"] + 1 > c.get("level", 0):
                    parent = k
                    c["level"] = k["level"] + 1
            else:
                skip = True
                if held_out is not None:
                    held_out.append({
                        "element_id": None,
                        "category": "slab",
                        "storey_id": lowest_storey_id,
                        "reason_code": "foundation_step_not_contained",
                        "evidence_summary": {
                            "view_id": c["view_id"],
                            "handles": list(c["handles"]),
                            "overlap_ratio_of_smaller": round(inter / min(kp.area, poly.area), 3),
                        },
                    })
                break
        if skip:
            continue
        c.setdefault("level", 0)
        c["root"] = (parent["root"] if parent else c)
        kept.append(c)

    # 按 root 分组，结合通道 4 承台表反查厚度，自下而上累计层高
    groups: dict[int, list[dict]] = {}
    for c in kept:
        groups.setdefault(id(c["root"]), []).append(c)

    found_top_z_spec = (struct_info or {}).get("foundation_top_z_mm")
    footings: list[dict] = []
    for _, grp in groups.items():
        root_cand = grp[0]["root"]
        root_poly = root_cand["poly"]
        if found_top_z_spec is not None and float(found_top_z_spec) < float(lowest_z_mm) - 100.0:
            z_top_all = float(found_top_z_spec)
        elif b1_footprint is not None and b1_footprint.intersects(root_poly):
            z_top_all = float(lowest_z_mm) - float(slab_thickness_mm)
        elif lowest_storey_id.startswith("B"):
            z_top_all = float(f1_z_mm) - 500.0
        else:
            z_top_all = float(lowest_z_mm) - float(slab_thickness_mm)

        # 通道 4 厚度反查：块名编号 -> 近邻平面标注 -> 基础详图剖面负标高对 -> 表内尺寸唯一匹配 -> 未注明默认承台编号
        rcx, rcy = root_cand["dxf_center"]
        rminx, rminy, rmaxx, rmaxy = root_poly.bounds
        half_diag = 0.5 * math.hypot(rmaxx - rminx, rmaxy - rminy)
        elev_radius = max(2200.0, half_diag + 800.0)
        near_bot_elevs = {
            round(ez, 0)
            for ex, ey, ez, is_top, _ in plan_elevs
            if not is_top and math.hypot(ex - rcx, ey - rcy) <= elev_radius
        }
        near_top_elevs = {
            round(ez, 0)
            for ex, ey, ez, is_top, _ in plan_elevs
            if is_top and math.hypot(ex - rcx, ey - rcy) <= elev_radius
        }
        elev_conflict = len(near_bot_elevs) > 1 or len(near_top_elevs) > 1
        plan_bot_elev_mm: float | None = (
            float(next(iter(near_bot_elevs))) if len(near_bot_elevs) == 1 else None
        )
        plan_top_elev_mm: float | None = (
            float(next(iter(near_top_elevs))) if len(near_top_elevs) == 1 else None
        )
        resolved_mark: str | None = next((c["block_mark"] for c in grp if c.get("block_mark")), None)
        resolved_thk: float | None = None
        thk_source: str | None = None
        section_detail_handles: list[str] = []
        exact_z_override: tuple[float, float] | None = None
        if resolved_mark and resolved_mark in schedule_by_mark and schedule_by_mark[resolved_mark].get("thickness_mm"):
            resolved_thk = float(schedule_by_mark[resolved_mark]["thickness_mm"])
            thk_source = "foundation_schedule"
        if resolved_thk is None:
            near_lbls = [
                (math.hypot(lx - rcx, ly - rcy), mk, inl_t)
                for lx, ly, mk, inl_t, _ in plan_labels
                if math.hypot(lx - rcx, ly - rcy) <= elev_radius
            ]
            near_lbls.sort(key=lambda it: it[0])
            for _, mk, inl_t in near_lbls:
                if resolved_mark is None:
                    resolved_mark = mk
                if inl_t is not None and 250.0 <= inl_t <= 3000.0:
                    resolved_thk = float(inl_t)
                    thk_source = "foundation_inline_label"
                    break
                if mk in schedule_by_mark and schedule_by_mark[mk].get("thickness_mm"):
                    resolved_thk = float(schedule_by_mark[mk]["thickness_mm"])
                    thk_source = "foundation_schedule"
                    break
        if resolved_thk is None and resolved_mark and resolved_mark in section_details_by_mark:
            det = section_details_by_mark[resolved_mark]
            det_zb = float(det["z_bottom_mm"])
            det_zt = float(det["z_top_mm"])
            det_thk = float(det["thickness_mm"])
            # 多区保护：近邻标高冲突（fail-closed）或平面底标高与详图底标高冲突时（避免裙房底标高误撞主楼顶标高），不串区覆盖厚度或标高
            if elev_conflict:
                contradicts_plan = True
            elif plan_top_elev_mm is not None and abs(plan_top_elev_mm - det_zt) > 20.0:
                contradicts_plan = True
            elif plan_bot_elev_mm is not None:
                matches_zb = abs(plan_bot_elev_mm - det_zb) <= 20.0
                matches_zt_with_spec = (
                    abs(plan_bot_elev_mm - det_zt) <= 20.0
                    and found_top_z_spec is not None
                    and plan_bot_elev_mm > float(found_top_z_spec) + 20.0
                    and abs((plan_bot_elev_mm - det_thk) - float(found_top_z_spec)) <= 20.0
                )
                contradicts_plan = not (matches_zb or matches_zt_with_spec)
            else:
                contradicts_plan = False
            if not contradicts_plan:
                resolved_thk = det_thk
                thk_source = "foundation_section_elev_pair"
                section_detail_handles = list(det.get("handles") or [])
                if det_zt < float(lowest_z_mm) - 100.0 and (
                    found_top_z_spec is None
                    or abs(det_zb - float(found_top_z_spec)) <= 20.0
                    or abs(det_zt - float(found_top_z_spec)) <= 20.0
                    or (plan_bot_elev_mm is not None and abs(plan_bot_elev_mm - det_zb) <= 20.0)
                    or (plan_top_elev_mm is not None and abs(plan_top_elev_mm - det_zt) <= 20.0)
                ):
                    exact_z_override = (det_zb, det_zt)
        if resolved_thk is None and schedule_by_mark:
            rw, rh = sorted([rmaxx - rminx, rmaxy - rminy])
            dim_matches = [
                (mk, rec)
                for mk, rec in schedule_by_mark.items()
                if rec.get("width_mm") and rec.get("length_mm") and rec.get("thickness_mm")
                and abs(min(rec["width_mm"], rec["length_mm"]) - rw) <= 50.0
                and abs(max(rec["width_mm"], rec["length_mm"]) - rh) <= 50.0
            ]
            if len(dim_matches) == 1:
                resolved_mark = resolved_mark or dim_matches[0][0]
                resolved_thk = float(dim_matches[0][1]["thickness_mm"])
                thk_source = "foundation_schedule_dim_match"
        if resolved_thk is None and default_sched_mark and default_sched_mark in schedule_by_mark:
            if schedule_by_mark[default_sched_mark].get("thickness_mm"):
                resolved_mark = resolved_mark or default_sched_mark
                resolved_thk = float(schedule_by_mark[default_sched_mark]["thickness_mm"])
                thk_source = "foundation_schedule_default_mark"

        if exact_z_override is not None:
            z_base, z_top_all = exact_z_override
            total_thk = float(z_top_all - z_base)
        else:
            total_thk = float(resolved_thk) if resolved_thk is not None else 600.0
            z_base = z_top_all - total_thk
        sorted_grp = sorted(grp, key=lambda g: g["level"])
        n_levels = max(int(c["level"]) for c in sorted_grp) + 1
        step_thk = total_thk / n_levels

        # 只读复用 Codex geo/subroof.py:foundation() 校验自下而上分阶包含性
        if n_levels > 1 and all(c["level"] == i for i, c in enumerate(sorted_grp)):
            from cad2bim.adapters.codex_bridge import validate_codex_stepped_foundation

            steps_in = [(c["poly"], step_thk, str(c["handle"] or "step")) for c in sorted_grp]
            ctx_f = {"sid": lowest_storey_id, "view": sorted_grp[0]["view_id"], "sheet": sorted_grp[0]["view_id"]}
            codex_steps = validate_codex_stepped_foundation(steps_in, z_base, ctx_f)
            if codex_steps is not None and len(codex_steps) == len(sorted_grp):
                for c, cs in zip(sorted_grp, codex_steps):
                    simp = c["poly"].simplify(10.0, preserve_topology=True)
                    coords = [[round(float(x), 2), round(float(y), 2)] for x, y in list(simp.exterior.coords)[:-1]]
                    if len(coords) < 3:
                        continue
                    reasons = ["foundation_step_height_equal_split"]
                    if resolved_thk is None:
                        reasons.append("foundation_thickness_default")
                    prov = {
                        "file": "structure.dxf",
                        "view_id": c["view_id"],
                        "handles": list(c["handles"]),
                        "source_type": "struct_stepped_foundation",
                        "footing_channel": c["channel"],
                        "codex_subroof_foundation": True,
                        "step_level": int(c["level"]),
                        "step_count": n_levels,
                        "fallback_reasons": list(reasons),
                    }
                    if resolved_mark:
                        prov["footing_mark"] = resolved_mark
                    if thk_source:
                        prov["footing_thickness_source"] = thk_source
                    if section_detail_handles:
                        prov["section_detail_handles"] = list(section_detail_handles)
                    if c.get("insert_path"):
                        prov["insert_path"] = list(c["insert_path"])
                    footings.append({
                        "element_id": f"FT-{lowest_storey_id}-{len(footings) + 1:03d}",
                        "category": "slab",
                        "ifc_class": "IfcFooting",
                        "predefined_type": "PAD_FOOTING",
                        "storey_id": lowest_storey_id,
                        "storey_name": lowest_storey_name,
                        "geometry_type": "vertical_extrusion",
                        "profile_mm": coords,
                        "z_bottom_mm": round(float(cs["z_bottom_mm"]), 2),
                        "z_top_mm": round(float(cs["z_top_mm"]), 2),
                        "host_id": None,
                        "parent_id": None,
                        "provenance": prov,
                        "fallback_reasons": list(reasons),
                        "confidence": 0.78 if resolved_thk is not None else 0.70,
                        "warnings": [],
                    })
                continue

        for c in sorted_grp:
            simp = c["poly"].simplify(10.0, preserve_topology=True)
            coords = [[round(float(x), 2), round(float(y), 2)] for x, y in list(simp.exterior.coords)[:-1]]
            if len(coords) < 3:
                continue
            lvl = int(c["level"])
            if n_levels > 1:
                z_bot = z_base + lvl * step_thk
                z_top = z_bot + step_thk
                detail = "struct_stepped_foundation"
                reasons = ["foundation_step_height_equal_split"]
            else:
                z_bot, z_top = z_base, z_top_all
                detail = "struct_foundation_poly"
                reasons = []
            if resolved_thk is None:
                reasons.append("foundation_thickness_default")
            prov = {
                "file": "structure.dxf",
                "view_id": c["view_id"],
                "handles": list(c["handles"]),
                "source_type": detail,
                "footing_channel": c["channel"],
                "fallback_reasons": list(reasons),
            }
            if resolved_mark:
                prov["footing_mark"] = resolved_mark
            if thk_source:
                prov["footing_thickness_source"] = thk_source
            if section_detail_handles:
                prov["section_detail_handles"] = list(section_detail_handles)
            if n_levels > 1:
                prov["step_level"] = lvl
                prov["step_count"] = n_levels
            if c.get("insert_path"):
                prov["insert_path"] = list(c["insert_path"])
            footings.append({
                "element_id": f"FT-{lowest_storey_id}-{len(footings) + 1:03d}",
                "category": "slab",
                "ifc_class": "IfcFooting",
                "predefined_type": "PAD_FOOTING",
                "storey_id": lowest_storey_id,
                "storey_name": lowest_storey_name,
                "geometry_type": "vertical_extrusion",
                "profile_mm": coords,
                "z_bottom_mm": round(z_bot, 2),
                "z_top_mm": round(z_top, 2),
                "host_id": None,
                "parent_id": None,
                "provenance": prov,
                "fallback_reasons": list(reasons),
                "confidence": 0.78 if resolved_thk is not None else 0.65,
                "warnings": [],
            })
    return footings


def _collect_source_handles(*elem_lists, limit: int = 16) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for lst in elem_lists:
        for e in lst or ():
            prov = e.get("provenance") or {}
            hs = prov.get("handles") or ([prov["handle"]] if prov.get("handle") else [])
            for h in hs:
                hs_s = str(h).strip() if h is not None else ""
                if not hs_s or hs_s.lower() in ("none", "null", "polygonized") or hs_s in seen:
                    continue
                seen.add(hs_s)
                out.append(hs_s)
                if len(out) >= limit:
                    return out
    return out


def _poly_to_slab_records(
    geom,
    element_id_prefix: str,
    predefined_type: str,
    storey_id: str,
    storey_name: str,
    z_top_mm: float,
    slab_thickness_mm: float,
    source_type: str,
    *,
    fallback_reasons: list[str] | None = None,
    extra_prov: dict | None = None,
    source_handles: list[str] | None = None,
    source_file: str = "architecture.dxf",
) -> list[dict]:
    if geom is None or geom.is_empty:
        return []
    polys = [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", []))
    out: list[dict] = []
    clean_hs = [
        str(h).strip()
        for h in (source_handles or [])
        if h is not None and str(h).strip().lower() not in ("", "none", "null", "polygonized")
    ]
    for idx, p in enumerate(polys, start=1):
        if p.geom_type != "Polygon" or not p.is_valid or p.area < 500000.0:
            continue
        outer = Polygon(p.exterior).simplify(20.0, preserve_topology=True)
        if not outer.is_valid:
            outer = outer.buffer(0)
        if outer.geom_type != "Polygon":
            cands = [g for g in getattr(outer, "geoms", []) if g.geom_type == "Polygon" and g.area >= 500000.0]
            if not cands:
                continue
            outer = max(cands, key=lambda g: g.area)
        if not outer.is_valid or outer.area < 500000.0:
            continue
        outer_coords = [[round(float(x), 2), round(float(y), 2)] for x, y in list(outer.exterior.coords)[:-1]]
        if len(outer_coords) < 3:
            continue
        # 防止 round(..., 2) 在极窄退化颈部产生微自交
        if not Polygon(outer_coords).is_valid:
            repaired = Polygon(outer_coords).buffer(0)
            if repaired.geom_type != "Polygon":
                cands = [g for g in getattr(repaired, "geoms", []) if g.geom_type == "Polygon" and g.area >= 500000.0]
                repaired = max(cands, key=lambda g: g.area) if cands else None
            if repaired is None or not repaired.is_valid or repaired.area < 500000.0:
                continue
            outer = repaired
            outer_coords = [[round(float(x), 2), round(float(y), 2)] for x, y in list(outer.exterior.coords)[:-1]]
            if len(outer_coords) < 3 or not Polygon(outer_coords).is_valid:
                continue

        holes_coords: list[list[list[float]]] = []
        kept_hole_polys: list[Polygon] = []
        for interior in p.interiors:
            hp = Polygon(interior).simplify(15.0, preserve_topology=True)
            if not hp.is_valid:
                hp = hp.buffer(0)
            if hp.geom_type != "Polygon" or hp.area < 200000.0 or not outer.contains(hp):
                continue
            # 防止洞口与外轮廓或相邻洞口在单点/窄边相切，造成 IFC 挤出后出现度=4 的非流形棱边
            if outer.exterior.distance(hp) < 2.0 or any(kh.distance(hp) < 2.0 for kh in kept_hole_polys):
                hp_shrunk = hp.buffer(-2.0, join_style=2)
                if hp_shrunk.geom_type != "Polygon":
                    cands_h = [g for g in getattr(hp_shrunk, "geoms", []) if g.geom_type == "Polygon" and g.area >= 200000.0]
                    hp_shrunk = max(cands_h, key=lambda g: g.area) if cands_h else None
                if (
                    hp_shrunk is None
                    or not hp_shrunk.is_valid
                    or hp_shrunk.area < 200000.0
                    or not outer.contains(hp_shrunk)
                    or outer.exterior.distance(hp_shrunk) < 1.0
                    or any(kh.distance(hp_shrunk) < 1.0 for kh in kept_hole_polys)
                ):
                    continue
                hp = hp_shrunk
            hc = [[round(float(x), 2), round(float(y), 2)] for x, y in list(hp.exterior.coords)[:-1]]
            if len(hc) >= 3 and Polygon(hc).is_valid:
                holes_coords.append(hc)
                kept_hole_polys.append(Polygon(hc))

        eid = element_id_prefix if len(polys) == 1 else f"{element_id_prefix}-{idx}"
        reasons = list(dict.fromkeys(fallback_reasons or []))
        prov = {
            "file": source_file,
            "view_id": storey_id,
            "source_type": source_type,
        }
        if clean_hs:
            prov["handles"] = list(clean_hs)
        if reasons:
            prov["fallback_reasons"] = reasons
        if extra_prov:
            prov.update(extra_prov)
        rec = {
            "element_id": eid,
            "category": "slab",
            "ifc_class": "IfcSlab",
            "predefined_type": predefined_type,
            "storey_id": storey_id,
            "storey_name": storey_name,
            "geometry_type": "vertical_extrusion",
            "profile_mm": outer_coords,
            "thickness_mm": round(slab_thickness_mm, 2),
            "z_bottom_mm": round(z_top_mm - slab_thickness_mm, 2),
            "z_top_mm": round(z_top_mm, 2),
            "host_id": None,
            "parent_id": None,
            "provenance": prov,
            "fallback_reasons": reasons,
            "confidence": 0.5 if holes_coords else 0.4,
            "warnings": [],
        }
        if holes_coords:
            rec["holes_mm"] = holes_coords
        out.append(rec)
    return out


def _clean_ccw_ring_2d(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """剔除连续重复点（<5 mm）与共线中点，保留简单逆时针多边形顶点。"""
    dedup: list[tuple[float, float]] = []
    for x, y in pts:
        if not dedup or math.hypot(x - dedup[-1][0], y - dedup[-1][1]) >= 5.0:
            dedup.append((float(x), float(y)))
    if len(dedup) >= 2 and math.hypot(dedup[0][0] - dedup[-1][0], dedup[0][1] - dedup[-1][1]) < 5.0:
        dedup.pop()
    if len(dedup) <= 3:
        return dedup

    cleaned: list[tuple[float, float]] = []
    n = len(dedup)
    for i in range(n):
        ax, ay = dedup[(i - 1) % n]
        bx, by = dedup[i]
        cx, cy = dedup[(i + 1) % n]
        v1x, v1y = bx - ax, by - ay
        v2x, v2y = cx - bx, cy - by
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        cross = abs(v1x * v2y - v1y * v2x) / (l1 * l2)
        dot = (v1x * v2x + v1y * v2y) / (l1 * l2)
        if cross < 1e-3 and dot > 0.0:
            continue
        cleaned.append((bx, by))
    return cleaned if len(cleaned) >= 3 else dedup


def _ear_clip_triangulate_ccw(pts_2d: list[tuple[float, float]]) -> list[tuple[int, int, int]]:
    """
    确定性 2D 耳切三角剖分（适用于任意简单 CCW 多边形，含凹五边形/L 型坡面，零新增顶点）。
    """
    n = len(pts_2d)
    if n < 3:
        return []
    if n == 3:
        return [(0, 1, 2)]

    def _cross(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def _pt_in_tri(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> bool:
        c1 = _cross(a, b, p)
        c2 = _cross(b, c, p)
        c3 = _cross(c, a, p)
        return (c1 >= -1e-6) and (c2 >= -1e-6) and (c3 >= -1e-6)

    indices = list(range(n))
    tris: list[tuple[int, int, int]] = []
    guard = 0
    while len(indices) > 3 and guard < n * n + 10:
        guard += 1
        m = len(indices)
        clipped = False
        for i in range(m):
            ia = indices[(i - 1) % m]
            ib = indices[i]
            ic = indices[(i + 1) % m]
            pa, pb, pc = pts_2d[ia], pts_2d[ib], pts_2d[ic]
            if _cross(pa, pb, pc) <= 1e-3:
                continue
            inside = False
            for j in range(m):
                ij = indices[j]
                if ij in (ia, ib, ic):
                    continue
                if _pt_in_tri(pts_2d[ij], pa, pb, pc):
                    inside = True
                    break
            if not inside:
                tris.append((ia, ib, ic))
                indices.pop(i)
                clipped = True
                break
        if not clipped:
            # 退化兜底：按凸扇形切分剩余顶点
            for i in range(1, len(indices) - 1):
                tris.append((indices[0], indices[i], indices[i + 1]))
            return tris

    if len(indices) == 3:
        tris.append((indices[0], indices[1], indices[2]))
    return tris


def _validate_roof_facets(
    snapped: list[LineString],
    facets: list[Polygon],
    facet_infos: list[dict],
    eave_ring,
    spots: list[tuple[float, float, float]] | None,
    eave_z: float,
    *,
    slope_from_controls: bool,
    residual_tol_mm: float,
) -> tuple[list[str], dict]:
    """P13 式坡屋面强几何约束（参考只读 geo/subroof.facets/solve）：棱线网络无悬挂端点、每片具备唯一水平檐边、
    坡片平面度与控制点残差 <= residual_tol_mm。返回 (issues, metrics)。"""
    from collections import Counter

    issues: list[str] = []
    metrics: dict = {}

    noded = unary_union(snapped)
    segs = list(noded.geoms) if hasattr(noded, "geoms") else [noded]
    deg: Counter = Counter()
    for sg in segs:
        cs = list(sg.coords)
        deg[(round(cs[0][0]), round(cs[0][1]))] += 1
        deg[(round(cs[-1][0]), round(cs[-1][1]))] += 1
    dangling = [n for n, d in deg.items() if d == 1]
    metrics["roof_dangling_endpoints"] = len(dangling)
    if dangling:
        issues.append(f"ridge_network_not_closed:{len(dangling)}_dangling_endpoints")

    if not slope_from_controls:
        issues.append("slope_default_no_control_points")

    max_plane = 0.0
    max_ctrl = 0.0
    n_ctrl = 0
    for idx, fi in enumerate(facet_infos, start=1):
        f = fi["facet"]
        rc = list(f.exterior.coords)
        eave_edges = []
        for pa, pb in zip(rc, rc[1:]):
            if math.hypot(pb[0] - pa[0], pb[1] - pa[1]) < 500.0:
                continue
            mid = Point((pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5)
            if (
                Point(pa).distance(eave_ring) <= 100.0
                and Point(pb).distance(eave_ring) <= 100.0
                and mid.distance(eave_ring) <= 100.0
            ):
                eave_edges.append((pa, pb))
        if not eave_edges:
            issues.append(f"facet_{idx}_no_eave_edge")
        elif len(eave_edges) > 1:
            (a0, a1) = eave_edges[0]
            ang0 = math.atan2(a1[1] - a0[1], a1[0] - a0[0])
            for (b0, b1) in eave_edges[1:]:
                ang = math.atan2(b1[1] - b0[1], b1[0] - b0[0])
                d_ang = abs(((ang - ang0 + math.pi / 2) % math.pi) - math.pi / 2)
                off = LineString([a0, a1]).distance(Point(b0))
                if d_ang > math.radians(2.0) or off > 50.0:
                    issues.append(f"facet_{idx}_multiple_non_collinear_eave_edges")
                    break

        tv = np.asarray(fi["top_verts"], dtype=float)
        if len(tv) >= 3:
            A = np.c_[tv[:, 0], tv[:, 1], np.ones(len(tv))]
            coef, *_ = np.linalg.lstsq(A, tv[:, 2], rcond=None)
            res = np.abs(A @ coef - tv[:, 2])
            max_plane = max(max_plane, float(res.max()))
            for sx, sy, sz in (spots or []):
                if float(sz) <= eave_z + 300.0:
                    continue
                if not f.buffer(1.0).contains(Point(float(sx), float(sy))):
                    continue
                zc = float(coef[0] * float(sx) + coef[1] * float(sy) + coef[2])
                max_ctrl = max(max_ctrl, abs(zc - float(sz)))
                n_ctrl += 1
    metrics["roof_planarity_residual_mm"] = round(max_plane, 3)
    metrics["roof_control_residual_mm"] = round(max_ctrl, 3)
    metrics["roof_control_points"] = n_ctrl
    if max_plane > residual_tol_mm:
        issues.append(f"facet_not_planar:max_residual_{max_plane:.2f}mm")
    if n_ctrl > 0 and max_ctrl > residual_tol_mm:
        issues.append(f"control_point_slope_residual:{max_ctrl:.2f}mm")
    return issues, metrics


def build_pitched_roof_from_facets(
    roof_lines_mm: list[tuple[tuple[float, float], tuple[float, float]]],
    roof_spot_pts_mm: list[tuple[float, float, float]] | None,
    storey_id: str,
    storey_name: str,
    top_eave_z_mm: float,
    roof_thickness_mm: float = 220.0,
    *,
    strict: bool = False,
    held_out: list[dict] | None = None,
    residual_tol_mm: float = 1.0,
    roof_line_handles: list[str] | None = None,
) -> list[dict]:
    """
    基于屋顶平面 `ROOF` 图层坡线/屋脊/檐口矢量线做精确坡面重构：
    0. 优先只读调用 Codex `geo/subroof.py`（facets / solve / mesh）精确等坡求解（残差 <= 1 mm，闭合水密）；
    1. 若不满足严格等坡条件，回退至直骨架 `polygonize` + 耳切三角剖分重构。
    """
    if not roof_lines_mm or len(roof_lines_mm) < 4:
        return []

    from cad2bim.adapters.codex_bridge import build_codex_pitched_roof

    codex_roof = build_codex_pitched_roof(
        roof_lines_mm,
        roof_spot_pts_mm,
        storey_id,
        storey_name,
        top_eave_z_mm=top_eave_z_mm,
        roof_thickness_mm=roof_thickness_mm,
        roof_line_handles=roof_line_handles,
    )
    if codex_roof:
        return codex_roof

    clean_roof_hs = list(dict.fromkeys(
        str(h).strip()
        for h in (roof_line_handles or [])
        if h is not None and str(h).strip().lower() not in ("", "none", "null")
    ))[:16]

    snapped = []
    for (ax, ay), (bx, by) in roof_lines_mm:
        sa = (round(float(ax), -1), round(float(ay), -1))
        sb = (round(float(bx), -1), round(float(by), -1))
        if math.hypot(sb[0] - sa[0], sb[1] - sa[1]) >= 200.0:
            snapped.append(LineString([sa, sb]))
    if len(snapped) < 4:
        return []

    raw_facets = [
        p for p in polygonize(unary_union(snapped))
        if p.is_valid and p.area >= 2_000_000.0
    ]
    if len(raw_facets) < 2:
        return []

    u = unary_union(raw_facets)
    main_roof = max(u.geoms, key=lambda g: g.area) if u.geom_type == "MultiPolygon" else u
    if main_roof.geom_type != "Polygon" or not main_roof.is_valid:
        return []
    main_buf = main_roof.buffer(50.0)
    facets = [f for f in raw_facets if main_buf.contains(f.representative_point())]
    if len(facets) < 2:
        return []

    eave_ring = main_roof.exterior
    # 收集内部屋脊线段（两端点均距檐口 >100 mm 且长度 ≥500 mm）
    ridge_lines: list[LineString] = []
    for f in facets:
        rc = list(f.exterior.coords)
        for p_a, p_b in zip(rc, rc[1:]):
            if math.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1]) < 500.0:
                continue
            if Point(p_a).distance(eave_ring) > 100.0 and Point(p_b).distance(eave_ring) > 100.0:
                ridge_lines.append(LineString([p_a, p_b]))
    ridge_union = unary_union(ridge_lines) if ridge_lines else None

    # 从高程点求解屋面统一常坡度 slope
    cand_slopes: list[float] = []
    for sx, sy, sz in (roof_spot_pts_mm or []):
        szf = float(sz)
        if szf <= float(top_eave_z_mm) + 300.0:
            continue
        sp = Point(float(sx), float(sy))
        if sp.distance(main_roof) > 1500.0:
            continue
        d_ref = sp.distance(eave_ring)
        if ridge_union is not None and not ridge_union.is_empty:
            np_pt = nearest_points(sp, ridge_union)[1]
            if sp.distance(np_pt) <= 1500.0:
                d_ref = np_pt.distance(eave_ring)
        if d_ref >= 500.0:
            cand = (szf - float(top_eave_z_mm)) / d_ref
            if 0.12 <= cand <= 1.20:
                cand_slopes.append(cand)
    if cand_slopes:
        cand_slopes.sort()
        mid_i = len(cand_slopes) // 2
        slope = cand_slopes[mid_i] if (len(cand_slopes) % 2 == 1) else 0.5 * (cand_slopes[mid_i - 1] + cand_slopes[mid_i])
    else:
        slope = 0.35

    roof_elems: list[dict] = []
    facet_infos: list[dict] = []
    thick = float(roof_thickness_mm)
    for k, fk in enumerate(facets, start=1):
        f_ccw = orient(fk, sign=1.0)
        coords_2d = _clean_ccw_ring_2d([(float(x), float(y)) for x, y in list(f_ccw.exterior.coords)[:-1]])
        if len(coords_2d) < 3:
            continue
        ear_tris = _ear_clip_triangulate_ccw(coords_2d)
        if not ear_tris:
            continue

        top_verts: list[list[float]] = []
        for vx, vy in coords_2d:
            d_eave = Point(vx, vy).distance(eave_ring)
            zv = float(top_eave_z_mm) if d_eave <= 100.0 else (float(top_eave_z_mm) + slope * d_eave)
            top_verts.append([round(vx, 2), round(vy, 2), round(zv, 2)])
        bot_verts = [[v[0], v[1], round(v[2] - thick, 2)] for v in top_verts]
        m = len(top_verts)
        vertices_mm = top_verts + bot_verts

        faces: list[list[int]] = []
        for ia, ib, ic in ear_tris:
            faces.append([ia, ib, ic])
            faces.append([m + ia, m + ic, m + ib])
        for i in range(m):
            j = (i + 1) % m
            faces.append([i, m + i, m + j])
            faces.append([i, m + j, j])

        zs = [v[2] for v in top_verts]
        min_z, max_z = min(zs), max(zs)
        roof_elems.append({
            "element_id": f"RF-{storey_id}-FACET-{k:02d}",
            "category": "slab",
            "ifc_class": "IfcRoof",
            "predefined_type": "FREEFORM",
            "storey_id": storey_id,
            "storey_name": storey_name,
            "geometry_type": "triangulated_mesh",
            "vertices_mm": vertices_mm,
            "faces": faces,
            "z_bottom_mm": round(min_z - thick, 2),
            "z_top_mm": round(max_z, 2),
            "host_id": None,
            "parent_id": None,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": "RF",
                "handles": list(clean_roof_hs),
                "source_type": "straight_skeleton_roof_facet",
                "slope": round(slope, 4),
            },
            "confidence": 0.85,
            "warnings": [],
        })
        facet_infos.append({"facet": fk, "top_verts": top_verts, "coords_2d": coords_2d, "elem": roof_elems[-1]})
    if strict:
        issues, metrics = _validate_roof_facets(
            snapped, facets, facet_infos, eave_ring, roof_spot_pts_mm, float(top_eave_z_mm),
            slope_from_controls=bool(cand_slopes), residual_tol_mm=residual_tol_mm,
        )
        for fi in facet_infos:
            fi["elem"]["provenance"].update({k: v for k, v in metrics.items() if k.startswith("roof_")})
        if issues:
            if held_out is not None:
                held_out.append({
                    "element_id": None,
                    "category": "slab",
                    "storey_id": storey_id,
                    "reason_code": "pitched_roof_geometry_invalid",
                    "evidence_summary": {"issues": issues, **metrics, "facet_count": len(facets)},
                })
            return []
    return roof_elems


def build_pitched_roof_from_spots(
    roof_spot_pts_mm: list[tuple[float, float, float]],
    top_footprint_poly,
    storey_id: str,
    storey_name: str,
    top_eave_z_mm: float,
    roof_thickness_mm: float = 150.0,
) -> dict | None:
    """
    基于屋顶平面高程点（檐口 + 屋脊）做 2D Delaunay 三角剖分并向下拉伸厚度，
    构建闭合水密的三维坡屋面 `IfcRoof`（`IfcTriangulatedFaceSet`）。
    """
    if not roof_spot_pts_mm or top_footprint_poly is None or top_footprint_poly.is_empty:
        return None

    # 1. 按 200 mm XY 容差去重（保留最高标高点）
    dedup: list[tuple[float, float, float]] = []
    for x, y, z in roof_spot_pts_mm:
        xf, yf, zf = float(x), float(y), float(z)
        merged = False
        for idx, (ox, oy, oz) in enumerate(dedup):
            if math.hypot(xf - ox, yf - oy) <= 200.0:
                if zf > oz:
                    dedup[idx] = (ox, oy, zf)
                merged = True
                break
        if not merged:
            dedup.append((xf, yf, zf))

    # 2. 补充外扩檐口角点（远离现有点 >500 mm 时补至檐口标高）
    base_poly = (
        unary_union([Polygon(g.exterior) for g in top_footprint_poly.geoms if g.geom_type == "Polygon"])
        if top_footprint_poly.geom_type == "MultiPolygon"
        else Polygon(top_footprint_poly.exterior)
    )
    eave_poly = base_poly.buffer(300.0, join_style=2).simplify(100.0, preserve_topology=True)
    eave_parts = [eave_poly] if eave_poly.geom_type == "Polygon" else list(getattr(eave_poly, "geoms", []))
    for ep in eave_parts:
        if ep.geom_type != "Polygon" or not ep.is_valid:
            continue
        for vx, vy in list(ep.exterior.coords)[:-1]:
            if all(math.hypot(vx - ox, vy - oy) > 500.0 for ox, oy, _ in dedup):
                dedup.append((float(vx), float(vy), float(top_eave_z_mm)))

    if len(dedup) < 4:
        return None

    pts_xy = np.array([[p[0], p[1]] for p in dedup], dtype=float)
    try:
        tri = Delaunay(pts_xy)
    except Exception:
        return None

    clip_poly = base_poly.buffer(550.0, join_style=2)
    kept_tris: list[tuple[int, int, int]] = []
    for simplex in tri.simplices:
        i, j, k = int(simplex[0]), int(simplex[1]), int(simplex[2])
        x0, y0 = dedup[i][0], dedup[i][1]
        x1, y1 = dedup[j][0], dedup[j][1]
        x2, y2 = dedup[k][0], dedup[k][1]
        cross = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        area2 = abs(cross)
        if area2 < 20_000.0:
            continue
        cx, cy = (x0 + x1 + x2) / 3.0, (y0 + y1 + y2) / 3.0
        if not clip_poly.contains(Point(cx, cy)):
            continue
        if cross < 0.0:
            j, k = k, j
        kept_tris.append((i, j, k))

    if len(kept_tris) < 2:
        return None

    # 3. 紧致索引并构建闭合上下顶底 + 边界裙边三角网格
    used_old = sorted({idx for t in kept_tris for idx in t})
    remap = {old: new for new, old in enumerate(used_old)}
    m = len(used_old)
    top_verts = [[round(dedup[old][0], 2), round(dedup[old][1], 2), round(dedup[old][2], 2)] for old in used_old]
    bot_verts = [[v[0], v[1], round(v[2] - float(roof_thickness_mm), 2)] for v in top_verts]
    vertices_mm = top_verts + bot_verts

    faces: list[list[int]] = []
    directed_edges: set[tuple[int, int]] = set()
    for oi, oj, ok in kept_tris:
        a, b, c = remap[oi], remap[oj], remap[ok]
        faces.append([a, b, c])
        faces.append([m + a, m + c, m + b])
        directed_edges.add((a, b))
        directed_edges.add((b, c))
        directed_edges.add((c, a))

    for a, b in directed_edges:
        if (b, a) not in directed_edges:
            faces.append([a, m + a, m + b])
            faces.append([a, m + b, b])

    zs = [v[2] for v in top_verts]
    min_z, max_z = min(zs), max(zs)
    if max_z <= min_z - float(roof_thickness_mm):
        return None
    return {
        "element_id": f"RF-{storey_id}-PITCHED",
        "category": "slab",
        "ifc_class": "IfcRoof",
        "predefined_type": "FREEFORM",
        "storey_id": storey_id,
        "storey_name": storey_name,
        "geometry_type": "triangulated_mesh",
        "vertices_mm": vertices_mm,
        "faces": faces,
        "z_bottom_mm": round(min_z - float(roof_thickness_mm), 2),
        "z_top_mm": round(max_z, 2),
        "host_id": None,
        "parent_id": None,
        "provenance": {
            "file": "architecture.dxf",
            "view_id": "RF",
            "source_type": "delaunay_pitched_roof",
            "fallback_reasons": ["delaunay_pitched_roof_fallback"],
        },
        "fallback_reasons": ["delaunay_pitched_roof_fallback"],
        "confidence": 0.65,
        "warnings": [],
    }


def _build_beam_grid_footprint(
    beams: list[dict],
    cols: list[dict] | None = None,
    walls: list[dict] | None = None,
    *,
    join_buffer_mm: float = 400.0,
    min_area_mm2: float = 4_000_000.0,
) -> Polygon | object | None:
    """
    基于结构梁网（辅以同层柱/墙）闭合真实板/屋面外廓：
    结构梁在柱边收口常留 300–400 mm 端距，用 `join_buffer_mm=400 mm` 方角闭合并填充外环后
    等距回缩 `400 mm`，可精确还原梁外皮边界，不依赖下层轮廓复制，也不把 9 m×8.8 m 开敞梁格误拆成碎片。
    """
    parts: list[Polygon] = []
    for src in (beams, cols or (), walls or ()):
        for el in src:
            prof = el.get("profile_mm") or []
            if len(prof) < 3:
                continue
            try:
                pg = Polygon(prof)
                if not pg.is_valid:
                    pg = pg.buffer(0)
                if not pg.is_empty and pg.area > 0.0:
                    parts.append(pg.buffer(float(join_buffer_mm), join_style=2))
            except Exception:
                continue
    if not parts:
        return None
    merged = unary_union(parts)
    comps = _extract_polys(merged)
    if not comps:
        return None
    filled_parts = [Polygon(c.exterior) for c in comps if c.is_valid and c.area > 0.0]
    if not filled_parts:
        return None
    restored = unary_union(filled_parts).buffer(-float(join_buffer_mm), join_style=2)
    kept = [g for g in _extract_polys(restored) if g.area >= float(min_area_mm2)]
    if not kept:
        return None
    return unary_union(kept)


def _polygonize_slab_region(
    walls: list[dict],
    cols: list[dict],
    beams: list[dict],
    envelope: Polygon | object,
    *,
    min_ratio: float = 0.5,
    void_texts: list[tuple[float, float, str]] | None = None,
) -> tuple[object | None, dict]:
    """
    基于已对齐结构梁边 + 柱廓 + 墙廓 `polygonize` 生成紧凑真实板区（P1 反幻觉 + WP3 正证据留洞）：
    - 先以 75 mm 贴合闭合常规内墙+梁格；若含 >= 8 根结构梁但 75 mm 下碎片化严重（组件 > 2 且 400 mm 梁柱端距闭合能显著提升完整度），
      自动切换至 400 mm 梁柱端距闭合（解决无内墙开敞屋面/机房层梁网在柱边断开成孤岛的问题）；
    - 仅当内环命中明确洞口/中庭文字（`void_texts`）或为超大跨室外天井（面积 >= 300 m² 且内接半径 > 7.5 m）时保留内环洞口；
    - 正常 9m×8.8m 框架柱网房间格室绝不误挖。
    """
    raw_polys: list[Polygon] = []
    for src in (walls, cols, beams):
        for e in src:
            prof = e.get("profile_mm") or []
            if len(prof) < 3:
                continue
            pg = Polygon(prof)
            if pg.is_valid and pg.area > 0:
                raw_polys.append(pg)
    if not raw_polys:
        return None, {"closure_ratio": 0.0}

    vt_pts = [(Point(x, y), txt) for x, y, txt in (void_texts or [])]

    def _close_with_buf(buf_mm: float):
        merged = unary_union([p.buffer(buf_mm, join_style=2) for p in raw_polys])
        comps = [merged] if merged.geom_type == "Polygon" else list(getattr(merged, "geoms", []))
        kept_voids: list[Polygon] = []
        outer_polys: list[Polygon] = []
        for c in comps:
            if c.geom_type != "Polygon":
                continue
            outer_polys.append(Polygon(c.exterior))
            for interior in c.interiors:
                hp = Polygon(interior)
                if not hp.is_valid or hp.area < 500_000.0:
                    continue
                has_void_text = any(hp.contains(pt) for pt, _ in vt_pts)
                is_huge_courtyard = hp.area >= 300_000_000.0 and not hp.buffer(-7500.0).is_empty
                if has_void_text or is_huge_courtyard:
                    kept_voids.append(hp.buffer(buf_mm, join_style=2))
        filled = unary_union(outer_polys).buffer(-buf_mm, join_style=2)
        if not filled.is_empty and kept_voids:
            diff_v = filled.difference(unary_union(kept_voids))
            if not diff_v.is_empty and diff_v.area > filled.area * 0.25:
                filled = diff_v
        return filled, len(comps), len(kept_voids)

    filled, raw_comp_cnt, kept_void_cnt = _close_with_buf(75.0)
    used_buf = 75.0
    if len(beams) >= 8 and (filled.is_empty or raw_comp_cnt > 2):
        filled_400, comp_cnt_400, voids_400 = _close_with_buf(400.0)
        if (
            not filled_400.is_empty
            and (filled.is_empty or (comp_cnt_400 < raw_comp_cnt and filled_400.area >= filled.area * 1.15))
        ):
            filled = filled_400
            raw_comp_cnt = comp_cnt_400
            kept_void_cnt = voids_400
            used_buf = 400.0

    if filled.is_empty:
        return None, {"closure_ratio": 0.0}
    env_area = float(envelope.area) if envelope is not None and not envelope.is_empty else 0.0
    ratio = (float(filled.area) / env_area) if env_area > 0 else 0.0
    gs = [filled] if filled.geom_type == "Polygon" else [g for g in getattr(filled, "geoms", []) if g.geom_type == "Polygon"]
    if not gs:
        return None, {"closure_ratio": round(ratio, 3)}
    main_area = max(g.area for g in gs)
    keep = [g for g in gs if g.is_valid and g.area >= max(10_000_000.0, 0.05 * main_area)]
    if not keep:
        keep = [max(gs, key=lambda g: g.area)]
    geom = unary_union(keep)
    info = {
        "closure_ratio": round(ratio, 3),
        "beam_count": len(beams),
        "column_count": len(cols),
        "wall_count": len(walls),
        "preserved_voids": kept_void_cnt,
        "join_buffer_mm": used_buf,
    }
    if ratio < min_ratio:
        return None, info
    return geom, info


def _dedupe_overlapping_slabs(slabs: list[dict]) -> list[dict]:
    """去除同标高高度重叠的重复楼板/屋面板（面积重叠 > 80% 且顶标高差 <= 50 mm，保留内洞与筏板语义）。"""
    def _is_found(rec: dict) -> bool:
        return rec.get("ifc_class") == "IfcFooting" or rec.get("predefined_type") == "BASESLAB"

    kept: list[dict] = []
    kept_polys: list[tuple[Polygon, float, float, int]] = []
    for sl in slabs:
        if sl.get("geometry_type", "vertical_extrusion") != "vertical_extrusion":
            kept.append(sl)
            continue
        prof = sl.get("profile_mm") or []
        if len(prof) < 3:
            kept.append(sl)
            continue
        try:
            pg = Polygon(prof, sl.get("holes_mm") or []).buffer(0)
        except Exception:
            pg = Polygon(prof)
        if not pg.is_valid or pg.area <= 0:
            kept.append(sl)
            continue
        zt = float(sl.get("z_top_mm", 0.0))
        sl_is_found = _is_found(sl)
        is_dup = False
        replaced_idx: int | None = None
        for k_idx, (kp, kzt, karea, kept_pos) in enumerate(kept_polys):
            if abs(zt - kzt) > 50.0:
                continue
            if not pg.intersects(kp):
                continue
            inter_a = pg.intersection(kp).area
            if inter_a / min(pg.area, karea) <= 0.80:
                continue
            kept_rec = kept[kept_pos]
            kept_is_found = _is_found(kept_rec)
            if sl_is_found and not kept_is_found:
                # 筏板 BASESLAB 与同标高薄楼板重合时，保留结构筏板替代冗余楼板，绝不丢弃基础
                if sl.get("predefined_type") == "BASESLAB" and kept_rec.get("predefined_type") == "FLOOR":
                    replaced_idx = k_idx
                continue
            if (not sl_is_found) and kept_is_found:
                continue
            is_dup = True
            break
        if replaced_idx is not None:
            kept_pos = kept_polys[replaced_idx][3]
            kept[kept_pos] = sl
            kept_polys[replaced_idx] = (pg, zt, pg.area, kept_pos)
        elif not is_dup:
            kept_pos = len(kept)
            kept.append(sl)
            kept_polys.append((pg, zt, pg.area, kept_pos))
    return kept


def _clean_handles_list(handles) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for h in handles or ():
        s = str(h).strip() if h is not None else ""
        if not s or s.lower() in ("none", "null", "polygonized") or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _clean_exact_ring_for_p08(raw_coords) -> tuple[list[list[float]], Polygon] | None:
    """舍入并去重相邻重复顶点，严格按 P08 `records.py:ring()` 规则拒绝任何重复顶点/退化环。"""
    dedup: list[tuple[float, float]] = []
    for x, y in list(raw_coords)[:-1]:
        pt = (round(float(x), 3), round(float(y), 3))
        if not (math.isfinite(pt[0]) and math.isfinite(pt[1])):
            return None
        if not dedup or pt != dedup[-1]:
            dedup.append(pt)
    if len(dedup) >= 2 and dedup[0] == dedup[-1]:
        dedup.pop()
    if len(dedup) < 3 or len(set(dedup)) != len(dedup):
        return None
    pg = Polygon(dedup)
    if not pg.is_valid or not math.isfinite(pg.area) or pg.area < 100.0:
        return None
    return [[pt[0], pt[1]] for pt in dedup], pg


def _poly_to_exact_profile_and_holes(p: Polygon) -> tuple[list[list[float]], list[list[list[float]]]] | None:
    """将 Shapely Polygon 转为保面积且严格满足 P08 `records.py`（无重复顶点、`contains_properly`、孔洞两两不交）的 (profile_mm, holes_mm)。"""
    if p is None or p.is_empty or p.geom_type != "Polygon":
        return None
    p_ccw = orient(p, sign=1.0)
    outer_res = _clean_exact_ring_for_p08(p_ccw.exterior.coords)
    if outer_res is None:
        return None
    outer_coords, outer_pg = outer_res

    holes_coords: list[list[list[float]]] = []
    accepted_hole_polys: list[Polygon] = []
    for interior in p_ccw.interiors:
        hole_res = _clean_exact_ring_for_p08(interior.coords)
        if hole_res is None:
            return None
        hc, h_pg = hole_res
        if not outer_pg.contains_properly(h_pg):
            return None
        if any(h_pg.intersects(prev) for prev in accepted_hole_polys):
            return None
        holes_coords.append(hc)
        accepted_hole_polys.append(h_pg)

    final_pg = Polygon(outer_coords, holes_coords)
    if not final_pg.is_valid or not math.isfinite(final_pg.area) or final_pg.area < 100.0:
        return None
    return outer_coords, holes_coords


def _allocate_unique_id(preferred_id: str, used_ids: set[str]) -> str:
    """分配全局唯一 `element_id`，防止多阶段扣分/降板产生 P08 `duplicate` 冲突。"""
    cand = str(preferred_id)
    if cand not in used_ids:
        used_ids.add(cand)
        return cand
    seq = 2
    while f"{cand}-{seq}" in used_ids:
        seq += 1
    out = f"{cand}-{seq}"
    used_ids.add(out)
    return out


def _ensure_unique_slab_ids(records: list[dict]) -> list[dict]:
    """确保楼板/基础输出列表全局 `element_id` 唯一（绝不产生 P08 `duplicate` 拒收）。"""
    used: set[str] = set()
    for rec in records:
        eid = str(rec.get("element_id") or "SLAB")
        rec["element_id"] = _allocate_unique_id(eid, used)
    return records


def extract_wall_closed_room_polygon(
    floor_poly: Polygon,
    walls_geom,
    label_pt: Point,
    closings: tuple[tuple[float, float], ...] = ((300.0, 325.0), (500.0, 550.0), (650.0, 700.0)),
    min_area_mm2: float = 1_000_000.0,
    max_area_mm2: float = 35_000_000.0,
) -> Polygon | None:
    """
    双尺度闭缝墙体房间轮廓提取（推广自 `run_drop_trial_v2.py`）：
    - 优先尝试 (300, 325) mm 闭缝尺度；若门洞净宽更大（如 900 mm 无门板），自动递进至 (500, 550) / (650, 700) mm；
    - 双向均用 `join_style=2`（方角闭缝），防止门洞处外鼓；
    - 校验双尺度交并比 >= 0.80 且唯一覆盖房间标签锚点，未闭合/不稳定时返回 None（严禁猜测）。
    """
    if floor_poly is None or floor_poly.is_empty or walls_geom is None or walls_geom.is_empty:
        return None
    if not floor_poly.buffer(50.0).covers(label_pt):
        return None

    for c_lo, c_hi in closings:
        guesses: list[Polygon] = []
        valid_pair = True
        for closing in (c_lo, c_hi):
            walls_closed = walls_geom.buffer(float(closing), join_style=2)
            cells = _extract_polys(floor_poly.difference(walls_closed))
            match = [c for c in cells if c.covers(label_pt) and 100_000.0 <= c.area <= max_area_mm2]
            if len(match) != 1:
                valid_pair = False
                break
            restored = match[0].buffer(float(closing), join_style=2).intersection(floor_poly).difference(walls_geom)
            cands = [c for c in _extract_polys(restored) if c.covers(label_pt) and min_area_mm2 <= c.area <= max_area_mm2]
            if len(cands) != 1:
                valid_pair = False
                break
            guesses.append(cands[0])
        if not valid_pair or len(guesses) != 2:
            continue
        left, right = guesses
        overlap = left.intersection(right)
        union_area = left.union(right).area
        if union_area <= 0.0 or (overlap.area / union_area) < 0.80:
            continue
        ov_cands = [c for c in _extract_polys(overlap) if c.covers(label_pt) and min_area_mm2 <= c.area <= max_area_mm2]
        if len(ov_cands) == 1:
            return ov_cands[0]
    return None


def apply_area_conserving_drop_slabs(
    main_slab: dict,
    drop_zones: list[dict],
) -> tuple[list[dict], list[dict]]:
    """
    对主楼板执行严格面积守恒的降板/局部板厚分区扣减：
    - 返回 `(updated_main_slabs, drop_slab_elements)`；
    - 强制验证 `|area(main_after) + area(drops) - area(main_before)| < 1.0 mm²` 且主板与降板零二维重叠；
    - 所有输出板件携带兼容 `builder.py` `IfcArbitraryProfileDefWithVoids` 的 `profile_mm`/`holes_mm`
      及非空合并溯源 `handles`（绝不原地篡改入参）。
    """
    if not main_slab or not drop_zones:
        return [main_slab], []
    prof = main_slab.get("profile_mm") or []
    if len(prof) < 3:
        return [main_slab], []
    from shapely import set_precision as _set_precision

    try:
        main_poly = _set_precision(Polygon(prof, main_slab.get("holes_mm") or []).buffer(0), 0.01).buffer(0)
    except Exception:
        return [main_slab], []
    if main_poly.is_empty or main_poly.area < 1000.0:
        return [main_slab], []

    area_before = float(main_poly.area)
    base_z_top = float(main_slab["z_top_mm"])
    base_thk = float(main_slab.get("thickness_mm") or (base_z_top - float(main_slab["z_bottom_mm"])))
    base_id = str(main_slab.get("element_id") or "SLAB")
    base_prov = dict(main_slab.get("provenance") or {})
    base_handles = _clean_handles_list(base_prov.get("handles") or ([base_prov["handle"]] if base_prov.get("handle") else []))

    claimed_geom = None
    clipped_zones: list[tuple[dict, list[Polygon]]] = []
    all_drop_polys: list[Polygon] = []

    for dz in drop_zones:
        raw_geom = dz.get("polygon")
        if raw_geom is None and dz.get("profile_mm"):
            try:
                raw_geom = Polygon(dz["profile_mm"], dz.get("holes_mm") or []).buffer(0)
            except Exception:
                continue
        if raw_geom is None or raw_geom.is_empty:
            continue
        try:
            avail = main_poly if claimed_geom is None else main_poly.difference(claimed_geom)
            snapped_raw = _set_precision(raw_geom.buffer(0), 0.01).buffer(0)
            # 若降板边界与主板外边仅差 < 2 mm（如 CAD 轴网配准亚毫米残差），轻微外扩贴齐主板外边消除针状碎边
            clipped = _set_precision(snapped_raw.intersection(avail), 0.01).buffer(0)
        except Exception:
            continue
        dz_polys = [p for p in _extract_polys(clipped) if p.area >= 1000.0]
        if not dz_polys:
            continue
        clipped_zones.append((dz, dz_polys))
        all_drop_polys.extend(dz_polys)
        claimed_geom = _set_precision(unary_union(all_drop_polys), 0.01).buffer(0)

    if not all_drop_polys or claimed_geom is None:
        return [main_slab], []

    rem_geom = _set_precision(main_poly.difference(claimed_geom), 0.01).buffer(0)
    # 清除边界亚毫米针状毛刺（< 0.5 mm 宽），同时保持大面积精确守恒
    main_polys = [p for p in _extract_polys(rem_geom) if p.area >= 100.0]

    # 严格面积守恒校验 + 零重叠校验（容许亚毫米网格吸附误差 <= 50 mm² = 0.00005 m²）
    area_tol_mm2 = max(1.0, min(50.0, area_before * 1e-6))
    area_after = sum(p.area for p in main_polys) + sum(p.area for p in all_drop_polys)
    if abs(area_after - area_before) >= area_tol_mm2:
        return [main_slab], []
    for mp in main_polys:
        if mp.intersection(claimed_geom).area >= 1.0:
            return [main_slab], []

    # 收集并合并降板句柄，确保主板和降板均具非空真实句柄
    all_dz_handles: list[str] = []
    for dz, _ in clipped_zones:
        all_dz_handles.extend(_clean_handles_list(dz.get("handles")))

    local_used_ids: set[str] = set()
    updated_main: list[dict] = []
    for idx, mp in enumerate(main_polys):
        converted = _poly_to_exact_profile_and_holes(mp)
        if converted is None:
            # 清除因亚毫米边界贴合产生的微米级针状回折（buffer(-0.05).buffer(+0.05) 等价于微米开运算）
            mp_clean = mp.buffer(-0.05, join_style=2).buffer(0.05, join_style=2)
            clean_parts = [p for p in _extract_polys(mp_clean) if p.area >= 100.0]
            if len(clean_parts) == 1:
                converted = _poly_to_exact_profile_and_holes(clean_parts[0])
        if converted is None:
            return [main_slab], []
        outer_c, holes_c = converted
        rec = dict(main_slab)
        pref_main_id = base_id if idx == 0 else f"{base_id}-{idx + 1}"
        rec["element_id"] = _allocate_unique_id(pref_main_id, local_used_ids)
        rec["profile_mm"] = outer_c
        if holes_c:
            rec["holes_mm"] = holes_c
        else:
            rec.pop("holes_mm", None)
        rec["thickness_mm"] = round(base_thk, 2)
        rec["z_top_mm"] = round(base_z_top, 2)
        rec["z_bottom_mm"] = round(base_z_top - base_thk, 2)
        prov_m = dict(base_prov)
        merged_m_hs = _clean_handles_list(base_handles + all_dz_handles)
        if merged_m_hs:
            prov_m["handles"] = merged_m_hs
        rec["provenance"] = prov_m
        rec["warnings"] = list(main_slab.get("warnings") or [])
        if "fallback_reasons" in main_slab:
            rec["fallback_reasons"] = list(main_slab["fallback_reasons"])
        updated_main.append(rec)

    drop_records: list[dict] = []
    drop_seq = 0
    for dz, dz_polys in clipped_zones:
        if dz.get("z_top_mm") is not None:
            dz_z_top = float(dz["z_top_mm"])
        elif dz.get("drop_mm") is not None:
            dz_z_top = base_z_top - float(dz["drop_mm"])
        else:
            dz_z_top = base_z_top
        dz_thk = float(dz.get("thickness_mm") if dz.get("thickness_mm") is not None else base_thk)
        dz_handles = _clean_handles_list(list(dz.get("handles") or []) + base_handles)
        dz_source = str(dz.get("source_type") or "drop_slab_cutout")
        dz_file = str(dz.get("file") or base_prov.get("file") or "structure.dxf")
        dz_vid = str(dz.get("view_id") or base_prov.get("view_id") or main_slab.get("storey_id") or "")
        for dp in dz_polys:
            converted = _poly_to_exact_profile_and_holes(dp)
            if converted is None:
                return [main_slab], []
            outer_c, holes_c = converted
            drop_seq += 1
            rec_d = dict(main_slab)
            explicit_eid = dz.get("element_id")
            if explicit_eid and len(dz_polys) == 1:
                pref_drop_id = str(explicit_eid)
            elif explicit_eid:
                pref_drop_id = f"{explicit_eid}-{drop_seq}"
            else:
                pref_drop_id = f"{base_id}-DROP-{drop_seq}"
            rec_d["element_id"] = _allocate_unique_id(pref_drop_id, local_used_ids)
            rec_d["profile_mm"] = outer_c
            if holes_c:
                rec_d["holes_mm"] = holes_c
            else:
                rec_d.pop("holes_mm", None)
            rec_d["thickness_mm"] = round(dz_thk, 2)
            rec_d["z_top_mm"] = round(dz_z_top, 2)
            rec_d["z_bottom_mm"] = round(dz_z_top - dz_thk, 2)
            prov_d = {
                "file": dz_file,
                "view_id": dz_vid,
                "source_type": dz_source,
            }
            if dz_handles:
                prov_d["handles"] = list(dz_handles)
            if dz.get("label"):
                prov_d["zone_label"] = str(dz["label"])
            if dz.get("extra_prov"):
                prov_d.update(dz["extra_prov"])
            rec_d["provenance"] = prov_d
            rec_d["confidence"] = float(dz.get("confidence", max(0.75, float(main_slab.get("confidence", 0.5)))))
            rec_d["warnings"] = list(dz.get("warnings") or [])
            rec_d["fallback_reasons"] = list(dz.get("fallback_reasons") or [])
            drop_records.append(rec_d)

    # 最终以输出离散多边形复验面积守恒（防舍入漂移）
    final_area = sum(
        Polygon(r["profile_mm"], r.get("holes_mm") or []).area
        for r in (updated_main + drop_records)
    )
    if abs(final_area - area_before) >= area_tol_mm2:
        return [main_slab], []
    return updated_main, drop_records


def _get_doc_slab_hole_cache(doc_struct) -> dict:
    """按文档对象缓存板洞候选图元（避免按楼层×视图重复展开块定义导致大图性能退化）。"""
    cache_attr = "_cad2bim_slab_hole_cache"
    cached = getattr(doc_struct, cache_attr, None)
    if cached is not None:
        return cached
    msp = doc_struct.modelspace()
    lwpolys: list[tuple[list[tuple[float, float]], float, float, str | None, str]] = []
    hatches: list[tuple[Polygon, str | None, str]] = []
    lines: list[tuple[tuple[float, float], tuple[float, float], float, float, str | None, str]] = []

    for ent in iter_filtered_entities(doc_struct, _is_slab_hole_layer, min_hits=1):
        et = ent.dxftype()
        dly = decode_layer_name(ent.dxf.layer)
        if et == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
            if len(pts) < 4:
                continue
            if not (ent.closed or math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 10.0):
                continue
            mx = sum(p[0] for p in pts) / len(pts)
            my = sum(p[1] for p in pts) / len(pts)
            h, _ = resolve_entity_handle_and_path(ent)
            lwpolys.append((pts, mx, my, h, dly))
        elif et == "LINE":
            s, t = ent.dxf.start, ent.dxf.end
            ln = math.hypot(float(t.x) - float(s.x), float(t.y) - float(s.y))
            if 200.0 <= ln <= 15000.0:
                mx, my = 0.5 * (float(s.x) + float(t.x)), 0.5 * (float(s.y) + float(t.y))
                h, _ = resolve_entity_handle_and_path(ent)
                lines.append(((float(s.x), float(s.y)), (float(t.x), float(t.y)), mx, my, h, dly))

    for ent in msp.query("HATCH"):
        if not _is_slab_hole_layer(ent.dxf.layer):
            continue
        dly = decode_layer_name(ent.dxf.layer)
        h, _ = resolve_entity_handle_and_path(ent)
        for hp in _hatch_to_polygons(ent):
            if 90_000.0 <= hp.area <= 25_000_000.0:
                hatches.append((hp, h, dly))

    data = {"lwpolys": lwpolys, "hatches": hatches, "lines": lines}
    try:
        setattr(doc_struct, cache_attr, data)
    except Exception:
        pass
    return data


def _extract_struct_slab_holes(
    doc_struct,
    struct_info: dict | None,
    storey_id: str,
) -> tuple[list[Polygon], list[str]]:
    """从已对齐结构板图/梁图的 `S-HOLE` / `Pkpm_S_Hole` / `板洞边线` / MIF 洞口图层提取板洞多边形。"""
    if doc_struct is None or not struct_info:
        return [], []
    candidate_plans = [
        p for p in (struct_info.get("slab_plans") or []) + (struct_info.get("beam_plans") or [])
        if storey_id in (p.get("target_storey_ids") or []) and p.get("frame", {}).get("transform_2d")
    ]
    if not candidate_plans:
        return [], []

    cache = _get_doc_slab_hole_cache(doc_struct)
    hole_polys: list[Polygon] = []
    hole_handles: list[str] = []
    seen_views: set[str] = set()

    def _add_dedup_hole(g: Polygon, h_list: list[str]) -> None:
        for prev in hole_polys:
            if prev.intersects(g):
                inter = prev.intersection(g).area
                if inter / min(prev.area, g.area) > 0.70:
                    return
        hole_polys.append(g)
        hole_handles.extend(h_list)

    for plan in candidate_plans:
        vid = str(plan.get("view_id") or "")
        if vid in seen_views:
            continue
        seen_views.add(vid)
        bbox = plan["bbox_mm"]
        mat = plan["frame"]["transform_2d"]

        # 1. 封闭 LWPOLYLINE（过滤 YJK 整跨裸 HOLE 轮廓：单图裸 HOLE ≥ 12 个且多为整跨房间轮廓时拒绝整批）
        bare_hole_batch: list[tuple[Polygon, str | None]] = []
        explicit_lw_batch: list[tuple[Polygon, str | None]] = []
        for pts, mx, my, h, dly in cache["lwpolys"]:
            if not (bbox[0] <= mx <= bbox[2] and bbox[1] <= my <= bbox[3]):
                continue
            try:
                pg = Polygon([apply_transform_2d(p, mat) for p in pts]).buffer(0)
            except Exception:
                continue
            for g in _extract_polys(pg):
                if not (90_000.0 <= g.area <= 25_000_000.0):
                    continue
                if dly.strip().upper() == "HOLE":
                    bare_hole_batch.append((g, h))
                else:
                    explicit_lw_batch.append((g, h))
        for g, h in explicit_lw_batch:
            _add_dedup_hole(g, [h] if h else [])
        if bare_hole_batch and len(bare_hole_batch) < 12:
            for g, h in bare_hole_batch:
                _add_dedup_hole(g, [h] if h else [])

        # 2. 洞口图层 HATCH（如 S-洞口_填充）
        for hp, h, _ in cache["hatches"]:
            c = hp.centroid
            if not (bbox[0] <= c.x <= bbox[2] and bbox[1] <= c.y <= bbox[3]):
                continue
            try:
                pg = Polygon([apply_transform_2d((float(x), float(y)), mat) for x, y in list(hp.exterior.coords)[:-1]]).buffer(0)
            except Exception:
                continue
            for g in _extract_polys(pg):
                if 90_000.0 <= g.area <= 25_000_000.0:
                    _add_dedup_hole(g, [h] if h else [])

        # 3. 洞口图层松散 LINE 闭环
        hole_lines: list[tuple[LineString, str | None]] = []
        for p1, p2, mx, my, h, _ in cache["lines"]:
            if not (bbox[0] <= mx <= bbox[2] and bbox[1] <= my <= bbox[3]):
                continue
            hole_lines.append((LineString([(round(p1[0], 0), round(p1[1], 0)), (round(p2[0], 0), round(p2[1], 0))]), h))
        if len(hole_lines) >= 4:
            for p_dxf in polygonize(unary_union([hl[0] for hl in hole_lines])):
                if not p_dxf.is_valid or not (90_000.0 <= p_dxf.area <= 25_000_000.0):
                    continue
                try:
                    pg = Polygon([apply_transform_2d((float(x), float(y)), mat) for x, y in list(p_dxf.exterior.coords)[:-1]]).buffer(0)
                except Exception:
                    continue
                for g in _extract_polys(pg):
                    if 90_000.0 <= g.area <= 25_000_000.0:
                        hs = [lh for lg, lh in hole_lines if lh and lg.distance(p_dxf.exterior) <= 15.0]
                        _add_dedup_hole(g, hs)

    return hole_polys, _clean_handles_list(hole_handles)


def _get_storey_slab_plans(
    struct_info: dict | None,
    storey_id: str,
) -> list[dict]:
    """返回指定楼层全部已对齐结构板图（用于跨配筋图/布置图合并读取图例、阴影与默认板厚）。"""
    if not struct_info:
        return []
    return [
        p for p in (struct_info.get("slab_plans") or [])
        if storey_id in (p.get("target_storey_ids") or [])
    ]


def _resolve_storey_slab_thickness_and_plan(
    struct_info: dict | None,
    storey_id: str,
    default_slab_thickness_mm: float,
) -> tuple[float, float | None, dict | None]:
    """
    解析指定楼层的有效板厚、可选空心板阴影区板厚及首选板图视图：
    优先级：
    1. 空心板结构施工图；
    2. 屋面/闷顶层显式 `roof_default_thickness_mm`；
    3. 显式全局主默认板厚 `primary_default_thickness_mm`（`未注明板厚均为` / `楼板厚度均为`），
       严禁同层另一张板配筋图的局部 `h=140/150` 盖过主默认板厚；
    4. 兜底 `default_thickness_mm` -> 全局 `default_slab_thickness_mm`。
    """
    if not struct_info:
        return float(default_slab_thickness_mm), None, None
    slab_plans = _get_storey_slab_plans(struct_info, storey_id)
    # 优先匹配空心板结构施工图
    hollow_plans = [
        p for p in slab_plans
        if ("空心板" in " ".join(p.get("titles") or []))
        or ((p.get("slab_thickness_specs") or {}).get("hollow_default_mm") is not None)
        or ((p.get("slab_thickness_specs") or {}).get("hollow_shaded_mm") is not None)
    ]
    if hollow_plans:
        hp = hollow_plans[0]
        hspecs = hp.get("slab_thickness_specs") or {}
        h_def = hspecs.get("hollow_default_mm")
        if h_def is None:
            h_def = struct_info.get("hollow_default_thickness_mm")
        h_sh = hspecs.get("hollow_shaded_mm")
        if h_sh is None:
            h_sh = struct_info.get("hollow_shaded_thickness_mm")
        eff = float(h_def) if h_def is not None else float(default_slab_thickness_mm)
        return eff, (float(h_sh) if h_sh is not None else None), hp

    # 屋面/闷顶层优先匹配显式屋面板默认厚
    if storey_id in ("RF", "ATTIC"):
        for sp in slab_plans:
            sspecs = sp.get("slab_thickness_specs") or {}
            if sspecs.get("roof_default_thickness_mm") is not None:
                return float(sspecs["roof_default_thickness_mm"]), None, sp

    # 次优：本层板图的显式主默认板厚（未注明板厚均为 / 楼板厚度均为），防止局部 h=140/150 污染整层
    for sp in slab_plans:
        sspecs = sp.get("slab_thickness_specs") or {}
        if sspecs.get("primary_default_thickness_mm") is not None:
            return float(sspecs["primary_default_thickness_mm"]), None, sp

    for sp in slab_plans:
        sspecs = sp.get("slab_thickness_specs") or {}
        if sspecs.get("default_thickness_mm") is not None:
            return float(sspecs["default_thickness_mm"]), None, sp
    if slab_plans:
        return float(default_slab_thickness_mm), None, slab_plans[0]
    return float(default_slab_thickness_mm), None, None


def _norm_hatch_pattern_name(raw: str | None) -> str:
    return decode_dxf_escapes(str(raw or "")).strip().upper()


def _is_excluded_slab_hatch_layer(layer_name: str) -> bool:
    dly = decode_layer_name(layer_name)
    u = dly.upper()
    if any(sk in u for sk in ("COL", "WALL", "REIN", "DIM", "AXIS", "GRID", "TK", "FRAME", "HOLE", "CW-HATCH")):
        return True
    if any(sk in dly for sk in ("柱", "墙", "钢筋", "详图", "标注", "轴", "图框", "洞口")):
        return True
    return False


def _get_doc_slab_hatch_cache(doc_struct) -> list[dict]:
    """按文档缓存结构图全部候选 HATCH（避免跨标准层重复遍历 modelspace）。"""
    cache_attr = "_cad2bim_slab_hatch_cache"
    cached = getattr(doc_struct, cache_attr, None)
    if cached is not None:
        return cached
    out: list[dict] = []
    if doc_struct is None:
        return out
    for h_ent in doc_struct.modelspace().query("HATCH"):
        raw_layer = str(h_ent.dxf.get("layer", "") or "")
        if _is_excluded_slab_hatch_layer(raw_layer):
            continue
        polys = _hatch_to_polygons(h_ent)
        if not polys:
            continue
        h_tok, _ = resolve_entity_handle_and_path(h_ent)
        pat = _norm_hatch_pattern_name(h_ent.dxf.get("pattern_name", ""))
        sc = float(h_ent.dxf.get("pattern_scale", 0.0) or 0.0)
        ang = float(h_ent.dxf.get("pattern_angle", 0.0) or 0.0) % 180.0
        dly = decode_layer_name(raw_layer)
        for p in polys:
            if p.area < 10_000.0:
                continue
            c = p.centroid
            out.append({
                "poly": p,
                "cx": float(c.x),
                "cy": float(c.y),
                "area": float(p.area),
                "handle": h_tok,
                "layer": dly,
                "pattern": pat,
                "scale": sc,
                "angle_mod180": ang,
            })
    try:
        setattr(doc_struct, cache_attr, out)
    except Exception:
        pass
    return out


def _angles_compatible_mod180(a: float, b: float, tol_deg: float = 3.0) -> bool:
    diff = abs((a % 180.0) - (b % 180.0))
    return min(diff, 180.0 - diff) <= tol_deg


def _extract_legend_and_shaded_slab_zones(
    doc_struct,
    slab_plans: list[dict],
    host_slab_geom,
    *,
    storey_id: str,
    base_z_top_mm: float,
    base_role: SurfaceRole,
    slab_thk_mm: float,
    held_out: list[dict] | None = None,
) -> list[dict]:
    """
    通用图例型与阴影型楼板局部降板/局部加厚分区提取器（零题号硬编码）：
    - 通道 A（引号内嵌图例块）：从 `图中用“   ”标出的楼板，板顶标高为Hs-0.10 / 板厚200mm`
      定位文字附近的小面积图例 HATCH（0.02–1.2 m²），按 `(pattern_name, angle)` 匹配同视图内
      落入主楼板范围内的楼板填充（不强制要求 pattern_scale 或图层名一致）；
    - 通道 B（阴影语义说明）：从 `阴影部分的楼板标高降40mm`（排除空心板厚度阴影）匹配对齐板图内
      落入主楼板范围内的主导图案填充组；仅当单一主导图案覆盖 <= 45% 主板面积时确定性提交，
      多图案歧义或基准面冲突时透明记入 `held_out`（供 AI `slab_scope_v1` 消歧，离线不猜）；
    - 全部 Z 值严格通过 `resolve_slab_zone_z` 校验，禁止完成面污染与双重扣减。
    """
    if doc_struct is None or not slab_plans or host_slab_geom is None or host_slab_geom.is_empty:
        return []
    host_area = float(host_slab_geom.area)
    if host_area < 1_000_000.0:
        return []

    hatch_cache = _get_doc_slab_hatch_cache(doc_struct)
    if not hatch_cache:
        return []

    zones: list[dict] = []
    emitted_polys: list[Polygon] = []

    def _overlaps_existing(pg: Polygon) -> bool:
        for prev in emitted_polys:
            if prev.intersects(pg):
                ia = prev.intersection(pg).area
                if ia / min(prev.area, pg.area) > 0.65:
                    return True
        return False

    for plan in slab_plans:
        mat = (plan.get("frame") or {}).get("transform_2d")
        bbox = plan.get("bbox_mm")
        if not mat or not bbox or len(bbox) < 4:
            continue
        vid = str(plan.get("view_id") or "")
        specs = plan.get("slab_thickness_specs") or {}
        bx0, by0, bx1, by1 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))

        in_view = [
            item for item in hatch_cache
            if bx0 <= item["cx"] <= bx1 and by0 <= item["cy"] <= by1
        ]
        if not in_view:
            continue

        # 通道 A：引号内嵌图例块规则（drop_offset / local_thickness）
        for rule in (specs.get("legend_quoted_rules") or []):
            r_kind = str(rule.get("kind") or "")
            if r_kind not in ("drop_offset", "local_thickness"):
                continue
            rx, ry = float(rule.get("x", 0.0)), float(rule.get("y", 0.0))
            # 查找紧邻注释文字右侧引号空白处的小面积图例填充（0.02..1.5 m²）
            swatches = [
                item for item in in_view
                if 20_000.0 <= item["area"] <= 1_500_000.0
                and -500.0 <= (item["cx"] - rx) <= 9000.0
                and abs(item["cy"] - ry) <= 1200.0
                and item["pattern"]
            ]
            if not swatches:
                continue
            swatches.sort(key=lambda it: math.hypot(it["cx"] - rx, it["cy"] - ry))
            sw = swatches[0]
            sw_pat = sw["pattern"]
            sw_ang = sw["angle_mod180"]

            z_res = resolve_slab_zone_z(
                base_z_mm=base_z_top_mm,
                base_role=base_role,
                default_thickness_mm=slab_thk_mm,
                drop_offset_mm=(float(rule["drop_mm"]) if r_kind == "drop_offset" else None),
                local_thickness_mm=(float(rule["thickness_mm"]) if r_kind == "local_thickness" else None),
            )
            if not z_res.get("ok"):
                if held_out is not None:
                    held_out.append({
                        "element_id": None,
                        "category": "slab",
                        "storey_id": storey_id,
                        "reason_code": f"legend_slab_z_conflict:{z_res.get('status')}",
                        "evidence_summary": {
                            "view_id": vid,
                            "rule": rule,
                            "reason": z_res.get("reason"),
                        },
                    })
                continue

            for item in in_view:
                if item is sw or item["area"] < 1_000_000.0:
                    continue
                if item["pattern"] != sw_pat or not _angles_compatible_mod180(item["angle_mod180"], sw_ang):
                    continue
                try:
                    g_pg = Polygon([
                        apply_transform_2d((float(x), float(y)), mat)
                        for x, y in list(item["poly"].exterior.coords)[:-1]
                    ]).buffer(0)
                except Exception:
                    continue
                for gp in _extract_polys(g_pg):
                    if gp.area < 500_000.0 or not gp.intersects(host_slab_geom):
                        continue
                    ov = gp.intersection(host_slab_geom).area / gp.area
                    if ov < 0.45 or _overlaps_existing(gp):
                        continue
                    hs = _clean_handles_list([item["handle"], sw["handle"]] + list(rule.get("handles") or []))
                    src_t = "struct_legend_drop_slab" if r_kind == "drop_offset" else "struct_legend_local_thickness"
                    id_tag = "LEGEND-DROP" if r_kind == "drop_offset" else "LEGEND-THK"
                    zones.append({
                        "element_id": f"S-{storey_id}-{id_tag}-{len(zones) + 1}",
                        "polygon": gp,
                        "z_top_mm": float(z_res["z_top_mm"]),
                        "thickness_mm": float(z_res["thickness_mm"]),
                        "label": str(rule.get("text") or src_t),
                        "handles": hs,
                        "source_type": src_t,
                        "file": "structure.dxf",
                        "view_id": vid,
                        "extra_prov": {
                            "surface_role": z_res["surface_role"],
                            "effective_drop_mm": z_res["effective_drop_mm"],
                            "legend_pattern": sw_pat,
                            "legend_swatch_handle": sw["handle"],
                            "hatch_layer": item["layer"],
                            "hatch_scale": item["scale"],
                            "legend_scale": sw["scale"],
                        },
                    })
                    emitted_polys.append(gp)

        # 通道 B：阴影说明降板规则（如 `阴影部分的楼板标高降40mm`，与空心板阴影板厚严格隔离）
        shaded_drop_mm = specs.get("shaded_drop_mm")
        if shaded_drop_mm is not None and specs.get("hollow_shaded_mm") is None:
            z_res = resolve_slab_zone_z(
                base_z_mm=base_z_top_mm,
                base_role=base_role,
                default_thickness_mm=slab_thk_mm,
                drop_offset_mm=float(shaded_drop_mm),
            )
            if not z_res.get("ok"):
                if held_out is not None:
                    held_out.append({
                        "element_id": None,
                        "category": "slab",
                        "storey_id": storey_id,
                        "reason_code": f"shaded_drop_z_conflict:{z_res.get('status')}",
                        "evidence_summary": {
                            "view_id": vid,
                            "shaded_drop_mm": shaded_drop_mm,
                            "reason": z_res.get("reason"),
                        },
                    })
                continue

            # 按 (pattern, angle_bucket) 聚合落入本层主楼板内的候选阴影 HATCH
            grouped: dict[tuple[str, int], list[tuple[Polygon, dict]]] = {}
            for item in in_view:
                if not (500_000.0 <= item["area"] <= 0.70 * host_area):
                    continue
                if item["pattern"] == "SOLID":
                    continue
                try:
                    g_pg = Polygon([
                        apply_transform_2d((float(x), float(y)), mat)
                        for x, y in list(item["poly"].exterior.coords)[:-1]
                    ]).buffer(0)
                except Exception:
                    continue
                for gp in _extract_polys(g_pg):
                    if gp.area < 500_000.0 or not gp.intersects(host_slab_geom):
                        continue
                    if (gp.intersection(host_slab_geom).area / gp.area) < 0.50:
                        continue
                    g_key = (item["pattern"] or "UNNAMED", int(round(item["angle_mod180"] / 5.0)) * 5)
                    grouped.setdefault(g_key, []).append((gp, item))

            if not grouped:
                continue

            # 统计各图案组覆盖面积，禁止在多图案显著竞争或整体误降 >45% 主板时猜测
            group_stats = sorted(
                (
                    (
                        unary_union([gp for gp, _ in items]).intersection(host_slab_geom).area,
                        g_key,
                        items,
                    )
                    for g_key, items in grouped.items()
                ),
                key=lambda t: t[0],
                reverse=True,
            )
            top_area, top_key, top_items = group_stats[0]
            second_area = group_stats[1][0] if len(group_stats) >= 2 else 0.0
            ambiguous_pattern = second_area >= 0.25 * top_area and second_area >= 5_000_000.0
            over_ratio = (top_area / host_area) > 0.45
            if ambiguous_pattern or over_ratio:
                if held_out is not None:
                    held_out.append({
                        "element_id": None,
                        "category": "slab",
                        "storey_id": storey_id,
                        "reason_code": "ambiguous_shaded_drop_hatch" if ambiguous_pattern else "shaded_drop_area_exceeds_guard",
                        "evidence_summary": {
                            "view_id": vid,
                            "shaded_drop_mm": shaded_drop_mm,
                            "top_pattern": top_key[0],
                            "top_area_m2": round(top_area / 1e6, 2),
                            "second_area_m2": round(second_area / 1e6, 2),
                            "host_area_m2": round(host_area / 1e6, 2),
                        },
                    })
                continue

            note_hs = list(specs.get("shaded_drop_handles") or [])
            note_txt = str(specs.get("shaded_drop_text") or f"shaded_drop_{int(round(shaded_drop_mm))}mm")
            for gp, item in top_items:
                if _overlaps_existing(gp):
                    continue
                hs = _clean_handles_list([item["handle"]] + note_hs)
                zones.append({
                    "element_id": f"S-{storey_id}-SHADED-DROP-{len(zones) + 1}",
                    "polygon": gp,
                    "z_top_mm": float(z_res["z_top_mm"]),
                    "thickness_mm": float(z_res["thickness_mm"]),
                    "label": note_txt,
                    "handles": hs,
                    "source_type": "struct_shaded_drop_slab",
                    "file": "structure.dxf",
                    "view_id": vid,
                    "extra_prov": {
                        "surface_role": z_res["surface_role"],
                        "effective_drop_mm": z_res["effective_drop_mm"],
                        "hatch_pattern": item["pattern"],
                        "hatch_layer": item["layer"],
                        "hatch_scale": item["scale"],
                    },
                })
                emitted_polys.append(gp)

    return zones


def _extract_hollow_shaded_zones(
    doc_struct,
    hollow_plan: dict,
    shaded_thk_mm: float,
    z_top_mm: float,
    *,
    id_prefix: str | None = None,
) -> list[dict]:
    """从已对齐空心板结构施工图中提取阴影区域 HATCH 多边形（跳过图例小块 < 1.0 m²）。"""
    if doc_struct is None or not hollow_plan or not hollow_plan.get("frame", {}).get("transform_2d"):
        return []
    bbox = hollow_plan["bbox_mm"]
    mat = hollow_plan["frame"]["transform_2d"]
    vid = str(hollow_plan.get("view_id") or "")
    msp = doc_struct.modelspace()

    # 若视图内存在“阴影区域”图例文字旁的小块 HATCH，优先记录其 pattern_name
    legend_patterns: set[str] = set()
    legend_pts: list[tuple[float, float]] = []
    for ent in msp.query("TEXT MTEXT"):
        t = get_text_content(ent)
        if "阴影区域" in t or "阴影部分" in t:
            tx, ty = get_text_anchor_xy(ent)
            if bbox[0] <= tx <= bbox[2] and bbox[1] <= ty <= bbox[3]:
                legend_pts.append((tx, ty))

    view_hatches: list[tuple[object, str, str, list[Polygon]]] = []
    for h_ent in msp.query("HATCH"):
        dly = decode_layer_name(h_ent.dxf.layer)
        u_ly = dly.upper()
        if any(sk in u_ly for sk in ("COL", "WALL", "REIN", "DIM")) or any(sk in dly for sk in ("柱", "墙", "钢筋", "详图")):
            continue
        polys_dxf = _hatch_to_polygons(h_ent)
        if not polys_dxf:
            continue
        in_view = [p for p in polys_dxf if bbox[0] <= p.centroid.x <= bbox[2] and bbox[1] <= p.centroid.y <= bbox[3]]
        if not in_view:
            continue
        pat = str(h_ent.dxf.get("pattern_name", "") or "").upper()
        view_hatches.append((h_ent, dly, pat, in_view))
        for p in in_view:
            if p.area < 1_000_000.0 and any(math.hypot(p.centroid.x - lx, p.centroid.y - ly) <= 3000.0 for lx, ly in legend_pts):
                if pat:
                    legend_patterns.add(pat)

    zones: list[dict] = []
    for h_ent, dly, pat, in_view in view_hatches:
        u_ly = dly.upper()
        is_thk_layer = any(k in dly for k in ("板厚", "阴影", "楼板", "空心板")) or any(k in u_ly for k in ("HATCH", "SLAB", "SHADOW"))
        matches_legend = bool(legend_patterns) and (pat in legend_patterns)
        if not (is_thk_layer or matches_legend):
            continue
        h_tok, _ = resolve_entity_handle_and_path(h_ent)
        for p_dxf in in_view:
            if p_dxf.area < 1_000_000.0:
                continue  # 跳过图例小块（如 571×309 mm）
            try:
                pg = Polygon([apply_transform_2d((float(x), float(y)), mat) for x, y in list(p_dxf.exterior.coords)[:-1]]).buffer(0)
            except Exception:
                continue
            for g in _extract_polys(pg):
                if g.area < 1_000_000.0:
                    continue
                zone_rec: dict = {
                    "polygon": g,
                    "z_top_mm": float(z_top_mm),
                    "thickness_mm": float(shaded_thk_mm),
                    "label": "hollow_core_shaded",
                    "handles": [h_tok] if h_tok else [],
                    "source_type": "hollow_core_shaded_hatch",
                    "file": "structure.dxf",
                    "view_id": vid,
                    "extra_prov": {"hatch_layer": dly, "hatch_pattern": pat},
                }
                if id_prefix:
                    zone_rec["element_id"] = f"{id_prefix}-{len(zones) + 1}"
                zones.append(zone_rec)
    return zones


def _extract_explicit_struct_drop_zones(
    doc_struct,
    slab_plan: dict | None,
    base_z_top_mm: float,
    slab_thk_mm: float,
    *,
    id_prefix: str | None = None,
) -> list[dict]:
    """
    来源 1（显式结构图降板区）：从已对齐结构板图识别闭合降板多段线 / HATCH 与内部负相对标高
    （如 `H-0.050`、`(-0.050)`、`降板50`、`板面降40mm`）。

    首层/地下室防双重降板护栏：当 `base_z_top_mm <= 50.0` 或裸负标高与 `base_z_top_mm` 相等（±10 mm）时，
    裸 `-0.050` 视为绝对结构标高而非相对降板。
    """
    if doc_struct is None or not slab_plan or not slab_plan.get("frame", {}).get("transform_2d"):
        return []
    bbox = slab_plan["bbox_mm"]
    mat = slab_plan["frame"]["transform_2d"]
    vid = str(slab_plan.get("view_id") or "")
    msp = doc_struct.modelspace()

    # 收集本板图内的降板相对高差文字（排除图例说明行 > 24 字的纯说明文字，除非匹配图例）
    drop_txts: list[tuple[Point, float, str, str | None]] = []
    for ent in msp.query("TEXT MTEXT"):
        t = get_text_content(ent)
        if not t or len(t) > 40:
            continue
        tx, ty = get_text_anchor_xy(ent)
        if not (bbox[0] <= tx <= bbox[2] and bbox[1] <= ty <= bbox[3]):
            continue
        if any(sk in t for sk in ("表示楼板结构标高", "图例", "说明", "电梯基坑")):
            continue
        drop_mm: float | None = None
        m_rel = _DROP_EXPLICIT_REL_ELEV_RE.search(t)
        if m_rel:
            v = float(m_rel.group(1)) * 1000.0
            if 20.0 <= v <= 1000.0:
                drop_mm = v
        if drop_mm is None:
            m_dm = _DROP_MM_RE.search(t)
            if m_dm:
                v = float(m_dm.group(1))
                if 20.0 <= v <= 1000.0:
                    drop_mm = v
        if drop_mm is None:
            m_bare = _DROP_BARE_NEG_ELEV_RE.search(t)
            if m_bare:
                v = float(m_bare.group(1)) * 1000.0
                # 首层/地下层（base_z_top_mm <= 50）或裸负标高恰好等于本层结构标高时，不作相对降板双重扣减
                if (
                    20.0 <= v <= 1000.0
                    and float(base_z_top_mm) > 50.0
                    and abs(-v - float(base_z_top_mm)) > 10.0
                ):
                    drop_mm = v
        if drop_mm is not None:
            th, _ = resolve_entity_handle_and_path(ent)
            drop_txts.append((Point(tx, ty), drop_mm, t, th))

    if not drop_txts:
        return []

    cand_contours: list[tuple[Polygon, str | None]] = []
    for ent in msp.query("LWPOLYLINE"):
        dly = decode_layer_name(ent.dxf.layer)
        u_ly = dly.upper()
        if any(sk in u_ly for sk in ("TK", "FRAME", "AXIS", "GRID", "COL", "REIN", "DIM")) or any(sk in dly for sk in ("图框", "轴", "柱", "钢筋", "标注")):
            continue
        pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
        if len(pts) < 4 or not (ent.closed or math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 10.0):
            continue
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        if not (bbox[0] <= mx <= bbox[2] and bbox[1] <= my <= bbox[3]):
            continue
        try:
            pg = Polygon(pts).buffer(0)
        except Exception:
            continue
        for g in _extract_polys(pg):
            if 500_000.0 <= g.area <= 80_000_000.0:
                h, _ = resolve_entity_handle_and_path(ent)
                cand_contours.append((g, h))

    for h_ent in msp.query("HATCH"):
        dly = decode_layer_name(h_ent.dxf.layer)
        u_ly = dly.upper()
        if any(sk in u_ly for sk in ("COL", "WALL", "REIN")) or any(sk in dly for sk in ("柱", "墙", "钢筋")):
            continue
        h, _ = resolve_entity_handle_and_path(h_ent)
        for g in _hatch_to_polygons(h_ent):
            if bbox[0] <= g.centroid.x <= bbox[2] and bbox[1] <= g.centroid.y <= bbox[3] and 500_000.0 <= g.area <= 80_000_000.0:
                cand_contours.append((g, h))

    # 小轮廓优先匹配内部降板标注，避免整层外框误匹配
    cand_contours.sort(key=lambda it: it[0].area)
    used_txts: set[int] = set()
    zones: list[dict] = []
    for c_poly, c_h in cand_contours:
        hits = [
            (idx, d_mm, txt, th)
            for idx, (pt, d_mm, txt, th) in enumerate(drop_txts)
            if idx not in used_txts and c_poly.covers(pt)
        ]
        if not hits:
            continue
        # 仅当轮廓内全部降板标注一致时采纳
        d_vals = {round(it[1], 1) for it in hits}
        if len(d_vals) != 1:
            continue
        drop_mm = hits[0][1]
        for idx, _, _, _ in hits:
            used_txts.add(idx)
        try:
            g_poly = Polygon([apply_transform_2d((float(x), float(y)), mat) for x, y in list(c_poly.exterior.coords)[:-1]]).buffer(0)
        except Exception:
            continue
        hs = _clean_handles_list([c_h] + [it[3] for it in hits])
        for gp in _extract_polys(g_poly):
            z_rec: dict = {
                "polygon": gp,
                "z_top_mm": float(base_z_top_mm) - float(drop_mm),
                "thickness_mm": float(slab_thk_mm),
                "label": hits[0][2],
                "handles": hs,
                "source_type": "struct_explicit_drop_slab",
                "file": "structure.dxf",
                "view_id": vid,
            }
            if id_prefix:
                z_rec["element_id"] = f"{id_prefix}-{len(zones) + 1}"
            zones.append(z_rec)
    return zones


_ROOM_CATEGORY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "卫生间": ("卫生间", "男厕", "女厕", "男卫生间", "女卫生间", "公卫", "主卫", "洗手间", "厕所", "无障碍卫生间"),
    "阳台": ("阳台", "生活阳台", "景观阳台", "露台"),
    "厨房": ("厨房", "备餐间", "茶水间"),
    "开水间": ("开水间", "茶水间"),
    "洗衣间": ("洗衣间", "洗衣房"),
}


def _parse_decision_target_storeys_and_room_keys(
    obj_txt: str,
    available_storeys: list[str],
) -> tuple[list[str], tuple[str, ...]]:
    """通用解析方案决策对象文字（如 '五层卫生间' -> (['F5'], ('卫生间', '男厕', ...))）。"""
    s = str(obj_txt or "")
    sids: list[str] = []
    avail = set(available_storeys)
    m_f = _STOREY_CN_RE.search(s)
    if m_f:
        n = _parse_floor_num_ext(m_f.group(1))
        if n is not None and f"F{n}" in avail:
            sids.append(f"F{n}")
    if not sids:
        m_fc = re.search(r"(?<![A-Za-z0-9])F([1-9]\d?)(?![A-Za-z0-9])", s, re.IGNORECASE)
        if m_fc and f"F{int(m_fc.group(1))}" in avail:
            sids.append(f"F{int(m_fc.group(1))}")
    if not sids and "首层" in s and "F1" in avail:
        sids.append("F1")
    if not sids and ("屋面" in s or "屋顶" in s) and "RF" in avail:
        sids.append("RF")

    room_keys: list[str] = []
    for cat_key, syns in _ROOM_CATEGORY_SYNONYMS.items():
        if cat_key in s or any(sy in s for sy in syns):
            room_keys.extend(syns)
    return sids, tuple(dict.fromkeys(room_keys))


def _extract_arch_room_labels_for_storey(
    doc_arch,
    arch_views: list[dict] | None,
    arch_frames: dict[str, dict] | None,
    storey_id: str,
    room_keys: tuple[str, ...],
) -> list[dict]:
    """从建筑平面图提取匹配房间标签的全局坐标与真实 DXF 句柄。"""
    if doc_arch is None or not arch_views or not arch_frames or not room_keys:
        return []
    frame = arch_frames.get(storey_id)
    if not frame or not frame.get("transform_2d"):
        return []
    view = next(
        (v for v in arch_views if v.get("view_id") == frame.get("view_id") or storey_id in (v.get("storey_ids") or [])),
        None,
    )
    if view is None or not view.get("bbox_mm"):
        return []
    x0, y0, x1, y1 = view["bbox_mm"]
    mat = frame["transform_2d"]
    out: list[dict] = []
    for ent in doc_arch.modelspace().query("TEXT MTEXT"):
        t = get_text_content(ent)
        if not t or len(t) > 16:
            continue
        if not (t in room_keys or any(k in t for k in room_keys)):
            continue
        tx, ty = get_text_anchor_xy(ent)
        if not (x0 <= tx <= x1 and y0 <= ty <= y1):
            continue
        gx, gy = apply_transform_2d((tx, ty), mat)
        h, _ = resolve_entity_handle_and_path(ent)
        out.append({"name": t, "xy_mm": (gx, gy), "handle": h})
    return out


def build_penthouse_wall_enclosure_roofs(
    rf_walls: list[dict],
    existing_slabs: list[dict],
    storey_elev_map: dict[str, dict],
    slab_thickness_mm: float = 120.0,
    *,
    rf_openings: list[dict] | None = None,
    rf_columns: list[dict] | None = None,
    min_wall_height_mm: float = 1800.0,
    min_room_area_mm2: float = 6_000_000.0,
    min_room_dim_mm: float = 2000.0,
) -> list[dict]:
    """
    基于顶层（RF）通高非女儿墙闭合围合房间自动补建出屋面机房/楼梯间屋面盖板：
    - 仅采纳非女儿墙且净高 >= 1800 mm、顶标高高于最高楼层 + 1800 mm 的墙体；
    - 两阶段形态闭缝（400 mm 贴合墙/门窗/柱 -> 对仍未闭合墙段 950 mm 跨越未建洞口门窗缝）提取外轮廓；
    - 严格校验闭合面积 >= 6 m²、最小旋转外接矩形双边 >= 2000 mm 及内缩 900 mm 非空（杜绝单道直墙或 L/U 型女儿墙误生盖板）；
    - 若已有同标高（±400 mm）ROOF 盖板覆盖 >= 50% 则跳过，防止重复建板；
    - 保留围合墙体真实 DXF 句柄（零 P08 缺失句柄）。
    """
    if not rf_walls or not storey_elev_map:
        return []

    max_storey_z = max(float(storey_elev_map[s]["z_bottom_mm"]) for s in storey_elev_map)
    top_st_id = max(storey_elev_map.keys(), key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]))
    top_st_name = storey_elev_map[top_st_id]["storey_name"]

    tall_items: list[tuple[dict, Polygon, float]] = []
    for w in rf_walls:
        prov = w.get("provenance") or {}
        if (
            prov.get("rf_wall_role") == "parapet"
            or str(prov.get("source_type") or "") == "roof_parapet_wall"
            or str(prov.get("source_detail") or "") == "roof_parapet_wall"
        ):
            continue
        zb = w.get("z_bottom_mm")
        zt = w.get("z_top_mm")
        prof = w.get("profile_mm") or []
        if zb is None or zt is None or len(prof) < 3:
            continue
        zb_f, zt_f = float(zb), float(zt)
        if (zt_f - zb_f) < float(min_wall_height_mm) or zt_f <= max_storey_z + float(min_wall_height_mm):
            continue
        try:
            wp = Polygon(prof)
            if not wp.is_valid:
                wp = wp.buffer(0)
            if wp.is_empty or wp.area <= 0.0:
                continue
        except Exception:
            continue
        for pg_w in _extract_polys(wp):
            if pg_w.area > 0.0:
                tall_items.append((w, pg_w, zt_f))

    if not tall_items:
        return []

    tall_union_400 = unary_union([it[1].buffer(400.0, join_style=2) for it in tall_items])
    aux_polys: list[Polygon] = []
    for aux_list in (rf_openings or (), rf_columns or ()):
        for el in aux_list:
            prof = el.get("profile_mm") or []
            if len(prof) < 3:
                continue
            try:
                ap = Polygon(prof)
                if not ap.is_valid:
                    ap = ap.buffer(0)
                if not ap.is_empty and ap.area > 0.0 and ap.intersects(tall_union_400):
                    aux_polys.extend(_extract_polys(ap))
            except Exception:
                continue

    def _mrr_min_dim(pg: Polygon) -> float:
        mrr = pg.minimum_rotated_rectangle
        if mrr.geom_type != "Polygon":
            return 0.0
        cs = list(mrr.exterior.coords)
        if len(cs) < 5:
            return 0.0
        e1 = math.hypot(cs[1][0] - cs[0][0], cs[1][1] - cs[0][1])
        e2 = math.hypot(cs[2][0] - cs[1][0], cs[2][1] - cs[1][1])
        return min(e1, e2)

    def _is_valid_room_envelope(pg: Polygon) -> bool:
        if pg.area < float(min_room_area_mm2):
            return False
        if _mrr_min_dim(pg) < float(min_room_dim_mm):
            return False
        core = pg.buffer(-900.0, join_style=2)
        if core.is_empty or core.area <= 0.0:
            return False
        return True

    covered_wall_indices: set[int] = set()
    emitted_caps: list[dict] = []
    emitted_polys_with_z: list[tuple[Polygon, float]] = []

    # 收集既有 ROOF 盖板（用于 >=50% 同标高防重）
    existing_roof_polys: list[tuple[Polygon, float]] = []
    for sl in existing_slabs or ():
        if sl.get("predefined_type") != "ROOF" and sl.get("ifc_class") != "IfcRoof":
            continue
        s_zt = sl.get("z_top_mm")
        s_prof = sl.get("profile_mm") or []
        if s_zt is None or len(s_prof) < 3:
            continue
        try:
            sp = Polygon(s_prof, sl.get("holes_mm") or [])
            if not sp.is_valid:
                sp = sp.buffer(0)
            if not sp.is_empty and sp.area > 0.0:
                existing_roof_polys.append((sp, float(s_zt)))
        except Exception:
            continue

    # 预先统计已有 S-PENTHOUSE-WALL-CAP-* 最大编号防撞号
    cap_seq = 0
    for sl in existing_slabs or ():
        m_cap = re.match(r"^S-PENTHOUSE-WALL-CAP-(\d+)$", str(sl.get("element_id") or ""))
        if m_cap:
            cap_seq = max(cap_seq, int(m_cap.group(1)))

    for close_r in (400.0, 950.0):
        rem_indices = [i for i in range(len(tall_items)) if i not in covered_wall_indices]
        if not rem_indices:
            break
        rem_wall_polys = [tall_items[i][1] for i in rem_indices]
        rem_union_chk = unary_union([p.buffer(close_r, join_style=2) for p in rem_wall_polys])
        shapes = [p.buffer(close_r, join_style=2) for p in rem_wall_polys]
        for ap in aux_polys:
            if ap.intersects(rem_union_chk):
                shapes.append(ap.buffer(close_r, join_style=2))
        merged = unary_union(shapes)
        comps = _extract_polys(merged)
        for comp in comps:
            closed_raw = Polygon(comp.exterior).buffer(-close_r, join_style=2)
            for cand_pg in _extract_polys(closed_raw):
                if not _is_valid_room_envelope(cand_pg):
                    continue
                hit_indices = [
                    i for i in rem_indices
                    if cand_pg.buffer(300.0, join_style=2).intersects(tall_items[i][1])
                ]
                has_ring_wall = any(len(tall_items[i][1].interiors) > 0 for i in hit_indices)
                if len(hit_indices) < 3 and not has_ring_wall:
                    continue
                zts = sorted(tall_items[i][2] for i in hit_indices)
                mid = len(zts) // 2
                wall_top = zts[mid] if (len(zts) % 2 == 1) else 0.5 * (zts[mid - 1] + zts[mid])

                # 检查是否已被同标高（±400 mm）ROOF 盖板覆盖 >= 50%
                same_z_roofs = [
                    sp for sp, sz in (existing_roof_polys + emitted_polys_with_z)
                    if abs(sz - wall_top) <= 400.0 and sp.intersects(cand_pg)
                ]
                if same_z_roofs:
                    cov_area = unary_union(same_z_roofs).intersection(cand_pg).area
                    if cov_area / cand_pg.area >= 0.50:
                        covered_wall_indices.update(hit_indices)
                        continue

                cap_seq += 1
                comp_walls = [tall_items[i][0] for i in hit_indices]
                cap_recs = _poly_to_slab_records(
                    cand_pg,
                    f"S-PENTHOUSE-WALL-CAP-{cap_seq}",
                    "ROOF",
                    top_st_id,
                    top_st_name,
                    wall_top,
                    slab_thickness_mm,
                    "penthouse_wall_enclosure_roof",
                    source_handles=_collect_source_handles(comp_walls),
                    source_file="architecture.dxf",
                )
                if cap_recs:
                    emitted_caps.extend(cap_recs)
                    emitted_polys_with_z.append((cand_pg, wall_top))
                    covered_wall_indices.update(hit_indices)

    return emitted_caps


def build_approx_slabs_from_walls(
    walls_by_storey: dict[str, list[dict]],
    storey_elev_map: dict[str, dict],
    slab_thickness_mm: float = 120.0,
    columns_by_storey: dict[str, list[dict]] | None = None,
    stairwells_by_storey: dict[str, list[Polygon]] | None = None,
    struct_info: dict | None = None,
    doc_struct=None,
    beams_by_storey: dict[str, list[dict]] | None = None,
    roof_spot_pts_mm: list[tuple[float, float, float]] | None = None,
    is_pitched_roof: bool = False,
    top_eave_z_mm: float | None = None,
    roof_lines_mm: list[tuple[tuple[float, float], tuple[float, float]]] | None = None,
    *,
    roof_line_handles: list[str] | None = None,
    void_texts_by_storey: dict[str, list[tuple[float, float, str]]] | None = None,
    decisions_res: dict | None = None,
    doc_arch=None,
    arch_views: list[dict] | None = None,
    arch_frames: dict[str, dict] | None = None,
    room_labels_by_storey: dict[str, list[dict]] | None = None,
    openings_by_storey: dict[str, list[dict]] | None = None,
    allow_auto_pad_footing: bool = True,
    allow_delaunay_fallback: bool = True,
    strict_pitched_roof: bool = False,
    polygonize_slabs: bool = True,
    rf_walls: list[dict] | None = None,
    held_out: list[dict] | None = None,
) -> list[dict]:
    """
    基于每层墙体、柱与梁轮廓生成楼板/屋面板（含楼梯井与 S-HOLE 扣洞、空心板 290/340 mm 分区、
    显式与墙体闭合面积守恒降板扣减），并可选附加四通道结构基础 `IfcFooting`。
    """
    slabs: list[dict] = []
    cols_map = columns_by_storey or {}
    beams_map = beams_by_storey or {}
    wells_map = stairwells_by_storey or {}
    b1_footprint: Polygon | None = None
    lowest_slab_geom = None
    storey_outer_geoms: dict[str, object] = {}

    sorted_sids = sorted(
        [sid for sid in walls_by_storey if sid in storey_elev_map],
        key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]),
    )

    for s_idx, storey_id in enumerate(sorted_sids):
        walls = walls_by_storey[storey_id]
        cols = cols_map.get(storey_id, [])
        beams = beams_map.get(storey_id, [])
        if not walls and not cols and not beams:
            continue
        elev = storey_elev_map[storey_id]
        # 仅保留与本层楼板顶标高相符的结构梁（+-450 mm），防止高标高退台裙房屋面梁污染本层楼板外廓
        if elev.get("struct_top_z_mm") is not None and not elev.get("struct_level_fallback"):
            floor_z_ref = float(elev["struct_top_z_mm"])
        else:
            floor_z_ref = float(elev["z_bottom_mm"])
        storey_beams = [
            b for b in beams
            if b.get("z_top_mm") is None or abs(float(b["z_top_mm"]) - floor_z_ref) <= 450.0
        ]
        polys = [Polygon(w["profile_mm"]) for w in walls if len(w["profile_mm"]) >= 3]
        polys.extend(Polygon(c["profile_mm"]) for c in cols if len(c["profile_mm"]) >= 3)
        polys.extend(Polygon(b["profile_mm"]) for b in storey_beams if len(b["profile_mm"]) >= 3)
        polys = [p for p in polys if p.is_valid and p.area > 0]
        if not polys:
            continue

        merged = unary_union([p.buffer(900.0, join_style=2) for p in polys]).buffer(-900.0, join_style=2)
        if merged.is_empty:
            continue
        if merged.geom_type == "MultiPolygon":
            main_area = max(g.area for g in merged.geoms)
            keep_wings = [
                Polygon(g.exterior)
                for g in merged.geoms
                if g.is_valid and g.area >= max(10_000_000.0, 0.12 * main_area)
            ]
            envelope_geom = unary_union(keep_wings) if keep_wings else Polygon(max(merged.geoms, key=lambda g: g.area).exterior)
        else:
            envelope_geom = Polygon(merged.exterior)

        slab_geom = envelope_geom
        slab_src = "wall_col_beam_envelope_slab"
        slab_fb: list[str] = []
        slab_extra: dict = {}
        if polygonize_slabs and len(storey_beams) >= 8:
            pz_geom, pz_info = _polygonize_slab_region(
                walls,
                cols,
                storey_beams,
                envelope_geom,
                void_texts=(void_texts_by_storey or {}).get(storey_id),
            )
            if pz_geom is not None and not pz_geom.is_empty:
                slab_geom = pz_geom
                slab_src = "beam_col_polygonize_slab"
                slab_extra = {"polygonize": pz_info}
            else:
                slab_fb.extend(["slab_envelope_fallback", "slab_polygonize_unclosed"])
                slab_extra = {"polygonize": pz_info}
        else:
            slab_fb.append("slab_envelope_fallback")
            if storey_beams:
                slab_fb.append("slab_beam_framing_insufficient")
        if s_idx == 0:
            lowest_slab_geom = slab_geom
        storey_outer_geoms[storey_id] = slab_geom
        if storey_id.startswith("B"):
            b1_footprint = slab_geom

        slab_src_handles = _collect_source_handles(storey_beams, cols, walls)
        slab_src_file = "structure.dxf" if (storey_beams or any((c.get("provenance") or {}).get("file") == "structure.dxf" for c in cols)) else "architecture.dxf"

        if s_idx > 0:
            hole_src = list(wells_map.get(storey_id, []))
            if not hole_src:
                hole_src = list(wells_map.get(sorted_sids[s_idx - 1], []))
            if hole_src:
                wells_u = unary_union([h for h in hole_src if h.is_valid and h.area > 0])
                diff = slab_geom.difference(wells_u)
                if not diff.is_empty and diff.area > slab_geom.area * 0.4:
                    slab_geom = diff

        # 扣减结构板图中的 S-HOLE / Pkpm_S_Hole / MIF 板洞（防止噪声批扣洞超 25% 板面积）
        struct_holes, hole_handles = _extract_struct_slab_holes(doc_struct, struct_info, storey_id)
        if struct_holes:
            sh_u = unary_union([h for h in struct_holes if h.is_valid and h.area > 0])
            cut_area = sh_u.intersection(slab_geom).area
            if 0.0 < cut_area <= slab_geom.area * 0.25:
                diff_sh = slab_geom.difference(sh_u)
                if not diff_sh.is_empty and diff_sh.area > slab_geom.area * 0.4:
                    slab_geom = diff_sh
                    slab_src_handles = _clean_handles_list(slab_src_handles + hole_handles)[:16]
                    slab_extra = {**slab_extra, "struct_slab_holes": len(struct_holes)}

        storey_thk, hollow_shaded_thk, matched_slab_plan = _resolve_storey_slab_thickness_and_plan(
            struct_info, storey_id, slab_thickness_mm
        )
        storey_slab_plans = _get_storey_slab_plans(struct_info, storey_id)

        floor_fb: list[str] = list(slab_fb)
        if elev.get("struct_top_z_mm") is not None and not elev.get("struct_level_fallback"):
            z_top = float(elev["struct_top_z_mm"])
            base_z_role = SurfaceRole.STRUCTURAL_TOP
        else:
            z_top = float(elev["z_bottom_mm"])
            base_z_role = SurfaceRole.ARCH_FINISH
            if elev.get("struct_level_fallback"):
                floor_fb.append("level_fallback:struct_from_arch")

        # 空心板阴影区域（如 290 mm vs 340/700 mm）、显式结构图降板及图例/阴影降板分区面积守恒扣分
        storey_local_zones: list[dict] = []
        if hollow_shaded_thk is not None and matched_slab_plan is not None and abs(hollow_shaded_thk - storey_thk) > 1.0:
            storey_local_zones.extend(
                _extract_hollow_shaded_zones(
                    doc_struct,
                    matched_slab_plan,
                    hollow_shaded_thk,
                    z_top,
                    id_prefix=f"S-{storey_id}-HOLLOW-SHADED",
                )
            )
        if storey_slab_plans:
            storey_local_zones.extend(
                _extract_legend_and_shaded_slab_zones(
                    doc_struct,
                    storey_slab_plans,
                    slab_geom,
                    storey_id=storey_id,
                    base_z_top_mm=z_top,
                    base_role=base_z_role,
                    slab_thk_mm=storey_thk,
                    held_out=held_out,
                )
            )
        if matched_slab_plan is not None:
            storey_local_zones.extend(
                _extract_explicit_struct_drop_zones(
                    doc_struct,
                    matched_slab_plan,
                    z_top,
                    storey_thk,
                    id_prefix=f"S-{storey_id}-STRUCT-DROP",
                )
            )

        # 若 Tier-1 图例降板/局部板厚填充落入本层结构外框内且覆盖了 beam_col_polygonize_slab 未闭合的阳台/悬挑板带，
        # 先把其真实图纸轮廓并入主板范围（同步避让楼梯井与板洞），避免露台板带漏空导致边梁悬空及临空栏杆误杀。
        if storey_local_zones and slab_geom is not None and not slab_geom.is_empty:
            support_base = (
                unary_union([slab_geom, envelope_geom]).buffer(300.0, join_style=2)
                if (envelope_geom is not None and not envelope_geom.is_empty)
                else slab_geom.buffer(300.0, join_style=2)
            )
            bbox_guard = slab_geom.envelope.buffer(150.0, join_style=2)
            well_guard = None
            if s_idx > 0:
                _hs = list(wells_map.get(storey_id, [])) or list(wells_map.get(sorted_sids[s_idx - 1], []))
                if _hs:
                    well_guard = unary_union([h for h in _hs if h.is_valid and h.area > 0])
            sh_guard = (
                unary_union([h for h in struct_holes if h.is_valid and h.area > 0])
                if struct_holes else None
            )
            extra_drop_fills: list[Polygon] = []
            extra_drop_hs: list[str] = []
            for dz in storey_local_zones:
                if dz.get("source_type") not in ("struct_legend_drop_slab", "struct_legend_local_thickness"):
                    continue
                dz_p = dz.get("polygon")
                if dz_p is None or dz_p.is_empty or not dz_p.is_valid or dz_p.area < 500_000.0:
                    continue
                if dz_p.intersection(bbox_guard).area / dz_p.area < 0.95:
                    continue
                if dz_p.intersection(support_base).area / dz_p.area < 0.75:
                    continue
                ext_gap = dz_p.difference(slab_geom)
                if ext_gap.is_empty or ext_gap.area < 500_000.0:
                    continue
                add_p = dz_p
                if well_guard is not None and not well_guard.is_empty:
                    add_p = add_p.difference(well_guard)
                if sh_guard is not None and not sh_guard.is_empty:
                    add_p = add_p.difference(sh_guard)
                if not add_p.is_empty and add_p.area >= 500_000.0:
                    extra_drop_fills.append(add_p)
                    extra_drop_hs.extend(_clean_handles_list(dz.get("handles")))
            if extra_drop_fills:
                slab_geom = unary_union([slab_geom] + extra_drop_fills).buffer(0)
                storey_outer_geoms[storey_id] = slab_geom
                if s_idx == 0:
                    lowest_slab_geom = slab_geom
                slab_src_handles = _clean_handles_list(slab_src_handles + extra_drop_hs)[:16]

        floor_recs = _poly_to_slab_records(
            slab_geom,
            f"S-{storey_id}-FLOOR",
            "FLOOR",
            storey_id,
            elev["storey_name"],
            z_top,
            storey_thk,
            slab_src,
            fallback_reasons=floor_fb,
            extra_prov={**slab_extra, "surface_role": base_z_role.value},
            source_handles=slab_src_handles,
            source_file=slab_src_file,
        )
        if storey_local_zones and floor_recs:
            refined_floors: list[dict] = []
            for frec in floor_recs:
                m_pieces, d_pieces = apply_area_conserving_drop_slabs(frec, storey_local_zones)
                refined_floors.extend(m_pieces)
                refined_floors.extend(d_pieces)
            floor_recs = refined_floors

        slabs.extend(floor_recs)

        if elev.get("add_top_cap_slab"):
            cap_sid = elev.get("cap_storey_id", storey_id)
            cap_thk, cap_hollow_shaded_thk, cap_slab_plan = _resolve_storey_slab_thickness_and_plan(
                struct_info, cap_sid, slab_thickness_mm
            )
            cap_slab_plans = _get_storey_slab_plans(struct_info, cap_sid)
            cap_fb: list[str] = list(slab_fb)
            if elev.get("cap_struct_top_z_mm") is not None and not elev.get("cap_struct_level_fallback"):
                cap_top = float(elev["cap_struct_top_z_mm"])
                cap_role = SurfaceRole.STRUCTURAL_TOP
            else:
                cap_top = float(elev["z_top_mm"])
                cap_role = SurfaceRole.ARCH_FINISH
                if elev.get("cap_struct_level_fallback"):
                    cap_fb.append("level_fallback:struct_from_arch")

            # 优先由目标屋面层自身结构梁网独立恢复盖板轮廓，禁止盲目把下层大屋面整片复制到小机房屋面！
            cap_own_beams = [
                b for blist in beams_map.values() for b in blist
                if b.get("z_top_mm") is not None and abs(float(b["z_top_mm"]) - cap_top) <= 300.0
            ]
            cap_own_cols = cols_map.get(cap_sid, [])
            cap_own_walls = walls_by_storey.get(cap_sid, [])
            cap_src = "wall_col_beam_envelope_roof"
            cap_src_handles = slab_src_handles
            cap_src_file = slab_src_file
            cap_geom = None
            slab_outer = (
                unary_union([Polygon(g.exterior) for g in slab_geom.geoms if g.geom_type == "Polygon"])
                if slab_geom.geom_type == "MultiPolygon"
                else Polygon(slab_geom.exterior)
            )
            if len(cap_own_beams) >= 4:
                cap_beam_fp = _build_beam_grid_footprint(
                    cap_own_beams,
                    cap_own_cols,
                    cap_own_walls,
                    join_buffer_mm=400.0,
                    min_area_mm2=4_000_000.0,
                )
                if cap_beam_fp is not None and not cap_beam_fp.is_empty:
                    # 坡屋面建筑的檐口由斜向 IfcRoof 屋面板表达，闷顶/顶层平楼板严格服从顶层结构梁网轮廓，
                    # 严禁把下层大露台外轮廓复制到顶层盖板；平屋面建筑在 cov_ratio >= 0.65 时仅保留窄悬挑挑檐带
                    # （内切深度 <= 1300 mm 或面积 < 6 m²），坚决剔除下层大面积退台露空区。
                    cov_ratio = (
                        cap_beam_fp.intersection(slab_outer).area / slab_outer.area
                        if (slab_outer is not None and not slab_outer.is_empty and slab_outer.area > 1.0)
                        else 0.0
                    )
                    if is_pitched_roof:
                        cap_geom = cap_beam_fp
                        cap_src = "struct_beam_grid_roof_cap"
                    elif cov_ratio >= 0.65:
                        extra_diff = slab_outer.difference(cap_beam_fp)
                        beam_touch = cap_beam_fp.buffer(50.0, join_style=2)
                        storey_wall_polys = [
                            Polygon(w["profile_mm"]).buffer(150.0, join_style=2)
                            for w in (walls or [])
                            if len(w.get("profile_mm") or []) >= 3
                            and (
                                w.get("z_top_mm") is None
                                or w.get("z_bottom_mm") is None
                                or (float(w["z_top_mm"]) - float(w["z_bottom_mm"])) >= 1800.0
                            )
                        ]
                        storey_wall_u = unary_union([p for p in storey_wall_polys if p.is_valid and not p.is_empty]) if storey_wall_polys else None
                        keep_eaves: list[Polygon] = []
                        for ep in _extract_polys(extra_diff):
                            if ep.area < 100_000.0 or not ep.intersects(beam_touch):
                                continue
                            is_narrow_eave = (ep.area < 6_000_000.0) or ep.buffer(-650.0, join_style=2).is_empty
                            if is_narrow_eave:
                                keep_eaves.append(ep)
                                continue
                            # 大块外伸区仅在由本层通高实体墙围合外边（非开放露台）时保留
                            if storey_wall_u is not None and not storey_wall_u.is_empty:
                                outer_bdy = ep.boundary.difference(beam_touch)
                                if outer_bdy.length > 100.0:
                                    wall_cov = outer_bdy.intersection(storey_wall_u).length / outer_bdy.length
                                    if wall_cov >= 0.45:
                                        keep_eaves.append(ep)
                        if keep_eaves:
                            cap_geom = unary_union([cap_beam_fp] + keep_eaves).buffer(0)
                            cap_src = "struct_beam_grid_roof_cap_with_eaves"
                        else:
                            cap_geom = cap_beam_fp
                            cap_src = "struct_beam_grid_roof_cap"
                    else:
                        cap_geom = cap_beam_fp
                        cap_src = "struct_beam_grid_roof_cap"
                    cap_src_handles = _collect_source_handles(cap_own_beams, cap_own_cols, cap_own_walls)
                    cap_src_file = "structure.dxf"
                    cap_fb = [r for r in cap_fb if not r.startswith("slab_envelope_fallback")]

            if cap_geom is None:
                cap_geom = slab_outer
                if "lower_footprint_copy_fallback" not in cap_fb:
                    cap_fb.append("lower_footprint_copy_fallback")

            # 扣减目标屋面结构板图中的 S-HOLE 板洞
            cap_struct_holes, cap_hole_hs = _extract_struct_slab_holes(doc_struct, struct_info, cap_sid)
            if cap_struct_holes:
                ch_u = unary_union([h for h in cap_struct_holes if h.is_valid and h.area > 0])
                cut_a = ch_u.intersection(cap_geom).area
                if 0.0 < cut_a <= cap_geom.area * 0.35:
                    diff_ch = cap_geom.difference(ch_u)
                    if not diff_ch.is_empty and diff_ch.area > cap_geom.area * 0.4:
                        cap_geom = diff_ch
                        cap_src_handles = _clean_handles_list(cap_src_handles + cap_hole_hs)[:16]

            cap_recs = _poly_to_slab_records(
                cap_geom,
                f"S-{storey_id}-CAP",
                "ROOF",
                cap_sid,
                elev.get("cap_storey_name", elev["storey_name"]),
                cap_top,
                cap_thk,
                cap_src,
                fallback_reasons=cap_fb,
                extra_prov={**slab_extra, "surface_role": cap_role.value},
                source_handles=cap_src_handles,
                source_file=cap_src_file,
            )
            cap_local_zones: list[dict] = []
            if cap_hollow_shaded_thk is not None and cap_slab_plan is not None and abs(cap_hollow_shaded_thk - cap_thk) > 1.0:
                cap_local_zones.extend(
                    _extract_hollow_shaded_zones(
                        doc_struct,
                        cap_slab_plan,
                        cap_hollow_shaded_thk,
                        cap_top,
                        id_prefix=f"S-{cap_sid}-CAP-HOLLOW-SHADED",
                    )
                )
            if cap_slab_plans:
                cap_local_zones.extend(
                    _extract_legend_and_shaded_slab_zones(
                        doc_struct,
                        cap_slab_plans,
                        cap_geom,
                        storey_id=cap_sid,
                        base_z_top_mm=cap_top,
                        base_role=cap_role,
                        slab_thk_mm=cap_thk,
                        held_out=held_out,
                    )
                )
            if cap_local_zones and cap_recs:
                refined_caps: list[dict] = []
                for crec in cap_recs:
                    mc, dc = apply_area_conserving_drop_slabs(crec, cap_local_zones)
                    refined_caps.extend(mc)
                    refined_caps.extend(dc)
                cap_recs = refined_caps
            slabs.extend(cap_recs)

    # 通用退台/裙房屋面盖板：下层外包络超出上层 > 20 m² 的露空区域按多标高梁簇分区补建 ROOF 屋面板
    for i_pair in range(len(sorted_sids) - 1):
        s_low, s_high = sorted_sids[i_pair], sorted_sids[i_pair + 1]
        g_low = storey_outer_geoms.get(s_low)
        g_high = storey_outer_geoms.get(s_high)
        if g_low is None or g_high is None:
            continue
        exposed_raw = g_low.difference(g_high.buffer(250.0))
        if exposed_raw.is_empty:
            continue
        exp_parts = [exposed_raw] if exposed_raw.geom_type == "Polygon" else list(getattr(exposed_raw, "geoms", []))
        exp_polys = [p for p in exp_parts if p.geom_type == "Polygon" and p.is_valid and p.area >= 20_000_000.0]
        if not exp_polys:
            continue
        exposed = unary_union(exp_polys)
        exposed_margin = exposed.buffer(400.0, join_style=2)
        g_high_guard = g_high.buffer(50.0, join_style=2)
        higher_floor_guards: list[tuple[Polygon, float]] = []
        for s_up in sorted_sids[i_pair + 2:]:
            g_up = storey_outer_geoms.get(s_up)
            if g_up is None or g_up.is_empty:
                continue
            ev_up = storey_elev_map[s_up]
            up_z_ref = (
                float(ev_up["struct_top_z_mm"])
                if (ev_up.get("struct_top_z_mm") is not None and not ev_up.get("struct_level_fallback"))
                else float(ev_up["z_bottom_mm"])
            )
            higher_floor_guards.append((g_up.buffer(50.0, join_style=2), up_z_ref))

        s_high_zb = float(storey_elev_map[s_high]["z_bottom_mm"])
        hi_elev = storey_elev_map[s_high]
        low_elev = storey_elev_map[s_low]
        low_z_ref = (
            float(low_elev["struct_top_z_mm"])
            if (low_elev.get("struct_top_z_mm") is not None and not low_elev.get("struct_level_fallback"))
            else float(low_elev["z_bottom_mm"])
        )
        setback_fb: list[str] = []
        if hi_elev.get("struct_top_z_mm") is not None and not hi_elev.get("struct_level_fallback"):
            default_roof_z = float(hi_elev["struct_top_z_mm"])
        else:
            default_roof_z = s_high_zb
            if hi_elev.get("struct_level_fallback"):
                setback_fb.append("level_fallback:struct_from_arch")

        cand_beams: list[tuple[float, dict, Polygon]] = []
        near_hi_beams: list[tuple[float, dict]] = []
        for blist in beams_map.values():
            for b in blist:
                bprof = b.get("profile_mm")
                bzt = b.get("z_top_mm")
                if not bprof or len(bprof) < 3 or bzt is None:
                    continue
                bz = float(bzt)
                if not (s_high_zb - 300.0 <= bz <= s_high_zb + 6000.0):
                    continue
                if abs(bz - low_z_ref) <= 200.0:
                    continue
                try:
                    bp = Polygon(bprof)
                    if not bp.is_valid:
                        bp = bp.buffer(0)
                    if bp.is_empty or bp.area <= 0.0:
                        continue
                except Exception:
                    continue
                c_pt = bp.centroid
                in_exposed = exposed.contains(c_pt) or (
                    exposed_margin.contains(c_pt) and not g_high_guard.contains(c_pt)
                )
                if not in_exposed:
                    continue
                if any(abs(bz - up_z) <= 450.0 and g_guard.contains(c_pt) for g_guard, up_z in higher_floor_guards):
                    continue
                cand_beams.append((bz, b, bp))
                if bz <= s_high_zb + 1500.0 and exposed.contains(c_pt):
                    near_hi_beams.append((bz, b))

        # 按标高聚簇（300 mm 容差），每簇 >= 4 根梁构成独立标高裙房屋面分区
        cand_beams.sort(key=lambda it: it[0])
        raw_clusters: list[list[tuple[float, dict, Polygon]]] = []
        for item in cand_beams:
            if raw_clusters and (item[0] - raw_clusters[-1][0][0]) <= 300.0:
                raw_clusters[-1].append(item)
            else:
                raw_clusters.append([item])
        valid_clusters = [cl for cl in raw_clusters if len(cl) >= 4]

        def _closest_storey_for_setback_z(z_val: float) -> str:
            cands = [
                sid_c for sid_c in storey_elev_map
                if float(storey_elev_map[sid_c]["z_bottom_mm"]) >= s_high_zb - 500.0
            ]
            if not cands:
                return s_high

            def _st_ref_z(sid_c: str) -> float:
                ev = storey_elev_map[sid_c]
                if ev.get("struct_top_z_mm") is not None and not ev.get("struct_level_fallback"):
                    return float(ev["struct_top_z_mm"])
                return float(ev["z_bottom_mm"])

            return min(cands, key=lambda sid_c: abs(_st_ref_z(sid_c) - z_val))

        emitted_zones: list[dict] = []
        remaining_exposed = exposed
        if valid_clusters:
            cluster_entries: list[tuple[float, list[dict], list[Polygon]]] = []
            for cl in valid_clusters:
                zs_cl = [it[0] for it in cl]
                mid_cl = len(zs_cl) // 2
                med_z = zs_cl[mid_cl] if (len(zs_cl) % 2 == 1) else 0.5 * (zs_cl[mid_cl - 1] + zs_cl[mid_cl])
                cluster_entries.append((med_z, [it[1] for it in cl], [it[2] for it in cl]))
            cluster_entries.sort(key=lambda it: it[0], reverse=True)

            for med_z, cl_beams, cl_polys in cluster_entries:
                if remaining_exposed.is_empty:
                    break
                hull_raw = unary_union([p.buffer(5000.0, join_style=2) for p in cl_polys]).buffer(-5000.0, join_style=2)
                if hull_raw.is_empty:
                    continue
                zone_raw = hull_raw.buffer(300.0, join_style=2).intersection(remaining_exposed)
                zone_polys = [p for p in _extract_polys(zone_raw) if p.area >= 10_000_000.0]
                if not zone_polys:
                    continue
                zone_geom = unary_union(zone_polys)
                target_sid = _closest_storey_for_setback_z(med_z)
                emitted_zones.append({
                    "geom": zone_geom,
                    "z_top": med_z,
                    "storey_id": target_sid,
                    "beams": cl_beams,
                    "fallback_reasons": [],
                })
                remaining_exposed = remaining_exposed.difference(zone_geom.buffer(50.0, join_style=2))

        same_z_zone = next(
            (z for z in emitted_zones if abs(float(z["z_top"]) - default_roof_z) <= 250.0),
            None,
        )
        if same_z_zone is not None:
            if len(emitted_zones) == 1:
                same_z_zone["geom"] = exposed
            elif not remaining_exposed.is_empty:
                merged_same = (
                    unary_union([same_z_zone["geom"], remaining_exposed])
                    .buffer(60.0, join_style=2)
                    .buffer(-60.0, join_style=2)
                    .intersection(exposed)
                )
                if not merged_same.is_empty:
                    same_z_zone["geom"] = merged_same
        else:
            # 若已有不同标高梁簇分区，剔除因梁外皮略内缩产生的细长残边（< 1600 mm 宽），仅保留真实未覆盖退台屋面区
            rem_clean = (
                remaining_exposed.buffer(-800.0, join_style=2).buffer(800.0, join_style=2).intersection(remaining_exposed)
                if emitted_zones
                else remaining_exposed
            )
            rem_polys = [p for p in _extract_polys(rem_clean) if p.area >= 20_000_000.0]
            if rem_polys:
                rem_geom = unary_union(rem_polys)
                fb_z = default_roof_z
                fb_beams: list[dict] = []
                fb_reasons = list(setback_fb)
                if not emitted_zones and len(near_hi_beams) >= 3:
                    nzs = sorted(it[0] for it in near_hi_beams)
                    mid_i = len(nzs) // 2
                    fb_z = nzs[mid_i] if (len(nzs) % 2 == 1) else 0.5 * (nzs[mid_i - 1] + nzs[mid_i])
                    fb_beams = [it[1] for it in near_hi_beams]
                    fb_reasons = []
                emitted_zones.append({
                    "geom": rem_geom,
                    "z_top": fb_z,
                    "storey_id": s_high,
                    "beams": fb_beams,
                    "fallback_reasons": fb_reasons,
                })

        for z_idx, z_info in enumerate(emitted_zones, start=1):
            t_sid = z_info["storey_id"]
            t_beams = z_info["beams"]
            sb_handles = _collect_source_handles(t_beams, cols_map.get(s_low, []), walls_by_storey.get(s_low, []))
            sb_file = "structure.dxf" if t_beams else "architecture.dxf"
            sb_id = (
                f"S-{s_low}-SETBACK-ROOF"
                if len(emitted_zones) == 1
                else f"S-{s_low}-SETBACK-ROOF-Z{int(round(float(z_info['z_top'])))}"
            )
            slabs.extend(_poly_to_slab_records(
                z_info["geom"],
                sb_id,
                "ROOF",
                t_sid,
                storey_elev_map[t_sid]["storey_name"],
                float(z_info["z_top"]),
                slab_thickness_mm,
                "setback_podium_roof",
                fallback_reasons=z_info["fallback_reasons"],
                source_handles=sb_handles,
                source_file=sb_file,
            ))

    # 通用 3D 坡屋面生成：优先调用 Codex subroof 精确等坡求解，其次回退直骨架
    # 坡屋面顶面控制点取自建筑屋顶图（建筑屋面完成面），其竖向总构造厚包含结构斜板与保温/找平/瓦面构造层；
    # 在结构板厚与建筑构造总厚证据未双向闭合前，保留构造总厚 220 mm 并同时记录结构板图实测板厚供审计。
    if is_pitched_roof and sorted_sids:
        top_sid = sorted_sids[-1]
        eave_z = float(top_eave_z_mm) if top_eave_z_mm is not None else float(storey_elev_map[top_sid]["z_bottom_mm"])
        struct_roof_thk_val, _, roof_thk_plan = _resolve_storey_slab_thickness_and_plan(
            struct_info,
            "RF" if _get_storey_slab_plans(struct_info, "RF") else ("ATTIC" if _get_storey_slab_plans(struct_info, "ATTIC") else top_sid),
            slab_thickness_mm,
        )
        arch_assembly_thk_mm = 220.0
        facet_roofs = build_pitched_roof_from_facets(
            roof_lines_mm or [],
            roof_spot_pts_mm,
            top_sid,
            storey_elev_map[top_sid]["storey_name"],
            top_eave_z_mm=eave_z,
            roof_thickness_mm=arch_assembly_thk_mm,
            strict=strict_pitched_roof,
            held_out=held_out,
            roof_line_handles=roof_line_handles,
        )
        if facet_roofs:
            for fr in facet_roofs:
                fr.setdefault("provenance", {}).update({
                    "surface_role": SurfaceRole.ROOF_ASSEMBLY_TOTAL.value,
                    "roof_assembly_thickness_mm": arch_assembly_thk_mm,
                    "struct_roof_slab_thickness_mm": round(float(struct_roof_thk_val), 2),
                    "struct_roof_slab_plan": roof_thk_plan.get("view_id") if roof_thk_plan else None,
                    "thickness_direction": "vertical",
                })
            slabs.extend(facet_roofs)
        elif not allow_delaunay_fallback:
            already_held = held_out is not None and any(
                h.get("reason_code") == "pitched_roof_geometry_invalid" for h in held_out
            )
            if held_out is not None and not already_held:
                held_out.append({
                    "element_id": None,
                    "category": "slab",
                    "storey_id": top_sid,
                    "reason_code": "pitched_roof_skeleton_missing",
                    "evidence_summary": {
                        "roof_line_count": len(roof_lines_mm or []),
                        "roof_spot_count": len(roof_spot_pts_mm or []),
                        "delaunay_fallback": "disabled",
                    },
                })
        elif roof_spot_pts_mm and len(roof_spot_pts_mm) >= 4:
            top_outer = storey_outer_geoms.get(top_sid)
            if top_outer is not None and not top_outer.is_empty:
                pitched = build_pitched_roof_from_spots(
                    roof_spot_pts_mm,
                    top_outer,
                    top_sid,
                    storey_elev_map[top_sid]["storey_name"],
                    top_eave_z_mm=eave_z,
                    roof_thickness_mm=150.0,
                )
                if pitched is not None:
                    slabs.append(pitched)

    # 通用出屋面机房/楼梯间小屋面盖板（基于高于最高楼层的结构梁组）
    if storey_elev_map and beams_map:
        max_storey_z = max(float(storey_elev_map[s]["z_bottom_mm"]) for s in storey_elev_map)
        hi_buckets: dict[int, list[dict]] = {}
        for blist in beams_map.values():
            for b in blist:
                bzt = b.get("z_top_mm")
                bprof = b.get("profile_mm")
                if bzt is None or not bprof or len(bprof) < 3:
                    continue
                if float(bzt) > max_storey_z + 300.0:
                    bkey = int(round(float(bzt) / 200.0)) * 200
                    hi_buckets.setdefault(bkey, []).append(b)
        top_st_id = max(storey_elev_map.keys(), key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]))
        top_st_name = storey_elev_map[top_st_id]["storey_name"]
        ph_idx = 0
        for _, bgroup in sorted(hi_buckets.items()):
            if len(bgroup) < 4:
                continue
            b_polys = [Polygon(b["profile_mm"]) for b in bgroup]
            b_polys = [p.buffer(900.0, join_style=2) for p in b_polys if p.is_valid and p.area > 0]
            if not b_polys:
                continue
            ph_geom = unary_union(b_polys).buffer(-900.0, join_style=2)
            if ph_geom.is_empty:
                continue
            zs_ph = sorted(float(b["z_top_mm"]) for b in bgroup)
            mid_ph = len(zs_ph) // 2
            ph_zt = zs_ph[mid_ph] if (len(zs_ph) % 2 == 1) else 0.5 * (zs_ph[mid_ph - 1] + zs_ph[mid_ph])
            ph_idx += 1
            slabs.extend(_poly_to_slab_records(
                ph_geom,
                f"S-PENTHOUSE-ROOF-{ph_idx}",
                "ROOF",
                top_st_id,
                top_st_name,
                ph_zt,
                slab_thickness_mm,
                "penthouse_high_beam_roof",
                source_handles=_collect_source_handles(bgroup),
                source_file="structure.dxf",
            ))

    # 通用出屋面机房/楼梯间闭合墙体屋面盖板（当高标高结构梁缺失但 RF 通高非女儿墙围合闭合房间时补盖）
    if storey_elev_map:
        cand_rf_walls: list[dict] = []
        if rf_walls is not None:
            cand_rf_walls = list(rf_walls)
        else:
            for sid_rf, ev_rf in storey_elev_map.items():
                st_nm = str(ev_rf.get("storey_name") or "")
                if sid_rf == "RF" or "屋顶" in st_nm or "屋面" in st_nm:
                    cand_rf_walls.extend(walls_by_storey.get(sid_rf) or [])
        if cand_rf_walls:
            slabs.extend(
                build_penthouse_wall_enclosure_roofs(
                    cand_rf_walls,
                    slabs,
                    storey_elev_map,
                    slab_thickness_mm=slab_thickness_mm,
                    rf_openings=(openings_by_storey or {}).get("RF"),
                    rf_columns=cols_map.get("RF"),
                )
            )

    if sorted_sids:
        low_sid = sorted_sids[0]
        low_elev = storey_elev_map[low_sid]
        low_z = float(low_elev["z_bottom_mm"])
        f1_z = float(storey_elev_map.get("F1", low_elev)["z_bottom_mm"])
        sinfo = struct_info or {}
        found_top_z = sinfo.get("foundation_top_z_mm")
        if sinfo.get("is_raft_foundation") and found_top_z is not None and float(found_top_z) <= low_z:
            raft_t = float(sinfo.get("raft_thickness_mm", 600.0))
            if lowest_slab_geom is not None and not lowest_slab_geom.is_empty:
                raft_geom, raft_outline_hs = _extract_raft_outline_from_struct(
                    doc_struct, sinfo, lowest_slab_geom
                )
                if raft_geom is not None and not raft_geom.is_empty:
                    raft_src = "struct_raft_foundation_outline"
                    raft_handles = _clean_handles_list(
                        raft_outline_hs + _collect_source_handles(cols_map.get(low_sid, []), beams_map.get(low_sid, []))
                    )[:16]
                else:
                    raft_geom = lowest_slab_geom.buffer(400.0, join_style=2)
                    raft_src = "struct_raft_foundation"
                    raft_handles = _collect_source_handles(cols_map.get(low_sid, []), beams_map.get(low_sid, []), walls_by_storey.get(low_sid, []))
                slabs.extend(_poly_to_slab_records(
                    raft_geom,
                    f"FT-{low_sid}-RAFT",
                    "BASESLAB",
                    low_sid,
                    low_elev["storey_name"],
                    float(found_top_z),
                    raft_t,
                    raft_src,
                    source_handles=raft_handles,
                    source_file="structure.dxf",
                ))
        else:
            extracted_ft = _extract_footings_from_struct(
                doc_struct, struct_info, low_sid, low_elev["storey_name"],
                low_z, slab_thickness_mm,
                b1_footprint=b1_footprint, f1_z_mm=f1_z,
                held_out=held_out,
            )
            slabs.extend(extracted_ft)
            if len(extracted_ft) < 4 and found_top_z is not None and float(found_top_z) < low_z - 200.0 and not allow_auto_pad_footing:
                if held_out is not None:
                    held_out.append({
                        "element_id": None,
                        "category": "slab",
                        "storey_id": low_sid,
                        "reason_code": "missing_foundation_geometry" if not extracted_ft else "foundation_geometry_incomplete",
                        "evidence_summary": {
                            "extracted_footing_count": len(extracted_ft),
                            "foundation_top_z_mm": float(found_top_z),
                            "lowest_storey_column_count": len(cols_map.get(low_sid, [])),
                            "auto_pad_footing": "disabled",
                        },
                    })
            if len(extracted_ft) < 4 and found_top_z is not None and float(found_top_z) < low_z - 200.0 and allow_auto_pad_footing:
                low_cols = cols_map.get(low_sid, [])
                pad_polys: list[Polygon] = []
                for col in low_cols:
                    cp = Polygon(col["profile_mm"])
                    if not cp.is_valid or cp.area <= 0:
                        continue
                    cminx, cminy, cmaxx, cmaxy = cp.bounds
                    short_s = min(cmaxx - cminx, cmaxy - cminy)
                    expand = min(1200.0, max(700.0, 1.15 * short_s))
                    pad_polys.append(cp.buffer(expand, join_style=2))
                if pad_polys:
                    u_pads = unary_union(pad_polys)
                    pad_list = [u_pads] if u_pads.geom_type == "Polygon" else list(getattr(u_pads, "geoms", []))
                    pad_seq = 0
                    for pg in pad_list:
                        if pg.geom_type != "Polygon" or not pg.is_valid or pg.area < 360000.0:
                            continue
                        simp = Polygon(pg.exterior).simplify(15.0, preserve_topology=True)
                        coords = [[round(float(x), 2), round(float(y), 2)] for x, y in list(simp.exterior.coords)[:-1]]
                        if len(coords) < 3:
                            continue
                        pad_seq += 1
                        slabs.append({
                            "element_id": f"FT-{low_sid}-PAD-{pad_seq:03d}",
                            "category": "slab",
                            "ifc_class": "IfcFooting",
                            "predefined_type": "PAD_FOOTING",
                            "storey_id": low_sid,
                            "storey_name": low_elev["storey_name"],
                            "geometry_type": "vertical_extrusion",
                            "profile_mm": coords,
                            "z_bottom_mm": round(float(found_top_z) - 750.0, 2),
                            "z_top_mm": round(float(found_top_z), 2),
                            "host_id": None,
                            "parent_id": None,
                            "provenance": {
                                "file": "structure.dxf",
                                "view_id": low_sid,
                                "source_type": "column_pad_footing_auto",
                                "fallback_reasons": ["column_pad_footing_auto_heuristic"],
                            },
                            "fallback_reasons": ["column_pad_footing_auto_heuristic"],
                            "confidence": 0.55,
                            "warnings": [],
                        })

    # 落实 Codex decisions 选中的“结构图降板”条款：
    # 来源 2（墙体闭合房间降板）：基于房间标签 + 双尺度墙体闭缝提取降板轮廓，与宿主楼板执行严格面积守恒扣洞；
    # 仅在无法提取稳定有效轮廓时透明记入 held_out（严禁猜测）。
    if decisions_res:
        openings_map = openings_by_storey or {}
        room_lbl_map = room_labels_by_storey or {}
        for ch in decisions_res.get("choices") or []:
            opt = ch.get("option") or {}
            if str(opt.get("method") or "") != "结构图降板" or opt.get("struct_top_z_mm") is None:
                continue
            drop_z = float(opt["struct_top_z_mm"])
            drop_thk = float(opt.get("thickness_mm") or slab_thickness_mm)
            obj_txt = str(ch.get("object") or "")
            target_sids, room_keys = _parse_decision_target_storeys_and_room_keys(obj_txt, sorted_sids)
            applied_any = False

            for tsid in target_sids:
                # 包含本层全部未降 FLOOR 板块（含普通板与空心板阴影分区），支持跨阴影/非阴影边界房间降板
                host_indices = [
                    i for i, s in enumerate(slabs)
                    if s.get("storey_id") == tsid
                    and s.get("ifc_class") == "IfcSlab"
                    and s.get("predefined_type") == "FLOOR"
                    and abs(float(s.get("z_top_mm", 0.0)) - drop_z) > 10.0
                ]
                if not host_indices:
                    continue
                lbls = [
                    it for it in (room_lbl_map.get(tsid) or [])
                    if not room_keys or str(it.get("name") or "") in room_keys or any(k in str(it.get("name") or "") for k in room_keys)
                ]
                if not lbls:
                    lbls = _extract_arch_room_labels_for_storey(doc_arch, arch_views, arch_frames, tsid, room_keys)
                if not lbls:
                    continue

                enclosing_polys = [
                    Polygon(w["profile_mm"])
                    for w in (walls_by_storey.get(tsid) or [])
                    if len(w.get("profile_mm") or []) >= 3
                ]
                enclosing_polys.extend(
                    Polygon(op["profile_mm"])
                    for op in (openings_map.get(tsid) or [])
                    if op.get("category") == "door" and len(op.get("profile_mm") or []) >= 3
                )
                enclosing_polys = [p for p in enclosing_polys if p.is_valid and p.area > 0.0]
                if not enclosing_polys:
                    continue
                walls_union = unary_union(enclosing_polys)

                # 先基于本层完整合体楼板提取一次房间轮廓，避免已被空心板阴影扣分后的子板割裂房间
                host_polys_by_idx: dict[int, Polygon] = {}
                for hi in host_indices:
                    rec_h = slabs[hi]
                    try:
                        hp = Polygon(rec_h["profile_mm"], rec_h.get("holes_mm") or []).buffer(0)
                    except Exception:
                        continue
                    if not hp.is_empty and hp.area > 0.0:
                        host_polys_by_idx[hi] = hp
                if not host_polys_by_idx:
                    continue
                full_floor_geom = unary_union(list(host_polys_by_idx.values())).buffer(0)
                full_floor_polys = _extract_polys(full_floor_geom)
                if not full_floor_polys:
                    continue

                extracted_zones: list[dict] = []
                seen_rooms: list[Polygon] = []
                for lbl in lbls:
                    xy = lbl.get("xy_mm")
                    if not xy or len(xy) < 2:
                        continue
                    pt = Point(float(xy[0]), float(xy[1]))
                    host_shell = next((fp for fp in full_floor_polys if fp.buffer(50.0).covers(pt)), None)
                    if host_shell is None:
                        continue
                    room_pg = extract_wall_closed_room_polygon(host_shell, walls_union, pt)
                    if room_pg is None:
                        continue
                    if any(room_pg.intersection(sr).area > 1.0 for sr in seen_rooms):
                        continue
                    seen_rooms.append(room_pg)
                    extracted_zones.append({
                        "element_id": f"S-{tsid}-DROP-{len(extracted_zones) + 1}",
                        "polygon": room_pg,
                        "z_top_mm": drop_z,
                        "thickness_mm": drop_thk,
                        "label": str(lbl.get("name") or obj_txt),
                        "handles": _clean_handles_list([lbl.get("handle")]),
                        "source_type": "decision_wall_closed_drop_slab",
                        "file": "architecture.dxf",
                        "view_id": tsid,
                        "extra_prov": {"decision_id": ch.get("id"), "decision_object": obj_txt},
                    })
                if not extracted_zones:
                    continue

                # 将提取出的房间降板分别扣减到所有相交的宿主楼板子件上，保持每片面积守恒
                new_slabs: list[dict] = []
                for i_s, rec in enumerate(slabs):
                    host_poly = host_polys_by_idx.get(i_s)
                    if host_poly is None:
                        new_slabs.append(rec)
                        continue
                    hit_zones = [
                        z for z in extracted_zones
                        if host_poly.intersects(z["polygon"]) and host_poly.intersection(z["polygon"]).area >= 1000.0
                    ]
                    if not hit_zones:
                        new_slabs.append(rec)
                        continue
                    m_pieces, d_pieces = apply_area_conserving_drop_slabs(rec, hit_zones)
                    if d_pieces:
                        new_slabs.extend(m_pieces)
                        new_slabs.extend(d_pieces)
                        applied_any = True
                    else:
                        new_slabs.append(rec)
                slabs = new_slabs

            if not applied_any and held_out is not None:
                held_out.append({
                    "element_id": None,
                    "category": "slab",
                    "storey_id": ",".join(target_sids) if target_sids else "DECISION_DROP",
                    "reason_code": "drop_slab_contour_pending_verification",
                    "evidence_summary": {
                        "decision_id": ch.get("id"),
                        "object": obj_txt,
                        "struct_top_z_mm": drop_z,
                    },
                })

    return _ensure_unique_slab_ids(_dedupe_overlapping_slabs(slabs))
