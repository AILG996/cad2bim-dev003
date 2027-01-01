# -*- coding: utf-8 -*-
"""
Axis-Aware Local Vector & Image Cropper (`BlueprintAgent v1` style) for `cad2bim.agent`.

Inverse-transforms a global-mm conflict bounding box back into DXF local space via
`np.linalg.inv(frame["transform_2d"])`, extracts bounded local vector & text primitives,
identifies intersecting/bracketing grid axes, and optionally renders a headless Agg PNG
with axis-number bubbles cleanly repasted along all four outer margins.
"""

from __future__ import annotations

from collections import Counter
import io
import math
from pathlib import Path
import re
from typing import Any
import warnings

import numpy as np

from cad2bim.views.dxf_utils import (
    decode_dxf_escapes,
    get_effective_handle,
    get_text_anchor_xy,
    get_text_content,
    is_grid_line_layer,
    resolve_entity_handle_and_path,
)

_EMPTY_BLOCK = object()


def _apply_2d(mat: np.ndarray, x: float, y: float) -> tuple[float, float]:
    vec = mat @ np.array([float(x), float(y), 1.0], dtype=float)
    return (float(vec[0]), float(vec[1]))


def _bboxes_overlap(
    a_minx: float,
    a_miny: float,
    a_maxx: float,
    a_maxy: float,
    b_minx: float,
    b_miny: float,
    b_maxx: float,
    b_maxy: float,
) -> bool:
    if not all(
        math.isfinite(v)
        for v in (a_minx, a_miny, a_maxx, a_maxy, b_minx, b_miny, b_maxx, b_maxy)
    ):
        return False
    return not (a_maxx < b_minx or a_minx > b_maxx or a_maxy < b_miny or a_miny > b_maxy)


def _point_in_box(x: float, y: float, minx: float, miny: float, maxx: float, maxy: float) -> bool:
    return minx <= x <= maxx and miny <= y <= maxy


def _select_bracketing_axes(
    axes_map: dict[str, Any] | None,
    w_min: float,
    w_max: float,
    *,
    global_axes_map: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Return all axes inside `[w_min, w_max]` plus the immediate nearest axis strictly
    below `w_min` and strictly above `w_max` so the crop window is always bracketed.
    """
    if not isinstance(axes_map, dict) or not axes_map:
        return []
    parsed: list[tuple[float, str]] = []
    for raw_lbl, raw_coord in axes_map.items():
        try:
            c = float(raw_coord)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(c):
            continue
        parsed.append((c, str(raw_lbl)))
    if not parsed:
        return []
    parsed.sort(key=lambda item: (item[0], item[1]))

    inside: list[tuple[float, str]] = []
    below: list[tuple[float, str]] = []
    above: list[tuple[float, str]] = []
    for c, lbl in parsed:
        if w_min <= c <= w_max:
            inside.append((c, lbl))
        elif c < w_min:
            below.append((c, lbl))
        else:
            above.append((c, lbl))

    selected: list[tuple[float, str, bool]] = []
    if below:
        c, lbl = below[-1]
        selected.append((c, lbl, False))
    for c, lbl in inside:
        selected.append((c, lbl, True))
    if above:
        c, lbl = above[0]
        selected.append((c, lbl, False))

    g_map = global_axes_map if isinstance(global_axes_map, dict) else {}
    out: list[dict[str, Any]] = []
    for c, lbl, in_win in selected:
        rec: dict[str, Any] = {
            "label": lbl,
            "dxf_coord_mm": round(c, 2),
            "in_window": in_win,
        }
        if lbl in g_map:
            try:
                rec["global_coord_mm"] = round(float(g_map[lbl]), 2)
            except (TypeError, ValueError):
                pass
        out.append(rec)
    return out


def _entity_xy_bbox(ent) -> tuple[float, float, float, float] | None:
    """Compute finite 2D AABB for a single supported DXF entity, or None if unavailable."""
    et = ent.dxftype()
    try:
        if et == "LINE":
            s, e = ent.dxf.start, ent.dxf.end
            coords = (float(s.x), float(s.y), float(e.x), float(e.y))
            if not all(math.isfinite(v) for v in coords):
                return None
            return (min(coords[0], coords[2]), min(coords[1], coords[3]), max(coords[0], coords[2]), max(coords[1], coords[3]))
        if et == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in ent.get_points("xy")]
            if not pts:
                return None
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            if not (all(math.isfinite(v) for v in xs) and all(math.isfinite(v) for v in ys)):
                return None
            return (min(xs), min(ys), max(xs), max(ys))
        if et in ("CIRCLE", "ARC"):
            c = ent.dxf.center
            cx, cy, r = float(c.x), float(c.y), abs(float(ent.dxf.radius))
            if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(r)):
                return None
            return (cx - r, cy - r, cx + r, cy + r)
        if et in ("TEXT", "MTEXT"):
            tx, ty = get_text_anchor_xy(ent)
            if not (math.isfinite(tx) and math.isfinite(ty)):
                return None
            return (tx, ty, tx, ty)
    except Exception:
        return None
    return None


def _transform_bbox_by_insert(
    local_bbox: tuple[float, float, float, float], ins_ent
) -> tuple[float, float, float, float] | None:
    """Transform a block's local 2D bbox corners by an INSERT matrix44; return None if unsafe to prune."""
    try:
        if int(ins_ent.dxf.get("row_count", 1) or 1) > 1 or int(ins_ent.dxf.get("column_count", 1) or 1) > 1:
            return None
        mat = ins_ent.matrix44()
        x0, y0, x1, y1 = local_bbox
        corners = (
            mat.transform((x0, y0, 0.0)),
            mat.transform((x1, y0, 0.0)),
            mat.transform((x1, y1, 0.0)),
            mat.transform((x0, y1, 0.0)),
        )
        xs = [float(p.x) for p in corners]
        ys = [float(p.y) for p in corners]
        if not (all(math.isfinite(v) for v in xs) and all(math.isfinite(v) for v in ys)):
            return None
        return (min(xs), min(ys), max(xs), max(ys))
    except Exception:
        return None


def _get_block_local_bbox(
    doc,
    block_name: str,
    cache: dict[tuple[str, int], Any],
    visiting: set[str],
    remaining_depth: int,
) -> tuple[float, float, float, float] | object | None:
    """
    Compute and cache a block's local 2D AABB across all crop-relevant entities (including
    nested INSERTs up to `remaining_depth`).
    Returns:
      - `(minx, miny, maxx, maxy)`: finite local AABB safe for transformed overlap pruning;
      - `_EMPTY_BLOCK`: block has zero crop-relevant entities (safe to skip);
      - `None`: extents unknown (e.g. cycle, MINSERT, or unreadable entity) -> DO NOT prune.
    """
    key = (block_name, remaining_depth)
    if key in cache:
        return cache[key]
    if block_name in visiting:
        return None
    try:
        blk = doc.blocks.get(block_name)
    except Exception:
        cache[key] = None
        return None
    if blk is None:
        cache[key] = _EMPTY_BLOCK
        return _EMPTY_BLOCK

    visiting.add(block_name)
    minx = miny = math.inf
    maxx = maxy = -math.inf
    unknown = False
    has_any = False

    try:
        for ent in blk:
            et = ent.dxftype()
            if et in ("LINE", "LWPOLYLINE", "CIRCLE", "ARC", "TEXT", "MTEXT"):
                bb = _entity_xy_bbox(ent)
                if bb is None:
                    unknown = True
                    break
                has_any = True
                minx = min(minx, bb[0])
                miny = min(miny, bb[1])
                maxx = max(maxx, bb[2])
                maxy = max(maxy, bb[3])
            elif et == "INSERT" and remaining_depth > 0:
                sub_name = str(ent.dxf.get("name", "") or "")
                if not sub_name:
                    continue
                sub_bb = _get_block_local_bbox(doc, sub_name, cache, visiting, remaining_depth - 1)
                if sub_bb is _EMPTY_BLOCK:
                    continue
                if sub_bb is None:
                    unknown = True
                    break
                t_bb = _transform_bbox_by_insert(sub_bb, ent)
                if t_bb is None:
                    unknown = True
                    break
                has_any = True
                minx = min(minx, t_bb[0])
                miny = min(miny, t_bb[1])
                maxx = max(maxx, t_bb[2])
                maxy = max(maxy, t_bb[3])
    except Exception:
        unknown = True
    finally:
        visiting.discard(block_name)

    if unknown:
        result: Any = None
    elif not has_any:
        result = _EMPTY_BLOCK
    else:
        result = (minx, miny, maxx, maxy)
    cache[key] = result
    return result


def _iter_crop_entities(doc, win_bounds: tuple[float, float, float, float], max_depth: int = 2):
    """
    Safely yield `(entity, effective_layer, insert_path)` from modelspace, expanding INSERT
    blocks whose transformed block bounding box intersects `win_bounds` (or whose bbox is
    unknown). Supports whole-floor / sheet-wrapper INSERTs anchored far from the crop window.
    """
    dxf_xmin, dxf_ymin, dxf_xmax, dxf_ymax = win_bounds
    block_bbox_cache: dict[tuple[str, int], Any] = {}

    def _walk(entities, depth: int, inherited_layer: str | None, insert_path: tuple[str, ...]):
        for ent in entities:
            et = ent.dxftype()
            raw_ly = str(ent.dxf.get("layer", "") or "")
            eff_ly = inherited_layer if (inherited_layer and raw_ly == "0") else raw_ly
            if et in ("LINE", "LWPOLYLINE", "CIRCLE", "ARC", "TEXT", "MTEXT"):
                yield ent, eff_ly, insert_path
            elif et == "INSERT" and depth < max_depth:
                blk_name = str(ent.dxf.get("name", "") or "")
                if not blk_name:
                    continue
                remaining_depth = max_depth - 1 - depth
                local_bb = _get_block_local_bbox(doc, blk_name, block_bbox_cache, set(), remaining_depth)
                if local_bb is _EMPTY_BLOCK:
                    continue
                if local_bb is not None:
                    world_bb = _transform_bbox_by_insert(local_bb, ent)
                    if world_bb is not None and not _bboxes_overlap(
                        world_bb[0], world_bb[1], world_bb[2], world_bb[3],
                        dxf_xmin, dxf_ymin, dxf_xmax, dxf_ymax,
                    ):
                        continue
                ins_h, _ = resolve_entity_handle_and_path(ent, insert_path)
                next_path = (
                    (*insert_path, ins_h)
                    if (ins_h and (not insert_path or insert_path[-1] != ins_h))
                    else insert_path
                )
                try:
                    children = list(ent.virtual_entities())
                except Exception:
                    continue
                yield from _walk(children, depth + 1, eff_ly, next_path)

    yield from _walk(doc.modelspace(), 0, None, ())


def _render_crop_png(
    out_png: Path,
    dxf_window: tuple[float, float, float, float],
    focus_dxf_corners: list[tuple[float, float]],
    primitives: list[dict[str, Any]],
    texts: list[dict[str, Any]],
    v_axes: list[dict[str, Any]],
    h_axes: list[dict[str, Any]],
    title: str,
) -> None:
    """Headless Agg matplotlib renderer with axis-number bubbles repasted on all 4 outer margins."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Arc, Circle, Polygon as MplPolygon, Rectangle

    dxf_xmin, dxf_ymin, dxf_xmax, dxf_ymax = dxf_window
    w = max(dxf_xmax - dxf_xmin, 100.0)
    h = max(dxf_ymax - dxf_ymin, 100.0)
    margin_x = 0.14 * w
    margin_y = 0.14 * h

    fig = Figure(figsize=(8.0, 8.0 * min(1.5, max(0.65, h / w))), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.set_facecolor("#FFFFFF")
    ax.set_aspect("equal", adjustable="box")

    # 1. Crop window border & unpadded conflict focus polygon
    ax.add_patch(
        Rectangle(
            (dxf_xmin, dxf_ymin),
            w,
            h,
            fill=False,
            edgecolor="#94A3B8",
            linewidth=0.9,
            linestyle="-",
            zorder=1,
        )
    )
    if len(focus_dxf_corners) >= 3:
        ax.add_patch(
            MplPolygon(
                focus_dxf_corners,
                closed=True,
                facecolor="#FEE2E2",
                edgecolor="#DC2626",
                linewidth=1.3,
                linestyle="--",
                alpha=0.28,
                zorder=2,
            )
        )

    # 2. Local grid reference lines inside window
    for vax in v_axes:
        if vax["in_window"]:
            vx = float(vax["dxf_coord_mm"])
            ax.plot(
                [vx, vx],
                [dxf_ymin, dxf_ymax],
                color="#EF4444",
                linewidth=0.75,
                linestyle=(0, (6, 3, 1.5, 3)),
                alpha=0.65,
                zorder=2,
            )
    for hax in h_axes:
        if hax["in_window"]:
            hy = float(hax["dxf_coord_mm"])
            ax.plot(
                [dxf_xmin, dxf_xmax],
                [hy, hy],
                color="#EF4444",
                linewidth=0.75,
                linestyle=(0, (6, 3, 1.5, 3)),
                alpha=0.65,
                zorder=2,
            )

    # 3. Cropped vector primitives
    for prim in primitives:
        ptype = prim["type"]
        layer = prim.get("layer", "")
        is_grid = is_grid_line_layer(layer)
        color = "#FCA5A5" if is_grid else "#1E293B"
        lw = 0.6 if is_grid else 1.15
        ls = "--" if is_grid else "-"
        if ptype == "LINE":
            p0, p1 = prim["p0"], prim["p1"]
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, linewidth=lw, linestyle=ls, zorder=3)
        elif ptype == "LWPOLYLINE":
            pts = prim["points"]
            if len(pts) >= 2:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                if prim.get("closed"):
                    xs.append(pts[0][0])
                    ys.append(pts[0][1])
                ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, zorder=3)
        elif ptype == "CIRCLE":
            cx, cy = prim["center"]
            r = float(prim["radius"])
            ax.add_patch(
                Circle((cx, cy), r, fill=False, edgecolor="#2563EB", linewidth=0.95, zorder=3)
            )
        elif ptype == "ARC":
            cx, cy = prim["center"]
            r = float(prim["radius"])
            ax.add_patch(
                Arc(
                    (cx, cy),
                    width=2.0 * r,
                    height=2.0 * r,
                    angle=0.0,
                    theta1=float(prim.get("start_angle", 0.0)),
                    theta2=float(prim.get("end_angle", 90.0)),
                    edgecolor="#0D9488",
                    linewidth=0.95,
                    zorder=3,
                )
            )

    # 4. Local text annotations
    for txt in texts:
        tx, ty = float(txt["x"]), float(txt["y"])
        label_str = str(txt["text"])[:48]
        ax.text(
            tx,
            ty,
            label_str,
            fontsize=7.0,
            color="#0F172A",
            ha="left",
            va="bottom",
            clip_on=True,
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "#FEF9C3", "edgecolor": "#CA8A04", "alpha": 0.78, "lw": 0.5},
            zorder=5,
        )

    # 5. Repaste axis-number bubbles neatly along all four outer margins (BlueprintAgent v1)
    bubble_style = {
        "boxstyle": "circle,pad=0.28",
        "facecolor": "#FFFFFF",
        "edgecolor": "#B91C1C",
        "linewidth": 1.25,
    }
    off_badge_style = {
        "boxstyle": "circle,pad=0.24",
        "facecolor": "#FEF2F2",
        "edgecolor": "#991B1B",
        "linewidth": 0.9,
        "linestyle": "--",
    }

    y_top_badge = dxf_ymax + 0.55 * margin_y
    y_bot_badge = dxf_ymin - 0.55 * margin_y
    for vax in v_axes:
        vx = float(vax["dxf_coord_mm"])
        in_win = bool(vax["in_window"])
        bx = min(dxf_xmax, max(dxf_xmin, vx))
        lbl = str(vax["label"]) if in_win else (f"<{vax['label']}" if vx < dxf_xmin else f"{vax['label']}>")
        style = bubble_style if in_win else off_badge_style
        for by, edge_y in ((y_top_badge, dxf_ymax), (y_bot_badge, dxf_ymin)):
            ax.plot([bx, bx], [edge_y, by], color="#B91C1C", linewidth=0.75, zorder=4)
            ax.text(
                bx,
                by,
                lbl,
                fontsize=7.5,
                fontweight="bold",
                color="#991B1B",
                ha="center",
                va="center",
                bbox=style,
                zorder=6,
            )

    x_left_badge = dxf_xmin - 0.55 * margin_x
    x_right_badge = dxf_xmax + 0.55 * margin_x
    for hax in h_axes:
        hy = float(hax["dxf_coord_mm"])
        in_win = bool(hax["in_window"])
        by = min(dxf_ymax, max(dxf_ymin, hy))
        lbl = str(hax["label"]) if in_win else (f"v{hax['label']}" if hy < dxf_ymin else f"^{hax['label']}")
        style = bubble_style if in_win else off_badge_style
        for bx, edge_x in ((x_left_badge, dxf_xmin), (x_right_badge, dxf_xmax)):
            ax.plot([edge_x, bx], [by, by], color="#B91C1C", linewidth=0.75, zorder=4)
            ax.text(
                bx,
                by,
                lbl,
                fontsize=7.5,
                fontweight="bold",
                color="#991B1B",
                ha="center",
                va="center",
                bbox=style,
                zorder=6,
            )

    ax.set_xlim(dxf_xmin - margin_x, dxf_xmax + margin_x)
    ax.set_ylim(dxf_ymin - margin_y, dxf_ymax + margin_y)
    ax.set_title(title, fontsize=9.0, color="#0F172A", pad=8)
    ax.set_xlabel("DXF Local X (mm)", fontsize=7.5, color="#475569")
    ax.set_ylabel("DXF Local Y (mm)", fontsize=7.5, color="#475569")
    ax.tick_params(labelsize=6.5, colors="#64748B")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fig.savefig(str(out_png), format="png", dpi=150, bbox_inches="tight")


def crop_conflict_region(
    doc,
    frame: dict[str, Any],
    bbox_mm: list[float],
    *,
    pad_mm: float = 1500.0,
    out_png: Path | str | None = None,
    max_entities: int = 400,
) -> dict[str, Any]:
    """
    Extract a bounded axis-aware local vector/text summary around a global-mm conflict `bbox_mm`,
    and optionally render a headless PNG with repasted outer-margin axis bubbles.
    """
    if not isinstance(bbox_mm, (list, tuple)) or len(bbox_mm) != 4:
        raise ValueError("bbox_mm must be a 4-element list [xmin, ymin, xmax, ymax]")
    raw_t = frame.get("transform_2d") if isinstance(frame, dict) else None
    if raw_t is None:
        raise ValueError("frame must provide a 3x3 'transform_2d' matrix")
    t_mat = np.asarray(raw_t, dtype=float)
    if t_mat.shape != (3, 3) or not np.isfinite(t_mat).all():
        raise ValueError("frame['transform_2d'] must be a finite 3x3 matrix")
    try:
        t_inv = np.linalg.inv(t_mat)
    except np.linalg.LinAlgError as exc:
        raise ValueError("frame['transform_2d'] is singular and non-invertible") from exc
    if not np.isfinite(t_inv).all():
        raise ValueError("inverse of frame['transform_2d'] contains non-finite values")

    try:
        bx0, by0, bx1, by1 = [float(v) for v in bbox_mm]
        pad_raw = float(pad_mm)
    except (TypeError, ValueError) as exc:
        raise ValueError("bbox_mm and pad_mm must be finite numeric values") from exc
    if not all(math.isfinite(v) for v in (bx0, by0, bx1, by1, pad_raw)):
        raise ValueError("bbox_mm and pad_mm must be finite numbers")

    g_xmin, g_xmax = min(bx0, bx1), max(bx0, bx1)
    g_ymin, g_ymax = min(by0, by1), max(by0, by1)
    pad = max(0.0, pad_raw)
    p_xmin, p_ymin, p_xmax, p_ymax = g_xmin - pad, g_ymin - pad, g_xmax + pad, g_ymax + pad

    # Transform padded & unpadded global corners back into DXF local space
    padded_corners_dxf = [
        _apply_2d(t_inv, gx, gy)
        for gx, gy in ((p_xmin, p_ymin), (p_xmax, p_ymin), (p_xmax, p_ymax), (p_xmin, p_ymax))
    ]
    focus_corners_dxf = [
        _apply_2d(t_inv, gx, gy)
        for gx, gy in ((g_xmin, g_ymin), (g_xmax, g_ymin), (g_xmax, g_ymax), (g_xmin, g_ymax))
    ]
    dxf_xmin = min(p[0] for p in padded_corners_dxf)
    dxf_xmax = max(p[0] for p in padded_corners_dxf)
    dxf_ymin = min(p[1] for p in padded_corners_dxf)
    dxf_ymax = max(p[1] for p in padded_corners_dxf)
    win_bounds = (dxf_xmin, dxf_ymin, dxf_xmax, dxf_ymax)

    cap = max(1, int(max_entities))
    raw_texts: list[dict[str, Any]] = []
    raw_primitives: list[dict[str, Any]] = []
    total_seen = 0

    for ent, eff_layer, insert_path in _iter_crop_entities(doc, win_bounds):
        et = ent.dxftype()
        layer = decode_dxf_escapes(str(eff_layer or ""))
        resolved_h, _ = resolve_entity_handle_and_path(ent, insert_path)
        handle = resolved_h or get_effective_handle(ent, insert_path)

        if et in ("TEXT", "MTEXT"):
            tx, ty = get_text_anchor_xy(ent)
            if not _point_in_box(tx, ty, dxf_xmin, dxf_ymin, dxf_xmax, dxf_ymax):
                continue
            txt = get_text_content(ent)
            if not txt:
                continue
            total_seen += 1
            raw_texts.append({
                "x": round(tx, 2),
                "y": round(ty, 2),
                "text": txt,
                "layer": layer,
                "type": et,
                "handle": handle,
            })
        elif et == "LINE":
            s = ent.dxf.start
            e = ent.dxf.end
            x0, y0, x1, y1 = float(s.x), float(s.y), float(e.x), float(e.y)
            if not _bboxes_overlap(
                min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), dxf_xmin, dxf_ymin, dxf_xmax, dxf_ymax
            ):
                continue
            total_seen += 1
            raw_primitives.append({
                "type": "LINE",
                "layer": layer,
                "p0": [round(x0, 2), round(y0, 2)],
                "p1": [round(x1, 2), round(y1, 2)],
                "bbox": [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
                "seg_count": 1,
                "handle": handle,
            })
        elif et == "LWPOLYLINE":
            try:
                pts = [(float(p[0]), float(p[1])) for p in ent.get_points("xy")]
            except Exception:
                continue
            if len(pts) < 2:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            if not _bboxes_overlap(min(xs), min(ys), max(xs), max(ys), dxf_xmin, dxf_ymin, dxf_xmax, dxf_ymax):
                continue
            total_seen += 1
            closed = bool(ent.closed)
            seg_n = len(pts) if closed else max(1, len(pts) - 1)
            raw_primitives.append({
                "type": "LWPOLYLINE",
                "layer": layer,
                "points": [[round(p[0], 2), round(p[1], 2)] for p in pts],
                "closed": closed,
                "bbox": [min(xs), min(ys), max(xs), max(ys)],
                "seg_count": seg_n,
                "handle": handle,
            })
        elif et == "CIRCLE":
            c = ent.dxf.center
            cx, cy, r = float(c.x), float(c.y), abs(float(ent.dxf.radius))
            if not _bboxes_overlap(cx - r, cy - r, cx + r, cy + r, dxf_xmin, dxf_ymin, dxf_xmax, dxf_ymax):
                continue
            total_seen += 1
            raw_primitives.append({
                "type": "CIRCLE",
                "layer": layer,
                "center": [round(cx, 2), round(cy, 2)],
                "radius": round(r, 2),
                "bbox": [cx - r, cy - r, cx + r, cy + r],
                "seg_count": 1,
                "handle": handle,
            })
        elif et == "ARC":
            c = ent.dxf.center
            cx, cy, r = float(c.x), float(c.y), abs(float(ent.dxf.radius))
            if not _bboxes_overlap(cx - r, cy - r, cx + r, cy + r, dxf_xmin, dxf_ymin, dxf_xmax, dxf_ymax):
                continue
            total_seen += 1
            raw_primitives.append({
                "type": "ARC",
                "layer": layer,
                "center": [round(cx, 2), round(cy, 2)],
                "radius": round(r, 2),
                "start_angle": round(float(ent.dxf.start_angle), 2),
                "end_angle": round(float(ent.dxf.end_angle), 2),
                "bbox": [cx - r, cy - r, cx + r, cy + r],
                "seg_count": 1,
                "handle": handle,
            })

    # Prioritize texts within the bounded `max_entities` budget so labels are never drowned out.
    text_budget = min(len(raw_texts), max(1, cap // 2) if raw_primitives else cap)
    texts = raw_texts[:text_budget]
    prim_budget = max(0, cap - len(texts))
    primitives = raw_primitives[:prim_budget]
    truncated = (len(texts) + len(primitives)) < total_seen

    entity_counts = Counter(t["type"] for t in texts)
    entity_counts.update(p["type"] for p in primitives)
    segment_count = sum(int(p.get("seg_count", 1)) for p in primitives)

    layer_stats: dict[str, dict[str, Any]] = {}
    all_vec_xs: list[float] = []
    all_vec_ys: list[float] = []
    for p in primitives:
        ly = p["layer"]
        b = p["bbox"]
        all_vec_xs.extend((b[0], b[2]))
        all_vec_ys.extend((b[1], b[3]))
        st = layer_stats.get(ly)
        if st is None:
            layer_stats[ly] = {
                "entity_count": 1,
                "segment_count": int(p.get("seg_count", 1)),
                "bbox_dxf_mm": [b[0], b[1], b[2], b[3]],
            }
        else:
            st["entity_count"] += 1
            st["segment_count"] += int(p.get("seg_count", 1))
            sb = st["bbox_dxf_mm"]
            st["bbox_dxf_mm"] = [min(sb[0], b[0]), min(sb[1], b[1]), max(sb[2], b[2]), max(sb[3], b[3])]
    for st in layer_stats.values():
        st["bbox_dxf_mm"] = [round(v, 2) for v in st["bbox_dxf_mm"]]

    vec_bbox = (
        [round(min(all_vec_xs), 2), round(min(all_vec_ys), 2), round(max(all_vec_xs), 2), round(max(all_vec_ys), 2)]
        if all_vec_xs
        else None
    )

    v_axes = _select_bracketing_axes(
        frame.get("v_axes_dxf_mm"),
        dxf_xmin,
        dxf_xmax,
        global_axes_map=frame.get("global_x_axes_mm"),
    )
    h_axes = _select_bracketing_axes(
        frame.get("h_axes_dxf_mm"),
        dxf_ymin,
        dxf_ymax,
        global_axes_map=frame.get("global_y_axes_mm"),
    )

    png_path_str: str | None = None
    if out_png is not None:
        png_path = Path(out_png)
        vid = str(frame.get("view_id") or "VIEW")
        _render_crop_png(
            png_path,
            win_bounds,
            focus_corners_dxf,
            primitives,
            texts,
            v_axes,
            h_axes,
            title=f"Conflict Crop [{vid}] | Texts={len(texts)} | Vecs={len(primitives)}",
        )
        png_path_str = str(png_path)

    return {
        "view_id": frame.get("view_id"),
        "bbox_global_mm": [round(g_xmin, 2), round(g_ymin, 2), round(g_xmax, 2), round(g_ymax, 2)],
        "padded_bbox_global_mm": [round(p_xmin, 2), round(p_ymin, 2), round(p_xmax, 2), round(p_ymax, 2)],
        "bbox_dxf_mm": [round(dxf_xmin, 2), round(dxf_ymin, 2), round(dxf_xmax, 2), round(dxf_ymax, 2)],
        "pad_mm": round(pad, 2),
        "v_axes": v_axes,
        "h_axes": h_axes,
        "texts": [
            {"x": t["x"], "y": t["y"], "text": t["text"], "layer": t["layer"], "handle": t["handle"]}
            for t in texts
        ],
        "entity_counts": dict(entity_counts),
        "segment_count": segment_count,
        "vector_bbox_dxf_mm": vec_bbox,
        "layers_summary": layer_stats,
        "total_entities_in_window": total_seen,
        "truncated": truncated,
        "max_entities": cap,
        "png_path": png_path_str,
    }


_SILL_NOTE_TEXT_RE = re.compile(
    r"(?:窗台高(?:度)?|窗台标高|台高|CTH)\s*[=:：]?\s*(\d+(?:\.\d{1,3})?)\s*(mm|m|米)?",
    re.IGNORECASE,
)


def _safe_float_vc(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _parse_sill_note_mm(note: dict[str, Any]) -> float | None:
    """Extract a sill height in mm from a structured section/elevation/detail note dict."""
    for key in ("sill_height_mm", "sill_mm"):
        v = _safe_float_vc(note.get(key))
        if v is not None:
            return v
    raw_text = str(note.get("text") or note.get("note") or "")
    if raw_text:
        m = _SILL_NOTE_TEXT_RE.search(raw_text)
        if m:
            raw_num = m.group(1)
            unit = (m.group(2) or "").lower()
            v = _safe_float_vc(raw_num)
            if v is not None:
                if unit in {"m", "米"} or ("." in raw_num and 0.0 < v < 10.0):
                    return round(v * 1000.0, 2)
                return round(v, 2)
    return None


def collect_opening_sill_candidates(
    opening: dict[str, Any],
    *,
    group_openings: list[dict[str, Any]] | None = None,
    same_storey_openings: list[dict[str, Any]] | None = None,
    same_storey_doors: list[dict[str, Any]] | None = None,
    section_or_elev_notes: list[dict[str, Any]] | None = None,
    opening_schedule: dict[str, dict[str, Any]] | None = None,
    storey_z_mm: float | None = None,
    storey_height_mm: float | None = None,
) -> dict[str, Any]:
    """
    Collect bounded sill-height candidates for an `OPENING_SILL_DEFAULT` review item,
    explicitly separating direct/corroborated evidence from weak inference (`door_head_align`).

    Safety invariant:
    - `cand_door_head_align` is ALWAYS marked `evidence_strength="weak_inference"` and
      `auto_applicable=False` so same-storey door heights can NEVER silently overwrite
      the baseline window sill without a second independent source of evidence.
    """
    eid = str(opening.get("element_id") or "")
    sid = str(opening.get("storey_id") or "").strip()
    prov = opening.get("provenance") if isinstance(opening.get("provenance"), dict) else {}
    fe = prov.get("field_evidence") if isinstance(prov.get("field_evidence"), dict) else {}
    sill_fe = fe.get("sill_height_mm") if isinstance(fe.get("sill_height_mm"), dict) else {}

    mark = str(
        opening.get("code")
        or prov.get("code")
        or opening.get("mark")
        or prov.get("mark")
        or ""
    ).replace(" ", "").strip().upper()
    base_mark = mark.split(".")[0] if mark else ""

    win_h = _safe_float_vc(opening.get("height_mm"))
    if win_h is None or win_h <= 0.0:
        zb_o = _safe_float_vc(opening.get("z_bottom_mm"))
        zt_o = _safe_float_vc(opening.get("z_top_mm"))
        win_h = (zt_o - zb_o) if (zb_o is not None and zt_o is not None and zt_o > zb_o) else 1500.0

    cur_sill = _safe_float_vc(sill_fe.get("value"))
    if cur_sill is None:
        cur_sill = _safe_float_vc(opening.get("sill_mm"))
    if cur_sill is None:
        cur_sill = 900.0

    eff_storey_z = _safe_float_vc(storey_z_mm)
    if eff_storey_z is None:
        zb_o = _safe_float_vc(opening.get("z_bottom_mm"))
        eff_storey_z = (zb_o - cur_sill) if zb_o is not None else 0.0

    eff_storey_h = _safe_float_vc(storey_height_mm)
    if eff_storey_h is None:
        eff_storey_h = _safe_float_vc(opening.get("storey_height_mm"))
    if eff_storey_h is None or eff_storey_h <= 0.0:
        eff_storey_h = max(3000.0, cur_sill + win_h + 300.0)

    def _sill_fits(val_mm: float) -> bool:
        return math.isfinite(val_mm) and val_mm >= 0.0 and (val_mm + win_h <= eff_storey_h + 1e-6)

    candidates: list[dict[str, Any]] = []

    # 1. Baseline retention candidate (always present)
    candidates.append({
        "candidate_id": "cand_keep_baseline",
        "sill_height_mm": round(cur_sill, 2),
        "source_kind": "default_baseline",
        "evidence_strength": "baseline",
        "evidence_ids": [eid] if eid else [],
        "auto_applicable": True,
        "rationale": "Retain current compliant baseline sill height unless direct or corroborated evidence overrides it.",
    })

    # 2. Direct section / elevation / detail note candidates
    sec_idx = 0
    seen_direct_vals: set[int] = set()
    for note in section_or_elev_notes or []:
        if not isinstance(note, dict):
            continue
        n_sid = str(note.get("storey_id") or "").strip()
        if n_sid and sid and n_sid.upper() != sid.upper():
            continue
        n_mark = str(note.get("mark") or note.get("code") or "").replace(" ", "").strip().upper()
        if n_mark and (not mark or (n_mark not in {mark, base_mark} and n_mark.split(".")[0] != base_mark)):
            continue
        n_eids = [str(e) for e in (note.get("element_ids") or []) if e]
        if n_eids and (not eid or eid not in n_eids):
            continue

        sill_val = _parse_sill_note_mm(note)
        if sill_val is None or not _sill_fits(sill_val):
            continue
        bucket = int(round(sill_val / 5.0))
        if bucket in seen_direct_vals:
            continue
        seen_direct_vals.add(bucket)
        ev_ids: list[str] = []
        for k in ("evidence_id", "handle", "note_id", "view_id"):
            if note.get(k):
                ev_ids.append(str(note[k]))
        for h in note.get("handles") or []:
            if h and str(h) not in ev_ids:
                ev_ids.append(str(h))
        cid = "cand_section_or_elev" if sec_idx == 0 else f"cand_section_or_elev_{sec_idx + 1}"
        sec_idx += 1
        candidates.append({
            "candidate_id": cid,
            "sill_height_mm": round(sill_val, 2),
            "source_kind": str(note.get("source_kind") or "section_or_elevation_note"),
            "evidence_strength": "direct",
            "evidence_ids": ev_ids,
            "auto_applicable": True,
            "rationale": str(note.get("text") or "Direct sill elevation extracted from section/elevation/detail view."),
        })

    # Optional direct schedule sill lookup if opening_schedule carries explicit sill_mm
    if isinstance(opening_schedule, dict) and (mark or base_mark):
        sched_row = opening_schedule.get(mark) or opening_schedule.get(base_mark)
        if isinstance(sched_row, dict):
            sched_sill = _safe_float_vc(
                sched_row.get("sill_mm") if sched_row.get("sill_mm") is not None else sched_row.get("sill_height_mm")
            )
            if sched_sill is not None and _sill_fits(sched_sill):
                bucket = int(round(sched_sill / 5.0))
                if bucket not in seen_direct_vals:
                    seen_direct_vals.add(bucket)
                    candidates.append({
                        "candidate_id": "cand_schedule_direct",
                        "sill_height_mm": round(sched_sill, 2),
                        "source_kind": "opening_schedule",
                        "evidence_strength": "direct",
                        "evidence_ids": [f"schedule:{mark or base_mark}"],
                        "auto_applicable": True,
                        "rationale": f"Direct sill height from opening schedule for {mark or base_mark}.",
                    })

    # 3. Same-group corroborated verified peer openings (strictly within the same group_openings!)
    verified_peers_by_bucket: dict[int, list[tuple[float, str]]] = {}
    for peer in group_openings or []:
        if not isinstance(peer, dict):
            continue
        p_eid = str(peer.get("element_id") or "")
        if eid and p_eid == eid:
            continue
        p_prov = peer.get("provenance") if isinstance(peer.get("provenance"), dict) else {}
        p_fe = p_prov.get("field_evidence") if isinstance(p_prov.get("field_evidence"), dict) else {}
        p_sill_fe = p_fe.get("sill_height_mm") if isinstance(p_fe.get("sill_height_mm"), dict) else {}
        if str(p_sill_fe.get("status") or "") != "verified":
            continue
        if str(p_sill_fe.get("source") or "") == "default_900":
            continue
        p_sill = _safe_float_vc(
            p_sill_fe.get("value") if p_sill_fe.get("value") is not None else peer.get("sill_mm")
        )
        if p_sill is None or not _sill_fits(p_sill):
            continue
        bkt = int(round(p_sill / 5.0))
        verified_peers_by_bucket.setdefault(bkt, []).append((p_sill, p_eid or "peer"))

    if verified_peers_by_bucket:
        ranked_buckets = sorted(
            verified_peers_by_bucket.items(),
            key=lambda kv: (-len(kv[1]), kv[0]),
        )
        best_vals = ranked_buckets[0][1]
        mean_sill = sum(v for v, _ in best_vals) / len(best_vals)
        peer_ids = sorted(set(pid for _, pid in best_vals))
        candidates.append({
            "candidate_id": "cand_same_group_verified",
            "sill_height_mm": round(mean_sill, 2),
            "source_kind": "same_group_verified_opening",
            "evidence_strength": "corroborated",
            "evidence_ids": peer_ids,
            "auto_applicable": True,
            "support_count": len(peer_ids),
            "rationale": (
                f"Corroborated by {len(peer_ids)} verified peer opening(s) in the exact same "
                f"(storey_id, mark, orientation, enclosure_side) group."
            ),
        })

    # 4. Weak inference: same-storey ground-resting door head alignment (STRICTLY auto_applicable=False!)
    doors_pool: list[dict[str, Any]] = []
    if same_storey_doors is not None:
        doors_pool = [d for d in same_storey_doors if isinstance(d, dict)]
    elif same_storey_openings is not None:
        doors_pool = [
            o for o in same_storey_openings
            if isinstance(o, dict)
            and (str(o.get("category") or "").lower() == "door" or o.get("ifc_class") == "IfcDoor")
        ]

    ground_door_heights: list[tuple[int, float, str]] = []
    for d in doors_pool:
        d_sid = str(d.get("storey_id") or "").strip()
        if sid and d_sid and d_sid.upper() != sid.upper():
            continue
        d_zb = _safe_float_vc(d.get("z_bottom_mm"))
        d_sill = _safe_float_vc(d.get("sill_mm"))
        is_ground = False
        if d_zb is not None:
            is_ground = abs(d_zb - eff_storey_z) <= 20.0
        elif d_sill is not None:
            is_ground = abs(d_sill) <= 20.0
        if not is_ground:
            continue
        d_h = _safe_float_vc(d.get("height_mm"))
        if d_h is None or d_h <= 0.0:
            d_zt = _safe_float_vc(d.get("z_top_mm"))
            if d_zb is not None and d_zt is not None and d_zt > d_zb:
                d_h = d_zt - d_zb
        if d_h is None or d_h <= 0.0:
            continue
        d_eid = str(d.get("element_id") or "")
        ground_door_heights.append((int(round(d_h / 10.0) * 10), d_h, d_eid))

    total_ground_doors = len(ground_door_heights)
    if total_ground_doors >= 3:
        h_counter = Counter(bucket_h for bucket_h, _, _ in ground_door_heights)
        top_bucket_h, top_votes = h_counter.most_common(1)[0]
        if top_votes >= 3 and top_votes > (total_ground_doors / 2.0):
            matching = [(dh, did) for bh, dh, did in ground_door_heights if bh == top_bucket_h]
            dominant_door_h = sum(dh for dh, _ in matching) / len(matching)
            inferred_sill = round(dominant_door_h - win_h, 2)
            if 0.0 <= inferred_sill <= (eff_storey_h - win_h + 1e-6):
                door_ids = sorted(did for _, did in matching if did)
                candidates.append({
                    "candidate_id": "cand_door_head_align",
                    "sill_height_mm": inferred_sill,
                    "source_kind": "same_storey_door_head_align",
                    "evidence_strength": "weak_inference",
                    "evidence_ids": door_ids,
                    "auto_applicable": False,
                    "door_head_height_mm": round(dominant_door_h, 2),
                    "vote_count": top_votes,
                    "total_ground_doors": total_ground_doors,
                    "guard_reason": "weak_inference_requires_independent_corroboration",
                    "rationale": (
                        f"Weak inference from {top_votes}/{total_ground_doors} same-storey ground doors "
                        f"(H_door={dominant_door_h:.0f} mm - win_h={win_h:.0f} mm = {inferred_sill:.0f} mm); "
                        f"strictly forbidden from auto-applying without independent corroborating evidence."
                    ),
                })

    # Deterministic offline recommendation: ONLY among auto_applicable=True candidates!
    strength_rank = {"direct": 0, "corroborated": 1, "baseline": 2, "weak_inference": 9}
    auto_cands = [c for c in candidates if c.get("auto_applicable") is True]
    auto_cands.sort(key=lambda c: (strength_rank.get(str(c.get("evidence_strength")), 9), str(c.get("candidate_id"))))
    recommended_id = auto_cands[0]["candidate_id"] if auto_cands else "cand_keep_baseline"

    return {
        "element_id": eid,
        "storey_id": sid,
        "mark": mark,
        "window_height_mm": round(win_h, 2),
        "current_sill_mm": round(cur_sill, 2),
        "storey_z_mm": round(eff_storey_z, 2),
        "storey_height_mm": round(eff_storey_h, 2),
        "candidates": candidates,
        "recommended_candidate_id": recommended_id,
        "has_direct_or_corroborated": any(
            c.get("evidence_strength") in {"direct", "corroborated"} for c in candidates
        ),
    }


def _extract_opening_global_bbox(opening: dict[str, Any]) -> list[float] | None:
    prof = opening.get("void_profile_mm") or opening.get("profile_mm") or []
    if isinstance(prof, (list, tuple)) and len(prof) >= 3:
        xs: list[float] = []
        ys: list[float] = []
        for p in prof:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                px, py = _safe_float_vc(p[0]), _safe_float_vc(p[1])
                if px is not None and py is not None:
                    xs.append(px)
                    ys.append(py)
        if xs and ys:
            return [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)]
    center = opening.get("center_mm")
    if isinstance(center, (list, tuple)) and len(center) >= 2:
        cx, cy = _safe_float_vc(center[0]), _safe_float_vc(center[1])
        if cx is not None and cy is not None:
            half_w = max(250.0, 0.5 * (_safe_float_vc(opening.get("width_mm")) or 1000.0))
            return [round(cx - half_w, 2), round(cy - half_w, 2), round(cx + half_w, 2), round(cy + half_w, 2)]
    return None


def _resolve_frame_for_storey(
    storey_id: str,
    frames: dict[str, dict[str, Any]] | None,
    views: list[dict[str, Any]] | None,
) -> dict[str, Any] | None:
    if not isinstance(frames, dict) or not frames:
        return None
    if storey_id in frames and isinstance(frames[storey_id], dict):
        return frames[storey_id]
    for v in views or []:
        if not isinstance(v, dict):
            continue
        vid = str(v.get("view_id") or "")
        sids = [str(s) for s in (v.get("storey_ids") or [])]
        if storey_id in sids and vid in frames and isinstance(frames[vid], dict):
            return frames[vid]
    return None


def build_opening_requery_bundle(
    doc_arch,
    opening: dict[str, Any],
    frames: dict[str, dict[str, Any]] | None,
    views: list[dict[str, Any]] | None = None,
    *,
    candidates_doc: dict[str, Any] | None = None,
    group_key: tuple[str, str, str, str] | list[str] | None = None,
    pad_mm: float = 1500.0,
    render_png: bool = False,
    out_png: Path | str | None = None,
    max_entities: int = 200,
) -> dict[str, Any]:
    """
    Build a structured local-requery context bundle for Wave 2 `resolve_relation(issue, candidates, evidence)`.
    Default mode is pure structured JSON with ZERO image rendering overhead (`render_png=False`).
    Set `render_png=True` with `out_png` to optionally render an axis-aware local vector PNG crop.
    """
    eid = str(opening.get("element_id") or "")
    sid = str(opening.get("storey_id") or "")
    prov = opening.get("provenance") if isinstance(opening.get("provenance"), dict) else {}
    mark = str(opening.get("code") or prov.get("code") or opening.get("mark") or "").strip().upper()
    bbox_mm = _extract_opening_global_bbox(opening)
    frame = _resolve_frame_for_storey(sid, frames, views)

    crop_summary: dict[str, Any] | None = None
    if doc_arch is not None and frame is not None and bbox_mm is not None and frame.get("transform_2d") is not None:
        eff_png = out_png if (render_png and out_png is not None) else None
        try:
            crop_summary = crop_conflict_region(
                doc_arch,
                frame,
                bbox_mm,
                pad_mm=pad_mm,
                out_png=eff_png,
                max_entities=max_entities,
            )
        except Exception:
            crop_summary = None

    v_axes = list(crop_summary.get("v_axes") or []) if crop_summary else []
    h_axes = list(crop_summary.get("h_axes") or []) if crop_summary else []
    nearby_texts = list(crop_summary.get("texts") or []) if crop_summary else []
    nearby_handles: list[str] = []
    seen_h: set[str] = set()
    for t in nearby_texts:
        h = t.get("handle")
        if h and str(h) not in seen_h:
            seen_h.add(str(h))
            nearby_handles.append(str(h))

    eff_cands_doc = (
        candidates_doc
        if isinstance(candidates_doc, dict)
        else collect_opening_sill_candidates(opening)
    )

    return {
        "issue_type": "OPENING_SILL_DEFAULT",
        "element_id": eid,
        "storey_id": sid,
        "mark": mark,
        "group_key": list(group_key) if group_key is not None else None,
        "bbox_global_mm": bbox_mm,
        "view_id": frame.get("view_id") if isinstance(frame, dict) else None,
        "axis_span": {
            "x_axes": [ax["label"] for ax in v_axes],
            "y_axes": [ax["label"] for ax in h_axes],
            "v_axes": v_axes,
            "h_axes": h_axes,
        },
        "nearby_texts": nearby_texts,
        "nearby_text_handles": nearby_handles,
        "vector_summary": (
            {
                "bbox_dxf_mm": crop_summary.get("bbox_dxf_mm"),
                "entity_counts": crop_summary.get("entity_counts"),
                "segment_count": crop_summary.get("segment_count"),
                "layers_summary": crop_summary.get("layers_summary"),
                "truncated": crop_summary.get("truncated"),
            }
            if crop_summary
            else None
        ),
        "field_evidence": dict(prov.get("field_evidence") or {}),
        "candidates_doc": eff_cands_doc,
        "candidates": list(eff_cands_doc.get("candidates") or []),
        "recommended_candidate_id": eff_cands_doc.get("recommended_candidate_id"),
        "png_path": crop_summary.get("png_path") if crop_summary else None,
    }


# ---------------------------------------------------------------------------
# CrossProjection-Style Pre-Aligned Candidate Visual Harness
# ---------------------------------------------------------------------------

_CANDIDATE_PALETTE: tuple[str, ...] = (
    "#E63946",
    "#2563EB",
    "#059669",
    "#D97706",
    "#7C3AED",
    "#0891B2",
    "#DB2777",
    "#4F46E5",
)


def _extract_axis_dicts(axis_labels: dict[str, Any] | None) -> tuple[dict[str, float], dict[str, float]]:
    if not isinstance(axis_labels, dict):
        return {}, {}
    raw_v = (
        axis_labels.get("v_axes_dxf_mm")
        or axis_labels.get("v_axes")
        or axis_labels.get("x")
        or {}
    )
    raw_h = (
        axis_labels.get("h_axes_dxf_mm")
        or axis_labels.get("h_axes")
        or axis_labels.get("y")
        or {}
    )
    v_out: dict[str, float] = {}
    h_out: dict[str, float] = {}
    if isinstance(raw_v, dict):
        for k, v in raw_v.items():
            fv = _safe_float_vc(v)
            if fv is not None:
                v_out[str(k)] = fv
    if isinstance(raw_h, dict):
        for k, v in raw_h.items():
            fv = _safe_float_vc(v)
            if fv is not None:
                h_out[str(k)] = fv
    return v_out, h_out


def _collect_local_crop_vectors(
    doc,
    win_bounds: tuple[float, float, float, float],
    max_primitives: int = 800,
    max_texts: int = 400,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect primitives and texts using separate caps so dense geometry never starves text labels."""
    if doc is None:
        return [], []
    xmin, ymin, xmax, ymax = win_bounds
    if not all(math.isfinite(v) for v in (xmin, ymin, xmax, ymax)):
        return [], []
    primitives: list[dict[str, Any]] = []
    texts: list[dict[str, Any]] = []
    prim_cap = max(1, int(max_primitives))
    text_cap = max(1, int(max_texts))

    for ent, eff_layer, _ins_path in _iter_crop_entities(doc, win_bounds):
        if len(primitives) >= prim_cap and len(texts) >= text_cap:
            break
        et = ent.dxftype()
        layer = decode_dxf_escapes(str(eff_layer or ""))
        if et in ("TEXT", "MTEXT"):
            if len(texts) >= text_cap:
                continue
            tx, ty = get_text_anchor_xy(ent)
            if math.isfinite(tx) and math.isfinite(ty) and _point_in_box(tx, ty, xmin, ymin, xmax, ymax):
                txt = get_text_content(ent)
                if txt:
                    texts.append({"x": round(tx, 2), "y": round(ty, 2), "text": txt, "layer": layer})
        elif len(primitives) >= prim_cap:
            continue
        elif et == "LINE":
            s, e = ent.dxf.start, ent.dxf.end
            x0, y0, x1, y1 = float(s.x), float(s.y), float(e.x), float(e.y)
            if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
                continue
            if _bboxes_overlap(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), xmin, ymin, xmax, ymax):
                primitives.append({"type": "LINE", "layer": layer, "p0": [x0, y0], "p1": [x1, y1]})
        elif et == "LWPOLYLINE":
            try:
                pts = [(float(p[0]), float(p[1])) for p in ent.get_points("xy")]
            except Exception:
                continue
            if len(pts) < 2:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            if not (all(math.isfinite(v) for v in xs) and all(math.isfinite(v) for v in ys)):
                continue
            if _bboxes_overlap(min(xs), min(ys), max(xs), max(ys), xmin, ymin, xmax, ymax):
                primitives.append({
                    "type": "LWPOLYLINE",
                    "layer": layer,
                    "points": [[p[0], p[1]] for p in pts],
                    "closed": bool(ent.closed),
                })
        elif et == "CIRCLE":
            c = ent.dxf.center
            cx, cy, r = float(c.x), float(c.y), abs(float(ent.dxf.radius))
            if not all(math.isfinite(v) for v in (cx, cy, r)):
                continue
            if _bboxes_overlap(cx - r, cy - r, cx + r, cy + r, xmin, ymin, xmax, ymax):
                primitives.append({"type": "CIRCLE", "layer": layer, "center": [cx, cy], "radius": r})
        elif et == "ARC":
            c = ent.dxf.center
            cx, cy, r = float(c.x), float(c.y), abs(float(ent.dxf.radius))
            sa, ea = float(ent.dxf.start_angle), float(ent.dxf.end_angle)
            if not all(math.isfinite(v) for v in (cx, cy, r, sa, ea)):
                continue
            if _bboxes_overlap(cx - r, cy - r, cx + r, cy + r, xmin, ymin, xmax, ymax):
                primitives.append({
                    "type": "ARC",
                    "layer": layer,
                    "center": [cx, cy],
                    "radius": r,
                    "start_angle": sa,
                    "end_angle": ea,
                })
    return primitives, texts


def _normalize_candidate_entry(cand: dict[str, Any], idx: int) -> dict[str, Any]:
    tag = f"#C{idx + 1}"
    color = _CANDIDATE_PALETTE[idx % len(_CANDIDATE_PALETTE)]
    cid = str(cand.get("id") or cand.get("candidate_id") or f"cand_{idx + 1}")
    label = str(cand.get("label") or cid)

    bbox_val = cand.get("bbox_mm")
    line_val = cand.get("line_mm")
    xy_val = cand.get("xy_mm")

    geom_kind = "none"
    geom_data: Any = None
    if isinstance(bbox_val, (list, tuple)) and len(bbox_val) == 4:
        nums = [_safe_float_vc(v) for v in bbox_val]
        if all(v is not None for v in nums):
            x0, y0, x1, y1 = [float(v) for v in nums]  # type: ignore[arg-type]
            geom_kind = "bbox"
            geom_data = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
    elif isinstance(line_val, (list, tuple)):
        if len(line_val) == 2 and all(isinstance(pt, (list, tuple)) and len(pt) >= 2 for pt in line_val):
            nums = [
                _safe_float_vc(line_val[0][0]),
                _safe_float_vc(line_val[0][1]),
                _safe_float_vc(line_val[1][0]),
                _safe_float_vc(line_val[1][1]),
            ]
            if all(v is not None for v in nums):
                geom_kind = "line"
                geom_data = [[float(nums[0]), float(nums[1])], [float(nums[2]), float(nums[3])]]  # type: ignore[arg-type]
        elif len(line_val) == 4:
            nums = [_safe_float_vc(v) for v in line_val]
            if all(v is not None for v in nums):
                geom_kind = "line"
                geom_data = [[float(nums[0]), float(nums[1])], [float(nums[2]), float(nums[3])]]  # type: ignore[arg-type]
    elif isinstance(xy_val, (list, tuple)) and len(xy_val) >= 2:
        nx, ny = _safe_float_vc(xy_val[0]), _safe_float_vc(xy_val[1])
        if nx is not None and ny is not None:
            geom_kind = "xy"
            geom_data = [nx, ny]

    return {
        "tag": tag,
        "id": cid,
        "label": label,
        "color": color,
        "geometry_kind": geom_kind,
        "geometry": geom_data,
    }


def render_prealigned_candidate_crop(
    doc,
    bbox_mm: list[float],
    candidates: list[dict[str, Any]],
    *,
    title: str = "",
    out_path: str | Path | None = None,
    ref_elevs_mm: list[float] | None = None,
    axis_labels: dict[str, Any] | None = None,
    size_px: tuple[int, int] = (1024, 768),
) -> dict[str, Any]:
    """
    Render a CrossProjection-style pre-aligned local DXF crop overlaid with color-coded
    numbered candidate tags (`#C1`, `#C2`, ...), optional elevation ruler ticks, and
    outer-margin axis bubbles. Ready to pass `images=[png_bytes]` directly to
    `MultiProviderClient.complete_json(..., role="vision")`.

    Coordinate convention: `bbox_mm`, `candidates` (`bbox_mm` / `line_mm` / `xy_mm`), and
    `axis_labels` coordinates are **DXF local coordinates (mm)** matching `doc.modelspace()`.
    Callers holding global post-alignment coordinates must inverse-transform them into DXF
    local space before calling this function.
    """
    if not isinstance(bbox_mm, (list, tuple)) or len(bbox_mm) != 4:
        raise ValueError("bbox_mm must be a 4-element list [xmin, ymin, xmax, ymax]")
    raw_coords = [_safe_float_vc(v) for v in bbox_mm]
    if not all(v is not None for v in raw_coords):
        raise ValueError("bbox_mm must contain finite numeric values")
    bx0, by0, bx1, by1 = [float(v) for v in raw_coords]  # type: ignore[arg-type]
    xmin, xmax = min(bx0, bx1), max(bx0, bx1)
    ymin, ymax = min(by0, by1), max(by0, by1)
    norm_bbox = [round(xmin, 2), round(ymin, 2), round(xmax, 2), round(ymax, 2)]
    win_bounds = (xmin, ymin, xmax, ymax)

    w_px = max(256, int(size_px[0]))
    h_px = max(256, int(size_px[1]))

    norm_cands = [
        _normalize_candidate_entry(c, idx)
        for idx, c in enumerate(candidates or [])
        if isinstance(c, dict)
    ]
    candidate_legend = [
        {
            "tag": c["tag"],
            "id": c["id"],
            "label": c["label"],
            "color": c["color"],
            "geometry_kind": c["geometry_kind"],
        }
        for c in norm_cands
    ]

    v_map, h_map = _extract_axis_dicts(axis_labels)
    v_axes = _select_bracketing_axes(v_map, xmin, xmax) if v_map else []
    h_axes = _select_bracketing_axes(h_map, ymin, ymax) if h_map else []
    primitives, texts = _collect_local_crop_vectors(doc, win_bounds)
    clean_elevs = sorted(
        {round(float(v), 1) for v in (ref_elevs_mm or []) if _safe_float_vc(v) is not None}
    )

    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.patches import Arc, Circle, Rectangle
    except ImportError:
        return {
            "png_path": None,
            "png_bytes": None,
            "width_px": 0,
            "height_px": 0,
            "candidate_legend": candidate_legend,
            "bbox_mm": norm_bbox,
            "fallback_reason": "matplotlib_unavailable",
            "vector_summary": {
                "primitive_count": len(primitives),
                "text_count": len(texts),
                "texts": texts[:40],
                "v_axes": v_axes,
                "h_axes": h_axes,
                "ref_elevs_mm": clean_elevs,
            },
        }

    dpi = 100
    fig = Figure(figsize=(w_px / dpi, h_px / dpi), dpi=dpi, facecolor="#FFFFFF")
    canvas = FigureCanvasAgg(fig)

    has_ruler = bool(clean_elevs)
    main_rect = [0.09, 0.11, 0.72 if has_ruler else 0.82, 0.76]
    ax = fig.add_axes(main_rect)
    ax.set_facecolor("#FFFFFF")
    ax.set_aspect("equal", adjustable="box")

    w = max(xmax - xmin, 100.0)
    h = max(ymax - ymin, 100.0)
    margin_x = 0.13 * w
    margin_y = 0.13 * h

    # Crop border
    ax.add_patch(
        Rectangle((xmin, ymin), w, h, fill=False, edgecolor="#94A3B8", linewidth=1.0, zorder=1)
    )

    # Local grid lines
    for vax in v_axes:
        if vax["in_window"]:
            vx = float(vax["dxf_coord_mm"])
            ax.plot([vx, vx], [ymin, ymax], color="#EF4444", linewidth=0.7, linestyle=(0, (6, 3, 1.5, 3)), alpha=0.55, zorder=2)
    for hax in h_axes:
        if hax["in_window"]:
            hy = float(hax["dxf_coord_mm"])
            ax.plot([xmin, xmax], [hy, hy], color="#EF4444", linewidth=0.7, linestyle=(0, (6, 3, 1.5, 3)), alpha=0.55, zorder=2)

    # Horizontal elevation reference ticks when values fall inside crop Y range
    for ez in clean_elevs:
        if ymin <= ez <= ymax:
            ax.plot([xmin, xmax], [ez, ez], color="#0284C7", linewidth=0.85, linestyle=":", alpha=0.75, zorder=2)
            ax.text(
                xmax - 0.015 * w,
                ez,
                f"EL {ez:+.0f}",
                fontsize=6.5,
                color="#0369A1",
                ha="right",
                va="bottom",
                bbox={"boxstyle": "round,pad=0.12", "facecolor": "#E0F2FE", "edgecolor": "#0284C7", "lw": 0.5, "alpha": 0.85},
                zorder=4,
            )

    # DXF vector primitives
    for prim in primitives:
        ptype = prim["type"]
        is_grid = is_grid_line_layer(prim.get("layer", ""))
        color = "#CBD5E1" if is_grid else "#1E293B"
        lw = 0.6 if is_grid else 1.1
        ls = "--" if is_grid else "-"
        if ptype == "LINE":
            p0, p1 = prim["p0"], prim["p1"]
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, linewidth=lw, linestyle=ls, zorder=3)
        elif ptype == "LWPOLYLINE":
            pts = prim["points"]
            if len(pts) >= 2:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                if prim.get("closed"):
                    xs.append(pts[0][0])
                    ys.append(pts[0][1])
                ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, zorder=3)
        elif ptype == "CIRCLE":
            cx, cy = prim["center"]
            ax.add_patch(Circle((cx, cy), float(prim["radius"]), fill=False, edgecolor="#475569", linewidth=0.9, zorder=3))
        elif ptype == "ARC":
            cx, cy = prim["center"]
            r = float(prim["radius"])
            ax.add_patch(
                Arc(
                    (cx, cy),
                    width=2.0 * r,
                    height=2.0 * r,
                    angle=0.0,
                    theta1=float(prim.get("start_angle", 0.0)),
                    theta2=float(prim.get("end_angle", 90.0)),
                    edgecolor="#0D9488",
                    linewidth=0.9,
                    zorder=3,
                )
            )

    # DXF text entities
    for txt in texts:
        ax.text(
            float(txt["x"]),
            float(txt["y"]),
            str(txt["text"])[:40],
            fontsize=6.5,
            color="#334155",
            ha="left",
            va="bottom",
            clip_on=True,
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "#FEFCE8", "edgecolor": "#CA8A04", "alpha": 0.72, "lw": 0.4},
            zorder=4,
        )

    # Color-coded numbered candidate overlays (#C1, #C2, ...)
    for cand in norm_cands:
        tag = cand["tag"]
        c_hex = cand["color"]
        gkind = cand["geometry_kind"]
        gdata = cand["geometry"]
        badge_style = {
            "boxstyle": "round,pad=0.22",
            "facecolor": c_hex,
            "edgecolor": "#FFFFFF",
            "linewidth": 1.1,
        }
        if gkind == "bbox" and gdata is not None:
            cx0, cy0, cx1, cy1 = gdata
            cw, ch = max(cx1 - cx0, 20.0), max(cy1 - cy0, 20.0)
            ax.add_patch(
                Rectangle(
                    (cx0, cy0),
                    cw,
                    ch,
                    facecolor=c_hex,
                    edgecolor=c_hex,
                    linewidth=2.2,
                    linestyle="-",
                    alpha=0.18,
                    zorder=6,
                )
            )
            ax.add_patch(
                Rectangle(
                    (cx0, cy0),
                    cw,
                    ch,
                    fill=False,
                    edgecolor=c_hex,
                    linewidth=2.2,
                    linestyle="-",
                    zorder=7,
                )
            )
            ax.text(cx0, cy1, tag, fontsize=8.5, fontweight="bold", color="#FFFFFF", ha="left", va="bottom", bbox=badge_style, zorder=8)
        elif gkind == "line" and gdata is not None:
            p0, p1 = gdata[0], gdata[1]
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=c_hex, linewidth=3.0, solid_capstyle="round", zorder=7)
            ax.scatter([p0[0], p1[0]], [p0[1], p1[1]], s=28, color=c_hex, edgecolor="#FFFFFF", linewidth=0.8, zorder=7)
            mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
            ax.text(mx, my, tag, fontsize=8.5, fontweight="bold", color="#FFFFFF", ha="center", va="bottom", bbox=badge_style, zorder=8)
        elif gkind == "xy" and gdata is not None:
            px, py = gdata[0], gdata[1]
            ax.scatter([px], [py], s=140, facecolors="none", edgecolors=c_hex, linewidths=2.4, zorder=7)
            ax.scatter([px], [py], s=32, color=c_hex, zorder=7)
            ax.text(px, py + 0.03 * h, tag, fontsize=8.5, fontweight="bold", color="#FFFFFF", ha="center", va="bottom", bbox=badge_style, zorder=8)

    # Outer-margin axis bubbles
    bubble_in = {"boxstyle": "circle,pad=0.26", "facecolor": "#FFFFFF", "edgecolor": "#B91C1C", "linewidth": 1.2}
    bubble_out = {"boxstyle": "circle,pad=0.22", "facecolor": "#FEF2F2", "edgecolor": "#991B1B", "linewidth": 0.9, "linestyle": "--"}
    y_top_b, y_bot_b = ymax + 0.55 * margin_y, ymin - 0.55 * margin_y
    for vax in v_axes:
        vx = float(vax["dxf_coord_mm"])
        in_w = bool(vax["in_window"])
        bx = min(xmax, max(xmin, vx))
        lbl = str(vax["label"]) if in_w else (f"<{vax['label']}" if vx < xmin else f"{vax['label']}>")
        st = bubble_in if in_w else bubble_out
        for by, ey in ((y_top_b, ymax), (y_bot_b, ymin)):
            ax.plot([bx, bx], [ey, by], color="#B91C1C", linewidth=0.7, zorder=4)
            ax.text(bx, by, lbl, fontsize=7.5, fontweight="bold", color="#991B1B", ha="center", va="center", bbox=st, zorder=9)

    x_left_b, x_right_b = xmin - 0.55 * margin_x, xmax + 0.55 * margin_x
    for hax in h_axes:
        hy = float(hax["dxf_coord_mm"])
        in_w = bool(hax["in_window"])
        by = min(ymax, max(ymin, hy))
        lbl = str(hax["label"]) if in_w else (f"v{hax['label']}" if hy < ymin else f"^{hax['label']}")
        st = bubble_in if in_w else bubble_out
        for bx, ex in ((x_left_b, xmin), (x_right_b, xmax)):
            ax.plot([ex, bx], [by, by], color="#B91C1C", linewidth=0.7, zorder=4)
            ax.text(bx, by, lbl, fontsize=7.5, fontweight="bold", color="#991B1B", ha="center", va="center", bbox=st, zorder=9)

    ax.set_xlim(xmin - margin_x, xmax + margin_x)
    ax.set_ylim(ymin - margin_y, ymax + margin_y)
    ax.tick_params(labelsize=6.5, colors="#64748B")
    eff_title = title or f"Candidate Crop | Candidates={len(norm_cands)} | Entities={len(primitives) + len(texts)}"
    ax.set_title(eff_title, fontsize=10.0, fontweight="bold", color="#0F172A", pad=10)

    # Optional dedicated right-hand elevation scale ruler strip
    if has_ruler:
        rax = fig.add_axes([0.84, 0.14, 0.13, 0.70])
        rax.set_facecolor("#F8FAFC")
        e_min, e_max = min(clean_elevs), max(clean_elevs)
        pad_e = max(500.0, 0.12 * (e_max - e_min)) if e_max > e_min else 1000.0
        rax.set_ylim(e_min - pad_e, e_max + pad_e)
        rax.set_xlim(0.0, 1.0)
        rax.plot([0.18, 0.18], [e_min - pad_e * 0.5, e_max + pad_e * 0.5], color="#0284C7", linewidth=1.6)
        for ez in clean_elevs:
            rax.plot([0.10, 0.30], [ez, ez], color="#0284C7", linewidth=1.4)
            rax.text(0.34, ez, f"{ez:+.0f} mm", fontsize=7.0, color="#0F172A", va="center", ha="left")
        rax.set_xticks([])
        rax.set_yticks([])
        for spine in rax.spines.values():
            spine.set_edgecolor("#CBD5E1")
        rax.set_title("Elev Scale", fontsize=8.0, color="#0369A1", pad=6)

    # Bottom candidate tag legend strip
    if norm_cands:
        legend_parts = [f"{c['tag']}={c['label'][:24]}" for c in norm_cands[:8]]
        if len(norm_cands) > 8:
            legend_parts.append(f"... (+{len(norm_cands) - 8} more)")
        fig.text(
            0.5,
            0.025,
            "Candidates: " + "  |  ".join(legend_parts),
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#0F172A",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F1F5F9", "edgecolor": "#94A3B8", "lw": 0.7},
        )

    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        canvas.print_figure(buf, format="png", dpi=dpi)
    png_bytes = buf.getvalue()

    png_path_str: str | None = None
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(png_bytes)
        png_path_str = str(out_p)

    return {
        "png_path": png_path_str,
        "png_bytes": png_bytes,
        "width_px": w_px,
        "height_px": h_px,
        "candidate_legend": candidate_legend,
        "bbox_mm": norm_bbox,
    }


# ---------------------------------------------------------------------------
# Dual-View Pair Renderer (Plan Red-Highlight + Raw Detail Crop)
# ---------------------------------------------------------------------------


def _discretize_lwpolyline_xy(ent, max_arc_segs: int = 48) -> tuple[list[tuple[float, float]], bool]:
    """Discretize an LWPOLYLINE into finite 2D points, expanding bulge segments into arcs."""
    try:
        raw_pts = list(ent.get_points("xyb"))
    except Exception:
        return [], False
    if len(raw_pts) < 2:
        return [], False
    closed = bool(getattr(ent, "closed", False))
    n = len(raw_pts)
    seg_count = n if closed else n - 1
    out: list[tuple[float, float]] = []
    for i in range(seg_count):
        x1, y1, b = float(raw_pts[i][0]), float(raw_pts[i][1]), float(raw_pts[i][2])
        nx, ny, _nb = raw_pts[(i + 1) % n]
        x2, y2 = float(nx), float(ny)
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2, b)):
            return [], False
        if i == 0:
            out.append((x1, y1))
        if abs(b) > 1e-6:
            dx = x2 - x1
            dy = y2 - y1
            chord = math.hypot(dx, dy)
            if chord > 1e-9:
                theta = 4.0 * math.atan(b)
                r = chord * (1.0 + b * b) / (4.0 * abs(b))
                h = chord * (1.0 - b * b) / (4.0 * b)
                mx = 0.5 * (x1 + x2)
                my = 0.5 * (y1 + y2)
                ux = -dy / chord
                uy = dx / chord
                cx = mx + h * ux
                cy = my + h * uy
                if all(math.isfinite(v) for v in (cx, cy, r, theta)) and r > 1e-9:
                    a0 = math.atan2(y1 - cy, x1 - cx)
                    n_seg = max(6, min(max_arc_segs, int(math.ceil(abs(theta) / (math.pi / 16.0)))))
                    for s in range(1, n_seg):
                        ang = a0 + theta * (s / n_seg)
                        px = cx + r * math.cos(ang)
                        py = cy + r * math.sin(ang)
                        if math.isfinite(px) and math.isfinite(py):
                            out.append((px, py))
        out.append((x2, y2))
    return out, closed


def _leader_vertices_xy(ent) -> list[tuple[float, float]]:
    """Extract finite 2D vertices from a DXF LEADER entity."""
    raw = getattr(ent, "vertices", None)
    if raw is None:
        return []
    pts: list[tuple[float, float]] = []
    try:
        for v in raw:
            px, py = float(v[0]), float(v[1])
            if math.isfinite(px) and math.isfinite(py):
                pts.append((px, py))
    except Exception:
        return []
    return pts


def _view_entity_xy_bbox(ent) -> tuple[float, float, float, float] | None:
    """Compute finite 2D AABB for view-pair entities including bulge LWPOLYLINE and LEADER."""
    et = ent.dxftype()
    if et == "LWPOLYLINE":
        pts, _ = _discretize_lwpolyline_xy(ent)
        if not pts:
            return None
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return (min(xs), min(ys), max(xs), max(ys))
    if et == "LEADER":
        pts = _leader_vertices_xy(ent)
        if not pts:
            return None
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return (min(xs), min(ys), max(xs), max(ys))
    return _entity_xy_bbox(ent)


def _get_view_block_local_bbox(
    doc,
    block_name: str,
    cache: dict[tuple[str, int], Any],
    visiting: set[str],
    remaining_depth: int,
) -> tuple[float, float, float, float] | object | None:
    """Compute cycle-safe local AABB for a block including LEADER and nested INSERTs."""
    key = (block_name, remaining_depth)
    if key in cache:
        return cache[key]
    if block_name in visiting:
        return None
    try:
        blk = doc.blocks.get(block_name)
    except Exception:
        cache[key] = None
        return None
    if blk is None:
        cache[key] = _EMPTY_BLOCK
        return _EMPTY_BLOCK

    visiting.add(block_name)
    minx = miny = math.inf
    maxx = maxy = -math.inf
    unknown = False
    has_any = False

    try:
        for ent in blk:
            et = ent.dxftype()
            if et in ("LINE", "LWPOLYLINE", "CIRCLE", "ARC", "TEXT", "MTEXT", "LEADER"):
                bb = _view_entity_xy_bbox(ent)
                if bb is None:
                    unknown = True
                    break
                has_any = True
                minx = min(minx, bb[0])
                miny = min(miny, bb[1])
                maxx = max(maxx, bb[2])
                maxy = max(maxy, bb[3])
            elif et == "INSERT" and remaining_depth > 0:
                sub_name = str(ent.dxf.get("name", "") or "")
                if not sub_name:
                    continue
                sub_bb = _get_view_block_local_bbox(doc, sub_name, cache, visiting, remaining_depth - 1)
                if sub_bb is _EMPTY_BLOCK:
                    continue
                if sub_bb is None:
                    unknown = True
                    break
                t_bb = _transform_bbox_by_insert(sub_bb, ent)
                if t_bb is None:
                    unknown = True
                    break
                has_any = True
                minx = min(minx, t_bb[0])
                miny = min(miny, t_bb[1])
                maxx = max(maxx, t_bb[2])
                maxy = max(maxy, t_bb[3])
    except Exception:
        unknown = True
    finally:
        visiting.discard(block_name)

    if unknown:
        result: Any = None
    elif not has_any:
        result = _EMPTY_BLOCK
    else:
        result = (minx, miny, maxx, maxy)
    cache[key] = result
    return result


def _iter_view_pair_entities(
    doc,
    win_bounds: tuple[float, float, float, float],
    max_depth: int = 3,
):
    """Yield supported view-pair entities with cycle-safe nested INSERT expansion up to `max_depth`."""
    dxf_xmin, dxf_ymin, dxf_xmax, dxf_ymax = win_bounds
    block_bbox_cache: dict[tuple[str, int], Any] = {}

    def _walk(
        entities,
        depth: int,
        inherited_layer: str | None,
        insert_path: tuple[str, ...],
        active_blocks: frozenset[str],
    ):
        for ent in entities:
            et = ent.dxftype()
            raw_ly = str(ent.dxf.get("layer", "") or "")
            eff_ly = inherited_layer if (inherited_layer and raw_ly == "0") else raw_ly
            if et in ("LINE", "LWPOLYLINE", "CIRCLE", "ARC", "TEXT", "MTEXT", "LEADER"):
                yield ent, eff_ly, insert_path
            elif et == "INSERT" and depth < max_depth:
                blk_name = str(ent.dxf.get("name", "") or "")
                if not blk_name or blk_name in active_blocks:
                    continue
                remaining_depth = max_depth - 1 - depth
                local_bb = _get_view_block_local_bbox(doc, blk_name, block_bbox_cache, set(), remaining_depth)
                if local_bb is _EMPTY_BLOCK:
                    continue
                if local_bb is not None:
                    world_bb = _transform_bbox_by_insert(local_bb, ent)
                    if world_bb is not None and not _bboxes_overlap(
                        world_bb[0], world_bb[1], world_bb[2], world_bb[3],
                        dxf_xmin, dxf_ymin, dxf_xmax, dxf_ymax,
                    ):
                        continue
                ins_h, _ = resolve_entity_handle_and_path(ent, insert_path)
                next_path = (
                    (*insert_path, ins_h)
                    if (ins_h and (not insert_path or insert_path[-1] != ins_h))
                    else insert_path
                )
                try:
                    children = list(ent.virtual_entities())
                except Exception:
                    continue
                yield from _walk(children, depth + 1, eff_ly, next_path, active_blocks | {blk_name})

    yield from _walk(doc.modelspace(), 0, None, (), frozenset())


def _collect_view_pair_data(
    doc,
    win_bounds: tuple[float, float, float, float],
    *,
    max_primitives: int = 1200,
    max_texts: int = 600,
    max_depth: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Collect primitives (with bulge discretization and LEADER) and handle-preserving text tokens."""
    if doc is None:
        return [], [], {"primitives_truncated": 0, "texts_truncated": 0, "max_depth": int(max_depth)}
    xmin, ymin, xmax, ymax = win_bounds
    if not all(math.isfinite(v) for v in (xmin, ymin, xmax, ymax)):
        return [], [], {"primitives_truncated": 0, "texts_truncated": 0, "max_depth": int(max_depth)}

    primitives: list[dict[str, Any]] = []
    tokens: list[dict[str, Any]] = []
    prim_cap = max(1, int(max_primitives))
    text_cap = max(1, int(max_texts))
    prims_truncated = 0
    texts_truncated = 0

    for ent, eff_layer, insert_path in _iter_view_pair_entities(doc, win_bounds, max_depth=max_depth):
        et = ent.dxftype()
        layer = decode_dxf_escapes(str(eff_layer or ""))
        if et in ("TEXT", "MTEXT"):
            tx, ty = get_text_anchor_xy(ent)
            if not (math.isfinite(tx) and math.isfinite(ty) and _point_in_box(tx, ty, xmin, ymin, xmax, ymax)):
                continue
            txt = get_text_content(ent)
            if not txt:
                continue
            if len(tokens) >= text_cap:
                texts_truncated += 1
                continue
            eff_handle, _ = resolve_entity_handle_and_path(ent, insert_path)
            if not eff_handle:
                eff_handle = get_effective_handle(ent, insert_path)
            tokens.append({
                "handle": str(eff_handle or "").strip(),
                "text": txt,
                "xy_mm": [round(tx, 2), round(ty, 2)],
                "layer": layer,
            })
        elif et == "LINE":
            s, e = ent.dxf.start, ent.dxf.end
            x0, y0, x1, y1 = float(s.x), float(s.y), float(e.x), float(e.y)
            if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
                continue
            if not _bboxes_overlap(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), xmin, ymin, xmax, ymax):
                continue
            if len(primitives) >= prim_cap:
                prims_truncated += 1
                continue
            primitives.append({"type": "LINE", "layer": layer, "p0": [x0, y0], "p1": [x1, y1]})
        elif et == "LWPOLYLINE":
            pts, closed = _discretize_lwpolyline_xy(ent)
            if len(pts) < 2:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            if not _bboxes_overlap(min(xs), min(ys), max(xs), max(ys), xmin, ymin, xmax, ymax):
                continue
            if len(primitives) >= prim_cap:
                prims_truncated += 1
                continue
            primitives.append({
                "type": "LWPOLYLINE",
                "layer": layer,
                "points": [[p[0], p[1]] for p in pts],
                "closed": closed,
            })
        elif et == "LEADER":
            pts = _leader_vertices_xy(ent)
            if len(pts) < 2:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            if not _bboxes_overlap(min(xs), min(ys), max(xs), max(ys), xmin, ymin, xmax, ymax):
                continue
            if len(primitives) >= prim_cap:
                prims_truncated += 1
                continue
            primitives.append({
                "type": "LEADER",
                "layer": layer,
                "points": [[p[0], p[1]] for p in pts],
            })
        elif et == "CIRCLE":
            c = ent.dxf.center
            cx, cy, r = float(c.x), float(c.y), abs(float(ent.dxf.radius))
            if not all(math.isfinite(v) for v in (cx, cy, r)):
                continue
            if not _bboxes_overlap(cx - r, cy - r, cx + r, cy + r, xmin, ymin, xmax, ymax):
                continue
            if len(primitives) >= prim_cap:
                prims_truncated += 1
                continue
            primitives.append({"type": "CIRCLE", "layer": layer, "center": [cx, cy], "radius": r})
        elif et == "ARC":
            c = ent.dxf.center
            cx, cy, r = float(c.x), float(c.y), abs(float(ent.dxf.radius))
            sa, ea = float(ent.dxf.start_angle), float(ent.dxf.end_angle)
            if not all(math.isfinite(v) for v in (cx, cy, r, sa, ea)):
                continue
            if not _bboxes_overlap(cx - r, cy - r, cx + r, cy + r, xmin, ymin, xmax, ymax):
                continue
            if len(primitives) >= prim_cap:
                prims_truncated += 1
                continue
            primitives.append({
                "type": "ARC",
                "layer": layer,
                "center": [cx, cy],
                "radius": r,
                "start_angle": sa,
                "end_angle": ea,
            })

    stats = {
        "primitive_count": len(primitives),
        "text_count": len(tokens),
        "primitives_truncated": prims_truncated,
        "texts_truncated": texts_truncated,
        "max_depth": int(max_depth),
    }
    return primitives, tokens, stats


def _normalize_bbox_mm(bbox_mm: Any, label: str) -> tuple[float, float, float, float]:
    if not isinstance(bbox_mm, (list, tuple)) or len(bbox_mm) != 4:
        raise ValueError(f"{label} must be a 4-element [xmin, ymin, xmax, ymax] sequence")
    vals = [_safe_float_vc(v) for v in bbox_mm]
    if not all(v is not None for v in vals):
        raise ValueError(f"{label} must contain finite numeric values")
    x0, y0, x1, y1 = [float(v) for v in vals]  # type: ignore[arg-type]
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def _normalize_target_outline_mm(target_outline_mm: Any) -> list[tuple[float, float]]:
    if target_outline_mm is None:
        return []
    if not isinstance(target_outline_mm, (list, tuple)) or not target_outline_mm:
        return []
    # Check if given as bbox [x0, y0, x1, y1]
    if len(target_outline_mm) == 4 and all(not isinstance(el, (list, tuple)) for el in target_outline_mm):
        x0, y0, x1, y1 = _normalize_bbox_mm(target_outline_mm, "target_outline_mm")
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    pts: list[tuple[float, float]] = []
    for item in target_outline_mm:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            px, py = _safe_float_vc(item[0]), _safe_float_vc(item[1])
            if px is not None and py is not None:
                pts.append((px, py))
    return pts


def _render_single_view_png(
    win_bounds: tuple[float, float, float, float],
    primitives: list[dict[str, Any]],
    tokens: list[dict[str, Any]],
    *,
    dpi: int,
    highlight_outline: list[tuple[float, float]] | None = None,
    title: str = "",
    min_text_px: float | None = None,
    som_tags: list[dict[str, Any]] | None = None,
    exclude_text_layers: bool = False,
) -> bytes:
    """Render one clean headless Agg PNG without fabricating any text or numeric labels."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Arc, Circle, Polygon as MplPolygon, Rectangle

    xmin, ymin, xmax, ymax = win_bounds
    w = max(xmax - xmin, 100.0)
    h = max(ymax - ymin, 100.0)
    aspect = min(1.8, max(0.55, h / w))
    fig_w = 7.0
    fig_h = max(3.85, min(9.0, fig_w * aspect))
    eff_dpi = int(dpi)
    base_fontsize = 6.5
    if min_text_px is not None and float(min_text_px) > 0.0:
        # Ensure readable label height while capping long image edge at <= 2200 px
        target_px = max(12.0, min(32.0, float(min_text_px)))
        max_long_in = max(fig_w, fig_h)
        max_dpi_cap = max(72, int(2200.0 / max_long_in))
        eff_dpi = min(max_dpi_cap, max(eff_dpi, 200))
        req_pt = target_px * 72.0 / max(72.0, float(eff_dpi))
        base_fontsize = max(base_fontsize, min(14.0, round(req_pt, 2)))
    fig = Figure(figsize=(fig_w, fig_h), dpi=eff_dpi, facecolor="#FFFFFF")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.set_facecolor("#FFFFFF")
    ax.set_aspect("equal", adjustable="box")

    pad_x = (0.14 if som_tags else 0.06) * w
    pad_y = (0.14 if som_tags else 0.06) * h
    ax.add_patch(Rectangle((xmin, ymin), w, h, fill=False, edgecolor="#CBD5E1", linewidth=0.7, zorder=1))

    for prim in primitives:
        ptype = prim["type"]
        lay_up = str(prim.get("layer", "") or "").upper()
        if exclude_text_layers and any(k in lay_up for k in ("TEXT", "DIM", "ANNO", "NOTE", "HATCH", "PUB_TEXT")):
            continue
        is_grid = is_grid_line_layer(prim.get("layer", ""))
        color = "#CBD5E1" if is_grid else "#1E293B"
        lw = 0.6 if is_grid else 1.05
        ls = "--" if is_grid else "-"
        if ptype == "LINE":
            p0, p1 = prim["p0"], prim["p1"]
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, linewidth=lw, linestyle=ls, zorder=2)
        elif ptype == "LWPOLYLINE":
            pts = prim["points"]
            if len(pts) >= 2:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                if prim.get("closed"):
                    xs.append(pts[0][0])
                    ys.append(pts[0][1])
                ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, zorder=2)
        elif ptype == "LEADER":
            pts = prim["points"]
            if len(pts) >= 2:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                ax.plot(xs, ys, color="#475569", linewidth=0.9, zorder=3)
                ax.scatter([xs[0]], [ys[0]], s=14, color="#475569", zorder=3)
        elif ptype == "CIRCLE":
            cx, cy = prim["center"]
            ax.add_patch(
                Circle((cx, cy), float(prim["radius"]), fill=False, edgecolor="#334155", linewidth=0.9, zorder=2)
            )
        elif ptype == "ARC":
            cx, cy = prim["center"]
            r = float(prim["radius"])
            ax.add_patch(
                Arc(
                    (cx, cy),
                    width=2.0 * r,
                    height=2.0 * r,
                    angle=0.0,
                    theta1=float(prim.get("start_angle", 0.0)),
                    theta2=float(prim.get("end_angle", 90.0)),
                    edgecolor="#334155",
                    linewidth=0.9,
                    zorder=2,
                )
            )

    if highlight_outline:
        if len(highlight_outline) >= 3:
            ax.add_patch(
                MplPolygon(
                    highlight_outline,
                    closed=True,
                    facecolor="#FEE2E2",
                    edgecolor="#DC2626",
                    linewidth=2.0,
                    alpha=0.28,
                    zorder=6,
                )
            )
            ax.add_patch(
                MplPolygon(
                    highlight_outline,
                    closed=True,
                    fill=False,
                    edgecolor="#DC2626",
                    linewidth=2.0,
                    zorder=7,
                )
            )
        elif len(highlight_outline) == 2:
            p0, p1 = highlight_outline
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#DC2626", linewidth=2.0, zorder=7)

    if not exclude_text_layers:
        for tok in tokens:
            tx, ty = float(tok["xy_mm"][0]), float(tok["xy_mm"][1])
            ax.text(
                tx,
                ty,
                str(tok["text"]),
                fontsize=base_fontsize,
                color="#0F172A",
                ha="left",
                va="bottom",
                clip_on=True,
                zorder=5,
            )

    # Lightweight DXF-native Set-of-Mark edge tags placed strictly in clear outer margins
    if som_tags:
        for idx_tag, item in enumerate(som_tags):
            if not isinstance(item, dict):
                continue
            tag_txt = str(item.get("tag") or "").strip()
            xy = item.get("xy_mm")
            if not tag_txt or not isinstance(xy, (list, tuple)) or len(xy) < 2:
                continue
            tx, ty = float(xy[0]), float(xy[1])
            edge = str(item.get("edge") or "").strip().lower()
            if edge not in {"top", "bottom", "left", "right"}:
                d_top = abs(ymax - ty)
                d_bot = abs(ty - ymin)
                d_left = abs(tx - xmin)
                d_right = abs(xmax - tx)
                edge = min(
                    [("top", d_top), ("bottom", d_bot), ("left", d_left), ("right", d_right)],
                    key=lambda kv: kv[1],
                )[0]
            if edge == "top":
                lx, ly = max(xmin, min(xmax, tx)), ymax + 0.55 * pad_y
            elif edge == "bottom":
                lx, ly = max(xmin, min(xmax, tx)), ymin - 0.55 * pad_y
            elif edge == "left":
                lx, ly = xmin - 0.55 * pad_x, max(ymin, min(ymax, ty))
            else:
                lx, ly = xmax + 0.55 * pad_x, max(ymin, min(ymax, ty))
            ax.plot([tx, lx], [ty, ly], color="#2563EB", linewidth=0.85, linestyle=":", zorder=8)
            ax.scatter([tx], [ty], s=12, color="#2563EB", zorder=9)
            ax.text(
                lx,
                ly,
                f"[{tag_txt}]",
                fontsize=max(7.5, base_fontsize),
                fontweight="bold",
                color="#1D4ED8",
                ha="center",
                va="center",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#EFF6FF", "edgecolor": "#2563EB", "linewidth": 0.9},
                zorder=10,
            )

    ax.set_xlim(xmin - pad_x, xmax + pad_x)
    ax.set_ylim(ymin - pad_y, ymax + pad_y)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#E2E8F0")
    if title:
        ax.set_title(title, fontsize=max(8.5, base_fontsize), color="#0F172A", pad=6)

    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        canvas.print_figure(buf, format="png", dpi=eff_dpi)
    return buf.getvalue()


def render_view_pair_pngs(
    doc_arch,
    *,
    plan_bbox_mm,
    target_outline_mm,
    detail_bbox_mm,
    mat=None,
    global_to_local_mat=None,
    dpi: int = 160,
    max_primitives: int = 1200,
    max_texts: int = 600,
) -> dict[str, Any]:
    """
    Render a pair of clean headless PNGs for dual-view visual review:
      1) `plan_png`: plan crop (`plan_bbox_mm`, transformed via `mat` / `global_to_local_mat`
         if provided) with `target_outline_mm` highlighted in red (`#DC2626`, linewidth 2.0).
      2) `detail_png`: raw detail crop (`detail_bbox_mm`) preserving original text and
         dimension labels with zero fabricated values.

    Coordinate transform convention:
      `mat` (or its explicit alias `global_to_local_mat`) MUST be the `global_to_local`
      3x3 affine matrix (`np.linalg.inv(frame["transform_2d"])`) when `plan_bbox_mm` /
      `target_outline_mm` are in global mm coordinates, matching `crop_conflict_region`'s
      internal inverse convention. Do NOT pass forward `local_to_global` (`frame["transform_2d"]`).

    Handles `LINE`, bulge-arc-discretized `LWPOLYLINE`, `CIRCLE`, `ARC`, `TEXT`, `MTEXT`,
    `LEADER`, and nested `INSERT` (`max_depth=3`, cycle-safe). Skips tokens with empty
    handles from `plan_tokens` / `detail_tokens` while still rendering geometry and labels.
    Returns `rendered=False` gracefully with collected tokens if `matplotlib` is unavailable.
    """
    import hashlib

    if mat is not None and global_to_local_mat is not None:
        raise ValueError("Specify only one of 'mat' or 'global_to_local_mat'")
    eff_mat = global_to_local_mat if global_to_local_mat is not None else mat

    raw_plan_bbox = _normalize_bbox_mm(plan_bbox_mm, "plan_bbox_mm")
    detail_bounds = _normalize_bbox_mm(detail_bbox_mm, "detail_bbox_mm")
    raw_outline = _normalize_target_outline_mm(target_outline_mm)

    if eff_mat is not None:
        t_mat = np.asarray(eff_mat, dtype=float)
        if t_mat.shape != (3, 3) or not np.isfinite(t_mat).all():
            raise ValueError("mat/global_to_local_mat must be a finite 3x3 matrix")
        px0, py0, px1, py1 = raw_plan_bbox
        plan_corners = [
            _apply_2d(t_mat, px0, py0),
            _apply_2d(t_mat, px1, py0),
            _apply_2d(t_mat, px1, py1),
            _apply_2d(t_mat, px0, py1),
        ]
        xs = [c[0] for c in plan_corners]
        ys = [c[1] for c in plan_corners]
        if not (all(math.isfinite(v) for v in xs) and all(math.isfinite(v) for v in ys)):
            raise ValueError("transformed plan_bbox_mm contains non-finite values")
        plan_bounds = (min(xs), min(ys), max(xs), max(ys))
        outline_local = [_apply_2d(t_mat, pt[0], pt[1]) for pt in raw_outline]
        outline_local = [pt for pt in outline_local if math.isfinite(pt[0]) and math.isfinite(pt[1])]
    else:
        plan_bounds = raw_plan_bbox
        outline_local = raw_outline

    eff_dpi = max(72, int(dpi))
    plan_prims, raw_plan_tokens, plan_stats = _collect_view_pair_data(
        doc_arch,
        plan_bounds,
        max_primitives=max_primitives,
        max_texts=max_texts,
        max_depth=3,
    )
    detail_prims, raw_detail_tokens, detail_stats = _collect_view_pair_data(
        doc_arch,
        detail_bounds,
        max_primitives=max_primitives,
        max_texts=max_texts,
        max_depth=3,
    )
    plan_tokens = [t for t in raw_plan_tokens if t.get("handle")]
    detail_tokens = [t for t in raw_detail_tokens if t.get("handle")]
    plan_stats["text_count"] = len(plan_tokens)
    plan_stats["texts_skipped_empty_handle"] = len(raw_plan_tokens) - len(plan_tokens)
    detail_stats["text_count"] = len(detail_tokens)
    detail_stats["texts_skipped_empty_handle"] = len(raw_detail_tokens) - len(detail_tokens)

    crop_meta: dict[str, Any] = {
        "dpi": eff_dpi,
        "mat_applied": eff_mat is not None,
        "plan_bbox_mm": [round(v, 2) for v in plan_bounds],
        "detail_bbox_mm": [round(v, 2) for v in detail_bounds],
        "plan_stats": plan_stats,
        "detail_stats": detail_stats,
    }
    if len(plan_tokens) == 0 and len(plan_prims) == 0:
        crop_meta["zero_entities_warning"] = True

    try:
        import matplotlib.backends.backend_agg  # noqa: F401
        import matplotlib.figure  # noqa: F401
    except ImportError:
        crop_meta["fallback_reason"] = "matplotlib_unavailable"
        return {
            "rendered": False,
            "plan_png": b"",
            "detail_png": b"",
            "plan_sha256": "",
            "detail_sha256": "",
            "plan_tokens": plan_tokens,
            "detail_tokens": detail_tokens,
            "crop_meta": crop_meta,
        }

    plan_png = _render_single_view_png(
        plan_bounds,
        plan_prims,
        raw_plan_tokens,
        dpi=eff_dpi,
        highlight_outline=outline_local,
        title="Plan View",
    )
    detail_png = _render_single_view_png(
        detail_bounds,
        detail_prims,
        raw_detail_tokens,
        dpi=eff_dpi,
        highlight_outline=None,
        title="Detail View",
    )

    return {
        "rendered": True,
        "plan_png": plan_png,
        "detail_png": detail_png,
        "plan_sha256": hashlib.sha256(plan_png).hexdigest(),
        "detail_sha256": hashlib.sha256(detail_png).hexdigest(),
        "plan_tokens": plan_tokens,
        "detail_tokens": detail_tokens,
        "crop_meta": crop_meta,
    }
