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
