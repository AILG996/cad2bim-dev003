# -*- coding: utf-8 -*-
"""
CADTransformer Random-Layer Obfuscation & Rigid Rotation Perturbation Stress-Test Benchmark.

Physically isolated under `cad2bim.eval`:
- Deterministically obfuscates DXF layer names (`OBF_L01..OBF_Lxx`) across layer tables,
  modelspace entities, INSERT attributes, and non-layout block definitions.
- Applies exact rigid 2D plan rotations (`90°` / `180°` / `270°` about `(0, 0)`).
- Extracts purely geometric & textual per-layer feature profiles (zero layer-name priors)
  matching `cad2bim.agent.disambiguator.map_unknown_layers`.
- Orchestrates non-mutating perturbation stress tests against any CAD2BIM case directory.
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import random
import re
import shutil
import statistics
from typing import Any

import ezdxf
from ezdxf.math import Matrix44

from cad2bim.agent.disambiguator import map_unknown_layers
from cad2bim.views.dxf_utils import (
    decode_layer_name,
    get_text_anchor_xy,
    get_text_content,
    is_grid_bubble_layer,
    is_grid_line_layer,
)

# ---------------------------------------------------------------------------
# Regexes for purely textual feature profiling (layer-name agnostic)
# ---------------------------------------------------------------------------

_VALID_AXIS_LABEL_RE = re.compile(
    r"^(?:[0-9]{1,2}|[A-Za-z]|[0-9]{1,2}/[0-9A-Za-z]+|[A-Za-z]/[0-9A-Za-z]+|[0-9A-Za-z]['\-][0-9A-Za-z]?)$"
)
_BEAM_PINGFA_RE = re.compile(
    r"(?<![A-Za-z])(?:WKL|KZL|JZL|JKL|JLL|KL|LL|DL|XL|QL|GL|TL|L)\d+[A-Za-z]?(?:\([^)]*\))?"
    r".{0,12}?\d{2,4}\s*[xX×\*]\s*\d{2,4}"
)
_BEAM_MARK_RE = re.compile(
    r"(?<![A-Za-z])(?:WKL|KZL|JZL|JKL|JLL|KL|LL|DL|XL|QL|GL|TL)\d+[A-Za-z]?(?:\([^)]*\))?"
    r"|(?<![A-Za-z])L\d+[A-Za-z]?\([^)]*\)"
)
_BEAM_SECTION_RE = re.compile(r"\b\d{3,4}\s*[xX×\*]\s*\d{3,4}\b")
_COL_MARK_RE = re.compile(r"(?<![A-Za-z])(?:KZ|GZ|AZ|TZ|LZ|YBZ|GBZ|ZHZ|XZ)\d+")

_SLAB_THICK_RE = re.compile(
    r"(?<![A-Za-z])[hHδ]\s*[:=]\s*\d{2,3}\b|板厚\s*[:=]?\s*\d{2,3}"
)
_SLAB_ELEV_RE = re.compile(r"(?:板面标高|板顶标高|降板|板标高)\s*[+-]?\d+(?:\.\d+)?")
_SLAB_NOTE_RE = re.compile(r"(?:现浇板|楼板|屋面板|板配筋|未注明板厚|板厚均为)")

_OPENING_CODE_RE = re.compile(
    r"(?<![A-Za-z])(?:FM|TLM|BYC|MC|LC|WM|LM|GM|JM|BM|YM|JC|PC|TC|GC|M|C)[- ]?\d{1,4}[A-Za-z]?\b"
)
_CONCRETE_GRADE_RE = re.compile(r"^C(?:15|20|25|30|35|40|45|50|55|60|65|70|75|80)$", re.IGNORECASE)

_STAIR_NOTE_RE = re.compile(r"(?:楼梯|踏步|梯段|上\s*\d+|下\s*\d+|\bUP\b|\bDN\b)", re.IGNORECASE)
_RAILING_NOTE_RE = re.compile(r"(?:栏杆|扶手|护栏|RAILING)", re.IGNORECASE)

_DASHED_LT_KEYWORDS = ("DASH", "DOT", "CENTER", "AXIS", "PHANTOM", "HIDDEN", "ISO", "DOTE")
_PRESERVED_SYSTEM_LAYERS = frozenset({"0", "defpoints"})


# ---------------------------------------------------------------------------
# 1. Deterministic Random-Layer Obfuscation
# ---------------------------------------------------------------------------

def _is_layout_block(blk) -> bool:
    try:
        if getattr(blk, "is_any_layout", False):
            return True
    except Exception:
        pass
    name_u = str(getattr(blk, "name", "") or "").upper()
    return name_u.startswith("*MODEL_SPACE") or name_u.startswith("*PAPER_SPACE")


def _collect_all_dxf_layers(doc) -> list[str]:
    """Collect unique layer names across layer table, modelspace, and non-layout blocks."""
    by_lower: dict[str, str] = {}

    def _register(name: str | None) -> None:
        if not name:
            return
        s = str(name)
        key = s.lower()
        if key not in by_lower:
            by_lower[key] = s

    for layer in doc.layers:
        _register(layer.dxf.name)

    def _scan_entities(entities) -> None:
        for ent in entities:
            if ent.dxf.hasattr("layer"):
                _register(ent.dxf.layer)
            if ent.dxftype() == "INSERT":
                for attrib in getattr(ent, "attribs", ()):
                    if attrib.dxf.hasattr("layer"):
                        _register(attrib.dxf.layer)

    _scan_entities(doc.modelspace())
    for blk in doc.blocks:
        if _is_layout_block(blk):
            continue
        _scan_entities(blk)

    return list(by_lower.values())


def obfuscate_dxf_layers(
    src_dxf: str | Path,
    dst_dxf: str | Path,
    *,
    seed: int = 42,
    preserve_grid_layers: bool = False,
    prefix: str = "OBF_L",
) -> dict[str, Any]:
    """
    Deterministically map non-`"0"` / non-`"Defpoints"` layers to opaque names (`OBF_L01..OBF_Lxx`).

    Updates layer table definitions, all modelspace entities (including INSERT attributes),
    and all non-layout block definition entities. Never mutates `src_dxf`.
    """
    src_path = Path(src_dxf).resolve()
    dst_path = Path(dst_dxf).resolve()
    doc = ezdxf.readfile(str(src_path))

    all_layers = _collect_all_dxf_layers(doc)
    preserved_lower: set[str] = set(_PRESERVED_SYSTEM_LAYERS)
    candidates: list[str] = []

    for name in sorted(all_layers, key=lambda s: (s.lower(), s)):
        low = name.lower()
        if low in _PRESERVED_SYSTEM_LAYERS:
            continue
        if preserve_grid_layers and (is_grid_line_layer(name) or is_grid_bubble_layer(name)):
            preserved_lower.add(low)
            continue
        candidates.append(name)

    rng = random.Random(seed)
    rng.shuffle(candidates)

    layer_map: dict[str, str] = {}
    reverse_map: dict[str, str] = {}
    lower_map: dict[str, str] = {}
    used_lower: set[str] = set(preserved_lower)

    next_idx = 1
    for orig in candidates:
        while True:
            obf = f"{prefix}{next_idx:02d}"
            next_idx += 1
            if obf.lower() not in used_lower:
                break
        used_lower.add(obf.lower())
        layer_map[orig] = obf
        reverse_map[obf] = orig
        lower_map[orig.lower()] = obf

    # 1. Create obfuscated layer table entries copying visual/linetype properties
    existing_props: dict[str, dict[str, Any]] = {}
    for orig in list(layer_map.keys()):
        if doc.layers.has_entry(orig):
            old_ly = doc.layers.get(orig)
            props: dict[str, Any] = {}
            for attr in ("color", "linetype", "lineweight", "plot", "flags", "true_color", "transparency"):
                if old_ly.dxf.hasattr(attr):
                    try:
                        props[attr] = old_ly.dxf.get(attr)
                    except Exception:
                        pass
            existing_props[orig] = props

    # Remove old entries first (handles case where prefix collides with old names safely)
    for orig in list(layer_map.keys()):
        if doc.layers.has_entry(orig):
            try:
                doc.layers.remove(orig)
            except Exception:
                pass

    for orig, obf in layer_map.items():
        if not doc.layers.has_entry(obf):
            props = existing_props.get(orig) or {}
            try:
                doc.layers.add(obf, dxfattribs=props)
            except Exception:
                doc.layers.add(obf)

    # 2. Rewrite ent.dxf.layer on all modelspace entities & non-layout block entities
    def _rewrite_entities(entities) -> None:
        for ent in entities:
            if ent.dxf.hasattr("layer"):
                mapped = lower_map.get(str(ent.dxf.layer).lower())
                if mapped is not None:
                    ent.dxf.layer = mapped
            if ent.dxftype() == "INSERT":
                for attrib in getattr(ent, "attribs", ()):
                    if attrib.dxf.hasattr("layer"):
                        mapped_a = lower_map.get(str(attrib.dxf.layer).lower())
                        if mapped_a is not None:
                            attrib.dxf.layer = mapped_a

    _rewrite_entities(doc.modelspace())
    for blk in doc.blocks:
        if _is_layout_block(blk):
            continue
        _rewrite_entities(blk)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(str(dst_path))
    return {
        "layer_map": layer_map,
        "reverse_map": reverse_map,
        "obfuscated_count": len(layer_map),
    }


# ---------------------------------------------------------------------------
# 2. Exact Rigid 2D Plan Rotation
# ---------------------------------------------------------------------------

def rotate_dxf_plan(
    src_dxf: str | Path,
    dst_dxf: str | Path,
    *,
    angle_deg: float = 90.0,
) -> dict[str, Any]:
    """
    Apply an exact rigid 2D rotation (`angle_deg` about `(0, 0)`) to all modelspace entities.
    Never mutates `src_dxf`.
    """
    src_path = Path(src_dxf).resolve()
    dst_path = Path(dst_dxf).resolve()
    doc = ezdxf.readfile(str(src_path))
    mat = Matrix44.z_rotate(math.radians(float(angle_deg)))

    entity_count = 0
    for ent in doc.modelspace():
        try:
            ent.transform(mat)
            entity_count += 1
        except Exception:
            continue

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(str(dst_path))
    return {
        "angle_deg": float(angle_deg),
        "entity_count": int(entity_count),
    }


# ---------------------------------------------------------------------------
# 3. Purely Geometric & Textual Layer Feature Profiler (Layer-Name Agnostic)
# ---------------------------------------------------------------------------

def _is_dashed_linetype(linetype_name: str | None) -> bool:
    if not linetype_name:
        return False
    u = str(linetype_name).upper()
    if u in ("CONTINUOUS", "BYLAYER", "BYBLOCK", ""):
        return False
    return any(k in u for k in _DASHED_LT_KEYWORDS)


def _compute_parallel_and_tread_metrics(
    segs: list[tuple[float, float, float, float, float]],
    *,
    max_sample: int = 800,
) -> tuple[float, float, float]:
    """
    Compute `(parallel_pair_ratio, median_pair_gap_mm, parallel_tread_cluster_ratio)`
    in O(N log N) via 5° angle buckets and sliding perpendicular-offset sweep.
    """
    n_total = len(segs)
    if n_total < 2:
        return (0.0, 0.0, 0.0)

    if n_total > max_sample:
        step = n_total / float(max_sample)
        sampled = [segs[int(i * step)] for i in range(max_sample)]
    else:
        sampled = segs
    n = len(sampled)

    # Precompute orientation bucket (0..35, 5° per bucket), projection along u and normal n
    buckets: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    for idx, (x1, y1, x2, y2, length) in enumerate(sampled):
        if length < 1e-3:
            continue
        dx = x2 - x1
        dy = y2 - y1
        ang = math.degrees(math.atan2(dy, dx)) % 180.0
        b = int(round(ang / 5.0)) % 36
        rad = math.radians(b * 5.0)
        ux, uy = math.cos(rad), math.sin(rad)
        nx, ny = -uy, ux
        t1 = x1 * ux + y1 * uy
        t2 = x2 * ux + y2 * uy
        t_min, t_max = (t1, t2) if t1 <= t2 else (t2, t1)
        perp = 0.5 * ((x1 * nx + y1 * ny) + (x2 * nx + y2 * ny))
        buckets[b].append((idx, perp, t_min, t_max, length))

    best_gap: dict[int, float] = {}
    tread_indices: set[int] = set()

    for b, items in buckets.items():
        if len(items) < 2:
            continue
        items.sort(key=lambda it: it[1])
        m = len(items)

        # 1. Parallel pair detection (gap in [15, 800] mm, meaningful longitudinal overlap)
        for i in range(m):
            idx_i, perp_i, tmin_i, tmax_i, len_i = items[i]
            for j in range(i + 1, m):
                idx_j, perp_j, tmin_j, tmax_j, len_j = items[j]
                gap = perp_j - perp_i
                if gap > 800.0:
                    break
                if gap < 15.0:
                    continue
                ov = min(tmax_i, tmax_j) - max(tmin_i, tmin_j)
                min_len = min(len_i, len_j)
                if ov >= max(100.0, 0.30 * min_len):
                    if idx_i not in best_gap or gap < best_gap[idx_i]:
                        best_gap[idx_i] = gap
                    if idx_j not in best_gap or gap < best_gap[idx_j]:
                        best_gap[idx_j] = gap

        # 2. Stair tread cluster detection (>= 4 evenly spaced parallel steps in [160, 380] mm)
        tread_cands = [it for it in items if 500.0 <= it[4] <= 2600.0]
        if len(tread_cands) >= 4:
            # Group by overlapping t-span (flight width)
            groups: list[list[tuple[int, float, float, float, float]]] = []
            for cand in tread_cands:
                placed = False
                for grp in groups:
                    ref = grp[0]
                    ov = min(cand[3], ref[3]) - max(cand[2], ref[2])
                    if ov >= 0.60 * min(cand[4], ref[4]):
                        grp.append(cand)
                        placed = True
                        break
                if not placed:
                    groups.append([cand])

            for grp in groups:
                if len(grp) < 4:
                    continue
                grp.sort(key=lambda it: it[1])
                run = [grp[0]]
                run_gaps: list[float] = []
                for k in range(1, len(grp)):
                    g = grp[k][1] - grp[k - 1][1]
                    if 160.0 <= g <= 380.0:
                        if not run_gaps or abs(g - statistics.median(run_gaps)) <= 35.0:
                            run.append(grp[k])
                            run_gaps.append(g)
                            continue
                    if len(run) >= 4:
                        for r_it in run:
                            tread_indices.add(r_it[0])
                    run = [grp[k]]
                    run_gaps = []
                if len(run) >= 4:
                    for r_it in run:
                        tread_indices.add(r_it[0])

    parallel_pair_ratio = len(best_gap) / float(n)
    median_pair_gap_mm = float(statistics.median(best_gap.values())) if best_gap else 0.0
    tread_ratio = len(tread_indices) / float(n)
    return (parallel_pair_ratio, median_pair_gap_mm, tread_ratio)


def _update_text_regex_hits(hits: dict[str, int], text: str) -> bool:
    """Update text regex hit counters for one text string; returns True if valid axis label."""
    s = (text or "").strip()
    if not s:
        return False

    is_col_mark = bool(_COL_MARK_RE.search(s))
    if _BEAM_PINGFA_RE.search(s):
        hits["beam_pingfa"] += 1
    elif _BEAM_MARK_RE.search(s):
        hits["beam_mark"] += 1
    elif not is_col_mark and _BEAM_SECTION_RE.search(s):
        hits["beam_section"] += 1

    if _SLAB_THICK_RE.search(s):
        hits["slab_thick"] += 1
    if _SLAB_ELEV_RE.search(s):
        hits["slab_elev"] += 1
    if _SLAB_NOTE_RE.search(s):
        hits["slab_note"] += 1

    is_axis = bool(_VALID_AXIS_LABEL_RE.match(s))
    if is_axis:
        hits["axis_label"] += 1

    if not is_axis and not is_col_mark and not _CONCRETE_GRADE_RE.match(s):
        if _OPENING_CODE_RE.search(s):
            hits["opening_code"] += 1

    if _STAIR_NOTE_RE.search(s):
        hits["stair_note"] += 1
    if _RAILING_NOTE_RE.search(s):
        hits["railing_note"] += 1

    return is_axis


def extract_layer_feature_profiles(
    dxf_path: str | Path,
    *,
    discipline: str | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Scan any DXF (including fully obfuscated `OBF_L01..Lxx`) and extract purely geometric
    and textual per-layer feature profiles compatible with `map_unknown_layers`.
    """
    doc = ezdxf.readfile(str(Path(dxf_path).resolve()))
    layer_lt_map: dict[str, str] = {}
    for ly in doc.layers:
        try:
            layer_lt_map[ly.dxf.name.lower()] = str(ly.dxf.get("linetype", "CONTINUOUS") or "CONTINUOUS")
        except Exception:
            layer_lt_map[ly.dxf.name.lower()] = "CONTINUOUS"

    stats: dict[str, dict[str, Any]] = {}

    def _get_bucket(layer_name: str) -> dict[str, Any]:
        b = stats.get(layer_name)
        if b is None:
            b = {
                "line_count": 0,
                "polyline_count": 0,
                "circle_count": 0,
                "arc_count": 0,
                "text_count": 0,
                "closed_poly_count": 0,
                "small_square_count": 0,
                "door_arc_count": 0,
                "dashed_count": 0,
                "styled_count": 0,
                "seg_lengths": [],
                "pair_segs": [],
                "circles": [],
                "axis_texts": [],
                "text_regex_hits": defaultdict(int),
            }
            stats[layer_name] = b
        return b

    all_bubble_circles: list[tuple[float, float, float]] = []
    all_axis_texts: list[tuple[float, float]] = []

    def _record_linetype(b: dict[str, Any], ent, eff_layer: str) -> None:
        ent_lt = str(ent.dxf.get("linetype", "BYLAYER") or "BYLAYER")
        if ent_lt.upper() in ("BYLAYER", "BYBLOCK", ""):
            eff_lt = layer_lt_map.get(eff_layer.lower(), "CONTINUOUS")
        else:
            eff_lt = ent_lt
        b["styled_count"] += 1
        if _is_dashed_linetype(eff_lt):
            b["dashed_count"] += 1

    def _process_entity(ent, eff_layer: str, depth: int = 0) -> None:
        et = ent.dxftype()
        if et == "INSERT":
            # Extract ATTRIB texts first (e.g. attribute-based axis bubbles)
            for attrib in getattr(ent, "attribs", ()):
                a_ly = attrib.dxf.layer if attrib.dxf.hasattr("layer") else eff_layer
                if a_ly == "0":
                    a_ly = eff_layer
                txt = decode_layer_name(str(attrib.dxf.get("text", "") or "")).strip()
                if txt:
                    ab = _get_bucket(a_ly)
                    ab["text_count"] += 1
                    ax, ay = get_text_anchor_xy(attrib)
                    if _update_text_regex_hits(ab["text_regex_hits"], txt):
                        ab["axis_texts"].append((ax, ay))
                        all_axis_texts.append((ax, ay))
            if depth < 2:
                try:
                    for child in ent.virtual_entities():
                        c_ly = child.dxf.layer if child.dxf.hasattr("layer") else "0"
                        if c_ly == "0":
                            c_ly = eff_layer
                        _process_entity(child, c_ly, depth + 1)
                except Exception:
                    pass
            return

        b = _get_bucket(eff_layer)

        if et == "LINE":
            x1, y1 = float(ent.dxf.start.x), float(ent.dxf.start.y)
            x2, y2 = float(ent.dxf.end.x), float(ent.dxf.end.y)
            length = math.hypot(x2 - x1, y2 - y1)
            if length > 1e-3:
                b["line_count"] += 1
                b["seg_lengths"].append(length)
                b["pair_segs"].append((x1, y1, x2, y2, length))
                _record_linetype(b, ent, eff_layer)

        elif et == "LWPOLYLINE":
            raw_pts = [(float(p[0]), float(p[1])) for p in ent.get_points("xy")]
            if len(raw_pts) < 2:
                return
            b["polyline_count"] += 1
            _record_linetype(b, ent, eff_layer)
            is_closed = bool(ent.closed) or (
                len(raw_pts) >= 4
                and math.hypot(raw_pts[0][0] - raw_pts[-1][0], raw_pts[0][1] - raw_pts[-1][1]) <= 1.0
            )
            pts_clean = raw_pts[:-1] if (
                len(raw_pts) >= 4
                and math.hypot(raw_pts[0][0] - raw_pts[-1][0], raw_pts[0][1] - raw_pts[-1][1]) <= 1.0
            ) else raw_pts

            is_small_square = False
            if is_closed and len(pts_clean) >= 3:
                b["closed_poly_count"] += 1
                xs = [p[0] for p in pts_clean]
                ys = [p[1] for p in pts_clean]
                dx = max(xs) - min(xs)
                dy = max(ys) - min(ys)
                mn, mx = min(dx, dy), max(dx, dy)
                if 150.0 <= mn and mx <= 1800.0 and (mx / max(1e-6, mn)) <= 3.0:
                    b["small_square_count"] += 1
                    is_small_square = True

            seg_pts = pts_clean + ([pts_clean[0]] if is_closed else [])
            for k in range(len(seg_pts) - 1):
                x1, y1 = seg_pts[k]
                x2, y2 = seg_pts[k + 1]
                length = math.hypot(x2 - x1, y2 - y1)
                if length > 1e-3:
                    b["seg_lengths"].append(length)
                    # Exclude compact closed square columns from open-line parallel pair matching
                    if not is_small_square:
                        b["pair_segs"].append((x1, y1, x2, y2, length))

        elif et == "CIRCLE":
            cx, cy = float(ent.dxf.center.x), float(ent.dxf.center.y)
            r = float(ent.dxf.radius)
            b["circle_count"] += 1
            if 80.0 <= r <= 1200.0:
                b["circles"].append((cx, cy, r))
                all_bubble_circles.append((cx, cy, r))

        elif et == "ARC":
            r = float(ent.dxf.radius)
            sa = float(ent.dxf.start_angle)
            ea = float(ent.dxf.end_angle)
            sweep = (ea - sa) % 360.0
            b["arc_count"] += 1
            b["seg_lengths"].append(r * math.radians(sweep))
            if 350.0 <= r <= 1800.0 and 55.0 <= sweep <= 125.0:
                b["door_arc_count"] += 1

        elif et in ("TEXT", "MTEXT"):
            txt = get_text_content(ent)
            b["text_count"] += 1
            if txt:
                tx, ty = get_text_anchor_xy(ent)
                if _update_text_regex_hits(b["text_regex_hits"], txt):
                    b["axis_texts"].append((tx, ty))
                    all_axis_texts.append((tx, ty))

    for ent in doc.modelspace():
        ly = ent.dxf.layer if ent.dxf.hasattr("layer") else "0"
        _process_entity(ent, ly, depth=0)

    profiles: dict[str, dict[str, Any]] = {}
    for layer_name, b in stats.items():
        seg_lens: list[float] = b["seg_lengths"]
        mean_seg_len = float(sum(seg_lens) / len(seg_lens)) if seg_lens else 0.0
        long_span_ratio = (
            sum(1 for lv in seg_lens if lv >= 5000.0) / float(len(seg_lens))
            if seg_lens
            else 0.0
        )

        poly_n = b["polyline_count"]
        closed_poly_ratio = (b["closed_poly_count"] / float(poly_n)) if poly_n > 0 else 0.0
        small_square_ratio = (b["small_square_count"] / float(poly_n)) if poly_n > 0 else 0.0
        dashed_ratio = (b["dashed_count"] / float(b["styled_count"])) if b["styled_count"] > 0 else 0.0

        pair_ratio, med_gap, tread_ratio = _compute_parallel_and_tread_metrics(b["pair_segs"])

        # Circle + axis-label bubble co-location check
        bubble_matches = 0
        if b["circles"]:
            for cx, cy, r in b["circles"]:
                tol = max(1.6 * r, 500.0)
                if any(math.hypot(tx - cx, ty - cy) <= tol for tx, ty in all_axis_texts):
                    bubble_matches += 1
        elif b["axis_texts"] and all_bubble_circles:
            for tx, ty in b["axis_texts"]:
                if any(math.hypot(tx - cx, ty - cy) <= max(1.6 * r, 500.0) for cx, cy, r in all_bubble_circles):
                    bubble_matches += 1
        has_bubbles = bubble_matches >= 2

        prof: dict[str, Any] = {
            "line_count": int(b["line_count"]),
            "polyline_count": int(poly_n),
            "circle_count": int(b["circle_count"]),
            "arc_count": int(b["arc_count"]),
            "text_count": int(b["text_count"]),
            "parallel_pair_ratio": round(pair_ratio, 4),
            "closed_poly_ratio": round(closed_poly_ratio, 4),
            "small_square_ratio": round(small_square_ratio, 4),
            "has_circle_text_bubbles": bool(has_bubbles),
            "has_door_arcs": bool(b["door_arc_count"] >= 2),
            "text_regex_hits": dict(b["text_regex_hits"]),
            "mean_seg_len_mm": round(mean_seg_len, 2),
            "median_pair_gap_mm": round(med_gap, 2),
            "long_span_ratio": round(long_span_ratio, 4),
            "linetype_dashed_ratio": round(dashed_ratio, 4),
            "parallel_tread_cluster_ratio": round(tread_ratio, 4),
        }
        if discipline:
            prof["discipline"] = str(discipline).strip().lower()
        profiles[layer_name] = prof

    return profiles


# ---------------------------------------------------------------------------
# 4. Ground-Truth Role Helper & Non-Mutating Stress-Test Runner
# ---------------------------------------------------------------------------

def infer_ground_truth_layer_role(layer_name: str, discipline: str | None = None) -> str:
    """Infer canonical semantic role from an un-obfuscated CAD layer name for benchmark evaluation."""
    dec = decode_layer_name(layer_name)
    u = dec.upper()

    if is_grid_line_layer(layer_name):
        return "grid_line"
    if is_grid_bubble_layer(layer_name):
        return "grid_bubble"

    is_text_ly = any(k in u for k in ("TEXT", "TXT", "NOTE", "ANNO", "MARK", "LABEL")) or any(
        k in dec for k in ("文字", "标注", "注写", "平法")
    )
    if any(k in u for k in ("BEAM", "GIRDER")) or ("梁" in dec):
        return "beam_text" if is_text_ly else "beam"
    if any(k in u for k in ("SLAB", "FLOOR", "PLATE")) or ("板" in dec):
        return "slab_text" if is_text_ly else "unknown"
    if any(k in u for k in ("COL", "PILLAR")) or ("柱" in dec):
        return "column"
    if any(k in u for k in ("WALL",)) or ("墙" in dec):
        return "wall"
    if any(k in u for k in ("DOOR", "WIND", "WIN", "OPEN", "CURT", "GLAZ")) or any(
        k in dec for k in ("门", "窗", "洞", "幕墙")
    ):
        return "opening"
    if any(k in u for k in ("STAIR", "STEP")) or ("梯" in dec):
        return "stair"
    if any(k in u for k in ("RAIL", "HAND", "GUARD", "BALU")) or any(k in dec for k in ("栏杆", "扶手", "护栏")):
        return "railing"
    return "unknown"


def _evaluate_dxf_obfuscation(
    src_dxf: Path,
    dst_dxf: Path,
    *,
    seed: int,
    discipline: str | None,
) -> dict[str, Any]:
    obf_res = obfuscate_dxf_layers(src_dxf, dst_dxf, seed=seed, preserve_grid_layers=False)
    profiles = extract_layer_feature_profiles(dst_dxf, discipline=discipline)
    pred_roles = map_unknown_layers(profiles, mode="offline_deterministic")

    details: list[dict[str, Any]] = []
    evaluated = 0
    correct = 0
    for obf_name, orig_name in sorted(obf_res["reverse_map"].items()):
        if obf_name not in profiles:
            continue
        gt_role = infer_ground_truth_layer_role(orig_name, discipline=discipline)
        pred_role = pred_roles.get(obf_name, "unknown")
        is_hit = (pred_role == gt_role)
        if gt_role != "unknown":
            evaluated += 1
            if is_hit:
                correct += 1
        details.append({
            "obf_layer": obf_name,
            "orig_layer": orig_name,
            "gt_role": gt_role,
            "pred_role": pred_role,
            "correct": bool(is_hit),
        })

    acc = round(correct / float(evaluated), 4) if evaluated > 0 else 0.0
    return {
        "src_dxf": str(src_dxf),
        "obf_dxf": str(dst_dxf),
        "obfuscated_count": obf_res["obfuscated_count"],
        "evaluated_known_layers": evaluated,
        "correct_layers": correct,
        "recovery_accuracy": acc,
        "layer_details": details,
    }


def run_perturbation_stress_test(
    case_dir: str | Path,
    out_dir: str | Path,
    *,
    angle_deg: float = 90.0,
    seed: int = 42,
    run_pipeline: bool = False,
) -> dict[str, Any]:
    """
    Generate perturbed copies (Random-Layer obfuscated + rigidly rotated) strictly inside `out_dir`
    (NEVER mutating `case_dir`), benchmark offline layer-role recovery accuracy, and optionally
    execute `run_pipeline_v01` on the rotated case to verify `valid_element_count > 0` and
    `failed_element_count == 0`.
    """
    cdir = Path(case_dir).resolve()
    odir = Path(out_dir).resolve()
    odir.mkdir(parents=True, exist_ok=True)

    # Locate source DXFs without mutating case_dir
    input_dir = cdir / "input" if (cdir / "input").is_dir() else cdir
    arch_src = input_dir / "architecture.dxf"
    struct_src = input_dir / "structure.dxf"
    instr_src = cdir / "instruction.md"

    obf_case_dir = odir / "obfuscated_case"
    obf_in_dir = obf_case_dir / "input"
    obf_in_dir.mkdir(parents=True, exist_ok=True)

    rot_case_dir = odir / "rotated_case"
    rot_in_dir = rot_case_dir / "input"
    rot_in_dir.mkdir(parents=True, exist_ok=True)

    if instr_src.is_file():
        shutil.copy2(instr_src, obf_case_dir / "instruction.md")
        shutil.copy2(instr_src, rot_case_dir / "instruction.md")

    obf_results: dict[str, Any] = {}
    rot_results: dict[str, Any] = {"angle_deg": float(angle_deg)}

    if arch_src.is_file():
        obf_results["architecture"] = _evaluate_dxf_obfuscation(
            arch_src, obf_in_dir / "architecture.dxf", seed=seed, discipline="arch"
        )
        rot_results["architecture"] = rotate_dxf_plan(
            arch_src, rot_in_dir / "architecture.dxf", angle_deg=angle_deg
        )

    if struct_src.is_file():
        obf_results["structure"] = _evaluate_dxf_obfuscation(
            struct_src, obf_in_dir / "structure.dxf", seed=seed, discipline="struct"
        )
        rot_results["structure"] = rotate_dxf_plan(
            struct_src, rot_in_dir / "structure.dxf", angle_deg=angle_deg
        )

    tot_eval = sum(int(v.get("evaluated_known_layers", 0)) for v in obf_results.values())
    tot_corr = sum(int(v.get("correct_layers", 0)) for v in obf_results.values())
    overall_acc = round(tot_corr / float(tot_eval), 4) if tot_eval > 0 else 0.0

    pipeline_res: dict[str, Any] | None = None
    if run_pipeline:
        from cad2bim.pipeline_v01 import run_pipeline_v01

        pipe_out = odir / "pipeline_rotated_out"
        summary = run_pipeline_v01(rot_case_dir, pipe_out)
        vr = summary.get("verify_readback") or {}
        valid_cnt = int(vr.get("valid_element_count", 0) or 0)
        failed_cnt = int(vr.get("failed_element_count", 0) or 0)
        pipeline_res = {
            "out_dir": str(pipe_out),
            "ifc_path": summary.get("ifc_path"),
            "valid_element_count": valid_cnt,
            "failed_element_count": failed_cnt,
            "passed": bool(valid_cnt > 0 and failed_cnt == 0),
        }

    report: dict[str, Any] = {
        "case_dir": str(cdir),
        "out_dir": str(odir),
        "seed": int(seed),
        "angle_deg": float(angle_deg),
        "overall_layer_recovery_accuracy": overall_acc,
        "obfuscation": obf_results,
        "rotation": rot_results,
        "pipeline_verification": pipeline_res,
    }
    (odir / "perturbation_stress_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


# ---------------------------------------------------------------------------
# 4. Generalization Perturbations for AI Drawing Understanding (Task 6)
# ---------------------------------------------------------------------------

_TITLE_SYNONYM_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("几何协调修订", "节点构造变更单"),
    ("门窗—梁节点", "窗顶与连梁详图"),
    ("门窗-梁节点", "窗顶与连梁详图"),
    ("仅替代", "本变更单替换"),
    ("保留原图", "维持原设计不变"),
    ("标高以米计，其余尺寸以毫米计", "标高单位：m，尺寸单位：mm"),
)


def perturb_revision_dxf_generalization(
    src_dxf: str | Path,
    dst_dxf: str | Path,
    *,
    shift_xy_mm: tuple[float, float] = (180000.0, -95000.0),
    shuffle_detail_slots: list[tuple[float, float, float, float]] | None = None,
    reword_titles: bool = True,
    scrub_layers: bool = True,
    seed: int = 77,
) -> dict[str, Any]:
    """
    Generate an unseen perturbed DXF variant combining:
    1) Sheet-frame translation (`shift_xy_mm`),
    2) Optional detail-slot permutation (`shuffle_detail_slots`: list of `(x0, y0, x1, y1)` bboxes
       whose contained entities are cyclically swapped),
    3) Title & clause synonym rewording (`reword_titles`),
    4) Deterministic opaque layer scrubbing (`scrub_layers`).

    Strictly isolated in `cad2bim.eval`; never mutates `src_dxf`.
    """
    src_path = Path(src_dxf).resolve()
    dst_path = Path(dst_dxf).resolve()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    doc = ezdxf.readfile(str(src_path))
    msp = doc.modelspace()

    # 1. Optional cyclic slot shuffle on detail regions before global shift
    slot_perm: list[int] = []
    if shuffle_detail_slots and len(shuffle_detail_slots) >= 2:
        n_slots = len(shuffle_detail_slots)
        rng = random.Random(seed)
        slot_perm = list(range(n_slots))
        while slot_perm == list(range(n_slots)):
            rng.shuffle(slot_perm)

        slot_centers = [
            (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])) for b in shuffle_detail_slots
        ]
        # Pre-assign entities so one entity is moved at most once
        ent_to_slot: list[tuple[Any, int]] = []
        for ent in list(msp):
            pt = None
            et = ent.dxftype()
            try:
                if et in ("TEXT", "MTEXT"):
                    pt = get_text_anchor_xy(ent)
                elif et == "LINE":
                    pt = (
                        0.5 * (float(ent.dxf.start.x) + float(ent.dxf.end.x)),
                        0.5 * (float(ent.dxf.start.y) + float(ent.dxf.end.y)),
                    )
                elif et == "LWPOLYLINE":
                    pts = list(ent.get_points("xy"))
                    if pts:
                        pt = (
                            sum(float(p[0]) for p in pts) / len(pts),
                            sum(float(p[1]) for p in pts) / len(pts),
                        )
            except Exception:
                pt = None
            if pt is None:
                continue
            for idx_s, (x0, y0, x1, y1) in enumerate(shuffle_detail_slots):
                if x0 <= pt[0] <= x1 and y0 <= pt[1] <= y1:
                    ent_to_slot.append((ent, idx_s))
                    break

        for ent, idx_s in ent_to_slot:
            dst_s = slot_perm[idx_s]
            dx_s = slot_centers[dst_s][0] - slot_centers[idx_s][0]
            dy_s = slot_centers[dst_s][1] - slot_centers[idx_s][1]
            if abs(dx_s) > 1e-6 or abs(dy_s) > 1e-6:
                try:
                    ent.transform(Matrix44.translate(dx_s, dy_s, 0.0))
                except Exception:
                    pass

    # 2. Global sheet-frame translation
    sx, sy = float(shift_xy_mm[0]), float(shift_xy_mm[1])
    if abs(sx) > 1e-6 or abs(sy) > 1e-6:
        mat = Matrix44.translate(sx, sy, 0.0)
        for ent in list(msp):
            try:
                ent.transform(mat)
            except Exception:
                pass

    # 3. Title & scope clause synonym rewording
    reworded_count = 0
    if reword_titles:
        for ent in list(msp):
            et = ent.dxftype()
            if et == "TEXT":
                raw = str(ent.dxf.get("text", "") or "")
                nxt = raw
                for old_s, new_s in _TITLE_SYNONYM_REPLACEMENTS:
                    nxt = nxt.replace(old_s, new_s)
                if nxt != raw:
                    ent.dxf.text = nxt
                    reworded_count += 1
            elif et == "MTEXT":
                raw = str(ent.text or "")
                nxt = raw
                for old_s, new_s in _TITLE_SYNONYM_REPLACEMENTS:
                    nxt = nxt.replace(old_s, new_s)
                if nxt != raw:
                    ent.text = nxt
                    reworded_count += 1

    # 4. Save intermediate then optionally apply deterministic opaque layer scrub
    if scrub_layers:
        tmp_path = dst_path.with_suffix(".tmp_pre_scrub.dxf")
        doc.saveas(str(tmp_path))
        try:
            obf_info = obfuscate_dxf_layers(tmp_path, dst_path, seed=seed, preserve_grid_layers=False)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
        obf_count = int(obf_info.get("obfuscated_count", 0))
    else:
        doc.saveas(str(dst_path))
        obf_count = 0

    return {
        "src_dxf": str(src_path),
        "dst_dxf": str(dst_path),
        "shift_xy_mm": [sx, sy],
        "slot_permutation": slot_perm,
        "reworded_count": reworded_count,
        "obfuscated_layer_count": obf_count,
    }
