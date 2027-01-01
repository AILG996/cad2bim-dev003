# -*- coding: utf-8 -*-
"""
轴网识别与 2D 刚体对齐模块（通用多层版）。

核心原理：
1. 展开轴网图块后，在单个楼层视图框内提取水平/竖直主轴线（LINE 与轴线图层 LWPOLYLINE 线段）；
2. 双通道识别轴号气泡：
   - 通道 A：带属性的 INSERT 轴号块（如 _AXISO）；
   - 通道 B：轴号 CIRCLE + 内部合法轴号 TEXT/MTEXT；
3. 先将气泡按距离 ≤ 150 mm 投票绑定到轴线，再对省略内部长轴线的楼层（如 F2/M1/RF）使用成对同名气泡补全轴线；
4. 首层优先按题规 `instruction.md` 声明的原点轴交点与正 X/Y 轴方向求解无缩放刚体变换；
   若局部楼层（如 B1）缺少部分基准轴，则基于首层 `global_x_axes_mm` / `global_y_axes_mm` 同名轴线中位数对齐并校验残差；
5. 用题规参考轴距独立复核，输出 `spacing_checks` 与 `shared_axis_max_err_mm`。
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict, deque

import numpy as np

from cad2bim.exceptions import InvalidGeometryError
from cad2bim.views.dxf_utils import (
    block_has_axis_bubble_geometry,
    decode_layer_name,
    get_text_candidate_points,
    get_text_content,
    is_grid_bubble_layer,
    is_grid_line_layer,
    iter_filtered_entities,
    iter_grid_entities,
)

# 合法轴号正则：排除 100/3900/- 等尺寸与杂符号，保留 1..99, A..Z, 1/A, A', 1-1 等
VALID_AXIS_LABEL_RE = re.compile(
    r"^(?:[0-9]{1,2}|[A-Za-z]|[0-9]{1,2}/[0-9A-Za-z]+|[A-Za-z]/[0-9A-Za-z]+|[0-9A-Za-z]['\-][0-9A-Za-z]?)$"
)
ALIGNMENT_MAX_RESIDUAL_MM = 10.0


def _select_fit_triangle(target_pts: np.ndarray) -> list[int]:
    """确定性选择覆盖面积最大的 3 个非共线拟合点（与 Codex P07 `select_fit` 一致）。"""
    if len(target_pts) < 3:
        return []
    vec = target_pts - target_pts[0]
    j = int(np.argmax(np.sum(vec ** 2, axis=1)))
    k = int(np.argmax(np.abs(vec[:, 0] * vec[j, 1] - vec[:, 1] * vec[j, 0])))
    fit = [0, j, k]
    if len(set(fit)) != 3:
        return []
    s = np.linalg.svd(target_pts[fit] - target_pts[fit].mean(axis=0), compute_uv=False)
    if s[1] <= max(1e-6, s[0] * 1e-8):
        return []
    return fit


def _is_secondary_axis_pair(pair: str) -> bool:
    """间距对里是否含附轴（插轴）标签，如 `1/0A`、`3/B`、`1/01`。"""
    return "/" in (pair or "")


def verify_frame_alignment_p07(
    frame: dict,
    reference_frame: dict | None = None,
    max_residual_mm: float = ALIGNMENT_MAX_RESIDUAL_MM,
) -> dict:
    """
    类 Codex P07 对齐硬门禁校验：
    1. 刚体旋转正交性与严格右手系校验（`det(R) > 0` 且 `|det(R) - 1| <= 1e-4`，严禁镜像/缩放）；
    2. 共享轴残差与题规参考轴距校验（阈值默认 `10.0 mm`）；
    3. 当存在参考帧与本地/全局轴表时，执行留出轴交点残差与正逆往返误差校验。
    """
    reasons: list[str] = []
    secondary_spacing_warns: list[str] = []
    out: dict = {
        "passed": False,
        "det_r": None,
        "ortho_err": None,
        "holdout_count": 0,
        "holdout_max_residual_mm": None,
        "roundtrip_max_mm": None,
        "outlier_axes": {"x": [], "y": []},
        "secondary_spacing_warnings": secondary_spacing_warns,
        "reasons": reasons,
    }
    raw_m = frame.get("transform_2d")
    if raw_m is None:
        reasons.append("missing_transform_2d")
        return out
    try:
        m = np.asarray(raw_m, dtype=float)
    except Exception:
        reasons.append("invalid_transform_2d")
        return out
    if m.shape != (3, 3) or not np.isfinite(m).all():
        reasons.append("non_finite_or_bad_shape_transform_2d")
        return out

    r_mat = m[:2, :2]
    det_r = float(np.linalg.det(r_mat))
    ortho_err = float(np.max(np.abs(r_mat.T @ r_mat - np.eye(2))))
    out["det_r"] = round(det_r, 6)
    out["ortho_err"] = round(ortho_err, 6)

    if det_r <= 0.0:
        reasons.append(f"mirror_reflection_forbidden:det={det_r:.6f}")
    elif abs(det_r - 1.0) > 1e-4:
        reasons.append(f"non_rigid_scale:det={det_r:.6f}")
    if ortho_err > 1e-4:
        reasons.append(f"non_orthogonal_rotation:err={ortho_err:.6f}")

    shared_err = float(frame.get("shared_axis_max_err_mm", 0.0) or 0.0)
    if not math.isfinite(shared_err) or shared_err > max_residual_mm:
        reasons.append(f"shared_axis_residual_exceeded:{shared_err:.3f}mm>{max_residual_mm:.1f}mm")

    for sc in frame.get("spacing_checks") or []:
        err = abs(float(sc.get("error_mm", 0.0) or 0.0))
        pair = str(sc.get("pair", "?"))
        if math.isfinite(err) and err > max_residual_mm and _is_secondary_axis_pair(pair):
            # 附轴间距超差：记警告，不否决整层（整层由主轴最小二乘决定）
            secondary_spacing_warns.append(f"{pair}={err:.2f}mm")
            continue
        if not math.isfinite(err) or err > max_residual_mm or not sc.get("ok_10mm", True):
            reasons.append(f"spacing_check_failed:{pair}={err:.2f}mm")

    # 留出轴交点检查（仅当双方均具备轴坐标字典且刚体矩阵可逆）
    if reference_frame and det_r > 0.0 and ortho_err <= 1e-4:
        v_loc = frame.get("v_axes_dxf_mm") or {}
        h_loc = frame.get("h_axes_dxf_mm") or {}
        ref_gx = reference_frame.get("global_x_axes_mm") or {}
        ref_gy = reference_frame.get("global_y_axes_mm") or {}
        used = frame.get("shared_axes_used")
        if v_loc and h_loc and ref_gx and ref_gy:
            if abs(r_mat[0, 0]) > 0.5:
                kx = sorted((set(v_loc) & set(ref_gx)) & (set(used["x"]) if isinstance(used, dict) and used.get("x") else set(v_loc)))
                ky = sorted((set(h_loc) & set(ref_gy)) & (set(used["y"]) if isinstance(used, dict) and used.get("y") else set(h_loc)))
                ex = {a: abs(float(r_mat[0, 0] * v_loc[a] + m[0, 2] - ref_gx[a])) for a in kx}
                ey = {b: abs(float(r_mat[1, 1] * h_loc[b] + m[1, 2] - ref_gy[b])) for b in ky}
                in_x = [a for a in kx if ex[a] <= max_residual_mm]
                out_x = [a for a in kx if ex[a] > max_residual_mm]
                in_y = [b for b in ky if ey[b] <= max_residual_mm]
                out_y = [b for b in ky if ey[b] > max_residual_mm]
                total_axes = len(kx) + len(ky)
                if (
                    (out_x or out_y)
                    and len(in_x) >= 3
                    and len(in_y) >= 3
                    and len(out_x) <= 1
                    and len(out_y) <= 1
                    and total_axes > 0
                    and (len(in_x) + len(in_y)) / total_axes >= 0.80
                ):
                    use_x, use_y = in_x, in_y
                    out["outlier_axes"] = {"x": out_x, "y": out_y}
                else:
                    use_x, use_y = kx, ky
                pairs = [
                    ((float(v_loc[a]), float(h_loc[b])), (float(ref_gx[a]), float(ref_gy[b])))
                    for a in use_x for b in use_y
                ]
            else:
                kx = sorted((set(h_loc) & set(ref_gx)) & (set(used["x"]) if isinstance(used, dict) and used.get("x") else set(h_loc)))
                ky = sorted((set(v_loc) & set(ref_gy)) & (set(used["y"]) if isinstance(used, dict) and used.get("y") else set(v_loc)))
                ex = {a: abs(float(r_mat[0, 1] * h_loc[a] + m[0, 2] - ref_gx[a])) for a in kx}
                ey = {b: abs(float(r_mat[1, 0] * v_loc[b] + m[1, 2] - ref_gy[b])) for b in ky}
                in_x = [a for a in kx if ex[a] <= max_residual_mm]
                out_x = [a for a in kx if ex[a] > max_residual_mm]
                in_y = [b for b in ky if ey[b] <= max_residual_mm]
                out_y = [b for b in ky if ey[b] > max_residual_mm]
                total_axes = len(kx) + len(ky)
                if (
                    (out_x or out_y)
                    and len(in_x) >= 3
                    and len(in_y) >= 3
                    and len(out_x) <= 1
                    and len(out_y) <= 1
                    and total_axes > 0
                    and (len(in_x) + len(in_y)) / total_axes >= 0.80
                ):
                    use_x, use_y = in_x, in_y
                    out["outlier_axes"] = {"x": out_x, "y": out_y}
                else:
                    use_x, use_y = kx, ky
                pairs = [
                    ((float(v_loc[b]), float(h_loc[a])), (float(ref_gx[a]), float(ref_gy[b])))
                    for a in use_x for b in use_y
                ]
            if len(pairs) >= 4:
                src_pts = np.asarray([p[0] for p in pairs], dtype=float)
                dst_pts = np.asarray([p[1] for p in pairs], dtype=float)
                fit_idx = _select_fit_triangle(dst_pts)
                fit_set = set(fit_idx)
                hold_idx = [i for i in range(len(pairs)) if i not in fit_set]
                inv_m = np.eye(3, dtype=float)
                inv_m[:2, :2] = r_mat.T
                inv_m[:2, 2] = -(r_mat.T @ m[:2, 2])
                if hold_idx:
                    hold_errs: list[float] = []
                    rt_errs: list[float] = []
                    for i in hold_idx:
                        lp = np.array([src_pts[i, 0], src_pts[i, 1], 1.0], dtype=float)
                        gp = m @ lp
                        back = inv_m @ gp
                        hold_errs.append(math.hypot(float(gp[0] - dst_pts[i, 0]), float(gp[1] - dst_pts[i, 1])))
                        rt_errs.append(math.hypot(float(back[0] - lp[0]), float(back[1] - lp[1])))
                    h_max = max(hold_errs)
                    rt_max = max(rt_errs)
                    out["holdout_count"] = len(hold_idx)
                    out["holdout_max_residual_mm"] = round(h_max, 4)
                    out["roundtrip_max_mm"] = round(rt_max, 8)
                    if h_max > max_residual_mm:
                        reasons.append(f"holdout_residual_exceeded:{h_max:.3f}mm>{max_residual_mm:.1f}mm")
                    if rt_max >= 1e-3:
                        reasons.append(f"roundtrip_error_exceeded:{rt_max:.6f}mm")

    out["passed"] = len(reasons) == 0
    return out


def _is_grid_line_layer(layer_name: str) -> bool:
    return is_grid_line_layer(layer_name)


def _cluster_coords_with_counts(values: list[float], tol_mm: float = 50.0) -> list[tuple[float, int]]:
    """将近似共线的轴线坐标聚类取均值并记录线段数。"""
    if not values:
        return []
    vals = sorted(values)
    clusters: list[list[float]] = [[vals[0]]]
    for v in vals[1:]:
        if v - clusters[-1][-1] <= tol_mm:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [(sum(c) / len(c), len(c)) for c in clusters]


def _cluster_coords(values: list[float], tol_mm: float = 50.0) -> list[float]:
    """将近似共线的轴线坐标聚类取均值。"""
    return [c for c, _ in _cluster_coords_with_counts(values, tol_mm=tol_mm)]


def apply_transform_2d(pt_xy: tuple[float, float], matrix_3x3: list[list[float]]) -> tuple[float, float]:
    """用 3×3 齐次刚体变换矩阵将 DXF 局部坐标转换到全局建筑毫米坐标。"""
    x, y = pt_xy
    m = matrix_3x3
    gx = m[0][0] * x + m[0][1] * y + m[0][2]
    gy = m[1][0] * x + m[1][1] * y + m[1][2]
    return (gx, gy)


def _best_collinear_cluster(
    pts: list[tuple[float, float]],
    axis: str,
    align_tol_mm: float = 25.0,
    min_span_mm: float = 4000.0,
) -> float | None:
    """
    在同名气泡坐标中寻找共线且跨度最大的气泡组，返回其固定坐标均值。
    axis="v" 表示竖轴（固定 X，比较 Y 跨度）；axis="h" 表示横轴（固定 Y，比较 X 跨度）。
    """
    if len(pts) < 2:
        return None
    fixed_idx, span_idx = (0, 1) if axis == "v" else (1, 0)
    ordered = sorted(pts, key=lambda p: p[fixed_idx])
    clusters: list[list[tuple[float, float]]] = [[ordered[0]]]
    for p in ordered[1:]:
        if abs(p[fixed_idx] - clusters[-1][-1][fixed_idx]) <= align_tol_mm:
            clusters[-1].append(p)
        else:
            clusters.append([p])

    best_span = -1.0
    best_coord: float | None = None
    for cl in clusters:
        if len(cl) < 2:
            continue
        span_vals = [p[span_idx] for p in cl]
        span = max(span_vals) - min(span_vals)
        if span >= min_span_mm and span > best_span:
            best_span = span
            best_coord = sum(p[fixed_idx] for p in cl) / len(cl)
    return best_coord


def _split_axis_prefix(label: str) -> tuple[str, str]:
    """拆分分区前缀与核心轴号（如 `D-1` -> `("D-", "1")`，`1/5` 与 `1` 归入无前缀组 `""`）。"""
    s = (label or "").strip()
    if "-" in s:
        head, tail = s.split("-", 1)
        if head and tail:
            return (f"{head}-", tail)
    return ("", s)


def _natural_axis_sort_key(label: str) -> tuple[str, int, int, str]:
    """按工程轴号自然序排序：数字轴按数值升序，字母轴按字母序，附轴排在对应主轴之后。"""
    prefix, core = _split_axis_prefix(label)
    if core.isdigit():
        return (prefix, 0, int(core), "")
    if len(core) == 1 and core.isalpha():
        return (prefix, 1, ord(core.upper()), core)
    m_num = re.match(r"^(\d+)(/.*|['].*)$", core)
    if m_num:
        return (prefix, 0, int(m_num.group(1)), m_num.group(2))
    m_alpha = re.match(r"^([A-Za-z])(/.*|['].*)$", core)
    if m_alpha:
        return (prefix, 1, ord(m_alpha.group(1).upper()), m_alpha.group(2))
    return (prefix, 2, 0, core.upper())


def _normalize_axis_candidates(
    axis_candidates: dict[str, list | tuple | float | int],
    *,
    dedup_tol_raw: float | None = 5.0,
) -> dict[str, list[tuple[float, int, int]]]:
    """将多种形式的候选轴坐标归一化为 `{label: [(coord, votes, segs), ...]}`，按需按原始单位容差去重。"""
    norm: dict[str, list[tuple[float, int, int]]] = {}
    for lbl, raw_val in (axis_candidates or {}).items():
        items: list[tuple[float, int, int]] = []
        if isinstance(raw_val, (int, float)):
            items.append((float(raw_val), 1, 1))
        elif isinstance(raw_val, (list, tuple)):
            for entry in raw_val:
                if isinstance(entry, (int, float)):
                    items.append((float(entry), 1, 1))
                elif isinstance(entry, (list, tuple)) and len(entry) >= 1:
                    c = float(entry[0])
                    v = int(entry[1]) if len(entry) >= 2 else 1
                    s = int(entry[2]) if len(entry) >= 3 else 1
                    items.append((c, v, s))
                elif isinstance(entry, dict) and "coord" in entry:
                    items.append((
                        float(entry["coord"]),
                        int(entry.get("votes", 1)),
                        int(entry.get("segments", 1)),
                    ))
        if not items:
            continue
        if dedup_tol_raw is None:
            norm[str(lbl)] = items
            continue
        # 合并近似重合候选（<= dedup_tol_raw，即 <= 5 mm / scale），保留得分更高者
        dedup: list[tuple[float, int, int]] = []
        for c, v, s in items:
            merged = False
            for idx, (ec, ev, es) in enumerate(dedup):
                if abs(c - ec) <= dedup_tol_raw:
                    if (v, s) > (ev, es):
                        dedup[idx] = (c, v, s)
                    merged = True
                    break
            if not merged:
                dedup.append((c, v, s))
        norm[str(lbl)] = dedup
    return norm


def _dedup_normalized_candidates(
    raw_cands: dict[str, list[tuple[float, int, int]]],
    dedup_tol_raw: float,
) -> dict[str, list[tuple[float, int, int]]]:
    """对已归一化的候选轴坐标按尺度换算后的容差（5 mm / scale）合并近似重合项。"""
    out: dict[str, list[tuple[float, int, int]]] = {}
    for lbl, items in raw_cands.items():
        dedup: list[tuple[float, int, int]] = []
        for c, v, s in items:
            merged = False
            for idx, (ec, ev, es) in enumerate(dedup):
                if abs(c - ec) <= dedup_tol_raw:
                    if (v, s) > (ev, es):
                        dedup[idx] = (c, v, s)
                    merged = True
                    break
            if not merged:
                dedup.append((c, v, s))
        out[lbl] = dedup
    return out


def _default_pick_candidates(norm_cands: dict[str, list[tuple[float, int, int]]]) -> dict[str, float]:
    """无题规轴距约束时的默认回退：按 `(votes, segs)` 择优（平票保留先见项）。"""
    out: dict[str, float] = {}
    for lbl, cands in norm_cands.items():
        best = cands[0]
        for item in cands[1:]:
            if (item[1], item[2]) > (best[1], best[2]):
                best = item
        out[lbl] = round(best[0], 3)
    return out


def _solve_spacing_component(
    comp_labels: list[str],
    pairs: list[tuple[str, str, float]],
    norm_cands: dict[str, list[tuple[float, int, int]]],
    scale: float,
    tol_mm: float,
) -> tuple[dict[str, tuple[float, int, int]], int, float, float]:
    """
    在单个轴距约束连通分量上做确定性 seed-and-extend 匹配，
    选出连续轴距命中数最多、残差中位数最小的一组单调一致坐标。
    """
    comp_set = set(comp_labels)
    comp_pairs = [(fa, ta, d) for fa, ta, d in pairs if fa in comp_set and ta in comp_set]
    if not comp_pairs:
        return {}, 0, math.inf, math.inf

    adj: dict[str, list[tuple[str, float, int]]] = defaultdict(list)
    pair_dirs: list[tuple[str, str, float, int]] = []
    for fa, ta, d in comp_pairs:
        ka, kb = _natural_axis_sort_key(fa), _natural_axis_sort_key(ta)
        # 若同组可比较自然序，则统一边方向；否则默认 fa -> ta 为 +1
        if ka[0] == kb[0] and ka[1] == kb[1]:
            edge_dir = 1 if kb >= ka else -1
        else:
            edge_dir = 1
        adj[fa].append((ta, d, edge_dir))
        adj[ta].append((fa, d, -edge_dir))
        pair_dirs.append((fa, ta, d, edge_dir))

    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"scale 必须为有限正数，收到：{scale!r}")

    best_assign: dict[str, tuple[float, int, int]] = {}
    best_score: tuple[int, float, float, int, int] = (-1, -math.inf, -math.inf, -1, -1)
    best_med_err = math.inf
    best_max_err = math.inf

    tol_raw = tol_mm / scale
    for seed_lbl in comp_labels:
        for seed_cand in norm_cands[seed_lbl]:
            for dir_sign in (1.0, -1.0):
                assigned: dict[str, tuple[float, int, int]] = {seed_lbl: seed_cand}
                q: deque[str] = deque([seed_lbl])
                while q:
                    u = q.popleft()
                    xu = assigned[u][0]
                    for v, d_mm, e_dir in adj[u]:
                        if v in assigned:
                            continue
                        target_xv = xu + dir_sign * e_dir * (d_mm / scale)
                        best_v_cand: tuple[float, int, int] | None = None
                        best_v_err = tol_raw + 1.0
                        for vc in norm_cands[v]:
                            err = abs(vc[0] - target_xv)
                            if err <= tol_raw and (
                                err < best_v_err - 1e-9
                                or (
                                    abs(err - best_v_err) <= 1e-9
                                    and best_v_cand is not None
                                    and (vc[1], vc[2]) > (best_v_cand[1], best_v_cand[2])
                                )
                            ):
                                best_v_err = err
                                best_v_cand = vc
                        if best_v_cand is not None:
                            assigned[v] = best_v_cand
                            q.append(v)

                errs_mm: list[float] = []
                for fa, ta, d_mm, e_dir in pair_dirs:
                    if fa in assigned and ta in assigned:
                        delta = (assigned[ta][0] - assigned[fa][0]) * scale
                        if delta * dir_sign * e_dir > 0.0:
                            err = abs(abs(delta) - d_mm)
                            if err <= tol_mm:
                                errs_mm.append(err)
                if not errs_mm:
                    continue
                matched_cnt = len(errs_mm)
                med_err = float(np.median(errs_mm))
                max_err = max(errs_mm)
                sum_votes = sum(c[1] for c in assigned.values())
                sum_segs = sum(c[2] for c in assigned.values())
                score = (matched_cnt, -round(med_err, 6), -round(max_err, 6), sum_votes, sum_segs)
                if score > best_score:
                    best_score = score
                    best_assign = assigned
                    best_med_err = med_err
                    best_max_err = max_err

    if best_score[0] <= 0:
        return {}, 0, math.inf, math.inf
    return best_assign, best_score[0], best_med_err, best_max_err


def filter_axes_by_span_sequence(
    axis_candidates: dict[str, list | tuple | float | int],
    spec_spacings_mm: list[dict] | list[float] | None,
    scale_mm_per_unit: float = 1.0,
    tol_mm: float = 10.0,
) -> dict[str, float]:
    """
    BlueprintAgent v1 轴跨序列一致性门禁（去图例/分区诱饵轴网）：
    1. 同一轴号存在多个候选坐标（真实主轴网 vs 同框图例/详图迷你轴网）时，
       按 `spec_spacings_mm` 相邻轴距序列命中数与残差中位数挑选一致子集；
    2. 同视图存在多分区前缀组（如 `1..5` vs `D-1..D-5`）时，保留与题规轴跨序列一致的轴组，
       剔除违背题规轴距的诱饵分区组；
    3. 自动兼容毫米（`1.0`）与米制（`1000.0`）单位；无 `spec_spacings_mm` 时 100% 向后兼容。
    """
    try:
        scale_val = float(scale_mm_per_unit)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"scale_mm_per_unit 必须为有限正数，收到：{scale_mm_per_unit!r}") from exc
    if not math.isfinite(scale_val) or scale_val <= 0.0:
        raise ValueError(f"scale_mm_per_unit 必须大于 0，收到：{scale_mm_per_unit!r}")

    raw_cands = _normalize_axis_candidates(axis_candidates, dedup_tol_raw=None)
    if not raw_cands:
        return {}
    if not spec_spacings_mm:
        return _default_pick_candidates(_dedup_normalized_candidates(raw_cands, 5.0 / scale_val))

    # 识别输入形式：标签轴距字典列表 vs 无标签纯数值跨度序列
    labeled_pairs: list[tuple[str, str, float]] = []
    numeric_spans: list[float] = []
    for item in spec_spacings_mm:
        if isinstance(item, dict) and "from_axis" in item and "to_axis" in item and "distance_mm" in item:
            fa, ta = str(item["from_axis"]).strip(), str(item["to_axis"]).strip()
            dist = float(item["distance_mm"])
            if fa and ta and dist > 0.0 and not _is_secondary_axis_pair(f"{fa}-{ta}"):
                labeled_pairs.append((fa, ta, dist))
        elif isinstance(item, (int, float)) and float(item) > 0.0:
            numeric_spans.append(float(item))

    if not labeled_pairs and not numeric_spans:
        return _default_pick_candidates(_dedup_normalized_candidates(raw_cands, 5.0 / scale_val))

    # 候选单位比例：默认 scale_val；若为 1.0 且全部坐标跨度 < 500（疑似米制），补试 1000.0
    all_raw_coords = [c[0] for cands in raw_cands.values() for c in cands]
    raw_span = (max(all_raw_coords) - min(all_raw_coords)) if len(all_raw_coords) >= 2 else 0.0
    candidate_scales = [scale_val]
    if abs(scale_val - 1.0) <= 1e-6 and 0.0 < raw_span < 500.0:
        candidate_scales.append(1000.0)

    def _run_for_scale(scale: float) -> tuple[dict[str, float], int, float]:
        norm_cands = _dedup_normalized_candidates(raw_cands, 5.0 / scale)
        # 情况 A：纯数值连续跨度序列（按前缀分组后各自按自然序配对打分）
        if numeric_spans and not labeled_pairs:
            groups: dict[str, list[str]] = defaultdict(list)
            for lbl in norm_cands:
                groups[_split_axis_prefix(lbl)[0]].append(lbl)
            best_group_res: dict[str, float] = {}
            best_group_key = (-1, -math.inf, -math.inf)
            best_group_med = math.inf
            for pg, lbls in groups.items():
                ordered = sorted(lbls, key=_natural_axis_sort_key)
                if len(ordered) < 2:
                    continue
                seq_pairs = [
                    (ordered[i], ordered[i + 1], numeric_spans[i])
                    for i in range(min(len(ordered) - 1, len(numeric_spans)))
                ]
                sub_cands = {k: norm_cands[k] for k in ordered}
                assign, m_cnt, med_err, max_err = _solve_spacing_component(
                    ordered, seq_pairs, sub_cands, scale, tol_mm
                )
                if m_cnt > 0:
                    g_key = (m_cnt, -round(med_err, 6), -round(max_err, 6))
                    if g_key > best_group_key:
                        best_group_key = g_key
                        best_group_med = med_err
                        res_g = {k: round(v[0], 3) for k, v in assign.items()}
                        # 补齐同组未受约束的其余标签
                        locked_coords = [v[0] for v in assign.values()]
                        lo, hi = min(locked_coords), max(locked_coords)
                        for k in ordered:
                            if k not in res_g:
                                best_c = min(
                                    norm_cands[k],
                                    key=lambda item: (
                                        0.0 if lo <= item[0] <= hi else min(abs(item[0] - lo), abs(item[0] - hi)),
                                        -item[1],
                                        -item[2],
                                    ),
                                )
                                res_g[k] = round(best_c[0], 3)
                        best_group_res = res_g
            if best_group_key[0] > 0:
                return best_group_res, best_group_key[0], best_group_med
            return _default_pick_candidates(norm_cands), 0, math.inf

        # 情况 B：带轴号标签的题规轴距约束
        rel_pairs = [(fa, ta, d) for fa, ta, d in labeled_pairs if fa in norm_cands and ta in norm_cands]
        selected: dict[str, tuple[float, int, int]] = {}
        total_matched = 0
        all_med_errs: list[float] = []

        if rel_pairs:
            # 按约束连通分量分别求解，互不干扰（例如同时含 X 轴与 Y 轴约束）
            adj_nodes: dict[str, set[str]] = defaultdict(set)
            for fa, ta, _ in rel_pairs:
                adj_nodes[fa].add(ta)
                adj_nodes[ta].add(fa)
            visited: set[str] = set()
            for node in sorted(adj_nodes, key=_natural_axis_sort_key):
                if node in visited:
                    continue
                comp: list[str] = []
                stack = [node]
                visited.add(node)
                while stack:
                    cur = stack.pop()
                    comp.append(cur)
                    for nb in sorted(adj_nodes[cur], key=_natural_axis_sort_key):
                        if nb not in visited:
                            visited.add(nb)
                            stack.append(nb)
                comp.sort(key=_natural_axis_sort_key)
                assign, m_cnt, med_err, _ = _solve_spacing_component(comp, rel_pairs, norm_cands, scale, tol_mm)
                if m_cnt > 0:
                    selected.update(assign)
                    total_matched += m_cnt
                    all_med_errs.append(med_err)

        # 为未被显式约束的多候选标签按与已锁定主轴网的空间邻近性择优：
        # 先沿同前缀的单候选轴线（步长 <= 25 m）向外扩展出整栋楼的主轴网包络 [lo, hi]，
        # 避免仅靠 1-2 两轴的窄区间误杀大跨度建筑远端轴线（如 50 m 宽建筑的 6 轴）。
        locked_coords = [v[0] for v in selected.values()]
        lo = min(locked_coords) if locked_coords else None
        hi = max(locked_coords) if locked_coords else None
        max_bay_step = 25000.0 / scale if scale > 0 else 25000.0
        if lo is not None and hi is not None:
            locked_prefixes = {_split_axis_prefix(k)[0] for k in selected}
            single_coords = sorted(
                cands[0][0]
                for lbl, cands in norm_cands.items()
                if lbl not in selected
                and len(cands) == 1
                and _split_axis_prefix(lbl)[0] in locked_prefixes
            )
            changed = True
            while changed and single_coords:
                changed = False
                rem: list[float] = []
                for sc in single_coords:
                    if (lo - max_bay_step) <= sc <= (hi + max_bay_step):
                        lo = min(lo, sc)
                        hi = max(hi, sc)
                        changed = True
                    else:
                        rem.append(sc)
                single_coords = rem
        gap_thresh = 25000.0 / scale if scale > 0 else 25000.0

        resolved: dict[str, float] = {k: round(v[0], 3) for k, v in selected.items()}
        for lbl, cands in norm_cands.items():
            if lbl in resolved:
                continue
            if len(cands) == 1 or lo is None or hi is None:
                best = cands[0]
                for item in cands[1:]:
                    if (item[1], item[2]) > (best[1], best[2]):
                        best = item
                resolved[lbl] = round(best[0], 3)
            else:
                dists = [0.0 if lo <= c[0] <= hi else min(abs(c[0] - lo), abs(c[0] - hi)) for c in cands]
                d_min, d_max = min(dists), max(dists)
                if (d_max - d_min) > gap_thresh:
                    # 存在明显空间分离（真实轴网 vs 远端图例），仅在近端簇中按票数择优
                    near_cands = [c for c, d in zip(cands, dists) if (d - d_min) <= gap_thresh]
                    best = max(near_cands, key=lambda item: (item[1], item[2]))
                else:
                    best = cands[0]
                    for item in cands[1:]:
                        if (item[1], item[2]) > (best[1], best[2]):
                            best = item
                resolved[lbl] = round(best[0], 3)

        # 分区前缀组去诱饵：若存在多个前缀组，且某组精确命中题规轴距而另一组核心轴号冲突且未命中，则剔除诱饵组
        prefix_groups: dict[str, list[str]] = defaultdict(list)
        for lbl in resolved:
            prefix_groups[_split_axis_prefix(lbl)[0]].append(lbl)

        if len(prefix_groups) >= 2 and total_matched > 0:
            group_exact_hits: dict[str, int] = {}
            group_cores: dict[str, set[str]] = {}
            for pg, lbls in prefix_groups.items():
                lbl_set = set(lbls)
                hits = 0
                for fa, ta, d_mm in rel_pairs:
                    if fa in lbl_set and ta in lbl_set:
                        if abs(abs(resolved[ta] - resolved[fa]) * scale - d_mm) <= tol_mm:
                            hits += 1
                group_exact_hits[pg] = hits
                group_cores[pg] = {_split_axis_prefix(lbl)[1] for lbl in lbls}

            matched_groups = [pg for pg, h in group_exact_hits.items() if h > 0]
            if matched_groups:
                matched_cores = set().union(*(group_cores[pg] for pg in matched_groups))
                # 也检查无匹配组的核心轴号是否违背 spec 轴距
                spec_core_pairs = [
                    (_split_axis_prefix(fa)[1], _split_axis_prefix(ta)[1], d_mm)
                    for fa, ta, d_mm in labeled_pairs
                ]
                drop_labels: set[str] = set()
                for pg, lbls in prefix_groups.items():
                    if group_exact_hits[pg] > 0:
                        continue
                    overlaps_core = bool(group_cores[pg] & matched_cores)
                    core_to_coord = {_split_axis_prefix(lbl)[1]: resolved[lbl] for lbl in lbls}
                    core_checked = 0
                    core_ok = 0
                    for cfa, cta, d_mm in spec_core_pairs:
                        if cfa in core_to_coord and cta in core_to_coord:
                            core_checked += 1
                            if abs(abs(core_to_coord[cta] - core_to_coord[cfa]) * scale - d_mm) <= tol_mm:
                                core_ok += 1
                    violates_core_spec = core_checked > 0 and core_ok == 0
                    if overlaps_core or violates_core_spec:
                        drop_labels.update(lbls)
                if drop_labels:
                    resolved = {k: v for k, v in resolved.items() if k not in drop_labels}

        med_overall = float(np.median(all_med_errs)) if all_med_errs else math.inf
        return resolved, total_matched, med_overall

    best_out: dict[str, float] = {}
    best_rank: tuple[int, float, int] = (-1, -math.inf, -1)
    for idx_s, sc in enumerate(candidate_scales):
        res_s, matched_s, med_s = _run_for_scale(sc)
        # 平票时优先原始 scale_mm_per_unit（idx_s == 0）
        rank = (matched_s, -round(med_s, 6) if math.isfinite(med_s) else -math.inf, -idx_s)
        if rank > best_rank:
            best_rank = rank
            best_out = res_s
    return best_out


def _extract_axes_and_raw_grid_in_view(
    doc,
    bbox_mm: list[float],
) -> tuple[
    dict[str, list[tuple[float, int, int]]],
    dict[str, list[tuple[float, int, int]]],
    list[float],
    list[float],
]:
    """
    在视图边界内提取：
    - 竖向/横向轴号的全部候选坐标列表 `{label: [(coord_mm, vote_cnt, seg_cnt), ...]}`；
    - 未过滤的原始长轴线聚类坐标 `v_coords` / `h_coords`（供单向缺轴无标签轴线锚定复用）。
    """
    x0, y0, x1, y1 = bbox_mm
    v_xs: list[float] = []
    h_ys: list[float] = []
    attrib_bubbles: list[tuple[str, float, float]] = []
    circles: list[tuple[float, float, float]] = []
    texts: list[tuple[str, list[tuple[float, float]]]] = []
    # 轴号块几何判据不再按调用建表：判定结果只取决于 (doc, block_name)，与视图无关，
    # 交给 dxf_utils 的文档级缓存跨视图复用（一张图 9~15 个视图不再重扫同一块定义）。
    _axis_block_cache = None

    for ent in iter_grid_entities(doc):
        et = ent.dxftype()
        ly = ent.dxf.layer
        if et == "LINE" and is_grid_line_layer(ly):
            s, t = ent.dxf.start, ent.dxf.end
            mx, my = (s.x + t.x) * 0.5, (s.y + t.y) * 0.5
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            dx, dy = abs(t.x - s.x), abs(t.y - s.y)
            if dx < 10.0 and dy >= 4000.0:
                v_xs.append(mx)
            elif dy < 10.0 and dx >= 4000.0:
                h_ys.append(my)
        elif et == "LWPOLYLINE" and is_grid_line_layer(ly):
            pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
            segs = list(zip(pts, pts[1:]))
            if ent.closed and len(pts) >= 3:
                segs.append((pts[-1], pts[0]))
            for (ax, ay), (bx, by) in segs:
                mx, my = (ax + bx) * 0.5, (ay + by) * 0.5
                if not (x0 <= mx <= x1 and y0 <= my <= y1):
                    continue
                dx, dy = abs(bx - ax), abs(by - ay)
                if dx < 10.0 and dy >= 4000.0:
                    v_xs.append(mx)
                elif dy < 10.0 and dx >= 4000.0:
                    h_ys.append(my)
        elif et == "INSERT":
            if not ent.attribs:
                continue
            pt = ent.dxf.insert
            if not (x0 <= pt.x <= x1 and y0 <= pt.y <= y1):
                continue
            blk_name = ent.dxf.get("name", "")
            # 原判据只认块名关键词（GRID/AXIS/轴/AXNO/轴号）。初赛实测轴号写在天正生成块内
            # （010 `GGH4FG`/`HT5`/`HHFFD`、005 `$0$…`/`ST_SHEET_xx`），块名无关键词 → 属性轴号
            # 整块取不到。改为「轴号气泡图层 或 块内含轴号气泡几何」，即从命名判据换成结构判据；
            # 取到之后仍走原有 VALID_AXIS_LABEL_RE、圆圈配对与 P07 间距门禁，未放宽任何对齐约束。
            if (is_grid_bubble_layer(ly) or "GRID" in blk_name.upper() or "AXIS" in blk_name.upper()
                    or "轴" in blk_name or "AXNO" in blk_name.upper() or "轴号" in blk_name):
                for attrib in ent.attribs:
                    lbl = (attrib.dxf.text or "").strip()
                    if VALID_AXIS_LABEL_RE.match(lbl):
                        attrib_bubbles.append((lbl, float(pt.x), float(pt.y)))
        elif et == "CIRCLE" and is_grid_bubble_layer(ly):
            r = float(ent.dxf.radius)
            if 120.0 <= r <= 1500.0:
                c = ent.dxf.center
                if x0 <= c.x <= x1 and y0 <= c.y <= y1:
                    circles.append((float(c.x), float(c.y), r))
        elif et in ("TEXT", "MTEXT"):
            cand_pts = get_text_candidate_points(ent)
            if not cand_pts:
                continue
            if not any(x0 <= px <= x1 and y0 <= py <= y1 for px, py in cand_pts):
                continue
            txt = get_text_content(ent)
            if VALID_AXIS_LABEL_RE.match(txt):
                texts.append((txt, cand_pts))

    # 通道 B：圆圈 + 内部合法轴号文字配对（取任一候选锚点距离圆心 ≤ 1.6*r 的最近文字）
    circle_bubbles: list[tuple[str, float, float]] = []
    paired_text_idx: set[int] = set()
    for cx, cy, r in circles:
        limit = r * 1.6
        best_dist = limit + 1.0
        best_lbl: str | None = None
        best_idx = -1
        for i, (txt, cand_pts) in enumerate(texts):
            d = min(math.hypot(px - cx, py - cy) for px, py in cand_pts)
            if d <= limit and d < best_dist:
                best_dist = d
                best_lbl = txt
                best_idx = i
        if best_lbl is not None:
            circle_bubbles.append((best_lbl, cx, cy))
            paired_text_idx.add(best_idx)

    # 通道 C：纯文字轴号（轴号写在气泡位置、但圈缺失/半径在提取窗外的天正画法）。
    # 010 实测：F1 框内两条 "A" 文字位于同一 Y(-58387)、分居轴线两端——就是横轴 A 的
    # 两端轴号，因无圈配对，此前整个视图拿不到 A 轴 → 缺基准轴 → 六视图全 held。
    # 安全边界（与 mechga-align/core/axes.py 的"标签贴线"证据思路同型，不抄代码）：
    #   ① 伪气泡**不参与第一步 150mm 投票**（不干扰既有气泡-轴线绑定的票数与 counts 语义）；
    #   ② 只在第二步作为"补全证据"，与真气泡同走 _best_collinear_cluster
    #      （同标签、同固定坐标、跨度 ≥4000 才成轴），已有轴线的标签直接跳过；
    #   ③ 补出来的轴集仍要过 P07 轴距门禁——只放宽"从哪儿取输入"，红线一字未动。
    text_bubbles: list[tuple[str, float, float]] = []
    for i, (txt, cand_pts) in enumerate(texts):
        if i in paired_text_idx:
            continue
        mx = sum(px for px, _ in cand_pts) / len(cand_pts)
        my = sum(py for _, py in cand_pts) / len(cand_pts)
        text_bubbles.append((txt, mx, my))

    bubbles = attrib_bubbles + circle_bubbles
    v_clusters = _cluster_coords_with_counts(v_xs, tol_mm=50.0)
    h_clusters = _cluster_coords_with_counts(h_ys, tol_mm=50.0)
    v_coords = [c for c, _ in v_clusters]
    h_coords = [c for c, _ in h_clusters]
    v_counts = [n for _, n in v_clusters]
    h_counts = [n for _, n in h_clusters]

    # 第一步：将气泡按距离 ≤ 150 mm 投票绑定到已提取长轴线
    v_votes: dict[int, Counter] = defaultdict(Counter)
    h_votes: dict[int, Counter] = defaultdict(Counter)
    if v_coords or h_coords:
        for lbl, bx, by in bubbles:
            dv = min((abs(c - bx) for c in v_coords), default=math.inf)
            dh = min((abs(c - by) for c in h_coords), default=math.inf)
            if dv <= 150.0 and dv < dh:
                best_v = min(range(len(v_coords)), key=lambda i: abs(v_coords[i] - bx))
                v_votes[best_v][lbl] += 1
            elif dh <= 150.0 and dh < dv:
                best_h = min(range(len(h_coords)), key=lambda i: abs(h_coords[i] - by))
                h_votes[best_h][lbl] += 1

    # 保留同一轴号的全部候选坐标 (coord, vote_cnt, seg_cnt)，由轴跨序列门禁统一择优
    v_candidates: dict[str, list[tuple[float, int, int]]] = defaultdict(list)
    for idx, votes in v_votes.items():
        if votes:
            lbl, top_cnt = votes.most_common(1)[0]
            v_candidates[lbl].append((round(v_coords[idx], 3), int(top_cnt), int(v_counts[idx])))

    h_candidates: dict[str, list[tuple[float, int, int]]] = defaultdict(list)
    for idx, votes in h_votes.items():
        if votes:
            lbl, top_cnt = votes.most_common(1)[0]
            h_candidates[lbl].append((round(h_coords[idx], 3), int(top_cnt), int(h_counts[idx])))

    # 第二步：气泡对补全（解决 F2/M1/RF 等省略内部长轴线的楼层）。
    # 证据池 = 真气泡 + 通道 C 伪气泡；判据与门禁完全复用，见通道 C 注释③。
    pts_by_lbl: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for lbl, bx, by in bubbles + text_bubbles:
        pts_by_lbl[lbl].append((bx, by))

    for lbl, pts in pts_by_lbl.items():
        if lbl in v_candidates or lbl in h_candidates:
            continue
        vc = _best_collinear_cluster(pts, axis="v", align_tol_mm=25.0, min_span_mm=4000.0)
        hc = _best_collinear_cluster(pts, axis="h", align_tol_mm=25.0, min_span_mm=4000.0)
        if vc is not None and hc is None:
            v_candidates[lbl].append((round(vc, 3), len(pts), 0))
        elif hc is not None and vc is None:
            h_candidates[lbl].append((round(hc, 3), len(pts), 0))
        elif vc is not None and hc is not None:
            v_span = max(p[1] for p in pts) - min(p[1] for p in pts)
            h_span = max(p[0] for p in pts) - min(p[0] for p in pts)
            if v_span >= h_span:
                v_candidates[lbl].append((round(vc, 3), len(pts), 0))
            else:
                h_candidates[lbl].append((round(hc, 3), len(pts), 0))

    return dict(v_candidates), dict(h_candidates), v_coords, h_coords


def _is_bubble_anchored_skip_layer(layer_name: str) -> bool:
    dec = decode_layer_name(layer_name)
    u = dec.upper()
    if any(k in u for k in ("COL", "BEAM", "REIN", "DIM", "PILE", "HATCH", "WINDOW", "DOOR", "TK", "TITLE", "FRAME", "TEXT")):
        return True
    if any(k in dec for k in ("柱", "梁", "筋", "标注", "桩", "填充", "门", "窗", "图框", "说明", "目录")):
        return True
    return False


def _extract_bubble_anchored_axes_in_view(
    doc,
    bbox_mm: list[float],
    min_bubbles: int = 6,
    min_line_len_mm: float = 3000.0,
) -> tuple[
    dict[str, list[tuple[float, int, int]]],
    dict[str, list[tuple[float, int, int]]],
    list[float],
    list[float],
]:
    """
    通用气泡锚定轴网识别兜底（针对将轴线与轴号圆绘制在自定义数字图层上的图纸，零图层名硬编码）：
    1. 在 `bbox_mm` 内按 `(layer, round(r/10))` 聚类 `120..1500 mm` 的圆；
    2. 要求同组圆数量 >= `min_bubbles` 且 >=60%（至少 4 个）内部含有合法轴号文字；
    3. 以已验证轴号圆所在图层及与圆心对齐（<= 25 mm）的长正交线段（>= 3000 mm）重构候选轴表。
    """
    x0, y0, x1, y1 = bbox_mm
    msp = doc.modelspace()
    circle_groups: dict[tuple[str, int], list[tuple[float, float, float]]] = defaultdict(list)
    texts: list[tuple[str, list[tuple[float, float]]]] = []

    for ent in msp.query("CIRCLE"):
        ly = ent.dxf.layer
        r = float(ent.dxf.radius)
        if not (120.0 <= r <= 1500.0):
            continue
        c = ent.dxf.center
        if x0 <= c.x <= x1 and y0 <= c.y <= y1:
            dec = decode_layer_name(ly)
            u = dec.upper()
            # 气泡常与轴号文字同层（如 层702），仅排除明确的构件/标注/桩/门窗/图框层
            if any(k in u for k in ("COL", "BEAM", "REIN", "DIM", "PILE", "HATCH", "WINDOW", "DOOR", "TK", "TITLE", "FRAME")):
                continue
            if any(k in dec for k in ("柱", "梁", "筋", "标注", "桩", "填充", "门", "窗", "图框", "说明", "目录")):
                continue
            circle_groups[(ly, int(round(r / 10.0)))].append((float(c.x), float(c.y), r))

    if not circle_groups:
        return {}, {}, [], []

    for ent in msp.query("TEXT MTEXT"):
        cand_pts = get_text_candidate_points(ent)
        if not cand_pts or not any(x0 <= px <= x1 and y0 <= py <= y1 for px, py in cand_pts):
            continue
        txt = get_text_content(ent)
        if VALID_AXIS_LABEL_RE.match(txt):
            texts.append((txt, cand_pts))
    if not texts:
        return {}, {}, [], []

    valid_bubbles: list[tuple[str, float, float]] = []
    valid_layers: set[str] = set()
    for (ly, _rk), clist in circle_groups.items():
        if len(clist) < min_bubbles:
            continue
        matched_in_grp: list[tuple[str, float, float]] = []
        for cx, cy, r in clist:
            limit = r * 1.6
            best_dist = limit + 1.0
            best_lbl: str | None = None
            for txt, cand_pts in texts:
                d = min(math.hypot(px - cx, py - cy) for px, py in cand_pts)
                if d <= limit and d < best_dist:
                    best_dist = d
                    best_lbl = txt
            if best_lbl is not None:
                matched_in_grp.append((best_lbl, cx, cy))
        if len(matched_in_grp) >= max(4, int(0.6 * len(clist))):
            valid_bubbles.extend(matched_in_grp)
            valid_layers.add(ly)

    if len(valid_bubbles) < 4:
        return {}, {}, [], []

    bx_vals = [bx for _, bx, _ in valid_bubbles]
    by_vals = [by for _, _, by in valid_bubbles]
    v_xs: list[float] = []
    h_ys: list[float] = []

    for ent in msp.query("LINE"):
        ly = ent.dxf.layer
        s, t = ent.dxf.start, ent.dxf.end
        mx, my = (float(s.x) + float(t.x)) * 0.5, (float(s.y) + float(t.y)) * 0.5
        if not (x0 <= mx <= x1 and y0 <= my <= y1):
            continue
        dx, dy = abs(float(t.x) - float(s.x)), abs(float(t.y) - float(s.y))
        if max(dx, dy) < min_line_len_mm:
            continue
        if ly not in valid_layers and _is_bubble_anchored_skip_layer(ly):
            continue
        if dx < 10.0 and dy >= min_line_len_mm:
            if ly in valid_layers or any(abs(mx - bx) <= 25.0 for bx in bx_vals):
                v_xs.append(mx)
        elif dy < 10.0 and dx >= min_line_len_mm:
            if ly in valid_layers or any(abs(my - by) <= 25.0 for by in by_vals):
                h_ys.append(my)

    v_clusters = _cluster_coords_with_counts(v_xs, tol_mm=50.0)
    h_clusters = _cluster_coords_with_counts(h_ys, tol_mm=50.0)
    v_coords = [c for c, _ in v_clusters]
    h_coords = [c for c, _ in h_clusters]
    v_counts = [n for _, n in v_clusters]
    h_counts = [n for _, n in h_clusters]

    v_votes: dict[int, Counter] = defaultdict(Counter)
    h_votes: dict[int, Counter] = defaultdict(Counter)
    for lbl, bx, by in valid_bubbles:
        dv = min((abs(c - bx) for c in v_coords), default=math.inf)
        dh = min((abs(c - by) for c in h_coords), default=math.inf)
        if dv <= 150.0 and dv < dh:
            best_v = min(range(len(v_coords)), key=lambda i: abs(v_coords[i] - bx))
            v_votes[best_v][lbl] += 1
        elif dh <= 150.0 and dh < dv:
            best_h = min(range(len(h_coords)), key=lambda i: abs(h_coords[i] - by))
            h_votes[best_h][lbl] += 1

    v_candidates: dict[str, list[tuple[float, int, int]]] = defaultdict(list)
    for idx, votes in v_votes.items():
        if votes:
            lbl, top_cnt = votes.most_common(1)[0]
            v_candidates[lbl].append((round(v_coords[idx], 3), int(top_cnt), int(v_counts[idx])))
    h_candidates: dict[str, list[tuple[float, int, int]]] = defaultdict(list)
    for idx, votes in h_votes.items():
        if votes:
            lbl, top_cnt = votes.most_common(1)[0]
            h_candidates[lbl].append((round(h_coords[idx], 3), int(top_cnt), int(h_counts[idx])))

    pts_by_lbl: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for lbl, bx, by in valid_bubbles:
        pts_by_lbl[lbl].append((bx, by))
    for lbl, pts in pts_by_lbl.items():
        if lbl in v_candidates or lbl in h_candidates:
            continue
        vc = _best_collinear_cluster(pts, axis="v", align_tol_mm=25.0, min_span_mm=4000.0)
        hc = _best_collinear_cluster(pts, axis="h", align_tol_mm=25.0, min_span_mm=4000.0)
        if vc is not None and hc is None:
            v_candidates[lbl].append((round(vc, 3), len(pts), 0))
        elif hc is not None and vc is None:
            h_candidates[lbl].append((round(hc, 3), len(pts), 0))
        elif vc is not None and hc is not None:
            v_span = max(p[1] for p in pts) - min(p[1] for p in pts)
            h_span = max(p[0] for p in pts) - min(p[0] for p in pts)
            if v_span >= h_span:
                v_candidates[lbl].append((round(vc, 3), len(pts), 0))
            else:
                h_candidates[lbl].append((round(hc, 3), len(pts), 0))

    return dict(v_candidates), dict(h_candidates), v_coords, h_coords


def _extract_axes_in_view(doc, bbox_mm: list[float]) -> tuple[dict[str, float], dict[str, float]]:
    """
    在视图边界内提取竖向与横向主轴线字典 {label: dxf_coord_mm}。
    支持：轴线展开、属性块轴号、CIRCLE+TEXT 双通道轴号、气泡对补全缺失长轴线。
    """
    v_cands, h_cands, _, _ = _extract_axes_and_raw_grid_in_view(doc, bbox_mm)
    return _default_pick_candidates(v_cands), _default_pick_candidates(h_cands)


def _is_column_anchor_layer(layer_name: str) -> bool:
    """判定用于跨层柱心 1D-RANSAC 锚定的柱/结构核图层。"""
    u = layer_name.upper()
    if any(skip in u for skip in ("TEXT", "DIM", "REIN", "HOOP", "MAINBAR", "FOCUS", "LOCAL", "PATT")):
        return False
    if any(skip_cn in layer_name for skip_cn in ("标注", "箍筋", "纵筋", "文字", "表", "说明")):
        return False
    if "柱涂实" in layer_name:
        return True
    if u in ("S_CL", "S-CL", "CL", "COLUMN", "COLS") or u.endswith(("_CL", "-CL")):
        return True
    return any(k in u for k in ("COL", "ZHU")) or ("柱" in layer_name)


def _polygon_centroid_and_bbox(pts: list[tuple[float, float]]) -> tuple[float, float] | None:
    """校验闭合多边形尺寸（180..1800 mm，宽高比 <= 3.5，填充率 >= 0.45）并返回质心。"""
    if len(pts) < 3:
        return None
    if len(pts) >= 4 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 1e-3:
        ring = pts[:-1]
    else:
        ring = pts
    if len(ring) < 3:
        return None
    xs = [p[0] for p in ring]
    ys = [p[1] for p in ring]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    w, h = max_x - min_x, max_y - min_y
    short_s, long_s = min(w, h), max(w, h)
    if short_s < 180.0 or long_s > 1800.0:
        return None
    if short_s <= 0.0 or (long_s / short_s) > 3.5:
        return None

    area2 = 0.0
    cx6 = 0.0
    cy6 = 0.0
    n = len(ring)
    for i in range(n):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        area2 += cross
        cx6 += (x0 + x1) * cross
        cy6 += (y0 + y1) * cross
    area = abs(area2) * 0.5
    bbox_area = w * h
    if bbox_area <= 0.0 or (area / bbox_area) < 0.45:
        return None
    if abs(area2) > 1e-6:
        cx = cx6 / (3.0 * area2)
        cy = cy6 / (3.0 * area2)
    else:
        cx = (min_x + max_x) * 0.5
        cy = (min_y + max_y) * 0.5
    return (round(cx, 3), round(cy, 3))


def _extract_all_doc_column_centroids(doc) -> list[tuple[float, float]]:
    """带文档级缓存提取全部柱图层闭合轮廓质心（支持 LWPOLYLINE / HATCH / SOLID / 柱块）。"""
    if doc is None:
        return []
    msp_len = len(doc.modelspace())
    cache_attr = "_cad2bim_column_centroid_cache"
    cached = getattr(doc, cache_attr, None)
    if cached is not None and cached[0] == msp_len:
        return cached[1]

    raw_pts: list[tuple[float, float]] = []
    for ent in iter_filtered_entities(doc, _is_column_anchor_layer, max_depth=2, min_hits=1):
        et = ent.dxftype()
        if et == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
            is_closed = bool(ent.closed) or (
                len(pts) >= 4 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 1.0
            )
            if not is_closed:
                continue
            c = _polygon_centroid_and_bbox(pts)
            if c is not None:
                raw_pts.append(c)
        elif et in ("SOLID", "3DFACE"):
            try:
                pts = [(float(v.x), float(v.y)) for v in ent.wcs_vertices()]
            except Exception:
                continue
            c = _polygon_centroid_and_bbox(pts)
            if c is not None:
                raw_pts.append(c)
        elif et == "HATCH":
            try:
                paths = list(ent.paths)
            except Exception:
                continue
            for path in paths:
                pts: list[tuple[float, float]] = []
                if hasattr(path, "vertices"):
                    pts = [(float(v[0]), float(v[1])) for v in path.vertices]
                elif hasattr(path, "edges"):
                    for edge in path.edges:
                        if hasattr(edge, "start"):
                            pts.append((float(edge.start[0]), float(edge.start[1])))
                c = _polygon_centroid_and_bbox(pts)
                if c is not None:
                    raw_pts.append(c)

    # 合并同柱（轮廓 + 填充重合，距离 <= 80 mm）
    clusters: list[list[tuple[float, float]]] = []
    for px, py in raw_pts:
        placed = False
        for cl in clusters:
            mx = sum(p[0] for p in cl) / len(cl)
            my = sum(p[1] for p in cl) / len(cl)
            if math.hypot(px - mx, py - my) <= 80.0:
                cl.append((px, py))
                placed = True
                break
        if not placed:
            clusters.append([(px, py)])

    dedup = [
        (round(sum(p[0] for p in cl) / len(cl), 3), round(sum(p[1] for p in cl) / len(cl), 3))
        for cl in clusters
    ]
    try:
        setattr(doc, cache_attr, (msp_len, dedup))
    except Exception:
        pass
    return dedup


def _extract_column_centroids_in_view(doc, bbox_mm: list[float]) -> list[tuple[float, float]]:
    """提取落在视图边界内的柱截面质心列表（DXF 局部毫米坐标）。"""
    x0, y0, x1, y1 = bbox_mm
    return [
        (cx, cy)
        for cx, cy in _extract_all_doc_column_centroids(doc)
        if x0 <= cx <= x1 and y0 <= cy <= y1
    ]


def extract_footing_or_column_centroids_in_view(
    doc,
    bbox_mm: list[float],
) -> list[tuple[float, float]]:
    """
    提取无轴号基础图或局部出屋面子图内可用于纯平移投票对齐的柱心/独立基础中心点（DXF 局部毫米坐标）。
    优先复用柱截面质心；不足 4 个时补充闭合（含首尾重合 5 点多段线）的独立基础/承台矩形质心。
    """
    pts = _extract_column_centroids_in_view(doc, bbox_mm)
    if len(pts) >= 4 or doc is None:
        return pts
    x0, y0, x1, y1 = bbox_mm
    extra: list[tuple[float, float]] = list(pts)
    for ent in doc.modelspace().query("LWPOLYLINE"):
        if _is_bubble_anchored_skip_layer(ent.dxf.layer):
            continue
        raw = [(float(p[0]), float(p[1])) for p in ent.get_points()]
        is_closed = bool(ent.closed) or (
            len(raw) >= 4 and math.hypot(raw[0][0] - raw[-1][0], raw[0][1] - raw[-1][1]) <= 10.0
        )
        if not is_closed:
            continue
        ring = raw[:-1] if (len(raw) >= 4 and math.hypot(raw[0][0] - raw[-1][0], raw[0][1] - raw[-1][1]) <= 10.0) else raw
        if len(ring) < 4:
            continue
        xs = [p[0] for p in ring]
        ys = [p[1] for p in ring]
        minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
        cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
        if not (x0 <= cx <= x1 and y0 <= cy <= y1):
            continue
        w, h = maxx - minx, maxy - miny
        if min(w, h) < 400.0 or max(w, h) > 15000.0:
            continue
        area2 = 0.0
        for i in range(len(ring)):
            ax, ay = ring[i]
            bx, by = ring[(i + 1) % len(ring)]
            area2 += ax * by - bx * ay
        area = abs(area2) * 0.5
        if w * h <= 0.0 or (area / (w * h)) < 0.70:
            continue
        if not any(math.hypot(cx - ox, cy - oy) <= 80.0 for ox, oy in extra):
            extra.append((round(cx, 3), round(cy, 3)))
    return extra


def align_by_point_centroids_translation(
    view: dict,
    local_pts: list[tuple[float, float]],
    ref_pts_global: list[tuple[float, float]],
    *,
    tol_mm: float = 15.0,
    min_inliers: int = 4,
    min_inlier_ratio: float = 0.0,
    reference_frame: dict | None = None,
    alignment_mode: str = "point_centroid_translation",
) -> dict | None:
    """
    无轴号平面图（如局部基础图/出屋面详图）的纯刚体平移投票对齐（s=1, R=I, det_r=1.0）：
    - 仅允许二维平移 `(tx, ty)`，严禁旋转、缩放与镜像反射；
    - 要求 1-to-1 唯一配对数 >= `min_inliers` 且最大残差 <= `tol_mm`；
    - 含次优平移簇歧义拒收（若距最优平移 > 100 mm 的独立簇票数持平，则判为随机噪声/对称歧义并返回 None）。
    """
    if len(local_pts) < min_inliers or len(ref_pts_global) < min_inliers:
        return None
    l_arr = [(float(p[0]), float(p[1])) for p in local_pts]
    r_arr = [(float(p[0]), float(p[1])) for p in ref_pts_global]

    bin_mm = max(float(tol_mm), 5.0)
    buckets: Counter = Counter()
    bucket_seed: dict[tuple[int, int], tuple[float, float]] = {}
    for lx, ly in l_arr:
        for gx, gy in r_arr:
            dx, dy = gx - lx, gy - ly
            bk = (int(math.floor(dx / bin_mm)), int(math.floor(dy / bin_mm)))
            buckets[bk] += 1
            bucket_seed.setdefault(bk, (dx, dy))

    scored_buckets: list[tuple[int, tuple[int, int]]] = []
    for bk in buckets:
        nbr_sum = sum(
            buckets.get((bk[0] + ox, bk[1] + oy), 0)
            for ox in (-1, 0, 1)
            for oy in (-1, 0, 1)
        )
        if nbr_sum >= min_inliers:
            scored_buckets.append((nbr_sum, bk))
    if not scored_buckets:
        return None
    scored_buckets.sort(key=lambda it: -it[0])

    def _match_shift(tx: float, ty: float) -> list[tuple[float, int, int, float, float]]:
        edges: list[tuple[float, int, int, float, float]] = []
        for i, (lx, ly) in enumerate(l_arr):
            px, py = lx + tx, ly + ty
            for j, (gx, gy) in enumerate(r_arr):
                err = math.hypot(px - gx, py - gy)
                if err <= tol_mm:
                    edges.append((err, i, j, gx - lx, gy - ly))
        edges.sort(key=lambda e: (e[0], e[1], e[2]))
        used_i: set[int] = set()
        used_j: set[int] = set()
        matched: list[tuple[float, int, int, float, float]] = []
        for e in edges:
            if e[1] in used_i or e[2] in used_j:
                continue
            used_i.add(e[1])
            used_j.add(e[2])
            matched.append(e)
        return matched

    tested_centers: list[tuple[float, float]] = []
    distinct_peaks: list[tuple[int, float, float, float, float]] = []  # (count, -max_err, -med_err, tx, ty)
    for _, bk in scored_buckets[:48]:
        sx, sy = bucket_seed[bk]
        if any(math.hypot(sx - cx, sy - cy) <= max(2.0 * tol_mm, 40.0) for cx, cy in tested_centers):
            continue
        tested_centers.append((sx, sy))
        init_m = _match_shift(sx, sy)
        if len(init_m) < min_inliers:
            continue
        tx = float(np.median([e[3] for e in init_m]))
        ty = float(np.median([e[4] for e in init_m]))
        final_m = _match_shift(tx, ty)
        if len(final_m) < min_inliers:
            continue
        tx = float(np.median([e[3] for e in final_m]))
        ty = float(np.median([e[4] for e in final_m]))
        errs = [math.hypot(l_arr[e[1]][0] + tx - r_arr[e[2]][0], l_arr[e[1]][1] + ty - r_arr[e[2]][1]) for e in final_m]
        max_err = max(errs)
        if max_err > tol_mm:
            continue
        med_err = float(np.median(errs))
        if not any(math.hypot(tx - p[3], ty - p[4]) <= 100.0 for p in distinct_peaks):
            distinct_peaks.append((len(final_m), -max_err, -med_err, tx, ty))
        else:
            for idx_p, p in enumerate(distinct_peaks):
                if math.hypot(tx - p[3], ty - p[4]) <= 100.0 and (len(final_m), -max_err, -med_err) > p[:3]:
                    distinct_peaks[idx_p] = (len(final_m), -max_err, -med_err, tx, ty)

    if not distinct_peaks:
        return None
    distinct_peaks.sort(reverse=True)
    best_cnt, neg_max_err, neg_med_err, best_tx, best_ty = distinct_peaks[0]
    if min_inlier_ratio > 0.0:
        denom = max(1, min(len(l_arr), len(r_arr)))
        if (best_cnt / denom) < min_inlier_ratio:
            return None
    if len(distinct_peaks) >= 2:
        second_cnt = distinct_peaks[1][0]
        if second_cnt >= best_cnt or (best_cnt <= 5 and second_cnt >= best_cnt - 1):
            return None

    m_list = [[1.0, 0.0, best_tx], [0.0, 1.0, best_ty], [0.0, 0.0, 1.0]]
    max_err_mm = -neg_max_err
    med_err_mm = -neg_med_err
    result = {
        "view_id": view["view_id"],
        "storey_name": view["storey_name"],
        "discipline": view.get("discipline", "struct"),
        "alignment_mode": alignment_mode,
        "det_r": 1.0,
        "shared_axis_max_err_mm": round(max_err_mm, 3),
        "matched_centroid_count": int(best_cnt),
        "centroid_med_err_mm": round(med_err_mm, 3),
        "v_axes_dxf_mm": {},
        "h_axes_dxf_mm": {},
        "origin_dxf_mm": [round(-best_tx, 4), round(-best_ty, 4)],
        "transform_2d": m_list,
        "rotation_rad": 0.0,
        "is_mirrored": False,
        "spacing_checks": [],
    }
    qc = verify_frame_alignment_p07(result, reference_frame=reference_frame, max_residual_mm=tol_mm)
    result["p07_qc"] = qc
    if not qc["passed"]:
        return None
    return result


def _transform_column_centroids(
    local_pts: list[tuple[float, float]],
    matrix_3x3: list[list[float]],
) -> list[list[float]]:
    """将视图内柱心列表转换至全局毫米坐标。"""
    out: list[list[float]] = []
    for pt in local_pts:
        gx, gy = apply_transform_2d(pt, matrix_3x3)
        out.append([round(gx, 2), round(gy, 2)])
    return out


def _check_spacings(all_axes_coords: dict[str, tuple[str, float]], spec: dict) -> list[dict]:
    spacing_checks = []
    for sp in spec.get("axis_spacings_mm", []):
        fa, ta_lbl, expected = sp["from_axis"], sp["to_axis"], sp["distance_mm"]
        if fa in all_axes_coords and ta_lbl in all_axes_coords and all_axes_coords[fa][0] == all_axes_coords[ta_lbl][0]:
            measured = abs(all_axes_coords[ta_lbl][1] - all_axes_coords[fa][1])
            err = measured - expected
            spacing_checks.append({
                "pair": f"{fa}-{ta_lbl}",
                "expected_mm": round(expected, 2),
                "measured_mm": round(measured, 2),
                "error_mm": round(err, 2),
                "ok_10mm": abs(err) <= 10.0,
            })
    return spacing_checks


def _build_global_axis_tables(
    v_axes: dict[str, float],
    h_axes: dict[str, float],
    origin_dxf_mm: list[float],
    matrix_3x3: list[list[float]],
) -> tuple[dict[str, float], dict[str, float]]:
    """根据已求出的 2D 变换矩阵，计算本层各轴线在全局毫米坐标系下的 X/Y 位置表。"""
    ox, oy = origin_dxf_mm
    gx_axes: dict[str, float] = {}
    gy_axes: dict[str, float] = {}

    r00, r01 = matrix_3x3[0][0], matrix_3x3[0][1]
    for lbl, vx in v_axes.items():
        gx, gy = apply_transform_2d((vx, oy), matrix_3x3)
        if abs(r00) > 0.5:
            gx_axes[lbl] = round(gx, 3)
        else:
            gy_axes[lbl] = round(gy, 3)

    for lbl, hy in h_axes.items():
        gx, gy = apply_transform_2d((ox, hy), matrix_3x3)
        if abs(r01) > 0.5:
            gx_axes[lbl] = round(gx, 3)
        else:
            gy_axes[lbl] = round(gy, 3)

    return gx_axes, gy_axes


def _spacing_all_ok_10mm(spacing_checks: list[dict]) -> bool:
    """所有非附轴参考轴距均在 10 mm 容差内时返回 True。"""
    for sc in spacing_checks:
        pair = str(sc.get("pair", ""))
        if _is_secondary_axis_pair(pair):
            continue
        if not sc.get("ok_10mm", True):
            return False
    return True


def _build_effective_spacings(spec: dict, reference_frame: dict | None) -> list[dict]:
    """合并题规轴距与参考帧相邻全局轴距（仅补充题规未覆盖的轴对），供轴跨序列去诱饵使用。"""
    eff = [dict(sp) for sp in (spec.get("axis_spacings_mm") or []) if isinstance(sp, dict)]
    if not reference_frame:
        return eff
    seen_pairs = {
        tuple(sorted((str(sp.get("from_axis", "")), str(sp.get("to_axis", "")))))
        for sp in eff
    }
    for key in ("global_x_axes_mm", "global_y_axes_mm"):
        amap = reference_frame.get(key) or {}
        primary_items = [(str(k), float(v)) for k, v in amap.items() if "/" not in str(k)]
        if len(primary_items) < 2:
            continue
        ordered = sorted(primary_items, key=lambda kv: kv[1])
        for (la, va), (lb, vb) in zip(ordered, ordered[1:]):
            dist = abs(vb - va)
            if dist < 200.0:
                continue
            pkey = tuple(sorted((la, lb)))
            if pkey not in seen_pairs:
                seen_pairs.add(pkey)
                eff.append({"from_axis": la, "to_axis": lb, "distance_mm": round(dist, 3)})
    return eff


def _vote_unlabeled_ortho_lines(
    raw_ortho_coords: list[float],
    ref_ortho_map: dict[str, float],
    sign_ortho: float,
    spec_spacings_mm: list[dict] | None = None,
    tol_mm: float = ALIGNMENT_MAX_RESIDUAL_MM,
) -> dict | None:
    """
    Stage A：用无标签正交长轴线坐标做 1D 平移投票（1-to-1 贪心匹配，中位数精化）。
    返回最优共识簇 `{t_ortho, inlier_count, max_err_mm, med_err_mm, matched_map, spacing_checks}` 或 None。
    """
    if len(raw_ortho_coords) < 3 or len(ref_ortho_map) < 3:
        return None
    ref_items = sorted(((str(k), float(v)) for k, v in ref_ortho_map.items()), key=lambda kv: kv[1])
    raw_sorted = sorted(float(c) for c in raw_ortho_coords)

    def _match_at(t_val: float) -> list[tuple[float, str, int]]:
        cand_edges: list[tuple[float, str, int]] = []
        for r_lbl, r_g in ref_items:
            for idx_r, raw_c in enumerate(raw_sorted):
                err = abs(sign_ortho * raw_c + t_val - r_g)
                if err <= tol_mm:
                    cand_edges.append((err, r_lbl, idx_r))
        cand_edges.sort(key=lambda x: (x[0], x[1], x[2]))
        used_ref: set[str] = set()
        used_raw: set[int] = set()
        matched: list[tuple[float, str, int]] = []
        for err, r_lbl, idx_r in cand_edges:
            if r_lbl in used_ref or idx_r in used_raw:
                continue
            used_ref.add(r_lbl)
            used_raw.add(idx_r)
            matched.append((err, r_lbl, idx_r))
        return matched

    t_cands_set: set[float] = set()
    t_cands: list[float] = []
    for _, r_g in ref_items:
        for raw_c in raw_sorted:
            tc = r_g - sign_ortho * raw_c
            bucket = round(tc, 2)
            if bucket not in t_cands_set:
                t_cands_set.add(bucket)
                t_cands.append(tc)

    best_res: dict | None = None
    best_rank: tuple[int, float, float] = (-1, -math.inf, -math.inf)

    for tc in t_cands:
        init_m = _match_at(tc)
        if len(init_m) < 3:
            continue
        t_ref = float(np.median([ref_ortho_map[r_lbl] - sign_ortho * raw_sorted[idx_r] for _, r_lbl, idx_r in init_m]))
        final_m = _match_at(t_ref)
        if len(final_m) < 3:
            continue
        errs = [abs(sign_ortho * raw_sorted[idx_r] + t_ref - ref_ortho_map[r_lbl]) for _, r_lbl, idx_r in final_m]
        max_err = max(errs)
        if max_err > tol_mm:
            continue
        med_err = float(np.median(errs))
        matched_map = {r_lbl: round(raw_sorted[idx_r], 3) for _, r_lbl, idx_r in final_m}

        # 校核题规中涉及正交方向的参考轴距（非附轴对必须 <= tol_mm）
        sp_checks: list[dict] = []
        spacing_ok = True
        for sp in (spec_spacings_mm or []):
            if not isinstance(sp, dict):
                continue
            fa, ta_lbl = str(sp.get("from_axis", "")), str(sp.get("to_axis", ""))
            if fa in matched_map and ta_lbl in matched_map:
                expected = float(sp["distance_mm"])
                measured = abs(matched_map[ta_lbl] - matched_map[fa])
                err_sp = measured - expected
                ok_sp = abs(err_sp) <= tol_mm
                sp_checks.append({
                    "pair": f"{fa}-{ta_lbl}",
                    "expected_mm": round(expected, 2),
                    "measured_mm": round(measured, 2),
                    "error_mm": round(err_sp, 2),
                    "ok_10mm": ok_sp,
                })
                if not ok_sp and not _is_secondary_axis_pair(f"{fa}-{ta_lbl}"):
                    spacing_ok = False
        if not spacing_ok:
            continue

        rank = (len(final_m), -round(max_err, 6), -round(med_err, 6))
        if rank > best_rank:
            best_rank = rank
            best_res = {
                "t_ortho": t_ref,
                "inlier_count": len(final_m),
                "max_err_mm": max_err,
                "med_err_mm": med_err,
                "matched_map": matched_map,
                "spacing_checks": sp_checks,
            }

    return best_res


def _vote_column_centroids_1d_ransac(
    local_cols: list[tuple[float, float]],
    ref_cols: list[tuple[float, float]],
    local_locked_fn,
    local_ortho_fn,
    ref_locked_fn,
    ref_ortho_fn,
    sign_ortho: float,
    locked_tol_mm: float = 80.0,
    cluster_tol_mm: float = 35.0,
    max_mad_mm: float = 15.0,
    min_inliers: int = 4,
) -> dict | None:
    """
    Stage B：跨层柱/结构核质心 1D-RANSAC 正交平移估计。
    沿已锁轴方向 <= 80 mm 配对，按 1-to-1 唯一配对中位数集群投票，要求 >= 4 对且 MAD <= 15 mm。
    """
    if len(local_cols) < min_inliers or len(ref_cols) < min_inliers:
        return None

    cand_pairs: list[tuple[int, int, float, float]] = []
    for i, lpt in enumerate(local_cols):
        g_lock = float(local_locked_fn(lpt[0], lpt[1]))
        raw_o = float(local_ortho_fn(lpt[0], lpt[1]))
        for j, rpt in enumerate(ref_cols):
            rg_lock = float(ref_locked_fn(rpt[0], rpt[1]))
            d_lock = abs(g_lock - rg_lock)
            if d_lock <= locked_tol_mm:
                rg_o = float(ref_ortho_fn(rpt[0], rpt[1]))
                dt = rg_o - sign_ortho * raw_o
                cand_pairs.append((i, j, dt, d_lock))

    if len(cand_pairs) < min_inliers:
        return None

    def _match_around(t_center: float) -> list[tuple[int, int, float, float]]:
        near = [p for p in cand_pairs if abs(p[2] - t_center) <= cluster_tol_mm]
        near.sort(key=lambda p: (abs(p[2] - t_center), p[3], p[0], p[1]))
        used_i: set[int] = set()
        used_j: set[int] = set()
        matched: list[tuple[int, int, float, float]] = []
        for i, j, dt, d_lock in near:
            if i in used_i or j in used_j:
                continue
            used_i.add(i)
            used_j.add(j)
            matched.append((i, j, dt, d_lock))
        return matched

    best_res: dict | None = None
    best_rank: tuple[int, float, float] = (-1, -math.inf, -math.inf)
    seen_buckets: set[float] = set()

    for _, _, dt_seed, _ in cand_pairs:
        b = round(dt_seed, 1)
        if b in seen_buckets:
            continue
        seen_buckets.add(b)
        init_m = _match_around(dt_seed)
        if len(init_m) < min_inliers:
            continue
        t_med = float(np.median([p[2] for p in init_m]))
        final_m = _match_around(t_med)
        if len(final_m) < min_inliers:
            continue
        t_med = float(np.median([p[2] for p in final_m]))
        res_abs = [abs(p[2] - t_med) for p in final_m]
        mad = float(np.median(res_abs))
        max_r = max(res_abs)
        if mad > max_mad_mm:
            continue
        rank = (len(final_m), -round(mad, 6), -round(max_r, 6))
        if rank > best_rank:
            best_rank = rank
            best_res = {
                "t_ortho": t_med,
                "inlier_count": len(final_m),
                "mad_mm": mad,
                "max_err_mm": max_r,
            }
    return best_res


def _align_single_axis_plus_ortho_ransac(
    doc,
    view: dict,
    v_axes: dict[str, float],
    h_axes: dict[str, float],
    v_raw_coords: list[float],
    h_raw_coords: list[float],
    reference_frame: dict,
    spec: dict,
    orientation_case: str,
    shared_locked: list[str],
    s_locked: float,
) -> dict:
    """
    单向共享轴缺失时的确定性正交 1D-RANSAC 锚定：
    - 锁定方向需 >= 3 根共享标签轴（残差 <= 10 mm，严格 det_r = +1.0 禁止镜像）；
    - Stage A：利用视图内无标签正交长轴线 1D 平移投票（>= 3 根匹配，max 残差 <= 10 mm，轴距一致）；
    - Stage B：若 Stage A 不足，利用跨层柱/结构核闭合多边形质心做 1D-RANSAC（>= 4 对，MAD <= 15 mm）；
    - 均做镜像反射负对照检测，若均未过门槛则抛出 InvalidGeometryError（反幻觉）。
    """
    ref_gx: dict[str, float] = reference_frame.get("global_x_axes_mm") or reference_frame.get("ref_gx") or {}
    ref_gy: dict[str, float] = reference_frame.get("global_y_axes_mm") or reference_frame.get("ref_gy") or {}

    if orientation_case == "direct_x_locked":
        loc_locked_map, ref_locked_map = v_axes, ref_gx
        raw_ortho_coords, ref_ortho_map = h_raw_coords, ref_gy
        s_ortho = s_locked  # det = sx * sy = +1.0
        r_mat = np.array([[s_locked, 0.0], [0.0, s_ortho]], dtype=float)
    elif orientation_case == "direct_y_locked":
        loc_locked_map, ref_locked_map = h_axes, ref_gy
        raw_ortho_coords, ref_ortho_map = v_raw_coords, ref_gx
        s_ortho = s_locked  # det = sx * sy = +1.0
        r_mat = np.array([[s_ortho, 0.0], [0.0, s_locked]], dtype=float)
    elif orientation_case == "swapped_x_locked":
        loc_locked_map, ref_locked_map = h_axes, ref_gx
        raw_ortho_coords, ref_ortho_map = v_raw_coords, ref_gy
        s_ortho = -s_locked  # det = -r01 * r10 = -s_locked * (-s_locked) = +1.0
        r_mat = np.array([[0.0, s_locked], [s_ortho, 0.0]], dtype=float)
    elif orientation_case == "swapped_y_locked":
        loc_locked_map, ref_locked_map = v_axes, ref_gy
        raw_ortho_coords, ref_ortho_map = h_raw_coords, ref_gx
        s_ortho = -s_locked  # det = -r01 * r10 = -(-s_locked) * s_locked = +1.0
        r_mat = np.array([[0.0, s_ortho], [s_locked, 0.0]], dtype=float)
    else:
        raise InvalidGeometryError(f"视图 {view['view_id']} 未知单轴配准模式：{orientation_case}")

    if len(shared_locked) < 3:
        raise InvalidGeometryError(
            f"视图 {view['view_id']} 仅单向有共享轴且不足 3 根（{shared_locked}），无法启用正交 1D-RANSAC 锚定。"
        )

    # 锁定方向 1D 平移求解（支持 >= 70% 内点裁剪，仍要求 >= 3 根且残差 <= 10 mm）
    t_locked = float(np.median([ref_locked_map[k] - s_locked * loc_locked_map[k] for k in shared_locked]))
    errs_locked = [abs(s_locked * loc_locked_map[k] + t_locked - ref_locked_map[k]) for k in shared_locked]
    used_locked = list(shared_locked)
    locked_max_err = max(errs_locked) if errs_locked else 0.0
    if locked_max_err > ALIGNMENT_MAX_RESIDUAL_MM:
        in_locked = [k for k, e in zip(shared_locked, errs_locked) if e <= ALIGNMENT_MAX_RESIDUAL_MM]
        if len(in_locked) >= 3 and len(in_locked) / len(shared_locked) >= 0.70:
            t_locked = float(np.median([ref_locked_map[k] - s_locked * loc_locked_map[k] for k in in_locked]))
            errs_in = [abs(s_locked * loc_locked_map[k] + t_locked - ref_locked_map[k]) for k in in_locked]
            locked_max_err = max(errs_in) if errs_in else 0.0
            used_locked = in_locked
    if len(used_locked) < 3 or locked_max_err > ALIGNMENT_MAX_RESIDUAL_MM:
        raise InvalidGeometryError(
            f"视图 {view['view_id']} 单向共享轴残差超限（{locked_max_err:.2f} mm > {ALIGNMENT_MAX_RESIDUAL_MM:.0f} mm），拒绝正交锚定。"
        )

    det = float(np.linalg.det(r_mat))
    if abs(det - 1.0) > 1e-6:
        raise InvalidGeometryError(
            f"视图 {view['view_id']} 单向正交配准矩阵非右手刚体（det={det:.6f}），拒绝镜像对齐。"
        )

    # 预先准备柱心映射函数（用于 Stage A 镜像校验 / Stage B 柱心 1D-RANSAC）
    if orientation_case == "direct_x_locked":
        local_locked_fn = lambda lx, ly: s_locked * lx + t_locked
        local_ortho_fn = lambda lx, ly: ly
        ref_locked_fn = lambda gx, gy: gx
        ref_ortho_fn = lambda gx, gy: gy
    elif orientation_case == "direct_y_locked":
        local_locked_fn = lambda lx, ly: s_locked * ly + t_locked
        local_ortho_fn = lambda lx, ly: lx
        ref_locked_fn = lambda gx, gy: gy
        ref_ortho_fn = lambda gx, gy: gx
    elif orientation_case == "swapped_x_locked":
        local_locked_fn = lambda lx, ly: s_locked * ly + t_locked
        local_ortho_fn = lambda lx, ly: lx
        ref_locked_fn = lambda gx, gy: gx
        ref_ortho_fn = lambda gx, gy: gy
    else:  # swapped_y_locked
        local_locked_fn = lambda lx, ly: s_locked * lx + t_locked
        local_ortho_fn = lambda lx, ly: ly
        ref_locked_fn = lambda gx, gy: gy
        ref_ortho_fn = lambda gx, gy: gx

    # Stage A：无标签正交长轴线 1D 平移投票（含镜像反射负对照）
    stage_a_pos = _vote_unlabeled_ortho_lines(
        raw_ortho_coords, ref_ortho_map, s_ortho, spec_spacings_mm=spec.get("axis_spacings_mm"), tol_mm=ALIGNMENT_MAX_RESIDUAL_MM
    )
    stage_a_neg = _vote_unlabeled_ortho_lines(
        raw_ortho_coords, ref_ortho_map, -s_ortho, spec_spacings_mm=spec.get("axis_spacings_mm"), tol_mm=ALIGNMENT_MAX_RESIDUAL_MM
    )
    if (
        stage_a_neg is not None
        and stage_a_neg["inlier_count"] >= 3
        and (stage_a_pos is None or stage_a_neg["inlier_count"] > stage_a_pos["inlier_count"])
    ):
        raise InvalidGeometryError(
            f"视图 {view['view_id']} 正交无标签轴线匹配到镜像反射（neg={stage_a_neg['inlier_count']} > pos={stage_a_pos['inlier_count'] if stage_a_pos else 0}），拒绝镜像对齐。"
        )

    ortho_anchor_method: str | None = None
    t_ortho: float | None = None
    ortho_inlier_count = 0
    ortho_residual_mm = 0.0
    inferred_ortho_axes: dict[str, float] = {}
    extra_spacing_checks: list[dict] = []

    if stage_a_pos is not None:
        ortho_anchor_method = "unlabeled_grid_lines"
        t_ortho = float(stage_a_pos["t_ortho"])
        ortho_inlier_count = int(stage_a_pos["inlier_count"])
        ortho_residual_mm = round(float(stage_a_pos["max_err_mm"]), 3)
        inferred_ortho_axes = dict(stage_a_pos["matched_map"])
        extra_spacing_checks = list(stage_a_pos["spacing_checks"])
    else:
        # Stage B：跨层柱/结构核闭合轮廓质心 1D-RANSAC（含镜像反射负对照）
        local_cols = _extract_column_centroids_in_view(doc, view["bbox_mm"])
        ref_cols_raw = reference_frame.get("column_centroids_mm") or []
        ref_cols = [(float(p[0]), float(p[1])) for p in ref_cols_raw if len(p) >= 2]

        stage_b_pos = _vote_column_centroids_1d_ransac(
            local_cols, ref_cols, local_locked_fn, local_ortho_fn, ref_locked_fn, ref_ortho_fn,
            sign_ortho=s_ortho, locked_tol_mm=80.0, cluster_tol_mm=35.0, max_mad_mm=15.0, min_inliers=4,
        )
        stage_b_neg = _vote_column_centroids_1d_ransac(
            local_cols, ref_cols, local_locked_fn, local_ortho_fn, ref_locked_fn, ref_ortho_fn,
            sign_ortho=-s_ortho, locked_tol_mm=80.0, cluster_tol_mm=35.0, max_mad_mm=15.0, min_inliers=4,
        )
        if (
            stage_b_neg is not None
            and (stage_b_pos is None or stage_b_neg["inlier_count"] > stage_b_pos["inlier_count"])
        ):
            raise InvalidGeometryError(
                f"视图 {view['view_id']} 跨层柱心 1D-RANSAC 检测到镜像反射（neg={stage_b_neg['inlier_count']} > pos={stage_b_pos['inlier_count'] if stage_b_pos else 0}），拒绝镜像对齐。"
            )
        if stage_b_pos is not None:
            ortho_anchor_method = "column_centroid_ransac"
            t_ortho = float(stage_b_pos["t_ortho"])
            ortho_inlier_count = int(stage_b_pos["inlier_count"])
            ortho_residual_mm = round(float(stage_b_pos["mad_mm"]), 3)

    if t_ortho is None or ortho_anchor_method is None:
        raise InvalidGeometryError(
            f"视图 {view['view_id']} 缺少正交共享轴且未通过无标签轴线（>=3）与跨层柱心 1D-RANSAC（>=4, MAD<=15mm）门槛，拒绝臆测平移。"
        )

    if orientation_case in ("direct_x_locked", "swapped_x_locked"):
        tx, ty = t_locked, t_ortho
        shared_used = {"x": used_locked, "y": sorted(inferred_ortho_axes)}
    else:
        tx, ty = t_ortho, t_locked
        shared_used = {"x": sorted(inferred_ortho_axes), "y": used_locked}

    t_vec = np.array([tx, ty], dtype=float)
    m = np.eye(3, dtype=float)
    m[:2, :2] = r_mat
    m[:2, 2] = t_vec
    origin_local = (-np.linalg.inv(r_mat) @ t_vec).tolist()
    angle_rad = math.atan2(float(r_mat[1, 0]), float(r_mat[0, 0]))
    m_list = m.tolist()

    all_axes_coords = {k: ("v", v) for k, v in v_axes.items()}
    all_axes_coords.update({k: ("h", v) for k, v in h_axes.items()})
    gx_axes, gy_axes = _build_global_axis_tables(v_axes, h_axes, origin_local, m_list)

    spacing_checks = _check_spacings(all_axes_coords, spec)
    seen_sp_pairs = {sc["pair"] for sc in spacing_checks}
    for esc in extra_spacing_checks:
        if esc["pair"] not in seen_sp_pairs:
            spacing_checks.append(esc)
            seen_sp_pairs.add(esc["pair"])

    shared_err = max(locked_max_err, ortho_residual_mm) if ortho_anchor_method == "unlabeled_grid_lines" else locked_max_err
    col_centroids_global = _transform_column_centroids(_extract_column_centroids_in_view(doc, view["bbox_mm"]), m_list)

    result = {
        "view_id": view["view_id"],
        "storey_name": view["storey_name"],
        "discipline": view["discipline"],
        "alignment_mode": "single_axis_plus_ortho_ransac",
        "ortho_anchor_method": ortho_anchor_method,
        "ortho_inlier_count": ortho_inlier_count,
        "ortho_residual_mm": ortho_residual_mm,
        "det_r": round(det, 6),
        "shared_axes_used": shared_used,
        "shared_axis_max_err_mm": round(shared_err, 3),
        "v_axes_dxf_mm": v_axes,
        "h_axes_dxf_mm": h_axes,
        "inferred_ortho_axes_dxf_mm": inferred_ortho_axes,
        "global_x_axes_mm": gx_axes,
        "global_y_axes_mm": gy_axes,
        "column_centroids_mm": col_centroids_global,
        "origin_dxf_mm": [round(origin_local[0], 4), round(origin_local[1], 4)],
        "transform_2d": m_list,
        "rotation_rad": round(angle_rad, 6),
        "is_mirrored": det < 0,
        "spacing_checks": spacing_checks,
        "spacing_all_ok_10mm": _spacing_all_ok_10mm(spacing_checks),
    }
    qc = verify_frame_alignment_p07(result, reference_frame=reference_frame, max_residual_mm=ALIGNMENT_MAX_RESIDUAL_MM)
    result["p07_qc"] = qc
    if not qc["passed"]:
        raise InvalidGeometryError(
            f"视图 {view['view_id']} 未通过 P07 对齐硬门禁：{'; '.join(qc['reasons'])}"
        )
    return result


def _align_via_shared_axes(
    view: dict,
    v_axes: dict[str, float],
    h_axes: dict[str, float],
    reference_frame: dict,
    spec: dict,
    *,
    doc=None,
    v_raw_coords: list[float] | None = None,
    h_raw_coords: list[float] | None = None,
) -> dict:
    """利用首层参考帧的同名轴线全局坐标对齐局部楼层（含单向缺轴正交 1D-RANSAC 兜底）。"""
    ref_gx: dict[str, float] = reference_frame.get("global_x_axes_mm") or reference_frame.get("ref_gx") or {}
    ref_gy: dict[str, float] = reference_frame.get("global_y_axes_mm") or reference_frame.get("ref_gy") or {}
    ref_mat = np.array(reference_frame.get("transform_2d", np.eye(3).tolist()), dtype=float)

    # 判断本层竖轴对应全局 X 还是全局 Y
    v_to_gx = sorted(set(v_axes) & set(ref_gx))
    h_to_gy = sorted(set(h_axes) & set(ref_gy))
    v_to_gy = sorted(set(v_axes) & set(ref_gy))
    h_to_gx = sorted(set(h_axes) & set(ref_gx))

    score_direct = len(v_to_gx) + len(h_to_gy)
    score_swapped = len(v_to_gy) + len(h_to_gx)
    if max(score_direct, score_swapped) < 2:
        raise InvalidGeometryError(
            f"视图 {view['view_id']} 与首层共享轴不足（竖轴={list(v_axes)}，横轴={list(h_axes)}）"
        )

    def _infer_sign(local_map: dict[str, float], global_map: dict[str, float], shared: list[str], fallback: float) -> float:
        if len(shared) < 2:
            return 1.0 if fallback >= 0 else -1.0
        votes_pos = 0
        votes_neg = 0
        for i in range(len(shared)):
            for j in range(i + 1, len(shared)):
                a, b = shared[i], shared[j]
                dl = local_map[b] - local_map[a]
                dg = global_map[b] - global_map[a]
                if abs(dl) > 10.0 and abs(dg) > 10.0:
                    if dl * dg > 0:
                        votes_pos += 1
                    else:
                        votes_neg += 1
        if votes_pos == 0 and votes_neg == 0:
            return 1.0 if fallback >= 0 else -1.0
        return 1.0 if votes_pos >= votes_neg else -1.0

    if score_direct >= score_swapped:
        if not v_to_gx or not h_to_gy:
            # 单向共享轴缺失：若另一向有 >= 3 根共享轴，则启用正交 1D-RANSAC 锚定（无标签轴线 -> 柱心）
            if len(v_to_gx) >= 3 and not h_to_gy:
                sx = _infer_sign(v_axes, ref_gx, v_to_gx, float(ref_mat[0, 0]))
                return _align_single_axis_plus_ortho_ransac(
                    doc, view, v_axes, h_axes,
                    list(v_raw_coords or []), list(h_raw_coords or []),
                    reference_frame, spec, "direct_x_locked", v_to_gx, sx,
                )
            if len(h_to_gy) >= 3 and not v_to_gx:
                sy = _infer_sign(h_axes, ref_gy, h_to_gy, float(ref_mat[1, 1]))
                return _align_single_axis_plus_ortho_ransac(
                    doc, view, v_axes, h_axes,
                    list(v_raw_coords or []), list(h_raw_coords or []),
                    reference_frame, spec, "direct_y_locked", h_to_gy, sy,
                )
            raise InvalidGeometryError(f"视图 {view['view_id']} 缺少 X 或 Y 向共享轴，无法求解二维平移。")
        sx = _infer_sign(v_axes, ref_gx, v_to_gx, float(ref_mat[0, 0]))
        sy = _infer_sign(h_axes, ref_gy, h_to_gy, float(ref_mat[1, 1]))
        r_mat = np.array([[sx, 0.0], [0.0, sy]], dtype=float)
        tx = float(np.median([ref_gx[k] - sx * v_axes[k] for k in v_to_gx]))
        ty = float(np.median([ref_gy[k] - sy * h_axes[k] for k in h_to_gy]))
        x_keys, y_keys = v_to_gx, h_to_gy
        errs_x = [abs(sx * v_axes[k] + tx - ref_gx[k]) for k in x_keys]
        errs_y = [abs(sy * h_axes[k] + ty - ref_gy[k]) for k in y_keys]
        shared_used = {"x": x_keys, "y": y_keys}
        align_mode = "shared_axes_from_F1"
        max_err = max(errs_x + errs_y) if (errs_x or errs_y) else 0.0
        if max_err > ALIGNMENT_MAX_RESIDUAL_MM:
            in_x = [k for k, e in zip(x_keys, errs_x) if e <= ALIGNMENT_MAX_RESIDUAL_MM]
            in_y = [k for k, e in zip(y_keys, errs_y) if e <= ALIGNMENT_MAX_RESIDUAL_MM]
            total_k = len(x_keys) + len(y_keys)
            if len(in_x) >= 3 and len(in_y) >= 3 and total_k > 0 and (len(in_x) + len(in_y)) / total_k >= 0.70:
                tx = float(np.median([ref_gx[k] - sx * v_axes[k] for k in in_x]))
                ty = float(np.median([ref_gy[k] - sy * h_axes[k] for k in in_y]))
                inlier_errs = [abs(sx * v_axes[k] + tx - ref_gx[k]) for k in in_x] + [
                    abs(sy * h_axes[k] + ty - ref_gy[k]) for k in in_y
                ]
                max_err = max(inlier_errs) if inlier_errs else 0.0
                shared_used = {"x": in_x, "y": in_y}
                align_mode = "shared_axes_inliers_from_F1"
    else:
        if not v_to_gy or not h_to_gx:
            if len(h_to_gx) >= 3 and not v_to_gy:
                sx_h = _infer_sign(h_axes, ref_gx, h_to_gx, float(ref_mat[0, 1]))
                return _align_single_axis_plus_ortho_ransac(
                    doc, view, v_axes, h_axes,
                    list(v_raw_coords or []), list(h_raw_coords or []),
                    reference_frame, spec, "swapped_x_locked", h_to_gx, sx_h,
                )
            if len(v_to_gy) >= 3 and not h_to_gx:
                sy_v = _infer_sign(v_axes, ref_gy, v_to_gy, float(ref_mat[1, 0]))
                return _align_single_axis_plus_ortho_ransac(
                    doc, view, v_axes, h_axes,
                    list(v_raw_coords or []), list(h_raw_coords or []),
                    reference_frame, spec, "swapped_y_locked", v_to_gy, sy_v,
                )
            raise InvalidGeometryError(f"视图 {view['view_id']} 缺少旋转后 X 或 Y 向共享轴，无法求解二维平移。")
        sx_h = _infer_sign(h_axes, ref_gx, h_to_gx, float(ref_mat[0, 1]))
        sy_v = _infer_sign(v_axes, ref_gy, v_to_gy, float(ref_mat[1, 0]))
        r_mat = np.array([[0.0, sx_h], [sy_v, 0.0]], dtype=float)
        tx = float(np.median([ref_gx[k] - sx_h * h_axes[k] for k in h_to_gx]))
        ty = float(np.median([ref_gy[k] - sy_v * v_axes[k] for k in v_to_gy]))
        x_keys, y_keys = h_to_gx, v_to_gy
        errs_x = [abs(sx_h * h_axes[k] + tx - ref_gx[k]) for k in x_keys]
        errs_y = [abs(sy_v * v_axes[k] + ty - ref_gy[k]) for k in y_keys]
        shared_used = {"x": x_keys, "y": y_keys}
        align_mode = "shared_axes_from_F1"
        max_err = max(errs_x + errs_y) if (errs_x or errs_y) else 0.0
        if max_err > ALIGNMENT_MAX_RESIDUAL_MM:
            in_x = [k for k, e in zip(x_keys, errs_x) if e <= ALIGNMENT_MAX_RESIDUAL_MM]
            in_y = [k for k, e in zip(y_keys, errs_y) if e <= ALIGNMENT_MAX_RESIDUAL_MM]
            total_k = len(x_keys) + len(y_keys)
            if len(in_x) >= 3 and len(in_y) >= 3 and total_k > 0 and (len(in_x) + len(in_y)) / total_k >= 0.70:
                tx = float(np.median([ref_gx[k] - sx_h * h_axes[k] for k in in_x]))
                ty = float(np.median([ref_gy[k] - sy_v * v_axes[k] for k in in_y]))
                inlier_errs = [abs(sx_h * h_axes[k] + tx - ref_gx[k]) for k in in_x] + [
                    abs(sy_v * v_axes[k] + ty - ref_gy[k]) for k in in_y
                ]
                max_err = max(inlier_errs) if inlier_errs else 0.0
                shared_used = {"x": in_x, "y": in_y}
                align_mode = "shared_axes_inliers_from_F1"

    if max_err > ALIGNMENT_MAX_RESIDUAL_MM:
        raise InvalidGeometryError(
            f"视图 {view['view_id']} 共享轴对齐最大残差过大（{max_err:.2f} mm > {ALIGNMENT_MAX_RESIDUAL_MM:.0f} mm）"
        )
    if len(shared_used["x"]) < 2 and len(shared_used["y"]) < 2:
        raise InvalidGeometryError(
            f"视图 {view['view_id']} 共享轴在两个正交方向均不足 2 根，无法校验比例与方向。"
        )

    t_vec = np.array([tx, ty], dtype=float)
    m = np.eye(3, dtype=float)
    m[:2, :2] = r_mat
    m[:2, 2] = t_vec
    det = float(np.linalg.det(r_mat))
    if det <= 0.0:
        raise InvalidGeometryError(
            f"视图 {view['view_id']} 共享轴对齐出现镜像反射（det={det:.3f}），拒绝错误对齐。"
        )
    origin_local = (-np.linalg.inv(r_mat) @ t_vec).tolist()
    angle_rad = math.atan2(float(r_mat[1, 0]), float(r_mat[0, 0]))

    all_axes_coords = {k: ("v", v) for k, v in v_axes.items()}
    all_axes_coords.update({k: ("h", v) for k, v in h_axes.items()})
    m_list = m.tolist()
    gx_axes, gy_axes = _build_global_axis_tables(v_axes, h_axes, origin_local, m_list)
    spacing_checks = _check_spacings(all_axes_coords, spec)
    col_centroids_global = (
        _transform_column_centroids(_extract_column_centroids_in_view(doc, view["bbox_mm"]), m_list)
        if doc is not None
        else []
    )

    result = {
        "view_id": view["view_id"],
        "storey_name": view["storey_name"],
        "discipline": view["discipline"],
        "alignment_mode": align_mode,
        "det_r": round(det, 6),
        "shared_axes_used": shared_used,
        "shared_axis_max_err_mm": round(max_err, 3),
        "v_axes_dxf_mm": v_axes,
        "h_axes_dxf_mm": h_axes,
        "global_x_axes_mm": gx_axes,
        "global_y_axes_mm": gy_axes,
        "column_centroids_mm": col_centroids_global,
        "origin_dxf_mm": [round(origin_local[0], 4), round(origin_local[1], 4)],
        "transform_2d": m_list,
        "rotation_rad": round(angle_rad, 6),
        "is_mirrored": det < 0,
        "spacing_checks": spacing_checks,
        "spacing_all_ok_10mm": _spacing_all_ok_10mm(spacing_checks),
    }
    qc = verify_frame_alignment_p07(result, reference_frame=reference_frame, max_residual_mm=ALIGNMENT_MAX_RESIDUAL_MM)
    result["p07_qc"] = qc
    if not qc["passed"]:
        raise InvalidGeometryError(
            f"视图 {view['view_id']} 未通过 P07 对齐硬门禁：{'; '.join(qc['reasons'])}"
        )
    return result


def _collect_axis_lines(doc, bbox_mm: list[float]) -> tuple[list[float], list[float]]:
    """视图内网格层长轴线坐标 (v_xs, h_ys)——spec 外推的"落点有无真轴"证据源。
    与 _extract_axes_in_view 的取线判据同口径（≥4000、轴对齐容差 10mm），只回坐标。"""
    x0, y0, x1, y1 = bbox_mm
    v_xs: list[float] = []
    h_ys: list[float] = []
    for ent in iter_grid_entities(doc):
        et = ent.dxftype()
        ly = ent.dxf.layer
        if not is_grid_line_layer(ly):
            continue
        segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
        if et == "LINE":
            segs.append(((ent.dxf.start.x, ent.dxf.start.y), (ent.dxf.end.x, ent.dxf.end.y)))
        elif et == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
            segs.extend(zip(pts, pts[1:]))
        else:
            continue
        for (ax, ay), (bx, by) in segs:
            mx, my = (ax + bx) / 2, (ay + by) / 2
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            dx, dy = abs(bx - ax), abs(by - ay)
            if dx < 10.0 and dy >= 4000.0:
                v_xs.append(mx)
            elif dy < 10.0 and dx >= 4000.0:
                h_ys.append(my)
    return v_xs, h_ys


def _spec_extrapolate_missing(
    missing: list[str],
    v_axes: dict[str, float],
    h_axes: dict[str, float],
    spec: dict,
    v_xs: list[float],
    h_ys: list[float],
) -> set[str]:
    """按 spec.axis_spacings_mm 迭代补全缺轴，返回本轮被补上的标签集合。"""
    filled: set[str] = set()
    all_lines = (
        [("v", float(c)) for c in v_xs] + [("h", float(c)) for c in h_ys]
    )
    spacings = spec.get("axis_spacings_mm") or []
    for _round in range(4):  # 轴距链最多迭代 4 跳，防环
        progress = False
        for sp in spacings:
            fa, ta_lbl, d = sp["from_axis"], sp["to_axis"], float(sp["distance_mm"])
            for known, lack in ((fa, ta_lbl), (ta_lbl, fa)):
                if lack in filled or lack in v_axes or lack in h_axes:
                    continue
                orient = None
                if known in v_axes:
                    base, orient = v_axes[known], "v"
                elif known in h_axes:
                    base, orient = h_axes[known], "h"
                if orient is None:
                    continue
                target = {0.0: base + d, 180.0: base - d}
                ev: dict[float, int] = {}
                for cand in target.values():
                    ev[cand] = sum(
                        1 for o, x in all_lines if o == orient and abs(x - cand) <= 2500.0
                    )
                hits = [c for c, n in ev.items() if n >= 1]
                # 与已知轴冲突的候选剔除（±500mm 内已有别的轴 → 是重复证据不是新轴）
                known_pos = list(v_axes.values()) if orient == "v" else list(h_axes.values())
                hits = [c for c in hits if all(abs(c - kp) > 500.0 for kp in known_pos)]
                chosen: float | None = None
                if len(hits) == 1:
                    chosen = hits[0]
                elif len(hits) == 2:
                    # 双向都压着网格层长线属罕见（多为标注共用段）：
                    # 强证据（≤600mm 贴线）优先，仍平手则取与标称间距最吻合的一侧。
                    strong = [c for c in hits if _nearest_line_gap(all_lines, orient, c) <= 600.0]
                    pool = strong if strong else hits
                    chosen = min(pool, key=lambda c: (_nearest_line_gap(all_lines, orient, c), abs(abs(c - base) - d)))
                if chosen is None:
                    continue
                bucket = v_axes if orient == "v" else h_axes
                bucket[lack] = round(chosen, 3)
                filled.add(lack)
                progress = True
        if not progress:
            break
    return filled

def _nearest_line_gap(lines: list[tuple[str, float]], orient: str, cand: float) -> float:
    gaps = [abs(x - cand) for o, x in lines if o == orient and abs(x - cand) <= 2500.0]
    return min(gaps, default=math.inf)

def align_floor_view(doc, view: dict, spec: dict, reference_frame: dict | None = None) -> dict:
    """
    自动识别单个平面图视图中的轴网并计算 local → global 2D 刚体变换矩阵。

    参数：
        doc: ezdxf 文档对象（毫米单位）。
        view: plan_splitter 输出的单个视图字典（含 bbox_mm）。
        spec: spec_parser 输出的题规字典（含 origin_axes、pos_x_axes、pos_y_axes）。
        reference_frame: 可选的首层参考对齐帧（当本层缺部分基准轴时用于同名轴对齐）。
    """
    v_cands, h_cands, v_raw_coords, h_raw_coords = _extract_axes_and_raw_grid_in_view(doc, view["bbox_mm"])
    if len(v_cands) < 2 or len(h_cands) < 2:
        bv_cands, bh_cands, bv_raw, bh_raw = _extract_bubble_anchored_axes_in_view(doc, view["bbox_mm"])
        if len(bv_cands) > len(v_cands):
            v_cands = bv_cands
            v_raw_coords = bv_raw
        if len(bh_cands) > len(h_cands):
            h_cands = bh_cands
            h_raw_coords = bh_raw
    eff_spacings = _build_effective_spacings(spec, reference_frame)
    v_axes = filter_axes_by_span_sequence(v_cands, eff_spacings, scale_mm_per_unit=1.0, tol_mm=ALIGNMENT_MAX_RESIDUAL_MM)
    h_axes = filter_axes_by_span_sequence(h_cands, eff_spacings, scale_mm_per_unit=1.0, tol_mm=ALIGNMENT_MAX_RESIDUAL_MM)

    if len(v_axes) < 2 and len(h_axes) < 2:
        raise InvalidGeometryError(
            f"视图 {view['view_id']} 识别轴线不足（竖轴={list(v_axes)}，横轴={list(h_axes)}），无法建立坐标架。"
        )

    all_axes_coords = {k: ("v", v) for k, v in v_axes.items()}
    all_axes_coords.update({k: ("h", v) for k, v in h_axes.items()})

    orig_a, orig_b = spec["origin_axes"]
    px_from, px_to = spec["pos_x_axes"]
    py_from, py_to = spec["pos_y_axes"]
    required_labels = {orig_a, orig_b, px_from, px_to, py_from, py_to}

    if not required_labels.issubset(all_axes_coords):
        # 题规轴距外推兜底（8.7 思路，参考 CanvasAnvil build_axis 的约束求解，MIT）：
        # 轴号文字会缺（010 F1 的 B 端头没写），但题规「两轴 + distance」把相对位置写死了。
        # 从已知锚轴 ± 标称轴距生成双向候选，**候选落点必须有网格层长线证据**才采纳；
        # 双向都命中视为杂线噪声再比"与标称间距最吻合"。补出的轴写进
        # view["spec_extrapolated_axes"] 供审计，对齐矩阵仍由 P07 门禁终审。
        _miss = sorted(required_labels - set(all_axes_coords))
        _v_xs, _h_ys = _collect_axis_lines(doc, view["bbox_mm"])
        _added = _spec_extrapolate_missing(
            _miss, v_axes, h_axes, spec,
            _v_xs, _h_ys,
        )
        all_axes_coords = {k: ("v", v) for k, v in v_axes.items()}
        all_axes_coords.update({k: ("h", v) for k, v in h_axes.items()})
        if _added:
            view["spec_extrapolated_axes"] = sorted(_added)
        if reference_frame is not None and not required_labels.issubset(all_axes_coords):
            return _align_via_shared_axes(
                view, v_axes, h_axes, reference_frame, spec,
                doc=doc, v_raw_coords=v_raw_coords, h_raw_coords=h_raw_coords,
            )

    if not required_labels.issubset(all_axes_coords):
        if reference_frame is not None:
            return _align_via_shared_axes(
                view, v_axes, h_axes, reference_frame, spec,
                doc=doc, v_raw_coords=v_raw_coords, h_raw_coords=h_raw_coords,
            )
        missing = sorted(required_labels - set(all_axes_coords))
        raise InvalidGeometryError(
            f"视图 {view['view_id']} 缺少基准轴 {missing}；已识别竖轴={list(v_axes)}，横轴={list(h_axes)}"
        )

    ta, va = all_axes_coords[orig_a]
    tb, vb = all_axes_coords[orig_b]
    if ta == tb:
        if reference_frame is not None:
            return _align_via_shared_axes(
                view, v_axes, h_axes, reference_frame, spec,
                doc=doc, v_raw_coords=v_raw_coords, h_raw_coords=h_raw_coords,
            )
        raise InvalidGeometryError(f"原点两基准轴 {orig_a} 与 {orig_b} 平行，无法求交点。")

    ox = va if ta == "v" else vb
    oy = vb if tb == "h" else va

    tx1, vx1 = all_axes_coords[px_from]
    _, vx2 = all_axes_coords[px_to]
    ty1, vy1 = all_axes_coords[py_from]
    _, vy2 = all_axes_coords[py_to]

    ux_vec = np.array([1.0 if vx2 > vx1 else -1.0, 0.0]) if tx1 == "v" else np.array([0.0, 1.0 if vx2 > vx1 else -1.0])
    uy_vec = np.array([1.0 if vy2 > vy1 else -1.0, 0.0]) if ty1 == "v" else np.array([0.0, 1.0 if vy2 > vy1 else -1.0])

    det = float(ux_vec[0] * uy_vec[1] - ux_vec[1] * uy_vec[0])
    is_mirrored = det < 0
    if abs(abs(det) - 1.0) > 1e-6:
        raise InvalidGeometryError(f"视图 {view['view_id']} 正 X/Y 基向量非正交：det={det}")
    if det <= 0.0:
        raise InvalidGeometryError(
            f"视图 {view['view_id']} 坐标基出现镜像反射（det={det:.3f}），拒绝镜像对齐。"
        )

    r_mat = np.vstack([ux_vec, uy_vec])
    origin_vec = np.array([ox, oy], dtype=float)
    t_vec = -r_mat @ origin_vec
    m = np.eye(3, dtype=float)
    m[:2, :2] = r_mat
    m[:2, 2] = t_vec
    angle_rad = math.atan2(float(r_mat[1, 0]), float(r_mat[0, 0]))
    m_list = m.tolist()
    origin_list = [round(ox, 4), round(oy, 4)]
    gx_axes, gy_axes = _build_global_axis_tables(v_axes, h_axes, origin_list, m_list)
    spacing_checks = _check_spacings(all_axes_coords, spec)
    col_centroids_global = _transform_column_centroids(_extract_column_centroids_in_view(doc, view["bbox_mm"]), m_list)

    result = {
        "view_id": view["view_id"],
        "storey_name": view["storey_name"],
        "discipline": view["discipline"],
        "alignment_mode": "spec_direct",
        "det_r": round(det, 6),
        "shared_axis_max_err_mm": 0.0,
        "v_axes_dxf_mm": v_axes,
        "h_axes_dxf_mm": h_axes,
        "global_x_axes_mm": gx_axes,
        "global_y_axes_mm": gy_axes,
        "column_centroids_mm": col_centroids_global,
        "origin_dxf_mm": origin_list,
        "transform_2d": m_list,
        "rotation_rad": round(angle_rad, 6),
        "is_mirrored": is_mirrored,
        "spacing_checks": spacing_checks,
        "spacing_all_ok_10mm": _spacing_all_ok_10mm(spacing_checks),
    }
    qc = verify_frame_alignment_p07(result, reference_frame=reference_frame, max_residual_mm=ALIGNMENT_MAX_RESIDUAL_MM)
    result["p07_qc"] = qc
    if not qc["passed"]:
        raise InvalidGeometryError(
            f"视图 {view['view_id']} 未通过 P07 对齐硬门禁：{'; '.join(qc['reasons'])}"
        )
    return result


def resolve_dual_drawing_spacing_overrides(
    doc_arch,
    arch_views: list[dict],
    doc_struct,
    spec: dict,
    *,
    tol_mm: float = 10.0,
) -> tuple[dict, list[dict]]:
    """
    当题规 `axis_spacings_mm` 与实测图纸存在冲突时，仅在建筑图与结构图双方多幅视图
    独立实测一致（极差 <= tol_mm，且合计 >= 3 幅、建筑 >= 1 幅、结构 >= 1 幅）时，
    生成带审计记录的有效间距副本供 P07 对齐复核；单图异常或双方不一致时绝不放宽门禁。
    """
    spacings = list(spec.get("axis_spacings_mm") or [])
    if not spacings or doc_arch is None or doc_struct is None:
        return spec, []

    from cad2bim.views.plan_splitter import _collect_candidate_frames

    arch_axis_sets: list[tuple[str, dict[str, tuple[str, float]]]] = []
    for v in arch_views:
        va, ha = _extract_axes_in_view(doc_arch, v["bbox_mm"])
        merged = {k: ("v", val) for k, val in va.items()}
        merged.update({k: ("h", val) for k, val in ha.items()})
        if merged:
            arch_axis_sets.append((str(v.get("view_id", "arch")), merged))

    struct_frames = _collect_candidate_frames(doc_struct.modelspace(), 15000.0, 10000.0)
    struct_axis_sets: list[tuple[str, dict[str, tuple[str, float]]]] = []
    for idx, (x0, y0, x1, y1, _) in enumerate(struct_frames):
        if (x1 - x0) > 180000.0 or (y1 - y0) > 180000.0:
            continue
        va, ha = _extract_axes_in_view(doc_struct, [x0, y0, x1, y1])
        merged = {k: ("v", val) for k, val in va.items()}
        merged.update({k: ("h", val) for k, val in ha.items()})
        if len(merged) >= 4:
            struct_axis_sets.append((f"ST-F{idx + 1}", merged))

    new_spacings = [dict(sp) for sp in spacings]
    overrides: list[dict] = []
    for sp in new_spacings:
        fa, ta_lbl, expected = sp["from_axis"], sp["to_axis"], float(sp["distance_mm"])
        arch_meas = [
            (vid, abs(ax[ta_lbl][1] - ax[fa][1]))
            for vid, ax in arch_axis_sets
            if fa in ax and ta_lbl in ax and ax[fa][0] == ax[ta_lbl][0]
        ]
        struct_meas = [
            (vid, abs(ax[ta_lbl][1] - ax[fa][1]))
            for vid, ax in struct_axis_sets
            if fa in ax and ta_lbl in ax and ax[fa][0] == ax[ta_lbl][0]
        ]
        if not arch_meas or not struct_meas or (len(arch_meas) + len(struct_meas)) < 3:
            continue
        all_vals = [m for _, m in arch_meas] + [m for _, m in struct_meas]
        med = float(np.median(all_vals))
        if med < 500.0 or abs(med - expected) <= tol_mm:
            continue
        spread = max(all_vals) - min(all_vals)
        if spread > tol_mm:
            continue
        sp["distance_mm"] = round(med, 2)
        sp["spec_distance_mm"] = round(expected, 2)
        sp["consensus_override"] = True
        overrides.append({
            "pair": f"{fa}-{ta_lbl}",
            "spec_expected_mm": round(expected, 2),
            "dual_dxf_consensus_mm": round(med, 2),
            "spread_mm": round(spread, 2),
            "arch_view_count": len(arch_meas),
            "struct_view_count": len(struct_meas),
        })

    if not overrides:
        return spec, []
    return {**spec, "axis_spacings_mm": new_spacings}, overrides


def align_all_floor_views(
    doc,
    views: list[dict],
    spec: dict,
    *,
    held_views: list[dict] | None = None,
) -> dict[str, dict]:
    """
    首层优先对齐全部平面图视图：先对齐 F1（或跨基准层题规的原点基准层，再按 `ref_storey_offset` 对齐 F1），
    再将其全局轴表传入其余楼层作为同名轴对齐基准。
    若传入 `held_views` 列表，则对未通过 P07 校验或退化的楼层显式暂缓并阻断整层错位建模；
    未传入时保持异常向上传播以兼容既有单测。
    """
    frames: dict[str, dict] = {}
    ref_off = (spec.get("origin_info") or {}).get("ref_storey_offset")
    f1_view = next((v for v in views if "F1" in v.get("storey_ids", [v["view_id"]])), None)
    f1_frame: dict | None = None

    # 跨基准层（如地下室 D-1/D-A 为 (0,0)，首层 1/A 为 (0, 10000)）：先对齐含原点轴的视图，再按偏移对齐 F1
    if ref_off:
        orig_set = {spec["origin_axes"][0], spec["origin_axes"][1]}
        origin_view = None
        for v in views:
            va, ha = _extract_axes_in_view(doc, v["bbox_mm"])
            if orig_set.issubset(set(va) | set(ha)):
                origin_view = v
                break
        if origin_view is not None and origin_view is not f1_view:
            try:
                frames[origin_view["view_id"]] = align_floor_view(doc, origin_view, spec, reference_frame=None)
            except InvalidGeometryError as exc:
                if held_views is None:
                    raise
                held_views.append({
                    "element_id": None,
                    "category": "arch_view",
                    "storey_id": origin_view["view_id"],
                    "reason_code": "alignment_gate_failed",
                    "evidence_summary": {
                        "view_id": origin_view["view_id"],
                        "title": origin_view.get("title_text") or origin_view.get("storey_name"),
                        "error": str(exc),
                    },
                })
        if f1_view is not None and ref_off.get("pos_x_axes") and ref_off.get("pos_y_axes"):
            f1_spec = {
                **spec,
                "origin_axes": [ref_off["axis_a"], ref_off["axis_b"]],
                "pos_x_axes": list(ref_off["pos_x_axes"]),
                "pos_y_axes": list(ref_off["pos_y_axes"]),
                "axis_spacings_mm": list(ref_off.get("spacings_mm") or []),
            }
            try:
                raw_f1 = align_floor_view(doc, f1_view, f1_spec, reference_frame=None)
                ox_off, oy_off = float(ref_off["offset_xy_mm"][0]), float(ref_off["offset_xy_mm"][1])
                m = [list(row) for row in raw_f1["transform_2d"]]
                m[0][2] += ox_off
                m[1][2] += oy_off
                gx, gy = _build_global_axis_tables(
                    raw_f1["v_axes_dxf_mm"], raw_f1["h_axes_dxf_mm"], raw_f1["origin_dxf_mm"], m
                )
                raw_f1["transform_2d"] = m
                raw_f1["global_x_axes_mm"] = gx
                raw_f1["global_y_axes_mm"] = gy
                raw_f1["column_centroids_mm"] = [
                    [round(float(c[0]) + ox_off, 2), round(float(c[1]) + oy_off, 2)]
                    for c in (raw_f1.get("column_centroids_mm") or [])
                ]
                raw_f1["alignment_mode"] = "spec_secondary_origin_offset"
                raw_f1["origin_offset_mm"] = [ox_off, oy_off]
                raw_f1["p07_qc"] = verify_frame_alignment_p07(
                    raw_f1, reference_frame=None, max_residual_mm=ALIGNMENT_MAX_RESIDUAL_MM
                )
                f1_frame = raw_f1
                frames[f1_view["view_id"]] = f1_frame
            except InvalidGeometryError as exc:
                if held_views is None:
                    raise
                held_views.append({
                    "element_id": None,
                    "category": "arch_view",
                    "storey_id": f1_view["view_id"],
                    "reason_code": "alignment_gate_failed",
                    "evidence_summary": {
                        "view_id": f1_view["view_id"],
                        "title": f1_view.get("title_text") or f1_view.get("storey_name"),
                        "error": str(exc),
                    },
                })

    if f1_frame is None and f1_view is not None and f1_view["view_id"] not in frames:
        try:
            f1_frame = align_floor_view(doc, f1_view, spec, reference_frame=None)
            frames[f1_view["view_id"]] = f1_frame
        except InvalidGeometryError as exc:
            if held_views is None:
                raise
            held_views.append({
                "element_id": None,
                "category": "arch_view",
                "storey_id": f1_view["view_id"],
                "reason_code": "alignment_gate_failed",
                "evidence_summary": {
                    "view_id": f1_view["view_id"],
                    "title": f1_view.get("title_text") or f1_view.get("storey_name"),
                    "error": str(exc),
                },
            })

    for v in views:
        vid = v["view_id"]
        if vid in frames or (f1_view is not None and vid == f1_view["view_id"] and f1_frame is None):
            continue
        try:
            frames[vid] = align_floor_view(doc, v, spec, reference_frame=f1_frame)
        except InvalidGeometryError as exc:
            if held_views is None:
                raise
            held_views.append({
                "element_id": None,
                "category": "arch_view",
                "storey_id": vid,
                "reason_code": "alignment_gate_failed",
                "evidence_summary": {
                    "view_id": vid,
                    "title": v.get("title_text") or v.get("storey_name"),
                    "error": str(exc),
                },
            })
    return frames
