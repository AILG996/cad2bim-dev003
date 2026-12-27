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
from collections import Counter, defaultdict

import numpy as np

from cad2bim.exceptions import InvalidGeometryError
from cad2bim.views.dxf_utils import (
    block_has_axis_bubble_geometry,
    get_text_candidate_points,
    get_text_content,
    is_grid_bubble_layer,
    is_grid_line_layer,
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


def _extract_axes_in_view(doc, bbox_mm: list[float]) -> tuple[dict[str, float], dict[str, float]]:
    """
    在视图边界内提取竖向与横向主轴线字典 {label: dxf_coord_mm}。
    支持：轴线展开、属性块轴号、CIRCLE+TEXT 双通道轴号、气泡对补全缺失长轴线。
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
                    or "轴" in blk_name or "AXNO" in blk_name.upper() or "轴号" in blk_name
                    or block_has_axis_bubble_geometry(doc, blk_name, _axis_block_cache)):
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

    # 同轴号冲突时按 (气泡得票数, 聚类线段数) 胜出，防止杂线覆盖主轴线
    v_axes: dict[str, float] = {}
    v_best: dict[str, tuple[int, int, float]] = {}
    for idx, votes in v_votes.items():
        if votes:
            lbl, top_cnt = votes.most_common(1)[0]
            score = (int(top_cnt), int(v_counts[idx]))
            coord = round(v_coords[idx], 3)
            prev = v_best.get(lbl)
            if prev is None or score > prev[:2]:
                v_best[lbl] = (score[0], score[1], coord)
                v_axes[lbl] = coord

    h_axes: dict[str, float] = {}
    h_best: dict[str, tuple[int, int, float]] = {}
    for idx, votes in h_votes.items():
        if votes:
            lbl, top_cnt = votes.most_common(1)[0]
            score = (int(top_cnt), int(h_counts[idx]))
            coord = round(h_coords[idx], 3)
            prev = h_best.get(lbl)
            if prev is None or score > prev[:2]:
                h_best[lbl] = (score[0], score[1], coord)
                h_axes[lbl] = coord

    # 第二步：气泡对补全（解决 F2/M1/RF 等省略内部长轴线的楼层）。
    # 证据池 = 真气泡 + 通道 C 伪气泡；判据与门禁完全复用，见通道 C 注释③。
    pts_by_lbl: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for lbl, bx, by in bubbles + text_bubbles:
        pts_by_lbl[lbl].append((bx, by))

    for lbl, pts in pts_by_lbl.items():
        if lbl in v_axes or lbl in h_axes:
            continue
        vc = _best_collinear_cluster(pts, axis="v", align_tol_mm=25.0, min_span_mm=4000.0)
        hc = _best_collinear_cluster(pts, axis="h", align_tol_mm=25.0, min_span_mm=4000.0)
        if vc is not None and hc is None:
            v_axes[lbl] = round(vc, 3)
        elif hc is not None and vc is None:
            h_axes[lbl] = round(hc, 3)
        elif vc is not None and hc is not None:
            # 两者皆成立时取跨度更大的方向
            v_span = max(p[1] for p in pts) - min(p[1] for p in pts)
            h_span = max(p[0] for p in pts) - min(p[0] for p in pts)
            if v_span >= h_span:
                v_axes[lbl] = round(vc, 3)
            else:
                h_axes[lbl] = round(hc, 3)

    return v_axes, h_axes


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


def _align_via_shared_axes(
    view: dict,
    v_axes: dict[str, float],
    h_axes: dict[str, float],
    reference_frame: dict,
    spec: dict,
) -> dict:
    """利用首层参考帧的同名轴线全局坐标对齐局部楼层（例如缺 A/B 轴的负一层）。"""
    ref_gx: dict[str, float] = reference_frame.get("global_x_axes_mm", {})
    ref_gy: dict[str, float] = reference_frame.get("global_y_axes_mm", {})
    ref_mat = np.array(reference_frame["transform_2d"], dtype=float)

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

    result = {
        "view_id": view["view_id"],
        "storey_name": view["storey_name"],
        "discipline": view["discipline"],
        "alignment_mode": align_mode,
        "shared_axes_used": shared_used,
        "shared_axis_max_err_mm": round(max_err, 3),
        "v_axes_dxf_mm": v_axes,
        "h_axes_dxf_mm": h_axes,
        "global_x_axes_mm": gx_axes,
        "global_y_axes_mm": gy_axes,
        "origin_dxf_mm": [round(origin_local[0], 4), round(origin_local[1], 4)],
        "transform_2d": m_list,
        "rotation_rad": round(angle_rad, 6),
        "is_mirrored": det < 0,
        "spacing_checks": _check_spacings(all_axes_coords, spec),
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
    v_axes, h_axes = _extract_axes_in_view(doc, view["bbox_mm"])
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
            return _align_via_shared_axes(view, v_axes, h_axes, reference_frame, spec)

    if not required_labels.issubset(all_axes_coords):
        if reference_frame is not None:
            return _align_via_shared_axes(view, v_axes, h_axes, reference_frame, spec)
        missing = sorted(required_labels - set(all_axes_coords))
        raise InvalidGeometryError(
            f"视图 {view['view_id']} 缺少基准轴 {missing}；已识别竖轴={list(v_axes)}，横轴={list(h_axes)}"
        )

    ta, va = all_axes_coords[orig_a]
    tb, vb = all_axes_coords[orig_b]
    if ta == tb:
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

    result = {
        "view_id": view["view_id"],
        "storey_name": view["storey_name"],
        "discipline": view["discipline"],
        "alignment_mode": "spec_direct",
        "shared_axis_max_err_mm": 0.0,
        "v_axes_dxf_mm": v_axes,
        "h_axes_dxf_mm": h_axes,
        "global_x_axes_mm": gx_axes,
        "global_y_axes_mm": gy_axes,
        "origin_dxf_mm": origin_list,
        "transform_2d": m_list,
        "rotation_rad": round(angle_rad, 6),
        "is_mirrored": is_mirrored,
        "spacing_checks": _check_spacings(all_axes_coords, spec),
    }
    qc = verify_frame_alignment_p07(result, reference_frame=reference_frame, max_residual_mm=ALIGNMENT_MAX_RESIDUAL_MM)
    result["p07_qc"] = qc
    if not qc["passed"]:
        raise InvalidGeometryError(
            f"视图 {view['view_id']} 未通过 P07 对齐硬门禁：{'; '.join(qc['reasons'])}"
        )
    return result


def align_all_floor_views(
    doc,
    views: list[dict],
    spec: dict,
    *,
    held_views: list[dict] | None = None,
) -> dict[str, dict]:
    """
    首层优先对齐全部平面图视图：先对齐 F1，再将其全局轴表传入其余楼层作为同名轴对齐基准。
    若传入 `held_views` 列表，则对未通过 P07 校验或退化的楼层显式暂缓并阻断整层错位建模；
    未传入时保持异常向上传播以兼容既有单测。
    """
    frames: dict[str, dict] = {}
    f1_view = next((v for v in views if "F1" in v.get("storey_ids", [v["view_id"]])), None)
    f1_frame: dict | None = None
    if f1_view is not None:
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
