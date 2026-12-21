"""用同名轴交点对齐毫米平面。留出点只参与独立检查。"""

from collections import Counter
from math import atan2, degrees, dist
from itertools import combinations

import numpy as np

LIMIT = 10.0
ROUNDTRIP = 1e-6
RULES = dict(
    max_residual_mm=LIMIT,
    roundtrip_exclusive_mm=ROUNDTRIP,
    min_holdout=3,
    offset_mm=[20, 0],
    direction="变换后源点减目标点",
    transform="二维刚体，列向量，禁止反射与缩放",
)


def points(view):
    found = {}
    for row in view["intersections"]:
        key = tuple(row["labels"])
        xy = row["point_mm"]
        if (
            len(key) != 2
            or not all(isinstance(v, str) and v for v in key)
            or len(xy) != 2
            or not np.isfinite(xy).all()
        ):
            raise ValueError("轴号或交点坐标异常")
        if key in found:
            raise ValueError("同一视图存在重名交点 " + "×".join(key))
        found[key] = xy
    return found


def apply(matrix, xy):
    return (np.asarray(matrix) @ [*xy, 1])[:2].tolist()


def matrix_of(r, t):
    matrix = np.eye(3)
    matrix[:2, :2], matrix[:2, 2] = r, t
    return matrix


def spans(xy):
    if len(xy) < 3:
        return False
    s = np.linalg.svd(xy - xy.mean(axis=0), compute_uv=False)
    return bool(s[1] > max(1e-6, s[0] * 1e-8))


def select_fit(target):
    """先固定覆盖范围大的三角形。必要时只按几何分布换点，禁止按复核误差择优。"""
    if len(target) < 3:
        return []
    vec = target - target[0]
    j = int(np.argmax(np.sum(vec**2, axis=1)))
    k = int(np.argmax(np.abs(vec[:, 0] * vec[j, 1] - vec[:, 1] * vec[j, 0])))
    fit = [0, j, k]
    if len(set(fit)) != 3 or not spans(target[fit]):
        return []
    if len(target) >= 6 and not spans(np.delete(target, fit, axis=0)):
        for pair in combinations(fit, 2):
            for i in range(len(target)):
                test = [*pair, i]
                if i not in fit and spans(target[test]) and spans(np.delete(target, test, axis=0)):
                    return test
    return fit


def check_points(rows, offset=(0.0, 0.0)):
    """固定矩阵与分组，错位只加到留出组的已变换坐标。"""
    errors = []
    for row in rows:
        if row["role"] != "留出":
            continue
        delta = [x + y - z for x, y, z in zip(row["transformed_mm"], offset, row["target_mm"])]
        errors.append(dict(labels=row["labels"], delta_mm=delta, error_mm=dist(delta, [0, 0])))
    worst = max(errors, key=lambda e: e["error_mm"], default=None)
    return dict(
        offset_mm=list(offset),
        worst=worst,
        holdout_residual_mm=worst["error_mm"] if worst else None,
        alarm=bool(worst and worst["error_mm"] > LIMIT),
    )


def register(source, target):
    """求源图到目标图的正向、逆向矩阵。无解和超差仅供复核。"""
    reasons: list[str] = []
    result: dict = dict(
        source=source["view_id"],
        target=target["view_id"],
        matrix=None,
        inverse=None,
        angle_deg=None,
        fit_max_mm=None,
        holdout_residual_mm=None,
        roundtrip_mm=None,
        worst=None,
        alarm=None,
        injected=None,
        fit_count=0,
        holdout_count=0,
        status="暂缓",
        reasons=reasons,
        rows=[],
    )
    for side, view in (("源图", source), ("目标图", target)):
        if view.get("hold_reason"):
            reasons.append(side + " P06 暂缓 · " + view["hold_reason"])
    if reasons:
        return result
    src, dst = points(source), points(target)
    keys = sorted(src.keys() & dst.keys())
    # 同一个物理点即使挂两个轴号也不能分属两组。
    counts = [Counter(tuple(d[k]) for k in keys) for d in (src, dst)]
    if any(n > 1 for c in counts for n in c.values()):
        reasons.append("证据不足，同一位置有多个轴号")
        return result
    x, y = (np.asarray([p[k] for k in keys], dtype=float) for p in (src, dst))
    fit = select_fit(y)
    test = [i for i in range(len(keys)) if i not in fit]
    result.update(fit_count=len(fit), holdout_count=len(test))
    rows = result["rows"]
    for i, key in enumerate(keys):
        rows.append(
            dict(
                labels=list(key), source_mm=src[key], target_mm=dst[key], role="拟合" if i in fit else "留出"
            )
        )
    if not fit or not spans(x[fit]):
        reasons.append("证据不足，拟合点不足三个或共线")
        return result
    if not spans(y[test]) or not spans(x[test]):
        reasons.append("证据不足，须至少三个不共线的独立留出点")
    a, b = x[fit], y[fit]
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        reasons.append("镜像，禁止反射对齐")
        return result
    shift = cb - rotation @ ca
    matrix = matrix_of(rotation, shift)
    inverse = matrix_of(rotation.T, -rotation.T @ shift)
    for row in rows:
        mapped = apply(matrix, row["source_mm"])
        back = apply(inverse, mapped)
        diff = [v - w for v, w in zip(mapped, row["target_mm"])]
        row.update(
            transformed_mm=mapped,
            delta_mm=diff,
            error_mm=dist(mapped, row["target_mm"]),
            roundtrip_mm=dist(back, row["source_mm"]),
            restored_mm=back,
        )
    fit_max = max(rows[i]["error_mm"] for i in fit)
    restored = max(r["roundtrip_mm"] for r in rows)
    checked = check_points(rows)
    if restored >= ROUNDTRIP:
        reasons.append("正逆还原误差超限")
    if fit_max > LIMIT:
        reasons.append("拟合点超差，查轴号和比例")
    if checked["alarm"]:
        reasons.append("留出点最大偏差超过 10 mm")
    result.update(
        matrix=matrix.tolist(),
        inverse=inverse.tolist(),
        angle_deg=degrees(atan2(rotation[1, 0], rotation[0, 0])),
        fit_max_mm=fit_max,
        roundtrip_mm=restored,
        **checked,
        injected=check_points(rows, RULES["offset_mm"]),
        status="暂缓" if reasons else "通过",
    )
    return result


def origin_frame(view, spec):
    """把首层建筑 WCS 转到题面坐标。正 X 和右手系唯一确定正 Y。"""
    coords = points(view)
    x, y = spec["origin_axes"]
    i, j = spec["pos_x_axes"]
    m, n = spec["pos_y_axes"]
    result: dict = dict(
        view_id=view["view_id"],
        origin_axes=[x, y],
        positive_x=[i, j],
        positive_y=[m, n],
        basis=spec["origin_info"],
        status="暂缓",
        matrix=None,
        notes=[],
    )
    rows = sorted({b for a, b in coords if a == i and (j, b) in coords})
    if view.get("hold_reason") or (x, y) not in coords or not rows:
        result["notes"].append("缺首层原点或正 X 方向交点")
        return result
    origin = np.array(coords[x, y])
    given = spec.get("optional_origin_xy_mm")
    if given and dist(origin, given) > LIMIT:
        result["notes"].append("首层交点与题面坐标不符")
        return result
    row = y if y in rows else rows[0]
    result["x_evidence"] = [[i, row], [j, row]]
    axis = np.subtract(coords[j, row], coords[i, row])
    if np.linalg.norm(axis) < 1e-6:
        result["notes"].append("正 X 方向退化")
        return result
    ex = axis / np.linalg.norm(axis)
    r = np.array([ex, [-ex[1], ex[0]]])
    columns = sorted({a for a, b in coords if b == m and (a, n) in coords})
    col = x if x in columns else (columns[0] if columns else None)
    if col is None:
        result["notes"].append("正 Y 指定轴点不全，按正 X 逆时针 90° 定向，待核指定轴")
    elif (r @ np.subtract(coords[col, n], coords[col, m]))[1] <= 0:
        result["notes"].append("首层正 Y 反向，疑似镜像")
        return result
    result["y_evidence"] = [[col, m], [col, n]] if col else None
    result.update(
        status="通过" if not result["notes"] else "待核方向",
        origin_mm=origin.tolist(),
        matrix=matrix_of(r, -r @ origin).tolist(),
        inverse=matrix_of(r.T, origin).tolist(),
    )
    return result


def demonstration():
    """用已知真值演示旋转、平移、错位与拒绝路径。"""
    src: dict = dict(
        view_id="手算结构",
        intersections=[
            dict(labels=[str(i + 1), "ABC"[j]], point_mm=[1000 * i, 1000 * j])
            for i in range(3)
            for j in range(3)
        ],
    )

    def sample(mode):
        dest: dict = dict(view_id="手算建筑", intersections=[])
        sample_points = src["intersections"]
        if mode == "共线":
            sample_points = [dict(labels=[str(i + 1), "A"], point_mm=[i * 1000, 0]) for i in range(5)] + [
                dict(labels=["1", "B"], point_mm=[0, 1000])
            ]
        for p in sample_points:
            x, y = p["point_mm"]
            if mode == "镜像":
                x = -x
            if mode == "缩放":
                x, y = x * 1.1, y * 1.1
            dest["intersections"].append(dict(labels=p["labels"], point_mm=[4000 - y, 500 + x]))
        stop = 5 if mode == "仅两点" else len(sample_points)
        return register(dict(src, intersections=sample_points[:stop]), dest)

    return {m: sample(m) for m in ["已知旋转", "镜像", "缩放", "仅两点", "共线"]}
