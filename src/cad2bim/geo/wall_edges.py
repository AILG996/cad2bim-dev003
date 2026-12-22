"""P14 全局 XY 毫米双线测量。保留公段，去掉柱内部分，多解不猜。"""

from itertools import combinations
import math

from shapely import LineString, Polygon, STRtree, box, get_coordinates

from cad2bim.geo.column_sections import require

ZERO_MM = 1e-6
TOL_MM = 0.01
MIN_LENGTH_MM = 100.0
MIN_WIDTH_MM = 80.0
MAX_WIDTH_MM = 500.0
PARALLEL_SIN = 1e-8


def segment(points):
    require(
        len(points) == 2
        and all(len(p) == 2 and all(math.isfinite(x) for x in p) for p in points),
        "端点须为两个有限二维坐标",
    )
    return tuple(sorted(tuple(p) for p in points))


def project(a, b):
    """先定方向再投影。返回局部坐标系和公共区间，失败时说明原因。"""
    (p, q), (r, s) = sorted([segment(a), segment(b)])
    length, other = math.dist(p, q), math.dist(r, s)
    if min(length, other) <= ZERO_MM:
        return None, "零长线"
    ux, uy = (q[0] - p[0]) / length, (q[1] - p[1]) / length

    def along(v):
        return (v[0] - p[0]) * ux + (v[1] - p[1]) * uy

    def normal(v):
        return (v[1] - p[1]) * ux - (v[0] - p[0]) * uy

    d1, d2 = normal(r), normal(s)
    if abs(d1 - d2) > min(PARALLEL_SIN * other, TOL_MM) or d1 * d2 < 0:
        return None, "方向不平行"
    start, end = sorted([along(r), along(s)])
    lo, hi = max(0.0, start), min(length, end)
    if hi - lo <= ZERO_MM:
        return None, "没有共同投影"
    if hi - lo < MIN_LENGTH_MM - ZERO_MM:
        return None, "共同投影过短"
    d = (d1 + d2) / 2
    if not MIN_WIDTH_MM - ZERO_MM <= abs(d) <= MAX_WIDTH_MM + ZERO_MM:
        return None, "间距超出筛选范围"
    return (p, ux, uy, d, lo, hi), ""


def interval(local, lo, hi):
    (x, y), ux, uy, d, _, _ = local

    def point(t, k):
        return [round(x + t * ux - k * d * uy, 6), round(y + t * uy + k * d * ux, 6)]

    def line(k):
        return [point(lo, k), point(hi, k)]

    edges = [line(0), line(1)]
    outline = edges[0] + edges[1][::-1]
    return dict(
        thickness_mm=round(abs(d), 6),
        overlap_length_mm=round(hi - lo, 6),
        centerline_mm=line(0.5),
        profile_mm=outline if d > 0 else outline[::-1],
        sides_mm=edges,
    )


def measure_pair(a, b):
    local, _ = project(a, b)
    return None if local is None else interval(local, *local[-2:])


def clear_columns(local, columns):
    """柱与公共带的实交范围映射到纵轴。贴边不扣，贯穿柱会留下两侧。"""
    (x, y), ux, uy, _, lo, hi = local
    band = Polygon(interval(local, lo, hi)["profile_mm"])
    spans = [(lo, hi)]
    cuts = []
    for key, shape in columns:
        overlap = band.intersection(shape)
        if overlap.area <= TOL_MM * TOL_MM:
            continue
        ts = [(a - x) * ux + (b - y) * uy for a, b in get_coordinates(overlap)]
        left, right = min(ts), max(ts)
        # 复量容限不能作为穿柱许可。哪怕侵入不足 0.01 mm，也按实际交段裁切。
        if right - left <= ZERO_MM:
            continue
        cuts.append(
            dict(column_id=key, range_mm=[round(left - lo, 6), round(right - lo, 6)])
        )
        spans = [
            (u, v)
            for a, b in spans
            for u, v in [(a, min(b, left)), (max(a, right), b)]
            if v - u >= MIN_LENGTH_MM - ZERO_MM
        ]
    return [interval(local, *s) for s in spans], cuts


def consolidate(rows):
    """同一填充、同一对支撑直线，合并完全包含的重复描边。保留所有来源。"""
    ordered = sorted(
        rows, key=lambda r: (-r["overlap_length_mm"], r["id"].count(":"), r["id"])
    )
    shapes = [Polygon(row["profile_mm"]) for row in ordered]
    index = STRtree(shapes)
    result = []
    for i, row in enumerate(ordered):

        def duplicate(j):
            other = ordered[j]
            if (
                row["hatches"] != other["hatches"]
                or abs(row["thickness_mm"] - other["thickness_mm"]) > ZERO_MM
            ):
                return False
            return all(
                any(
                    LineString(a).buffer(ZERO_MM).covers(LineString(b))
                    for a in other["sides_mm"]
                )
                for b in row["sides_mm"]
            )

        matches = [
            j
            for j in sorted(index.query(shapes[i]))
            if j < i and duplicate(j) and j in result
        ]
        if len(matches) == 1:
            ordered[matches[0]].setdefault("aliases", []).append(
                dict(
                    id=row["id"], edges=row["edges"], centerline_mm=row["centerline_mm"]
                )
            )
        else:
            result.append(i)
    return [ordered[i] for i in result]


def split_conflicts(rows):
    """互有面积重叠的竞争解释一并挂起，接头处共边仍允许。"""
    shapes = [Polygon(r["profile_mm"]) for r in rows]
    tree = STRtree(shapes)
    clashes: list[list[str]] = [[] for _ in rows]
    for i, a in enumerate(shapes):
        for j in sorted(tree.query(a)):
            if j > i and a.intersection(shapes[j]).area > TOL_MM * TOL_MM:
                clashes[i].append(rows[j]["id"])
                clashes[j].append(rows[i]["id"])
    good, held = [], []
    for row, peers in zip(rows, clashes, strict=True):
        if peers:
            held.append(dict(row, reason="同一区域有多组墙边", conflicts=peers))
        else:
            good.append(row)
    return good, held


def search(edges, columns, hatches, widths, *, brute=False):
    """空间索引只负责召回。厚度说明、同一填充及两边贴合共同决定是否可交付。"""
    require(
        widths and all(MIN_WIDTH_MM <= w <= MAX_WIDTH_MM for w in widths),
        "缺少有效图纸墙厚说明",
    )
    edges = sorted(edges, key=lambda e: e["id"])
    require(len({e["id"] for e in edges}) == len(edges), "原线编号重复")
    lines = [LineString(e["xy_mm"]) for e in edges]
    index = STRtree(lines)
    fills = [p for _, p in hatches]
    fill_index = STRtree(fills)
    buffered = [p.buffer(TOL_MM) for p in fills]

    def nearby():
        for i, line in enumerate(lines):
            x, y, u, v = line.bounds
            pad = MAX_WIDTH_MM + TOL_MM
            for j in sorted(index.query(box(x - pad, y - pad, u + pad, v + pad))):
                if j > i:
                    yield i, int(j)

    candidates = []
    held = []
    rejects = []
    for i, j in combinations(range(len(lines)), 2) if brute else nearby():
        keys = [edges[i]["id"], edges[j]["id"]]
        local, reason = project(edges[i]["xy_mm"], edges[j]["xy_mm"])
        if local is None:
            rejects.append(dict(edges=keys, reason=reason))
            continue
        parts, cuts = clear_columns(local, columns)
        if not parts:
            rejects.append(dict(edges=keys, reason="扣除柱后无足够公共段", cuts=cuts))
        for n, part in enumerate(parts, 1):
            band = Polygon(part["profile_mm"])
            ids = []
            for k in sorted(fill_index.query(band)):
                if buffered[k].covers(band) and all(
                    fills[k].boundary.buffer(TOL_MM).covers(LineString(side))
                    for side in part["sides_mm"]
                ):
                    ids.append(hatches[k][0])
            row = dict(
                part,
                id=f"{keys[0]}+{keys[1]}@{n}",
                edges=keys,
                cuts=cuts,
                hatches=ids,
                original_overlap_mm=round(local[-1] - local[-2], 6),
            )
            if not ids:
                rejects.append(dict(row, reason="无共同填充或边界不贴合"))
            elif len(ids) > 1:
                held.append(dict(row, reason="多份填充同时支持"))
            elif min(abs(part["thickness_mm"] - w) for w in widths) > TOL_MM:
                held.append(dict(row, reason="厚度未获通用说明支持，需查局部标注"))
            else:
                candidates.append(row)
    accepted, ambiguous = split_conflicts(consolidate(candidates))
    return accepted, held + ambiguous, rejects
