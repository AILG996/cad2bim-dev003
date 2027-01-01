"""P18 楼梯、平台与栏杆。只按建筑平面、剖面和栏杆详图取值。"""

from math import ceil, hypot
import re

from cad2bim.geo.column_sections import require
from cad2bim.geo.storey_helpers import ordered_arch_storeys

STAIR_LAYER = "0A-E-STRS"
RAIL_LAYER = "0A-E-STRS-RAIL"
TEXT_LAYER = "0A-A-TEXT"
_STAIR_LAYER_RE = re.compile(r"STRS|STAIR|S_E_STAIR|A-Strs|楼梯", re.I)
_RAIL_LAYER_RE = re.compile(r"RAIL|HANDRAIL|GUARD|BARR|栏杆|扶手|无障碍扶手", re.I)
_TEXT_LAYER_RE = re.compile(r"TEXT|ANNO|ELEV|LEVEL|标高|文字", re.I)
_SKIP_LAYER_RE = re.compile(r"DIM|NOTE|标注|尺寸", re.I)
SOUTH_BAND = (6720.0, 7860.0)
NORTH_BAND = (8820.0, 9960.0)
LANDING_BAND = (7860.0, 8820.0)
EAST_EDGE_MM = 11690.0
TREAD_BASE_MM = 280.0
TREAD_TOL_MM = 20.0
FLIGHT_MIN_LENGTH_MM = 1800.0
FLIGHT_MAX_LENGTH_MM = 3400.0
FLIGHT_WIDTH_TOL_MM = 1.0
RISER_TARGET_MM = 156.0
CLIMB_TOL_MM = 3.0
SLAB_MM = 120.0
RAIL_POST_MM = 1000.0
STAIR_RAIL_MM = 900.0
TERRACE_RAIL_MM = 1200.0
TERRACE_PANEL_GAP_MM = 100.0


def _is_stair_layer(name: str) -> bool:
    s = str(name or "")
    return s == STAIR_LAYER or (bool(_STAIR_LAYER_RE.search(s)) and not _RAIL_LAYER_RE.search(s) and not _SKIP_LAYER_RE.search(s))


def _is_rail_layer(name: str) -> bool:
    s = str(name or "")
    return s == RAIL_LAYER or (bool(_RAIL_LAYER_RE.search(s)) and not _SKIP_LAYER_RE.search(s))


def _is_text_layer(name: str) -> bool:
    s = str(name or "")
    return s == TEXT_LAYER or (bool(_TEXT_LAYER_RE.search(s)) and not _SKIP_LAYER_RE.search(s))


def transform(matrix, point):
    x, y = point[0], point[1]
    return [
        matrix[0][0] * x + matrix[0][1] * y + matrix[0][2],
        matrix[1][0] * x + matrix[1][1] * y + matrix[1][2],
    ]


def local_row(row, matrix):
    box = row["bbox_mm"]
    corners = [
        transform(matrix, [box[0], box[1]]),
        transform(matrix, [box[2], box[1]]),
        transform(matrix, [box[2], box[3]]),
        transform(matrix, [box[0], box[3]]),
    ]
    xs = [point[0] for point in corners]
    ys = [point[1] for point in corners]
    item = dict(
        row,
        bbox_mm=[min(xs), min(ys), max(xs), max(ys)],
        paths_mm=[[transform(matrix, point) for point in path] for path in row.get("paths_mm") or []],
    )
    if row.get("anchor_mm"):
        item["anchor_mm"] = transform(matrix, row["anchor_mm"])
    return item


def view_rows(rows, frame, matrix):
    x0, y0, x1, y1 = frame
    return [
        local_row(row, matrix)
        for row in rows
        if x0 <= row["bbox_mm"][0] <= x1 and y0 <= row["bbox_mm"][1] <= y1
    ]


def tread_positions(rows, band, *, east_edge_mm=None):
    """踏面竖线：只取梯段宽度内的短竖线，排除平台东边线。"""
    y0, y1 = band
    limit_x = EAST_EDGE_MM if east_edge_mm is None else east_edge_mm
    values = []
    for row in rows:
        if not _is_stair_layer(row.get("layer")) or row.get("type") != "LINE":
            continue
        box = row["bbox_mm"]
        center = (box[1] + box[3]) / 2
        if not (y0 <= center <= y1):
            continue
        if abs(box[2] - box[0]) > 1:
            continue
        length = box[3] - box[1]
        if not (y1 - y0 - FLIGHT_WIDTH_TOL_MM <= length <= y1 - y0 + FLIGHT_WIDTH_TOL_MM):
            continue
        if limit_x is not None and box[0] >= limit_x - FLIGHT_WIDTH_TOL_MM:
            continue
        values.append(round(box[0], 3))
    return sorted(set(values))


def _cluster_tread_bands(rows):
    """从楼梯层平行短竖线自动聚类梯段带（零 001 绝对坐标依赖）。"""
    groups: list[tuple[float, float, list[float]]] = []
    for row in rows:
        if not _is_stair_layer(row.get("layer")) or row.get("type") != "LINE":
            continue
        box = row["bbox_mm"]
        if abs(box[2] - box[0]) > 1:
            continue
        length = box[3] - box[1]
        if not (800.0 <= length <= 2200.0):
            continue
        y0, y1, x = round(box[1], 1), round(box[3], 1), round(box[0], 3)
        matched = False
        for i, (gy0, gy1, xs) in enumerate(groups):
            if abs(gy0 - y0) <= 20.0 and abs(gy1 - y1) <= 20.0:
                xs.append(x)
                groups[i] = (gy0, gy1, xs)
                matched = True
                break
        if not matched:
            groups.append((y0, y1, [x]))
    valid = []
    for y0, y1, raw_xs in groups:
        xs = sorted(set(raw_xs))
        # 按 X 间距拆分独立梯跑（排除同 Y 带上的平台端边线）
        runs: list[list[float]] = []
        for x in xs:
            if not runs or (x - runs[-1][-1]) > 3.2 * TREAD_BASE_MM:
                runs.append([x])
            else:
                runs[-1].append(x)
        for run in runs:
            if len(run) >= 3 and FLIGHT_MIN_LENGTH_MM <= (run[-1] - run[0]) <= FLIGHT_MAX_LENGTH_MM:
                steps = [round(run[k + 1] - run[k], 3) for k in range(len(run) - 1)]
                if all(
                    any(abs(step - count * TREAD_BASE_MM) <= TREAD_TOL_MM for count in (1, 2, 3))
                    for step in steps
                ):
                    valid.append((y0, y1, run))
    valid.sort(key=lambda item: (item[0], item[2][0]))
    return valid


def _detect_landing_edge(rows, lower, upper):
    """在两梯段间中空带内探测平台外端边线（无显式端线时按梯宽估算）。"""
    gap_y0 = min(lower["y1_mm"], upper["y1_mm"])
    gap_y1 = max(lower["y0_mm"], upper["y0_mm"])
    x_right = max(lower["x1_mm"], upper["x1_mm"])
    edges = []
    for row in rows:
        if not _is_stair_layer(row.get("layer")) or row.get("type") != "LINE":
            continue
        box = row["bbox_mm"]
        if abs(box[2] - box[0]) > 1:
            continue
        if box[0] > x_right + 400.0 and box[0] <= x_right + 3000.0:
            if box[3] >= gap_y0 and box[1] <= gap_y1:
                edges.append(round(box[0], 3))
    if edges:
        return min(edges)
    return round(x_right + max(lower["width_mm"], upper["width_mm"]), 3)


def flight(rows, band, name, *, east_edge_mm=None):
    xs = tread_positions(rows, band, east_edge_mm=east_edge_mm)
    require(len(xs) >= 3, "梯段踏面不足 " + name)
    x0, x1 = min(xs), max(xs)
    run = x1 - x0
    require(FLIGHT_MIN_LENGTH_MM <= run <= FLIGHT_MAX_LENGTH_MM, "梯段长度异常 " + name)
    steps = [round(xs[index + 1] - xs[index], 3) for index in range(len(xs) - 1)]
    require(
        all(
            any(abs(step - count * TREAD_BASE_MM) <= TREAD_TOL_MM for count in (1, 2, 3))
            for step in steps
        ),
        "踏面间距异常 " + name,
    )
    return dict(
        name=name,
        x0_mm=x0,
        x1_mm=x1,
        y0_mm=band[0],
        y1_mm=band[1],
        run_mm=round(run, 3),
        width_mm=round(band[1] - band[0], 3),
        treads=steps,
        visible_treads=len(steps),
    )


def _cluster_vertical_tread_bands(rows):
    """从楼梯层平行短水平线自动聚类竖向梯段带（支持旋转 90° 的双跑楼梯）。"""
    groups: list[tuple[float, float, list[float]]] = []
    for row in rows:
        if not _is_stair_layer(row.get("layer")) or row.get("type") != "LINE":
            continue
        box = row["bbox_mm"]
        if abs(box[3] - box[1]) > 1:
            continue
        length = box[2] - box[0]
        if not (800.0 <= length <= 2200.0):
            continue
        x0, x1, y = round(box[0], 1), round(box[2], 1), round(box[1], 3)
        matched = False
        for i, (gx0, gx1, ys) in enumerate(groups):
            if abs(gx0 - x0) <= 20.0 and abs(gx1 - x1) <= 20.0:
                ys.append(y)
                groups[i] = (gx0, gx1, ys)
                matched = True
                break
        if not matched:
            groups.append((x0, x1, [y]))
    valid = []
    for x0, x1, raw_ys in groups:
        ys = sorted(set(raw_ys))
        runs: list[list[float]] = []
        for y in ys:
            if not runs or (y - runs[-1][-1]) > 3.2 * TREAD_BASE_MM:
                runs.append([y])
            else:
                runs[-1].append(y)
        for run in runs:
            if len(run) >= 3 and FLIGHT_MIN_LENGTH_MM <= (run[-1] - run[0]) <= FLIGHT_MAX_LENGTH_MM:
                steps = [round(run[k + 1] - run[k], 3) for k in range(len(run) - 1)]
                if all(
                    any(abs(step - count * TREAD_BASE_MM) <= TREAD_TOL_MM for count in (1, 2, 3))
                    for step in steps
                ):
                    valid.append((x0, x1, run))
    valid.sort(key=lambda item: (item[0], item[2][0]))
    return valid


def _build_vertical_flight(cl, name):
    x0, x1, ys = cl
    y0, y1 = ys[0], ys[-1]
    steps = [round(ys[k + 1] - ys[k], 3) for k in range(len(ys) - 1)]
    return dict(
        name=name,
        x0_mm=x0,
        x1_mm=x1,
        y0_mm=y0,
        y1_mm=y1,
        run_mm=round(y1 - y0, 3),
        width_mm=round(x1 - x0, 3),
        treads=steps,
        visible_treads=len(steps),
    )


def storey_flights(rows):
    clusters = _cluster_tread_bands(rows)
    if len(clusters) >= 2:
        # 优先选择横向 X 重叠且上下紧邻的一对双跑梯段
        best_pair = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                y0a, y1a, xsa = clusters[i]
                y0b, y1b, xsb = clusters[j]
                gap = y0b - y1a
                if 200.0 <= gap <= 2500.0:
                    ov = min(xsa[-1], xsb[-1]) - max(xsa[0], xsb[0])
                    if ov >= 1000.0:
                        score = (-abs(gap - 960.0), ov)
                        if best_pair is None or score > best_pair[0]:
                            best_pair = (score, clusters[i], clusters[j])
        if best_pair is not None:
            _, s_cl, n_cl = best_pair
            south = flight(rows, (s_cl[0], s_cl[1]), "south", east_edge_mm=s_cl[2][-1] + 50.0)
            north = flight(rows, (n_cl[0], n_cl[1]), "north", east_edge_mm=n_cl[2][-1] + 50.0)
            return dict(
                south=south,
                north=north,
                landing_edge_mm=_detect_landing_edge(rows, south, north),
                orientation="horizontal",
            )
    v_clusters = _cluster_vertical_tread_bands(rows)
    if len(v_clusters) >= 2:
        best_v = None
        for i in range(len(v_clusters)):
            for j in range(i + 1, len(v_clusters)):
                x0a, x1a, ysa = v_clusters[i]
                x0b, x1b, ysb = v_clusters[j]
                gap = x0b - x1a
                if 0.0 <= gap <= 2500.0:
                    ov = min(ysa[-1], ysb[-1]) - max(ysa[0], ysb[0])
                    if ov >= 1000.0:
                        score = (-abs(gap - 960.0), ov)
                        if best_v is None or score > best_v[0]:
                            best_v = (score, v_clusters[i], v_clusters[j])
        if best_v is not None:
            _, w_cl, e_cl = best_v
            south = _build_vertical_flight(w_cl, "south")
            north = _build_vertical_flight(e_cl, "north")
            y_top = max(south["y1_mm"], north["y1_mm"])
            edges = [
                round(r["bbox_mm"][1], 3)
                for r in rows
                if _is_stair_layer(r.get("layer"))
                and r.get("type") == "LINE"
                and abs(r["bbox_mm"][3] - r["bbox_mm"][1]) <= 1
                and y_top + 400.0 < r["bbox_mm"][1] <= y_top + 3000.0
            ]
            return dict(
                south=south,
                north=north,
                landing_edge_mm=min(edges) if edges else round(y_top + max(south["width_mm"], north["width_mm"]), 3),
                orientation="vertical",
            )
    return dict(
        south=flight(rows, SOUTH_BAND, "south"),
        north=flight(rows, NORTH_BAND, "north"),
    )


def landing_rect(lower, upper, *, east_edge_mm=None):
    x0 = min(lower["x1_mm"], upper["x1_mm"])
    x1 = EAST_EDGE_MM if east_edge_mm is None else float(east_edge_mm)
    if all(k in lower and k in upper for k in ("y0_mm", "y1_mm")):
        y0 = min(lower["y1_mm"], upper["y1_mm"])
        y1 = max(lower["y0_mm"], upper["y0_mm"])
        if y1 <= y0:
            y0, y1 = LANDING_BAND
    else:
        y0, y1 = LANDING_BAND
    return dict(
        x0_mm=round(x0, 3),
        x1_mm=round(x1, 3),
        y0_mm=round(y0, 3),
        y1_mm=round(y1, 3),
        width_mm=round(x1 - x0, 3),
        depth_mm=round(y1 - y0, 3),
    )


def level_values(rows, frame):
    x0, y0, x1, y1 = frame
    values = []
    for row in rows:
        if not _is_text_layer(row.get("layer")):
            continue
        box = row["bbox_mm"]
        if not (x0 <= box[0] <= x1 and y0 <= box[1] <= y1):
            continue
        text = str(row.get("text", "")).strip()
        try:
            value = float(text)
        except ValueError:
            continue
        if 0 < value < 30 and abs(value - round(value, 3)) < 1e-9:
            values.append(dict(value_mm=round(value * 1000, 3), text=text, id=row.get("handle")))
    return values


def pick_landing(levels, z0, z1, tol=0.75):
    span = z1 - z0
    require(span > 0, "楼层标高顺序不对")
    found = [
        item
        for item in levels
        if z0 + 0.25 * span <= item["value_mm"] <= z0 + tol * span
    ]
    require(found, "剖面缺少半平台标高")
    best = max(found, key=lambda item: item["value_mm"])
    return best


def profile(run, z0, z1, risers, thickness=SLAB_MM):
    """梯段剖面：上缘踏步、下缘斜板，单位 mm。"""
    require(risers >= 2 and z1 > z0, "梯段级数或标高不对")
    rise = (z1 - z0) / risers
    depth = run / risers
    points = [[round(run, 6), round(z1, 6)]]
    for index in range(risers - 1, -1, -1):
        top = z0 + (index + 1) * rise
        points.append([round(index * depth, 6), round(top, 6)])
        points.append([round(index * depth, 6), round(z0 + index * rise, 6)])
    points.append([0.0, round(z0, 6)])
    points.append([0.0, round(z0 - thickness, 6)])
    points.append([round(run, 6), round(z1 - thickness, 6)])
    return dict(
        points=points,
        riser_mm=round(rise, 3),
        tread_mm=round(depth, 3),
        risers=risers,
        area_mm2=round(polygon_area(points), 6),
    )


def polygon_area(points):
    total = 0.0
    for index, point in enumerate(points):
        nxt = points[(index + 1) % len(points)]
        total += point[0] * nxt[1] - nxt[0] * point[1]
    return abs(total) / 2


def stair_flight(identifier, part, x_start, x_end, z0, z1, risers):
    geom = profile(abs(x_end - x_start), z0, z1, risers)
    volume = geom["area_mm2"] * part["width_mm"] / 1_000_000_000
    return dict(
        flight_id=identifier,
        side=part["name"],
        start_mm=[round(x_start, 3), round((part["y0_mm"] + part["y1_mm"]) / 2, 3)],
        end_mm=[round(x_end, 3), round((part["y0_mm"] + part["y1_mm"]) / 2, 3)],
        y0_mm=part["y0_mm"],
        y1_mm=part["y1_mm"],
        width_mm=part["width_mm"],
        run_mm=round(abs(x_end - x_start), 3),
        z_start_mm=round(z0, 3),
        z_end_mm=round(z1, 3),
        risers=risers,
        riser_mm=geom["riser_mm"],
        tread_mm=geom["tread_mm"],
        visible_treads=part["visible_treads"],
        profile_mm=geom["points"],
        area_m2=round(geom["area_mm2"] / 1_000_000, 6),
        volume_m3=round(volume, 6),
    )


def stair_landing(identifier, rect, z_top):
    volume = rect["width_mm"] * rect["depth_mm"] * SLAB_MM / 1_000_000_000
    return dict(
        landing_id=identifier,
        x0_mm=rect["x0_mm"],
        x1_mm=rect["x1_mm"],
        y0_mm=rect["y0_mm"],
        y1_mm=rect["y1_mm"],
        width_mm=rect["width_mm"],
        depth_mm=rect["depth_mm"],
        z_top_mm=round(z_top, 3),
        z_bottom_mm=round(z_top - SLAB_MM, 3),
        thickness_mm=SLAB_MM,
        area_m2=round(rect["width_mm"] * rect["depth_mm"] / 1_000_000, 6),
        volume_m3=round(volume, 6),
    )


def rail_run(identifier, kind, points, tops, height, note):
    require(len(points) == len(tops), "栏杆路径与标高数量不符")
    path = [
        [round(point[0], 3), round(point[1], 3), round(z, 3)]
        for point, z in zip(points, tops)
    ]
    length = 0.0
    for first, second in zip(path, path[1:]):
        length += hypot(
            second[1] - first[1],
            second[2] - first[2],
        )
        length = length  # 平面与竖向长度分开累计
    plan = sum(
        hypot(second[0] - first[0], second[1] - first[1])
        for first, second in zip(path, path[1:])
    )
    rise = sum(abs(second[2] - first[2]) for first, second in zip(path, path[1:]))
    run_length = (plan ** 2 + rise ** 2) ** 0.5
    posts = max(2, int(ceil(plan / RAIL_POST_MM)) + 1)
    return dict(
        rail_id=identifier,
        kind=kind,
        path=path,
        z_bottom_mm=round(min(tops) - height, 3),
        z_top_mm=round(max(tops), 3),
        height_mm=round(height, 3),
        plan_length_mm=round(plan, 3),
        length_mm=round(run_length, 3),
        posts=posts,
        note=note,
    )


def stair_rails(stair_id, lower, upper, landing, levels):
    z0, z1, z2 = levels
    height = STAIR_RAIL_MM
    runs = []
    runs.append(
        rail_run(
            stair_id + "-R1",
            "stair_handrail",
            [[lower["start_mm"][0], lower["y0_mm"]], [lower["end_mm"][0], lower["y0_mm"]]],
            [z0 + height, z1 + height],
            height,
            "下跑靠楼梯井一侧，扶手顶随踏步升高 900 mm",
        )
    )
    runs.append(
        rail_run(
            stair_id + "-R2",
            "stair_handrail",
            [[upper["start_mm"][0], upper["y1_mm"]], [upper["end_mm"][0], upper["y1_mm"]]],
            [z1 + height, z2 + height],
            height,
            "上跑靠楼梯井一侧，扶手顶随踏步升高 900 mm",
        )
    )
    runs.append(
        rail_run(
            stair_id + "-R3",
            "stair_handrail",
            [[landing["x0_mm"], landing["y0_mm"]], [landing["x0_mm"], landing["y1_mm"]]],
            [z1 + height, z1 + height],
            height,
            "半平台临空边水平扶手，顶 +900 mm",
        )
    )
    return runs


def terrace_rails(rows, base, *, storey_id=None, id_prefix="TR", min_points=3, min_length_mm=500.0):
    paths = []
    for row in rows:
        if not _is_rail_layer(row.get("layer")):
            continue
        if row.get("type") == "HATCH":
            continue
        for path in row.get("paths_mm") or []:
            points = [[round(point[0], 3), round(point[1], 3)] for point in path]
            if len(points) >= 2 and points[0] == points[-1]:
                points = points[:-1]
            if len(points) < min_points:
                continue
            if max(abs(point[0]) for point in points) < 1 and max(abs(point[1]) for point in points) < 1:
                continue
            seg_len = sum(hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))
            if seg_len < min_length_mm:
                continue
            paths.append(points)
    groups: list[list[list[list[float]]]] = []
    for points in paths:
        for group in groups:
            ref = group[0]
            if len(ref) == len(points) and all(
                abs(a[0] - b[0]) <= 100 and abs(a[1] - b[1]) <= 100
                for a, b in zip(ref, points)
            ):
                group.append(points)
                break
        else:
            groups.append([points])
    merged = [min(group, key=lambda item: sum(abs(value) for point in item for value in point)) for group in groups]
    runs = []
    for number, points in enumerate(merged, 1):
        rr = rail_run(
            f"{id_prefix}{number:02d}",
            "terrace_guard",
            points,
            [base + TERRACE_RAIL_MM] * len(points),
            TERRACE_RAIL_MM,
            "露台/阳台栏杆，顶 +1200 mm，按建筑说明第 12 条",
        )
        if storey_id is not None:
            rr["storey_id"] = storey_id
        runs.append(rr)
    return runs


def build(
    storeys,
    section,
    floors,
    f2_rows,
    *,
    stair_pairs=None,
    turn_risers=None,
    terrace_storey=None,
):
    """按有效楼层顺序构建相邻层楼梯与露台栏杆；未指定参数时自动由 floors 推导。"""
    zones = {row["storey_id"]: row["arch_finish_z_mm"] for row in floors}
    ordered = [sid for sid in ordered_arch_storeys(floors) if sid in zones]
    if stair_pairs is not None:
        required_sids = []
        for low_sid, high_sid in stair_pairs:
            for sid in (low_sid, high_sid):
                if sid not in required_sids:
                    required_sids.append(sid)
    else:
        required_sids = [sid for sid in ordered if sid not in ("ATTIC", "RF", "BASE")]
    missing = [sid for sid in required_sids if sid not in storeys]
    require(
        len(required_sids) >= 2 and not missing,
        f"缺少楼层平面: 需 {'/'.join(required_sids)}，缺 {'/'.join(missing)}",
    )
    require(
        all(zones.get(sid) is not None for sid in required_sids),
        "楼层标高不全",
    )
    pairs = (
        list(stair_pairs)
        if stair_pairs is not None
        else [(required_sids[i], required_sids[i + 1]) for i in range(len(required_sids) - 1)]
    )
    turn_map = dict(turn_risers or {})
    stairs = []
    rails = []
    for idx, (lower_sid, upper_sid) in enumerate(pairs, 1):
        stair_id = f"ST{idx:02d}"
        turn_count = turn_map.get(stair_id, turn_map.get((lower_sid, upper_sid), 4 if idx == 1 else 3))
        lower_floor = zones[lower_sid]
        upper_floor = zones[upper_sid]
        landing = pick_landing(section, lower_floor, upper_floor)
        low = storeys[lower_sid]["north"]
        high = storeys[upper_sid]["south"]
        risers_low = max(2, round((landing["value_mm"] - lower_floor) / RISER_TARGET_MM))
        risers_high = max(2, round((upper_floor - landing["value_mm"]) / RISER_TARGET_MM))
        lower = stair_flight(
            stair_id + "-F1",
            low,
            low["x0_mm"],
            low["x1_mm"],
            lower_floor,
            landing["value_mm"],
            risers_low,
        )
        upper = stair_flight(
            stair_id + "-F2",
            high,
            high["x1_mm"],
            high["x0_mm"],
            landing["value_mm"],
            upper_floor,
            risers_high,
        )
        rect = landing_rect(
            low,
            high,
            east_edge_mm=storeys[lower_sid].get("landing_edge_mm"),
        )
        slab = stair_landing(stair_id + "-L1", rect, landing["value_mm"])
        runs = stair_rails(stair_id, lower, upper, slab, (lower_floor, landing["value_mm"], upper_floor))
        for rr in runs:
            rr["storey_id"] = upper_sid
        stairs.append(
            dict(
                stair_id=stair_id,
                lower_storey=lower_sid,
                upper_storey=upper_sid,
                z_bottom_mm=lower_floor,
                z_top_mm=upper_floor,
                landing_level_mm=landing["value_mm"],
                landing_evidence=landing["id"],
                turn_level_mm=round(landing["value_mm"] - turn_count * RISER_TARGET_MM, 3),
                risers=risers_low + risers_high,
                riser_mm=round((upper_floor - lower_floor) / (risers_low + risers_high), 3),
                flights=[lower, upper],
                landing=slab,
                rails=runs,
                volume_m3=round(
                    sum(item["volume_m3"] for item in (lower, upper)) + slab["volume_m3"], 6
                ),
                warnings=[
                    "图面东侧转向踏步并入下跑，半平台取剖面建筑标高",
                ],
            )
        )
        rails.extend(runs)
    t_sid = terrace_storey if terrace_storey is not None else required_sids[1]
    terrace = terrace_rails(f2_rows, zones[t_sid], storey_id=t_sid)
    rails.extend(terrace)
    summary = dict(
        stairs=len(stairs),
        flights=sum(len(stair["flights"]) for stair in stairs),
        landings=len(stairs),
        stair_rails=sum(1 for rail in rails if rail["kind"] == "stair_handrail"),
        terrace_rails=sum(1 for rail in rails if rail["kind"] == "terrace_guard"),
        risers=sum(stair["risers"] for stair in stairs),
        volume_m3=round(sum(stair["volume_m3"] for stair in stairs), 6),
        rail_length_mm=round(sum(rail["length_mm"] for rail in rails), 3),
        stair_ids=[stair["stair_id"] for stair in stairs],
        rail_ids=[rail["rail_id"] for rail in rails],
    )
    return stairs, rails, summary, terrace


def demos():
    return [
        dict(
            id="D1",
            title="一层至二层下跑",
            expect=dict(risers=15, landing_mm=2340, run_mm=2520, riser_mm=156),
            note="半平台取剖面 2.340，下跑 15 级，上跑 10 级，共 25 级。",
        ),
        dict(
            id="D2",
            title="二层至三层半平台",
            expect=dict(risers=12, landing_mm=5786, run_mm=2520, riser_mm=157.143),
            note="半平台取剖面 5.786，下跑 12 级，上跑 9 级，共 21 级。",
        ),
        dict(
            id="D3",
            title="二层露台栏杆",
            expect=dict(height_mm=1200, top_mm=5100, note="建筑说明第 12 条"),
            note="栏杆顶 = 二层完成面 3900 + 1200 = 5100 mm。",
        ),
    ]
