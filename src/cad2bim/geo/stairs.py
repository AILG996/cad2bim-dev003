"""P18 楼梯、平台与栏杆。只按建筑平面、剖面和栏杆详图取值。"""

from math import ceil, hypot

from cad2bim.geo.column_sections import require

STAIR_LAYER = "0A-E-STRS"
RAIL_LAYER = "0A-E-STRS-RAIL"
TEXT_LAYER = "0A-A-TEXT"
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


def tread_positions(rows, band):
    """踏面竖线：只取梯段宽度内的短竖线，排除平台东边线。"""
    y0, y1 = band
    values = []
    for row in rows:
        if row.get("layer") != STAIR_LAYER or row.get("type") != "LINE":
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
        if box[0] >= EAST_EDGE_MM - FLIGHT_WIDTH_TOL_MM:
            continue
        values.append(round(box[0], 3))
    return sorted(set(values))


def flight(rows, band, name):
    xs = tread_positions(rows, band)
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


def storey_flights(rows):
    return dict(
        south=flight(rows, SOUTH_BAND, "south"),
        north=flight(rows, NORTH_BAND, "north"),
    )


def landing_rect(lower, upper):
    x0 = min(lower["x1_mm"], upper["x1_mm"])
    return dict(
        x0_mm=round(x0, 3),
        x1_mm=EAST_EDGE_MM,
        y0_mm=LANDING_BAND[0],
        y1_mm=LANDING_BAND[1],
        width_mm=round(EAST_EDGE_MM - x0, 3),
        depth_mm=round(LANDING_BAND[1] - LANDING_BAND[0], 3),
    )


def level_values(rows, frame):
    x0, y0, x1, y1 = frame
    values = []
    for row in rows:
        if row.get("layer") != TEXT_LAYER:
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


def terrace_rails(rows, base):
    paths = []
    for row in rows:
        if row.get("layer") != RAIL_LAYER:
            continue
        for path in row.get("paths_mm") or []:
            points = [[round(point[0], 3), round(point[1], 3)] for point in path]
            if len(points) < 3:
                continue
            if points[0] == points[-1]:
                points = points[:-1]
            if len(points) < 3:
                continue
            if max(abs(point[0]) for point in points) < 1:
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
        runs.append(
            rail_run(
                f"TR{number:02d}",
                "terrace_guard",
                points,
                [base + TERRACE_RAIL_MM] * len(points),
                TERRACE_RAIL_MM,
                "露台/阳台栏杆，顶 +1200 mm，按建筑说明第 12 条",
            )
        )
    return runs


def build(storeys, section, floors, f2_rows):
    """storeys: F1/F2/F3 的局部梯段；section: 剖面半平台候选。"""
    require({"F1", "F2", "F3"} <= set(storeys), "缺少 F1/F2/F3 平面")
    zones = {row["storey_id"]: row["arch_finish_z_mm"] for row in floors}
    require(zones.get("F1") == 0 and zones.get("F2") and zones.get("F3"), "楼层标高不全")
    stairs = []
    rails = []
    spec = [
        ("ST01", "F1", "F2", 4),
        ("ST02", "F2", "F3", 3),
    ]
    for stair_id, lower_sid, upper_sid, turn_risers in spec:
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
        rect = landing_rect(low, high)
        slab = stair_landing(stair_id + "-L1", rect, landing["value_mm"])
        runs = stair_rails(stair_id, lower, upper, slab, (lower_floor, landing["value_mm"], upper_floor))
        stairs.append(
            dict(
                stair_id=stair_id,
                lower_storey=lower_sid,
                upper_storey=upper_sid,
                z_bottom_mm=lower_floor,
                z_top_mm=upper_floor,
                landing_level_mm=landing["value_mm"],
                landing_evidence=landing["id"],
                turn_level_mm=round(landing["value_mm"] - turn_risers * RISER_TARGET_MM, 3),
                risers=risers_low + risers_high,
                riser_mm=round((upper_floor - lower_floor) / (risers_low + risers_high), 3),
                flights=[lower, upper],
                landing=slab,
                rails=runs,
                volume_m3=round(
                    sum(item["volume_m3"] for item in (lower, upper)) + slab["volume_m3"], 6
                ),
                warnings=[
                    "图面东侧 3–4 道转向踏步并入下跑，半平台取剖面建筑标高",
                ],
            )
        )
        rails.extend(runs)
    terrace = terrace_rails(f2_rows, zones["F2"])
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
