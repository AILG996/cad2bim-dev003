"""P17 幕墙分区与去重。只消费 P16 已定位门窗，按立面分格回到平面墙线。"""

from collections import defaultdict
import re

from cad2bim.geo.column_sections import require
from cad2bim.geo.storey_helpers import ordered_arch_storeys, storey_cn_name

FRAME_LAYER = "立面门窗"
GRID_LAYER = "0A-A-GRID"
AXIS_LAYER = "AXIS_TEXT"
_FRAME_LAYER_RE = re.compile(r"立面门窗|CURT|幕墙|MULL|GLAZ|GLASS|WINDOW", re.I)
_GRID_LAYER_RE = re.compile(r"GRID|AXIS|DOTE|轴", re.I)
_AXIS_TEXT_LAYER_RE = re.compile(r"AXIS_TEXT|GRID.*TEXT|AXIS.*IDEN|轴号|轴标", re.I)
_SKIP_LAYER_RE = re.compile(r"DIM|NOTE|IDEN|标注|尺寸", re.I)
MIN_HEIGHT_MM = 2400.0
SILL_TOL_MM = 600.0
STOREY_TOL_MM = 60.0
MERGE_GAP_MM = 1500.0
PLANE_TOL_MM = 1800.0
OVERLAP_RATIO = 0.6
PANEL_MIN_AREA_MM2 = 200_000.0
PANEL_MIN_HEIGHT_MM = 800.0
GRID_MIN_LENGTH_MM = 10_000.0
AXIS_MATCH_MM = 2500.0
FACADE_SOUTH_MM = 1000.0
FACADE_NORTH_MM = 15_580.0
FACADE_WEST_MM = 1000.0
FACADE_EAST_MM = 10_810.0


def _is_grid_layer(name: str) -> bool:
    s = str(name or "")
    return s == GRID_LAYER or (bool(_GRID_LAYER_RE.search(s)) and not _SKIP_LAYER_RE.search(s) and "TEXT" not in s.upper())


def _is_axis_text_layer(name: str) -> bool:
    s = str(name or "")
    return s == AXIS_LAYER or bool(_AXIS_TEXT_LAYER_RE.search(s))


def _is_frame_layer(name: str) -> bool:
    s = str(name or "")
    return s == FRAME_LAYER or (bool(_FRAME_LAYER_RE.search(s)) and not _SKIP_LAYER_RE.search(s))


def derive_facade_bounds(gaps, plan_bounds_mm=None, band_mm: float = 1500.0) -> dict[str, float]:
    """根据当层轴网/缺口外包框动态推导四向立面判定阈值（零 001 绝对坐标依赖）。"""
    xs: list[float] = []
    ys: list[float] = []
    if plan_bounds_mm and len(plan_bounds_mm) == 4:
        x0, y0, x1, y1 = (float(v) for v in plan_bounds_mm)
        xs.extend([x0, x1])
        ys.extend([y0, y1])
    for gap in gaps or []:
        for pt in (gap.get("start") or [], gap.get("end") or []):
            if len(pt) >= 2:
                xs.append(float(pt[0]))
                ys.append(float(pt[1]))
    if not xs or not ys:
        return dict(
            south=FACADE_SOUTH_MM,
            north=FACADE_NORTH_MM,
            west=FACADE_WEST_MM,
            east=FACADE_EAST_MM,
        )
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    dx = max(0.0, x_max - x_min)
    dy = max(0.0, y_max - y_min)
    bx = min(band_mm, dx * 0.25) if dx > 0 else band_mm
    by = min(band_mm, dy * 0.25) if dy > 0 else band_mm
    return dict(
        south=y_min + by,
        north=y_max - by,
        west=x_min + bx,
        east=x_max - bx,
    )


def bbox(row):
    return [float(value) for value in row["bbox_mm"]]


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def contains(outer, inner, tol=2.0):
    return (
        outer[0] - tol <= inner[0]
        and outer[1] - tol <= inner[1]
        and outer[2] + tol >= inner[2]
        and outer[3] + tol >= inner[3]
    )


def inside(box, x0, y0, x1, y1, pad=0.0):
    return (
        x0 - pad <= box[0] <= x1 + pad
        and y0 - pad <= box[1] <= y1 + pad
    )


def horizontal_lines(rows, x0, y0, x1, y1):
    values = []
    for row in rows:
        if not _is_grid_layer(row.get("layer")) or row.get("type") != "LINE":
            continue
        box = bbox(row)
        if not inside(box, x0, y0, x1, y1):
            continue
        if box[2] - box[0] >= GRID_MIN_LENGTH_MM and abs(box[3] - box[1]) < 1:
            values.append(round(box[1], 3))
    return sorted(set(values))


def vertical_lines(rows, x0, y0, x1, y1):
    values = []
    for row in rows:
        if not _is_grid_layer(row.get("layer")) or row.get("type") != "LINE":
            continue
        box = bbox(row)
        if not inside(box, x0, y0, x1, y1):
            continue
        if box[3] - box[1] >= GRID_MIN_LENGTH_MM and abs(box[2] - box[0]) < 1:
            values.append(round(box[0], 3))
    return sorted(set(values))


def halves(rows, frame, *, allow_single=True):
    """一个立面条带里可能叠放多个立面，按水平网格线的空档分开。"""
    x0, y0, x1, y1 = frame
    lines = horizontal_lines(rows, x0, y0, x1, y1)
    require(len(lines) >= 2, "立面水平网格线不足")
    groups = [[lines[0]]]
    for value in lines[1:]:
        if value - groups[-1][-1] > 5000:
            groups.append([value])
        else:
            groups[-1].append(value)
    if allow_single:
        require(len(groups) >= 1, "未找到立面网格组")
    else:
        require(len(groups) == 2, "立面数量不是两个")
    return [
        dict(y0=group[0] - 2000.0, y1=group[-1] + 2000.0, levels=group)
        for group in groups
    ]


def storey_height(floors):
    order = ordered_arch_storeys(floors)
    require(len(order) >= 2, "楼层标高不足两层")
    base = one_floor(floors, order[0])
    upper = one_floor(floors, order[1])
    delta = upper - base
    require(abs(delta) >= 2400, "层高不足")
    return delta


def storey_window(floors, storey_id):
    """返回目标楼层的建筑完成面底标高与层高（通用有序楼层表，兼容 B*/F*）。"""
    order = ordered_arch_storeys(floors)
    require(storey_id in order, "不支持的幕墙楼层 " + str(storey_id))
    idx = order.index(storey_id)
    base = one_floor(floors, storey_id)
    if idx + 1 < len(order):
        upper = one_floor(floors, order[idx + 1])
        delta = upper - base
    elif idx > 0:
        delta = base - one_floor(floors, order[idx - 1])
    else:
        raise ValueError("缺少上层标高 " + str(storey_id))
    require(delta >= 2400, "层高不足 " + storey_id)
    return base, delta


def one_floor(floors, storey_id):
    for row in floors:
        if row.get("storey_id") == storey_id and row.get("arch_finish_z_mm") is not None:
            return float(row["arch_finish_z_mm"])
    raise ValueError("缺少楼层标高 " + storey_id)


def datum(levels, height):
    pairs = [
        (low, high)
        for low, high in zip(levels, levels[1:])
        if abs((high - low) - height) <= 2.0
    ]
    require(len(pairs) == 1, "立面层高线不唯一")
    return pairs[0][0]


def plan_axes(intersections, origin):
    """从平面交点取 1–3 轴与 A–F 轴的局部坐标。"""
    xs: dict[str, list[float]] = defaultdict(list)
    ys: dict[str, list[float]] = defaultdict(list)
    for cross in intersections:
        labels = cross.get("labels") or []
        point = cross.get("point_mm") or []
        if len(labels) != 2 or len(point) != 2:
            continue
        for label, value, axis in (
            (labels[0], point[0], xs),
            (labels[1], point[1], ys),
        ):
            axis[str(label)].append(float(value))
    axes = {}
    for label, values in xs.items():
        axes[label] = round(sorted(values)[len(values) // 2] - origin[0], 6)
    for label, values in ys.items():
        axes[label] = round(sorted(values)[len(values) // 2] - origin[1], 6)
    require(len(axes) >= 6, "平面轴网不足")
    return axes


def axis_labels(rows, frame, half):
    x0, y0, x1, y1 = frame
    low = min(half["levels"]) - 6000.0
    high = min(half["levels"]) - 1500.0
    labels = []
    for row in rows:
        if not _is_axis_text_layer(row.get("layer")):
            continue
        box = bbox(row)
        if x0 <= box[0] <= x1 and low <= box[1] <= high and str(row.get("text", "")).strip():
            labels.append(dict(text=str(row["text"]).strip(), x=box[0], y=box[1]))
    return labels


def fit_axis(labels, grid_x, axes):
    """把立面轴号钉到最近的竖向网格线，再线性换算到平面局部坐标。"""
    pairs = []
    for label in labels:
        text = label["text"]
        if text not in axes:
            continue
        near = [value for value in grid_x if abs(value - label["x"]) <= AXIS_MATCH_MM]
        if not near:
            continue
        x = min(near, key=lambda value: abs(value - label["x"]))
        pairs.append((x, axes[text], text))
    require(len(pairs) >= 2, "立面轴号不足")
    pairs.sort()
    x_avg = sum(item[0] for item in pairs) / len(pairs)
    u_avg = sum(item[1] for item in pairs) / len(pairs)
    numerator = sum((x - x_avg) * (u - u_avg) for x, u, _ in pairs)
    denominator = sum((x - x_avg) ** 2 for x, _, _ in pairs)
    require(denominator > 0, "立面轴号重合")
    slope = numerator / denominator
    intercept = u_avg - slope * x_avg
    require(0.999 <= abs(slope) <= 1.001, "立面比例不是 1:1")
    for x, u, text in pairs:
        require(abs(slope * x + intercept - u) <= 2.0, "轴号与网格线不符 " + text)
    return dict(slope=slope, intercept=intercept, pairs=[
        dict(label=text, x=round(x, 3), u_mm=round(u, 3)) for x, u, text in pairs
    ])


def calibrate(rows, frame, half, axes, height):
    x0, y0, x1, y1 = frame
    grid_x = vertical_lines(rows, x0, half["y0"], x1, half["y1"])
    labels = axis_labels(rows, frame, half)
    fitted = fit_axis(labels, grid_x, axes)
    base_y = datum(half["levels"], height)
    vertical = all(not label["label"].isdigit() for label in fitted["pairs"])
    side = facade_side(vertical, fitted["slope"])
    return dict(
        bbox=[x0, half["y0"], x1, half["y1"]],
        vertical=vertical,
        side=side,
        slope=fitted["slope"],
        intercept=fitted["intercept"],
        datum_y=base_y,
        axis_pairs=fitted["pairs"],
    )


def facade_side(vertical, slope):
    if vertical:
        return "东" if slope > 0 else "西"
    return "南" if slope > 0 else "北"


def unit_of(value, cal):
    return cal["slope"] * value + cal["intercept"]


def z_of(value, cal):
    return value - cal["datum_y"]


def snap(value):
    """图纸立面的 10 mm 级偏差归到 100 mm 模数，超过 30 mm 不动。"""
    nearest = round(value / 100.0) * 100.0
    return nearest if abs(nearest - value) <= 30.0 else value


def frames_in(rows, cal):
    x0, y0, x1, y1 = cal["bbox"]
    return [
        row
        for row in rows
        if _is_frame_layer(row.get("layer"))
        and row.get("closed")
        and x0 <= bbox(row)[0] <= x1
        and y0 <= bbox(row)[1] <= y1
    ]


def leaves(box, candidates):
    children = [
        item for item in candidates if item is not box and contains(box, bbox(item))
    ]
    result = []
    for item in children:
        inner = bbox(item)
        if any(
            other is not item and contains(inner, bbox(other)) and area(bbox(other)) < area(inner)
            for other in children
        ):
            continue
        if area(inner) >= PANEL_MIN_AREA_MM2 and inner[3] - inner[1] >= PANEL_MIN_HEIGHT_MM:
            result.append(item)
    return result


def elevation_units(rows, cal, base, height):
    frames = frames_in(rows, cal)
    tops: list[dict] = []
    for row in sorted(frames, key=lambda item: -area(bbox(item))):
        box = bbox(row)
        if not any(contains(bbox(other), box) for other in tops):
            tops.append(row)
    units = []
    for row in sorted(tops, key=lambda item: (bbox(item)[1], bbox(item)[0])):
        box = bbox(row)
        u0, u1 = sorted((unit_of(box[0], cal), unit_of(box[2], cal)))
        z0, z1 = z_of(box[1], cal), z_of(box[3], cal)
        if abs(z0 - base) <= 50:
            z0 = base
        z0, z1 = snap(z0), snap(z1)
        if z1 - z0 < MIN_HEIGHT_MM:
            continue
        if not (base - SILL_TOL_MM <= z0 <= base + SILL_TOL_MM):
            continue
        if not (base - STOREY_TOL_MM <= z1 <= base + height + STOREY_TOL_MM):
            continue
        panels = []
        for leaf in sorted(leaves(box, frames), key=lambda item: bbox(item)[0]):
            inner = bbox(leaf)
            p0, p1 = sorted((unit_of(inner[0], cal), unit_of(inner[2], cal)))
            q0, q1 = z_of(inner[1], cal), z_of(inner[3], cal)
            panels.append(
                dict(
                    handle=leaf.get("handle") or leaf.get("id"),
                    u0_mm=round(p0, 3),
                    u1_mm=round(p1, 3),
                    z0_mm=round(q0, 3),
                    z1_mm=round(q1, 3),
                    width_mm=round(p1 - p0, 3),
                    height_mm=round(q1 - q0, 3),
                    area_m2=round((p1 - p0) * (q1 - q0) / 1_000_000, 6),
                )
            )
        require(panels, "通高单元没有分格")
        units.append(
            dict(
                handle=row.get("handle") or row.get("id"),
                u0_mm=round(u0, 3),
                u1_mm=round(u1, 3),
                z0_mm=round(z0, 3),
                z1_mm=round(z1, 3),
                width_mm=round(u1 - u0, 3),
                height_mm=round(z1 - z0, 3),
                panels=panels,
            )
        )
    return units


def gap_span(gap, vertical):
    start, end = gap["start"], gap["end"]
    values = sorted((start[1], end[1]) if vertical else (start[0], end[0]))
    return dict(u0=values[0], u1=values[1], center=(values[0] + values[1]) / 2)


def plane_of(gap, vertical):
    return float(gap["start"][0] if vertical else gap["start"][1])


def on_side(gap, vertical, side, bounds=None):
    plane = plane_of(gap, vertical)
    b = bounds or dict(
        south=FACADE_SOUTH_MM,
        north=FACADE_NORTH_MM,
        west=FACADE_WEST_MM,
        east=FACADE_EAST_MM,
    )
    if side == "南":
        return not vertical and plane <= b["south"]
    if side == "北":
        return not vertical and plane >= b["north"]
    if side == "西":
        return vertical and plane <= b["west"]
    if side == "东":
        return vertical and plane >= b["east"]
    return False


def attach_plane(unit, gaps, vertical, side, *, allow_stepped_facade=False, facade_bounds=None):
    b = facade_bounds or derive_facade_bounds(gaps)
    best = None
    width = unit["u1_mm"] - unit["u0_mm"]
    candidates = []
    for gap in gaps:
        line = gap.get("line") or []
        if len(line) != 3:
            continue
        if vertical and abs(line[1]) < 1e-6:
            continue
        if not vertical and abs(line[0]) < 1e-6:
            continue
        span = gap_span(gap, vertical)
        overlap = min(unit["u1_mm"], span["u1"]) - max(unit["u0_mm"], span["u0"])
        if overlap <= 0:
            continue
        ratio = overlap / max(width, 1.0)
        if ratio < OVERLAP_RATIO:
            continue
        plane = plane_of(gap, vertical)
        center_err = abs((span["u0"] + span["u1"]) / 2 - (unit["u0_mm"] + unit["u1_mm"]) / 2)
        if on_side(gap, vertical, side, bounds=b):
            score = (ratio, -center_err)
            if best is None or score > best["score"]:
                best = dict(
                    score=score,
                    gap_id=gap.get("id"),
                    plane_mm=round(plane, 3),
                    thickness_mm=float(gap.get("thickness_mm") or 0),
                    wall_id=gap.get("before"),
                    ratio=round(ratio, 6),
                )
        elif allow_stepped_facade and side == "南" and not vertical and plane < b["north"] - 2000.0:
            candidates.append(
                dict(
                    plane=plane,
                    score=(ratio, -center_err),
                    gap_id=gap.get("id"),
                    plane_mm=round(plane, 3),
                    thickness_mm=float(gap.get("thickness_mm") or 0),
                    wall_id=gap.get("before"),
                    ratio=round(ratio, 6),
                )
            )
    if best is not None:
        best.pop("score", None)
        return best
    if candidates:
        # 退台南外墙取该横向重叠区间上最靠南（Y 最小）的外侧水平缺口。
        chosen = min(candidates, key=lambda c: (round(c["plane"], 1), -c["score"][0], -c["score"][1]))
        chosen.pop("score", None)
        chosen.pop("plane", None)
        return chosen
    return None


def group_bands(units, vertical):
    groups: dict[float, list[dict]] = defaultdict(list)
    for unit in units:
        groups[round(unit["plane_mm"], 0)].append(unit)
    bands = []
    for plane, items in groups.items():
        items.sort(key=lambda item: item["u0_mm"])
        current = [items[0]]
        for unit in items[1:]:
            previous = current[-1]
            if (
                unit["u0_mm"] - previous["u1_mm"] <= MERGE_GAP_MM
                and abs(unit["z0_mm"] - previous["z0_mm"]) <= STOREY_TOL_MM
                and abs(unit["z1_mm"] - previous["z1_mm"]) <= STOREY_TOL_MM
            ):
                current.append(unit)
            else:
                bands.append(current)
                current = [unit]
        bands.append(current)
    return [
        dict(
            vertical=vertical,
            plane_mm=plane,
            u0_mm=min(item["u0_mm"] for item in group),
            u1_mm=max(item["u1_mm"] for item in group),
            z0_mm=min(item["z0_mm"] for item in group),
            z1_mm=max(item["z1_mm"] for item in group),
            units=group,
        )
        for plane, group in sorted(
            ((band[0]["plane_mm"], band) for band in bands), key=lambda item: item[0]
        )
    ]


def opening_span(opening, vertical):
    start, end = opening["start_mm"], opening["end_mm"]
    values = sorted((start[1], end[1]) if vertical else (start[0], end[0]))
    return values


def coverage(opening, band):
    u0, u1 = opening_span(opening, band["vertical"])
    overlap = min(u1, band["u1_mm"]) - max(u0, band["u0_mm"])
    ratio = max(0.0, overlap) / max(u1 - u0, 1.0)
    z0, z1 = opening.get("z_bottom_mm"), opening.get("z_top_mm")
    if z0 is None or z1 is None:
        return 0.0
    if planar_distance(opening, band) > band["thickness_mm"] / 2 + 300:
        return 0.0
    if z0 < band["z0_mm"] - 100 or z1 > band["z1_mm"] + 100:
        return 0.0
    return ratio


def planar_distance(opening, band):
    point = opening["start_mm"]
    value = point[0] if band["vertical"] else point[1]
    return abs(value - band["plane_mm"])


def assign_panels(band, openings):
    panels = []
    number = 0
    for unit in band["units"]:
        for item in unit["panels"]:
            number += 1
            hit = []
            for opening in openings:
                if opening.get("category") not in ("door", "window"):
                    continue
                if planar_distance(opening, band) > band["thickness_mm"] / 2 + 300:
                    continue
                span = opening_span(opening, band["vertical"])
                overlap = min(item["u1_mm"], span[1]) - max(item["u0_mm"], span[0])
                if overlap <= 0:
                    continue
                share = overlap / max(item["width_mm"], 1.0)
                if share < OVERLAP_RATIO:
                    continue
                if opening["z_bottom_mm"] > item["z0_mm"] + 200:
                    continue
                if opening["z_top_mm"] < item["z1_mm"] - 200:
                    continue
                hit.append(dict(opening_id=opening["opening_id"], share=round(share, 6)))
            hit.sort(key=lambda row: (-row["share"], row["opening_id"]))
            role = "glass"
            if hit:
                role = "door_glass" if any(
                    opening["category"] == "door"
                    for opening in openings
                    if opening["opening_id"] == hit[0]["opening_id"]
                ) else "window_glass"
            panels.append(
                dict(
                    panel_id=f"{band['band_id']}-P{number:03d}",
                    parent_id=band["band_id"],
                    unit=unit["handle"],
                    u0_mm=item["u0_mm"],
                    u1_mm=item["u1_mm"],
                    z0_mm=item["z0_mm"],
                    z1_mm=item["z1_mm"],
                    width_mm=item["width_mm"],
                    height_mm=item["height_mm"],
                    area_m2=item["area_m2"],
                    role=role,
                    opening_ids=[row["opening_id"] for row in hit],
                    share_mm=round(hit[0]["share"] * item["width_mm"], 3) if hit else 0.0,
                )
            )
    return panels


def dedupe(openings, bands):
    rows = []
    for opening in openings:
        row = dict(
            opening_id=opening["opening_id"],
            gap_id=opening["gap_id"],
            category=opening["category"],
            code=opening.get("code"),
            width_mm=opening.get("width_mm"),
            height_mm=opening.get("height_mm"),
            decision="unresolved" if opening["category"] == "unresolved" else "keep",
            band_id=None,
            overlap_ratio=0.0,
            absorbed=False,
            note="",
        )
        if opening["category"] == "unresolved":
            row["note"] = "P16 未决洞口，不得当门窗或幕墙"
            rows.append(row)
            continue
        best = None
        for band in bands:
            ratio = coverage(opening, band)
            if ratio >= OVERLAP_RATIO and (best is None or ratio > best[1]):
                best = (band, ratio)
        if best is None:
            row["note"] = (
                "幕墙带外，保留普通门" if opening["category"] == "door" else "幕墙带外，保留普通窗"
            )
            rows.append(row)
            continue
        band, ratio = best
        row["band_id"] = band["band_id"]
        row["overlap_ratio"] = round(ratio, 6)
        if opening["category"] == "window":
            row["decision"] = "curtain_wall"
            row["absorbed"] = True
            row["note"] = "与幕墙带同区，普通窗并入幕墙分格，不再单独生成"
        else:
            row["decision"] = "door_in_curtain_wall"
            row["note"] = "门保留为门，幕墙分格只记录门洞边界"
        rows.append(row)
    return rows


def build(
    elevations,
    gaps,
    openings,
    floors,
    *,
    storey_id="F2",
    allow_stepped_facade=False,
    allow_empty=False,
    plan_bounds_mm=None,
):
    """elevations 为已标定的立面；返回幕墙带、去重清单、汇总和立面单元。"""
    if not allow_empty:
        require(elevations, "没有立面")
    base, height = storey_window(floors, storey_id)
    storey_label = storey_cn_name(storey_id)
    bounds = derive_facade_bounds(gaps, plan_bounds_mm)
    units = []
    facades = []
    for elevation in elevations:
        attached = []
        for unit in elevation_units(elevation["rows"], elevation["cal"], base, height):
            plane = attach_plane(
                unit,
                gaps,
                elevation["cal"]["vertical"],
                elevation["cal"]["side"],
                allow_stepped_facade=allow_stepped_facade,
                facade_bounds=bounds,
            )
            if plane is None:
                continue
            item = dict(
                unit,
                vertical=elevation["cal"]["vertical"],
                side=elevation["cal"]["side"],
                sheet=elevation["sheet"],
                half=elevation["half"],
                **plane,
            )
            units.append(item)
            attached.append(item)
        facades.append(
            dict(
                sheet=elevation["sheet"],
                half=elevation["half"],
                side=elevation["cal"]["side"],
                vertical=elevation["cal"]["vertical"],
                bbox_mm=elevation["cal"]["bbox"],
                datum_y=elevation["cal"]["datum_y"],
                axis_pairs=elevation["cal"]["axis_pairs"],
                units=attached,
            )
        )
    if not allow_empty:
        require(units, "没有通高玻璃单元")
    bands = []
    for vertical in (False, True):
        subset = [unit for unit in units if unit["vertical"] is vertical]
        bands.extend(group_bands(subset, vertical))
    bands.sort(key=lambda band: (band["vertical"], band["plane_mm"], band["u0_mm"]))
    result = []
    for number, band in enumerate(bands, 1):
        band = dict(band, band_id=f"CW{number:02d}")
        band["facade"] = band["units"][0]["side"]
        band["length_mm"] = round(band["u1_mm"] - band["u0_mm"], 3)
        band["height_mm"] = round(band["z1_mm"] - band["z0_mm"], 3)
        band["area_m2"] = round(band["length_mm"] * band["height_mm"] / 1_000_000, 6)
        band["gap_ids"] = sorted({unit["gap_id"] for unit in band["units"]})
        band["wall_ids"] = sorted({unit["wall_id"] for unit in band["units"] if unit["wall_id"]})
        band["thickness_mm"] = max(unit["thickness_mm"] for unit in band["units"])
        band["panels"] = assign_panels(band, openings)
        band["glass_area_m2"] = round(sum(panel["area_m2"] for panel in band["panels"]), 6)
        band["panel_count"] = len(band["panels"])
        band["warnings"] = []
        if band["z0_mm"] > base + 1:
            band["warnings"].append(
                f"窗台比{storey_label}完成面高 {round(band['z0_mm'] - base, 3)} mm，按通高玻璃单元暂列"
            )
        result.append(band)
    rows = dedupe(openings, result)
    summary = dict(
        bands=len(result),
        panels=sum(band["panel_count"] for band in result),
        glass_area_m2=round(sum(band["glass_area_m2"] for band in result), 6),
        gross_area_m2=round(sum(band["area_m2"] for band in result), 6),
        units=len(units),
        absorbed_windows=[row["opening_id"] for row in rows if row["absorbed"]],
        ordinary_windows=[
            row["opening_id"]
            for row in rows
            if row["category"] == "window" and not row["absorbed"]
        ],
        doors_in_curtain_wall=[
            row["opening_id"] for row in rows if row["decision"] == "door_in_curtain_wall"
        ],
        unresolved=[row["opening_id"] for row in rows if row["decision"] == "unresolved"],
        gaps_used=sorted({gap for band in result for gap in band["gap_ids"]}),
    )
    return result, rows, summary, facades


def demos():
    """三条手算：南立面整窗并入、北立面三跨成带、西立面单跨双板。"""
    return [
        dict(
            id="D1",
            title="南立面 C2427 整窗并入",
            facade="南",
            band="2400 × 2700 mm",
            panels=["1550 × 2600", "700 × 800", "600 × 1650"],
            expect=dict(band_mm2=6_480_000, panels=3, absorbed="O002"),
            note="窗与幕墙同区时只留一套，幕墙分格承接窗玻璃。",
        ),
        dict(
            id="D2",
            title="北立面三跨连续带",
            facade="北",
            band="9900 × 2700 mm",
            panels=["1100 × 2500 × 4", "750 × 2500 × 3"],
            expect=dict(band_mm2=26_730_000, panels=7, pier_mm=1100),
            note="相邻单元净距 1100 mm，小于 1500 mm 才并成一条带。",
        ),
        dict(
            id="D3",
            title="西立面楼梯间单跨",
            facade="西",
            band="2900 × 2400 mm",
            panels=["2050 × 2300", "600 × 1650"],
            expect=dict(band_mm2=6_960_000, panels=2, sill_mm=300),
            note="窗台高 300 mm，按通高玻璃单元暂列并标待核。",
        ),
    ]
