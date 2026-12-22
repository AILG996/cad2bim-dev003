"""独立复核 P17 的立面标定、幕墙带、分格与去重决定。"""

from collections import Counter
from pathlib import Path
import sys

from cad2bim.p02 import load

TOL = 0.01
FRAME_LAYER = "立面门窗"
GRID_LAYER = "0A-A-GRID"
AXIS_LAYER = "AXIS_TEXT"
FULL_HEIGHT = 2400.0
SILL_TOL = 600.0
MERGE_GAP = 1500.0
OVERLAP = 0.6


def box(row):
    return [float(value) for value in row["bbox_mm"]]


def area(item):
    return max(0.0, item[2] - item[0]) * max(0.0, item[3] - item[1])


def has(outer, inner):
    return (
        outer[0] - 2 <= inner[0]
        and outer[1] - 2 <= inner[1]
        and outer[2] + 2 >= inner[2]
        and outer[3] + 2 >= inner[3]
    )


def snap(value):
    near = round(value / 100.0) * 100.0
    return near if abs(near - value) <= 30 else value


def lines(rows, frame, horizontal):
    result = []
    x0, y0, x1, y1 = frame
    for row in rows:
        if row.get("layer") != GRID_LAYER or row.get("type") != "LINE":
            continue
        item = box(row)
        if not (x0 <= item[0] <= x1 and y0 <= item[1] <= y1):
            continue
        long = item[2] - item[0] if horizontal else item[3] - item[1]
        short = item[3] - item[1] if horizontal else item[2] - item[0]
        if long >= 10_000 and abs(short) < 1:
            result.append(round(item[1] if horizontal else item[0], 3))
    return sorted(set(result))


def plan_axes(grids, origin):
    xs: dict[str, list[float]] = {}
    ys: dict[str, list[float]] = {}
    for cross in grids["intersections"]:
        (a, b), (x, y) = cross["labels"], cross["point_mm"]
        if len(cross["labels"]) != 2:
            continue
        for label, value, target in ((a, x, xs), (b, y, ys)):
            target.setdefault(label, []).append(value)
    result = {}
    for label, values in xs.items():
        result[label] = sorted(values)[len(values) // 2] - origin[0]
    for label, values in ys.items():
        result[label] = sorted(values)[len(values) // 2] - origin[1]
    return result


def calibrate(rows, frame, half, axes):
    base_y = None
    for low, high in zip(half, half[1:]):
        if abs((high - low) - 3900) <= 2:
            base_y = low
    assert base_y is not None
    labels = [
        row
        for row in rows
        if row.get("layer") == AXIS_LAYER
        and frame[0] <= box(row)[0] <= frame[2]
        and min(half) - 6000 <= box(row)[1] <= min(half) - 1500
    ]
    grid_x = lines(rows, [frame[0], min(half) - 2000, frame[2], max(half) + 2000], False)
    fit = []
    for row in labels:
        text = str(row.get("text", "")).strip()
        if text not in axes:
            continue
        near = [value for value in grid_x if abs(value - box(row)[0]) <= 2500]
        assert near
        fit.append((min(near, key=lambda value: abs(value - box(row)[0])), axes[text], text))
    assert len(fit) >= 2
    x0, u0, _ = fit[0]
    x1, u1, _ = fit[-1]
    slope = (u1 - u0) / (x1 - x0)
    intercept = u0 - slope * x0
    assert abs(abs(slope) - 1) <= 0.001
    vertical = all(not item[2].isdigit() for item in fit)
    if vertical:
        side = "东" if slope > 0 else "西"
    else:
        side = "南" if slope > 0 else "北"
    return dict(slope=slope, intercept=intercept, datum=base_y, vertical=vertical, side=side, x0=frame[0], x1=frame[2], y0=min(half) - 2000, y1=max(half) + 2000)


def units(rows, cal):
    frames = [
        row
        for row in rows
        if row.get("layer") == FRAME_LAYER
        and row.get("closed")
        and cal["x0"] <= box(row)[0] <= cal["x1"]
        and cal["y0"] <= box(row)[1] <= cal["y1"]
    ]
    tops: list[dict] = []
    for row in sorted(frames, key=lambda item: -area(box(item))):
        if not any(has(box(other), box(row)) for other in tops):
            tops.append(row)
    result = []
    for row in tops:
        item = box(row)
        u0 = cal["slope"] * item[0] + cal["intercept"]
        u1 = cal["slope"] * item[2] + cal["intercept"]
        u0, u1 = sorted((u0, u1))
        z0 = snap(item[1] - cal["datum"])
        z1 = snap(item[3] - cal["datum"])
        if z1 - z0 < FULL_HEIGHT or not (3900 - SILL_TOL <= z0 <= 3900 + SILL_TOL):
            continue
        children = [other for other in frames if other is not row and has(item, box(other))]
        leaves = []
        for child in children:
            inner = box(child)
            if any(other is not child and has(inner, box(other)) and area(box(other)) < area(inner) for other in children):
                continue
            if area(inner) >= 200_000 and inner[3] - inner[1] >= 800:
                p0 = cal["slope"] * inner[0] + cal["intercept"]
                p1 = cal["slope"] * inner[2] + cal["intercept"]
                p0, p1 = sorted((p0, p1))
                leaves.append(dict(u0=p0, u1=p1, z0=inner[1] - cal["datum"], z1=inner[3] - cal["datum"]))
        assert leaves
        result.append(dict(handle=row.get("handle"), u0=u0, u1=u1, z0=z0, z1=z1, panels=leaves))
    return result


def same_side(point, vertical, side):
    if vertical:
        return (side == "西" and point[0] <= 1500) or (side == "东" and point[0] >= 10310)
    return (side == "南" and point[1] <= 1500) or (side == "北" and point[1] >= 15080)


def attach(item, gaps, cal):
    width = item["u1"] - item["u0"]
    best = None
    for gap in gaps:
        line_value = gap["line"]
        if cal["vertical"]:
            if abs(line_value[1]) < 1e-6 or not same_side(gap["start"], True, cal["side"]):
                continue
            values = sorted((gap["start"][1], gap["end"][1]))
        else:
            if abs(line_value[0]) < 1e-6 or not same_side(gap["start"], False, cal["side"]):
                continue
            values = sorted((gap["start"][0], gap["end"][0]))
        overlap = min(item["u1"], values[1]) - max(item["u0"], values[0])
        if overlap / max(width, 1) < OVERLAP:
            continue
        if best is None or overlap > best[0]:
            best = (overlap, gap)
    assert best is not None
    gap = best[1]
    plane = gap["start"][0] if cal["vertical"] else gap["start"][1]
    return dict(plane=plane, thickness=gap["thickness_mm"], gap=gap["id"], wall=gap["before"])


def audit(run):
    report = load(run / "report.json")
    walls = load(run / "curtain_walls.json")
    dedupe = load(run / "dedupe.json")["rows"]
    assert report["version"] == "P17.1" and report["ok"]
    assert report["case_key"] == "sample:001" and report["storey_id"] == "F2"
    assert report["p16_run_id"] == "20261222-160801-143382"
    assert report["walls_added_mm"] == 0 and report["filled_mm"] == 0
    assert report["reference_read"] is False
    p16 = load(Path(report["p16"]) / "report.json")
    assert p16["doors"] == 12 and p16["windows"] == 4 and p16["voids"] == 16 and p16["unresolved"] == 6
    assert p16["run_id"] == report["p16_run_id"]
    flat = load(Path(report["p04"]) / "architecture/flat_geometry.json")
    views = load(Path(report["p05"]) / "architecture/views.json")
    grids = load(Path(report["p06"]) / "architecture/grids.json")
    pair = next(row for row in load(Path(report["p07"]).parent / "001/frames.json")["pairs"] if row["pair_id"] == report["frame"]["pair"])
    view = next(row for row in grids["views"] if row["view_id"] == pair["architecture"])
    axes = plan_axes(view, report["origin_mm"])
    sheets = [row for row in views["views"] if "立面" in row["title"]]
    assert len(sheets) == 2
    gaps = load(Path(report["p16"]) / "drawing.json")["gaps"]
    openings = load(Path(report["p16"]) / "openings.json")["openings"]
    found = []
    for sheet in sheets:
        frame = sheet["bbox_mm"]
        grid_y = lines(flat, frame, True)
        groups = [[grid_y[0]]]
        for value in grid_y[1:]:
            if value - groups[-1][-1] > 5000:
                groups.append([value])
            else:
                groups[-1].append(value)
        assert len(groups) == 2
        for group in groups:
            cal = calibrate(flat, frame, group, axes)
            for item in units(flat, cal):
                found.append(dict(item, **attach(item, gaps, cal), side=cal["side"], vertical=cal["vertical"]))
    buckets: dict[tuple[str, int], list[dict]] = {}
    for item in found:
        buckets.setdefault((item["side"], round(item["plane"])), []).append(item)
    bands = []
    for (side, plane), items in buckets.items():
        items.sort(key=lambda row: row["u0"])
        current = [items[0]]
        for item in items[1:]:
            if item["u0"] - current[-1]["u1"] <= MERGE_GAP and abs(item["z0"] - current[-1]["z0"]) <= 60:
                current.append(item)
            else:
                bands.append(current)
                current = [item]
        bands.append(current)
    assert len(bands) == report["bands"] == 4
    panel_count = sum(len(item["panels"]) for band in bands for item in band)
    all_panels = [panel for band in walls["bands"] for panel in band["panels"]]
    assert panel_count == report["panels"] == len(all_panels) == 18
    gross = sum((max(item["u1"] for item in band) - min(item["u0"] for item in band)) * (band[0]["z1"] - band[0]["z0"]) for band in bands) / 1e6
    glass = sum((panel["u1"] - panel["u0"]) * (panel["z1"] - panel["z0"]) for band in bands for item in band for panel in item["panels"]) / 1e6
    assert abs(gross - report["gross_area_m2"]) < 1e-6
    assert abs(glass - report["glass_area_m2"]) < 1e-6
    by_id = {row["opening_id"]: row for row in dedupe}
    assert len(dedupe) == 22
    assert [row["opening_id"] for row in dedupe] == [f"O{number:03d}" for number in range(1, 23)]
    assert sum(row["absorbed"] for row in dedupe) == 1
    assert by_id["O002"]["decision"] == "curtain_wall" and by_id["O002"]["absorbed"]
    assert by_id["O002"]["band_id"] == "CW01"
    for key in ("O007", "O009", "O013"):
        assert by_id[key]["decision"] == "keep" and not by_id[key]["absorbed"]
    for row in openings:
        if row["category"] == "unresolved":
            assert by_id[row["opening_id"]]["decision"] == "unresolved"
    assert report["absorbed_windows"] == ["O002"]
    assert report["ordinary_windows"] == ["O007", "O009", "O013"]
    assert report["doors_in_curtain_wall"] == ["O003", "O004", "O020", "O021", "O022"]
    assert all(panel["parent_id"] == next(band["band_id"] for band in walls["bands"] if panel in band["panels"]) for panel in all_panels)
    assert len({panel["panel_id"] for panel in all_panels}) == 18
    roles = Counter(panel["role"] for panel in all_panels)
    assert roles == {"door_glass": 13, "window_glass": 3, "glass": 2}
    print(
        "已复核",
        report["bands"],
        "条幕墙带，",
        report["panels"],
        "块分格，毛面积",
        report["gross_area_m2"],
        "m²，玻璃",
        report["glass_area_m2"],
        "m²；并入",
        report["absorbed_windows"],
        "，普通窗",
        report["ordinary_windows"],
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
