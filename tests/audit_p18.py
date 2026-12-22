"""独立复核 P18 的梯段、半平台、体积与栏杆。"""

from pathlib import Path
import sys

from cad2bim.p02 import load

TOL = 0.01


def local(row, matrix):
    box = row["bbox_mm"]
    xs = []
    ys = []
    for x, y in ((box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])):
        xs.append(matrix[0][0] * x + matrix[0][1] * y + matrix[0][2])
        ys.append(matrix[1][0] * x + matrix[1][1] * y + matrix[1][2])
    return [min(xs), min(ys), max(xs), max(ys)]


def treads(rows, matrix, y0, y1):
    values = []
    for row in rows:
        if row.get("layer") != "0A-E-STRS" or row.get("type") != "LINE":
            continue
        box = local(row, matrix)
        center = (box[1] + box[3]) / 2
        if not (y0 <= center <= y1):
            continue
        if abs(box[2] - box[0]) > TOL:
            continue
        if abs((box[3] - box[1]) - (y1 - y0)) > TOL:
            continue
        if box[0] >= 11690 - TOL:
            continue
        values.append(round(box[0], 3))
    return sorted(set(values))


def flight_span(values, name):
    assert len(values) >= 3, name
    run = max(values) - min(values)
    assert 1800 <= run <= 3400, (name, run)
    return min(values), max(values), run


def area(points):
    total = 0.0
    for index, point in enumerate(points):
        nxt = points[(index + 1) % len(points)]
        total += point[0] * nxt[1] - nxt[0] * point[1]
    return abs(total) / 2


def stepped_area(run, z0, z1, risers, thickness=120):
    rise = (z1 - z0) / risers
    depth = run / risers
    points = [[run, z1]]
    for index in range(risers - 1, -1, -1):
        points.append([index * depth, z0 + (index + 1) * rise])
        points.append([index * depth, z0 + index * rise])
    points.append([0.0, z0])
    points.append([0.0, z0 - thickness])
    points.append([run, z1 - thickness])
    return area(points)


def audit(run):
    report = load(run / "report.json")
    stairs = load(run / "stairs.json")["stairs"]
    rails = load(run / "railings.json")["rails"]
    assert report["version"] == "P18.1" and report["ok"]
    assert report["case_key"] == "sample:001" and report["storey_id"] == "F2"
    assert report["p17_run_id"] == "20261222-163951-588312"
    assert report["walls_added_mm"] == 0 and report["filled_mm"] == 0
    assert report["ifc_generated"] is False and report["reference_read"] is False
    assert report["stairs"] == 2 and report["flights"] == 4 and report["landings"] == 2
    assert report["risers"] == 46
    assert report["stair_rails"] == 6 and report["terrace_rails"] == 2
    assert [row["storey_id"] for row in report["storeys"]] == ["F1", "F2", "F3"]
    assert [row["ready_3d"] for row in report["storeys"]] == [False, True, True]
    flat = load(Path(report["p04"]) / "architecture/flat_geometry.json")
    frames = load(Path(report["p07"]).parent / "001/frames.json")
    views = load(Path(report["p05"]) / "architecture/views.json")
    zones = {"F1": 0.0, "F2": 3900.0, "F3": 7200.0}
    spans = {}
    for storey_id in ("F1", "F2", "F3"):
        pair = sorted((row for row in frames["pairs"] if row["storey_id"] == storey_id), key=lambda row: row["pair_id"])[0]
        view = frames["views"][pair["architecture"]]
        x0, y0, x1, y1 = view["bbox_mm"]
        rows = [
            row
            for row in flat
            if x0 <= row["bbox_mm"][0] <= x1 and y0 <= row["bbox_mm"][1] <= y1
        ]
        matrix = pair["arch_to_global"]
        spans[storey_id] = dict(
            south=flight_span(treads(rows, matrix, 6720, 7860), storey_id + " south"),
            north=flight_span(treads(rows, matrix, 8820, 9960), storey_id + " north"),
        )
    section_view = next(row for row in views["views"] if "剖面" in row["title"])
    section = []
    for row in flat:
        if row.get("layer") != "0A-A-TEXT":
            continue
        box = row["bbox_mm"]
        if not (
            section_view["bbox_mm"][0] <= box[0] <= section_view["bbox_mm"][2]
            and section_view["bbox_mm"][1] <= box[1] <= section_view["bbox_mm"][3]
        ):
            continue
        try:
            value = float(str(row.get("text", "")).strip())
        except ValueError:
            continue
        if 0 < value < 30:
            section.append((round(value * 1000, 3), row.get("handle")))
    assert any(abs(value - 2340) <= 1 for value, _ in section)
    assert any(abs(value - 5786) <= 1 for value, _ in section)
    expected = [("ST01", "F1", "F2", 2340.0), ("ST02", "F2", "F3", 5786.0)]
    total = 0.0
    for stair, lower, upper, landing in expected:
        row = next(item for item in stairs if item["stair_id"] == stair)
        assert row["lower_storey"] == lower and row["upper_storey"] == upper
        assert abs(row["landing_level_mm"] - landing) < TOL
        low_span = spans[lower]["north"]
        high_span = spans[upper]["south"]
        assert abs(row["flights"][0]["run_mm"] - low_span[2]) < TOL
        assert abs(row["flights"][1]["run_mm"] - high_span[2]) < TOL
        risers_low = round((landing - zones[lower]) / 156)
        risers_high = round((zones[upper] - landing) / 156)
        assert row["flights"][0]["risers"] == risers_low
        assert row["flights"][1]["risers"] == risers_high
        assert row["risers"] == risers_low + risers_high
        for index, (flight_row, z0, z1, count) in enumerate(
            (
                (row["flights"][0], zones[lower], landing, risers_low),
                (row["flights"][1], landing, zones[upper], risers_high),
            )
        ):
            width = flight_row["width_mm"]
            volume = stepped_area(flight_row["run_mm"], z0, z1, count) * width / 1e9
            assert abs(flight_row["volume_m3"] - volume) < 1e-6
            total += volume
        rect = dict(
            width=11690 - min(low_span[1], high_span[1]),
            depth=960,
        )
        assert abs(row["landing"]["width_mm"] - rect["width"]) < TOL
        assert abs(row["landing"]["depth_mm"] - rect["depth"]) < TOL
        total += rect["width"] * rect["depth"] * 120 / 1e9
    assert abs(report["volume_m3"] - total) < 1e-5
    assert len(rails) == 8
    assert len([row for row in rails if row["kind"] == "stair_handrail"]) == 6
    assert len([row for row in rails if row["kind"] == "terrace_guard"]) == 2
    for row in rails:
        if row["kind"] == "stair_handrail":
            assert row["height_mm"] == 900
            assert row["z_top_mm"] == max(point[2] for point in row["path"])
        else:
            assert row["height_mm"] == 1200
            assert row["z_top_mm"] == 5100
            assert row["z_bottom_mm"] == 3900
    terrace = [row for row in rails if row["kind"] == "terrace_guard"]
    assert abs(terrace[0]["length_mm"] - 8730) < TOL
    assert abs(terrace[1]["length_mm"] - 14850) < TOL
    assert report["rail_length_mm"] == round(sum(row["length_mm"] for row in rails), 3)
    print(
        "已复核",
        report["stairs"],
        "条楼梯，",
        report["flights"],
        "个梯段，",
        report["landings"],
        "个平台，",
        report["risers"],
        "级踢面，体积",
        report["volume_m3"],
        "m³，栏杆",
        len(rails),
        "段 ",
        report["rail_length_mm"],
        "mm",
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
