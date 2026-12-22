"""独立复核 P19 的墙跑、补洞、去重与楼层归并。"""

from pathlib import Path
import sys

from shapely import Polygon

from cad2bim.p02 import load

TOL = 0.01


def area(profile):
    shape = Polygon(profile)
    assert shape.is_valid
    return shape.area


def audit(run):
    report = load(run / "report.json")
    model = load(run / "model.json")
    decisions = load(run / "dedupe.json")["decisions"]
    assert report["version"] == "P19.1" and report["ok"]
    assert report["case_key"] == "sample:001" and report["storey_id"] == "F2"
    assert report["p18_run_id"] == "20261222-170027-051660"
    assert report["walls_added_mm"] == 0 and report["ifc_generated"] is False
    assert report["reference_read"] is False
    p16 = load(Path(report["p16"]) / "drawing.json")
    openings = load(Path(report["p16"]) / "openings.json")["openings"]
    walls = p16["walls"]
    runs = model["wall_runs"]
    components = model["components"]
    assert report["wall_runs"] == len({row["run_id"] for row in walls}) == len(runs) == 66
    assert report["wall_segments"] == len(walls) == 80
    assert len({row["run_id"] for row in walls}) == 66
    resolved = [row for row in openings if row["category"] in ("door", "window")]
    assert len(resolved) == 16
    assert report["lintels"] == 17 and report["sills"] == 4
    lintels = [item for item in components if item["category"] == "wall_lintel"]
    sills = [item for item in components if item["category"] == "wall_sill"]
    assert len(lintels) == 17 and len(sills) == 4
    ids = {item["component_id"] for item in components}
    for row in resolved:
        assert "WL-" + row["opening_id"] in ids
        if row["category"] == "window" and row["sill_mm"] and row["sill_mm"] > 0:
            assert "WS-" + row["opening_id"] in ids
    assert "WL-CW04" in ids and "WS-CW04" in ids
    assert "WL-CW01" not in ids and "WL-CW02" not in ids and "WL-CW03" not in ids
    segment_area = sum(area(wall["profile_mm"]) for wall in walls) / 1_000_000
    infill_area = sum(item["area_m2"] for item in lintels + sills)
    assert abs(report["wall_net_area_m2"] - (segment_area + infill_area)) < 1e-5
    opening_area = sum(row["width_mm"] * (row["z_top_mm"] - row["z_bottom_mm"]) for row in resolved) / 1_000_000
    assert abs(report["wall_opening_area_m2"] - opening_area) < 1e-5
    segment_volume = sum(
        area(wall["profile_mm"]) * (7200 - 3900) / 1_000_000_000 for wall in walls
    )
    infill_volume = sum(item["volume_m3"] for item in lintels + sills)
    assert abs(report["wall_volume_m3"] - (segment_volume + infill_volume)) < 1e-5
    assert report["doors"] == 12
    assert report["windows"] == 3
    assert "WIN-O002" not in ids
    assert "D-O005" in ids and "D-O003" in ids
    assert len([item for item in components if item["category"] == "curtain_wall"]) == 4
    assert len([item for item in components if item["category"] == "curtain_panel"]) == 18
    assert len([item for item in components if item["category"] == "stair"]) == 2
    assert len([item for item in components if item["category"] == "stair_flight"]) == 4
    assert len([item for item in components if item["category"] == "stair_landing"]) == 2
    assert len([item for item in components if item["category"] == "railing"]) == 8
    assert len(components) == report["components"] == 154
    kinds: dict[str, int] = {}
    for row in decisions:
        kinds[row["kind"]] = kinds.get(row["kind"], 0) + 1
    assert kinds == {
        "opening_in_curtain_wall": 6,
        "window_absorbed": 1,
        "unresolved_gap": 6,
        "opening_kept": 10,
    }
    assert report["absorbed_windows"] == ["O002"]
    assert report["doors_in_curtain_wall"] == ["O003", "O004", "O020", "O021", "O022"]
    assert report["unresolved"] == ["O001", "O010", "O011", "O012", "O015", "O016"]
    assert report["duplicates"] == 0 and report["conflicts"] == 0
    counts = {row["storey_id"]: row["components"] for row in report["storey_counts"]}
    assert counts == {"F1": 0, "F2": 147, "F3": 7}
    for stair in [item for item in components if item["category"] == "stair"]:
        assert stair["parent_id"] is None
        children = [item for item in components if item["parent_id"] == stair["component_id"]]
        assert len(children) == 6
    for band in [item for item in components if item["category"] == "curtain_wall"]:
        children = [item for item in components if item["parent_id"] == band["component_id"]]
        assert len(children) == band["panel_count"]
    print(
        "已复核",
        report["wall_runs"],
        "墙跑，",
        report["wall_segments"],
        "墙段，",
        report["lintels"],
        "过梁，",
        report["sills"],
        "窗下墙，",
        report["components"],
        "构件；去重",
        len(decisions),
        "条，门窗洞",
        report["wall_opening_area_m2"],
        "m²",
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
