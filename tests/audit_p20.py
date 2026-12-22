"""独立复核 P20 的漏建、多建、父级与版本对比。"""

from pathlib import Path
import sys

from cad2bim.p02 import load


def audit(run):
    report = load(run / "report.json")
    inventory = load(run / "inventory.json")
    issues = load(run / "issues.json")["issues"]
    versions = load(run / "versions.json")["rows"]
    assert report["version"] == "P20.1" and report["ok"]
    assert report["case_key"] == "sample:001" and report["storey_id"] == "F2"
    assert report["p19_run_id"] == "20261222-171545-050084"
    assert report["ifc_generated"] is False and report["reference_read"] is False
    p11 = load(Path(report["p11"]) / "report.json")
    p12 = load(Path(report["p12"]) / "report.json")
    p13 = load(Path(report["p13"]) / "report.json")
    p15 = load(Path(report["p15"]) / "report.json")
    p16 = load(Path(report["p16"]) / "report.json")
    p17 = load(Path(report["p17"]) / "report.json")
    p18 = load(Path(report["p18"]) / "report.json")
    model = load(Path(report["p19"]) / "model.json")
    components = model["components"]
    runs = model["wall_runs"]
    expected = dict(
        wall_segment=p15["segments"],
        door=p16["doors"],
        window=p16["windows"] - len(p17["absorbed_windows"]),
        curtain_wall=p17["bands"],
        curtain_panel=p17["panels"],
        stair=p18["stairs"],
        stair_flight=p18["flights"],
        stair_landing=p18["landings"],
        railing=p18["stair_rails"] + p18["terrace_rails"],
        column=p11["accepted"],
        beam=p12["groups"]["frame"]["beams"],
        slab=p12["groups"]["frame"]["slabs"],
        foundation=p13["groups"]["raft"]["count"],
        roof=p13["groups"]["roof"]["count"],
        step=p13["groups"]["steps"]["count"],
        gable=p13["groups"]["gable"]["count"],
    )
    actual: dict[str, int] = {}
    for item in components:
        actual[item["category"]] = actual.get(item["category"], 0) + 1
    assert sum(expected.values()) == report["expected_total"] == 178
    assert len(components) == report["actual_total"] == 154
    rows = {row["category"]: row for row in inventory["rows"]}
    for category, count in expected.items():
        assert rows[category]["expected"] == count
        assert rows[category]["actual"] == actual.get(category, 0)
    missing = {category: rows[category]["missing"] for category in expected if rows[category]["missing"]}
    assert missing == {"beam": 11, "column": 12, "foundation": 1, "gable": 2, "roof": 6, "slab": 11, "step": 2}
    assert sum(missing.values()) == report["missing_total"] == report["missing_structure"] == 45
    assert report["overbuilt_total"] == 0
    assert rows["wall_lintel"]["extra"] == 17 and rows["wall_lintel"]["added"]
    assert rows["wall_sill"]["extra"] == 4 and rows["wall_sill"]["added"]
    assert report["added_components"] == 21
    assert report["parent_errors"] == 0 and report["duplicates"] == 0 and report["shifts"] == 0
    allowed = {item["component_id"] for item in components} | {run["run_id"] for run in runs}
    for item in components:
        assert item["parent_id"] is None or item["parent_id"] in allowed
    assert len(issues) == report["issues"] == 7
    assert all(row["kind"] == "missing" and row["severity"] == "高" for row in issues)
    assert {row["category"] for row in issues} == set(missing)
    version = {row["category"]: row for row in versions}
    assert version["window"]["before"] == 4 and version["window"]["after"] == 3
    assert version["window"]["status"] == "移除" and version["window"]["delta"] == -1
    assert version["wall_lintel"]["after"] == 17 and version["wall_lintel"]["status"] == "新增"
    assert version["wall_sill"]["after"] == 4 and version["wall_sill"]["status"] == "新增"
    for category in ("wall_segment", "door", "curtain_wall", "curtain_panel", "stair", "stair_flight", "stair_landing", "railing"):
        assert version[category]["status"] == "不变"
    print(
        "已复核 应有",
        report["expected_total"],
        "实有",
        report["actual_total"],
        "漏建",
        report["missing_total"],
        "结构",
        report["missing_structure"],
        "多建",
        report["overbuilt_total"],
        "问题",
        len(issues),
        "版本新增",
        len(report["version_added"]),
        "移除",
        len(report["version_removed"]),
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
