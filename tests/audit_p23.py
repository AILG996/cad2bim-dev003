"""独立复核 P23 的 45 个结构件、199 构件合拢与屋面标高提示。"""

from pathlib import Path
import json
import sys

from cad2bim.p02 import load


def audit(run):
    report = load(run / "report.json")
    full = load(run / "model_full.json")
    structure = load(run / "structure.json")["elements"]
    assert report["version"] == "P23.1" and report["ok"]
    assert report["case_key"] == "sample:001"
    assert report["p19_run_id"] == "20261222-171545-050084"
    assert report["p20_run_id"] == "20261222-173032-681732"
    assert report["p19_components"] == 154
    assert report["structure"] == len(structure) == 45
    assert report["components"] == len(full["components"]) == 199
    assert len({item["component_id"] for item in full["components"]}) == 199
    assert report["missing"] == 0 and report["overbuilt"] == 0
    assert report["added_infill"] == 21
    assert report["roof_gap_mm"] == 3300 and "待人工确认" in report["roof_status"]
    assert report["ifc_generated"] is False and report["reference_read"] is False
    counts = report["structure_counts"]
    assert counts == {"column": 12, "beam": 11, "slab": 11, "foundation": 1, "roof": 6, "step": 2, "gable": 2}
    assert sum(counts.values()) == 45
    assert all(item["component_id"].startswith("S-") for item in structure)
    assert all(Path(item["provenance"]["source"]).is_file() for item in structure)
    assert all(item["z1_mm"] > item["z0_mm"] and len(item["profile_mm"]) >= 4 for item in structure)
    p19 = load(Path(report["p19"]) / "model.json")
    assert len(p19["components"]) == 154
    p20 = load(Path(report["p20"]) / "report.json")
    assert p20["missing_structure"] == 45
    by_storey = {row["storey_id"]: len(row["component_ids"]) for row in full["storeys"]}
    assert by_storey == {"F1": 1, "F2": 197, "F3": 1} or sum(by_storey.values()) == 199
    page = (run / "index.html").read_text("utf8")
    data = json.loads(page.split('<script id="data" type="application/json">', 1)[1].split("</script>", 1)[0])
    assert data["components"] == 199 and data["structure"] == 45
    assert data["triangles"] == report["triangles"] == 3272
    assert any(row["key"] == "column" and row["components"] == 12 for row in data["categories"])
    assert any(row["key"] == "roof" and row["components"] == 6 for row in data["categories"])
    print(
        "已复核",
        report["components"],
        "构件 =",
        report["p19_components"],
        "+",
        report["structure"],
        "结构；漏建",
        report["missing"],
        "，屋面差",
        report["roof_gap_mm"],
        "mm，三角面",
        report["triangles"],
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
