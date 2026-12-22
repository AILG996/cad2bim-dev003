"""独立复核 P21 的五题矩阵、输入校验与交接清单。"""

from pathlib import Path
import sys

from cad2bim.p02 import load


def audit(run):
    report = load(run / "report.json")
    matrix = load(run / "matrix.json")
    handoff = load(run / "handoff.json")
    assert report["version"] == "P21.1" and report["ok"]
    assert report["pack_id"] == "sample"
    assert report["cases"] == 5 and report["full_chain"] == 1
    assert report["upstream_only"] == 4
    assert report["stage_pass"] == 45 and report["stage_missing"] == 40
    assert report["input_files"] == 15 and report["input_errors"] == 0
    assert report["known_gaps"] == 6 and report["p20_missing"] == 45
    assert report["ifc_generated"] is False and report["reference_read"] is False
    rows = {row["case_key"]: row for row in matrix["matrix"]}
    assert set(rows) == {"sample:001", "sample:002", "sample:003", "sample:004", "sample:005"}
    assert rows["sample:001"]["passed"] == 17 and rows["sample:001"]["missing"] == 0
    assert rows["sample:001"]["blocked_at"] is None
    for key in ("sample:002", "sample:003", "sample:004", "sample:005"):
        assert rows[key]["passed"] == 7 and rows[key]["missing"] == 10
        assert rows[key]["blocked_at"] == "P11"
    for case in matrix["matrix"]:
        stages = {row["stage"]: row for row in case["stages"]}
        assert stages["P08-P10"]["status"] == "样例"
        for stage in ("P01", "P02", "P03", "P04", "P05", "P06", "P07"):
            assert stages[stage]["status"] == "通过"
    assert all(row["checked"] == 3 and row["ok"] and not row["errors"] for row in matrix["inputs"])
    p01 = load(Path(report["p01"]) / "manifest.json")
    assert len(p01["cases"]) == 5
    assert {case["case_key"] for case in p01["cases"]} == set(rows)
    for case in p01["cases"]:
        for key in ("arch_dxf", "struct_dxf", "instruction_md"):
            assert Path(case[key]).is_file()
    assert handoff["scope"].startswith("001")
    assert len(handoff["known_gaps"]) == 6
    assert handoff["known_gaps"][0]["count"] == 45
    assert len(handoff["commands"]) == 9
    assert any("pytest" in command for command in handoff["commands"])
    assert (run / "commands.ps1").is_file()
    script = (run / "commands.ps1").read_text("utf8").strip().splitlines()
    assert len(script) == 9 and script[0].startswith("$env:PYTHONUTF8")
    p20 = load(Path(report["p20"]) / "report.json")
    assert p20["missing_structure"] == 45
    print(
        "已复核",
        report["cases"],
        "题：全链路",
        report["full_chain"],
        "，仅上游",
        report["upstream_only"],
        "；阶段通过",
        report["stage_pass"],
        "缺失",
        report["stage_missing"],
        "；输入",
        report["input_files"],
        "份错误",
        report["input_errors"],
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
