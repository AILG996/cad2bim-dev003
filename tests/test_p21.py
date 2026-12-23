"""P21 矩阵、输入校验、缺口与交接命令。"""

from hashlib import sha256

from cad2bim.geo.handoff import (
    build,
    demos,
    blocked_at,
    stage_statuses,
    verify_inputs,
)


def reports():
    cases = [dict(case_key="sample:001"), dict(case_key="sample:002")]
    data = {"P01": dict(run_id="P01R", cases=cases)}
    for number in range(2, 8):
        data[f"P0{number}"] = dict(run_id=f"P0{number}R", complete_cases=["sample:001", "sample:002"])
    return data


def downstream():
    return {
        f"P{number}": dict(ok=True, run_id=f"P{number}R")
        for number in range(11, 21)
    }


def p20():
    return dict(missing_structure=45, unresolved=["O1", "O2", "O3", "O4", "O5", "O6"])


def test_verify_inputs(tmp_path):
    content = {"arch_dxf": b"arch", "struct_dxf": b"struct", "instruction_md": b"note"}
    paths = {}
    for key, value in content.items():
        path = tmp_path / key
        path.write_bytes(value)
        paths[key] = str(path)
    case: dict = dict(
        case_key="sample:001",
        **paths,
        bytes={key: len(value) for key, value in content.items()},
        sha256={key: sha256(value).hexdigest() for key, value in content.items()},
    )
    rows = verify_inputs([case])
    assert rows[0]["checked"] == 3 and rows[0]["ok"]
    case["sha256"]["arch_dxf"] = "0" * 64
    rows = verify_inputs([case])
    assert not rows[0]["ok"] and rows[0]["errors"][0]["reason"] == "SHA-256 不符"


def test_stage_statuses_001():
    rows = stage_statuses("sample:001", reports(), downstream())
    assert sum(1 for row in rows if row["status"] == "通过") == 17
    assert sum(1 for row in rows if row["status"] == "缺失") == 0
    assert [row["stage"] for row in rows if row["status"] == "样例"] == ["P08-P10"]
    assert blocked_at(rows) is None


def test_stage_statuses_002():
    rows = stage_statuses("sample:002", reports(), downstream())
    assert sum(1 for row in rows if row["status"] == "通过") == 7
    assert sum(1 for row in rows if row["status"] == "缺失") == 10
    assert blocked_at(rows) == "P11"


def test_build_matrix_and_summary():
    cases = [dict(case_key="sample:001", case_id="001"), dict(case_key="sample:002", case_id="002")]
    checks = [dict(case_key="sample:001", checked=3, ok=True, errors=[]), dict(case_key="sample:002", checked=3, ok=True, errors=[])]
    matrix, rows, gaps, commands, summary, handoff = build(
        cases, reports(), downstream(), p20(), checks
    )
    assert len(matrix) == 2
    assert matrix[0]["ready"] and not matrix[1]["ready"]
    assert matrix[1]["blocked_at"] == "P11"
    assert summary["cases"] == 2
    assert summary["full_chain"] == 1 and summary["upstream_only"] == 1
    assert summary["stage_pass"] == 17 + 7
    assert summary["stage_missing"] == 10
    assert summary["input_files"] == 6 and summary["input_errors"] == 0
    assert summary["known_gaps"] == 6
    assert summary["p20_missing"] == 45
    assert len(gaps) == 6 and gaps[0]["count"] == 45
    assert any("pytest" in command for command in commands)
    assert any("P19" in command for command in commands)
    assert any("P20" in command for command in commands)
    assert handoff["scope"].startswith("001")


def test_build_input_error():
    cases = [dict(case_key="sample:001", case_id="001")]
    checks = [dict(case_key="sample:001", checked=2, ok=False, errors=[dict(file="arch_dxf", reason="SHA-256 不符")])]
    _, _, _, _, summary, _ = build(cases, reports(), downstream(), p20(), checks)
    assert not summary["ok"] and summary["input_errors"] == 1


def test_demos():
    assert len(demos()) == 3
    assert demos()[0]["expect"]["full_chain"] == 1
    assert demos()[1]["expect"]["blocked"] == "P11"
    assert demos()[2]["expect"]["errors"] == 0


def test_unknown_case_blocked_at_p01():
    rows = stage_statuses("sample:009", reports(), downstream())
    assert sum(1 for row in rows if row["status"] == "通过") == 0
    assert blocked_at(rows) == "P01"


def test_verify_missing_file(tmp_path):
    case: dict = dict(
        case_key="sample:001",
        arch_dxf=str(tmp_path / "none.dxf"),
        struct_dxf=str(tmp_path / "none2.dxf"),
        instruction_md=str(tmp_path / "none.md"),
        bytes={"arch_dxf": 1, "struct_dxf": 1, "instruction_md": 1},
        sha256={"arch_dxf": "0" * 64, "struct_dxf": "0" * 64, "instruction_md": "0" * 64},
    )
    rows = verify_inputs([case])
    assert rows[0]["checked"] == 0 and not rows[0]["ok"]
    assert all(error["reason"] == "文件不存在" for error in rows[0]["errors"])


def test_handoff_batches_and_steps():
    cases = [dict(case_key="sample:001", case_id="001"), dict(case_key="sample:002", case_id="002")]
    checks = [dict(case_key="sample:001", checked=3, ok=True, errors=[]), dict(case_key="sample:002", checked=3, ok=True, errors=[])]
    _, _, _, _, _, handoff = build(cases, reports(), downstream(), p20(), checks)
    assert handoff["batches"]["P01"] == "P01R"
    assert handoff["batches"]["P11"] == "P11R"
    assert handoff["batches"]["P20"] == "P20R"
    assert len(handoff["next_steps"]) == 3
    assert "45" in handoff["next_steps"][0]


def test_gaps_details():
    cases = [dict(case_key=f"sample:00{i}", case_id=f"00{i}") for i in range(1, 6)]
    checks = [dict(case_key=c["case_key"], checked=3, ok=True, errors=[]) for c in cases]
    rep = reports()
    rep["P01"]["cases"] = cases
    for number in range(2, 8):
        rep[f"P0{number}"]["complete_cases"] = [c["case_key"] for c in cases]
    _, _, gaps, _, _, _ = build(cases, rep, downstream(), p20(), checks)
    by = {row["id"]: row for row in gaps}
    assert by["G1"]["count"] == 45 and by["G1"]["kind"] == "漏建"
    assert by["G2"]["count"] == 4
    assert by["G4"]["count"] == 6


def test_commands_script_content():
    cases = [dict(case_key="sample:001", case_id="001")]
    checks = [dict(case_key="sample:001", checked=3, ok=True, errors=[])]
    _, _, _, commands, _, _ = build(cases, reports(), downstream(), p20(), checks)
    assert len(commands) == 9
    assert commands[0].startswith("$env:PYTHONUTF8")
    assert any("audit_p19" in command for command in commands)
    assert any("audit_p20" in command for command in commands)
    assert commands[-1].endswith("p07 --help")


def test_p08_demo_status():
    rows = stage_statuses("sample:001", reports(), downstream())
    demo = next(row for row in rows if row["stage"] == "P08-P10")
    assert demo["status"] == "样例" and demo["batch"]


def test_blocked_at_none():
    assert blocked_at([dict(stage="P01", status="通过"), dict(stage="P08-P10", status="样例")]) is None


def test_p23_stage_statuses_uses_case_key_not_hardcoded_001():
    """P23 错例：handoff 不得写死 sample:001，应按报告 case_key 判定覆盖题号。"""
    ds = {
        f"P{number}": dict(ok=True, run_id=f"P{number}R", case_key="sample:002")
        for number in range(11, 21)
    }
    rows_001 = stage_statuses("sample:001", reports(), ds)
    rows_002 = stage_statuses("sample:002", reports(), ds)
    assert blocked_at(rows_001) == "P11"
    assert blocked_at(rows_002) is None


def test_p23_handoff_gaps_exclude_test_steps_gable():
    """P23 错例：P21 缺口说明不得把 TEST 踏步/山墙写死进 41 个结构缺口。"""
    cases = [dict(case_key="sample:001", case_id="001")]
    checks = [dict(case_key="sample:001", checked=3, ok=True, errors=[])]
    p20_data = dict(
        missing_structure=41,
        missing_by_category=dict(column=12, beam=11, slab=11, foundation=1, roof=6),
        unresolved=["O1", "O2", "O3", "O4", "O5", "O6"],
    )
    _, _, gaps, _, summary, handoff = build(cases, reports(), downstream(), p20_data, checks)
    assert summary["p20_missing"] == 41
    assert "踏步" not in gaps[0]["note"] and "山墙" not in gaps[0]["note"]
    assert "41" in handoff["next_steps"][0] and "45" not in handoff["next_steps"][0]
