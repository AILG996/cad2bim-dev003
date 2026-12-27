"""P20 清单、漏建/多建、父级、位移与版本对比。"""

from cad2bim.geo.compare import (
    actual_inventory,
    build,
    demos,
    duplicate_ids,
    expected_inventory,
    geometry_shifts,
    inventory_rows,
    parent_errors,
    shape_shift,
    version_rows,
)


from artifact_gate import needs_artifacts

# 本机历史批次产物（artifacts/ 不随仓库分发，缺失时由 artifact_gate 诚实 skip）
BASELINE_P19 = "artifacts/codex_acceptance/20261222-180839-993344/p19/sample/20261222-180859-588111"
P11_SRC = "artifacts/codex_acceptance/20261222-180839-993344/p11/001/20261222-180841-371634"
P12_SRC = "artifacts/p12/sample/20261221-185042-507947"
P13_SRC = "artifacts/p13/sample/20261222-123818-687302"
def reports():
    return (
        dict(ok=True, accepted=2),
        dict(ok=True, groups=dict(frame=dict(beams=1, slabs=1))),
        dict(ok=True, groups=dict(raft=dict(count=1), roof=dict(count=1), steps=dict(count=0), gable=dict(count=0))),
        dict(ok=True, segments=2),
        dict(ok=True, doors=1, windows=2),
        dict(ok=True, bands=1, panels=1, absorbed_windows=["O1"]),
        dict(ok=True, stairs=1, flights=1, landings=1, stair_rails=1, terrace_rails=1),
    )


def component(key, category, parent=None, profile=None, z0=0, z1=1000):
    return dict(
        component_id=key,
        category=category,
        parent_id=parent,
        profile_mm=profile or [],
        z0_mm=z0,
        z1_mm=z1,
    )


def fixture():
    components = [
        component("W1", "wall_segment", "R1", [[0, 0], [100, 0], [100, 10], [0, 10]]),
        component("W2", "wall_segment", "R1", [[200, 0], [300, 0], [300, 10], [200, 10]]),
        component("D-O1", "door", "R1", [[100, 0], [200, 0], [200, 10], [100, 10]], 0, 2000),
        component("WIN-O2", "window", "R1", [[200, 0], [300, 0], [300, 10], [200, 10]], 0, 1500),
        component("WL-O1", "wall_lintel", "R1", [[100, 0], [200, 0], [200, 10], [100, 10]], 2000, 3000),
    ]
    runs = [dict(run_id="R1")]
    return components, runs


def test_expected_inventory():
    expected = expected_inventory(*reports())
    assert expected["column"] == 2
    assert expected["beam"] == 1 and expected["slab"] == 1
    assert expected["window"] == 1
    assert expected["curtain_wall"] == 1 and expected["curtain_panel"] == 1
    assert expected["stair"] == 1 and expected["railing"] == 2


def test_inventory_rows():
    rows = inventory_rows(dict(a=2, b=1), dict(a=2, b=0, c=1))
    by = {row["category"]: row for row in rows}
    assert by["a"]["missing"] == 0 and by["a"]["extra"] == 0
    assert by["b"]["missing"] == 1
    assert by["c"]["extra"] == 1


def test_parent_errors_and_cycles():
    components, runs = fixture()
    assert parent_errors(components, runs) == []
    bad = components + [component("X", "door", "NOPE")]
    assert parent_errors(bad, runs)
    cycle = [component("A", "door", "B"), component("B", "door", "A")]
    assert parent_errors(cycle, [])


def test_duplicate_ids():
    components, _ = fixture()
    assert duplicate_ids(components) == []
    assert duplicate_ids(components + [components[0]]) == ["W1"]


def test_shape_shift():
    first = [[0, 0], [100, 0], [100, 10], [0, 10]]
    assert shape_shift(first, first) == 0
    shifted = [[0, 1], [100, 1], [100, 11], [0, 11]]
    assert shape_shift(first, shifted) == 1


def test_geometry_shifts():
    components, _ = fixture()
    walls = [
        dict(id="W1", profile_mm=[[0, 0], [100, 0], [100, 10], [0, 10]]),
        dict(id="W2", profile_mm=[[200, 0], [300, 0], [300, 10], [200, 10]]),
    ]
    openings = [
        dict(opening_id="O1", void_profile_mm=[[100, 0], [200, 0], [200, 10], [100, 10]]),
        dict(opening_id="O2", void_profile_mm=[[200, 0], [300, 0], [300, 10], [200, 10]]),
    ]
    assert geometry_shifts(components, walls, openings, [], [], []) == []
    walls[0]["profile_mm"] = [[0, 5], [100, 5], [100, 15], [0, 15]]
    assert geometry_shifts(components, walls, openings, [], [], [])


def test_version_rows():
    rows = version_rows(dict(a=2, b=1), dict(a=2, b=0, c=1))
    by = {row["category"]: row for row in rows}
    assert by["a"]["status"] == "不变"
    assert by["b"]["status"] == "移除" and by["b"]["delta"] == -1
    assert by["c"]["status"] == "新增" and by["c"]["delta"] == 1


def test_build_issues():
    components, runs = fixture()
    expected = dict(wall_segment=2, door=1, window=1, column=2, beam=1)
    actual = actual_inventory(components)
    rows, issues, versions, summary = build(
        expected, actual, components, runs, [], [], [], [], [], dict(wall_segment=2, door=1, window=2)
    )
    by = {row["category"]: row for row in rows}
    assert by["column"]["missing"] == 2 and by["beam"]["missing"] == 1
    assert summary["missing_total"] == 3
    assert summary["missing_structure"] == 3
    assert summary["overbuilt_total"] == 0
    assert summary["added_components"] == 1
    assert summary["issues"] == 2
    assert all(row["kind"] == "missing" for row in issues)
    assert summary["version_removed"][0]["category"] == "window"
    assert summary["version_added"][0]["category"] == "wall_lintel"


def test_build_overbuilt():
    components, runs = fixture()
    expected = dict(wall_segment=1, door=1, window=1)
    rows, issues, _, summary = build(
        expected, actual_inventory(components), components, runs, [], [], [], [], [], expected
    )
    assert summary["overbuilt_total"] == 1
    assert any(row["kind"] == "overbuilt" and row["category"] == "wall_segment" for row in issues)


def test_build_parent_and_shift_issue():
    components, runs = fixture()
    components[0]["parent_id"] = "NOPE"
    expected = dict(wall_segment=2, door=1, window=1)
    rows, issues, _, summary = build(
        expected, actual_inventory(components), components, runs, [], [], [], [], [], expected
    )
    assert summary["parent_errors"] == 1
    assert any(row["kind"] == "parent" for row in issues)


def test_demos():
    assert len(demos()) == 3
    assert demos()[0]["expect"]["missing"] == 12
    assert demos()[1]["expect"]["missing"] == 22


def test_build_duplicate_issue():
    components, runs = fixture()
    components.append(component("W1", "wall_segment", "R1", [[0, 0], [100, 0], [100, 10], [0, 10]]))
    expected = dict(wall_segment=2, door=1, window=1)
    _, issues, _, summary = build(
        expected, actual_inventory(components), components, runs, [], [], [], [], [], expected
    )
    assert summary["duplicates"] == 1
    assert any(row["kind"] == "duplicate" for row in issues)


def test_build_shift_issue():
    components, runs = fixture()
    walls = [
        dict(id="W1", profile_mm=[[0, 5], [100, 5], [100, 15], [0, 15]]),
        dict(id="W2", profile_mm=[[200, 0], [300, 0], [300, 10], [200, 10]]),
    ]
    expected = dict(wall_segment=2, door=1, window=1)
    _, issues, _, summary = build(
        expected, actual_inventory(components), components, runs, walls, [], [], [], [], expected
    )
    assert summary["shifts"] == 1
    assert any(row["kind"] == "shift" for row in issues)


def test_p23_excludes_test_steps_and_gable():
    """P23 错例：P13 的 steps/gable 手算 TEST 件不得计入真实结构清单。"""
    p11, p12, p13, p15, p16, p17, p18 = reports()
    p13["groups"]["steps"]["count"] = 2
    p13["groups"]["gable"]["count"] = 2
    expected = expected_inventory(p11, p12, p13, p15, p16, p17, p18)
    assert "step" not in expected
    assert "gable" not in expected


def test_p23_detects_same_count_id_substitution():
    """P23 错例：同数量但构件编号被替换时，集合差必须检出漏建与多建。"""
    components, runs = fixture()
    components[1] = component("W999", "wall_segment", "R1", [[200, 0], [300, 0], [300, 10], [200, 10]])
    walls = [
        dict(id="W1", profile_mm=[[0, 0], [100, 0], [100, 10], [0, 10]]),
        dict(id="W2", profile_mm=[[200, 0], [300, 0], [300, 10], [200, 10]]),
    ]
    openings = [
        dict(opening_id="O1", category="door", void_profile_mm=[[100, 0], [200, 0], [200, 10], [100, 10]]),
        dict(opening_id="O2", category="window", void_profile_mm=[[200, 0], [300, 0], [300, 10], [200, 10]]),
    ]
    expected = dict(wall_segment=2, door=1, window=1)
    _, issues, _, summary = build(
        expected, actual_inventory(components), components, runs, walls, openings, [], [], [], expected
    )
    assert summary["missing_total"] >= 1
    assert summary["overbuilt_total"] >= 1
    assert any(row["kind"] == "missing" and "W2" in str(row.get("missing_ids", "")) for row in issues)
    assert any(row["kind"] == "overbuilt" and "W999" in str(row.get("extra_ids", "")) for row in issues)


def test_p23_detects_test_leak_and_wrong_case_in_model():
    """P23 错例：模型中混入 TEST 件或异题构件必须检出。"""
    components, runs = fixture()
    components.append(
        dict(
            component("BASE-2", "foundation", None, [[0, 0], [10, 0], [10, 10], [0, 10]]),
            storey_id="TEST",
            provenance=dict(file="demo.json", sheet="试验"),
        )
    )
    components.append(
        dict(
            component("F5-WC-01", "slab", None, [[0, 0], [10, 0], [10, 10], [0, 10]]),
            storey_id="F5",
            provenance=dict(file="structure.dxf", view_id="sample:002/S/15303/13F5C"),
        )
    )
    expected = dict(wall_segment=2, door=1, window=1)
    _, issues, _, summary = build(
        expected, actual_inventory(components), components, runs, [], [], [], [], [], expected, case_key="sample:001"
    )
    assert summary["test_leaks"] >= 1
    assert summary["wrong_case"] >= 1
    assert any(row["kind"] == "test_leak" for row in issues)
    assert any(row["kind"] == "wrong_case" for row in issues)


@needs_artifacts(BASELINE_P19)
def test_p23_p20_requires_explicit_p12_p13_binding(tmp_path):
    """P23 错例：P20 不允许按最新时间盲挑 P12/P13，缺少显式绑定须报错。"""
    import pytest
    from pathlib import Path
    from cad2bim import p20

    baseline_p19 = Path("artifacts/codex_acceptance/20261222-180839-993344/p19/sample/20261222-180859-588111")
    with pytest.raises(ValueError, match="显式绑定|P12|P13"):
        p20.process(baseline_p19, root=tmp_path)


@needs_artifacts(BASELINE_P19, P12_SRC, P13_SRC)
def test_p23_p20_rejects_cross_batch_p07_mismatch(tmp_path):
    """P23 错例：P12/P13 引用不同 P07 批次（串批）必须被拦截。"""
    import json
    import pytest
    from pathlib import Path
    from cad2bim import p20

    baseline_p19 = Path("artifacts/codex_acceptance/20261222-180839-993344/p19/sample/20261222-180859-588111")
    p12_src = Path("artifacts/p12/sample/20261221-185042-507947")
    p13_src = Path("artifacts/p13/sample/20261222-123818-687302")
    fake_p12 = tmp_path / "p12_bad" / p12_src.name
    fake_p12.mkdir(parents=True)
    rep = json.loads((p12_src / "report.json").read_text("utf8"))
    rep["p07"] = str(tmp_path / "other_p07" / "report.json")
    (fake_p12 / "report.json").write_text(json.dumps(rep), "utf8")
    with pytest.raises(ValueError, match="串批|P07"):
        p20.process(baseline_p19, root=tmp_path / "out", p12=fake_p12, p13=p13_src)


@needs_artifacts(BASELINE_P19, P12_SRC, P13_SRC)
def test_p23_baseline_001_regression_exposes_41_real_structure(tmp_path):
    """P23 回归断言：旧 P19 基线校正后保持 154 条不变，暴露 41 个实图结构候选缺项。"""
    from pathlib import Path
    from cad2bim import p20

    baseline_p19 = Path("artifacts/codex_acceptance/20261222-180839-993344/p19/sample/20261222-180859-588111")
    p12_src = Path("artifacts/p12/sample/20261221-185042-507947")
    p13_src = Path("artifacts/p13/sample/20261222-123818-687302")
    run, report = p20.process(baseline_p19, root=tmp_path, p12=p12_src, p13=p13_src)
    assert report["actual_total"] == 154
    assert report["expected_total"] == 174
    assert report["missing_structure"] == 41
    assert report["missing_total"] == 41
    assert report["overbuilt_total"] == 0
    assert report["test_leaks"] == 0
    assert report["wrong_case"] == 0
    assert report["duplicates"] == 0
    assert (run / "issues.json").is_file()


@needs_artifacts(P11_SRC, P12_SRC, P13_SRC)
def test_p23_collect_structure_rejects_test_and_wrong_case_groups():
    """P23 错例：强制纳入 P13 steps/gable 或 P12 drop/demo 时必须被 TEST/异题校验拦截。"""
    import pytest
    from pathlib import Path
    from cad2bim.geo.compare import collect_structure_expected

    p11_src = Path("artifacts/codex_acceptance/20261222-180839-993344/p11/001/20261222-180841-371634")
    p12_src = Path("artifacts/p12/sample/20261221-185042-507947")
    p13_src = Path("artifacts/p13/sample/20261222-123818-687302")
    with pytest.raises(ValueError, match="TEST 混入"):
        collect_structure_expected(p11_src, p12_src, p13_src, "sample:001", p13_groups=("raft", "roof", "steps"))
    with pytest.raises(ValueError, match="TEST 混入"):
        collect_structure_expected(p11_src, p12_src, p13_src, "sample:001", p13_groups=("raft", "roof", "gable"))
    with pytest.raises(ValueError, match="异题混入"):
        collect_structure_expected(p11_src, p12_src, p13_src, "sample:001", p12_groups=("frame", "drop"))
    with pytest.raises(ValueError, match="TEST 混入"):
        collect_structure_expected(p11_src, p12_src, p13_src, "sample:001", p12_groups=("frame", "before"))


@needs_artifacts(P11_SRC, P12_SRC, P13_SRC)
def test_p23_collect_structure_rejects_duplicate_element_id(tmp_path):
    """P23 错例：上游结构清单存在重复编号必须拦截。"""
    import json
    import shutil
    import pytest
    from pathlib import Path
    from cad2bim.geo.compare import collect_structure_expected

    p11_src = Path("artifacts/codex_acceptance/20261222-180839-993344/p11/001/20261222-180841-371634")
    p12_src = Path("artifacts/p12/sample/20261221-185042-507947")
    p13_src = Path("artifacts/p13/sample/20261222-123818-687302")
    p13_dup = tmp_path / p13_src.name
    shutil.copytree(p13_src / "roof", p13_dup / "roof")
    rep = json.loads((p13_src / "report.json").read_text("utf8"))
    (p13_dup / "report.json").write_text(json.dumps(rep), "utf8")
    parts = json.loads((p13_dup / "roof/parts.json").read_text("utf8"))
    parts["elements"][1]["element_id"] = parts["elements"][0]["element_id"]
    (p13_dup / "roof/parts.json").write_text(json.dumps(parts), "utf8")
    with pytest.raises(ValueError, match="重复编号"):
        collect_structure_expected(p11_src, p12_src, p13_dup, "sample:001")


def test_geometry_shifts_detects_roof_mesh_vertex_shift_100mm():
    """P24 对抗错例：三角网屋面仅平移 vertices_mm +100 mm（profile_mm/z0/z1 不变）必须检出。"""
    verts = [[0.0, 0.0, 10500.0], [1000.0, 0.0, 10500.0], [500.0, 1000.0, 11000.0], [0.0, 0.0, 10360.0]]
    shifted_verts = [[x + 100.0, y, z] for x, y, z in verts]
    profile = [[0.0, 0.0], [1000.0, 0.0], [500.0, 1000.0], [0.0, 0.0]]
    source = dict(
        element_id="ROOF-T1",
        category="roof",
        geometry_type="triangulated_mesh",
        profile_mm=profile,
        holes_mm=[],
        z_bottom_mm=10360.0,
        z_top_mm=11000.0,
        vertices_mm=verts,
    )
    comp = dict(
        component_id="ROOF-T1",
        category="roof",
        geometry_type="triangulated_mesh",
        profile_mm=profile,
        holes_mm=[],
        z0_mm=10360.0,
        z1_mm=11000.0,
        vertices_mm=shifted_verts,
    )
    shifts = geometry_shifts([comp], [], [], [], [], [], structure_items=[source])
    assert len(shifts) == 1
    assert shifts[0]["component_id"] == "ROOF-T1"
    assert shifts[0]["shift_mm"] >= 100.0


def test_geometry_shifts_detects_missing_mesh_faces_and_hole_shift():
    """复核补测：单侧缺失 vertices_mm、faces 变更、洞口 +100 mm 偏移均须检出。"""
    verts = [[0.0, 0.0, 10500.0], [1000.0, 0.0, 10500.0], [500.0, 1000.0, 11000.0], [0.0, 0.0, 10360.0]]
    faces = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]]
    profile = [[0.0, 0.0], [1000.0, 0.0], [500.0, 1000.0], [0.0, 0.0]]
    hole = [[200.0, 200.0], [400.0, 200.0], [400.0, 400.0], [200.0, 400.0], [200.0, 200.0]]
    hole_shifted = [[x + 100.0, y] for x, y in hole]
    source = dict(
        element_id="ROOF-H1",
        category="roof",
        geometry_type="triangulated_mesh",
        profile_mm=profile,
        holes_mm=[hole],
        z_bottom_mm=10360.0,
        z_top_mm=11000.0,
        vertices_mm=verts,
        faces=faces,
    )
    # 单侧缺失 vertices_mm
    c_drop = dict(component_id="ROOF-H1", category="roof", profile_mm=profile, holes_mm=[hole], z0_mm=10360.0, z1_mm=11000.0)
    assert len(geometry_shifts([c_drop], [], [], [], [], [], structure_items=[source])) == 1
    assert geometry_shifts([c_drop], [], [], [], [], [], structure_items=[source])[0]["shift_mm"] == "mismatch"
    # faces 变更
    c_face = dict(c_drop, vertices_mm=verts, faces=[[0, 2, 1], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
    assert len(geometry_shifts([c_face], [], [], [], [], [], structure_items=[source])) == 1
    # 洞口 +100 mm 偏移
    c_hole = dict(c_drop, vertices_mm=verts, faces=faces, holes_mm=[hole_shifted])
    shifts = geometry_shifts([c_hole], [], [], [], [], [], structure_items=[source])
    assert len(shifts) == 1 and shifts[0]["shift_mm"] >= 100.0
