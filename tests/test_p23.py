"""P23 实图结构显式读取、排除 TEST、合拢、完整模型与 3D 三角网渲染。"""

from pathlib import Path

import pytest

from cad2bim.geo.fullmodel import demos, merge
from cad2bim.geo.structure import counts, load, normalize
from cad2bim.review3d import build as build_3d

P11 = Path("artifacts/codex_acceptance/20261222-180839-993344/p11/001/20261222-180841-371634")
P12 = Path("artifacts/p12/sample/20261221-185042-507947")
P13 = Path("artifacts/p13/sample/20261222-123818-687302")


from artifact_gate import needs_artifacts
def model():
    return dict(
        case_key="sample:001",
        components=[
            dict(
                component_id="W1",
                category="wall_segment",
                parent_id="R1",
                profile_mm=[[0, 0], [100, 0], [100, 10], [0, 10], [0, 0]],
                z0_mm=3900,
                z1_mm=7200,
            ),
            dict(
                component_id="CW1",
                category="curtain_wall",
                parent_id=None,
                plane_mm=0,
                vertical=False,
                u0_mm=0,
                u1_mm=100,
                z0_mm=3900,
                z1_mm=6600,
                thickness_mm=240,
            ),
        ],
        wall_runs=[dict(run_id="R1")],
        storeys=[
            dict(storey_id="F1", z_mm=0, component_ids=[]),
            dict(storey_id="F2", z_mm=3900, component_ids=["W1"]),
            dict(storey_id="F3", z_mm=7200, component_ids=[]),
        ],
    )


def structure_rows():
    return [
        dict(
            component_id="S-column-A",
            category="column",
            storey_id="F2",
            profile_mm=[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]],
            holes_mm=[],
            z0_mm=3800,
            z1_mm=7100,
        ),
        dict(
            component_id="S-roof-A",
            category="roof",
            storey_id="RF",
            profile_mm=[[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]],
            holes_mm=[],
            z0_mm=10360,
            z1_mm=12000,
        ),
    ]


def test_normalize():
    assert normalize(None) == []
    assert normalize("[[0,0],[1,0],[1,1]]") == [[0, 0], [1, 0], [1, 1]]
    assert normalize([[0, 0]]) == [[0, 0]]


@needs_artifacts(P11, P12, P13)
def test_load_structure_counts():
    rows, sources = load(p11=P11, p12=P12, p13=P13, case_key="sample:001")
    assert len(rows) == 41
    result = counts(rows)
    assert result == {"column": 12, "beam": 11, "slab": 11, "foundation": 1, "roof": 6}
    assert P11.name in sources["p11"]
    assert any(s["module"] == "P12" and s["run_id"] == P12.name for s in sources["sources"])
    assert Path(sources["p12"]).is_file()
    assert all(P13.name in path for path in sources["p13"])
    excluded = {(row["module"], row["group"]) for row in sources["excluded_groups"]}
    assert ("P13", "steps") in excluded
    assert ("P13", "gable") in excluded
    assert ("P12", "drop") in excluded


@needs_artifacts(P11, P12, P13)
def test_structure_ids_unique():
    rows, _ = load(p11=P11, p12=P12, p13=P13, case_key="sample:001")
    assert len({row["component_id"] for row in rows}) == 41
    assert not any(row["component_id"].startswith(("TEST-", "DEMO-")) for row in rows)


@needs_artifacts(P11, P12, P13)
def test_structure_profiles_and_z():
    rows, _ = load(p11=P11, p12=P12, p13=P13, case_key="sample:001")
    for row in rows:
        assert len(row["profile_mm"]) >= 4
        assert row["z1_mm"] > row["z0_mm"]
        assert isinstance(row["holes_mm"], list)


def test_merge_counts():
    base = model()
    full, summary = merge(base, structure_rows(), 4)
    assert summary["p19_components"] == len(base["components"])
    assert summary["components"] == 4
    assert summary["structure"] == 2
    assert len(full["components"]) == 4
    assert len({item["component_id"] for item in full["components"]}) == 4


def test_merge_expected_zero():
    full, summary = merge(model(), structure_rows(), 4)
    assert summary["missing"] == 0
    assert summary["overbuilt"] == 0
    assert summary["added_infill"] == 0


def test_merge_storeys():
    full, _ = merge(model(), structure_rows(), 4)
    by = {row["storey_id"]: row for row in full["storeys"]}
    assert "S-column-A" in by["F2"]["component_ids"]
    assert "S-roof-A" in by["RF"]["component_ids"]
    assert "TEST" not in by


def test_merge_roof_gap():
    _, summary = merge(model(), structure_rows(), 4)
    assert summary["roof_gap_mm"] == 3300
    assert "待人工确认" in summary["roof_status"]


def test_merge_duplicate_id():
    rows = structure_rows()
    rows.append(dict(rows[0]))
    with pytest.raises(ValueError, match="编号重复"):
        merge(model(), rows, 4)


def test_build_3d_includes_structure():
    full, _ = merge(model(), structure_rows(), 4)
    data = build_3d(full, [])
    assert data["components"] == 4
    assert data["structure"] == 2
    assert data["triangles"] > 0
    keys = {row["key"] for row in data["categories"]}
    assert {"column", "roof"}.issubset(keys)


def test_demos():
    assert len(demos()) == 3
    assert demos()[1]["expect"]["structure"] == 41
    assert demos()[1]["expect"]["components"] == 195


def test_merge_rejects_structure_parent():
    rows = structure_rows()
    rows[0]["parent_id"] = "R1"
    with pytest.raises(ValueError, match="父级"):
        merge(model(), rows, 4)


@needs_artifacts(P11, P12, P13)
def test_structure_sources_exist():
    _, sources = load(p11=P11, p12=P12, p13=P13, case_key="sample:001")
    assert Path(sources["p11"]).is_file()
    assert Path(sources["p12"]).is_file()
    assert all(Path(path).is_file() for path in sources["p13"])


@needs_artifacts(P11, P12, P13)
def test_load_structure_excludes_test_and_requires_explicit_sources():
    """P23/P24 修复错例：禁止无参盲扫，显式绑定时须精确返回 41 件实图结构并保留几何与偏心属性。"""
    with pytest.raises((TypeError, ValueError)):
        load()
    rows, sources = load(p11=P11, p12=P12, p13=P13, case_key="sample:001")
    assert len(rows) == 41
    assert counts(rows) == {"column": 12, "beam": 11, "slab": 11, "foundation": 1, "roof": 6}
    assert len({r["component_id"] for r in rows}) == 41
    roofs = [r for r in rows if r["category"] == "roof"]
    assert len(roofs) == 6
    assert all(
        r.get("geometry_type") == "triangulated_mesh" and r.get("vertices_mm") and r.get("faces")
        for r in roofs
    )
    roof6 = next(r for r in roofs if r["component_id"] == "ROOF-6")
    assert len(roof6.get("holes_mm") or []) == 1
    cols = [r for r in rows if r["category"] == "column"]
    assert all(r.get("offset_mm") is not None for r in cols)
    assert all(r.get("ifc_class") and r.get("predefined_type") for r in rows)
    assert sources["p11"] and sources["p12"] and sources["p13"]


def test_fullmodel_rejects_test_storey_and_dynamic_p19_count():
    """P23 修复错例：fullmodel.merge 拒绝 TEST/demo.json，p19_components 不写死 154，保留 BASE/RF 楼层。"""
    bad_rows = structure_rows() + [
        dict(
            component_id="TEST-STEP-1",
            category="foundation",
            storey_id="TEST",
            profile_mm=[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]],
            holes_mm=[],
            z0_mm=-1600,
            z1_mm=-1200,
            provenance=dict(file="demo.json", sheet="试验"),
        )
    ]
    with pytest.raises(ValueError, match="TEST|测试"):
        merge(model(), bad_rows, 5)

    base_model = model()
    full, summary = merge(base_model, structure_rows(), 4)
    assert summary["p19_components"] == len(base_model["components"])
    by_storey = {row["storey_id"]: row for row in full["storeys"]}
    assert "TEST" not in by_storey
    assert "RF" in by_storey and "S-roof-A" in by_storey["RF"]["component_ids"]


def test_review3d_renders_triangulated_mesh_roof():
    """P24 修复错例：review3d.build 渲染 triangulated_mesh 屋面时须直接使用 vertices_mm/faces，不退化为竖直拉伸体。"""
    verts = [
        [0.0, 0.0, 10500.0],
        [4000.0, 0.0, 10500.0],
        [2000.0, 4000.0, 12000.0],
        [0.0, 0.0, 10360.0],
        [4000.0, 0.0, 10360.0],
        [2000.0, 4000.0, 11860.0],
    ]
    faces = [[0, 1, 2], [5, 4, 3], [0, 3, 4], [0, 4, 1], [1, 4, 5], [1, 5, 2], [2, 5, 3], [2, 3, 0]]
    mesh_roof = dict(
        component_id="ROOF-MESH-1",
        category="roof",
        storey_id="RF",
        geometry_type="triangulated_mesh",
        profile_mm=[[0.0, 0.0], [4000.0, 0.0], [2000.0, 4000.0], [0.0, 0.0]],
        holes_mm=[],
        z0_mm=10360.0,
        z1_mm=12000.0,
        vertices_mm=verts,
        faces=faces,
    )
    m = dict(
        components=[mesh_roof],
        wall_runs=[],
        storeys=[dict(storey_id="RF", z_mm=10500.0, component_ids=["ROOF-MESH-1"])],
    )
    data = build_3d(m, [])
    assert data["triangles"] == len(faces)
    pts = list(zip(data["positions"][0::3], data["positions"][1::3], data["positions"][2::3]))
    assert (0.0, 0.0, 12000.0) not in pts
    assert (2000.0, 4000.0, 11860.0) in pts


def test_review3d_rejects_bad_mesh_and_duplicate_structure():
    """复核补测：triangulated_mesh 缺顶点/索引越界不得退化拉伸，且拒绝重复叠加结构。"""
    bad_empty = dict(component_id="R-BAD", category="roof", geometry_type="triangulated_mesh", profile_mm=[[0, 0], [1, 0], [1, 1], [0, 0]], z0_mm=0, z1_mm=1)
    with pytest.raises(ValueError, match="三角网"):
        build_3d(dict(components=[bad_empty], wall_runs=[], storeys=[]), [])
    bad_idx = dict(bad_empty, vertices_mm=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 9]])
    with pytest.raises(ValueError, match="越界"):
        build_3d(dict(components=[bad_idx], wall_runs=[], storeys=[]), [])
    dup_rows = structure_rows()
    with pytest.raises(ValueError, match="重复结构构件"):
        build_3d(dict(components=[dup_rows[0]], wall_runs=[], storeys=[]), dup_rows)


@needs_artifacts("artifacts/codex_acceptance/20261222-180839-993344/p19/sample/20261222-180859-588111", "artifacts/antigravity_handoff_p23/p24_run/p12/sample/20261222-190133-340084", P11, P12, P13)
def test_p23_rejects_mismatched_p12_against_p20(tmp_path):
    """复核补测：p23 显式传入的 P12 若与 P20 报告绑定路径不一致必须拦截。"""
    from cad2bim import p20, p23

    baseline_p19 = Path("artifacts/codex_acceptance/20261222-180839-993344/p19/sample/20261222-180859-588111")
    same_p12 = Path("artifacts/antigravity_handoff_p23/p24_run/p12/sample/20261222-190133-340084")
    p20_run, _ = p20.process(baseline_p19, root=tmp_path, p11=P11, p12=P12, p13=P13)
    with pytest.raises(ValueError, match="串批"):
        p23.process(baseline_p19, root=tmp_path / "p23", p20=p20_run, p11=P11, p12=same_p12, p13=P13)
