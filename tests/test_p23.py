"""P23 结构读取、合拢、完整模型与 3D 三角面。"""

from pathlib import Path

import pytest

from cad2bim.geo.fullmodel import demos, merge
from cad2bim.geo.structure import counts, load, normalize
from cad2bim.review3d import build as build_3d


def model():
    return dict(
        components=[
            dict(component_id="W1", category="wall_segment", parent_id="R1", profile_mm=[[0, 0], [100, 0], [100, 10], [0, 10], [0, 0]], z0_mm=3900, z1_mm=7200),
            dict(component_id="CW1", category="curtain_wall", parent_id=None, plane_mm=0, vertical=False, u0_mm=0, u1_mm=100, z0_mm=3900, z1_mm=6600, thickness_mm=240),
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
        dict(component_id="S-column-A", category="column", storey_id="F2", profile_mm=[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]], holes_mm=[], z0_mm=3800, z1_mm=7100),
        dict(component_id="S-roof-A", category="roof", storey_id="RF", profile_mm=[[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]], holes_mm=[], z0_mm=10360, z1_mm=12000),
    ]


def test_normalize():
    assert normalize(None) == []
    assert normalize("[[0,0],[1,0],[1,1]]") == [[0, 0], [1, 0], [1, 1]]
    assert normalize([[0, 0]]) == [[0, 0]]


def test_load_structure_counts():
    rows, sources = load()
    assert len(rows) == 45
    result = counts(rows)
    assert result == {"column": 12, "beam": 11, "slab": 11, "foundation": 1, "roof": 6, "step": 2, "gable": 2}
    assert "20261221-182435-757302" in sources["p11"]
    assert "20261221-185042-507947" in sources["p12"]
    assert any("20261222-123818-687302" in path for path in sources["p13"])


def test_structure_ids_unique():
    rows, _ = load()
    assert len({row["component_id"] for row in rows}) == 45
    assert all(row["component_id"].startswith("S-") for row in rows)


def test_structure_profiles_and_z():
    rows, _ = load()
    for row in rows:
        assert len(row["profile_mm"]) >= 4
        assert row["z1_mm"] > row["z0_mm"]
        assert isinstance(row["holes_mm"], list)


def test_merge_counts():
    full, summary = merge(model(), structure_rows(), 4)
    assert summary["components"] == 4
    assert summary["structure"] == 2
    assert len(full["components"]) == 4
    assert len({item["component_id"] for item in full["components"]}) == 4


def test_merge_expected_zero():
    full, summary = merge(model(), structure_rows(), 2)
    assert summary["missing"] == 0
    assert summary["overbuilt"] == 0
    assert summary["added_infill"] == 0


def test_merge_storeys():
    full, _ = merge(model(), structure_rows(), 2)
    by = {row["storey_id"]: row for row in full["storeys"]}
    assert "S-column-A" in by["F2"]["component_ids"]
    assert "S-roof-A" in by["F3"]["component_ids"]


def test_merge_roof_gap():
    _, summary = merge(model(), structure_rows(), 2)
    assert summary["roof_gap_mm"] == 3300
    assert "待人工确认" in summary["roof_status"]


def test_merge_duplicate_id():
    rows = structure_rows()
    rows.append(dict(rows[0]))
    with pytest.raises(ValueError, match="编号重复"):
        merge(model(), rows, 2)


def test_build_3d_includes_structure():
    full, _ = merge(model(), structure_rows(), 2)
    data = build_3d(full, [])
    assert data["components"] == 4
    assert data["structure"] == 2
    assert data["triangles"] > 0
    keys = {row["key"] for row in data["categories"]}
    assert {"column", "roof"}.issubset(keys)


def test_demos():
    assert len(demos()) == 3
    assert demos()[1]["expect"]["components"] == 199


def test_merge_rejects_structure_parent():
    rows = structure_rows()
    rows[0]["parent_id"] = "R1"
    with pytest.raises(ValueError, match="父级"):
        merge(model(), rows, 2)


def test_structure_sources_exist():
    _, sources = load()
    assert Path(sources["p11"]).is_file()
    assert Path(sources["p12"]).is_file()
    assert all(Path(path).is_file() for path in sources["p13"])
