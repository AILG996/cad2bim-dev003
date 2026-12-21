"""P11 已冻结的公开样本与单项破坏试验。"""

from copy import deepcopy
from pathlib import Path
import ezdxf
import pytest
from cad2bim import p11
from cad2bim.geo.column_audit import survey
from cad2bim.geo.column_sections import recognize, rectangle, verify_transform

REPORT = Path(__file__).resolve().parents[1] / "artifacts/p07/sample/20261221-131153-721764/report.json"


@pytest.fixture(scope="module")
def original():
    if not REPORT.is_file():
        pytest.skip("需要已冻结的本地 P07 样本")
    return p11.sources(REPORT, "001", "F2")


@pytest.fixture
def src(original):
    return deepcopy(original[:-1])


def test_real_columns(src):
    columns, held = recognize(*src)
    assert {h["id"] for h in held} == {"4A24/A64", "4A24/A66", "4A24/A6D"}
    assert len(columns) == 12
    first = columns[0]
    assert first["element_id"] == "F2-KZ6-3-A-A6C"
    assert first["provenance"]["profile_id"] == "4A24/A6C"
    assert first["provenance"]["table"]["scale"] == 4
    assert first["provenance"]["table"]["label_id"] == "4F2B"
    assert first["axis_point_mm"] == [7790 + 4020, 0]
    assert first["edge_distances_mm"] == [-230, 120, -280, 120]
    assert first["center_mm"] == [11755, -80] and first["offset_mm"] == [-55, -80]
    assert first["z_bottom_mm"] == 3800 and first["z_top_mm"] == 7100
    assert first["width_mm"] == 350 and first["thickness_mm"] == 400
    assert next(e for e in columns if e["provenance"]["handle"] == "A68")["offset_mm"] == [54.998601, 55]


@pytest.mark.parametrize(
    "handle,field,value",
    [
        ("4EA2", "text", "1600"),
        ("4EAF", "text", "400"),
        ("46BE", "text", "KZ8"),
        ("4F2A", "text", "错层"),
        ("4A24/A6C", "closed", False),
        ("489E", "text", "175"),
        ("4F2B", "text", "KZ4a"),
    ],
)
def test_conflicts(src, handle, field, value):
    next(e for e in src[0] if e["id"] == handle)[field] = value
    cols, held = recognize(*src)
    assert any(e["id"] == "4A24/A6C" for e in held)
    assert all(e["provenance"]["handle"] != "A6C" for e in cols)


def test_ambiguous_mark(src):
    label = next(e for e in src[0] if e["id"] == "46BE")
    src[0].append(dict(label, id="conflict", text="KZ3"))
    assert any(h["id"] == "4A24/A6C" and "歧义" in h["reason"] for h in recognize(*src)[1])


def test_missing_upper_level(src):
    src[4]["floors"][2]["struct_top_z_mm"] = None
    with pytest.raises(ValueError, match="标高"):
        recognize(*src)


def test_hold(original):
    with pytest.raises(ValueError, match="P07 暂缓"):
        p11.sources(REPORT, "001", "F1")


def test_registration_shift(src):
    src[3]["struct_to_global"][0][2] += 20
    with pytest.raises(ValueError, match="原点"):
        recognize(*src)


@pytest.mark.parametrize(
    "matrix",
    [
        [[-1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [0, 2, 0], [0, 0, 1]],
        [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
    ],
)
def test_unsupported_matrix(matrix):
    with pytest.raises(ValueError):
        verify_transform(matrix)


def test_crossed_section():
    with pytest.raises(ValueError):
        rectangle(
            dict(type="LWPOLYLINE", closed=True, paths_mm=[[[0, 0], [400, 400], [0, 400], [400, 0], [0, 0]]])
        )


def test_raw_survey_independence(original, src):
    doc = ezdxf.readfile(original[-1])
    e = recognize(*src)[0][0]
    e.update(z_bottom_mm=0, z_top_mm=200, profile_mm=[], axis_point_mm=[0, 0])
    s = survey(doc, e)
    assert s["min_mm"] == [11580, -280, 3800] and s["max_mm"] == [11930, 120, 7100]
    assert s["volume_m3"] == 0.462
    e["provenance"]["profile_id"] = "4A25/A6C"
    with pytest.raises(ValueError, match="归属"):
        survey(doc, e)


def test_chain(original, tmp_path):
    run, summary = p11.process(REPORT, root=tmp_path)
    assert summary["max_error_mm"] < 1e-6
    assert summary["snap_delta_mm"] == [55, 80, 0]
    for stage, n in (("single", 1), ("batch", 12)):
        outputs = summary[stage]
        assert p11.load(Path(outputs["p08"]) / "report.json")["accepted"] == n
        assert p11.load(Path(outputs["p09"]) / "report.json")["count"] == n
        r10 = p11.load(Path(outputs["p10"]) / "report.json")
        assert r10["ok"] and r10["count"] == n
    assert (run / "overlay/columns_F2.png").stat().st_size > 1000
    assert p11.load(run / "edge_checks.json")[0]["cut_z_mm"] == 5450
    assert p11.load(run / "snap_test.json")["restored"]["ok"]
