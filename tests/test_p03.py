"""P03 量距、单位裁决与跨批次保护。错例只修改临时快照。"""

from copy import deepcopy
import json
import math
import pytest
from cad2bim import p02, p03
from cad2bim.exceptions import AlreadyConvertedError, UnitConflictError, InvalidGeometryError
from cad2bim.geo.measure import (
    resolve_unit_factor,
    convert_geometry_to_mm,
    compute_line_metrics,
    spacing_checks,
    check_axis_evidence,
    summarize_length_stats,
)
from cad2bim.p03_demo import demo_data
from demo_p02 import fixture


@pytest.mark.parametrize("unit,code,factor", [("mm", 4, 1), ("cm", 5, 10), ("dm", 14, 100), ("m", 6, 1000)])
def test_units(unit, code, factor):
    assert resolve_unit_factor(code, unit) == (factor, "instruction+INSUNITS", None)
    f, s, w = resolve_unit_factor(0, unit)
    assert f == factor and s == "instruction" and "WARNING $INSUNITS=0" in w


@pytest.mark.parametrize(
    "unit,code",
    [(None, 0), ("mm", 6), ("mm", 1), ("m", 4), ("cm", None), ("?", 4), ("m", 999), ("mm", False)],
)
def test_conflict(unit, code):
    with pytest.raises(UnitConflictError):
        resolve_unit_factor(code, unit)


def test_scale_once():
    record = {"handle": "FF", "raw_start": [0, 0, 0], "raw_end": [1, 0, 0]}
    original = deepcopy(record)
    a = convert_geometry_to_mm([record], 1000)[0]
    b = convert_geometry_to_mm([{**record, "raw_end": [1000, 0, 0]}], 1)[0]
    assert a["mm_start"] == b["mm_start"] == [0, 0, 0]
    assert a["mm_end"] == b["mm_end"] == [1000, 0, 0]
    assert record == original and a["raw_end"] == [1, 0, 0]
    frozen = deepcopy(a)
    for r in (a, {**a, "unit_converted": False}, {**record, "unit_converted": True}):
        with pytest.raises(AlreadyConvertedError):
            convert_geometry_to_mm([record, r], 1000)
    assert a == frozen and record == original
    with pytest.raises(InvalidGeometryError):
        compute_line_metrics([record])
    for factor in (0, -1, math.inf, math.nan):
        with pytest.raises(UnitConflictError):
            convert_geometry_to_mm([record], factor)
    with pytest.raises(ValueError):
        convert_geometry_to_mm([{**record, "raw_end": [math.nan, 0, 0]}], 1)


@pytest.mark.parametrize(
    "x,y,expected,angle", [(3, 4, 5, math.atan2(4, 3)), (0, -4, 4, -math.pi / 2), (-120, 0, 120, math.pi)]
)
def test_distance_and_direction(x, y, expected, angle):
    start = [591900.5936621288, 252802.0690476736, 2]
    end = [start[0] + x, start[1] + y, 14]
    rows = [{"raw_start": a, "raw_end": b} for a, b in [(start, end), (end, start)]]
    first, back = compute_line_metrics(convert_geometry_to_mm(rows, 1))
    assert first["dx_mm"] == -back["dx_mm"] == x and first["dy_mm"] == -back["dy_mm"] == y
    assert abs(first["length_mm"] - expected) < 0.01 and back["length_mm"] == first["length_mm"]
    assert abs(first["angle_rad"] - angle) < 1e-12
    assert abs(abs(first["angle_rad"] - back["angle_rad"]) - math.pi) < 1e-12
    assert abs(first["length_3d_mm"] - math.sqrt(expected**2 + 144)) < 0.01


def test_axis_evidence():
    spans = [{"from_axis": "1", "to_axis": "2", "distance_mm": 1000, "source_line": 8}]
    assert not spacing_checks(spans, ({"1": 2}, {"2": 3}), 1000)
    checks = spacing_checks(spans, ({"1": 0, "2": 1.01}, {}), 1000)
    assert checks[0]["error_mm"] == 10
    check_axis_evidence(checks)
    with pytest.raises(UnitConflictError):
        check_axis_evidence(spacing_checks(spans, ({"1": 0, "2": 1010.001}, {}), 1))


def test_demo():
    report, payload, metrics = demo_data()
    assert [r["length_mm"] for r in metrics] == [1000, 1000, 1000, 1000, 5]
    assert payload["lines"][0][3:5] == [[0, 1000, 0], [1000, 1000, 0]]
    assert "AlreadyConvertedError" in str(report["demo"])
    assert summarize_length_stats([])["min_mm"] is None


@pytest.fixture
def snapshots(tmp_path):
    manifest, _ = fixture(tmp_path / "src", tmp_path / "p01")
    folder, _ = p02.process(manifest, tmp_path / "p02")
    return manifest, folder / "report.json"


def test_pipeline(tmp_path, snapshots):
    _, path = snapshots
    run, report = p03.process(path, tmp_path / "p03")
    assert report["complete_cases"] == ["synthetic:901"]
    folder = run / "901/architecture"
    audit = p02.load(folder / "unit_audit.json")
    assert audit["status"] == "WARNING" and len(audit["warnings"]) == 2
    rows = p02.load(folder / "lines_metrics.json")
    assert rows[0]["length_3d_mm"] == 10 and rows[0]["length_mm"] == 0
    assert [r["planar_valid"] for r in rows] == [False, True, True, False, False]
    assert [r["angle_rad"] for r in rows] == [None, 0, math.pi, None, None]
    stats = summarize_length_stats(rows)
    assert stats["count"] == 2 and stats["excluded"] == 3 and stats["p50_mm"] == 20
    p03.build_viewer(run, report)
    assert (run / "demo/index.html").is_file() and (run / "index.html").is_file()
    assert (folder / "preview" / (rows[1]["handle"] + ".png")).read_bytes()[:4] == b"\x89PNG"


@pytest.mark.parametrize("target", ["line", "lock", "spec", "axis", "header"])
def test_blocked(tmp_path, snapshots, target, monkeypatch):
    manifest, path = snapshots
    if target == "axis":
        monkeypatch.setattr(
            p03,
            "axis_evidence",
            lambda *_: ([{"pair": "1-2", "ok": False, "measured_mm": 1, "expected_mm": 1000}], None),
        )
    else:
        file = (
            path.parent
            / "901"
            / ("raw_lines_architecture.json" if target == "line" else "raw_meta_architecture.json")
        )
        if target == "spec":
            file = manifest.parent / "901/spec.json"
        obj = p02.load(file)
        if target == "line":
            obj[0]["raw_end"][0] += 1
        elif target == "spec":
            obj["unit_info"]["factor_to_mm"] = 1000
        elif target == "lock":
            obj["unit_converted"] = True
        else:
            obj["header"]["$INSUNITS"] = 6
        file.write_text(json.dumps(obj), encoding="utf8")
    run, report = p03.process(path, tmp_path / "p03")
    assert not report["complete_cases"] and report["errors"]
    blocked = run / "901/architecture"
    assert p02.load(blocked / "unit_audit.json")["status"] == "BLOCKED"
    assert not (blocked / "lines.json").exists()


def test_batch(tmp_path, snapshots):
    _, path = snapshots
    with pytest.raises(ValueError):
        p03.process(path, tmp_path / "p03", ["999"])
    with pytest.raises(ValueError):
        p03.process(path, path.parent / "out")
    report = p02.load(path)
    for key, value in [("complete_cases", []), ("p01_run", "过期"), ("drawings", report["drawings"][:1])]:
        path.write_text(json.dumps({**report, key: value}), encoding="utf8")
        with pytest.raises(ValueError):
            p03.inputs(path, None)


def test_meter_input_and_conflict(tmp_path):
    """从原始题包生成两种口径。建筑图按米换算，结构图仍标毫米，必须单独拦截。"""
    import ezdxf
    from cad2bim.p01 import check_pack

    root = tmp_path / "raw"
    fixture(root, tmp_path / "old")
    instruction = root / "901/instruction.md"
    instruction.write_text(
        instruction.read_text(encoding="utf8").replace("图纸单位为毫米", "图纸单位为米"), encoding="utf8"
    )
    arch = root / "901/input/architecture.dxf"
    doc = ezdxf.readfile(arch)
    doc.header["$INSUNITS"] = 6
    doc.saveas(arch)
    p1, _ = check_pack(root, "synthetic", tmp_path / "p01", expected=["901"])
    p2, _ = p02.process(p1 / "manifest.json", tmp_path / "p02")
    run, report = p03.process(p2 / "report.json", tmp_path / "p03")
    assert report["complete_cases"] == []
    assert len(report["errors"]) == 1 and "UnitConflictError" in report["errors"][0]["error"]
    assert not (run / "901/structure/lines.json").exists()
    rows = p02.load(run / "901/architecture/lines_metrics.json")
    assert rows[0]["mm_start"] == [25000, 0, -2000] and rows[0]["dz_mm"] == 10000
    assert rows[1]["length_mm"] == 20000 and rows[2]["dx_mm"] == -20000
    p03.build_viewer(run, report)
