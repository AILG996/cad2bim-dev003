"""P02 验收用例，真图从既有 P01 清单取得，错例仅使用临时题包。"""

import json
import math
from pathlib import Path

import ezdxf
import pytest

from cad2bim.io.lines import classify, read_dxf_header, snapshot_modelspace, xyz
from cad2bim.p02 import build_viewer, load, main, process, validate_manifest
from demo_p02 import fixture


@pytest.mark.parametrize(
    ("point", "expected"),
    [
        ((0, 0, 0), ("degenerate", "exact")),
        ((0, 0, 0.0000009), ("degenerate", "near")),
        ((0, 0, 0.000001), ("vertical", None)),
        ((0, 0, -10), ("vertical", None)),
        ((0.000001, 0, 0), ("regular", None)),
        ((0.0000008, 0.0000008, 0), ("regular", None)),
        ((3, 4, 5), ("regular", None)),
    ],
)
def test_distance_boundary(point, expected):
    assert classify((0, 0, 0), point) == expected


def test_missing_header_and_bad_coordinates():
    doc = ezdxf.new()
    del doc.header["$INSUNITS"]
    assert read_dxf_header(doc)["$INSUNITS"] is None
    for val in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            xyz((0, val, 0))
    with pytest.raises(ValueError):
        classify((0, 0, 0), (1, 2, 3), 0)


def test_missing_endpoint():
    doc = ezdxf.new()
    item = doc.modelspace().add_line((0, 0), (1, 0))
    item.dxf.discard("end")
    with pytest.raises(ValueError, match="缺少端点"):
        snapshot_modelspace(doc.modelspace(), "dummy.dxf")


def test_real_sample_001(tmp_path):
    root = Path(__file__).resolve().parents[1]
    sample = root / "artifacts/p01/sample"
    manifest = sample / "20261220-151037-160691/manifest.json"
    if not manifest.is_file():
        pytest.skip("需要指定的公开样题 P01 基线")
    run, report = process(manifest, tmp_path, ["001"])
    assert not report["errors"]
    assert [(d["line_count"], d["exact"], d["near"]) for d in report["drawings"]] == [
        (3851, 3, 4),
        (2160, 4, 3),
    ]
    items = {row["handle"]: row for row in load(run / "001/raw_lines_architecture.json")}
    line = items["E7BE"]
    assert line["layer"] == "0A-S-WALL"
    assert line["raw_start"] == [591900.5936621288, 252802.0690476736, 0]
    assert line["raw_end"] == [591780.5936621288, 252802.0690476736, 0]
    assert items["7523"]["linetype"] == "DASH"
    meta = load(run / "001/raw_meta_architecture.json")
    assert meta["layers"][line["layer"]]["linetype"] == "Continuous"
    assert meta["linetypes"]["DASH"]["handle"] == "295"
    index = load(run / "001/entity_stats_architecture.json")["entities"]
    ref = next(e for e in index if e["handle"] == "A2")
    assert ref["type"] == "INSERT" and ref["block_name"] == "A$C9a85bc8c"
    assert any(x["name"] == ref["block_name"] for x in meta["blocks"])


def test_top_level_order_and_isolation(tmp_path):
    manifest, focus = fixture(tmp_path / "src", tmp_path / "p01")
    run, report = process(manifest, tmp_path / "out")
    assert report["complete_cases"] == ["synthetic:901"]
    assert [r["header"]["$INSUNITS"] for r in report["drawings"]] == [0, 4]
    stats = load(run / "901/entity_stats_architecture.json")
    assert stats["entity_counts"] == {"LINE": 5, "INSERT": 1, "LWPOLYLINE": 1}
    lines = load(run / "901/raw_lines_architecture.json")
    assert [row["order"] for row in lines] == [0, 1, 2, 3, 4]
    assert lines[0]["is_vertical"] and not lines[0]["is_degenerate"]
    assert lines[0]["raw_start"] == [25, 0, -2] and lines[0]["raw_end"] == [25, 0, 8]
    assert lines[1]["raw_start"][0] < lines[1]["raw_end"][0]
    assert lines[2]["raw_start"][0] > lines[2]["raw_end"][0]
    assert load(run / "901/degenerate_lines_architecture.json") == lines[3:]
    assert not load(run / "901/raw_meta_architecture.json")["unit_converted"]
    build_viewer(run, report, focus)
    assert focus in (run / "index.html").read_text(encoding="utf8")


@pytest.mark.parametrize("what", ["swapped", "short", "tampered", "missing", "broken_dxf"])
def test_stale_or_bad_input(tmp_path, what):
    manifest, _ = fixture(tmp_path / "src", tmp_path / "p01")
    doc = load(manifest)
    case = doc["cases"][0]
    f = Path(case["arch_dxf"])
    if what == "swapped":
        case["arch_dxf"] = case["struct_dxf"]
    if what == "short":
        f.write_bytes(b"")
    if what == "missing":
        f.unlink()
    if what == "tampered":
        f.write_bytes(b"!" + f.read_bytes()[1:])
    if what == "broken_dxf":
        import hashlib

        f.write_bytes(b"not a dxf")
        case["bytes"]["arch_dxf"] = f.stat().st_size
        case["sha256"]["arch_dxf"] = hashlib.sha256(f.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(doc), encoding="utf8")
    run, report = process(manifest, tmp_path / "out")
    assert report["complete_cases"] == []
    assert [e["discipline"] for e in report["errors"]] == ["architecture"]
    assert not (run / "901/raw_lines_architecture.json").exists()
    assert (run / "901/raw_lines_structure.json").exists()


def test_manifest_guard_and_cli(tmp_path):
    manifest, _ = fixture(tmp_path / "src", tmp_path / "p01")
    assert main(["--manifest", str(manifest), "--output", str(tmp_path / "out")]) == 0
    with pytest.raises(ValueError):
        process(manifest, tmp_path / "out", ["002"])
    with pytest.raises(ValueError):
        process(manifest, manifest.parent / "out")
    doc = load(manifest)
    doc["cases"] *= 2
    manifest.write_text(json.dumps(doc), encoding="utf8")
    with pytest.raises(ValueError, match="重复"):
        validate_manifest(manifest)
