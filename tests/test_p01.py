"""P01 从样题文字独立读取的预期值和隔离测试，所有错例仅在临时目录制造。"""

import hashlib
import json
import os
from pathlib import Path

import pytest

from cad2bim.io.requirements import read_spec
from cad2bim.p01 import check_pack, main

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data/sample"
REVIEW = json.loads((ROOT / "configs/p01_sample_review.json").read_text(encoding="utf8"))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def fixture(root, cid="001"):
    """只模拟题包层，不要求测试用的图纸能被 CAD 打开。"""
    folder = root / cid
    (folder / "input").mkdir(parents=True)
    for name in ("architecture.dxf", "structure.dxf"):
        (folder / "input" / name).write_bytes(name.encode())
    path = folder / "instruction.md"
    path.write_bytes((SAMPLE / cid / "instruction.md").read_bytes())
    return path


def test_sample_all_sources_and_units(tmp_path, monkeypatch):
    original = Path.open

    def guarded(self, *args, **kwargs):
        assert self.suffix.lower() != ".ifc", "禁止打开参考模型"
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    run, report = check_pack(SAMPLE, "sample", tmp_path, review=REVIEW)
    assert report["blocked"] == []
    cases = read(run / "manifest.json")["cases"]
    assert [row["case_id"] for row in cases] == ["001", "002", "003", "004", "005"]
    expected = [[7790, 4020, 16580], [4400, 3200], [4200, 8100], [9000, 8800], [5000, 9000, 7500]]
    for case, distances in zip(cases, expected, strict=True):
        cid = case["case_id"]
        folder = Path(case["case_dir"])
        assert {f.relative_to(folder).as_posix() for f in folder.rglob("*") if f.is_file()} == {
            "input/architecture.dxf",
            "input/structure.dxf",
            "instruction.md",
        }
        for key in ("arch_dxf", "struct_dxf", "instruction_md"):
            path = Path(case[key])
            src = SAMPLE / cid / path.relative_to(folder)
            assert path.stat().st_size == case["bytes"][key] == src.stat().st_size
            assert hashlib.sha256(src.read_bytes()).hexdigest() == case["sha256"][key]
        spec = read(Path(case["spec_path"]))
        assert spec["unit"] == "mm" and spec["output_units"] == ["m", "mm"]
        assert spec["allowed_schemas"] == ["IFC2X3", "IFC4"]
        assert spec["required"] == list("梁板柱墙门窗") + ["楼梯", "栏杆"]
        assert sorted(x["distance_mm"] for x in spec["axis_spacings_mm"]) == sorted(distances)
        lines = (SAMPLE / cid / "instruction.md").read_text(encoding="utf8").splitlines()
        for item in [
            *spec["source_lines"].values(),
            *spec["axis_spacings_mm"],
            *spec["choices"],
            *spec["rules"],
        ]:
            assert lines[item["source_line"] - 1] == item["raw_text"]
        if cid == "001":
            assert spec["optional_origin_xy_mm"] == [582440.593662, 245972.503822]
            assert [e["elevation_mm"] for e in spec["elevations_mm"]] == [0, 3900, 7200, 10500, 12055]
        else:
            assert spec["optional_origin_xy_mm"] is None and spec["elevations_mm"] == []
        if cid == "002":
            assert [x["source_line"] for x in spec["choices"]] == [11, 11, 11]
            assert spec["choices"][2]["options"][1]["struct_top_z_mm"] == 16050
        if cid == "003":
            assert "独立生化池" in spec["exclusions"]
            assert spec["restrictions"][0]["rule"] == "只建主体建筑"
        if cid == "005":
            assert {(x["to_axis"], x["distance_mm"]) for x in spec["axis_spacings_mm"]} == {
                ("2", 5000),
                ("3", 9000),
                ("B", 7500),
            }
    assert "reference.ifc" not in (run / "manifest.json").read_text(encoding="utf8")


@pytest.mark.parametrize("name", ["input/structure.dxf", "input/architecture.dxf", "instruction.md"])
@pytest.mark.parametrize("empty", [True, False])
def test_missing_and_empty(tmp_path, name, empty):
    root = tmp_path / "input"
    bad = fixture(root).parent / name
    fixture(root, "002")
    if empty:
        bad.write_bytes(b"")
    else:
        bad.unlink()
    run, report = check_pack(root, "trial", tmp_path / "out")
    assert [c["case_id"] for c in read(run / "manifest.json")["cases"]] == ["002"]
    assert report["blocked"][0]["case_key"] == "trial:001"
    assert name in report["blocked"][0]["errors"][0]
    assert not (run / "001/spec.json").exists()


@pytest.mark.parametrize(
    ("before", "after", "cause"),
    [
        ("· 002", "· 007", "第 1 行标题"),
        ("002.ifc", "009.ifc", "第 3 行输出"),
        ("· 002", "· 未知", "人工核查"),
        ("图纸单位为毫米。", "", "图纸单位"),
        ("交点为平面原点", "交点待定", "原点"),
        ("可用米或毫米", "", "输出单位"),
        ("4.400 米", "未知", "轴距"),
        ("IFC2X3 或 IFC4", "", "IFC 版本"),
        ("280 毫米", "270 毫米", "楼梯踏步"),
        ("260 毫米", "", "第 11 行"),
        ("1400 毫米", "", "第 11 行"),
        ("1500 毫米", "", "第 11 行"),
        ("按建筑图分层建板，", "", "第 11 行"),
        ("120 毫米厚的降板", "", "第 11 行"),
        ("16.050 米", "16.500 米", "卫生间"),
        ("栏杆随梯段布置", "", "第 11 行"),
        ("五层报告厅的两樘门可按门表建成 1400 毫米宽，也可按平面图建成 1500 毫米宽。", "", "缺少许可组"),
    ],
)
def test_wrong_text(tmp_path, before, after, cause):
    root = tmp_path / "input"
    path = fixture(root, "002")
    text = path.read_text(encoding="utf8")
    assert before in text
    path.write_text(text.replace(before, after), encoding="utf8")
    run, report = check_pack(root, "test", tmp_path / "out", review={"002": REVIEW["002"]})
    assert cause in str(report["blocked"])
    assert read(run / "manifest.json")["cases"] == []


def test_cross_pack_and_repeat(tmp_path):
    for pack in ("a", "b"):
        fixture(tmp_path / pack)
    runs = [check_pack(tmp_path / pack, pack, tmp_path / "out")[0] for pack in ("a", "b", "a")]
    assert len(set(runs)) == 3
    assert [read(r / "manifest.json")["cases"][0]["case_key"] for r in runs] == ["a:001", "b:001", "a:001"]


def test_cli_detects_missing_case_and_wrong_instruction(tmp_path):
    root = tmp_path / "input"
    fixture(root).write_bytes((SAMPLE / "003/instruction.md").read_bytes())
    fixture(root, "002")
    out = tmp_path / "out"
    assert main(["--input-dir", str(root), "--output", str(out), "--expected", "001", "002", "003"]) == 1
    report = read(next(out.rglob("missing_report.json")))
    assert [b["case_key"] for b in report["blocked"]] == ["sample:001", "sample:003"]
    assert "003" in report["blocked"][0]["errors"][0]


def test_link_to_other_input_is_rejected(tmp_path):
    root = tmp_path / "input"
    path = fixture(root)
    target = path.parent / "input/structure.dxf"
    target.unlink()
    os.link(path, target)
    _, report = check_pack(root, "test", tmp_path / "out")
    assert "独立普通文件" in str(report["blocked"])


def test_no_answer_filling_or_case_number_dispatch(tmp_path):
    path = fixture(tmp_path, "002")
    text = path.read_text(encoding="utf8").replace("002", "818").replace("280 毫米", "330 毫米")
    path.write_text(text, encoding="utf8")
    assert read_spec(path, "818")["choices"][0]["options"][0]["width_mm"] == 330


def test_prevent_path_escape_and_input_pollution(tmp_path):
    root = tmp_path / "input"
    fixture(root)
    with pytest.raises(ValueError):
        check_pack(root, "../unsafe", tmp_path / "out")
    with pytest.raises(ValueError):
        check_pack(root, "test", root / "out")
