"""决策边界与人工隔离回归。仅在临时目录构造异常。"""

from pathlib import Path
from copy import deepcopy
import json

import pytest

from cad2bim.decisions import analyse, compare, select, run
from cad2bim.p01 import check_pack

ROOT = Path(__file__).resolve().parents[1]


def options():
    return {
        "id": "trial:011:1",
        "object": "测试门",
        "condition": "保持洞口",
        "source_line": 11,
        "options": [{"method": "图一", "width_mm": 300}, {"method": "图二", "width_mm": 320}],
    }


def observations(widths):
    return [{"width_mm": w, "handles": [str(i)]} for i, w in enumerate(widths)]


@pytest.mark.parametrize(
    ("widths", "chosen", "rule"),
    [
        ([], "A", "first_permitted"),
        ([310], "A", "first_permitted"),
        ([300, 320], "A", "first_permitted"),
        ([320, 320, 300], "B", "drawing_support"),
        ([300, 300, 320], "A", "drawing_support"),
        ([320.009], "B", "drawing_support"),
        ([320.011], "A", "first_permitted"),
    ],
)
def test_selection(widths, chosen, rule):
    result = compare(options(), observations(widths), "测试")
    assert result["automatic"] == chosen and result["rule"] == rule


def report():
    group = compare(options(), observations([320]), "测试")
    return {
        "pack_id": "trial",
        "p01_run": "one",
        "batch": "xyz",
        "cases": [{"case_key": "trial:011", "groups": [group], "restrictions": [], "exclusions": ["设备"]}],
    }


def experiment():
    return {
        "mode": "development",
        "batch": "xyz",
        "overrides": {"trial:011:1": {"option": "A", "note": "试换尺寸"}},
    }


def test_mode_isolation():
    source = report()
    original = deepcopy(source)
    dev = select(source, "development", experiment())
    auto = select(source, "competition")
    assert source == original
    assert dev["cases"][0]["choices"][0]["option"]["width_mm"] == 300
    assert dev["cases"][0]["choices"][0]["experiment_note"] == "试换尺寸"
    assert auto["cases"][0]["choices"][0]["option"]["width_mm"] == 320
    assert auto["cases"][0]["choices"][0]["condition"] == "保持洞口"
    assert auto["cases"][0]["exclusions"] == ["设备"]
    with pytest.raises(ValueError, match="禁止"):
        select(source, "competition", experiment())
    with pytest.raises(ValueError, match="禁止"):
        run(Path("不存在"), Path("不存在"), "competition", Path("不存在"))


@pytest.mark.parametrize("bad", ["batch", "mode", "id", "option", "field", "note", "missing"])
def test_bad_experiment(bad):
    e = experiment()
    value = e["overrides"]["trial:011:1"]
    if bad == "batch":
        e["batch"] = "other"
    if bad == "mode":
        e["mode"] = "competition"
    if bad == "id":
        e["overrides"]["trial:012:1"] = value
    if bad == "option":
        value["option"] = "C"
    if bad == "field":
        value["width_mm"] = 270
    if bad == "note":
        value["note"] = "测" * 501
    if bad == "missing":
        del value["option"]
    with pytest.raises(ValueError):
        select(report(), "development", e)


def test_recheck_spec(tmp_path):
    root = tmp_path / "src"
    folder = root / "003"
    (folder / "input").mkdir(parents=True)
    (folder / "instruction.md").write_bytes((ROOT / "data/sample/003/instruction.md").read_bytes())
    for n in ("architecture", "structure"):
        (folder / "input" / f"{n}.dxf").write_bytes(b"fixture")
    output, _ = check_pack(root, "test", tmp_path / "output")
    target = output / "003/spec.json"
    spec = json.loads(target.read_text(encoding="utf8"))
    spec["choices"][0]["options"].reverse()
    target.write_text(json.dumps(spec), encoding="utf8")
    with pytest.raises(ValueError, match="题规"):
        analyse(output / "manifest.json")


def test_public_choices(tmp_path):
    baseline = ROOT / "artifacts/p01/sample/20261220-151037-160691/manifest.json"
    if not baseline.exists():
        pytest.skip("公开样题 P01 基线不可用")
    data = analyse(baseline)
    assert [len(c["groups"]) for c in data["cases"]] == [0, 3, 1, 0, 0]
    stair, door, slab = data["cases"][1]["groups"]
    assert stair["support"] == [7, 1]
    assert stair["evidence"][0]["span_mm"] == 3359 and stair["evidence"][0]["intervals"] == 12
    assert stair["evidence"][0]["span_diff_mm"] == -1
    assert door["support"] == [0, 2]
    assert {tuple(r["handles"]) for r in door["evidence"]} == {("BBA0", "DD50"), ("BBA1", "DD45")}
    assert slab["rule"] == "first_permitted"
    plan = select(data, "competition")
    assert plan["cases"][2]["choices"][0]["condition"] == "位置、高度、厚度和防护范围按图"
    assert "独立生化池" in plan["cases"][2]["exclusions"]
    assert all(g["source_line"] == 11 for g in (stair, door, slab))
