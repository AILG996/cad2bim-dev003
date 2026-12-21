"""P07 定量校验。真值来自手算点、逆运算和人工构造的标高表。"""

import copy
from math import cos, sin, dist, radians
import json
import numpy as np
import pytest

from cad2bim.geo.registration import register, apply, check_points, demonstration, origin_frame
from cad2bim.geo.levels import ARCH, STRUCT, resolve, mm, floor_code, slab_tables, sections
from cad2bim import p07


def pair():
    theta = radians(31)
    source: dict = dict(view_id="S", intersections=[])
    target: dict = dict(view_id="A", intersections=[])
    for i in range(4):
        for j in range(3):
            labels = [str(i + 1), "ABC"[j]]
            x, y = i * 3400, j * 4700
            source["intersections"].append(dict(labels=labels, point_mm=[x, y]))
            target["intersections"].append(
                dict(
                    labels=labels,
                    point_mm=[
                        x * cos(theta) - y * sin(theta) + 2050067,
                        x * sin(theta) + y * cos(theta) - 700001,
                    ],
                )
            )
    return source, target


def test_known_rigid_and_inverse():
    a, b = pair()
    b["intersections"].reverse()
    r = register(a, b)
    assert r["status"] == "通过" and r["fit_count"] == 3 and r["holdout_count"] == 9
    assert r["angle_deg"] == pytest.approx(31)
    assert np.linalg.det(r["matrix"]) == pytest.approx(1)
    assert apply(r["matrix"], [0, 0]) == pytest.approx([2050067, -700001], abs=1e-7)
    assert r["holdout_residual_mm"] < 1e-6
    for row in r["rows"]:
        assert dist(apply(r["inverse"], row["transformed_mm"]), row["source_mm"]) < 1e-6
        assert dist(row["transformed_mm"], r["rows"][0]["transformed_mm"]) == pytest.approx(
            dist(row["source_mm"], r["rows"][0]["source_mm"]), abs=1e-6
        )


@pytest.mark.parametrize(
    "mode,word", [("镜像", "镜像"), ("缩放", "超差"), ("仅两点", "证据不足"), ("共线", "证据不足")]
)
def test_alarm(mode, word):
    result = demonstration()[mode]
    assert result["status"] == "暂缓" and word in str(result["reasons"])
    if mode == "镜像":
        assert result["matrix"] is None
    if mode == "共线":
        assert result["fit_count"] == result["holdout_count"] == 3


def test_holdout_does_not_drive_fit():
    a, b = pair()
    before = register(a, b)
    key = next(r["labels"] for r in before["rows"] if r["role"] == "留出")
    next(p for p in a["intersections"] if p["labels"] == key)["point_mm"][0] += 25
    after = register(a, b)
    assert after["matrix"] == before["matrix"] and after["status"] == "暂缓"
    assert after["worst"]["labels"] == key
    assert after["holdout_residual_mm"] == pytest.approx(25)
    assert sum(r["error_mm"] for r in after["rows"]) / 9 < 10


def test_fixed_injection():
    r = demonstration()["已知旋转"]
    original = copy.deepcopy(r)
    assert r["injected"]["worst"]["delta_mm"] == pytest.approx([20, 0], abs=1e-8)
    assert r["injected"]["alarm"] and not check_points(r["rows"])["alarm"]
    assert r == original


def test_limit_inclusive():
    rows = [dict(labels=["1", "A"], role="留出", transformed_mm=[0, 0], target_mm=[0, 0])]
    assert not check_points(rows, [6, 8])["alarm"]
    assert check_points(rows, [6, 8.001])["alarm"]


def test_empty_held_and_bad_labels():
    a, b = pair()
    assert register(dict(a, hold_reason="轴号未定"), b)["rows"] == []
    assert register(dict(a, intersections=[]), b)["status"] == "暂缓"
    a["intersections"].append(a["intersections"][0])
    with pytest.raises(ValueError, match="重名"):
        register(a, b)


def test_coincident_different_names():
    a, b = pair()
    a["intersections"][0]["point_mm"] = a["intersections"][1]["point_mm"]
    assert "同一位置" in str(register(a, b)["reasons"])


def test_origin_uses_common_row():
    a, _ = pair()
    a["intersections"].pop(3)
    spec = dict(origin_axes=["1", "A"], pos_x_axes=["1", "2"], pos_y_axes=["A", "B"], origin_info={})
    frame = origin_frame(a, spec)
    assert frame["x_evidence"] == [["1", "B"], ["2", "B"]]
    assert apply(frame["matrix"], [0, 0]) == [0, 0]
    assert origin_frame(a, dict(spec, pos_y_axes=["B", "A"]))["status"] == "暂缓"
    assert origin_frame(a, dict(spec, optional_origin_xy_mm=[300, 0]))["status"] == "暂缓"


def test_missing_and_conflicting_levels():
    values = p07.demo()["levels"]
    assert values["原始双值"][STRUCT] == 3800
    for key, issue in [("删除结构值", "缺值"), ("结构值冲突", "冲突")]:
        assert values[key][STRUCT] is None and issue in str(values[key]["issues"])
        assert values[key][ARCH] == 3900


def test_zero_is_valid_and_negative_is_preserved():
    ev = [dict(storey_id="F1", field=ARCH, mm=0), dict(storey_id="F1", field=STRUCT, mm=mm("-0.050"))]
    v = resolve(["F1"], ev)[0]
    assert v[STRUCT] == -50 and v[ARCH] == 0 and not v["issues"]
    assert floor_code("-1F") == "B1"


def label(text, x, y):
    return dict(text=text, x=x, y=y, id=str(x) + "-" + str(y), layer="标高")


def test_staggered_table():
    hits = []
    ts = [
        label("标高（m）", 0, 0),
        label("主楼层号", -1290, 145),
        label("结构板面", -80, 265),
        label("1", -1280, 913),
        label("-0.050", -408, 779),
        label("2", -1280, 1294),
        label("3.850", -408, 1131),
    ]
    slab_tables(dict(sheet_number="S", frame_id="S1"), ts, lambda *args: hits.append(args), [])
    assert [h[:3] for h in hits] == [("F1", STRUCT, -50), ("F2", STRUCT, 3850)]


def test_section_only_uses_supported_heights():
    doc = dict(
        frames=[dict(sheet_number="A", frame_id="A1", bbox_mm=[-2000, -6000, 2000, 30000], exclusion=None)],
        views=[dict(frame_id="A1", title="1-1剖面图", exclusion=None)],
    )
    ts = [
        label("±0.000", 0, 0),
        label("-4.500", 0, -4500),
        label("3.900", 0, 3900),
        label("3.800", 0, 4200),
        label("21.850", 0, 21850),
        label("(结)", 1000, 21880),
    ]
    hits: list = []
    notes: list = []
    sections(
        doc,
        ts,
        {"B1": {-4550}, "F2": {3800}, "RF": {21850}},
        {"F1": 0},
        lambda *args: hits.append(args),
        notes,
    )
    assert [(h[0], h[2]) for h in hits] == [("F1", 0), ("B1", -4500), ("F2", 3900)]
    assert notes[0]["mm"] == 21850


def test_invalid_unit_stops_before_reading_geometry(tmp_path):
    p = tmp_path / "sample" / "run" / "report.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(dict(version="P06.1", pack_id="sample", run_id="run", unit="m")), encoding="utf8")
    with pytest.raises(ValueError, match="坐标系"):
        p07.inputs(p, None)
