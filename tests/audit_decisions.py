"""独立检查公开 002。仅用标准库在原始 DXF 中复算报告指定的尺寸，不能证明房间或方位归属。"""

import json
import re
import sys
from decimal import Decimal
from pathlib import Path
from statistics import median


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def audit(p01, first, second, experiment):
    assert (first / "plan.json").read_bytes() == (second / "plan.json").read_bytes()
    assert (first / "evidence.json").read_bytes() == (second / "evidence.json").read_bytes()
    evidence = read(first / "evidence.json")
    assert evidence["p01_run"] == p01.name
    assert read(first / "plan.json")["mode"] == "competition"
    assert read(experiment / "plan.json")["mode"] == "development"
    for folder, expected in [(experiment, "BABB"), (first, "ABAA")]:
        decisions = [i for c in read(folder / "plan.json")["cases"] for i in c["choices"]]
        assert "".join(d["selected"] for d in decisions) == expected
        if folder == first:
            assert all(d["basis"] != "manual" and not d["experiment_note"] for d in decisions)
    stair, door, _ = next(c["groups"] for c in evidence["cases"] if c["case_id"] == "002")
    dxf = (p01 / "002/source/input/architecture.dxf").read_text(encoding="utf8")
    records = {}
    for text in re.split(r"(?m)^ *0 *\n(?=LINE\n|LWPOLYLINE\n|TEXT\n)", dxf):
        attrs = text.splitlines()
        if len(attrs) < 3 or attrs[1].strip() != "5":
            continue
        records[attrs[2].strip()] = list(zip(map(str.strip, attrs[1::2]), map(str.strip, attrs[2::2])))
    pitches = []
    for row in stair["evidence"]:
        locations = []
        for h in row["handles"]:
            rec = records[h]
            cols = [Decimal(v) for k, v in rec if k == "10"]
            # 多段线中可能包含左右两条竖边，由包围楼梯的相邻间隔反查对应边。
            if len(cols) == 1:
                locations.append(cols[0])
            else:
                vertices = list(zip(cols, [Decimal(v) for k, v in rec if k == "20"]))
                sides = [
                    x
                    for (x, y), (u, v) in zip(vertices, vertices[1:])
                    if abs(x - u) < Decimal(".001") and abs(y - v) > 700
                ]
                assert sides
                locations.append(sides)
        for index, x in enumerate(locations):
            if isinstance(x, list):
                neighbor = locations[1] if index == 0 else locations[index - 1]
                locations[index] = min(x, key=lambda v: abs(v - neighbor))
        gaps = [abs(b - a) for a, b in zip(locations, locations[1:])]
        assert len(gaps) == row["intervals"]
        for actual, expected in zip(gaps, row["gaps_mm"], strict=True):
            assert abs(float(actual) - expected) <= 0.01, (row["view"], actual, expected)
        assert abs(float(sum(gaps)) - row["span_mm"]) <= 0.01
        pitches.append(round(median(gaps)))
    assert pitches.count(280) == 7 and pitches.count(260) == 1
    for row in door["evidence"]:
        code, dim = row["handles"]
        assert dict(records[code])["1"] == "M1522"
        assert dict(records[dim])["1"] == "1500"
        assert "报告厅" in dict(records[row["room_handle"]])["1"]
    assert len(door["evidence"]) == 2
    print("原图独立复算通过", pitches, "门标注 1500 × 2，开发 BABB，比赛 ABAA，计划与依据逐字节相同")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("请开启断言后再复核")
    audit(*(Path(arg) for arg in sys.argv[1:]))
