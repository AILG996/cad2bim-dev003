"""公开题独立复核。直接读取 P04 端点，以矩阵求解复算交点，不调用识别器。"""

from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path
import sys

import numpy as np


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def original_axes(v, raw):
    """从最长实体段恢复直线方程，检验方向、片段来源和轴号证据。"""
    circles = {c["id"]: c for c in v["bubbles"]}
    for key, c in circles.items():
        assert c["center_mm"] == raw[key]["center_mm"][:2]
        for t in c["texts"]:
            assert t["point_mm"] == raw[t["id"]]["anchor_mm"][:2]
            assert math.dist(c["center_mm"], t["point_mm"]) <= c["radius_mm"] + 1e-6
            if c["label"]:
                assert t["label"] == c["label"]
        if c["leader"]:
            assert all(
                raw[k]["type"] in ("LINE", "LWPOLYLINE", "POLYLINE") for k in c["leader"]["source_ids"]
            )
    result = {}
    for g in v["axes"]:
        for s in g["pieces"]:
            _, i, j = s["key"].rsplit(":", 2)
            row = raw[s["id"]]
            assert row["layer"] == s["layer"] and row["type"] in ("LINE", "LWPOLYLINE", "POLYLINE")
            a, b = row["paths_mm"][int(i)][int(j) : int(j) + 2]
            for point in (s["a_mm"], s["b_mm"]):
                assert abs(math.dist(a[:2], point) + math.dist(b[:2], point) - math.dist(a[:2], b[:2])) < 1e-5
        if not g["label"]:
            continue
        s = max(g["pieces"], key=lambda x: math.dist(x["a_mm"], x["b_mm"]))
        _, i, j = s["key"].rsplit(":", 2)
        p, q = raw[s["id"]]["paths_mm"][int(i)][int(j) : int(j) + 2]
        n = np.array([p[1] - q[1], q[0] - p[0]], dtype=float)
        n /= np.linalg.norm(n)
        constant = n @ p[:2]
        assert max(abs(n @ g[k] - constant) for k in ("a_mm", "b_mm")) < 1e-6
        assert {circles[k]["label"] for k in g["bubble_ids"] if circles[k]["label"]} == {g["label"]}
        assert g["label"] not in result
        result[g["label"]] = (n, constant, g)
    return result


def recompute(axes, actual):
    expected = {}
    for a, b in combinations(axes, 2):
        n, x, line = axes[a]
        m, y, other = axes[b]
        matrix = np.array([n, m])
        if abs(np.linalg.det(matrix)) <= 1e-8:
            continue
        pt = np.linalg.solve(matrix, np.array([x, y]))
        # 公开图已绑定线均为水平或竖直，独立使用坐标范围判断。
        if all(
            min(g["a_mm"][j], g["b_mm"][j]) - 2 <= pt[j] <= max(g["a_mm"][j], g["b_mm"][j]) + 2
            for g in [line, other]
            for j in (0, 1)
        ):
            expected[frozenset([a, b])] = pt
    assert len(actual) == len(expected)
    worst = 0.0
    for hit in actual:
        pair = frozenset(hit["labels"])
        point = expected.pop(pair)
        assert hit["axis_ids"] == [axes[s][2]["id"] for s in hit["labels"]]
        worst = max(worst, math.dist(hit["point_mm"], point))
    assert not expected
    return worst


def audit(folder):
    report = load(folder / "report.json")
    assert not report["errors"] and len(report["complete_cases"]) == 5
    p4 = Path(report["p04_report"]).parent
    p5 = Path(report["p05_report"]).parent
    stat: Counter[str] = Counter()
    maximum = 0.0
    for case in report["cases"]:
        cid = case["case_id"]
        accepted = {g["view_id"]: g for g in load(folder / cid / "grids.json")["views"]}
        index = load(p5 / cid / "view_index.json")
        ids = {
            r["view_id"]
            for r in index["views"]
            if r["storey_ids"] and not r["exclusion"] and r["view_id"] not in index["review"]
        }
        assert ids == set(accepted)
        for name in ["architecture", "structure"]:
            raw = {}
            with (p4 / cid / name / "flat_geometry.json").open(encoding="utf8") as stream:
                for line in stream:
                    r = json.loads(line.strip().lstrip("[").rstrip(",]"))
                    stat["上游对象"] += 1
                    if r["type"] in ("LINE", "LWPOLYLINE", "POLYLINE", "CIRCLE", "TEXT", "MTEXT", "ATTRIB"):
                        raw[r["id"]] = r
            docs = load(folder / cid / name / "grids.json")["views"]
            for v in docs:
                axes = original_axes(v, raw)
                maximum = max(maximum, recompute(axes, v["intersections"]))
                use = accepted.pop(v["view_id"])
                assert use["intersections"] == ([] if v["hold_reason"] else v["intersections"])
                stat["视图"] += 1
                stat["有号轴"] += len(axes)
                stat["交点"] += len(v["intersections"])
                stat["交付交点"] += len(use["intersections"])
                stat["暂缓"] += int(bool(v["hold_reason"]))
                stat["分段引线"] += sum(
                    len(c["leader"]["source_ids"]) > 1 for c in v["bubbles"] if c["leader"]
                )
                if "F1" in v["preferred_for"]:
                    for c in v["checks"]:
                        assert c["status"] in ("通过", "仅引线复核") and c["error_mm"] < 1e-5
                        stat["首层" + c["status"]] += 1
                if cid == "001" and name == "architecture" and "F1" in v["storey_ids"]:
                    p = next(h for h in v["intersections"] if h["labels"] == ["1", "A"])
                    assert math.dist(p["point_mm"], [582440.594, 245972.504]) < 0.001
                    assert len(v["intersections"]) == 18 and len(axes) == 9
                if cid == "005" and name == "structure" and v["sheet_number"] in ("10", "11", "12", "13"):
                    assert abs(abs(axes["2"][1] - axes["1"][1]) - 9000) < 0.001
                    assert not use["intersections"] and "不符" in v["hold_reason"]
            del raw
        assert not accepted
    assert maximum < 1e-6 and stat["上游对象"] == 692585 and stat["视图"] == 91
    samples = load(folder / "demo.json")
    assert samples["base"]["intersections"] == samples["move"]["intersections"]
    assert samples["move"]["intersections"][0]["point_mm"] == [3000, 2000]
    assert not samples["mask"]["intersections"] and not samples["conflict"]["intersections"]
    assert len(samples["parallel"]["intersections"]) == 2
    print(dict(stat), "交点最大误差 mm", maximum)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
