"""对公开题逐行回查 P04 原始对象，单独复算框边、题名位置与配对轴距。"""

from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys

from PIL import Image

from cad2bim.views.view_index import references


def read_file(path):
    return json.loads(path.read_text(encoding="utf8"))


EXPECTED = {
    "001": (["A-03", "A-04", "A-05", "A-06"], ["GS-08", "GS-11", "GS-12", "GS-14"]),
    "002": (
        ["J-10", "J-11", "J-12", "J-13", "J-14", "J-15"],
        ["P01", "P02-1", "P02-1", "P02-1", "P03-2", "P04-2"],
    ),
    "003": (
        ["JS-12", "JS-13", "JS-14", "JS-14", "JS-14", "JS-15"],
        ["GS-07", "GS-08", "GS-10", "GS-10", "GS-10", "GS-12"],
    ),
    "004": (
        ["3", "4", "5", "6", "6", "6", "6", "7", "7"],
        ["9", "17", "11", "12", "13", "14", "15", "19", "19"],
    ),
    "005": (["6", "7", "8", "9", "10", "11"], ["06", "10", "12", "12", "14", "16"]),
}


def check(run):
    report = read_file(run / "report.json")
    assert report["errors"] == [] and len(report["complete_cases"]) == 5
    root = Path(report["p04_report"]).parent
    counts: Counter[str] = Counter()
    for cid, (arch, struct) in EXPECTED.items():
        index = read_file(run / cid / "view_index.json")
        frames = []
        objects: dict = {}
        views = {}
        for name in ("architecture", "structure"):
            folder = run / cid / name
            doc = read_file(folder / "views.json")
            with Image.open(folder / "view_boxes.png") as png:
                assert png.width >= 1600
                png.verify()
            counts["图片"] += 1
            rows = doc["frames"]
            wanted = {f["source"]["id"] for f in rows}
            texts = []
            for f in rows:
                texts.extend(
                    [
                        t
                        for t in [f["sheet_source"], f["stamp_title"], *f["references"], *f["title_evidence"]]
                        if t
                    ]
                )
            for v in doc["views"]:
                views[v["view_id"]] = v
                if v["source"]:
                    texts.append(v["source"])
                texts.extend(v["prefix_sources"])
                texts.extend(e["source"] for e in v["levels"])
                for group in v["grid"].values():
                    wanted.update(g["id"] for g in group)
            wanted.update(t["id"] for t in texts)
            actual = {}
            with (root / cid / name / "flat_geometry.json").open(encoding="utf8") as source:
                for line in source:
                    obj = json.loads(line.strip().lstrip("[").rstrip(",]"))
                    counts["对象"] += 1
                    if obj["id"] in wanted:
                        actual[obj["id"]] = obj
            assert wanted == set(actual)
            for text in texts:
                obj = actual[text["id"]]
                assert text["anchor_mm"] == obj["anchor_mm"][:2] and text["raw_text"] == (
                    obj.get("raw_text") or obj["text"]
                )
            counts["文字来源"] += len({t["id"] for t in texts})
            for f in rows:
                src = actual[f["source"]["id"]]
                pts = src["paths_mm"][0]
                xs, ys = zip(*[p[:2] for p in pts])
                assert [min(xs), min(ys), max(xs), max(ys)] == f["bbox_mm"]
                counts["图框"] += 1
            for left, right in combinations(rows, 2):
                x, y, r, t = left["bbox_mm"]
                a, b, c, d = right["bbox_mm"]
                overlap = max(0, min(r, c) - max(a, x)) * max(0, min(t, d) - max(b, y))
                assert overlap < 0.001 * min((r - x) * (t - y), (c - a) * (d - b))
                if overlap > 1:
                    counts["原框边缘轻微重叠"] += 1
            frames.extend(rows)
            objects[name] = actual
        for v in views.values():
            x, y, r, t = v["bbox_mm"]
            if v["source"]:
                assert x <= v["source"]["x"] <= r and y <= v["source"]["y"] <= t
        paired = [f for f in index["floors"] if f["pairs"]]
        assert [views[f["pairs"][0]["architecture"]]["sheet_number"] for f in paired] == arch
        assert [views[f["pairs"][0]["structure"]]["sheet_number"] for f in paired] == struct
        counts["楼层"] += len(index["floors"])
        counts["双图楼层"] += len(paired)
        for floor in paired:
            for p in floor["pairs"]:
                for name in ("architecture", "structure"):
                    v = views[p[name]]
                    assert (
                        v["discipline"] == name
                        and floor["storey_id"] in v["storey_ids"]
                        and not v["exclusion"]
                    )
                for axis, g in p["grid"].items():
                    spans = []
                    for name, prefix in (("architecture", "arch"), ("structure", "struct")):
                        a, b = [objects[name][id]["paths_mm"][0] for id in g[prefix + "_ids"]]
                        i = 0 if axis == "X" else 1
                        dist = abs(sum(pt[i] for pt in a) / len(a) - sum(pt[i] for pt in b) / len(b))
                        assert abs(dist - g[prefix + "_span_mm"]) < 0.01
                        spans.append(dist)
                    assert abs(spans[0] - spans[1]) <= 10
                    counts["轴距复核"] += 1
                counts["配对"] += 1
        counts["待查"] += len(index["unresolved"])
        counts["引用"] += len(index["references"])
        if cid == "001":
            assert {
                s["id"]: s["role"] for f in frames for s in f["title_evidence"] if s["text"] == "一层平面图"
            } == {"D369": "目录条目", "D414": "主标题", "E89A": "图签"}
            # 在内存副本去掉真实 A-16，不能改连 A-15。
            subset = [f for f in frames if f["sheet_number"] != "A-16"]
            refs = references(subset, list(views.values()))
            missing = [r for r in refs if r["reference"] == "详建施节点大样图"]
            assert len(missing) == 12 and all(
                r["target"] is None and r["source"]["anchor_mm"] for r in missing
            )
            counts["移除详图后断链"] += len(missing)
        elif cid == "003":
            assert {f["sheet_number"] for f in frames if f["exclusion"]} == {
                "JS-25",
                "JS-26",
                "JS-27",
                "JS-28",
            }
            assert any(f["sheet_number"] == "JS-24" and not f["exclusion"] for f in frames)
        elif cid == "004":
            for f in frames:
                if f["discipline"] == "structure" and f["sheet_number"] in ("23", "24"):
                    a, b = sorted([views[k] for k in f["view_ids"]], key=lambda v: v["bbox_mm"][0])
                    assert (
                        a["bbox_mm"][2] == b["bbox_mm"][0]
                        and 0.47 < (a["bbox_mm"][2] - f["bbox_mm"][0]) / 126100 < 0.49
                    )
                    assert len(a["grid"]["X"]) == len(b["grid"]["X"]) == 8
        elif cid == "005":
            assert all(
                not v["storey_ids"]
                for v in views.values()
                if v["discipline"] == "architecture" and v["sheet_number"] == "16"
            )
    assert counts["对象"] == 692585 and counts["图框"] == 239
    print(dict(counts))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
