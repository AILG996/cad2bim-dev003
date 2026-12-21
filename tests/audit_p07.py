"""五题独立复核。复数内积重算旋转，直接核对 P04 文字、P05 配对和 P06 坐标。"""

from collections import Counter
import json
from pathlib import Path
import re
import sys

from ezdxf.lldxf.encoding import decode_mif_to_unicode


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def transform(matrix, p):
    return complex(*(a * p.real + b * p.imag + c for a, b, c in matrix[:2]))


def audit_link(link, views, frame=None):
    a, b = [views[link[k]] for k in ("source", "target")]
    if a["hold_reason"] or b["hold_reason"]:
        assert not link["rows"] and link["matrix"] is None and link["status"] == "暂缓"
        return 0, 0, 0
    src, dst = [{tuple(p["labels"]): complex(*p["point_mm"]) for p in v["intersections"]} for v in (a, b)]
    rows = {tuple(r["labels"]): r for r in link["rows"]}
    assert len(rows) == len(link["rows"]) and set(rows) == src.keys() & dst.keys()
    fit = [k for k, v in rows.items() if v["role"] == "拟合"]
    test = [k for k, v in rows.items() if v["role"] == "留出"]
    assert len(fit) == 3 and len(test) >= 3 and set(fit).isdisjoint(test)
    for group in [test, fit]:
        for coord in (src, dst):
            u, v = [coord[k] for k in group[:2]]
            assert any(abs(((coord[key] - u) * (v - u).conjugate()).imag) > 0.01 for key in group[2:])
    x, y = [sum(d[k] for k in fit) / 3 for d in [src, dst]]
    product = sum((src[k] - x).conjugate() * (dst[k] - y) for k in fit)
    rotate = product / abs(product)
    diffs = {}
    back = 0.0
    for k, r in rows.items():
        p = rotate * (src[k] - x) + y
        assert complex(*r["source_mm"]) == src[k] and complex(*r["target_mm"]) == dst[k]
        assert abs(p - complex(*r["transformed_mm"])) < 1e-6
        diffs[k] = p - dst[k]
        assert abs(diffs[k] - complex(*r["delta_mm"])) < 1e-6
        assert abs(abs(diffs[k]) - r["error_mm"]) < 1e-6
        back = max(back, abs(transform(link["inverse"], p) - src[k]))
        if frame and frame["xy_status"] == "通过":
            s = transform(frame["struct_to_global"], src[k])
            a_global = transform(frame["arch_to_global"], dst[k])
            assert abs(s - a_global) <= 10
            assert abs(transform(frame["global_to_struct"], s) - src[k]) < 1e-6
            assert abs(transform(frame["global_to_arch"], a_global) - dst[k]) < 1e-6
    assert max(back, link["roundtrip_mm"]) < 1e-6
    for outcome, shift in [(link, 0), (link["injected"], 20)]:
        worst = outcome["worst"]
        maximum = max(abs(diffs[k] + shift) for k in test)
        assert abs(maximum - outcome["holdout_residual_mm"]) < 1e-6
        assert abs(maximum - worst["error_mm"]) < 1e-6
        assert abs(complex(*worst["delta_mm"]) - diffs[tuple(worst["labels"])] - shift) < 1e-6
        assert outcome["alarm"] == (maximum > 10)
    assert (link["status"] == "通过") == all(abs(z) <= 10 for z in diffs.values())
    return len(fit), len(test), back


def source_index(p):
    labels = {}
    with p.open(encoding="utf8") as stream:
        for line in stream:
            if not any(s in line for s in ['"type":"TEXT"', '"type":"MTEXT"', '"type":"ATTRIB"']):
                continue
            row = json.loads(line.strip().lstrip("[")[:-1])
            body = decode_mif_to_unicode(row["text"])
            labels[row["id"]] = re.sub("%%p", "±", re.sub(r"\s+", "", body), flags=re.I)
    return labels


def audit_levels(doc, folder, cid):
    p3 = read(Path(read(folder / "report.json")["p03_report"]))
    p2 = read(Path(p3["p02_report"]))
    lines = (
        (Path(p2["p01_manifest"]).parent / cid / "source/instruction.md")
        .read_text(encoding="utf-8-sig")
        .splitlines()
    )
    table = {}
    labels = {n: source_index(folder / cid / n / "flat_geometry.json") for n in ["architecture", "structure"]}
    count = 0
    for f in doc["floors"]:
        values = []
        for field, name in [("arch_finish_z_mm", "architecture"), ("struct_top_z_mm", "structure")]:
            found = set()
            for e in f["sources"][field]:
                s = e["source"]
                found.add(e["mm"])
                if "source_line" in s:
                    assert s["text"] == lines[s["source_line"] - 1].strip()
                else:
                    raw = labels[name][s["id"]]
                    assert raw == re.sub(r"\s+", "", s["text"]), (s, raw)
                    assert any(
                        abs(float(m) * 1000 - e["mm"]) < 1e-5 for m in re.findall(r"-?\d+(?:\.\d+)?", raw)
                    )
                count += 1
            assert f[field] == (next(iter(found)) if len(found) == 1 else None)
            values.append(f[field])
        assert bool(f["issues"]) == (None in values)
        table[f["storey_id"]] = values
    if cid == "001":
        assert [table[f] for f in ["F1", "F2", "F3"]] == [[0, None], [3900, 3800], [7200, 7100]]
        assert table["ATTIC"] == [10500, 10500] and table["RF"] == [None, None]
    if cid == "002":
        assert table["B1"] == [-4500, None] and table["F5"] == [16500, 16450]
        assert table["RF"] == [None, 21850]
        local = doc["local_options"][0]
        assert local["scope"] == "五层卫生间" and local["struct_top_z_mm"] == 16050 and not local["applied"]
    if cid == "003":
        assert table["F5"] == [15600, 15500] and table["RF"] == [19500, 19500]
    if cid == "004":
        assert table["F3"] == [9000, 8950] and table["F7"] == [24600, 24550]
    if cid == "005":
        assert table["RF"] == [None, 18600]
    return count


def audit(run):
    report = read(run / "report.json")
    assert len(report["complete_cases"]) == 5 and not report["errors"]
    p4, p5, p6 = [Path(report[f"p0{i}_report"]).parent for i in (4, 5, 6)]
    totals: Counter = Counter()
    back = 0.0
    for c in report["cases"]:
        cid = c["case_id"]
        index = read(p5 / cid / "view_index.json")
        views = {v["view_id"]: v for v in read(p6 / cid / "grids.json")["views"]}
        fr, q, levels = [
            read(run / cid / name) for name in ["frames.json", "align_qc.json", "elevations.json"]
        ]
        assert all(v["case_key"] == c["case_key"] and v["p06_run"] == p6.name for v in [fr, q, levels])
        totals["取值依据"] += audit_levels(levels, p4, cid)
        assert fr["origin"]["status"] == "通过"
        assert abs(transform(fr["origin"]["matrix"], complex(*fr["origin"]["origin_mm"]))) < 1e-6
        for link in q["architecture_links"].values():
            back = max(back, audit_link(link, views)[2])
        pairs = [p for f in index["floors"] for p in f["pairs"]]
        for p, f, link in zip(pairs, fr["pairs"], q["pairs"], strict=True):
            assert all(p[k] == f[k] for k in ("architecture", "structure", "storey_id"))
            assert link["target"] == f["architecture"] and link["source"] == f["structure"]
            assert link["matrix"] == f["matrix"] and link["inverse"] == f["inverse"]
            a, b, e = audit_link(link, views, f)
            totals.update({"拟合点": a, "留出点": b, "组合": 1})
            back = max(back, e)
            if f["xy_status"] == "通过":
                totals["通过"] += 1
                assert link["injected"]["alarm"]
            else:
                totals["超差" if link.get("alarm") else "无交点"] += 1
                assert not f["ready_3d"] and f["struct_to_global"] is None
        for floor, height in zip(fr["floors"], levels["floors"], strict=True):
            passed = [
                p["pair_id"]
                for p in fr["pairs"]
                if p["storey_id"] == floor["storey_id"] and p["xy_status"] == "通过"
            ]
            assert floor["selected"] == (passed[0] if passed else None)
            assert floor["ready_3d"] == (bool(passed) and not height["issues"])
            totals.update(
                {
                    "楼层": 1,
                    "可定位": bool(passed),
                    "双标高": not height["issues"],
                    "两项齐全": floor["ready_3d"],
                }
            )
        print(cid, "独立复算通过", flush=True)
    print(dict(totals), "最大逆算误差", back, "mm")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
