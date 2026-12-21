"""公开题独立复核。逐级手算基点偏移、缩放、旋转、插入与法向，不用展开器矩阵。"""

from collections import Counter
from pathlib import Path
import gc
import json
import math
import sys

import ezdxf
from ezdxf.math import Vec3
from cad2bim.p02 import checked_path, load, DRAWINGS


def transform(doc, p, path):
    for token in reversed(path):
        insert = doc.entitydb[token]
        d = insert.dxf
        x, y, z = Vec3(p) - insert.block().block.dxf.base_point
        x *= d.xscale
        y *= d.yscale
        t = math.radians(d.rotation)
        c, s = math.cos(t), math.sin(t)
        p = insert.ocs().to_wcs(d.insert + Vec3(c * x - s * y, s * x + c * y, d.zscale * z))
    return list(p)


def compare(doc, row):
    path = row["insert_path"]
    ent = doc.entitydb[row["handle"]]
    d = ent.dxf
    kind = ent.dxftype()
    assert row["id"] == "/".join([*path, d.handle]) and kind == row["type"]
    if kind == "LINE":
        return max(
            math.dist(transform(doc, p, path), q)
            for p, q in zip((d.start, d.end), row["paths_mm"][0], strict=True)
        )
    if kind not in ("TEXT", "ATTRIB", "ATTDEF", "MTEXT", "DIMENSION"):
        return 0.0
    if kind == "DIMENSION":
        p = ent.ocs().to_wcs(d.text_midpoint) if d.hasattr("text_midpoint") else d.defpoint
        assert row["raw_text"] == d.get("text", "")
    elif kind == "MTEXT":
        p = d.insert
        assert row["raw_text"] == ent.text
    else:
        if kind == "ATTRIB":
            path = path[:-1]
        p = d.insert
        if d.halign not in (3, 5) and (d.halign or d.valign):
            p = d.get("align_point", p)
        p = ent.ocs().to_wcs(p)
        assert row["raw_text"] == d.text
    return math.dist(transform(doc, p, path), row["anchor_mm"])


def audit(run):
    report = load(run / "report.json")
    p3 = load(Path(report["p03_report"]))
    manifest = Path(load(Path(p3["p02_report"]))["p01_manifest"])
    cases = {case["case_id"]: case for case in load(manifest)["cases"]}
    baseline = load(Path("artifacts/p04/baseline/instances.json"))
    assert len(report["drawings"]) == 10 and not report["errors"]
    total: Counter[str] = Counter()
    peak = 0.0
    for drawing in report["drawings"]:
        cid, name = drawing["case_id"], drawing["discipline"]
        assert drawing["factor_to_mm"] == 1
        doc = ezdxf.readfile(checked_path(manifest.parent, cases[cid], DRAWINGS[name]), errors="strict")
        folder = run / cid / name
        expected, extra = baseline[cid + "/" + name]
        counts: Counter[str] = Counter()
        seen = set()
        errors = load(folder / "block_issues.json")
        unsupported = load(folder / "unsupported.json")
        assert Counter(x["type"] for x in unsupported["objects"]) == unsupported["counts"]
        with (folder / "flat_geometry.json").open(encoding="utf8") as f:
            for line in f:
                row = json.loads(line.strip().removeprefix("[").removesuffix(",").removesuffix("]"))
                assert row["id"] not in seen
                seen.add(row["id"])
                counts[row["type"]] += 1
                error = compare(doc, row)
                assert error < 0.01, (cid, name, row["id"], error)
                peak = max(peak, error)
        assert counts == drawing["counts"]
        total.update(counts)
        counts.update(unsupported["counts"])
        counts.update(r["type"] for r in errors if r.get("reason") == "GEOMETRY")
        counts["INSERT"] = drawing["instances"]
        counts["ATTDEF"] += drawing["templates"]
        expected["ATTRIB"] = extra["attribs"]
        assert counts == Counter(expected), (
            cid,
            name,
            counts - Counter(expected),
            Counter(expected) - counts,
        )
        print(cid, name, len(seen), "最大误差", peak, flush=True)
        del doc, seen
        gc.collect()
    print("图文", total.total(), "类型", total, "最大坐标误差 mm", peak)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("需要开启断言")
    audit(Path(sys.argv[1]))
