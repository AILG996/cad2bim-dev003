"""仅用于样题复核。用标准库读 UTF-8 文本 DXF 组码，独立于主程序和 ezdxf。"""

import argparse
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path


def records(path):
    """按组码 0 切记录，不进入块定义。保留首个同组码值。"""
    with path.open(encoding="utf-8-sig") as stream:
        section = ""
        kind = ""
        attrs: dict[int, str] = {}
        fields = iter(stream)
        for raw_code, raw_value in zip(fields, fields, strict=True):
            code = int(raw_code)
            value = raw_value.strip()
            if code == 0:
                if section == "ENTITIES" and kind not in ("SECTION", "ATTRIB", "VERTEX", "SEQEND"):
                    if int(attrs.get(67, 0)) == 0:
                        yield kind, attrs
                kind, attrs = value, {}
                if kind in ("ENDSEC", "SECTION"):
                    section = ""
            elif kind == "SECTION" and not section and code == 2:
                section = value
            elif section == "HEADER" and code == 9 and value in ("$ACADVER", "$INSUNITS", "$MEASUREMENT"):
                next(fields)
                text = next(fields).strip()
                yield "HEADER", {value: text if value == "$ACADVER" else int(text)}
            elif section == "ENTITIES" and code in (5, 6, 8, 10, 20, 30, 11, 21, 31, 67):
                attrs.setdefault(code, value)
        if kind != "EOF":
            raise ValueError(f"缺少 EOF 记录 {path}")


def scan(path):
    counts: Counter = Counter()
    header: dict = {}
    rows = []
    for kind, attr in records(path):
        if kind == "HEADER":
            header.update(attr)
            continue
        counts[kind] += 1
        if kind == "LINE":
            a, b = [
                [Decimal(attr[10 + i]), Decimal(attr[20 + i]), Decimal(attr.get(30 + i, "0"))] for i in (0, 1)
            ]
            # 独立用十进制平方和与平方阈值比较，无须调用生产代码的距离函数。
            zero = sum((x - y) ** 2 for x, y in zip(a, b)) < Decimal("1e-12")
            category = "degenerate" if zero else "vertical" if a[:2] == b[:2] else "regular"
            rows.append(
                [
                    attr[5],
                    attr.get(8, "0"),
                    attr.get(6, "BYLAYER").upper(),
                    list(map(float, a)),
                    list(map(float, b)),
                    category,
                ]
            )
    return header, counts, rows


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(manifest, run=None):
    results = {}
    for case in load(manifest)["cases"]:
        for key, name in (("arch_dxf", "architecture"), ("struct_dxf", "structure")):
            title = case["case_key"] + "/" + name
            header, counts, rows = scan(Path(case[key]))
            cats = Counter(r[-1] for r in rows)
            results[title] = {
                "header": header,
                "counts": dict(counts),
                "categories": dict(cats),
                "example": next((r for r in rows if r[0] == "E7BE"), None),
            }
            print(
                title,
                counts["LINE"],
                cats["degenerate"],
                cats["vertical"],
                header.get("$INSUNITS"),
                flush=True,
            )
            if run:
                base = run / case["case_id"]
                meta = load(base / f"raw_meta_{name}.json")
                stats = load(base / f"entity_stats_{name}.json")
                assert meta["header"] == header, (title, meta["header"], header)
                assert stats["entity_counts"] == dict(counts), (title, counts, stats["entity_counts"])
                items = load(base / f"raw_lines_{name}.json")
                zeros = load(base / f"degenerate_lines_{name}.json")
                assert [z["handle"] for z in zeros] == [r[0] for r in rows if r[-1] == "degenerate"]
                for r, t in zip(rows, items, strict=True):
                    actual = [
                        t["handle"],
                        t["layer"],
                        t["linetype"].upper(),
                        t["raw_start"],
                        t["raw_end"],
                        t["kind"],
                    ]
                    assert actual == r, (title, actual, r)
    print(
        "图纸",
        len(results),
        "直线",
        sum(r["counts"]["LINE"] for r in results.values()),
        "逐项相同" if run else "基线",
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("独立复核必须开启断言")
    data = audit(args.manifest, args.run)
    if args.baseline:
        with args.baseline.open("x", encoding="utf8") as out:
            json.dump(data, out, ensure_ascii=False, indent=2)
