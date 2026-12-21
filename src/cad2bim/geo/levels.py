"""从说明、立剖面和板面表提取两套独立标高。所有候选保留图号和文字来源。"""

from collections import defaultdict
from decimal import Decimal
import re

ARCH = "arch_finish_z_mm"
STRUCT = "struct_top_z_mm"
NUM = re.compile(r"[±+]?(-?\d{1,2}(?:\.\d{1,3})?)(?:[（(](-?\d+F|屋顶|RF)[）)])?")
FLOOR = {"闷顶层": "ATTIC", "大屋面层": "RF", "屋顶": "RF", "RF": "RF"}


def mm(text):
    return int(Decimal(text) * 1000)


def floor_code(label):
    if label in FLOOR:
        return FLOOR[label]
    if re.fullmatch(r"-?[1-9]\d*F?", label):
        n = int(label.rstrip("F"))
        return ("B" if n < 0 else "F") + str(abs(n))
    return None


def source(f, t, kind, **extra):
    return dict(
        sheet_number=f["sheet_number"],
        frame_id=f["frame_id"],
        kind=kind,
        **{k: t[k] for k in ("id", "text", "x", "y", "layer")},
        **extra,
    )


def by_frame(doc, texts):
    for f in doc["frames"]:
        if f["exclusion"]:
            continue
        vs = [
            v
            for v in doc["views"]
            if v["frame_id"] == f["frame_id"] and not v["exclusion"] and not v.get("review")
        ]
        a, b, c, d = f["bbox_mm"]
        yield f, vs, [t for t in texts if a <= t["x"] <= c and b <= t["y"] <= d]


def resolve(sids, evidence):
    """同层同类有矛盾就留空，保留全部原文，不按多数票填值。"""
    floors = []
    for sid in sids:
        row: dict = dict(storey_id=sid, issues=[], sources={})
        for key, name in ((ARCH, "建筑完成面"), (STRUCT, "结构板顶")):
            hits = [e for e in evidence if e["storey_id"] == sid and e["field"] == key]
            values = sorted({e["mm"] for e in hits})
            row["sources"][key] = hits
            row[key] = values[0] if len(values) == 1 else None
            if not values:
                row["issues"].append(name + "缺值")
            elif len(values) > 1:
                row["issues"].append(name + "冲突 " + " / ".join(map(str, values)) + " mm")
        row["status"] = "待查" if row["issues"] else "双值齐全"
        floors.append(row)
    return floors


def sections(doc, texts, hints, explicit, add, notes):
    """平面点标高仅用于定位楼层。高度取立剖面原文，要求同列与零点的高差相符或有显式层号。"""
    for f, views, ts in by_frame(doc, texts):
        title = next((v["title"] for v in views if re.search("立面图|剖面图", v["title"])), None)
        if not title:
            continue
        nums = [(t, mm(m[1]), m[2]) for t in ts if (m := NUM.fullmatch(t["text"]))]
        zeros = [t for t, z, _ in nums if not z and "." in t["text"]]
        tags = [t for t in ts if t["text"] in ("(结)", "（结）")]
        roof = {h for h in hints.get("RF", ()) if any(value == h for _, value, _ in nums)}
        for t, z, tag in nums:
            src = source(f, t, "建筑立剖面", title=title)
            if tag:
                add(floor_code(tag), ARCH, z, src)
                continue
            zero = next(
                (
                    a
                    for a in zeros
                    if abs(t["x"] - a["x"]) <= 450
                    and abs(t["y"] - a["y"] - z) <= 100
                    and t["layer"] == a["layer"]
                ),
                None,
            )
            # 同一屋面平面与立剖面都存在多种高度时，不能按字高位置强行挑一个。
            if len(roof) > 1 and z in roof and any(abs(t["x"] - a["x"]) <= 450 for a in zeros):
                notes.append(dict(storey_id="RF", mm=z, reason="屋面多个标高，适用范围待查", source=src))
                continue
            if not zero:
                continue
            src.update(datum_id=zero["id"], datum_text=zero["text"])
            possible = {s for s, values in hints.items() if any(abs(z - v) <= 150 for v in values)}
            fixed = {s for s, v in explicit.items() if v == z}
            if fixed:
                possible = fixed
            if len(possible) != 1:
                continue
            sid = next(iter(possible))
            if any(abs(a["x"] - t["x"]) < 1700 and abs(a["y"] - t["y"]) < 400 for a in tags):
                notes.append(dict(storey_id=sid, mm=z, reason="带（结）标记，不能认作建筑完成面", source=src))
            else:
                add(sid, ARCH, z, src)


def slab_tables(f, ts, add, notes):
    """两类表格分别按同排及错行排版取值，须有对应表头。"""
    for head in ts:
        if head["text"] not in ("标高Hs（m）", "标高（m）"):
            continue
        stagger = head["text"] == "标高（m）"
        x, y = head["x"], head["y"]
        nearby = [t for t in ts if -3100 < t["x"] - x < 300 and -200 < t["y"] - y < 15000]
        label = "主楼层号" if stagger else "楼层"
        col = next((t for t in nearby if t["text"] == label and abs(t["y"] - y) < 240), None)
        if not col or (
            stagger and not any(t["text"] == "结构板面" and abs(t["y"] - y) < 450 for t in nearby)
        ):
            continue
        for t in nearby:
            if not re.fullmatch(r"-?\d{1,2}\.\d{1,3}", t["text"]) or abs(t["x"] - x) > (
                520 if stagger else 150
            ):
                continue
            rows = [
                a
                for a in nearby
                if abs(a["x"] - col["x"]) < 450
                and abs(a["y"] - t["y"] - (140 if stagger else 0)) < (100 if stagger else 75)
            ]
            if len(rows) != 1:
                continue
            row = rows[0]
            sid = floor_code(row["text"])
            z = mm(t["text"])
            src = source(
                f,
                t,
                "结构层高表",
                title=row["text"] + " · " + head["text"],
                row_id=row["id"],
                heading_id=head["id"],
            )
            if sid:
                add(sid, STRUCT, z, src)
            elif row["text"] in ("基顶", "坡屋面", "小屋面层"):
                notes.append(
                    dict(storey_id=None, reason=row["text"] + "单列，未指定整层板顶", mm=z, source=src)
                )


def structural(doc, texts, add, notes):
    beams: dict = defaultdict(list)
    standard = []
    for f, views, ts in by_frame(doc, texts):
        slab_tables(f, ts, add, notes)
        for v in views:
            title = v["title"]
            sids = v["storey_ids"]
            if "标准层楼板结构平面图" in title:
                # 仅当标准层板图有连续标高列，并且梁图有相同高度与唯一楼层，才允许关联。
                column = [t for t in ts if re.fullmatch(r"-?\d{1,2}\.\d{3}", t["text"])]
                for t in column:
                    group = [
                        a
                        for a in column
                        if abs(a["x"] - t["x"]) < 500
                        and abs(a["y"] - t["y"]) < 3500
                        and a["layer"] == t["layer"]
                    ]
                    if len(group) >= 3:
                        standard.append(
                            (
                                mm(t["text"]),
                                source(f, t, "标准层楼板标高列", title=title, title_id=v["source"]["id"]),
                            )
                        )
            if not sids:
                continue
            if "柱" not in title and "梁" not in title and "结构平面" in title:
                # 单层优先取完整的基准说明，避免把局部 H 按整层录入。
                base = [
                    (t, mm(m[1]))
                    for t in ts
                    if (m := re.search(r"板面标高均为结构基准楼面标高H=(-?\d{1,2}\.\d{1,3})", t["text"]))
                ]
                if len(sids) == 1 and base:
                    for t, z in base:
                        add(sids[0], STRUCT, z, source(f, t, "板面基准说明", title=title))
                elif any("板面标高均为结构基准楼面标高H" in a["text"] for a in ts):
                    series = sorted(
                        [
                            (mm(m[1]), t)
                            for t in ts
                            if (m := re.fullmatch(r"H=(-?\d{1,2}\.\d{1,3})", t["text"]))
                        ],
                        key=lambda p: p[0],
                    )
                    if len(series) == len(sids) and all(
                        abs(t["x"] - series[0][1]["x"]) < 200 for _, t in series
                    ):
                        for sid, (z, t) in zip(sids, series):
                            add(
                                sid,
                                STRUCT,
                                z,
                                source(f, t, "板面 H 列", title=title, title_id=v["source"]["id"]),
                            )
            if "柱" in title or "结构平面" not in title:
                continue
            for hit in v.get("level_matches", []):
                sid, z = hit["storey_id"], hit["struct_mm"]
                if sid not in sids or z not in v["heights_mm"]:
                    continue
                original = next(
                    (
                        a
                        for a in v["prefix_sources"]
                        if any(mm(s) == z for s in re.findall(r"-?\d{1,2}\.\d{1,3}", a["text"]))
                    ),
                    v["source"],
                )
                if not any(mm(s) == z for s in re.findall(r"-?\d{1,2}\.\d{1,3}", original["text"])):
                    continue
                src = source(f, original, "结构图名", title=title, title_id=v["source"]["id"])
                if "梁" in title:
                    beams[z].append((sid, src))
                else:
                    add(sid, STRUCT, z, src)
    for z, src in standard:
        if len({s for s, _ in beams[z]}) == 1:
            sid, beam = beams[z][0]
            src["corroboration"] = beam
            add(sid, STRUCT, z, src)
    for z, items in beams.items():
        for sid, src in items:
            if sid == "F1":
                notes.append(dict(storey_id=sid, mm=z, reason="梁图高度仅作提示，不能补整层板顶", source=src))


def extract(spec, index, docs, texts):
    sids = [f["storey_id"] for f in index["floors"]]
    notes: list = []
    evidence: list = []
    local = []

    def add(sid, field, z, src):
        if sid in sids:
            evidence.append(dict(storey_id=sid, field=field, mm=z, source=src))

    def line(row):
        return dict(kind="题面", source_line=row["source_line"], text=row["raw_text"])

    explicit = {}
    if spec["datum_mm"] is not None:
        explicit["F1"] = spec["datum_mm"]
        add("F1", ARCH, spec["datum_mm"], line(spec["origin_info"]))
    for e in spec["elevations_mm"]:
        sid, z = e["storey_id"], e["elevation_mm"]
        if e["kind"] == "arch_finish":
            explicit[sid] = z
            add(sid, ARCH, z, line(e))
        else:
            notes.append(dict(storey_id=None, reason=e["storey_name"] + "单列", mm=z, source=line(e)))
    for choice in spec["choices"]:
        for opt in choice["options"]:
            if STRUCT in opt:
                local.append(dict(scope=choice["object"], **opt, source=line(choice), applied=False))
    hints: dict = defaultdict(set)
    allowed = {v for f in index["floors"] for v in f["architecture"]}
    for v in docs["architecture"]["views"]:
        if v["view_id"] in allowed:
            for h in v["levels"]:
                hints[h["storey_id"]].add(h["mm"])
    sections(docs["architecture"], texts["architecture"], hints, explicit, add, notes)
    structural(docs["structure"], texts["structure"], add, notes)
    return dict(floors=resolve(sids, evidence), local_options=local, notes=notes)
