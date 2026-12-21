"""按题号、专业、楼层及双向轴网组织目录。没有唯一出处的详图只列待查。"""

from collections import Counter
from copy import deepcopy
import re

from cad2bim.views.catalog import AXIS_TOL_MM, inside

LEVEL_TOL_MM = 400
REF = re.compile(
    r"(?:详见|参见|详|见)(?P<disc>[建结]施)?(?:图号|图纸|图)?[：:]?(?P<code>[A-Z]{1,3}-?\d{2,3}(?:-\d+)?|\d{1,3})(?![A-Za-z0-9.-])"
)
NAME_REF = re.compile(r"(?:详见|参见|详|见)(?P<disc>[建结]施)?(?P<name>[\w#、]{0,15}?(?:大样|详图)(?:图)?)")


def floor_order(s):
    if s.startswith("B"):
        return -int(s[1:])
    if s.startswith("F"):
        return int(s[1:])
    return {"ATTIC": 1000, "M1": 1001, "RF": 1002}.get(s, 1003)


def align_grid(left, right):
    """用两轴之间的距离核对同层候选，避免依赖两份图的绝对原点。"""
    out = {}
    for axis in ("X", "Y"):
        a, b = left[axis], right[axis]
        if min(len(a), len(b)) < 2:
            return {}
        # 任取一对同向轴对齐后，统计能重合的轴线，留存两端的原始编号。
        shifts = Counter(round(y["mm"] - x["mm"]) for x in a for y in b)
        best: list[tuple[dict, dict]] = []
        for delta, _ in shifts.most_common(24):
            pairs = []
            j = 0
            for x in a:
                u = x["mm"] + delta
                while j < len(b) and b[j]["mm"] < u - AXIS_TOL_MM / 2:
                    j += 1
                if j < len(b) and abs(b[j]["mm"] - u) <= AXIS_TOL_MM / 2:
                    pairs.append((x, b[j]))
                    j += 1
            if len(pairs) > len(best):
                best = pairs
        if len(best) < 2:
            return {}
        first, r = best[0], best[-1]
        out[axis] = dict(
            count=len(best),
            arch_span_mm=round(r[0]["mm"] - first[0]["mm"], 2),
            struct_span_mm=round(r[1]["mm"] - first[1]["mm"], 2),
            arch_ids=[first[0]["id"], r[0]["id"]],
            struct_ids=[first[1]["id"], r[1]["id"]],
        )
    return out


def column_span(v, levels, arch):
    """柱墙按下闭上开区间列出，任一端不清楚就不推断其覆盖层。"""
    heights = v["heights_mm"]
    ids = sorted(
        {s for a in arch if not a["exclusion"] and not a.get("review") for s in a["storey_ids"]},
        key=floor_order,
    )
    endpoints = []
    if len(heights) == 1:
        if not ids or ids[0] != "F1":
            return False
        endpoints.append("F1")
    for h in heights:
        found = {a["storey_id"] for a in levels if abs(a["mm"] - h) <= LEVEL_TOL_MM}
        if len(found) != 1:
            return False
        endpoints.append(found.pop())
    start, stop = map(ids.index, endpoints)
    if start >= stop:
        return False
    v["storey_ids"] = ids[start:stop]
    return True


def resolve_heights(arch, struct):
    levels = [a for v in arch for a in v["levels"] if not v["exclusion"] and not v.get("review")]
    top = max(
        (int(s[1:]) for v in arch if not v["exclusion"] for s in v["storey_ids"] if s.startswith("F")),
        default=0,
    )
    for v in struct:
        if v["kind"] == "柱墙至屋面" and v["storey_ids"][0].startswith("F"):
            start = int(v["storey_ids"][0][1:])
            v["storey_ids"] = [f"F{i}" for i in range(start, max(start, top) + 1)]
        if not v["heights_mm"]:
            continue
        v.pop("unmatched_mm", None)
        v["level_matches"] = []
        v["storey_ids"] = []
        if v["kind"] == "柱墙标高区段":
            if not column_span(v, levels, arch):
                v["unmatched_mm"] = v["heights_mm"]
            continue
        for h in v["heights_mm"]:
            hits = [a for a in levels if abs(a["mm"] - h) <= LEVEL_TOL_MM]
            if len({a["storey_id"] for a in hits}) != 1:
                v.setdefault("unmatched_mm", []).append(h)
                continue
            a = min(hits, key=lambda x: abs(x["mm"] - h))
            v["level_matches"].append(
                {"storey_id": a["storey_id"], "arch_mm": a["mm"], "struct_mm": h, "source": a["source"]}
            )
            if a["storey_id"] not in v["storey_ids"]:
                v["storey_ids"].append(a["storey_id"])


def pair(a, b, sid):
    if (
        a["case_key"] != b["case_key"]
        or a["discipline"] != "architecture"
        or b["discipline"] != "structure"
        or any(v["exclusion"] or v.get("review") or sid not in v["storey_ids"] for v in (a, b))
    ):
        return None
    grid = align_grid(a["grid"], b["grid"])
    if not grid:
        return None
    level = next((s for s in b.get("level_matches", []) if s["storey_id"] == sid), None)
    if (
        b["heights_mm"]
        and b["kind"] != "柱墙标高区段"
        and (not level or level["source"]["id"] not in {m["source"]["id"] for m in a["levels"]})
    ):
        return None
    reason = "双方标题均覆盖该层"
    if level:
        reason = f"建筑标高 {level['arch_mm']} mm，结构标高 {level['struct_mm']} mm，相差 {abs(level['struct_mm'] - level['arch_mm'])} mm"
    elif b["kind"].startswith("柱墙"):
        reason = "柱墙区段覆盖该层，按下端计，上端楼板另列"
    return dict(
        architecture=a["view_id"],
        structure=b["view_id"],
        storey_id=sid,
        grid=grid,
        level=level,
        reason=reason,
    )


def detail_name(s):
    return s.removesuffix("大样图") + "大样" if s.endswith("大样图") else s


def references(frames, views):
    result = []
    for f in frames:
        for a in f["references"]:
            s = a["text"]
            codes = [m for m in REF.finditer(s) if m["disc"] or not m["code"].isdigit()]
            # 图号是强约束。禁止把同一处失效的图号回退成模糊标题。
            matches = [
                *codes,
                *(
                    m
                    for m in NAME_REF.finditer(s)
                    if not any(c.start() <= m.start() < c.end() for c in codes)
                ),
            ]
            for m in matches:
                code = m.groupdict().get("code")
                disc = m["disc"]
                name = m.groupdict().get("name", "")
                discipline = {"建施": "architecture", "结施": "structure"}.get(disc, f["discipline"])
                candidates = [
                    g
                    for g in frames
                    if g["discipline"] == discipline
                    and g["case_key"] == f["case_key"]
                    and (g["sheet_number"] == code if code else detail_name(g["title"]) == detail_name(name))
                ]
                target = None
                if not candidates:
                    reason = "找不到对应图号或完整题名"
                elif len(candidates) > 1:
                    reason = "有多个同名或同号目标"
                elif candidates[0]["exclusion"]:
                    reason = "目标在题规排除区"
                elif candidates[0]["kind"] != "详图":
                    reason = "目标用途未确认为详图"
                elif candidates[0]["frame_id"] == f["frame_id"]:
                    reason = "指向本图，需核对节点"
                else:
                    target = candidates[0]["frame_id"]
                    reason = "图号唯一" if code else "详图题名唯一"
                owners = [
                    v["view_id"]
                    for v in views
                    if v["view_id"] in f["view_ids"] and inside(v["bbox_mm"], a["x"], a["y"])
                ]
                result.append(
                    dict(
                        source_frame=f["frame_id"],
                        source_sheet=f["sheet_number"],
                        source=a,
                        view_ids=owners,
                        reference=m[0],
                        discipline=discipline,
                        target=target,
                        reason=reason,
                    )
                )
    return result


def build_index(architecture, structure):
    if (
        architecture["case_key"] != structure["case_key"]
        or architecture["discipline"] != "architecture"
        or structure["discipline"] != "structure"
    ):
        raise ValueError("双图题号或专业不符")
    arch, struct = architecture["views"], structure["views"]
    resolve_heights(arch, struct)
    frames = architecture["frames"] + structure["frames"]
    views = arch + struct
    if len({v["view_id"] for v in views}) != len(views):
        raise ValueError("视图编号重复")
    refs = references(frames, views)
    floors = []
    for sid in sorted({s for v in views if not v["exclusion"] for s in v["storey_ids"]}, key=floor_order):
        aa, bb = (
            [v for v in group if sid in v["storey_ids"] and not v["exclusion"]] for group in (arch, struct)
        )
        pairs = [p for a in aa for b in bb if (p := pair(a, b, sid))]

        def rank(p):
            v = next(v for v in bb if v["view_id"] == p["structure"])
            return (
                v["kind"].startswith("柱墙"),
                bool(re.search("梁|板配筋图$", v["title"]) and "结构平面及" not in v["title"]),
                -sum(g["count"] for g in p["grid"].values()),
            )

        pairs.sort(key=rank)
        ids = {v["view_id"] for v in aa + bb}
        status = (
            "双向轴距通过" if pairs else "缺建筑图" if not aa else "缺结构图" if not bb else "轴距或分界待核"
        )
        floors.append(
            dict(
                storey_id=sid,
                architecture=[v["view_id"] for v in aa],
                structure=[v["view_id"] for v in bb],
                pairs=pairs,
                status=status,
                references=[i for i, r in enumerate(refs) if ids.intersection(r["view_ids"])],
            )
        )
    return dict(
        case_key=architecture["case_key"],
        unit="mm",
        coordinate_system="WCS",
        axis_tolerance_mm=AXIS_TOL_MM,
        level_tolerance_mm=LEVEL_TOL_MM,
        floors=floors,
        references=refs,
        unresolved=[i for i, r in enumerate(refs) if not r["target"]],
        review=[v["view_id"] for v in views if v.get("review") or v.get("unmatched_mm")],
        views=[
            {
                k: v[k]
                for k in (
                    "view_id",
                    "discipline",
                    "frame_id",
                    "sheet_number",
                    "title",
                    "kind",
                    "bbox_mm",
                    "storey_ids",
                    "source",
                    "exclusion",
                )
            }
            for v in views
        ],
    )


def demo():
    """独立副本里同名异层、移除详图并保留同名干扰项。"""
    frames = []
    views = []
    for i, (sid, sheet, title) in enumerate(
        [
            ("F1", "A-01", "标准层平面图"),
            ("F2", "A-02", "标准层平面图"),
            ("", "A-03", "节点大样"),
            ("", "A-04", "节点大样"),
        ]
    ):
        x = i * 30000
        src = dict(
            id=f"T{i}", text="详见A-03", raw_text="详见 A-03", anchor_mm=[x + 1000, 3000], x=x + 1000, y=3000
        )
        f = dict(
            frame_id=f"A{i + 1:03d}",
            case_key="demo",
            discipline="architecture",
            title=title,
            kind="平面" if sid else "详图",
            sheet_number=sheet,
            exclusion=None,
            view_ids=[sheet],
            references=[src] if i == 0 else [],
        )
        frames.append(f)
        views.append(
            dict(
                view_id=sheet,
                bbox_mm=[x, 0, x + 24000, 16000],
                storey_ids=[sid] if sid else [],
                title=title,
                sheet_number=sheet,
            )
        )
    subset = deepcopy(frames)
    subset.pop(2)
    return dict(
        views=views,
        original=references(frames, views),
        removed=references(subset, [v for v in views if v["view_id"] != "A-03"]),
    )
