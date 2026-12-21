"""从 P04 的毫米世界坐标提取图框、主标题和可复核的图纸位置。"""

from collections import Counter
import json
import math
import re

from ezdxf.lldxf.encoding import decode_mif_to_unicode
from shapely import STRtree, box, points

from cad2bim.views.dxf_utils import is_grid_line_layer
from cad2bim.views.plan_splitter import parse_floor_plan_title


FRAME = re.compile(r"FRAME|PLOT|FR-LINE|TLBK|TITLE|图框|BORDER|^TK$|yichutu", re.I)
STAMP = re.compile(r"FR-LINE|TK$|TITLE|图框|TLBK", re.I)
SHEET = re.compile(r"(?:[A-Z]{1,3}-\d{1,3}|[A-Z]{1,2}\d{2}(?:-\d+)?)")
DETAIL = re.compile(r"详图|大样|节点|放大图|楼梯|构造图")
GRID_MIN_MM = 2000
AXIS_TOL_MM = 10
LEVEL = re.compile(r"[±+-]?\d{1,2}\.\d{1,3}")
STRUCTURE = re.compile(
    r"(?P<floor>.*?)(?:空心板结构施工图|(?:结构)?(?:梁|板)配筋图|结构平面(?:布置|及板配筋)?图)$"
)
HEIGHT_TITLE = re.compile(
    r"^(?:标高)?(?P<heights>[+-]?\d+\.\d+(?:、[+-]?\d+\.\d+)*)[m米]?(?:处)?(?:系梁|梁|楼板|屋面板)?结构平面图$"
)
COLUMNS = re.compile(r"^(.+?)(?:板面)?[~～至](.+?)(?:板面)?(?:墙柱结构|柱)平面图$")
METRE = re.compile(r"[+-]?\d{1,2}\.\d{1,3}m")
REFERENCE = re.compile(r"详见|参见|见[建结]施|详[建结]施|见.{0,12}(?:大样|详图)|详(?:图号|[A-Z]+-?\d)")


def inside(bounds, x, y, tol=0):
    left, b, r, t = bounds
    return left - tol <= x <= r + tol and b - tol <= y <= t + tol


def flat_records(path, item):
    """按 P04 每行一个对象的数组格式读，截断、混图、重复编号均拒收。"""
    seen = set()
    counts: Counter[str] = Counter()
    end = False
    with path.open(encoding="utf8") as stream:
        for i, line in enumerate(stream):
            line = line.strip()
            if not line:
                continue
            if end or (i == 0 and not line.startswith("[")) or line[-1] not in ",]":
                raise ValueError("P04 几何数组损坏")
            end = line.endswith("]")
            row = json.loads(line[int(i == 0) : -1])
            if (
                row["file"] != item["file"]
                or row["id"] in seen
                or row["id"] != "/".join([*row["insert_path"], row["handle"]])
            ):
                raise ValueError("图源或对象编号不一致")
            seen.add(row["id"])
            counts[row["type"]] += 1
            yield row
    if not end or len(seen) != item["objects"] or counts != item["counts"]:
        raise ValueError("P04 对象数、类型或结束标记不符")


def is_frame(row):
    if row["type"] not in {"LWPOLYLINE", "POLYLINE"} or not FRAME.search(row["layer"]):
        return False
    x, y, r, t = row["bbox_mm"]
    if r - x < 14000 or t - y < 9000:
        return False
    pts = row["paths_mm"][0]
    if not 4 <= len(pts) <= 7 or not (row.get("closed") or pts[0] == pts[-1]):
        return False
    corners = set()
    for a, b, *_ in pts:
        if min(abs(a - x), abs(a - r)) > 20 or min(abs(b - y), abs(b - t)) > 20:
            return False
        corners.add((a > (x + r) / 2, b > (y + t) / 2))
    return len(corners) == 4 and all(
        abs(a[0] - b[0]) <= 20 or abs(a[1] - b[1]) <= 20 for a, b in zip(pts, pts[1:])
    )


def outer_frames(frames):
    def area(f):
        x, y, r, t = f["bbox_mm"]
        return (r - x) * (t - y)

    keep: list[dict] = []
    for row in sorted(frames, key=area, reverse=True):
        x, y, r, t = row["bbox_mm"]
        if not any(inside(f["bbox_mm"], x, y, 100) and inside(f["bbox_mm"], r, t, 100) for f in keep):
            keep.append(row)
    return sorted(keep, key=lambda f: (-round(f["bbox_mm"][1] / 10000), f["bbox_mm"][0]))


def collect(rows):
    frames, labels, axes, paths = [], [], [], []
    for r in rows:
        x, y, u, v = r["bbox_mm"]
        if not (x <= u and y <= v and all(math.isfinite(c) for c in (x, y, u, v))):
            raise ValueError("几何范围无效")
        if r["type"] in ("TEXT", "MTEXT", "ATTRIB"):
            text = re.sub(r"\s+", "", decode_mif_to_unicode(r["text"])).replace("～", "~")
            if text:
                labels.append(
                    dict(
                        id=r["id"],
                        layer=r["layer"],
                        text=text,
                        raw_text=r.get("raw_text") or r["text"],
                        x=x,
                        y=y,
                        height=r["height_mm"],
                        anchor_mm=r["anchor_mm"][:2],
                    )
                )
            continue
        if is_frame(r):
            frames.append(dict(id=r["id"], bbox_mm=r["bbox_mm"], layer=r["layer"]))
        if (
            r["type"] == "LINE"
            and is_grid_line_layer(r["layer"])
            and max(u - x, v - y) >= GRID_MIN_MM
            and min(u - x, v - y) < 1
        ):
            axes.append(((x + u) / 2, (y + v) / 2, "X" if u - x < 1 else "Y", r["id"]))
        if r["type"] not in {"HATCH", "POINT", "DIMENSION", "SOLID"}:
            for path in r["paths_mm"]:
                if len(path) > 1:
                    paths.append([round(c, 1) for p in path for c in p[:2]])
    return outer_frames(frames), labels, axes, paths


def local_grid(bounds, axes):
    grid = {}
    for direction in ("X", "Y"):
        lines = sorted(
            (x if d == "X" else y, k) for x, y, d, k in axes if d == direction and inside(bounds, x, y)
        )
        unique: list[dict] = []
        for c, k in lines:
            if not unique or abs(c - unique[-1]["mm"]) > AXIS_TOL_MM:
                unique.append({"mm": c, "id": k})
        grid[direction] = unique
    return grid


def in_stamp(t, bounds):
    x, y, r, h = bounds
    rx, ry = (t["x"] - x) / (r - x), (t["y"] - y) / (h - y)
    return (
        (rx > 0.845 and ry < 0.235)
        or (rx < 0.09 and ry < 0.12 and bool(STAMP.search(t["layer"])))
        or (rx > 0.9 and ry > 0.85 and t["layer"] == "A-Anno-Note")
    )


def sheet_number(stamp, bounds):
    x, y, r, h = bounds
    ranked = []
    for a in stamp:
        s = a["text"]
        pos = (a["x"] - x) / (r - x)
        if (
            SHEET.fullmatch(s)
            and (pos > 0.86 or pos < 0.08)
            and (STAMP.search(a["layer"]) or "ANNO" in a["layer"].upper())
        ):
            ranked.append((0 if STAMP.search(a["layer"]) else 1, -pos, s, a))
        elif match := re.fullmatch(r"第(\d+)页", s):
            ranked.append((0, -pos, match[1], a))
        elif (
            s.isdigit()
            and (pos > 0.90 and (a["y"] - y) / (h - y) < 0.05 or pos < 0.06 and (a["y"] - y) / (h - y) < 0.08)
            and STAMP.search(a["layer"])
        ):
            ranked.append((0, pos, s, a))
    return min(ranked, key=lambda r: r[:2])[2:] if ranked else (None, None)


def floor_ids(s):
    data = parse_floor_plan_title(s.replace("层~", "~") + "平面图")
    return data["storey_ids"] if data else []


def plan_info(s, discipline):
    if len(s) > 36 or re.search(r"详|见|楼梯|示意|放大|局部|说明|目录|小屋面", s):
        return None
    if discipline == "architecture":
        parsed = parse_floor_plan_title(s)
        return ("建筑平面", parsed["storey_ids"], []) if parsed else None
    if m := re.fullmatch(
        r"(基础顶?|(?:标高)?[+-]?\d+\.\d+)[~至](?:标高)?([+-]?\d+\.\d+)m?柱(?:结构|配筋)平面图", s
    ):
        return ("柱墙标高区段", [], [round(float(z) * 1000) for z in re.findall(r"[+-]?\d+\.\d+", s)])
    if m := HEIGHT_TITLE.fullmatch(s):
        return ("结构平面", [], [round(float(i) * 1000) for i in m["heights"].split("、")])
    if m := COLUMNS.fullmatch(s):
        low, high = m.groups()
        start = ["F1"] if low in ("基顶", "基础顶") else floor_ids(low)
        stop = floor_ids(high)
        if start and stop and start[0][0] == stop[0][0] == "F" and int(stop[0][1:]) > int(start[0][1:]):
            return ("柱墙区段", [f"F{i}" for i in range(int(start[0][1:]), int(stop[0][1:]))], [])
        if start and stop == ["RF"]:
            return ("柱墙至屋面", start, [])
    if m := STRUCTURE.fullmatch(s):
        prefix = m["floor"]
        ids = ["ATTIC"] if prefix == "闷顶层" else floor_ids(prefix)
        if ids:
            return ("结构平面", ids, [])
    return None


def joined_title(t, ts, bounds):
    """仅拼接同一基线左邻的标高，保留两个来源编号。"""
    s = t["text"]
    if not re.fullmatch(r"(?:柱|系梁|梁|楼板|屋面板)结构平面图", s):
        return s, []
    w = bounds[2] - bounds[0]
    left = [
        a
        for a in ts
        if (
            METRE.fullmatch(a["text"])
            or (s == "柱结构平面图" and re.fullmatch(r"基础顶|(?:\d+\.\d+)?~\d+\.\d+m", a["text"]))
        )
        and 0 < t["x"] - a["x"] < 0.12 * w
        and abs(t["y"] - a["y"]) < 0.65 * t["height"]
        and a["height"] >= 0.6 * t["height"]
    ]
    if s == "柱结构平面图":
        left.sort(key=lambda a: a["x"])
        full = "".join(a["text"] for a in left) + s
        return (full, left) if plan_info(full, "structure") else (s, [])
    return (left[0]["text"] + s, left) if len(left) == 1 else (s, [])


def sub_box(bounds, main, others, grid=None):
    """横排按题名之间最宽的轴网空隙切，竖排优先保留上图的下置题名。"""
    xs = [g["mm"] for g in grid["X"]] if grid else []
    ys = [g["mm"] for g in grid["Y"]] if grid else []
    x, y, r, t = bounds
    for other in others:
        if main is other:
            continue
        a, b = main["x"], main["y"]
        c, d = other["x"], other["y"]
        if abs(d - b) > 0.18 * (bounds[3] - bounds[1]):
            split = max(b, d) - 2000
            for low, high in zip(ys, ys[1:]):
                if min(b, d) < low < split < high:
                    split = min(max(b, d) - 500, (low + high) / 2)
                    break
            if b > d:
                y = max(split, y)
            else:
                t = min(split, t)
        elif abs(c - a) > 0.18 * (bounds[2] - bounds[0]):
            mid = (a + c) / 2
            gaps = [
                (right - left, (left + right) / 2)
                for left, right in zip(xs, xs[1:])
                if min(a, c) < left < right < max(a, c) and abs((left + right) / 2 - mid) < 0.3 * abs(c - a)
            ]
            if gaps:
                mid = max(gaps, key=lambda p: p[0])[1]
            if a > c:
                x = max(mid, x)
            else:
                r = min(mid, r)
    return [x, y, r, t]


def spot_levels(ts, bounds, storeys):
    values: dict[int, list[dict]] = {}
    for a in ts:
        s = a["text"]
        if (
            inside(bounds, a["x"], a["y"])
            and LEVEL.fullmatch(s)
            and (len(s.split(".")[1]) == 3 or "ELEV" in a["layer"].upper())
        ):
            values.setdefault(round(float(s.replace("±", "")) * 1000), []).append(a)
    if not values:
        return []
    if len(storeys) == 1:
        # 以重复出现的完成面为线索，同频且相差较远时不武断指定。
        ranked = sorted(values, key=lambda n: (-len(values[n]), abs(n) if storeys == ["F1"] else -n))
        best = ranked[0]
        if storeys in (["M1"], ["RF"]) and len(values) <= 3:
            return [{"storey_id": storeys[0], "mm": n, "source": values[n][0]} for n in ranked]
        if storeys == ["F1"] and 0 in values:
            best = 0
        elif len(ranked) > 1 and len(values[best]) == len(values[ranked[1]]) and abs(best - ranked[1]) > 400:
            return []
        levels = [best]
    elif len(values) == len(storeys):
        levels = sorted(values)
    else:
        return []
    return [{"storey_id": sid, "mm": n, "source": values[n][0]} for sid, n in zip(storeys, levels)]


def classify(frame, ts, axes, case_key, discipline, number, exclusions):
    bounds = frame["bbox_mm"]
    stamp = [a for a in ts if in_stamp(a, bounds)]
    sheet, sheet_src = sheet_number(stamp, bounds)
    title_candidates = [
        a
        for a in stamp
        if re.search("图|说明|做法|大样|门窗表|目录|详表|专篇|材料表", a["text"])
        and 3 <= len(a["text"]) <= 30
        and not re.search("图纸比例|施工图$|图号|图名|图别|图纸名称|图审|出图|详见|[。；]", a["text"])
    ]
    sheet_title = max(
        title_candidates, key=lambda a: (bool(STAMP.search(a["layer"])), a["height"], a["x"]), default=None
    )
    directory = next(
        (
            a
            for a in ts
            if re.fullmatch(r".{0,8}(?:图纸目录|图纸一览表|图目)(?:[（(].{1,3}[)）])?", a["text"])
        ),
        None,
    )
    grid = local_grid(bounds, axes)
    grid_ok = all(len(g) >= 2 for g in grid.values())
    evidence = []
    plans = []
    details = []
    for a in ts:
        s, parts = joined_title(a, ts, bounds)
        info = plan_info(s, discipline)
        if not info and not (
            2 <= len(s) <= 28
            and re.search(
                r"图$|大样|详图|节点|目录|图[（(].+[）)]$|专篇$|材料表$|工程提示$|施工图设计文件$", s
            )
        ):
            continue
        if in_stamp(a, bounds):
            role = "图签"
        elif directory:
            role = "目录条目"
        elif (
            info
            and sheet_title
            and DETAIL.search(sheet_title["text"])
            and not plan_info(sheet_title["text"], discipline)
        ):
            role = "详图"
            details.append(a)
        elif info and grid_ok:
            role = "主标题"
            plans.append((a, s, info, parts))
        elif info:
            role = "轴网不足"
        elif DETAIL.search(s):
            role = "详图"
            details.append(a)
        else:
            role = "其他题名"
        evidence.append({**a, "role": role})
    reason = next((e for e in exclusions if any(e["keyword"] in a["text"] for a in title_candidates)), None)
    prefix = "A" if discipline == "architecture" else "S"
    frame_id = f"{prefix}{number:03d}"
    fid = f"{case_key}/{prefix}/{frame['id']}"
    common = dict(
        frame_id=frame_id, case_key=case_key, discipline=discipline, sheet_number=sheet, exclusion=reason
    )
    views = []
    for title, s, (kind, ids, heights), parts in plans:
        bbox = sub_box(bounds, title, [p[0] for p in plans], grid)
        views.append(
            dict(
                **common,
                view_id=f"{fid}/{title['id']}",
                kind=kind,
                title=s,
                source=title,
                prefix_sources=parts,
                bbox_mm=bbox,
                storey_ids=ids,
                heights_mm=heights,
                grid=local_grid(bbox, axes),
                levels=spot_levels(ts, bbox, ids) if discipline == "architecture" else [],
            )
        )
    for v in views:
        if sum(w["bbox_mm"] == v["bbox_mm"] for w in views) > 1:
            v["review"] = "相邻标题无法可靠分界"
    if directory:
        kind = "目录"
    elif views:
        kind = "平面"
    elif (not sheet_title and details) or (sheet_title and DETAIL.search(sheet_title["text"])):
        kind = "详图"
    else:
        kind = "其他"
    if reason:
        kind = "排除"
    selected = directory or sheet_title or max(details, key=lambda a: a["height"], default=None)
    if not selected and not plans:
        selected = max((a for a in evidence if len(a["text"]) <= 24), key=lambda a: a["height"], default=None)
    title = " / ".join(v["title"] for v in views) or (selected["text"] if selected else "题名待核")
    if not views:
        views.append(
            dict(
                **common,
                view_id=fid,
                kind=kind,
                title=title,
                source=selected,
                bbox_mm=bounds,
                storey_ids=[],
                heights_mm=[],
                levels=[],
                grid=grid,
                prefix_sources=[],
            )
        )
    refs = [a for a in ts if not in_stamp(a, bounds) and not directory and REFERENCE.search(a["text"])]
    return dict(
        **common,
        source=frame,
        kind=kind,
        title=title,
        bbox_mm=bounds,
        sheet_source=sheet_src,
        stamp_title=sheet_title,
        title_evidence=evidence,
        view_ids=[v["view_id"] for v in views],
        references=refs,
    ), views


def catalog(rows, case_key, discipline, exclusions):
    frames, labels, axes, paths = collect(rows)
    if not frames or not labels:
        raise ValueError("未找到可定位的图框或文字")
    tree = STRtree(points([(a["x"], a["y"]) for a in labels]))
    result: dict = dict(
        case_key=case_key,
        discipline=discipline,
        unit="mm",
        coordinate_system="WCS",
        frames=[],
        views=[],
        empty_frames=[],
    )
    for frame in frames:
        texts = [labels[i] for i in sorted(tree.query(box(*frame["bbox_mm"])))]
        if not texts or all(re.fullmatch(r"A\d1[:：]\d+", a["text"]) for a in texts):
            result["empty_frames"].append(frame)
            continue
        entry, views = classify(
            frame, texts, axes, case_key, discipline, len(result["frames"]) + 1, exclusions
        )
        result["frames"].append(entry)
        result["views"].extend(views)
    if not result["frames"]:
        raise ValueError("所有图框均无文字，请人工检查")
    return (
        result,
        paths,
        [[round(a["x"], 1), round(a["y"], 1), round(a["height"], 1), a["text"]] for a in labels],
    )
