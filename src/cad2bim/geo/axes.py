"""P06 单视图轴网。线段决定位置，圆、文字与引线只提供轴名证据。"""

from collections import defaultdict
from itertools import combinations
import math
import re

from scipy.spatial import KDTree
from shapely import STRtree, box, points

from cad2bim.views.dxf_utils import is_grid_bubble_layer, is_grid_line_layer

RULES = dict(
    min_segment_mm=300,
    min_axis_mm=1500,
    collinear_mm=2,
    angle_deg=0.05,
    gap_mm=12000,
    radius_min_mm=120,
    radius_max_mm=1500,
    direct_mm=20,
    leader_mm=120,
    end_gap_mm=6500,
    parallel_sine=1e-8,
    spacing_mm=10,
)
LABEL = re.compile(r"(?:[1-9]\d?|[A-Z]{1,2})(?:[']|[-/](?:0[1-9A-Z]\d?|[1-9]\d?|[A-Z]{1,2}))?")
NOTE = re.compile("TEXT|NOTE|IDEN|DIM|LEAD|ANNO|标注|引线|轴号|轴标|文字|尺寸|轴圈|起止", re.I)
NON_GRID = re.compile(r"WALL|柱|墙|DOOR|窗|家具|FURN|BEAM|梁|COLUMN|PIPE|HATCH", re.I)
SYMBOL = re.compile("GRID|AXIS|DOTE|轴", re.I)
CENTER = re.compile("CENTER|CENTRE|DOTE|点划|中心线|轴线", re.I)


def sub(p, q):
    return p[0] - q[0], p[1] - q[1]


def dot(p, q):
    return p[0] * q[0] + p[1] * q[1]


def cross(p, q):
    return p[0] * q[1] - p[1] * q[0]


def unit(p, q):
    dx, dy = sub(q, p)
    length = math.hypot(dx, dy)
    return dx / length, dy / length


def at(p, u, t):
    return [p[0] + t * u[0], p[1] + t * u[1]]


def covers(bounds, p):
    return bounds[0] <= p[0] <= bounds[2] and bounds[1] <= p[1] <= bounds[3]


def center_type(name, pattern):
    strokes = [n for n in pattern if n >= 0]
    return bool(
        CENTER.search(name) or (len(strokes) >= 2 and max(strokes) > 0 and min(strokes) <= 0.3 * max(strokes))
    )


def clip(a, b, rect):
    """只在视图内使用线段，防止邻图接上同一条轴。"""
    low, high = 0.0, 1.0
    for j in (0, 1):
        delta = b[j] - a[j]
        if abs(delta) < 1e-10:
            if not rect[j] <= a[j] <= rect[j + 2]:
                return None
            continue
        x, y = sorted(((rect[j] - a[j]) / delta, (rect[j + 2] - a[j]) / delta))
        low = max(low, x)
        high = min(high, y)
        if low >= high:
            return None
    return at(a, sub(b, a), low), at(a, sub(b, a), high)


class Drawing:
    """将 P04 展开对象和 P02 的线型证据一次归入图纸，按 P05 视图取子集。"""

    def __init__(self, rows, meta, lines):
        self.items: list[tuple] = []
        centers = []
        self.background: list[list] = []
        patterns = {k.upper(): v["pattern"] for k, v in meta["linetypes"].items()}
        layers = {k.upper(): v["linetype"] for k, v in meta["layers"].items()}

        def add(p, kind, data):
            if not all(math.isfinite(v) for v in p):
                raise ValueError("非有限坐标")
            self.items.append((kind, data))
            centers.append(p)

        for r in rows:
            t, layer, id = r["type"], r["layer"], r["id"]
            base = {"id": id, "layer": layer}
            if t in ("TEXT", "MTEXT", "ATTRIB"):
                if r.get("invisible"):
                    continue
                name = r["text"].strip().upper().replace("′", "'").replace("／", "/")
                if LABEL.fullmatch(name):
                    pt = r["anchor_mm"][:2]
                    add(
                        pt,
                        "texts",
                        dict(**base, point_mm=pt, label=name, raw_text=r.get("raw_text", name), kind=t),
                    )
                continue
            if t == "CIRCLE":
                radius = math.hypot(*r["radius_x_mm"][:2])
                radius_y = math.hypot(*r["radius_y_mm"][:2])
                if (
                    RULES["radius_min_mm"] <= radius <= RULES["radius_max_mm"]
                    and abs(radius - radius_y) < 0.01 * radius
                ):
                    p = r["center_mm"][:2]
                    add(p, "circles", dict(**base, center_mm=p, radius_mm=radius))
                continue
            if t not in ("LINE", "LWPOLYLINE", "POLYLINE"):
                continue
            lt = lines.get(id, "BYLAYER")
            source = "实体" if lt.upper() not in ("BYLAYER", "BYBLOCK") else "图层"
            if source == "图层":
                lt = layers.get(layer.upper(), "未知")
            if r.get("insert_path"):
                source = "展开后图层"
            dotted = center_type(lt, patterns.get(lt.upper(), []))
            grid = is_grid_line_layer(layer)
            note = bool(NOTE.search(layer))
            wall = NON_GRID.search(layer)
            leader = not wall and (is_grid_bubble_layer(layer) or bool(re.search("LEAD|引线", layer, re.I)))
            candidate = not wall and not note and (grid or dotted)
            for i, path in enumerate(r["paths_mm"]):
                if len(path) < 2:
                    continue
                ps = [p[:2] for p in path]
                if any(not math.isfinite(v) for p in ps for v in p):
                    raise ValueError("线段坐标异常")
                self.background.append([round(v, 1) for p in ps for v in p])
                if leader and len(ps) <= 9 and 100 < sum(math.dist(a, b) for a, b in zip(ps, ps[1:])) <= 9000:
                    add([(ps[0][j] + ps[-1][j]) / 2 for j in (0, 1)], "leaders", dict(**base, points_mm=ps))
                if not candidate:
                    continue
                for j, (a, b) in enumerate(zip(ps, ps[1:])):
                    if math.dist(a, b) < RULES["min_segment_mm"]:
                        continue
                    add(
                        [(a[k] + b[k]) / 2 for k in (0, 1)],
                        "segments",
                        dict(
                            **base,
                            key=f"{id}:{i}:{j}",
                            a_mm=a,
                            b_mm=b,
                            linetype=lt,
                            type_source=source,
                            dotted=dotted,
                            evidence="点划线与轴线层"
                            if dotted and grid
                            else "点划线"
                            if dotted
                            else "轴线层",
                        ),
                    )
        self.tree = STRtree(points(centers)) if centers else None

    def extract(self, view):
        bounds = view["bbox_mm"]
        groups: dict[str, list] = defaultdict(list)
        if self.tree is not None:
            sheet = view.get("paper_mm", bounds)
            margin = RULES["end_gap_mm"]
            region = [
                max(sheet[j], bounds[j] - margin) if j < 2 else min(sheet[j], bounds[j] + margin)
                for j in range(4)
            ]
            for i in sorted(self.tree.query(box(*region))):
                kind, item = self.items[i]
                if kind == "segments" and not covers(
                    bounds, [(a + b) / 2 for a, b in zip(item["a_mm"], item["b_mm"])]
                ):
                    continue
                groups[kind].append(item)
        return solve(view, groups["segments"], groups["leaders"], groups["circles"], groups["texts"])


def pair_texts(circles, texts):
    """只在圆内按文字锚点配对。同一文字落入多个圆或圆内有多解时保留歧义。"""
    tree = KDTree([a["point_mm"] for a in texts]) if texts else None
    result = []
    shared: dict[str, list] = defaultdict(list)
    for c in circles:
        p = c["center_mm"]
        options = (
            []
            if tree is None
            else [texts[i] for i in sorted(tree.query_ball_point(p, c["radius_mm"] + 1e-6))]
        )
        same = [
            a for a in options if "/" in c["id"] and a["id"].rpartition("/")[0] == c["id"].rpartition("/")[0]
        ]
        if same:
            options = same
        if not SYMBOL.search(c["layer"]) and not any(SYMBOL.search(t["layer"]) for t in options):
            continue
        entry = dict(c, texts=options, label=None, axis_id=None, leader=None, reason=None)
        if not options:
            entry["reason"] = "圈内缺少有效轴号"
        elif len(options) > 1:
            entry["reason"] = "圈内有多处轴号文字"
        else:
            entry["label"] = options[0]["label"]
            shared[options[0]["id"]].append(entry)
        result.append(entry)
    for owners in shared.values():
        if len(owners) > 1:
            for entry in owners:
                entry.update(label=None, reason="同一文字落入多个圆")
    return result


def axis_groups(segments):
    """以最长实体为方向基准，避免相邻线迭代漂移。只对同一视图内的断口分组。"""
    families: list[dict] = []
    angle = math.sin(math.radians(RULES["angle_deg"]))
    for s in sorted(segments, key=lambda r: (-math.dist(r["a_mm"], r["b_mm"]), r["key"])):
        a, b = s["a_mm"], s["b_mm"]
        u = unit(a, b)
        if u[0] < -1e-10 or (abs(u[0]) <= 1e-10 and u[1] < 0):
            a, b = b, a
            u = unit(a, b)
        for f in families:
            if (
                abs(cross(u, f["u"])) <= angle
                and max(abs(cross(sub(p, f["base"]), f["u"])) for p in (a, b)) <= RULES["collinear_mm"]
            ):
                break
        else:
            f = dict(base=a, u=u, intervals=[])
            families.append(f)
        lo, hi = sorted(dot(sub(p, f["base"]), f["u"]) for p in (a, b))
        f["intervals"].append((lo, hi, s))
    axes = []
    for f in families:
        runs: list[dict] = []
        for lo, hi, s in sorted(f["intervals"], key=lambda item: item[:2]):
            if not runs or lo - runs[-1]["end"] > RULES["gap_mm"]:
                runs.append(dict(start=lo, end=hi, pieces=[], gaps=[]))
            run = runs[-1]
            if lo > run["end"]:
                run["gaps"].append([at(f["base"], f["u"], v) for v in (run["end"], lo)])
            run["end"] = max(run["end"], hi)
            run["pieces"].append(s)
        for run in runs:
            if run["end"] - run["start"] < RULES["min_axis_mm"]:
                continue
            a, b = (at(f["base"], f["u"], run[k]) for k in ("start", "end"))
            u = f["u"]
            direction = "竖" if abs(u[0]) < 1e-7 else "横" if abs(u[1]) < 1e-7 else "斜"
            axes.append(
                dict(
                    a_mm=a,
                    b_mm=b,
                    direction=direction,
                    pieces=run["pieces"],
                    gaps_mm=run["gaps"],
                    bubble_ids=[],
                    label=None,
                    status="待核",
                    reason="未绑定有效轴号",
                )
            )
    axes.sort(key=lambda g: (g["direction"], g["a_mm"][0 if g["direction"] == "竖" else 1], g["a_mm"][0]))
    for i, axis in enumerate(axes, 1):
        axis["id"] = f"G{i:03d}"
    return axes


def near_rim(c, leaders, tree):
    if tree is None:
        return []
    center, r = c["center_mm"], c["radius_mm"]
    result = []
    for ix in sorted(tree.query_ball_point(center, 1.10 * r + 5)):
        path = leaders[ix // 2]
        pts = path["points_mm"][:: 1 if ix % 2 == 0 else -1]
        if abs(math.dist(pts[0], center) - r) > max(8, r * 0.06):
            continue
        if math.dist(pts[-1], center) < r + 100:
            continue
        chain = [path["id"]]
        # 斜折头和直引线可能是两根独立的 LINE，只沿唯一相接的线段继续。
        if math.dist(pts[0], pts[-1]) < r * 1.5:
            next_parts = []
            for j in sorted(tree.query_ball_point(pts[-1], 2)):
                other = leaders[j // 2]
                if other["id"] in chain:
                    continue
                extension = other["points_mm"][:: 1 if j % 2 == 0 else -1]
                if math.dist(extension[0], extension[-1]) > r:
                    next_parts.append((other, extension))
            if len(next_parts) == 1:
                other, extension = next_parts[0]
                chain.append(other["id"])
                pts = pts + extension[1:]
        result.append(dict(path, points_mm=pts, source_ids=chain))
    return result


def link_score(c, lead, axis):
    a, b = axis["a_mm"], axis["b_mm"]
    u = unit(a, b)
    p = lead["points_mm"][-1] if lead else c["center_mm"]
    delta = sub(p, a)
    offset = abs(cross(delta, u))
    along = dot(delta, u)
    end = min(abs(along), abs(along - math.dist(a, b)))
    limit = RULES["leader_mm"] if lead else RULES["direct_mm"]
    if offset > limit or end > RULES["end_gap_mm"]:
        return None
    if lead:
        ps = lead["points_mm"]
        if any(s["id"] == lead["id"] for s in axis["pieces"]):
            return None
        if math.dist(ps[-2], p) < 1e-6:
            return None
        parallel = abs(dot(unit(ps[-2], p), u))
        if parallel < 0.97 and (offset > RULES["direct_mm"] or end > 100):
            return None
    return offset, end


def bind(axes, bubbles, links, bounds):
    endpoints = [p for lead in links for p in (lead["points_mm"][0], lead["points_mm"][-1])]
    tree = KDTree(endpoints) if endpoints else None
    byid = {b["id"]: b for b in bubbles}
    for c in bubbles.copy():
        leaders = near_rim(c, links, tree)
        # 同纸两幅图的圆偶尔越过分界，归属看引线落点，不能借用邻图的轴。
        if not covers(bounds, c["center_mm"]) and (
            len(leaders) != 1 or not covers(bounds, leaders[0]["points_mm"][-1])
        ):
            bubbles.remove(c)
            continue
        if leaders and not any(covers(bounds, lead["points_mm"][-1]) for lead in leaders):
            bubbles.remove(c)
            continue
        if len(leaders) == 1:
            c["leader"] = leaders[0]
        choices = []
        for lead in leaders or [None]:
            for axis in axes:
                score = link_score(c, lead, axis)
                if score is not None:
                    choices.append((*score, axis, lead))
        if not choices:
            c["reason"] = c["reason"] or "未找到对应轴线实体"
            continue
        choices.sort(key=lambda x: (x[0] + x[1] * 0.01, x[2]["id"]))
        offset, end, g, best = choices[0]
        if any(z[2] != g and abs(z[0] - offset) <= 5 and abs(z[1] - end) <= 100 for z in choices[1:]):
            c["reason"] = "同时指向多条轴线"
            continue
        c.update(axis_id=g["id"], leader=best, offset_mm=offset, end_gap_mm=end)
        g["bubble_ids"].append(c["id"])
    named: dict[str, list] = defaultdict(list)
    for axis in axes:
        found = [byid[k] for k in axis["bubble_ids"] if byid[k]["label"]]
        labels = {b["label"] for b in found}
        if not found:
            continue
        if len(labels) != 1:
            axis["reason"] = "两端轴号冲突"
            continue
        ends = {min(("a_mm", "b_mm"), key=lambda k: math.dist(axis[k], c["center_mm"])) for c in found}
        if len(ends) < 2 and min(b["offset_mm"] for b in found) > RULES["direct_mm"]:
            axis["reason"] = "单端引线偏差过大"
            continue
        label = found[0]["label"]
        axis.update(label=label, status="已绑定", reason="两端同号" if len(ends) == 2 else "单端有据")
        named[label].append(axis)
    merged_drop: set[int] = set()
    for label, items in list(named.items()):
        if len(items) <= 1:
            continue
        # 若同名多段彼此严格共线（垂直偏移 <= collinear_mm，如建筑中段留白超过 gap_mm 的同轴两端短线），合并为同一轴
        dirs = {a["direction"] for a in items}
        if len(dirs) == 1 and next(iter(dirs)) in ("横", "竖"):
            axis_idx = 0 if next(iter(dirs)) == "竖" else 1
            coords = [0.5 * (a["a_mm"][axis_idx] + a["b_mm"][axis_idx]) for a in items]
            if max(coords) - min(coords) <= RULES["collinear_mm"]:
                keep = items[0]
                along_idx = 1 - axis_idx
                all_pts = [p for a in items for p in (a["a_mm"], a["b_mm"])]
                p_lo = min(all_pts, key=lambda p: p[along_idx])
                p_hi = max(all_pts, key=lambda p: p[along_idx])
                keep["a_mm"] = list(p_lo)
                keep["b_mm"] = list(p_hi)
                seen_keys = {p["key"] for p in keep["pieces"]}
                for other in items[1:]:
                    for pc in other["pieces"]:
                        if pc["key"] not in seen_keys:
                            keep["pieces"].append(pc)
                            seen_keys.add(pc["key"])
                    for bid in other["bubble_ids"]:
                        if bid not in keep["bubble_ids"]:
                            keep["bubble_ids"].append(bid)
                        byid[bid]["axis_id"] = keep["id"]
                    merged_drop.add(id(other))
                keep["reason"] = "共线分段同号"
                named[label] = [keep]
                continue
        # 若非共线同名多轴中，恰有 1 条为跨图主轴（两端有号、且长度 >= 2x 其余单端缩略图短线），仅保留主轴并将短线标为缩略图重复
        def _axis_len(ax):
            return math.dist(ax["a_mm"], ax["b_mm"])

        def _is_two_ended(ax):
            bs = [byid[k] for k in ax["bubble_ids"] if byid[k]["label"] == label]
            return len({min(("a_mm", "b_mm"), key=lambda k: math.dist(ax[k], b["center_mm"])) for b in bs}) >= 2

        primary = [a for a in items if _is_two_ended(a)]
        if len(primary) == 1:
            p_len = _axis_len(primary[0])
            others = [a for a in items if a is not primary[0]]
            if others and all(p_len >= 2.0 * _axis_len(o) for o in others):
                for o in others:
                    o.update(label=None, status="待核", reason="缩略图重复轴号")
                named[label] = [primary[0]]
                continue
        for axis in items:
            axis.update(label=None, status="待核", reason="同名对应多条不同轴")
    if merged_drop:
        axes[:] = [a for a in axes if id(a) not in merged_drop]


def crossing(g, h):
    """按两条实体轴的单位方向求交，保持毫米精度，平行或落在实体延伸范围外时不取。"""
    a, b = g["a_mm"], g["b_mm"]
    c, d = h["a_mm"], h["b_mm"]
    u, v = unit(a, b), unit(c, d)
    det = cross(u, v)
    if abs(det) <= RULES["parallel_sine"]:
        return None
    t = cross(sub(c, a), v) / det
    s = cross(sub(c, a), u) / det
    tol = RULES["collinear_mm"]
    if not (-tol <= t <= math.dist(a, b) + tol and -tol <= s <= math.dist(c, d) + tol):
        return None
    return at(a, u, t)


def extension_hints(axes, bubbles):
    """相向的两条引线提供待核位置，不能用圆心补线。与实体轴名称冲突时放弃。"""
    existing = {g["label"] for g in axes if g["label"]}
    labels = defaultdict(list)
    for c in bubbles:
        if c["label"] and c["label"] not in existing and c["leader"] and not c["axis_id"]:
            labels[c["label"]].append(c)
    result = []
    for label, group in labels.items():
        pairs = []
        for a, b in combinations(group, 2):
            p, q = (s["leader"]["points_mm"] for s in (a, b))
            if math.dist(p[-1], q[-1]) < 4000 or min(math.dist(s[-1], s[-2]) for s in (p, q)) < 200:
                continue
            u, v = unit(p[-2], p[-1]), unit(q[-2], q[-1])
            if dot(u, v) > -0.999999 or dot(u, sub(q[-1], p[-1])) <= 0:
                continue
            if abs(cross(u, sub(q[-1], p[-1]))) > RULES["collinear_mm"]:
                continue
            pairs.append(dict(label_hint=label, a_mm=p[-1], b_mm=q[-1], bubble_ids=[a["id"], b["id"]]))
        if len(pairs) == 1:
            result.append(pairs[0])
    return result


def check_spacing(axes, checks, bubbles):
    """题面只作事后复算。成对相向的直引线可作辅助核对，绝不补造轴与交点。"""
    bylabel = {g["label"]: g for g in axes if g["label"]}
    hints = {g["label_hint"]: g for g in extension_hints(axes, bubbles)}

    def coord(label, i):
        if label in bylabel:
            a = bylabel[label]
            if abs(a["a_mm"][i] - a["b_mm"][i]) < 0.01:
                return a["a_mm"][i], False
        hint = hints.get(label)
        if hint and abs(hint["a_mm"][i] - hint["b_mm"][i]) <= RULES["collinear_mm"]:
            return hint["a_mm"][i], True
        return None, False

    out = []
    for check in checks:
        a, b = check["from_axis"], check["to_axis"]
        i = 0 if a[0].isdigit() else 1
        x, left = coord(a, i)
        y, right = coord(b, i)
        measured = None if x is None or y is None else abs(x - y)
        error = None if measured is None else abs(measured - check["distance_mm"])
        status = (
            "依据不足"
            if error is None
            else "超差"
            if error > RULES["spacing_mm"]
            else "仅引线复核"
            if left or right
            else "通过"
        )
        out.append(
            dict(
                pair=a + "-" + b,
                expected_mm=check["distance_mm"],
                measured_mm=measured,
                error_mm=error,
                source_line=check.get("source_line"),
                status=status,
            )
        )
    return out


def solve(view, segments, leaders, circles, texts):
    bubbles = pair_texts(circles, texts)
    symbol_layers = {c["layer"] for c in bubbles}
    tick_counts: dict[str, int] = defaultdict(int)
    for lead in leaders:
        if math.dist(lead["points_mm"][0], lead["points_mm"][-1]) < RULES["min_segment_mm"]:
            tick_counts[lead["layer"]] += 1
    long_by_layer: dict[str, int] = defaultdict(int)
    for s in segments:
        if math.dist(s["a_mm"], s["b_mm"]) >= RULES["min_axis_mm"]:
            long_by_layer[s["layer"]] += 1
    clipped = []
    for s in segments:
        lay = s["layer"]
        other_long = sum(n for k, n in long_by_layer.items() if k != lay)
        own_long = long_by_layer[lay]
        # 有些 AXIS 层画的是尺寸串和引线，轴实体另在 DOTE 或 GRID 层；但若他层仅 1–2 条杂线，不得误删整套 AXIS 轴网。
        drop_as_ticks = tick_counts[lay] >= 6 and other_long >= 1 and own_long < 6
        drop_as_symbol_layer = lay in symbol_layers and other_long >= 1 and other_long >= own_long
        if not s["dotted"] and (drop_as_ticks or drop_as_symbol_layer):
            continue
        part = clip(s["a_mm"], s["b_mm"], view["bbox_mm"])
        if part and math.dist(*part) >= RULES["min_segment_mm"]:
            clipped.append(dict(s, a_mm=part[0], b_mm=part[1]))
    axes = axis_groups(clipped)
    ids = {s["id"] for axis in axes for s in axis["pieces"]}
    bind(axes, bubbles, [lead for lead in leaders if lead["id"] not in ids], view["bbox_mm"])
    pts = []
    for g, h in combinations([a for a in axes if a["label"]], 2):
        point = crossing(g, h)
        if point is None:
            continue
        if h["label"][0].isdigit() and not g["label"][0].isdigit():
            g, h = h, g
        pts.append(dict(axis_ids=[g["id"], h["id"]], labels=[g["label"], h["label"]], point_mm=point))
    issues = [dict(id=g["id"], kind="轴线", reason=g["reason"]) for g in axes if not g["label"]]
    issues.extend(dict(id=c["id"], kind="轴号圆", reason=c["reason"]) for c in bubbles if c["reason"])
    fields = (
        "case_key",
        "view_id",
        "frame_id",
        "discipline",
        "sheet_number",
        "title",
        "storey_ids",
        "bbox_mm",
    )
    return dict(
        **{k: view[k] for k in fields},
        axes=axes,
        bubbles=bubbles,
        intersections=pts,
        issues=issues,
        hints=extension_hints(axes, bubbles),
        counts=dict(
            segments=sum(len(a["pieces"]) for a in axes),
            axes=len(axes),
            named=sum(bool(a["label"]) for a in axes),
            circles=len(bubbles),
            points=len(pts),
            pending=len(issues),
        ),
    )
