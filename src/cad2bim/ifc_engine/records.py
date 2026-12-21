"""P08 单件与整批检查。先记原始位置，再分别校验字段、几何和引用。"""

from collections import defaultdict, deque
from copy import deepcopy
import math

import networkx as nx
from jsonschema import Draft202012Validator
from shapely import LineString, Polygon, STRtree
from shapely.errors import GEOSException

from cad2bim.ifc_engine.record_schema import CLASSES, FIELDS, PROVENANCE, RULES, SCHEMA

VALIDATOR = Draft202012Validator(SCHEMA)


def problem(field, code, reason, **details):
    return dict(field=field, code=code, reason=reason, **details)


def finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def field_name(path):
    return "".join(f"[{v}]" if isinstance(v, int) else ("." if i else "") + v for i, v in enumerate(path))


def field_issues(e):
    for err in VALIDATOR.iter_errors(e):
        path = list(err.absolute_path)
        rule = err.validator
        if rule == "required":
            # 按属性表定位缺项，不从第三方库的英文消息中截取字段名。
            continue
        name = field_name(path)
        if err.instance is None:
            reason = "值为空，不能用 0 代填"
        elif rule == "const":
            reason = "长度单位必须明确写为 mm"
        elif rule == "enum":
            reason = "未支持的取值，允许 " + "、".join(err.validator_value)
        elif rule == "exclusiveMinimum":
            reason = "必须大于 0 mm"
        elif rule in ("minimum", "maximum"):
            reason = "置信度须在 0 到 1 之间"
        elif rule == "pattern":
            reason = "不能是空文本或空格"
        elif rule in ("minItems", "maxItems"):
            reason = "坐标须为 [X, Y]" if err.validator_value == 2 else "轮廓至少需要三个顶点"
        else:
            reason = {
                "number": "请提供数值，不能用文字或布尔值代替",
                "string": "请提供文本",
                "object": "请提供包含各字段的对象",
                "array": "请提供列表",
            }.get(str(err.validator_value), "字段类型不符")
        yield problem(name, str(rule), reason)
    for key, meta in FIELDS.items():
        if key not in e:
            yield problem(key, "missing", "缺少" + meta["title"])
    if isinstance(e.get("provenance"), dict):
        for key, meta in PROVENANCE.items():
            if key not in e["provenance"]:
                yield problem("provenance." + key, "missing", "缺少" + meta["title"])

    def walk(value, path):
        if isinstance(value, dict):
            for k, v in value.items():
                yield from walk(v, [*path, k])
        elif isinstance(value, list):
            for i, v in enumerate(value):
                yield from walk(v, [*path, i])
        elif type(value) in (int, float) and not finite(value):
            yield problem(field_name(path), "nonfinite", "数值非有限或超出可表示范围")

    yield from walk(e, [])


def crossing(coords):
    """返回首对相交边的序号和实际交点。相邻边共用一个端点合法。"""
    segments = [LineString([a, b]) for a, b in zip(coords, coords[1:])]
    tree = STRtree(segments)
    for i, edge in enumerate(segments):
        for j in sorted(int(v) for v in tree.query(edge, predicate="intersects") if v > i):
            hit = edge.intersection(segments[j])
            if (j == i + 1 or (not i and j == len(segments) - 1)) and hit.geom_type == "Point":
                continue
            p = hit.representative_point()
            return dict(edges=[i + 1, j + 1], point_mm=[p.x, p.y])
    return {}


def ring(coords, key, errors, minimum):
    closed = list(coords)
    if closed[0] != closed[-1]:
        closed.append(closed[0])
    seen = set()
    for i, pt in enumerate(closed[:-1]):
        if tuple(pt) in seen:
            errors.append(problem(key, "repeated_vertex", f"第 {i + 1} 个顶点重复", point_mm=pt))
            return None
        seen.add(tuple(pt))
    if len(seen) < 3:
        errors.append(problem(key, "too_few_points", "不同顶点不足三个"))
        return None
    poly = Polygon(closed)
    if not poly.is_valid:
        hit = crossing(closed)
        if hit:
            a, b = hit["edges"]
            errors.append(
                problem(key, "self_intersection", f"轮廓自交或重叠，第 {a} 边与第 {b} 边相交", **hit)
            )
        else:
            errors.append(problem(key, "invalid_polygon", "轮廓退化，无法围成有效区域"))
        return None
    if not finite(poly.area) or poly.area < minimum:
        errors.append(problem(key, "area", f"面积须为有限值且至少 {minimum:g} mm²"))
        return None
    return poly


def geometry(e, errors, metrics):
    bad = {item["field"].split("[")[0] for item in errors}

    def clean(*keys):
        return all(k in e and k not in bad for k in keys)

    if clean("category", "ifc_class") and e["ifc_class"] not in CLASSES[e["category"]]:
        errors.append(
            problem(
                "ifc_class",
                "category_mismatch",
                "类别与 IFC 类型不符，预期 " + " 或 ".join(CLASSES[e["category"]]),
            )
        )
    if clean("geometry_type", "category") and e["geometry_type"] == "opening" and e["category"] != "opening":
        errors.append(problem("geometry_type", "not_opening", "开洞体必须属于洞口类别"))
    if clean("z_bottom_mm", "z_top_mm"):
        h = e["z_top_mm"] - e["z_bottom_mm"]
        if not finite(h) or h <= 0:
            errors.append(problem("z_top_mm", "height", "顶标高必须高于底标高，且高度须为有限值"))
        else:
            metrics["height_mm"] = h
            if (
                e.get("category") == "column"
                and clean("height_mm")
                and abs(h - e["height_mm"]) > RULES["dimension_tolerance_mm"]
            ):
                errors.append(problem("height_mm", "height_mismatch", "柱高与顶底标高差不符"))
    if clean("void_profile_mm"):
        ring(e["void_profile_mm"], "void_profile_mm", errors, RULES["outer_min_mm2"])
    if not clean("profile_mm"):
        return
    poly = ring(e["profile_mm"], "profile_mm", errors, RULES["outer_min_mm2"])
    if poly is None or "holes_mm" in bad:
        return
    holes: list[Polygon] = []
    for i, pts in enumerate(e.get("holes_mm", [])):
        key = f"holes_mm[{i}]"
        hole = ring(pts, key, errors, RULES["hole_min_mm2"])
        if hole is None:
            continue
        if not poly.contains_properly(hole):
            errors.append(problem(key, "hole_outside", "内孔越出或接触外轮廓"))
        elif any(hole.intersects(other) for other in holes):
            errors.append(problem(key, "hole_overlap", "内孔相交、相接或嵌套"))
        holes.append(hole)
    if any(issue["field"].startswith("holes_mm") for issue in errors):
        return
    profile = Polygon(poly.exterior, [p.exterior for p in holes])
    if not profile.is_valid or not finite(profile.area) or profile.area <= 0:
        errors.append(problem("profile_mm", "area", "扣孔后轮廓无效或面积非正"))
        return
    metrics["area_mm2"] = profile.area
    if "height_mm" in metrics:
        volume = profile.area * float(metrics["height_mm"]) / 1e9
        if finite(volume) and volume > 0:
            metrics["volume_m3"] = volume
        else:
            errors.append(problem("profile_mm", "volume", "拉伸体积不为有限正数"))
    if e.get("category") == "column" and clean("width_mm", "thickness_mm") and len(poly.exterior.coords) == 5:
        rectangle = poly.minimum_rotated_rectangle
        if abs(rectangle.area - poly.area) <= 1e-6:
            coords = list(poly.exterior.coords)
            sizes = sorted([math.dist(coords[0], coords[1]), math.dist(coords[1], coords[2])])
            if any(
                abs(a - b) > RULES["dimension_tolerance_mm"]
                for a, b in zip(sizes, sorted([e["width_mm"], e["thickness_mm"]]))
            ):
                errors.append(problem("profile_mm", "section_dimensions", "矩形柱轮廓与所填宽度、厚度不符"))


def check_relations(items, entries, ids):
    """先判引用目标，再沿反向引用传播退回，避免放行引用坏构件的记录。"""
    graph = nx.DiGraph()
    for i, e in enumerate(items):
        if not isinstance(e, dict):
            continue
        issues = entries[i]["issues"]
        eid = e.get("element_id")
        if isinstance(eid, str) and len(ids[eid]) > 1:
            issues.append(
                problem(
                    "element_id",
                    "duplicate",
                    "本批编号重复，涉及第 " + "、".join(str(j + 1) for j in ids[eid]) + " 条",
                )
            )
        for key in ("host_id", "parent_id"):
            ref = e.get(key)
            if (
                key == "host_id"
                and key in e
                and ref is None
                and e.get("category") in ("opening", "door", "window")
            ):
                issues.append(problem(key, "host_required", "洞口、门窗须能追到同层宿主"))
            if not isinstance(ref, str) or not ref.strip():
                continue
            if len(ids[ref]) != 1:
                issues.append(problem(key, "unresolved", "引用目标缺失或重号 · " + ref))
                continue
            j = ids[ref][0]
            if i == j:
                issues.append(problem(key, "self_reference", "不能引用自己"))
                continue
            target = items[j]
            if key == "host_id":
                allowed = ("wall", "opening") if e.get("category") in ("door", "window") else ("wall",)
                if (
                    e.get("category") in ("opening", "door", "window")
                    and target.get("category") not in allowed
                ):
                    issues.append(problem(key, "host_type", "宿主类型不符，洞口须关联墙"))
                if target.get("storey_id") != e.get("storey_id"):
                    issues.append(problem(key, "host_storey", "宿主与构件不在同一楼层"))
            graph.add_edge(i, j, field=key)
    for group in nx.strongly_connected_components(graph):
        if len(group) > 1:
            for i in sorted(group):
                j = next(t for t in graph[i] if t in group)
                entries[i]["issues"].append(problem(graph[i][j]["field"], "cycle", "存在循环引用"))
    queue = deque(i for i, entry in enumerate(entries) if entry["issues"] and i in graph)
    rejected = set(queue)
    while queue:
        j = queue.popleft()
        for i in graph.predecessors(j):
            if i not in rejected:
                entries[i]["issues"].append(
                    problem(
                        graph[i][j]["field"],
                        "rejected_reference",
                        "引用的构件已退回 · " + items[j]["element_id"],
                    )
                )
                rejected.add(i)
                queue.append(i)


def normalize(e):
    out = deepcopy(e)

    def close(r):
        if r[0] != r[-1]:
            r.append(r[0].copy())

    close(out["profile_mm"])
    if "void_profile_mm" in out:
        close(out["void_profile_mm"])
    for r in out.get("holes_mm", []):
        close(r)
    return out


def validate_batch(records, *, unit=None, storeys=None, source_check=None):
    """用同一条路径检查单件和汇总，返回合格记录及按原输入顺序排列的诊断。"""
    items = deepcopy(records)
    ids: dict = defaultdict(list)
    entries = []
    for i, e in enumerate(items):
        issues: list = []
        metrics: dict = {}
        row = e if isinstance(e, dict) else {}
        eid = row.get("element_id")
        if isinstance(eid, str) and eid.strip():
            ids[eid].append(i)
        entry = dict(
            index=i,
            element_id=eid if isinstance(eid, str) else None,
            issues=issues,
            metrics=metrics,
            provenance=row.get("provenance"),
            storey_id=row.get("storey_id"),
        )
        entries.append(entry)
        if not isinstance(e, dict):
            issues.append(problem("$", "invalid_record", "应提供一条构件对象"))
            continue
        if unit is not None:
            if "unit" in e and e["unit"] != unit:
                issues.append(problem("unit", "unit_conflict", "单件与批次单位不一致"))
            e.setdefault("unit", unit)
        issues.extend(field_issues(e))
        if storeys is not None and isinstance(e.get("storey_id"), str) and e["storey_id"] not in storeys:
            issues.append(problem("storey_id", "unknown_storey", "在本批楼层表中找不到该层"))
        try:
            geometry(e, issues, metrics)
        except (GEOSException, OverflowError, ValueError) as exc:
            issues.append(problem("profile_mm", "geometry_error", "轮廓计算失败 · " + str(exc)))
        if source_check and not issues:
            issues.extend(source_check(e))
    check_relations(items, entries, ids)
    accepted: list[dict] = []
    for row, e in zip(entries, items):
        row["status"] = "退回" if row["issues"] else "通过"
        if not row["issues"]:
            row["output_index"] = len(accepted)
            accepted.append(normalize(e))
    return accepted, entries
