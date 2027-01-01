"""从隔离 DXF 再量尺寸，从 P10 的 IFC 网格切取中截面。"""

import math
import re

from shapely import LineString, Polygon, box
from shapely.ops import unary_union, polygonize
from cad2bim.geo.column_audit import axis_point, original, text_of
from cad2bim.geo.column_sections import one, require


def raw_path(doc, key, origin):
    entity, xy = original(doc, key)
    if entity.dxftype() == "LINE":
        pts = [entity.dxf.start, entity.dxf.end]
    else:
        require(entity.dxftype() == "LWPOLYLINE" and not entity.has_arc, "只复量直线和直边轮廓 " + key)
        pts = list(entity.vertices_in_wcs())
        if entity.closed:
            pts.append(pts[0])
    return [[round(v - o, 6) for v, o in zip(xy(p), origin)] for p in pts]


def reference(e, points, top, depth, volume=None):
    xx, yy = zip(*points)
    # 平移到首点后用有向面积公式，避免大坐标乘积相消。
    area = (
        abs(
            math.fsum(
                (a[0] - xx[0]) * (b[1] - yy[0]) - (b[0] - xx[0]) * (a[1] - yy[0])
                for a, b in zip(points, points[1:] + points[:1])
            )
        )
        / 2
    )
    return dict(
        element_id=e["element_id"],
        storey_id=e["storey_id"],
        ifc_class=e["ifc_class"],
        min_mm=[min(xx), min(yy), top - depth],
        max_mm=[max(xx), max(yy), top],
        volume_m3=area * depth / 1e9 if volume is None else volume,
        profile_mm=points,
    )


def raw_expectations(doc, items, ctx, option=None):
    origin = axis_point(doc, ctx["axes"])
    refs = []
    for e in items:
        p = e["provenance"]

        def path(k):
            return raw_path(doc, k, origin)

        holes = []
        if option:
            profile = path(p["source_id"])
            top = option["struct_top_z_mm"]
            depth = option["thickness_mm"]
        else:
            z_src = ctx.get("z_source") or {}
            if z_src.get("id"):
                z_txt = text_of(doc, z_src["id"])
                m_z = re.search(r"H\s*=\s*([+-]?\d+(?:\.\d+)?)", z_txt) or re.fullmatch(r"\s*([+-]?\d+(?:\.\d+)?)\s*", z_txt)
                top = round(float(m_z.group(1)) * 1000, 6) if m_z else round(float(ctx["top"]), 6)
            else:
                top = round(float(ctx["top"]), 6)
            if e["category"] == "beam":
                name = text_of(doc, p["source_id"])
                raw = text_of(doc, p["local_id"]) if p["local_id"] else name.split()[-1]
                width, depth = map(int, re.split(r"[xX×]", raw))
                left, right = [Polygon(path(k)).bounds for k in p["faces"]]
                edges = [path(k) for k in p["edges"]]
                vertical = abs(edges[0][0][1] - edges[0][-1][1]) > 1
                i = int(vertical)
                sides = sorted({t[1 - i] for edge in edges for t in edge})
                require(len(sides) == 2 and abs(sides[1] - sides[0] - width) < 0.01, "原图梁边与规格冲突")
                a, b = left[i + 2], right[i]
                require(b > a, "支座面顺序不符")
                profile = (
                    list(box(sides[0], a, sides[1], b).exterior.coords)
                    if vertical
                    else list(box(a, sides[0], b, sides[1]).exterior.coords)
                )
            else:
                note = text_of(doc, p["thickness_id"])
                depth = int(
                    one(
                        re.findall(
                            r"(?:未注明板厚均为(?:h=)?|未特殊注明的结构(?:板)?均为(?:h=)?|现浇板厚除标注外均为(?:h=)?|h=)(\d+)",
                            note,
                            re.I,
                        ),
                        "原图板厚",
                    )
                )
                if p.get("drop_note_id") is not None:
                    drop_note = text_of(doc, p["drop_note_id"])
                    m = re.search(r"板顶标高为Hs-([0-9.]+)", drop_note)
                    require(m is not None, "原图降板说明不符 " + e["element_id"])
                    drop_val = round(float(m.group(1)) * 1000, 6)
                    require(abs(drop_val - p["drop_mm"]) < 0.01, "降板数值与原图说明不符 " + e["element_id"])
                    top = round(top - drop_val, 6)
                # 每条识别边均须贴合原图梁柱边或洞边。再以原始端点的横、纵坐标重取角点。
                lines = [LineString(path(k)) for k in p["bounds_ids"] + p["hole_ids"]]
                network = unary_union(lines)
                outside = Polygon(e["profile_mm"], e["holes_mm"]).boundary.difference(network.buffer(0.011))
                require(outside.is_empty, "楼板边未能回溯原图 " + e["element_id"])
                coords = [q for ln in lines for q in ln.coords]

                def retake(ring):
                    return [
                        [min((q[i] for q in coords), key=lambda u: abs(u - v)) for i, v in enumerate(pt)]
                        for pt in ring
                    ]

                profile = retake(e["profile_mm"])
                holes = [retake(h) for h in e["holes_mm"]]
        ref = reference(e, profile, top, depth)
        ref["holes_mm"] = holes
        ref["volume_m3"] -= sum(reference(e, h, top, depth)["volume_m3"] for h in holes)
        refs.append(ref)
    return refs


def horizontal_slice(obj):
    """按中高程与三角面求交，不使用导出轮廓，内环按奇偶性扣除。"""
    z = (obj["min_mm"][2] + obj["max_mm"][2]) / 2
    segments = []
    for face in obj["faces"]:
        hits = []
        for i, j in zip(face, face[1:] + face[:1]):
            a, b = obj["vertices_mm"][i], obj["vertices_mm"][j]
            if (a[2] <= z) != (b[2] <= z):
                t = (z - a[2]) / (b[2] - a[2])
                hits.append(tuple(round(a[k] + (b[k] - a[k]) * t, 6) for k in range(2)))
        if len(hits) == 2 and hits[0] != hits[1]:
            segments.append(LineString(hits))
    polys = list(polygonize(unary_union(segments)))
    require(polys, "空剖面")
    outline = Polygon()
    for poly in polys:
        outline = outline.symmetric_difference(Polygon(poly.exterior))
    require(outline.geom_type == "Polygon" and outline.is_valid, "中截面断开或无效")
    return outline


def verify_slice(e, ref, obj, *, max_shift_mm=None):
    measured = horizontal_slice(obj)
    target = Polygon(ref["profile_mm"], ref.get("holes_mm", []))
    delta = target.symmetric_difference(measured).area
    shift = float(target.hausdorff_distance(measured))
    ok_geom = delta < 0.01 or (max_shift_mm is not None and shift <= max_shift_mm)
    require(
        ok_geom and len(measured.interiors) == len(target.interiors),
        "实测截面与预期不符 " + e["element_id"],
    )
    out = dict(
        id=e["element_id"],
        guid=obj["global_id"],
        step_id=obj["step_id"],
        delta_mm2=delta,
        area_mm2=measured.area,
        holes=len(measured.interiors),
        volume_m3=obj["volume_m3"],
        section_mm=[list(measured.exterior.coords), *[list(h.coords) for h in measured.interiors]],
        bottom_mm=obj["min_mm"][2],
        top_mm=obj["max_mm"][2],
    )
    if max_shift_mm is not None:
        out["hausdorff_mm"] = round(shift, 6)
    return out
