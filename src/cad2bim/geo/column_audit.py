"""P11 的第二条测量路径。以原始 DXF 句柄为索引，不使用 P04 坐标、P07 矩阵或导出日志。"""

import math
from ezdxf.math import Vec3


def check(ok, message):
    if not ok:
        raise ValueError("DXF 复量失败 · " + message)


def original(doc, path):
    """逐级验证块成员身份，防止只按末级句柄串到其他实例。"""
    parent = doc.modelspace().block_record_handle
    transforms = []
    handles = path.split("/")
    for key in handles[:-1]:
        ins = doc.entitydb[key]
        check(ins.dxftype() == "INSERT" and ins.dxf.owner == parent, "块路径 " + path)
        transforms.append(ins.matrix44())
        parent = ins.block().block_record_handle
    entity = doc.entitydb[handles[-1]]
    if entity.dxftype() == "ATTRIB":
        check(len(handles) >= 2 and entity.dxf.owner == handles[-2], "轴号归属 " + path)
        transforms.pop()
    else:
        check(entity.dxf.owner == parent, "原实体归属 " + path)

    def xy(q):
        p = Vec3(q)
        for matrix in reversed(transforms):
            p = matrix.transform(p)
        return p.x, p.y

    return entity, xy


def text_of(doc, path):
    e, _ = original(doc, path)
    check(e.dxftype() in ("TEXT", "ATTRIB"), "缺少原文 " + path)
    return e.dxf.text.strip()


def axis_point(doc, axes):
    values = []
    for i, axis in enumerate(axes):
        line, xy = original(doc, axis["line_id"])
        if line.dxftype() == "LINE":
            a, b = xy(line.dxf.start), xy(line.dxf.end)
        else:
            check(
                line.dxftype() == "LWPOLYLINE"
                and not line.closed
                and len(line) == 2
                and all(bulge == 0 for (bulge,) in line.get_points("b")),
                "轴线类型（仅支持直线或开放两点无弧多段线）",
            )
            # 先从多段线自身的 OCS 转到块内坐标，再沿原句柄路径逐级变换。
            a, b = map(xy, line.vertices_in_wcs())
        check(abs(a[i] - b[i]) < 1e-5 and abs(a[1 - i] - b[1 - i]) > 1500, "轴线方向")
        if not axis.get("auxiliary"):
            check(
                axis["text_ids"] and all(text_of(doc, key) == axis["label"] for key in axis["text_ids"]),
                "轴号不一致",
            )
        values.append((a[i] + b[i]) / 2)
    return values


def measured_dim(doc, key):
    dim, _ = original(doc, key)
    check(dim.dxftype() == "DIMENSION", "缺少尺寸标注")
    value = dim.dxf.actual_measurement
    check(value is not None and math.isfinite(value) and value > 0, "尺寸数值无效")
    texts = [t.plain_text().strip() for t in dim.get_geometry_block() if t.dxftype() in ("TEXT", "MTEXT")]
    check(len(texts) == 1 and abs(float(texts[0]) - value) < 0.01, "标注图块与实测值不符 " + key)
    return round(value, 6)


def survey(doc, record):
    """原图轮廓来自块内顶点，原点来自原图 1/A 等轴线。标高直接取结构层高表。"""
    prov = record["provenance"]
    table = prov["table"]
    mark = text_of(doc, prov["label_id"])
    check(mark == text_of(doc, table["label_id"]) == table["mark"], "柱号与柱表冲突")
    span = text_of(doc, table["span_id"])
    title_text = text_of(doc, prov["title_id"])
    title_ok = title_text.startswith(span) or (
        len(prov["levels"]) == 2
        and prov["levels"][1]["storey_id"] == "ATTIC"
        and title_text.startswith(span.split("~")[0] + "~")
        and title_text.endswith("屋面层板面墙柱结构平面图")
    )
    check(span == table["span"] and title_ok, "区段原文不符")
    ref = axis_point(doc, prov["origin"])
    axis = axis_point(doc, prov["axes"])
    poly, xy = original(doc, prov["profile_id"])
    check(poly.dxftype() == "LWPOLYLINE" and poly.closed and len(poly) == 4 and not poly.has_arc, "轮廓类型")
    points = [xy(p) for p in poly.vertices_in_wcs()]
    raw = [[min(k), max(k)] for k in zip(*points)]
    expected_edges = [round(c - axis[i], 6) for i, pair in enumerate(raw) for c in pair]
    widths = [round(b - a, 6) for a, b in raw]
    check(
        all(abs(abs(d) - measured_dim(doc, k["id"])) <= 0.01 for d, k in zip(expected_edges, prov["edges"])),
        "四向标注与原轮廓不一致",
    )
    check(
        all(abs(v - measured_dim(doc, t["id"])) <= 0.01 for v, t in zip(widths, table["dims"])),
        "柱表尺寸不一致",
    )
    row_map = {"基顶": "BASE", "闷顶层": "ATTIC"}
    z = []
    for level in prov["levels"]:
        src = level["source"]
        check(text_of(doc, src["heading_id"]) == "标高Hs（m）", "层高表表头不符")
        row_text = text_of(doc, src["row_id"])
        mapped = row_map.get(row_text, "F" + row_text)
        check(mapped == level["storey_id"], "层号不符")
        z.append(round(1000 * float(text_of(doc, src["id"])), 6))
    check(len(z) == 2 and z[1] > z[0], "柱上下标高")
    lo, hi = ([round(pair[j] - ref[i], 6) for i, pair in enumerate(raw)] + [z[j]] for j in (0, 1))
    expected = dict(
        element_id=record["element_id"],
        ifc_class="IfcColumn",
        storey_id=record["storey_id"],
        min_mm=lo,
        max_mm=hi,
        volume_m3=widths[0] * widths[1] * (z[1] - z[0]) / 1e9,
        axis_point_mm=[round(a - b, 6) for a, b in zip(axis, ref)],
        edge_distances_mm=expected_edges,
        source_profile_mm=[[round(p[i] - ref[i], 6) for i in (0, 1)] for p in points],
    )
    return expected


def check_readback(expected, measured):
    """从落盘世界坐标重新取四边，和原始 DXF 的同名轴逐边核对。"""
    x, y = expected["axis_point_mm"]
    lo, hi = measured["min_mm"], measured["max_mm"]
    actual = [lo[0] - x, hi[0] - x, lo[1] - y, hi[1] - y]
    delta = [a - b for a, b in zip(actual, expected["edge_distances_mm"])]
    dz = [lo[2] - expected["min_mm"][2], hi[2] - expected["max_mm"][2]]
    max_error = max(abs(n) for n in delta + dz)
    check(max_error <= 0.01 and measured["closed"] and not measured["issues"], "四边、标高或封闭性不符")
    # 穿过中高处的三角边与水平面相交，按边核对剖面，排除仅包围盒相同的错形。
    vertices = measured["vertices_mm"]
    section = set()
    z = (lo[2] + hi[2]) / 2
    for face in measured["faces"]:
        for i, j in zip(face, face[1:] + face[:1]):
            a, b = vertices[i], vertices[j]
            if (a[2] <= z) != (b[2] <= z):
                t = (z - a[2]) / (b[2] - a[2])
                section.add(tuple(round(a[k] + (b[k] - a[k]) * t, 6) for k in (0, 1)))
    corners = expected["source_profile_mm"]
    check(
        len(section) >= 4 and all(any(math.dist(c, p) < 0.01 for p in section) for c in corners),
        "回读截面缺原图角点",
    )
    check(
        all(min(abs(p[i] - q[i]) for i in (0, 1) for q in (lo, hi)) <= 0.01 for p in section),
        "截面出现额外折点",
    )
    section_mm = sorted(
        section, key=lambda p: math.atan2(p[1] - (lo[1] + hi[1]) / 2, p[0] - (lo[0] + hi[0]) / 2)
    )
    return dict(
        section_mm=section_mm,
        cut_z_mm=z,
        edge_distances_mm=actual,
        delta_edges_mm=delta,
        delta_z_mm=dz,
        max_error_mm=max_error,
    )
