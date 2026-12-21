"""P04 只读展开器。矩阵采用 ezdxf 的行向量约定，最外层一次性换成毫米。"""

from collections import Counter
from math import ceil, sqrt, tau, atan2, cos, hypot, isfinite, radians, sin
import ezdxf
from ezdxf.math import Matrix44, Vec3
from ezdxf.path import from_hatch, make_path

MAX_DEPTH = 16
CURVE_TOL_MM = 1.0
TEXT_TYPES = {"TEXT", "MTEXT", "ATTRIB", "ATTDEF"}
MARKS = TEXT_TYPES | {"DIMENSION"}
FAILURES = (ValueError, TypeError, AttributeError, ArithmeticError, IndexError, KeyError, ezdxf.DXFError)


def point(p):
    if not all(map(isfinite, p)):
        raise ValueError("坐标非有限")
    return list(p)


def mirrored(mat):
    """判断在 XY 平面上的左右翻转，Z 反向与平面镜像分开。"""
    x, y = mat.ux, mat.uy
    return x.x * y.y - x.y * y.x < 0


def text_data(e, m):
    """对齐点、基线和字高方向分开变换，保留斜向、镜像与文字原值。"""
    d = e.dxf
    if e.dxftype() == "MTEXT":
        pos = d.insert
        u = e.get_text_direction().normalize()
        v = d.extrusion.cross(u).normalize()
        h = d.char_height
        raw = e.text
        align = str(d.attachment_point)
    elif getattr(e, "has_embedded_mtext_entity", False):
        return text_data(e.virtual_mtext_entity(), m)
    else:
        alignment, p1, p2 = e.get_placement()
        align = alignment.name
        ocs = e.ocs()
        pos = ocs.to_wcs(p1)
        a = (p2 - p1).angle if p2 is not None and not p2.isclose(p1) else radians(d.rotation)
        u = ocs.to_wcs(Vec3(cos(a), sin(a), 0))
        v = ocs.to_wcs(Vec3(-sin(a), cos(a), 0))
        if d.text_generation_flag & 2:
            u = -u
        if d.text_generation_flag & 4:
            v = -v
        u *= d.width
        raw = d.text
        h = d.height
    x, y = m.transform_direction(u * h), m.transform_direction(v * h)
    return {
        "raw_text": raw,
        "text": e.plain_text(),
        "align": align,
        "anchor_mm": point(m.transform(pos)),
        "rotation_rad": atan2(x.y, x.x),
        "text_x_mm": point(x),
        "text_y_mm": point(y),
        "height_mm": y.magnitude,
    }


def dimension_data(e, m):
    d = e.dxf
    raw = d.get("text", "")
    refs = {
        key: point(m.transform(d.get(key)))
        for key in ("defpoint", "defpoint2", "defpoint3", "defpoint4", "defpoint5")
        if d.hasattr(key)
    }
    # 尺寸的文字中点在 OCS，尺寸界线定义点在 WCS。
    pos = e.ocs().to_wcs(d.text_midpoint) if d.hasattr("text_midpoint") else d.defpoint
    direction = e.ocs().to_wcs(Vec3.from_deg_angle(d.get("text_rotation", d.get("angle", 0))))
    picture = e.get_geometry_block()
    labels = []
    if picture is not None:
        for mark in picture:
            if mark.dxftype() in ("TEXT", "MTEXT"):
                labels.append(mark.plain_text())
                if len(labels) == 1:
                    direction = (
                        mark.get_text_direction()
                        if mark.dxftype() == "MTEXT"
                        else mark.ocs().to_wcs(Vec3.from_deg_angle(mark.dxf.rotation))
                    )
    try:
        measure = e.get_measurement()
    except (ValueError, TypeError, AttributeError, ZeroDivisionError):
        measure = None
    scalar = None
    if isinstance(measure, Vec3):
        measure = list(measure)
    elif measure is not None and e.dimtype in (0, 1, 3, 4):
        if e.dimtype in (0, 1):
            axis = e.ocs().to_wcs(Vec3.from_deg_angle(d.angle))
            if e.dimtype == 1 and d.hasattr("defpoint3") and d.hasattr("defpoint2"):
                axis = d.defpoint3 - d.defpoint2
        else:
            axis = d.defpoint4 - d.defpoint
        if axis.magnitude:
            scalar = float(measure) * m.transform_direction(axis.normalize()).magnitude
    value = f"{measure:g}" if isinstance(measure, (float, int)) else ""
    text = " ".join(labels) if labels else (raw or "<>").replace("<>", value)
    v = m.transform_direction(direction)
    return {
        "raw_text": raw,
        "text": text,
        "dimtype": e.dimtype,
        "dimension_block": d.get("geometry"),
        "raw_measurement": measure,
        "measurement_mm": scalar,
        "definition_points_mm": refs,
        "anchor_mm": point(m.transform(pos)),
        "rotation_rad": atan2(v.y, v.x),
    }


def normalize_mirrored_geometry(path, closed):
    """闭合轮廓统一为俯视逆时针，开折线保持原来起点和终点。"""
    if not closed or len(path) < 3:
        return False
    x, y = path[0][:2]
    area = sum((a[0] - x) * (b[1] - y) - (a[1] - y) * (b[0] - x) for a, b in zip(path, path[1:]))
    if area < 0:
        path.reverse()
        return True
    return False


def geometry(e, m):
    """保留精确线段与文字落点，曲线给出离散轮廓，圆和弧另存参数基向量。"""
    kind = e.dxftype()
    d = e.dxf
    props = {}
    closed = False
    loops = None
    if kind in MARKS:
        props = dimension_data(e, m) if kind == "DIMENSION" else text_data(e, m)
        if kind in ("ATTRIB", "ATTDEF"):
            props.update(tag=d.tag, invisible=bool(d.flags & 1))
        return {**props, "paths_mm": [[props["anchor_mm"]]]}
    if kind == "LINE":
        vertices = [d.start, d.end]
    elif kind == "POINT":
        vertices = [d.location]
    elif kind in ("SOLID", "TRACE", "3DFACE"):
        vertices = e.wcs_vertices(close=True)
        closed = True
    elif kind == "LEADER":
        vertices = e.vertices
    elif kind in ("POLYLINE", "LWPOLYLINE", "ARC", "CIRCLE", "ELLIPSE", "SPLINE", "HATCH"):
        sagitta = CURVE_TOL_MM / hypot(m.ux.magnitude, m.uy.magnitude, m.uz.magnitude)
        if kind == "HATCH":
            # 各环保持原顺序和绕向，避免破坏孔洞信息。
            loops = [list(p.flattening(sagitta, segments=4)) for p in from_hatch(e) if len(p)]
        elif kind in ("LWPOLYLINE", "POLYLINE"):
            if kind == "POLYLINE" and (e.is_poly_face_mesh or e.is_polygon_mesh):
                return None
            closed = e.closed if kind == "LWPOLYLINE" else e.is_closed
            if e.has_arc:
                vertices = list(make_path(e).flattening(sagitta, segments=4))
                props["curved"] = True
            else:
                vertices = list(e.vertices_in_wcs() if kind == "LWPOLYLINE" else e.points_in_wcs())
                if closed and vertices and vertices[0] != vertices[-1]:
                    vertices.append(vertices[0])
        else:
            if kind == "ELLIPSE":
                # 非零起参的完整椭圆，其终参可能超过 2π。取模会把整圈误判为空弧。
                first, last = d.start_param, d.end_param
                span = last - first
                if abs(abs(span) - tau) < 1e-9:
                    span = tau
                elif span < 0:
                    span %= tau
                if not 0 < span <= tau:
                    raise ValueError("椭圆参数跨度无效")
                n = max(12, ceil(span * sqrt(d.major_axis.magnitude / (8 * sagitta))))
                if n > 100000:
                    raise ValueError("椭圆离散点数超限")
                vertices = list(e.vertices(first + span * i / n for i in range(n + 1)))
                props.update(
                    center_mm=point(m.transform(d.center)),
                    major_axis_mm=point(m.transform_direction(d.major_axis)),
                    minor_axis_mm=point(m.transform_direction(e.minor_axis)),
                    start_param=first,
                    span_rad=span,
                )
            else:
                if kind in ("ARC", "CIRCLE") and d.radius <= 0:
                    raise ValueError("半径非正")
                vertices = list(e.flattening(sagitta))
                if kind == "ARC" and not vertices and d.start_angle != d.end_angle:
                    vertices = [e.start_point, e.end_point]
            closed = kind == "CIRCLE" or (
                len(vertices) > 2 and vertices[0].isclose(vertices[-1], rel_tol=0, abs_tol=1e-8)
            )
            if kind in ("ARC", "CIRCLE"):
                ocs = e.ocs()
                props.update(
                    center_mm=point(m.transform(ocs.to_wcs(d.center))),
                    radius_x_mm=point(m.transform_direction(ocs.ux * d.radius)),
                    radius_y_mm=point(m.transform_direction(ocs.uy * d.radius)),
                )
                if kind == "ARC":
                    props.update(start_rad=radians(d.start_angle), end_rad=radians(d.end_angle))
    else:
        return None
    if loops is None:
        loops = [vertices]
    paths = [[point(m.transform(p)) for p in ring] for ring in loops if ring]
    if not paths or not all(paths):
        raise ValueError("没有可读取的轮廓")
    ring = paths[0]
    if kind == "ARC":
        x, y = props["radius_x_mm"], props["radius_y_mm"]
        props["source_start_mm"], props["source_end_mm"] = ring[0], ring[-1]
        reverse = x[0] * y[1] - x[1] * y[0] < 0
        if reverse:
            ring.reverse()
        props["reversed"] = reverse
    elif closed:
        props.update(closed=True, reversed=normalize_mirrored_geometry(ring, True))
    return {**props, "paths_mm": paths}


def bounds(paths):
    x, y = zip(*((p[0], p[1]) for path in paths for p in path))
    return [min(x), min(y), max(x), max(y)]


def extend(box, part):
    if not box:
        box.extend(part)
    else:
        box[:] = [min(box[0], part[0]), min(box[1], part[1]), max(box[2], part[2]), max(box[3], part[3])]


class BlockReader:
    """路径上的块名集合只保护当前分支。其他实例可以合法地复用同一子块。"""

    def __init__(self, emit, source_file, factor, max_depth=MAX_DEPTH):
        if not isfinite(factor) or factor <= 0:
            raise ValueError("毫米换算因子必须为正数")
        self.emit = emit
        self.source_file = source_file
        self.factor = factor
        self.max_depth = max_depth
        self.instances: list[dict] = []
        self.issues: list[dict] = []
        self.unsupported: list[dict] = []
        self.templates: list[dict] = []
        self.counts: Counter = Counter()
        self.seen: set[str] = set()

    def read(self, doc):
        root = Matrix44.scale(self.factor)
        for e in doc.modelspace():
            self.visit(e, root, [], (), None)

    def visit(self, e, m, path, visited, owner):
        d = e.dxf
        layer = d.get("layer", "0")
        effective = owner["layer"] if owner and layer == "0" else layer
        if e.dxftype() == "INSERT":
            self.expand_insert_recursive(e, m, path, visited, effective, owner)
            return
        key = "/".join([*path, d.handle])
        if key in self.seen:
            raise ValueError(f"重复对象 {key}")
        self.seen.add(key)
        row = {
            "id": key,
            "file": self.source_file,
            "handle": d.handle,
            "type": e.dxftype(),
            "layer": effective,
            "source_layer": layer,
            "insert_path": path,
            "is_mirrored": owner["is_mirrored"] if owner else False,
            "attribs": owner["attribs"] if owner else {},
        }
        if row["type"] == "ATTDEF" and (not e.is_const or owner and d.tag in owner["attribs"]):
            self.templates.append({**row, "tag": d.tag, "raw_text": d.text})
            return
        try:
            shape = geometry(e, m)
            if shape is None:
                self.unsupported.append(row)
                return
            row.update(shape, bbox_mm=bounds(shape["paths_mm"]))
        except FAILURES as exc:
            self.issues.append({**row, "reason": "GEOMETRY", "detail": f"{type(exc).__name__} {exc}"})
            return
        if owner:
            extend(owner["bbox_mm"], row["bbox_mm"])
        self.counts[row["type"]] += 1
        self.emit(row)

    def expand_insert_recursive(self, e, parent_matrix, path, visited, layer, owner):
        d = e.dxf
        name = d.name
        block = e.block()
        handle = d.handle
        # MINSERT 各格共享定义和原句柄，格序号用于区分位置。
        refs = e.multi_insert() if e.mcount > 1 else (e,)
        previous = owner
        for i, ref in enumerate(refs):
            token = f"{handle}[{i}]" if e.mcount > 1 else handle
            chain = path + [token]
            item = {
                "id": "/".join(chain),
                "handle": handle,
                "name": name,
                "layer": layer,
                "insert_path": chain,
                "attribs": {a.dxf.tag: a.dxf.text for a in e.attribs},
                "bbox_mm": [],
                "status": "OK",
            }
            self.instances.append(item)
            try:
                current = ref.matrix44() @ parent_matrix
                origin = ref.ocs().to_wcs(ref.dxf.insert)
                item.update(
                    is_mirrored=mirrored(current),
                    insert_mm=point(parent_matrix.transform(origin)),
                    matrix_to_mm=[list(r) for r in current.rows()],
                    base_raw=point(block.block.dxf.base_point) if block is not None else None,
                    scale=[d.xscale, d.yscale, d.zscale],
                    rotation_rad=radians(d.rotation),
                )
            except FAILURES as exc:
                item.update(status="TRANSFORM", detail=str(exc))
                self.issues.append(item)
                continue
            # ATTRIB 已在插入对象的父坐标系。再乘本级矩阵会让它平移或旋转两次。
            offset = origin - e.ocs().to_wcs(d.insert)
            attr_matrix = Matrix44.translate(*offset) @ parent_matrix if offset.magnitude else parent_matrix
            for attr in e.attribs:
                self.visit(attr, attr_matrix, chain, visited, item)
            if name.casefold() in visited:
                item["status"] = "CYCLE"
            elif len(chain) > self.max_depth:
                item["status"] = "DEPTH"
            elif block is None:
                item["status"] = "MISSING"
            elif not len(block):
                item["status"] = "EMPTY"
            else:
                for child in block:
                    self.visit(child, current, chain, visited + (name.casefold(),), item)
            if not item["bbox_mm"]:
                x, y, _ = item["insert_mm"]
                item["bbox_mm"] = [x, y, x, y]
            if previous:
                extend(previous["bbox_mm"], item["bbox_mm"])
            if item["status"] != "OK":
                self.issues.append(item)
