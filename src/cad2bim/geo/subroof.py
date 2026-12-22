"""P13 筏板、分阶基础和有明确棱线的等坡屋面。坐标、标高、竖厚均为毫米。"""

from math import dist, isfinite
import shapely as sh
from shapely.ops import polygonize, unary_union
from shapely.geometry.polygon import orient
import trimesh

from cad2bim.geo.column_sections import one, require
from cad2bim.geo.framing import part
from cad2bim.geo.framing_audit import reference


def foundation(steps, bottom_mm, ctx):
    """按自下而上的不重复层高累计，禁止传入累计高度冒充标高。"""
    require(steps and isfinite(bottom_mm), "基础缺少底高或台阶")
    items = []
    base = None
    for i, (shape, height, source) in enumerate(steps, 1):
        require(
            isfinite(height) and height > 0 and shape.is_valid and shape.area > 0,
            "基础层高或轮廓无效",
        )
        require(base is None or base.covers(shape), "上阶越出下阶")
        row = part(
            f"BASE-{i}", "slab", shape, bottom_mm + height, height, ctx, source, step=i
        )
        row.update(
            category="footing", ifc_class="IfcFooting", predefined_type="NOTDEFINED"
        )
        items.append(row)
        bottom_mm += height
        base = shape
    return items


def facets(segments):
    """只接受完整分区，每片必须有一条水平檐边。"""
    require(
        segments and all(len(s) == 2 and dist(*s) > 0.01 for s in segments), "棱线退化"
    )
    network = sh.MultiLineString(segments)
    faces = list(polygonize(network))
    cover = unary_union(faces)
    require(
        len(faces) >= 2
        and isinstance(cover, sh.Polygon)
        and not cover.interiors
        and all(not face.interiors for face in faces),
        "屋面未闭合或存在孤岛",
    )
    used = unary_union([face.boundary for face in faces])
    require(
        abs(used.length - network.length) < 0.01
        and network.difference(used).length < 0.01,
        "重复或悬空棱线",
    )
    planes = []
    for face in sorted(faces, key=lambda f: f.centroid.coords[0]):
        points = list(face.exterior.coords)
        edge = one(
            (
                sh.LineString([a, b])
                for a, b in zip(points, points[1:])
                if cover.boundary.covers(sh.LineString([a, b]))
            ),
            "每片檐边",
        )
        planes.append((face, edge))
    return cover, planes


def run_mm(edge, xy):
    """点到檐口所在直线的水平垂距，允许垂足位于延长线。"""
    (a, b), (c, d) = edge.coords
    return abs((xy[0] - a) * (d - b) - (xy[1] - b) * (c - a)) / edge.length


def solve(planes, controls):
    checks = []
    for control in controls:
        point = sh.Point(control["xy_mm"])
        runs = [
            run_mm(edge, point.coords[0])
            for face, edge in planes
            if face.boundary.distance(point) < 0.01
        ]
        require(
            runs and max(runs) - min(runs) < 0.01 and isfinite(control["z_mm"]),
            "标高点不在等坡棱线",
        )
        checks.append(dict(control, run_mm=min(runs)))
    low = one({c["z_mm"] for c in checks if c["run_mm"] < 0.01}, "檐口高程")
    high = max(checks, key=lambda c: c["run_mm"])
    require(high["run_mm"] > 0.01 and high["z_mm"] > low, "缺少高位控制点")
    slope = (high["z_mm"] - low) / high["run_mm"]
    for c in checks:
        c["error_mm"] = low + slope * c["run_mm"] - c["z_mm"]
        require(abs(c["error_mm"]) <= 1, "坡度与标高不符")
    for i, (face, edge) in enumerate(planes):
        for other, second in planes[:i]:
            seam = face.intersection(other)
            for pt in sh.get_coordinates(seam):
                require(
                    abs(run_mm(edge, pt) - run_mm(second, pt)) * slope < 0.01,
                    "接缝高差",
                )
    return low, slope, checks


def mesh(shape, edge, low, slope, depth):
    """三角面顶朝上，底朝下，外环和内洞用相反方向封边。"""
    require(
        isfinite(depth)
        and depth > 0
        and isfinite(slope)
        and slope > 0
        and isfinite(low),
        "坡度或厚度无效",
    )
    shape = orient(shape, sign=1)
    xy = [
        pt
        for ring in (shape.exterior, *shape.interiors)
        for pt in list(ring.coords)[:-1]
    ]
    index = {q: i for i, q in enumerate(xy)}
    n = len(xy)
    vertices = [
        [x, y, low + run_mm(edge, (x, y)) * slope - offset]
        for offset in (0, depth)
        for x, y in xy
    ]
    faces = []
    for tri in sh.constrained_delaunay_triangles(shape).geoms:
        a, b, c = [index[q] for q in list(orient(tri, sign=1).exterior.coords)[:-1]]
        faces.extend([[a, b, c], [c + n, b + n, a + n]])
    for ring in (shape.exterior, *shape.interiors):
        for start, end in zip(ring.coords, list(ring.coords)[1:]):
            i, j = index[start], index[end]
            faces.extend([[i, i + n, j + n], [i, j + n, j]])
    solid = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    require(
        solid.is_volume and abs(solid.volume - shape.area * depth) < 0.001,
        "坡片网格未闭合或体积不符",
    )
    return vertices, faces


def roof(lines, controls, holes, depth, ctx):
    cover, planes = facets([e["xy"] for e in lines])
    low, slope, checks = solve(planes, controls)
    items, refs = [], []
    for i, hole in enumerate(holes):
        require(
            hole.is_valid
            and hole.area > 0
            and sum(face.contains_properly(hole) for face, _ in planes) == 1
            and all(hole.disjoint(h) for h in holes[:i]),
            "洞口跨脊、越界或重复",
        )
    for i, (face, edge) in enumerate(planes, 1):
        poly = face.difference(unary_union([h for h in holes if face.contains(h)]))
        vs, fs = mesh(poly, edge, low, slope, depth)
        source = one(
            (e["id"] for e in lines if edge.equals(sh.LineString(e["xy"]))), "檐边来源"
        )
        high = low + slope * max(run_mm(edge, q) for q in face.exterior.coords)
        row = part(
            f"ROOF-{i}",
            "slab",
            poly,
            high,
            depth,
            ctx,
            source,
            eave_mm=list(edge.coords),
            slope=slope,
        )
        row.update(
            geometry_type="triangulated_mesh",
            predefined_type="ROOF",
            vertices_mm=vs,
            faces=fs,
            z_bottom_mm=low - depth,
        )
        items.append(row)
        ref = reference(
            row,
            list(face.exterior.coords),
            high,
            high - low + depth,
            poly.area * depth / 1e9,
        )
        ref["holes_mm"] = row["holes_mm"]
        refs.append(ref)
    return (
        items,
        refs,
        dict(
            eave_z_mm=low,
            slope=slope,
            controls=checks,
            net_mm2=cover.area - sum(h.area for h in holes),
        ),
    )
