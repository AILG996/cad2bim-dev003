"""P04 空间查询。文字与尺寸按锚点，几何按可见轮廓，边界相触算命中。"""

import math
import shapely
from shapely import STRtree, Point, LineString, GeometryCollection


def geometry_for(row):
    parts = [Point(p[0][:2]) if len(p) == 1 else LineString([v[:2] for v in p]) for p in row["paths_mm"]]
    return parts[0] if len(parts) == 1 else GeometryCollection(parts)


class SpatialIndex:
    """索引序号与 flat_geometry 的行序一致。查询结果固定按原始顺序返回。"""

    def __init__(self, rows=()):
        self.ids: list[str] = []
        self.shapes: list = []
        self.tree: STRtree | None = None
        for row in rows:
            self.add(row)

    def add(self, row):
        self.ids.append(row["id"])
        self.shapes.append(geometry_for(row))
        self.tree = None

    def query(self, window, *, scan=False):
        if len(window) != 4 or not all(map(math.isfinite, window)):
            raise ValueError("查询范围需要四个有限毫米坐标")
        x, y, u, v = window
        if not (u > x and v > y):
            raise ValueError("查询框宽高必须为正")
        rectangle = shapely.box(x, y, u, v)
        if scan:
            hits = shapely.intersects(self.shapes, rectangle).nonzero()[0]
        else:
            if self.tree is None:
                self.tree = STRtree(self.shapes)
            hits = self.tree.query(rectangle, predicate="intersects")
        return [self.ids[i] for i in sorted(hits)]

    def export(self):
        return {
            "unit": "mm",
            "rule": "anchor_or_boundary_intersection",
            "ids": self.ids,
            "bbox_mm": shapely.bounds(self.shapes).tolist() if self.shapes else [],
        }
