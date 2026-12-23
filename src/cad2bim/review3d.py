"""P19 合并模型的离线 3D 验收页。只读 model.json，生成单文件 WebGL2 查看器。"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import webbrowser

from shapely import Polygon
from shapely.ops import triangulate

from cad2bim.geo.structure import CATEGORIES, load as load_structure
from cad2bim.p02 import dump, embedded, load

COLORS = {
    "wall": (0.58, 0.66, 0.72),
    "wall_fill": (0.78, 0.85, 0.88),
    "door": (0.85, 0.47, 0.09),
    "window": (0.02, 0.71, 0.83),
    "panel": (0.31, 0.86, 0.78),
    "panel_door": (0.95, 0.62, 0.18),
    "panel_window": (0.05, 0.62, 0.72),
    "stair": (0.06, 0.72, 0.53),
    "landing": (0.20, 0.83, 0.60),
    "railing": (0.96, 0.25, 0.37),
    "column": (0.36, 0.42, 0.50),
    "beam": (0.26, 0.32, 0.40),
    "slab": (0.72, 0.78, 0.82),
    "foundation": (0.45, 0.42, 0.38),
    "roof": (0.62, 0.38, 0.16),
    "step": (0.60, 0.58, 0.54),
    "gable": (0.55, 0.60, 0.64),
}
NAMES = {
    "wall": "墙",
    "wall_fill": "过梁/窗下墙",
    "door": "门",
    "window": "窗",
    "panel": "幕墙分格",
    "panel_door": "幕墙门扇",
    "panel_window": "幕墙窗扇",
    "stair": "梯段",
    "landing": "平台",
    "railing": "栏杆",
    "column": "柱（结构）",
    "beam": "梁（结构）",
    "slab": "板（结构）",
    "foundation": "基础",
    "roof": "屋面",
    "step": "踏步",
    "gable": "山墙",
}
ORDER = ["wall", "wall_fill", "door", "window", "panel", "panel_door", "panel_window", "stair", "landing", "railing", "column", "beam", "slab", "foundation", "roof", "step", "gable"]


def triangles(profile, holes=None):
    polygon = Polygon(profile, holes or [])
    if not polygon.is_valid or polygon.area <= 0:
        return []
    result = []
    for part in triangulate(polygon):
        if polygon.covers(part.representative_point()):
            coords = list(part.exterior.coords)[:3]
            result.append(coords)
    return result


class Soup:
    def __init__(self):
        self.data: dict[str, dict[str, list[float]]] = {key: dict(positions=[], normals=[], colors=[]) for key in ORDER}
        self.counts = {key: 0 for key in ORDER}

    def tri(self, key, a, b, c, normal=None):
        if normal is None:
            ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
            vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
            nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            length = (nx * nx + ny * ny + nz * nz) ** 0.5 or 1.0
            normal = (nx / length, ny / length, nz / length)
        color = COLORS[key]
        target = self.data[key]
        for point in (a, b, c):
            target["positions"].extend(round(value, 3) for value in point)
            target["normals"].extend(round(value, 5) for value in normal)
            target["colors"].extend(color)

    def quad(self, key, a, b, c, d):
        self.tri(key, a, b, c)
        self.tri(key, a, c, d)

    def prism(self, key, profile, z0, z1, holes=None):
        faces = triangles(profile, holes)
        for face in faces:
            bottom = [[point[0], point[1], z0] for point in face]
            top = [[point[0], point[1], z1] for point in face]
            self.tri(key, bottom[0], bottom[2], bottom[1], (0, 0, -1))
            self.tri(key, top[0], top[1], top[2], (0, 0, 1))
        for ring in [profile] + list(holes or []):
            points = [[point[0], point[1]] for point in ring]
            if points[0] == points[-1]:
                points = points[:-1]
            for index, first in enumerate(points):
                second = points[(index + 1) % len(points)]
                self.quad(
                    key,
                    [first[0], first[1], z0],
                    [second[0], second[1], z0],
                    [second[0], second[1], z1],
                    [first[0], first[1], z1],
                )

    def section(self, key, profile, start, end, width):
        run = ((end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2) ** 0.5
        if run <= 0:
            return
        ux, uy = (end[0] - start[0]) / run, (end[1] - start[1]) / run
        nx, ny = -uy, ux
        half = width / 2

        def world(point, side):
            return [
                start[0] + point[0] * ux + side * half * nx,
                start[1] + point[1] * uy + side * half * ny,
                point[1],
            ]

        faces = triangles(profile)
        for face in faces:
            front = [world(point, -1) for point in face]
            back = [world(point, 1) for point in face]
            self.tri(key, front[0], front[2], front[1], (-nx, -ny, 0))
            self.tri(key, back[0], back[1], back[2], (nx, ny, 0))
        points = [[point[0], point[1]] for point in profile]
        if points[0] == points[-1]:
            points = points[:-1]
        for index, first in enumerate(points):
            second = points[(index + 1) % len(points)]
            self.quad(
                key,
                world([first[0], first[1]], -1),
                world([second[0], second[1]], -1),
                world([second[0], second[1]], 1),
                world([first[0], first[1]], 1),
            )

    def post(self, key, x, y, z0, z1, width=50):
        half = width / 2
        profile = [
            [x - half, y - half],
            [x + half, y - half],
            [x + half, y + half],
            [x - half, y + half],
            [x - half, y - half],
        ]
        self.prism(key, profile, z0, z1)

    def beam(self, key, first, second, z0, z1, width):
        dx, dy = second[0] - first[0], second[1] - first[1]
        length = (dx * dx + dy * dy) ** 0.5
        if length <= 0:
            return
        nx, ny = -dy / length * width / 2, dx / length * width / 2
        corners = [
            [first[0] + nx, first[1] + ny],
            [second[0] + nx, second[1] + ny],
            [second[0] - nx, second[1] - ny],
            [first[0] - nx, first[1] - ny],
        ]
        self.prism(key, corners + [corners[0]], z0, z1)

    def mesh(self, key, vertices, faces):
        if not vertices or not faces:
            raise ValueError("三角网缺少顶点或面片")
        n_verts = len(vertices)
        for v in vertices:
            if len(v) != 3:
                raise ValueError("三角网顶点必须为三维坐标")
        for face in faces:
            if len(face) != 3:
                raise ValueError("三角网面片必须为三角形")
            i0, i1, i2 = int(face[0]), int(face[1]), int(face[2])
            if not (0 <= i0 < n_verts and 0 <= i1 < n_verts and 0 <= i2 < n_verts):
                raise ValueError(f"三角网面片索引越界: {face} (顶点数 {n_verts})")
            self.tri(key, vertices[i0], vertices[i1], vertices[i2])


def section_points(profile):
    """梯段剖面是 (s,z)，这里复用 (s,z) 作为多边形坐标。"""
    return [[point[0], point[1]] for point in profile]


def build(model, structure=None):
    structure = structure or []
    if structure:
        existing_ids = {item["component_id"] for item in model["components"]}
        overlap = [item["component_id"] for item in structure if item.get("component_id") in existing_ids]
        if overlap:
            raise ValueError("review3d 输入模型已包含重复结构构件: " + str(overlap[:5]))
    soup = Soup()
    in_band = {
        row["opening_id"]
        for row in model.get("decisions", [])
        if row["kind"] == "opening_in_curtain_wall"
    }
    for item in model["components"]:
        category = item["category"]
        if category == "wall_segment":
            soup.prism("wall", item["profile_mm"], item["z0_mm"], item["z1_mm"])
            soup.counts["wall"] += 1
        elif category in ("wall_lintel", "wall_sill"):
            soup.prism("wall_fill", item["profile_mm"], item["z0_mm"], item["z1_mm"])
            soup.counts["wall_fill"] += 1
        elif category == "door":
            if item.get("opening_id") in in_band:
                continue
            soup.prism("door", item["profile_mm"], item["z0_mm"], item["z1_mm"])
            soup.counts["door"] += 1
        elif category == "window":
            soup.prism("window", item["profile_mm"], item["z0_mm"], item["z1_mm"])
            soup.counts["window"] += 1
        elif category == "curtain_wall":
            continue
        elif category == "curtain_panel":
            parent = next(row for row in model["components"] if row["component_id"] == item["parent_id"])
            half = parent["thickness_mm"] / 2
            plane = parent["plane_mm"]
            if parent["vertical"]:
                profile = [
                    [plane - half, item["u0_mm"]],
                    [plane + half, item["u0_mm"]],
                    [plane + half, item["u1_mm"]],
                    [plane - half, item["u1_mm"]],
                    [plane - half, item["u0_mm"]],
                ]
            else:
                profile = [
                    [item["u0_mm"], plane - half],
                    [item["u1_mm"], plane - half],
                    [item["u1_mm"], plane + half],
                    [item["u0_mm"], plane + half],
                    [item["u0_mm"], plane - half],
                ]
            key = "panel_door" if item.get("role") == "door_glass" else "panel_window" if item.get("role") == "window_glass" else "panel"
            soup.prism(key, profile, item["z0_mm"], item["z1_mm"])
            soup.counts[key] += 1
        elif category == "stair_flight":
            soup.section("stair", section_points(item["section_profile_mm"]), item["start_mm"], item["end_mm"], item["width_mm"])
            soup.counts["stair"] += 1
        elif category == "stair_landing":
            profile = [
                [item["x0_mm"], item["y0_mm"]],
                [item["x1_mm"], item["y0_mm"]],
                [item["x1_mm"], item["y1_mm"]],
                [item["x0_mm"], item["y1_mm"]],
                [item["x0_mm"], item["y0_mm"]],
            ]
            soup.prism("landing", profile, item["z0_mm"], item["z1_mm"])
            soup.counts["landing"] += 1
        elif category in CATEGORIES:
            if item.get("geometry_type") == "triangulated_mesh":
                soup.mesh(category, item.get("vertices_mm"), item.get("faces"))
            else:
                soup.prism(category, item["profile_mm"], item["z0_mm"], item["z1_mm"], item.get("holes_mm"))
            soup.counts[category] += 1
        elif category == "railing":
            height = item.get("height_mm", 900)
            first = item["path"][0]
            for point in item["path"][1:]:
                high = max(first[2], point[2])
                soup.beam("railing", first, point, high - 60, high, 60)
                length = ((point[0] - first[0]) ** 2 + (point[1] - first[1]) ** 2) ** 0.5
                count = max(1, int(length // 1000))
                for index in range(count + 1):
                    ratio = index / count
                    x = first[0] + (point[0] - first[0]) * ratio
                    y = first[1] + (point[1] - first[1]) * ratio
                    z = first[2] + (point[2] - first[2]) * ratio
                    soup.post("railing", x, y, z - height, z)
                first = point
            soup.counts["railing"] += 1
    for item in structure:
        if item.get("geometry_type") == "triangulated_mesh":
            soup.mesh(item["category"], item.get("vertices_mm"), item.get("faces"))
        else:
            soup.prism(item["category"], item["profile_mm"], item["z0_mm"], item["z1_mm"], item.get("holes_mm"))
        soup.counts[item["category"]] += 1
    positions: list[float] = []
    normals: list[float] = []
    colors: list[float] = []
    categories = []
    for key in ORDER:
        target = soup.data[key]
        start = len(positions) // 3
        positions.extend(target["positions"])
        normals.extend(target["normals"])
        colors.extend(target["colors"])
        count = len(positions) // 3 - start
        categories.append(
            dict(key=key, name=NAMES[key], color=COLORS[key], start=start, count=count, components=soup.counts[key])
        )
    if not positions:
        raise ValueError("模型没有可渲染的三角面")
    xs = positions[0::3]
    ys = positions[1::3]
    zs = positions[2::3]
    bbox = [min(xs), min(ys), min(zs), max(xs), max(ys), max(zs)]
    return dict(
        version="3D.1",
        unit="mm",
        source=model.get("run_id"),
        components=len(model["components"]) + len(structure),
        p19_components=len(model["components"]),
        structure=sum(1 for item in model["components"] if item["category"] in CATEGORIES) + len(structure),
        solids=sum(soup.counts.values()),
        triangles=len(positions) // 9,
        bbox=bbox,
        categories=categories,
        positions=positions,
        normals=normals,
        colors=colors,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p19", type=Path, required=True)
    parser.add_argument("--p11", type=Path, required=True)
    parser.add_argument("--p12", type=Path, required=True)
    parser.add_argument("--p13", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("artifacts/review3d"))
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    try:
        folder = args.p19.resolve()
        model = load(folder / "model.json")
        structure, sources = load_structure(
            args.p11, args.p12, args.p13, case_key=model["case_key"]
        )
        data = build(model, structure)
        run = args.root.resolve() / "sample" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        run.mkdir(parents=True)
        template = Path(__file__).with_suffix(".html").read_text("utf8")
        (run / "index.html").write_text(template.replace("/*DATA*/", embedded(data)), "utf8")
        dump(
            run / "model_full.json",
            dict(
                model,
                version="P19.2",
                components=model["components"] + structure,
                structure=structure,
                structure_sources=sources,
                note=f"P19 围护与楼梯 + P11–P13 的 {len(structure)} 个实图结构构件，用于 3D 验收合拢。",
            ),
        )
        dump(
            run / "report.json",
            dict(
                version="3D.1",
                unit="mm",
                source=str(folder),
                components=data["components"],
                p19_components=data["p19_components"],
                structure=data["structure"],
                solids=data["solids"],
                triangles=data["triangles"],
                structure_sources=sources,
                missing_structure=0,
                categories=[dict(key=row["key"], components=row["components"]) for row in data["categories"]],
                bbox=data["bbox"],
                ok=True,
            ),
        )
    except (ValueError, TypeError, KeyError, IndexError, RuntimeError, OSError) as exc:
        print("3D 暂缓", exc, file=sys.stderr)
        return 2
    print("3D", data["components"], "构件", data["triangles"], "三角面", run / "index.html")
    if args.open:
        webbrowser.open((run / "index.html").resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
