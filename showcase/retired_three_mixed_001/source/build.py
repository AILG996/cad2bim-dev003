"""从本项目公开样题的 IFC 和局部 CAD 线稿构建离线 Three.js 演示。"""
import json
import os
from pathlib import Path
import subprocess
from collections import Counter
import ifcopenshell
import ifcopenshell.geom
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CASE = HERE.parent / "case_001"
OUT = CASE / "CAD2BIM_三维转换演示.html"
BUILD = Path(os.getenv("THREE_BUILD", HERE))
TYPES = {"Wall": "wall", "Column": "column", "Beam": "beam", "Slab": "slab",
         "StairFlight": "stair", "Door": "door", "Window": "window",
         "Railing": "rail", "Roof": "roof"}


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def solids():
    file = ifcopenshell.open(str(CASE / "001.ifc"))
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    result = []
    for obj in file.by_type("IfcElement"):
        shape = ifcopenshell.geom.create_shape(settings, obj)
        vertices = np.asarray(shape.geometry.verts).reshape(-1, 3)
        faces = list(shape.geometry.faces)
        assert np.isfinite(vertices).all() and len(faces) % 3 == 0 and max(faces) < len(vertices)
        kind = TYPES[obj.is_a()[3:]]
        if obj.Name.startswith("LD-"):
            kind = "stair"
        level = next((i for i in (1, 2, 3) if f"-F{i}-" in obj.Name), None)
        if "-ATTIC-" in obj.Name:
            level = 4
        assert level
        if kind == "roof" or obj.Name.endswith("-CAP"):
            level = 4
        if obj.Name.startswith("FT-"):
            level = 0
        result.append([obj.Name, kind, level, obj.is_a(), vertices.round(6).ravel().tolist(), faces])
    assert len(result) == len({x[0] for x in result}) == 611
    print("实体", len(result), Counter(x[1] for x in result))
    return result


def plans():
    frames = load(ROOT / "artifacts/p07/sample/20261221-131153-721764/001/frames.json")
    flat = load(ROOT / "artifacts/p04/sample/20261220-223314-912418/001/architecture/flat_geometry.json")
    plans = []
    for level in (1, 2, 3):
        pair = next(x for x in frames["pairs"] if x["storey_id"] == f"F{level}" and x.get("arch_to_global"))
        a, b, _ = pair["arch_to_global"]
        paths = [[], [], [], []]
        for row in flat:
            layer = row["layer"]
            if not layer.startswith("0A-") or row["type"] in ("MTEXT", "TEXT", "HATCH"):
                continue
            if "WALL" in layer or "COLS" in layer:
                group = 0
            elif "D&W" in layer or "STRS" in layer:
                group = 1
            elif "DIMS" in layer or "GRID" in layer:
                group = 2
            else:
                group = 3
            for path in row.get("paths_mm", []):
                last = None
                for x, y, *_ in path:
                    p = (round(a[0]*x+a[1]*y+a[2]), round(b[0]*x+b[1]*y+b[2]))
                    if not (-4600 < p[0] < 16500 and -4300 < p[1] < 22500):
                        last = None
                        continue
                    if last and p != last:
                        paths[group].extend((*last, *p))
                    last = p
        print("线段", level, [len(g)//4 for g in paths])
        assert paths[0] and paths[1]
        plans.append(paths)
    return plans


if __name__ == "__main__":
    payload = json.dumps(dict(solids=solids(), plans=plans()), separators=(",", ":"), allow_nan=False)
    modules = BUILD / "node_modules"
    assert load(modules / "three/package.json")["version"] == "0.180.0"
    bundle = BUILD / "scene.min.js"
    subprocess.run(["node", str(modules / "esbuild/bin/esbuild"), str(HERE / "scene.js"),
                    "--bundle", "--minify", "--format=iife", "--legal-comments=none",
                    "--outfile=" + str(bundle)], env=dict(os.environ, NODE_PATH=str(modules)), check=True)
    html = (HERE / "layout.html").read_text(encoding="utf8")
    html = html.replace("/*THREE_LICENSE*/", (modules / "three/LICENSE").read_text(encoding="utf8"))
    html = html.replace("/*PAYLOAD*/", payload).replace("/*APP*/", bundle.read_text(encoding="utf8"))
    OUT.write_text(html, encoding="utf8")
    print(OUT, OUT.stat().st_size)
