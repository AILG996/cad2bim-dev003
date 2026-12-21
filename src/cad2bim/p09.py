"""P09 从 P08 合格批次导出 IFC4，重开并检查空间树与构件。"""

import argparse
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import webbrowser

import ifcopenshell
import ifcopenshell.api
import numpy as np

from cad2bim import p08
from cad2bim.ifc_engine.builder import export_elements_to_ifc
from cad2bim.ifc_engine.readback import digest, measure, read_model
from cad2bim.ifc_engine.records import validate_batch
from cad2bim.p02 import dump, load, embedded

VERSION = "P09.1"


def input_batch(folder):
    folder = folder.resolve()
    report = load(folder / "report.json")
    if report["version"] != p08.VERSION or report["unit"] != "mm" or report["run_id"] != folder.name:
        raise ValueError("P08 版本、单位或批次错误")
    if "storeys.json" not in report.get("sha256", {}):
        raise ValueError("请为 P08 汇总提供 storeys 或联查 P07")
    for name in ["canonical_elements.json", "storeys.json", "validation.json"]:
        if report.get("sha256", {}).get(name) != digest(folder / name):
            raise ValueError("P08 文件有变动或未交付，请重跑 P08 · " + name)
    storeys = load(folder / "storeys.json")
    items = load(folder / "canonical_elements.json")
    if not isinstance(items, list) or not items or not storeys or report["accepted"] != len(items):
        raise ValueError("没有可建模的合格记录或楼层")
    accepted, _ = validate_batch(items, storeys=p08.storey_ids(storeys))
    if accepted != items:
        raise ValueError("P08 记录复检失败")
    indices = {r["element_id"]: r["index"] for r in load(folder / "validation.json") if r["status"] == "通过"}
    if list(indices) != [r["element_id"] for r in items]:
        raise ValueError("构件与来源编号不一致")
    for e in items:
        if (
            e["geometry_type"] != "vertical_extrusion"
            or e["host_id"]
            or e["parent_id"]
            or e["category"] == "opening"
            or "void_profile_mm" in e
        ):
            raise ValueError(e["element_id"] + " 需要开洞或聚合关系，禁止按独立实体导出")
    return items, storeys, indices


def placement(model, parent, z_mm):
    position = model.createIfcAxis2Placement3D(model.createIfcCartesianPoint((0.0, 0.0, float(z_mm))))
    return model.createIfcLocalPlacement(parent, position)


def write_model(path, items, storeys):
    """借用既有实体构造器，将绝对标高分解成楼层原点与构件局部高度。"""
    origin = {s["storey_id"]: s["elevation_mm"] for s in storeys}
    local = deepcopy(items)
    for e in local:
        base = origin[e["storey_id"]]
        for k in ("z_top_mm", "z_bottom_mm"):
            e[k] -= base
        if e["geometry_type"] == "triangulated_mesh":
            for v in e["vertices_mm"]:
                v[2] -= base
        e["provenance"]["handles"] = [e["provenance"]["handle"]]
    with TemporaryDirectory(prefix="cad2bim-p09-") as tmp:
        temp = Path(tmp) / "local.ifc"
        export_elements_to_ifc(
            local, [dict(s, storey_name=s["storey_id"]) for s in storeys], temp, project_name="CAD2BIM P09"
        )
        f = ifcopenshell.open(str(temp))
    floors = {}
    for floor in f.by_type("IfcBuildingStorey"):
        sid = floor.Name
        floor.LongName = next(s["storey_name"] for s in storeys if s["storey_id"] == sid)
        floor.ObjectPlacement = placement(f, None, origin[sid])
        floors[sid] = floor
    by_id = {e["element_id"]: e for e in items}
    links = []
    for obj in f.by_type("IfcElement"):
        e = by_id[obj.Name]
        floor = floors[e["storey_id"]]
        obj.ObjectPlacement = placement(f, floor.ObjectPlacement, 0)
        prov = e["provenance"]
        pset = next(
            r.RelatingPropertyDefinition
            for r in obj.IsDefinedBy
            if r.RelatingPropertyDefinition.Name == "Pset_Cad2BimProvenance"
        )
        ifcopenshell.api.run(
            "pset.edit_pset",
            f,
            pset=pset,
            properties={
                "SourceFile": prov["file"],
                "InsertPath": json.dumps(prov["insert_path"], ensure_ascii=False),
            },
        )
        links.append(
            dict(
                element_id=obj.Name,
                global_id=obj.GlobalId,
                step_id=obj.id(),
                storey_id=e["storey_id"],
                ifc_class=e["ifc_class"],
                provenance=prov,
            )
        )
    f.write(str(path))
    return links


def slope_demo(run):
    """轴向为 (3,0,4)，两条正交截面边分别平行 Y 和 (-4,0,3)。"""
    start = np.array([0.0, 0.0, 0.0])
    end = np.array([3000.0, 0.0, 4000.0])
    a = np.array([0.0, 100.0, 0.0])
    b = np.array([-40.0, 0.0, 30.0])
    verts = [
        (center + u * a + v * b).tolist()
        for center in (start, end)
        for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]
    faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]]
    for i in range(4):
        j = (i + 1) % 4
        faces.extend([[i, j, j + 4], [i, j + 4, i + 4]])
    beam = dict(
        element_id="B-SLOPE",
        ifc_class="IfcBeam",
        storey_id="F1",
        geometry_type="triangulated_mesh",
        vertices_mm=verts,
        faces=faces,
        z_bottom_mm=-30,
        z_top_mm=4030,
        provenance=dict(
            file="slope.json", view_id="XZ", source_type="computed", insert_path=[], handle="B-SLOPE"
        ),
    )
    path = run / "slope.ifc"
    write_model(path, [beam], [dict(storey_id="F1", storey_name="斜体测试层", elevation_mm=0)])
    result = read_model(path)
    row = result["elements"][0]
    # 根据回读顶点在轴上的投影重新分组，核对两端中心、截面边长与正交性。
    points = np.array(row["vertices_mm"])
    t = points @ np.array([0.6, 0, 0.8])
    cuts = []
    for distance in (0, 5000):
        section = points[np.isclose(t, distance, rtol=0, atol=1e-6)]
        if len(section) != 4:
            raise ValueError("斜体端面异常")
        lengths = sorted(np.linalg.norm(section[i] - section[j]) for i in range(4) for j in range(i))
        if not np.allclose(
            lengths, [100, 100, 200, 200, np.hypot(100, 200), np.hypot(100, 200)], atol=1e-6, rtol=0
        ):
            raise ValueError("斜体截面变形")
        cuts.append(section.mean(axis=0).tolist())
    damaged = measure(points, row["faces"][:-1])
    if (
        not result["ok"]
        or abs(row["volume_m3"] - 0.1) > 1e-12
        or not np.allclose(cuts, [start, end], atol=1e-6, rtol=0)
        or damaged["closed"]
        or len(damaged["open_edges"]) != 3
    ):
        raise ValueError("斜体或缺面自检失败")
    result.update(centres_mm=cuts, damaged=damaged)
    dump(run / "slope.json", result)
    return result


def missing_demo(path, run):
    tests = {}
    for key in ("body", "storey"):
        f = ifcopenshell.open(str(path))
        obj = f.by_type("IfcColumn")[0]
        if key == "body":
            obj.Representation = None
        else:
            f.remove(obj.ContainedInStructure[0])
        copy = run / ("missing_" + key + ".ifc")
        f.write(str(copy))
        check = read_model(copy)
        if check["ok"] or not check["elements"][0]["issues"]:
            raise ValueError("缺项未检出")
        tests[key] = check
    dump(run / "missing.json", tests)
    return tests


def output(run, folder):
    items, storeys, indices = input_batch(folder)
    run.mkdir(parents=True)
    empty = run / "empty.ifc"
    write_model(empty, [], storeys)
    shell = read_model(empty)
    actual = {(s["storey_id"], s["storey_name"], s["elevation_mm"]) for s in shell["storeys"]}
    requested = {(s["storey_id"], s["storey_name"], s["elevation_mm"]) for s in storeys}
    if not shell["ok"] or shell["elements"] or actual != requested:
        raise ValueError("空模型检查失败")
    dump(run / "empty.json", shell)
    path = run / "model.ifc"
    links = write_model(path, items, storeys)
    for link in links:
        link["input_index"] = indices[link["element_id"]]
    dump(run / "mapping.json", links)
    check = read_model(path)
    if (
        check["storeys"] != shell["storeys"]
        or len(links) != len(items)
        or len(check["elements"]) != len(items)
    ):
        raise ValueError("楼层或对象数量不一致")
    mapped = {m["global_id"]: m for m in links}
    for row in check["elements"]:
        m = mapped[row["global_id"]]
        prov = m["provenance"]
        if any(row[k] != m[k] for k in ("element_id", "storey_id", "ifc_class", "step_id")) or any(
            row["source"].get(k) != prov[j]
            for k, j in (
                ("SourceFile", "file"),
                ("SourceType", "source_type"),
                ("SourceView", "view_id"),
                ("SourceHandles", "handle"),
            )
        ):
            raise ValueError("对象与映射不符 " + m["element_id"])
    dump(run / "structure.json", check)
    if not check["ok"]:
        raise ValueError(f"实体或楼层关联失败，见 {run / 'structure.json'}")
    return dict(model=check, mapping=links, p08=str(folder.resolve()))


def process(folder=None, root=Path("artifacts")):
    demo = folder is None
    if demo:
        folder, _ = p08.process(None, root / "p08")
    run = root.resolve() / "p09" / ("demo" if demo else "input") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if run.is_relative_to(folder.resolve()):
        raise ValueError("禁止写入 P08 批次")
    data = output(run, folder)
    if demo:
        # 第二个样本仍完整经过 P08，不能将 3000 当成构件局部高度。
        doc = load(folder / "input.json")
        doc["elements"] = doc["elements"][:1]
        doc["storeys"][1]["elevation_mm"] = 3000
        doc["elements"][0].update(storey_id="F2", z_bottom_mm=3000, z_top_mm=6900)
        source = run / "elevated_input.json"
        dump(source, doc)
        second, _ = p08.process(source, root / "p08")
        data["elevated"] = output(run / "elevated", second)["model"]
        data["slope"] = slope_demo(run)
        data["missing"] = missing_demo(run / "model.ifc", run)
    summary = dict(
        version=VERSION,
        run_id=run.name,
        demo=demo,
        p08=data["p08"],
        sha256=data["model"]["sha256"],
        count=len(data["mapping"]),
        mapping_sha256=digest(run / "mapping.json"),
    )
    dump(run / "report.json", summary)
    page = Path(__file__).with_name("model.html").read_text("utf8")
    (run / "index.html").write_text(
        page.replace(
            "/*DATA*/", embedded(dict(stage=9, p08url=(folder.resolve() / "index.html").as_uri(), **data))
        ),
        "utf8",
    )
    return run


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--p08", type=Path, help="P08 批次目录，省略则运行模拟")
    cli.add_argument("--root", type=Path, default=Path("artifacts"))
    cli.add_argument("--open", action="store_true")
    args = cli.parse_args()
    try:
        run = process(args.p08, args.root)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, IndexError, AttributeError) as exc:
        print("P09 失败", exc, file=sys.stderr)
        return 2
    print("P09", run / "index.html")
    if args.open:
        webbrowser.open((run / "index.html").as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
