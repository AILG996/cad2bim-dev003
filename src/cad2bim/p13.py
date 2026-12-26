"""P13 复核筏板与等坡屋面。仅生成独立核查批次。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
import sys
import webbrowser

import ezdxf
from shapely import Polygon, box
from shapely.ops import unary_union

from cad2bim import p08, p09, p10
from cad2bim.p02 import dump, embedded, load
from cad2bim.geo.column_sections import one, require
from cad2bim.geo.framing_audit import reference, verify_slice
from cad2bim.geo.subroof import foundation
from cad2bim.geo.subroof_sources import inputs, raft, pitched


def steps_demo():
    ctx = dict(sid="TEST", view="分阶手算", file="demo.json", sheet="试验")
    items = foundation(
        [
            (box(-1500, -1000, 1500, 1000), 400, "B1"),
            (box(-1000, -750, 1000, 750), 300, "B2"),
        ],
        -1600,
        ctx,
    )
    refs = [
        reference(
            items[0],
            [[-1500, -1000], [1500, -1000], [1500, 1000], [-1500, 1000]],
            -1200,
            400,
            2.4,
        ),
        reference(
            items[1],
            [[-1000, -750], [1000, -750], [1000, 750], [-1000, 750]],
            -900,
            300,
            0.9,
        ),
    ]
    return items, refs, ctx


def gable_demo():
    a, b, c, d, e, f = (
        (0, 0),
        (3000, 0),
        (6000, 0),
        (6000, 4000),
        (3000, 4000),
        (0, 4000),
    )
    # 双坡端部为山墙，另给两条檐线，沿 X 方向升高。
    from cad2bim.geo.subroof import mesh
    from cad2bim.geo.framing import part
    from shapely import LineString

    ctx = dict(sid="TEST", view="双坡手算", file="demo.json", sheet="试验")
    items = []
    refs = []
    for i, (ring, edge) in enumerate(
        [([a, b, e, f], [a, f]), ([b, c, d, e], [c, d])], 1
    ):
        poly = Polygon(ring)
        vs, fs = mesh(poly, LineString(edge), 3000, 0.4, 150)
        row = part(
            "GABLE-" + str(i),
            "slab",
            poly,
            4200,
            150,
            ctx,
            "E" + str(i),
            eave_mm=edge,
            slope=0.4,
        )
        row.update(
            geometry_type="triangulated_mesh",
            vertices_mm=vs,
            faces=fs,
            z_bottom_mm=2850,
            predefined_type="ROOF",
        )
        items.append(row)
        refs.append(reference(row, ring, 4200, 1350, 1.8))
    return (
        items,
        refs,
        dict(
            eave_z_mm=3000,
            slope=0.4,
            controls=[
                dict(xy_mm=[3000, 2000], z_mm=4200, id="脊", run_mm=3000, error_mm=0)
            ],
        ),
    )


def check_roof(item, ref, obj):
    """投影实测网格并逐顶点检查高低方向，防止反坡通过包围框及体积检查。"""
    vertices = obj["vertices_mm"]
    target = Polygon(ref["profile_mm"], ref.get("holes_mm", []))
    surface = unary_union(
        [
            Polygon([vertices[k][:2] for k in face])
            for face in obj["faces"]
            if Polygon([vertices[k][:2] for k in face]).area > 1e-6
        ]
    )
    delta = surface.symmetric_difference(target).area
    require(
        delta < 0.01
        and surface.geom_type == "Polygon"
        and len(surface.interiors) == len(target.interiors),
        "屋面回读投影不符",
    )
    (x, y), (u, v) = item["provenance"]["eave_mm"]
    ex, ey = u - x, v - y
    elen = (ex * ex + ey * ey) ** 0.5
    require(elen > 1e-6, "檐边长度为零")
    residual = []
    for a, b, z in vertices:
        if x == u:
            run = abs(a - x)
        elif y == v:
            run = abs(b - y)
        else:
            run = abs(ey * (a - x) - ex * (b - y)) / elen
        bottom = ref["min_mm"][2] + run * item["provenance"]["slope"]
        residual.append(min(abs(z - bottom), abs(z - bottom - item["thickness_mm"])))
    require(max(residual) < 0.01, "实测坡向或板厚错误")
    return dict(
        id=item["element_id"],
        volume_m3=obj["volume_m3"],
        delta_mm2=delta,
        holes=len(target.interiors),
        max_z_error_mm=max(residual),
        bottom_mm=obj["min_mm"][2],
        top_mm=obj["max_mm"][2],
        guid=obj["global_id"],
        step_id=obj["step_id"],
        area_mm2=surface.area,
    )


def deliver(folder, group, root, worker):
    items, refs, evidence = group
    folder.mkdir()
    sid = one({e["storey_id"] for e in items}, "独立分组")
    mesh = items[0]["geometry_type"] == "triangulated_mesh"
    base = evidence["eave_z_mm"] if mesh else items[0]["z_bottom_mm"]
    storeys = [dict(storey_id=sid, storey_name=sid, elevation_mm=base)]
    dump(folder / "parts.json", dict(unit="mm", storeys=storeys, elements=items))
    dump(folder / "evidence.json", evidence)
    expected = folder / "expected.json"
    dump(expected, dict(unit="mm", elements=refs))
    links: dict[str, str] = {}
    if mesh:
        model = folder / "model.ifc"
        mapping = p09.write_model(model, items, storeys)
        dump(folder / "mapping.json", mapping)
        result, status = worker.submit(
            p10.process, None, root, expected, model
        ).result()
    else:
        valid, stats = p08.process(folder / "parts.json", root / "p08")
        require(
            stats["accepted"] == len(items) and not stats["rejected"],
            f"P08 退回 {valid}",
        )
        export = p09.process(valid, root)
        mapping = load(export / "mapping.json")
        model = export / "model.ifc"
        links.update(p08=str(valid), p09=str(export))
        result, status = worker.submit(p10.process, export, root, expected).result()
    require(status["ok"] and status["count"] == len(items), f"P10 退回 {result}")
    actual = load(result / "original.json")["elements"]
    checks = []
    for item, ref in zip(items, refs, strict=True):
        obj = one(
            (o for o in actual if o["element_id"] == item["element_id"]), "回读编号"
        )
        entry = one(
            (m for m in mapping if m["global_id"] == obj["global_id"]), "导出编号"
        )
        require(
            entry["element_id"] == ref["element_id"]
            and entry["provenance"] == item["provenance"],
            "映射异常",
        )
        checks.append((check_roof if mesh else verify_slice)(item, ref, obj))
    dump(folder / "sections.json", checks)
    return dict(
        **links,
        ifc=str(model),
        p10=str(result),
        count=len(items),
        volume_m3=sum(c["volume_m3"] for c in checks),
        max_delta_mm2=max(c["delta_mm2"] for c in checks),
    )


def render(run, summary):
    data = {}
    for key, group in summary["groups"].items():
        folder = run / key
        links = {
            k: (Path(group[k]) / "index.html").as_uri()
            for k in ("p08", "p09", "p10")
            if k in group
        }
        data[key] = dict(
            items=load(folder / "parts.json")["elements"],
            checks=load(folder / "sections.json"),
            actual=load(Path(group["p10"]) / "original.json")["elements"],
            info=load(folder / "evidence.json"),
            links=dict(
                **links,
                IFC=Path(group["ifc"]).as_uri(),
                evidence=(folder / "evidence.json").as_uri(),
            ),
            volume=group["volume_m3"],
        )
    template = Path(__file__).with_suffix(".html").read_text("utf8")
    (run / "index.html").write_text(
        template.replace("/*DATA*/", embedded(data)), "utf8"
    )


def process(p11, root=Path("artifacts"), *, include_demos=False, allow_missing=False):
    p11 = p11.resolve()
    ds, cols = inputs(p11)
    doc = ezdxf.readfile(ds.dxf)
    batches = {}
    skipped = {}
    for key, fn in (("raft", lambda: raft(ds, cols, doc)), ("roof", lambda: pitched(ds, doc))):
        try:
            batches[key] = fn()
        except ValueError as exc:
            if not allow_missing:
                raise
            skipped[key] = str(exc)
    if include_demos:
        batches["steps"] = steps_demo()
        batches["gable"] = gable_demo()
    run = (
        root.resolve()
        / "p13"
        / ds.key.split(":")[0]
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    require(
        run.resolve() == run
        and not any(
            run.is_relative_to(p)
            for p in (p11, ds.p1, *ds.roots.values(), Path("data").resolve())
        ),
        "输出与来源冲突",
    )
    run.mkdir(parents=True)
    groups = {}
    if batches:
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:
            groups = {k: deliver(run / k, v, run, worker) for k, v in batches.items()}
    summary = dict(
        version="P13.1",
        run_id=run.name,
        case_key=ds.key,
        p11=str(p11),
        p07=load(p11 / "report.json")["p07_report"],
        unit="mm",
        hashes=ds.hashes,
        groups=groups,
        skipped_groups=skipped,
        demos_included=bool(include_demos),
        ok=True,
    )
    render(run, summary)
    dump(run / "report.json", summary)
    return run, summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--p11", type=Path)
    cli.add_argument("--root", type=Path, default=Path("artifacts"))
    cli.add_argument("--open", action="store_true")
    args = cli.parse_args()
    try:
        p11 = args.p11 or max(
            (
                p.parent
                for p in Path("artifacts/p11").glob("*/*/report.json")
                if load(p).get("ok")
            ),
            key=lambda p: p.name,
        )
        run, summary = process(p11, args.root)
    except (
        ValueError,
        RuntimeError,
        KeyError,
        IndexError,
        TypeError,
        OSError,
        ezdxf.DXFError,
    ) as exc:
        print("P13 暂缓", exc, file=sys.stderr)
        return 2
    print("P13", summary["case_key"], "筏板、坡面与手算回读通过", run / "index.html")
    if args.open:
        webbrowser.open((run / "index.html").as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
