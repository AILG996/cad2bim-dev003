"""P17 幕墙分区与去重。只消费 P16 门窗与开洞，按建筑立面分格回到平面墙线。"""

import argparse
from datetime import datetime
from pathlib import Path
import sys
import webbrowser

from cad2bim.common import sha256_file as sha256
from cad2bim.geo.column_sections import one, require
from cad2bim.geo.curtains import (
    build,
    calibrate,
    demos,
    derive_facade_bounds,
    halves,
    one_floor,
    plan_axes,
    storey_height,
    storey_window,
)
from cad2bim.geo.framing_sources import DrawingSet
from cad2bim.p02 import dump, embedded, load


def side_view(opening, facade, *, allow_stepped_facade=False, facade_bounds=None):
    b = facade_bounds or derive_facade_bounds([])
    start, end = opening["start_mm"][:2], opening["end_mm"][:2]
    if facade["vertical"]:
        if abs(start[0] - end[0]) > 1:
            return False
        if facade["side"] == "西":
            return start[0] <= b["west"]
        return start[0] >= b["east"]
    if abs(start[1] - end[1]) > 1:
        return False
    if facade["side"] == "南":
        if allow_stepped_facade:
            return start[1] < b["north"] - 2000.0
        return start[1] <= b["south"]
    return start[1] >= b["north"]


def process(
    p16,
    root=Path("artifacts"),
    *,
    allow_empty=False,
    allow_xy_only=False,
    allow_stepped_facade=False,
):
    p16 = p16.resolve()
    p16_report = load(p16 / "report.json")
    openings = load(p16 / "openings.json")["openings"]
    drawing = load(p16 / "drawing.json")
    require(
        p16_report.get("version") == "P16.1" and p16_report.get("ok"),
        "需要 P16.1 批次",
    )
    require(p16_report.get("run_id") == p16.name, "P16 批次目录不符")
    doors = p16_report.get("doors", 0)
    windows = p16_report.get("windows", 0)
    plain_openings = p16_report.get("openings", 0)
    unresolved = p16_report.get("unresolved", 0)
    require(
        len(openings) == p16_report.get("eligible")
        and doors + windows + plain_openings + unresolved == len(openings),
        "P16 门窗与候选数量不符",
    )
    require(
        p16_report.get("voids") == sum(row.get("void_profile_mm") is not None for row in openings),
        "P16 开洞体数量与清单不符",
    )
    storey_id = p16_report["storey_id"]
    p14 = Path(p16_report["p14"]).resolve()
    p14_report = load(p14 / "report.json")
    require(p14_report.get("ok"), "P14 未放行")
    p11 = load(Path(p16_report["p11"]) / "report.json")
    ds = DrawingSet(
        Path(p11["p07_report"]),
        p16_report["case_key"].split(":")[1],
        storey_id,
        allow_xy_only=allow_xy_only,
    )
    pair = one(
        (row for row in ds.fr["pairs"] if row["pair_id"] == p16_report["frame"]["pair"]),
        "建筑平面",
    )
    plans = load(ds.roots["p05"] / "architecture/views.json")
    grids = load(ds.roots["p06"] / "architecture/grids.json")
    flat = load(ds.roots["p04"] / "architecture/flat_geometry.json")
    target = one((row for row in grids["views"] if row["view_id"] == pair["architecture"]), "平面轴网")
    axes = plan_axes(target["intersections"], p16_report["origin_mm"])
    heights = storey_height(ds.lv["floors"])
    base, actual_height = storey_window(ds.lv["floors"], storey_id)
    stepped = allow_stepped_facade
    views = [row for row in plans["views"] if "立面" in row["title"] and not row.get("exclusion")]
    if not allow_empty:
        require(views, "建筑立面图框缺失")
    facade_bounds = derive_facade_bounds(drawing["gaps"])
    elevations = []
    for view in views:
        try:
            view_groups = halves(flat, view["bbox_mm"], allow_single=True)
        except ValueError:
            if allow_empty:
                continue
            raise
        for number, half in enumerate(view_groups):
            try:
                cal = calibrate(flat, view["bbox_mm"], half, axes, heights)
            except ValueError:
                if allow_empty:
                    continue
                raise
            elevations.append(
                dict(
                    sheet=view["sheet_number"],
                    half=number,
                    rows=flat,
                    cal=cal,
                )
            )
    bands, dedupe, summary, facades = build(
        elevations,
        drawing["gaps"],
        openings,
        ds.lv["floors"],
        storey_id=storey_id,
        allow_stepped_facade=stepped,
        allow_empty=allow_empty,
    )
    decisions = {row["opening_id"]: row for row in dedupe}
    for facade in facades:
        facade["openings"] = [
            dict(
                opening_id=row["opening_id"],
                decision=decisions[row["opening_id"]]["decision"],
                u0_mm=row["start_mm"][1] if facade["vertical"] else row["start_mm"][0],
                u1_mm=row["end_mm"][1] if facade["vertical"] else row["end_mm"][0],
                z0_mm=row["z_bottom_mm"],
                z1_mm=row["z_top_mm"],
                category=row["category"],
            )
            for row in openings
            if row.get("z_bottom_mm") is not None
            and side_view(row, facade, allow_stepped_facade=stepped, facade_bounds=facade_bounds)
        ]
    summary.update(
        version="P17.1",
        unit="mm",
        case_key=p16_report["case_key"],
        storey_id=p16_report["storey_id"],
        storey_base_z_mm=base,
        storey_height_mm=actual_height,
        datum_calibration_height_mm=heights,
        elevations=len(elevations),
        walls_added_mm=0,
        filled_mm=0,
        reference_read=False,
        ok=True,
    )
    run = (
        root.resolve()
        / "p17"
        / p16_report["case_key"].split(":")[0]
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    require(
        run.resolve() == run
        and not any(
            run.is_relative_to(path)
            for path in (p16, p14, Path("data").resolve(), Path("src").resolve())
        ),
        "输出与输入冲突",
    )
    run.mkdir(parents=True)
    meta = dict(
        version="P17.1",
        unit="mm",
        case_key=p16_report["case_key"],
        storey_id=p16_report["storey_id"],
        run_id=run.name,
        p16=str(p16),
        p16_run_id=p16_report["run_id"],
        p14=str(p14),
        p14_run_id=p14_report["run_id"],
        p11=str(Path(p16_report["p11"])),
        p07=str(Path(p11["p07_report"])),
        p04=str(ds.roots["p04"]),
        p05=str(ds.roots["p05"]),
        p06=str(ds.roots["p06"]),
        frame=p16_report["frame"],
        origin_mm=p16_report["origin_mm"],
        storey_base_z_mm=base,
        hashes=dict(
            p16_openings=sha256(p16 / "openings.json"),
            p16_drawing=sha256(p16 / "drawing.json"),
            p04_flat=sha256(ds.roots["p04"] / "architecture/flat_geometry.json"),
            p05_views=sha256(ds.roots["p05"] / "architecture/views.json"),
            p06_grids=sha256(ds.roots["p06"] / "architecture/grids.json"),
        ),
        note="幕墙只按建筑立面通高玻璃单元与平面缺口同侧配对；未决洞口不参与。",
    )
    report = dict(meta, **{key: value for key, value in summary.items() if key != "version"})
    compact = [
        dict(
            band_id=band["band_id"],
            facade=band["facade"],
            plane_mm=band["plane_mm"],
            u0_mm=band["u0_mm"],
            u1_mm=band["u1_mm"],
            z0_mm=band["z0_mm"],
            z1_mm=band["z1_mm"],
            length_mm=band["length_mm"],
            height_mm=band["height_mm"],
            area_m2=band["area_m2"],
            glass_area_m2=band["glass_area_m2"],
            panel_count=band["panel_count"],
            gap_ids=band["gap_ids"],
            warnings=band["warnings"],
        )
        for band in bands
    ]
    report["band_rows"] = compact
    dump(
        run / "curtain_walls.json",
        dict(meta, facades=facades, bands=bands),
    )
    dump(run / "dedupe.json", dict(meta, rows=dedupe))
    dump(
        run / "drawing.json",
        dict(
            meta,
            walls=drawing["walls"],
            gaps=[
                dict(
                    id=row.get("id"),
                    type=row["type"],
                    length_mm=row["length_mm"],
                    thickness_mm=row["thickness_mm"],
                    start=row["start"],
                    end=row["end"],
                    line=row["line"],
                )
                for row in drawing["gaps"]
            ],
            openings=[
                dict(
                    opening_id=row["opening_id"],
                    gap_id=row["gap_id"],
                    category=row["category"],
                    code=row.get("code"),
                    decision=decisions[row["opening_id"]]["decision"],
                    band_id=decisions[row["opening_id"]]["band_id"],
                    start=row["start_mm"],
                    end=row["end_mm"],
                    z0_mm=row["z_bottom_mm"],
                    z1_mm=row["z_top_mm"],
                )
                for row in openings
            ],
            bands=[
                dict(
                    band_id=band["band_id"],
                    facade=band["facade"],
                    vertical=band["vertical"],
                    plane_mm=band["plane_mm"],
                    thickness_mm=band["thickness_mm"],
                    u0_mm=band["u0_mm"],
                    u1_mm=band["u1_mm"],
                    z0_mm=band["z0_mm"],
                    z1_mm=band["z1_mm"],
                )
                for band in bands
            ],
            facades=facades,
        ),
    )
    demo = demos()
    dump(run / "demo.json", demo)
    dump(run / "report.json", report)
    web = dict(
        report=report,
        bands=bands,
        dedupe=dedupe,
        openings=openings,
        walls=drawing["walls"],
        gaps=drawing["gaps"],
        facades=facades,
        demo=demo,
    )
    template = Path(__file__).with_suffix(".html").read_text("utf8")
    (run / "index.html").write_text(template.replace("/*DATA*/", embedded(web)), "utf8")
    return run, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p16", type=Path)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    try:
        folder = args.p16 or max(
            (
                path.parent
                for path in Path("artifacts/p16").glob("*/*/report.json")
                if load(path).get("ok")
            ),
            key=lambda path: path.name,
        )
        run, status = process(folder, args.root)
    except (ValueError, TypeError, KeyError, IndexError, RuntimeError, OSError) as exc:
        print("P17 暂缓", exc, file=sys.stderr)
        return 2
    print(
        "P17",
        status["case_key"],
        "幕墙带",
        status["bands"],
        "分格",
        status["panels"],
        "并入窗",
        len(status["absorbed_windows"]),
        "普通窗",
        len(status["ordinary_windows"]),
        "未决",
        len(status["unresolved"]),
        run / "index.html",
    )
    if args.open:
        webbrowser.open((run / "index.html").as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
