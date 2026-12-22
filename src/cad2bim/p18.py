"""P18 楼梯、平台与栏杆。只按建筑平面、剖面和栏杆详图取值。"""

import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import sys
import webbrowser

from cad2bim.geo.column_sections import one, require
from cad2bim.geo.stairs import (
    build,
    demos,
    level_values,
    storey_flights,
    view_rows,
)
from cad2bim.p02 import dump, embedded, load


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def storey_view(frames, storey_id):
    candidates = [
        row for row in frames["pairs"] if row["storey_id"] == storey_id
    ]
    require(candidates, "楼层配对缺失 " + storey_id)
    pair = sorted(candidates, key=lambda row: row["pair_id"])[0]
    view = frames["views"][pair["architecture"]]
    return pair, view


def process(p17, root=Path("artifacts")):
    p17 = p17.resolve()
    p17_report = load(p17 / "report.json")
    require(p17_report.get("version") == "P17.1" and p17_report.get("ok"), "需要 P17.1 批次")
    require(p17_report.get("run_id") == p17.name, "P17 批次目录不符")
    require(
        p17_report.get("bands") == 4 and p17_report.get("panels") == 18,
        "P17 幕墙带数量不符",
    )
    p16 = Path(p17_report["p16"]).resolve()
    p16_report = load(p16 / "report.json")
    require(p16_report.get("ok"), "P16 未放行")
    p07 = Path(p17_report["p07"])
    frames = load(p07.parent / "001/frames.json")
    heights = load(p07.parent / "001/elevations.json")
    flat = load(Path(p17_report["p04"]) / "architecture/flat_geometry.json")
    views = load(Path(p17_report["p05"]) / "architecture/views.json")
    floors = heights["floors"]
    zones = {row["storey_id"]: row["arch_finish_z_mm"] for row in floors}
    require(zones.get("F1") == 0 and zones.get("F2") == 3900 and zones.get("F3") == 7200, "楼层标高不符")
    storeys = {}
    ready = {}
    for storey_id in ("F1", "F2", "F3"):
        pair, view = storey_view(frames, storey_id)
        require(pair.get("xy_status") == "通过", "楼层定位未通过 " + storey_id)
        rows = view_rows(flat, view["bbox_mm"], pair["arch_to_global"])
        storeys[storey_id] = dict(
            storey_flights(rows),
            sheet=view["sheet_number"],
            title=view["title"],
            ready_3d=bool(pair.get("ready_3d")),
        )
        ready[storey_id] = bool(pair.get("ready_3d"))
    section_view = one((row for row in views["views"] if "剖面" in row["title"]), "剖面图")
    section = level_values(flat, section_view["bbox_mm"])
    require(
        any(abs(item["value_mm"] - 2340) <= 1 for item in section)
        and any(abs(item["value_mm"] - 5786) <= 1 for item in section),
        "剖面半平台标高缺失",
    )
    f2_pair, f2_view = storey_view(frames, "F2")
    f2_rows = view_rows(flat, f2_view["bbox_mm"], f2_pair["arch_to_global"])
    stairs, rails, summary, terrace = build(storeys, section, floors, f2_rows)
    require(summary["stairs"] == 2 and summary["flights"] == 4, "楼梯数量不符")
    require(summary["landings"] == 2, "平台数量不符")
    require(len(terrace) == 2, "露台栏杆数量不符")
    summary.update(
        version="P18.1",
        unit="mm",
        case_key=p17_report["case_key"],
        storey_id=p17_report["storey_id"],
        storey_base_z_mm=zones["F2"],
        storeys=[
            dict(
                storey_id=storey_id,
                sheet=storeys[storey_id]["sheet"],
                title=storeys[storey_id]["title"],
                z_mm=zones[storey_id],
                ready_3d=storeys[storey_id]["ready_3d"],
            )
            for storey_id in ("F1", "F2", "F3")
        ],
        section_sheet=section_view["sheet_number"],
        landing_levels=[
            dict(stair=stair["stair_id"], z_mm=stair["landing_level_mm"], evidence=stair["landing_evidence"])
            for stair in stairs
        ],
        walls_added_mm=0,
        filled_mm=0,
        ifc_generated=False,
        reference_read=False,
        ok=True,
    )
    summary["warnings"] = [
        "一层平面 P07 ready_3d 未放行，只按已通过的同层二维定位取楼梯",
        "东侧 3–4 道转向踏步并入下跑，半平台取剖面建筑标高",
        "平台板厚按 120 mm 暂定，楼梯扶手按 H+900、露台栏杆按 +1200 取值",
    ]
    run = (
        root.resolve()
        / "p18"
        / p17_report["case_key"].split(":")[0]
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    require(
        run.resolve() == run
        and not any(
            run.is_relative_to(path)
            for path in (p17, p16, Path("data").resolve(), Path("src").resolve())
        ),
        "输出与输入冲突",
    )
    run.mkdir(parents=True)
    meta = dict(
        version="P18.1",
        unit="mm",
        case_key=p17_report["case_key"],
        storey_id=p17_report["storey_id"],
        run_id=run.name,
        p17=str(p17),
        p17_run_id=p17_report["run_id"],
        p16=str(p16),
        p16_run_id=p16_report["run_id"],
        p04=str(Path(p17_report["p04"])),
        p05=str(Path(p17_report["p05"])),
        p07=str(p07),
        section_view=section_view["view_id"],
        hashes=dict(
            p17_report=sha256(p17 / "report.json"),
            p17_walls=sha256(p17 / "curtain_walls.json"),
            p16_drawing=sha256(p16 / "drawing.json"),
            p04_flat=sha256(Path(p17_report["p04"]) / "architecture/flat_geometry.json"),
            p07_frames=sha256(p07.parent / "001/frames.json"),
        ),
        note="楼梯只按 A-03/A-04/A-05 的 0A-E-STRS 踏面与 A-09 剖面半平台取值；栏杆按 0A-E-STRS-RAIL 与建筑说明第 12 条。",
    )
    report = dict(meta, **summary)
    dump(run / "stairs.json", dict(meta, stairs=stairs))
    dump(run / "railings.json", dict(meta, rails=rails))
    dump(
        run / "drawing.json",
        dict(
            meta,
            walls=load(p16 / "drawing.json")["walls"],
            stairs=[
                dict(
                    stair_id=stair["stair_id"],
                    flights=[
                        dict(
                            flight_id=flight["flight_id"],
                            x0_mm=min(flight["start_mm"][0], flight["end_mm"][0]),
                            x1_mm=max(flight["start_mm"][0], flight["end_mm"][0]),
                            y0_mm=flight["y0_mm"],
                            y1_mm=flight["y1_mm"],
                            z_start_mm=flight["z_start_mm"],
                            z_end_mm=flight["z_end_mm"],
                        )
                        for flight in stair["flights"]
                    ],
                    landing=dict(
                        x0_mm=stair["landing"]["x0_mm"],
                        x1_mm=stair["landing"]["x1_mm"],
                        y0_mm=stair["landing"]["y0_mm"],
                        y1_mm=stair["landing"]["y1_mm"],
                        z_top_mm=stair["landing"]["z_top_mm"],
                    ),
                )
                for stair in stairs
            ],
            rails=[
                dict(rail_id=rail["rail_id"], kind=rail["kind"], path=rail["path"], z_top_mm=rail["z_top_mm"])
                for rail in rails
            ],
            levels=summary["storeys"],
        ),
    )
    demo = demos()
    dump(run / "demo.json", demo)
    dump(run / "report.json", report)
    web = dict(
        report=report,
        stairs=stairs,
        rails=rails,
        walls=load(p16 / "drawing.json")["walls"],
        demo=demo,
    )
    template = Path(__file__).with_suffix(".html").read_text("utf8")
    (run / "index.html").write_text(template.replace("/*DATA*/", embedded(web)), "utf8")
    return run, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p17", type=Path)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    try:
        folder = args.p17 or max(
            (
                path.parent
                for path in Path("artifacts/p17").glob("*/*/report.json")
                if load(path).get("ok")
            ),
            key=lambda path: path.name,
        )
        run, status = process(folder, args.root)
    except (ValueError, TypeError, KeyError, IndexError, RuntimeError, OSError) as exc:
        print("P18 暂缓", exc, file=sys.stderr)
        return 2
    print(
        "P18",
        status["case_key"],
        "楼梯",
        status["stairs"],
        "梯段",
        status["flights"],
        "平台",
        status["landings"],
        "栏杆",
        status["stair_rails"] + status["terrace_rails"],
        "踢面",
        status["risers"],
        run / "index.html",
    )
    if args.open:
        webbrowser.open((run / "index.html").resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
