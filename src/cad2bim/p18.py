"""P18 楼梯、平台与栏杆。只按建筑平面、剖面和栏杆详图取值。"""

import argparse
from datetime import datetime
from pathlib import Path
import sys
import webbrowser

from cad2bim.common import sha256_file as sha256
from cad2bim.geo.column_sections import one, require
from cad2bim.geo.stairs import (
    RAIL_LAYER,
    STAIR_LAYER,
    build,
    demos,
    level_values,
    storey_flights,
    terrace_rails,
    view_rows,
)
from cad2bim.geo.storey_helpers import case_id_from_key, ordered_arch_storeys
from cad2bim.p02 import dump, embedded, load


def storey_view(frames, storey_id):
    candidates = [
        row for row in frames["pairs"] if row["storey_id"] == storey_id
    ]
    require(candidates, "楼层配对缺失 " + storey_id)
    pair = sorted(candidates, key=lambda row: row["pair_id"])[0]
    view = frames["views"][pair["architecture"]]
    return pair, view


def process(
    p17,
    root=Path("artifacts"),
    *,
    expected_bands=None,
    expected_panels=None,
    expected_levels_mm=None,
    allow_partial=False,
):
    p17 = p17.resolve()
    p17_report = load(p17 / "report.json")
    require(p17_report.get("version") == "P17.1" and p17_report.get("ok"), "需要 P17.1 批次")
    require(p17_report.get("run_id") == p17.name, "P17 批次目录不符")
    if expected_bands is not None:
        require(p17_report.get("bands") == expected_bands, "P17 幕墙带数量不符")
    if expected_panels is not None:
        require(p17_report.get("panels") == expected_panels, "P17 幕墙分格数量不符")
    p16 = Path(p17_report["p16"]).resolve()
    p16_report = load(p16 / "report.json")
    require(p16_report.get("ok"), "P16 未放行")
    cid = case_id_from_key(p17_report["case_key"])
    p07 = Path(p17_report["p07"])
    frames_path = p07.parent / cid / "frames.json"
    elevations_path = p07.parent / cid / "elevations.json"
    frames = load(frames_path)
    heights = load(elevations_path)
    flat = load(Path(p17_report["p04"]) / "architecture/flat_geometry.json")
    views = load(Path(p17_report["p05"]) / "architecture/views.json")
    floors = heights["floors"]
    zones = {row["storey_id"]: row["arch_finish_z_mm"] for row in floors}
    if expected_levels_mm:
        for sid, expected_z in expected_levels_mm.items():
            require(zones.get(sid) == expected_z, f"楼层标高不符: {sid}")
    paired_storeys = {row["storey_id"] for row in frames["pairs"]}
    active_storeys = [
        sid
        for sid in ordered_arch_storeys(floors)
        if sid in paired_storeys and sid not in ("ATTIC", "RF", "BASE")
    ]
    require(len(active_storeys) >= 2, "具备定位与标高的楼层不足 2 层，无法生成楼梯")
    storeys = {}
    ready = {}
    skipped_storeys = []
    for storey_id in active_storeys:
        pair, view = storey_view(frames, storey_id)
        if pair.get("xy_status") != "通过":
            if allow_partial:
                skipped_storeys.append((storey_id, "xy_not_passed"))
                continue
            require(False, "楼层定位未通过 " + storey_id)
        rows = view_rows(flat, view["bbox_mm"], pair["arch_to_global"])
        try:
            fl = storey_flights(rows)
        except ValueError as exc:
            if allow_partial:
                skipped_storeys.append((storey_id, str(exc)))
                continue
            raise
        storeys[storey_id] = dict(
            fl,
            sheet=view["sheet_number"],
            title=view["title"],
            ready_3d=bool(pair.get("ready_3d")),
        )
        ready[storey_id] = bool(pair.get("ready_3d"))
    active_storeys = [sid for sid in active_storeys if sid in storeys]
    require(len(active_storeys) >= 2, "具备楼梯踏面与定位的楼层不足 2 层，无法生成楼梯")
    section_candidates = [row for row in views["views"] if "剖面" in row["title"] and not row.get("exclusion")]
    if allow_partial and section_candidates:
        section_view = section_candidates[0]
    else:
        section_view = one(section_candidates, "剖面图")
    section = level_values(flat, section_view["bbox_mm"])
    require(section, "剖面图未读取到标高候选")
    terrace_sid = p17_report["storey_id"]
    require(terrace_sid in zones and terrace_sid in paired_storeys, f"缺少当前楼层定位或标高: {terrace_sid}")
    t_pair, t_view = storey_view(frames, terrace_sid)
    t_rows = view_rows(flat, t_view["bbox_mm"], t_pair["arch_to_global"])
    stairs, rails, summary, terrace = build(
        storeys,
        section,
        [row for row in floors if row["storey_id"] in active_storeys],
        t_rows,
        terrace_storey=terrace_sid,
    )
    # 逐层扫描其他活跃楼层的露台/阳台栏杆（min_points=3 排除首层建筑外轮廓直线）
    extra_terrace = []
    for sid in active_storeys:
        if sid == terrace_sid:
            continue
        s_pair, s_view = storey_view(frames, sid)
        s_rows = view_rows(flat, s_view["bbox_mm"], s_pair["arch_to_global"])
        found_tr = terrace_rails(
            s_rows,
            zones[sid],
            storey_id=sid,
            id_prefix=f"TR-{sid}-",
            min_points=3,
        )
        extra_terrace.extend(found_tr)
    if extra_terrace:
        rails.extend(extra_terrace)
        terrace.extend(extra_terrace)
        summary["terrace_rails"] = sum(1 for rail in rails if rail["kind"] == "terrace_guard")
        summary["rail_length_mm"] = round(sum(rail["length_mm"] for rail in rails), 3)
        summary["rail_ids"] = [rail["rail_id"] for rail in rails]
    if not allow_partial:
        require(summary["stairs"] == len(active_storeys) - 1, "楼梯数量与楼层间隔不符")
        require(summary["flights"] == summary["stairs"] * 2, "梯段数量与楼梯数不符")
        require(summary["landings"] == summary["stairs"], "平台数量与楼梯数不符")
    unready = [sid for sid in active_storeys if not storeys[sid]["ready_3d"]]
    warnings = [
        "东侧转向踏步并入下跑，半平台取剖面建筑标高",
        "平台板厚按 120 mm 暂定，楼梯扶手按 H+900、露台栏杆按 +1200 取值",
    ]
    if unready:
        warnings.insert(0, f"{'/'.join(unready)} 平面 P07 ready_3d 未放行，只按已通过的同层二维定位取楼梯")
    summary.update(
        version="P18.1",
        unit="mm",
        case_key=p17_report["case_key"],
        storey_id=terrace_sid,
        storey_base_z_mm=zones[terrace_sid],
        storeys=[
            dict(
                storey_id=storey_id,
                sheet=storeys[storey_id]["sheet"],
                title=storeys[storey_id]["title"],
                z_mm=zones[storey_id],
                ready_3d=storeys[storey_id]["ready_3d"],
            )
            for storey_id in active_storeys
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
    summary["warnings"] = warnings
    plan_sheets = "/".join(storeys[sid]["sheet"] for sid in active_storeys)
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
            p07_frames=sha256(frames_path),
        ),
        note=(
            f"楼梯按 {plan_sheets} 的 {STAIR_LAYER} 踏面与 {section_view['sheet_number']} 剖面半平台取值；"
            f"栏杆按 {RAIL_LAYER} 与建筑说明取值。"
        ),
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
