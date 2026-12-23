"""P19 整楼合并去重。把 P16 门窗、P17 幕墙、P18 楼梯栏杆及可选 P11–P13 实图结构并入同一模型。"""

import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import sys
import webbrowser

from cad2bim.geo.column_sections import require
from cad2bim.geo.compare import collect_structure_expected
from cad2bim.geo.merge import build, demos
from cad2bim.p02 import dump, embedded, load


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_parents_and_ids(components, runs):
    ids = [item["component_id"] for item in components]
    require(len(ids) == len(set(ids)), "合并模型存在重复构件编号")
    allowed = set(ids) | {run["run_id"] for run in runs}
    for item in components:
        parent = item.get("parent_id")
        require(parent is None or parent in allowed, "父级不存在 " + str(parent))


def _storey_elevation(storey_id, levels, components):
    if storey_id in levels:
        return levels[storey_id]
    zs = [item["z1_mm"] for item in components if item.get("storey_id") == storey_id and item.get("z1_mm") is not None]
    z0s = [item["z0_mm"] for item in components if item.get("storey_id") == storey_id and item.get("z0_mm") is not None]
    if storey_id == "BASE" and zs:
        return max(zs)
    if storey_id == "RF" and z0s:
        return round(min(z0s) + 140.0, 3)
    return min(z0s) if z0s else 0.0


def process(
    p18,
    root=Path("artifacts"),
    *,
    p11=None,
    p12=None,
    p13=None,
    structure_items=None,
):
    p18 = Path(p18).resolve()
    p18_report = load(p18 / "report.json")
    require(p18_report.get("version") == "P18.1" and p18_report.get("ok"), "需要 P18.1 批次")
    require(p18_report.get("run_id") == p18.name, "P18 批次目录不符")
    case_key = p18_report["case_key"]
    stairs = load(p18 / "stairs.json")["stairs"]
    rails = load(p18 / "railings.json")["rails"]
    require(
        len(stairs) == p18_report["stairs"]
        and len(rails) == p18_report["stair_rails"] + p18_report["terrace_rails"],
        "P18 楼梯或栏杆清单与报告不符",
    )
    p17 = Path(p18_report["p17"]).resolve()
    p17_report = load(p17 / "report.json")
    require(p17_report.get("ok") and p17_report.get("run_id") == p17.name, "P17 批次未放行或目录不符")
    require(p17_report.get("case_key") == case_key, f"异题: P17 题号 {p17_report.get('case_key')} 与 P18 {case_key} 不符")
    bands = load(p17 / "curtain_walls.json")["bands"]
    dedupe_rows = load(p17 / "dedupe.json")["rows"]
    p16 = Path(p18_report["p16"]).resolve()
    p16_report = load(p16 / "report.json")
    require(p16_report.get("ok") and p16_report.get("run_id") == p16.name, "P16 批次未放行或目录不符")
    require(p16_report.get("case_key") == case_key, f"异题: P16 题号 {p16_report.get('case_key')} 与 P18 {case_key} 不符")
    if p17_report.get("p16"):
        require(Path(p17_report["p16"]).resolve() == p16, "串批: P17 引用的 P16 与 P18 不一致")
    openings = load(p16 / "openings.json")["openings"]
    drawing = load(p16 / "drawing.json")
    require(len(bands) == p17_report["bands"] and len(dedupe_rows) == len(openings), "P17 幕墙或去重清单与上游不符")
    p15 = Path(p16_report["p15"]).resolve()
    p15_report = load(p15 / "report.json")
    require(p15_report.get("ok") and p15_report.get("run_id") == p15.name, "P15 批次未放行或目录不符")
    require(p15_report.get("case_key") == case_key, f"异题: P15 题号 {p15_report.get('case_key')} 与 P18 {case_key} 不符")
    require(len(drawing["walls"]) == p15_report["segments"] and p15_report["runs"] > 0, "P16 墙段数与 P15 报告不符")
    levels = {row["storey_id"]: row["z_mm"] for row in p18_report["storeys"]}
    require(levels and p18_report["storey_id"] in levels, "楼层标高表缺少当前楼层")

    structure_pack = None
    bound_p11 = None
    bound_p12 = None
    bound_p13 = None
    resolved_structure = structure_items
    if p12 is not None or p13 is not None or (p11 is not None and structure_items is None):
        require(p12 is not None and p13 is not None, "接入结构时须同时显式绑定 P12 和 P13 批次")
        bound_p11 = Path(p11 or p16_report["p11"]).resolve()
        bound_p12 = Path(p12).resolve()
        bound_p13 = Path(p13).resolve()
        structure_pack = collect_structure_expected(bound_p11, bound_p12, bound_p13, case_key)
        resolved_structure = structure_pack["items"]

    runs, components, decisions, summary = build(
        drawing["walls"],
        openings,
        bands,
        dedupe_rows,
        stairs,
        rails,
        levels,
        structure_items=resolved_structure,
    )
    absorbed = set(p17_report.get("absorbed_windows") or [])
    require(
        summary["wall_runs"] == p15_report["runs"] and summary["wall_segments"] == p15_report["segments"],
        "合并墙跑或墙段数量与 P15 不符",
    )
    require(
        summary["doors"] == p16_report["doors"]
        and summary["windows"] == p16_report["windows"] - len(absorbed),
        "门窗合并数量与 P16/P17 不符",
    )
    require(
        summary["curtain_walls"] == p17_report["bands"]
        and summary["curtain_panels"] == p17_report["panels"],
        "幕墙合并数量与 P17 不符",
    )
    require(
        summary["stairs"] == p18_report["stairs"]
        and summary["flights"] == p18_report["flights"]
        and summary["landings"] == p18_report["landings"]
        and summary["railings"] == p18_report["stair_rails"] + p18_report["terrace_rails"],
        "楼梯或栏杆合并数量与 P18 不符",
    )
    if structure_pack is not None:
        require(
            summary["structure_components"] == len(structure_pack["items"]),
            "合并结构构件数量与上游不符",
        )
    require(summary["duplicates"] == 0 and summary["conflicts"] == 0 and summary["structure_conflicts"] == 0, "合并存在重复或冲突")
    _validate_parents_and_ids(components, runs)

    version = "P19.2" if resolved_structure else "P19.1"
    summary.update(
        version=version,
        unit="mm",
        case_key=case_key,
        storey_id=p18_report["storey_id"],
        levels_mm=levels,
        walls_added_mm=0,
        ifc_generated=False,
        reference_read=False,
        ok=True,
    )
    if resolved_structure:
        warnings = [
            f"已并入 {summary['structure_components']} 个实图结构构件（柱 {summary['columns']}、梁 {summary['beams']}、板 {summary['slabs']}、基础 {summary['foundations']}、屋面 {summary['roofs']}）",
            "保留板洞、柱偏心、屋面三角网及 140 mm 竖厚假设；F1/F3 围护与暂缓柱待后续阶段补齐",
            "门窗洞由墙段、过梁、窗下墙围合；未决洞口不补",
        ]
        if structure_pack:
            for note in structure_pack["lineage_notes"]:
                warnings.append(note["note"])
        summary["warnings"] = warnings
    else:
        summary["warnings"] = [
            "只合并 001 二层建筑围护与一层至三层楼梯；F1/F3 暂无墙、门窗和幕墙",
            "墙高按 3900–7200 的 3300 mm 暂定，未并入梁板柱",
            "门窗洞由墙段、过梁、窗下墙围合；6 个未决洞口不补",
        ]
    run = (
        Path(root).resolve()
        / "p19"
        / case_key.split(":")[0]
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    protected = [p18, p17, p16, Path("data").resolve(), Path("src").resolve()]
    for b in (bound_p11, bound_p12, bound_p13):
        if b is not None:
            protected.append(b)
    require(
        run.resolve() == run and not any(run.is_relative_to(path) for path in protected),
        "输出与输入冲突",
    )
    run.mkdir(parents=True)
    hashes = dict(
        p18_stairs=sha256(p18 / "stairs.json"),
        p18_railings=sha256(p18 / "railings.json"),
        p17_walls=sha256(p17 / "curtain_walls.json"),
        p17_dedupe=sha256(p17 / "dedupe.json"),
        p16_openings=sha256(p16 / "openings.json"),
        p16_drawing=sha256(p16 / "drawing.json"),
    )
    meta = dict(
        version=version,
        unit="mm",
        case_key=case_key,
        storey_id=p18_report["storey_id"],
        run_id=run.name,
        p18=str(p18),
        p18_run_id=p18_report["run_id"],
        p17=str(p17),
        p17_run_id=p17_report["run_id"],
        p16=str(p16),
        p16_run_id=p16_report["run_id"],
        p15=str(p15),
        p15_run_id=p15_report["run_id"],
        hashes=hashes,
        note=(
            "整楼合并含围护、楼梯及实图结构（P11–P13），统一全局毫米坐标与绝对标高，保留洞口、偏心与屋面三角网。"
            if resolved_structure
            else "整楼合并只做父级归并与同区去重；墙洞由墙段、过梁和窗下墙围合，未生成 IFC。"
        ),
    )
    if structure_pack is not None:
        meta.update(
            p11=str(bound_p11),
            p11_run_id=bound_p11.name,
            p12=str(bound_p12),
            p12_run_id=bound_p12.name,
            p13=str(bound_p13),
            p13_run_id=bound_p13.name,
            p07=structure_pack["p07"],
            structure_sources=structure_pack["sources"],
            excluded_groups=structure_pack["excluded_groups"],
            lineage_notes=structure_pack["lineage_notes"],
        )
        for src in structure_pack["sources"]:
            hashes[f"{src['module'].lower()}_{src['group']}"] = src["sha256"]

    all_storey_ids = set(levels) | {item["storey_id"] for item in components if item.get("storey_id")}
    storey_elevs = {sid: _storey_elevation(sid, levels, components) for sid in all_storey_ids}
    ordered_storeys = [sid for sid, _ in sorted(storey_elevs.items(), key=lambda pair: (pair[1], pair[0]))]
    storeys = []
    for storey_id in ordered_storeys:
        storeys.append(
            dict(
                storey_id=storey_id,
                z_mm=storey_elevs[storey_id],
                component_ids=[
                    item["component_id"] for item in components if item.get("storey_id") == storey_id
                ],
            )
        )
    report = dict(meta, **summary)
    report["storey_counts"] = [
        dict(storey_id=row["storey_id"], z_mm=row["z_mm"], components=len(row["component_ids"]))
        for row in storeys
    ]
    model = dict(meta, storeys=storeys, wall_runs=runs, components=components, decisions=decisions)
    dump(run / "model.json", model)
    dump(run / "dedupe.json", dict(meta, decisions=decisions))
    demo = demos()
    dump(run / "demo.json", demo)
    dump(run / "report.json", report)
    web = dict(report=report, model=model, decisions=decisions, demo=demo)
    template = Path(__file__).with_suffix(".html").read_text("utf8")
    (run / "index.html").write_text(template.replace("/*DATA*/", embedded(web)), "utf8")
    return run, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p18", type=Path)
    parser.add_argument("--p11", type=Path)
    parser.add_argument("--p12", type=Path)
    parser.add_argument("--p13", type=Path)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    try:
        folder = args.p18 or max(
            (
                path.parent
                for path in Path("artifacts/p18").glob("*/*/report.json")
                if load(path).get("ok")
            ),
            key=lambda path: path.name,
        )
        run, status = process(folder, args.root, p11=args.p11, p12=args.p12, p13=args.p13)
    except (ValueError, TypeError, KeyError, IndexError, RuntimeError, OSError) as exc:
        print("P19 暂缓", exc, file=sys.stderr)
        return 2
    print(
        "P19",
        status["case_key"],
        "墙跑",
        status["wall_runs"],
        "构件",
        status["components"],
        "结构",
        status.get("structure_components", 0),
        "补洞",
        status["lintels"] + status["sills"],
        "去重",
        status["decisions"],
        run / "index.html",
    )
    if args.open:
        webbrowser.open((run / "index.html").resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
