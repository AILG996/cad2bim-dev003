"""P11 真实偏心柱：从 P04–P07 已核准成果中识别真实柱，独立复量后走 P08→P09→P10 闭环。

本模块只读取 P04–P07 的既有产物，不修改上游批次，不读取 reference.ifc；
P11 的第二条测量路径（column_audit）直接回原始 structure.dxf 句柄复量，
不依赖 P07 矩阵或导出日志，用于和 3D 回读结果互相校验。
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import time
import webbrowser

import ezdxf

from cad2bim import p08, p09, p10
from cad2bim.geo.column_audit import check_readback, survey
from cad2bim.geo.column_sections import recognize
from cad2bim.io.spec_parser import parse_instruction
from cad2bim.p02 import dump, load

VERSION = "P11.1"
P04_LAYERS = {
    "COLU",
    "COLU_DIM",
    "柱集中标注",
    "柱表文字",
    "柱表边线",
    "柱截面轮廓",
    "柱尺寸标注",
}


def _latest_run(root: Path, case_id: str, marker: str) -> Path:
    candidates = []
    for path in sorted(root.glob("*/report.json")):
        run = path.parent
        if (run / case_id / marker).exists():
            candidates.append(run)
    if not candidates:
        raise FileNotFoundError(f"找不到 {root} 下包含 {case_id}/{marker} 的批次")
    return candidates[-1]


def resolve_inputs(case_id: str, artifacts: Path) -> dict[str, Path]:
    p04 = _latest_run(artifacts / "p04" / "sample", case_id, "structure/flat_geometry.json")
    p05 = _latest_run(artifacts / "p05" / "sample", case_id, "structure/views.json")
    p06 = _latest_run(artifacts / "p06" / "sample", case_id, "structure/grids.json")
    p07 = _latest_run(artifacts / "p07" / "sample", case_id, "frames.json")
    return {"p04": p04, "p05": p05, "p06": p06, "p07": p07}


def _verify_chain(inputs: dict[str, Path], case_id: str) -> None:
    p05 = load(inputs["p05"] / case_id / "structure/views.json")
    p06 = load(inputs["p06"] / case_id / "structure/grids.json")
    p07 = load(inputs["p07"] / case_id / "frames.json")
    if p05["p04_run"] != inputs["p04"].name:
        raise ValueError("P05 与 P04 批次不一致")
    if p06["p05_run"] != inputs["p05"].name or p06["p04_run"] != inputs["p04"].name:
        raise ValueError("P06 与 P04/P05 批次不一致")
    if (
        p07["p06_run"] != inputs["p06"].name
        or p07["p05_run"] != inputs["p05"].name
        or p07["p04_run"] != inputs["p04"].name
    ):
        raise ValueError("P07 与 P04/P05/P06 批次不一致")


def _view_rows(rows: list[dict], bbox: list[float], margin_mm: float = 1000.0) -> list[dict]:
    x0, y0, x1, y1 = [float(v) for v in bbox[:4]]
    return [
        r
        for r in rows
        if r["layer"] in P04_LAYERS
        and x0 - margin_mm <= r["bbox_mm"][0] <= x1 + margin_mm
        and y0 - margin_mm <= r["bbox_mm"][1] <= y1 + margin_mm
    ]


def _candidate_views(inputs: dict[str, Path], case_id: str) -> list[dict]:
    grids = load(inputs["p06"] / case_id / "structure/grids.json")
    views = {v["view_id"]: v for v in load(inputs["p05"] / case_id / "structure/views.json")["views"]}
    frames = load(inputs["p07"] / case_id / "frames.json")
    pairs = {(p["structure"], p["storey_id"]): p for p in frames["pairs"]}
    out = []
    for grid in grids["views"]:
        if "墙柱" not in grid.get("title", "") or grid.get("hold_reason"):
            continue
        view = views.get(grid["view_id"])
        pair = pairs.get((grid["view_id"], grid["storey_ids"][0]))
        if not view or not pair:
            continue
        if not (pair.get("ready_3d") and pair.get("xy_status") == "通过"):
            continue
        out.append({"grid": grid, "view": view, "pair": pair})
    return out


def _select_view(
    candidates: list[dict],
    rows: list[dict],
    levels: dict,
    origin_labels: list[str],
) -> tuple[dict, list[dict], list[dict]]:
    attempts = []
    for item in candidates:
        bounded = _view_rows(rows, item["grid"]["bbox_mm"])
        try:
            found, held = recognize(bounded, item["grid"], item["view"], item["pair"], levels, origin_labels)
        except ValueError as exc:
            attempts.append({"view_id": item["grid"]["view_id"], "title": item["grid"]["title"], "error": str(exc)})
            continue
        attempts.append(
            {
                "view_id": item["grid"]["view_id"],
                "title": item["grid"]["title"],
                "found": len(found),
                "held": len(held),
            }
        )
        if found:
            item = dict(item)
            item["found"] = found
            item["held"] = held
            item["attempts"] = attempts
            return item, found, held
    raise ValueError(f"没有可用的真实偏心柱：{attempts}")


def process(
    case_dir: str | Path,
    artifacts: str | Path = "artifacts",
    out_root: str | Path | None = None,
    case_id: str | None = None,
    keep_all: bool = False,
) -> tuple[Path, dict]:
    started = time.perf_counter()
    case_path = Path(case_dir).resolve()
    artifacts_path = Path(artifacts).resolve()
    case_id = case_id or case_path.name
    inputs = resolve_inputs(case_id, artifacts_path)
    _verify_chain(inputs, case_id)

    rows = load(inputs["p04"] / case_id / "structure/flat_geometry.json")
    levels = load(inputs["p07"] / case_id / "elevations.json")
    spec = parse_instruction(case_path / "instruction.md")
    origin_labels = list(spec["origin_axes"])

    candidates = _candidate_views(inputs, case_id)
    if not candidates:
        raise ValueError("P06/P07 中没有已核准的墙柱结构平面图")
    chosen, found, held = _select_view(candidates, rows, levels, origin_labels)
    found = sorted(
        found,
        key=lambda e: (-((e["offset_mm"][0] ** 2 + e["offset_mm"][1] ** 2) ** 0.5), e["element_id"]),
    )
    selected = found[0]
    selected_ids = [e["element_id"] for e in found] if keep_all else [selected["element_id"]]
    elements = found if keep_all else [selected]

    doc_struct = ezdxf.readfile(str(case_path / "input/structure.dxf"))
    audit = survey(doc_struct, selected)
    expected = {
        "unit": "mm",
        "basis": "P11 独立复量：原始 structure.dxf 句柄 + 柱表/尺寸标注/结构层高表互证",
        "elements": [
            {k: audit[k] for k in ("element_id", "ifc_class", "storey_id", "min_mm", "max_mm", "volume_m3")}
        ],
    }

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    root = Path(out_root).resolve() if out_root else artifacts_path / "p11" / "sample"
    run = root / stamp
    run.mkdir(parents=True, exist_ok=False)
    dump(run / "selected_column.json", selected)
    dump(run / "found_columns.json", found)
    dump(run / "held_columns.json", held)
    dump(run / "expected.json", expected)

    storeys = [
        {"storey_id": f["storey_id"], "storey_name": f["storey_id"], "elevation_mm": f["arch_finish_z_mm"]}
        for f in levels["floors"]
        if not f["issues"] and f["arch_finish_z_mm"] is not None
    ]
    dump(
        run / "p11_records.json",
        {"case_id": case_id, "unit": "mm", "storeys": storeys, "elements": elements},
    )

    p08_run, p08_report = p08.process(
        run / "p11_records.json", run / "p08", inputs["p07"] / "report.json", case_id
    )
    p09_run = p09.process(p08_run, run / "p09")
    p10_run, p10_report = p10.process(p09_run, run / "p10", run / "expected.json", None)

    measured_doc = load(p10_run / "original.json")
    measured = next(e for e in measured_doc["elements"] if e["element_id"] == selected["element_id"])
    readback = check_readback(audit, measured)

    report = {
        "version": VERSION,
        "case_id": case_id,
        "selected_element_id": selected["element_id"],
        "selected": selected,
        "offset_mm": selected["offset_mm"],
        "size_mm": [selected["width_mm"], selected["thickness_mm"], selected["z_top_mm"] - selected["z_bottom_mm"]],
        "volume_m3": audit["volume_m3"],
        "view_id": chosen["grid"]["view_id"],
        "view_title": chosen["grid"]["title"],
        "pair_id": chosen["pair"]["pair_id"],
        "origin_axes": origin_labels,
        "found_count": len(found),
        "held_count": len(held),
        "found_columns": [
            {
                "element_id": e["element_id"],
                "offset_mm": e["offset_mm"],
                "size_mm": [e["width_mm"], e["thickness_mm"]],
                "z_mm": [e["z_bottom_mm"], e["z_top_mm"]],
            }
            for e in found
        ],
        "audit": audit,
        "readback": readback,
        "p08": {"run": str(p08_run), "accepted": p08_report["accepted"], "rejected": p08_report["rejected"]},
        "p09": {"run": str(p09_run)},
        "p10": {"run": str(p10_run), "ok": p10_report["ok"], "checks": p10_report["checks"]},
        "inputs": {k: str(v) for k, v in inputs.items()},
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "reproduce": (
            f"python -m cad2bim.p11 --case-dir {case_path} "
            f"--artifacts {artifacts_path} --out-root {root}"
        ),
    }
    dump(run / "report.json", report)
    (run / "P11_真实柱验收.md").write_text(_markdown(report), encoding="utf-8")
    return run, report


def _markdown(report: dict) -> str:
    s = report["selected"]
    lines = [
        "# P11 真实偏心柱验收",
        "",
        f"- 题号：`{report['case_id']}`",
        f"- 选中柱：`{report['selected_element_id']}`（{report['found_count']} 根候选中偏心距最大）",
        f"- 视图：`{report['view_title']}`（`{report['view_id']}`，P07 组合 `{report['pair_id']}`）",
        f"- 截面 / 高度：`{s['width_mm']} × {s['thickness_mm']} mm`，`{s['z_bottom_mm']} → {s['z_top_mm']} mm`",
        f"- 相对轴线交点偏心：`{report['offset_mm']} mm`；轴线交点：`{s['axis_point_mm']}`",
        f"- 独立复量体积：`{report['volume_m3']} m³`",
        f"- 四边距轴线：`{s['edge_distances_mm']}` mm",
        "",
        "## 闭环结果",
        "",
        f"- P08 构件检查：通过 {report['p08']['accepted']} / 退回 {report['p08']['rejected']}",
        f"- P09 IFC 导出：`{report['p09']['run']}`",
        f"- P10 回读：`ok={report['p10']['ok']}`，checks=`{report['p10']['checks']}`",
        f"- 原图复量 vs IFC 回读：最大误差 `{report['readback']['max_error_mm']} mm`（限值 0.01 mm），四边差 `{report['readback']['delta_edges_mm']}`，标高差 `{report['readback']['delta_z_mm']}`",
        "",
        "## 复现",
        "",
        "```bash",
        report["reproduce"],
        "```",
        "",
        "查看器：P08 `p08/`、P09 `p09/`、P10 `p10/` 下的 `index.html`。",
        "",
        f"耗时：{report['elapsed_seconds']} s（P11 本身；不含上游 P04–P07）。",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="P11 真实偏心柱识别 + 独立复量 + P08→P10 闭环")
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument("--case-id", default=None)
    parser.add_argument("--keep-all", action="store_true", help="把所有识别到的柱都写入 IFC（默认只写偏心距最大的 1 根）")
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args(argv)
    try:
        run, report = process(
            args.case_dir, args.artifacts, args.out_root, args.case_id, args.keep_all
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"P11 失败 {type(exc).__name__}: {exc}")
        return 2
    print(
        f"P11 ok: {report['selected_element_id']} | 偏心 {report['offset_mm']} mm | "
        f"体积 {report['volume_m3']} m³ | P10={report['p10']['ok']} | {run}"
    )
    if args.open:
        webbrowser.open((run / "P11_真实柱验收.md").as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
