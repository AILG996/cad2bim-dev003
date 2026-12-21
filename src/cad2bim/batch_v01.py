# -*- coding: utf-8 -*-
"""
CAD2BIM v0.1 批量跑通与可选隔离评测入口。

合规边界：
- 生成链路 `run_pipeline_v01` 仅读取输入三件套，绝不接触 `reference.ifc`；
- 仅在显式传入 `--eval` 且题目目录存在 `reference.ifc` 时，才单独调用隔离评测模块 `compare_v01`。

命令行示例：
    python -m cad2bim.batch_v01 --pack-dir d:\\开发003\\data\\sample --out-root d:\\开发003\\artifacts\\sample --eval
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from cad2bim.defaults import IGNORED_REFERENCE_FILENAME
from cad2bim.io.manifest import scan_case_dirs
from cad2bim.pipeline_v01 import run_pipeline_v01


def run_batch_v01(
    pack_dir: str | Path,
    out_root: str | Path,
    do_eval: bool = False,
    cases_filter: list[str] | None = None,
) -> dict:
    pack_path = Path(pack_dir).resolve()
    out_path = Path(out_root).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    scan = scan_case_dirs(pack_path, pack_id=pack_path.name)
    case_entries = scan["cases"]
    if cases_filter:
        wanted = set(cases_filter)
        case_entries = [c for c in case_entries if c["case_id"] in wanted]

    results: list[dict] = []
    for entry in case_entries:
        cid = entry["case_id"]
        cdir = Path(entry["case_dir"])
        odir = out_path / cid
        row: dict = {
            "case_id": cid,
            "case_key": entry["case_key"],
            "status": "failed",
        }
        try:
            summary = run_pipeline_v01(cdir, odir)
            row.update({
                "status": "ok",
                "elapsed_seconds": summary["elapsed_seconds"],
                "views_detected": summary["views_detected"],
                "storey_count": len(summary.get("storeys", [])),
                "storeys_mm": {s["storey_id"]: s["elevation_mm"] for s in summary.get("storeys", [])},
                "elevation_source": summary.get("elevation_source"),
                "alignment_summary": summary.get("alignment_summary"),
                "f1_spacing_checks": summary.get("f1_spacing_checks", []),
                "valid_element_count": summary["verify_readback"]["valid_element_count"],
                "failed_element_count": summary["verify_readback"]["failed_element_count"],
                "total_watertight_volume_m3": summary["verify_readback"]["total_watertight_volume_m3"],
                "ifc_path": summary["ifc_path"],
            })

            if do_eval:
                ref_ifc = cdir / IGNORED_REFERENCE_FILENAME
                if ref_ifc.exists():
                    from cad2bim.eval.compare_v01 import compare_v01

                    ev = compare_v01(summary["ifc_path"], ref_ifc, odir)
                    cats = ev["categories"]
                    row["eval"] = {
                        "approx_total_score_100": ev["approx_total_score_100"],
                        "wall_p": cats["wall"]["precision"],
                        "wall_r": cats["wall"]["recall"],
                        "wall_f1": cats["wall"]["f1"],
                        "slab_f1": cats["slab"]["f1"],
                        "column_f1": cats["column"]["f1"],
                        "beam_f1": cats["beam"]["f1"],
                        "door_f1": cats["door"]["f1"],
                        "window_f1": cats["window"]["f1"],
                        "stair_f1": cats["stair"]["f1"],
                        "railing_f1": cats["railing"]["f1"],
                    }
                row["category_counts"] = summary.get("category_counts", {})
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            row["traceback"] = traceback.format_exc()
        results.append(row)

    ok_rows = [r for r in results if r["status"] == "ok"]
    eval_rows = [r for r in ok_rows if "eval" in r]
    summary_doc = {
        "pack_dir": str(pack_path),
        "out_root": str(out_path),
        "total_cases": len(results),
        "ok_cases": len(ok_rows),
        "failed_cases": len(results) - len(ok_rows),
        "avg_approx_score_100": (
            round(sum(r["eval"]["approx_total_score_100"] for r in eval_rows) / len(eval_rows), 2)
            if eval_rows
            else None
        ),
        "avg_wall_f1": (
            round(sum(r["eval"]["wall_f1"] for r in eval_rows if r["eval"]["wall_f1"] is not None) / len(eval_rows), 4)
            if eval_rows
            else None
        ),
        "cases": results,
    }
    (out_path / "batch_v01_summary.json").write_text(
        json.dumps(summary_doc, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary_doc


def _fmt_pct(v) -> str:
    return f"{v*100:.1f}%" if v is not None else "-"


def _print_table(summary_doc: dict) -> None:
    print(f"批量跑通结果：{summary_doc['ok_cases']}/{summary_doc['total_cases']} 成功")
    header = (
        f"{'题号':<5} {'耗时':>6} {'有效/失败':>9} "
        f"{'墙':>6} {'板':>6} {'柱':>6} {'梁':>6} {'门':>6} {'窗':>6} {'梯':>6} {'栏':>6} {'均分':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in summary_doc["cases"]:
        if r["status"] != "ok":
            print(f"{r['case_id']:<5} FAIL  {r.get('error', '')}")
            continue
        ev = r.get("eval") or {}
        sc = f"{ev['approx_total_score_100']:.2f}" if ev.get("approx_total_score_100") is not None else "-"
        vf = f"{r['valid_element_count']}/{r['failed_element_count']}"
        print(
            f"{r['case_id']:<5} {r['elapsed_seconds']:>5.1f}s {vf:>9} "
            f"{_fmt_pct(ev.get('wall_f1')):>6} {_fmt_pct(ev.get('slab_f1')):>6} "
            f"{_fmt_pct(ev.get('column_f1')):>6} {_fmt_pct(ev.get('beam_f1')):>6} "
            f"{_fmt_pct(ev.get('door_f1')):>6} {_fmt_pct(ev.get('window_f1')):>6} "
            f"{_fmt_pct(ev.get('stair_f1')):>6} {_fmt_pct(ev.get('railing_f1')):>6} {sc:>7}"
        )
    if summary_doc.get("avg_approx_score_100") is not None:
        print(
            f"全包均值：墙 F1 = {summary_doc['avg_wall_f1']*100:.1f}% | "
            f"八类近似总分 = {summary_doc['avg_approx_score_100']:.2f}/100"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CAD2BIM v0.1 批量跑通与隔离评测入口")
    parser.add_argument("--pack-dir", required=True, help="题包根目录（含 001..005 子目录）")
    parser.add_argument("--out-root", required=True, help="批量输出根目录")
    parser.add_argument("--eval", action="store_true", help="隔离评测：仅对含 reference.ifc 的题目生成对比报告与图")
    parser.add_argument("--cases", nargs="+", help="可选：只运行指定题号，例如 001 002")
    args = parser.parse_args(argv)

    summary_doc = run_batch_v01(args.pack_dir, args.out_root, do_eval=args.eval, cases_filter=args.cases)
    _print_table(summary_doc)
    return 0 if summary_doc["failed_cases"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
