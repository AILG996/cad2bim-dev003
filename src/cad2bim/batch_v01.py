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
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import sys
import time
import traceback
import zipfile
from pathlib import Path

from cad2bim.adapters.codex_bridge import EVIDENCE_POLICIES
from cad2bim.agent import (
    VALID_AI_COMMIT_POLICIES,
    VALID_MODES as VALID_AI_MODES,
)
from cad2bim.agent.disambiguator import scrub_secrets
from cad2bim.defaults import IGNORED_REFERENCE_FILENAME
from cad2bim.ifc_engine.builder import VALID_WALL_OPENING_MODES
from cad2bim.io.manifest import scan_case_dirs
from cad2bim.pipeline.run_registry import (
    BATCH_SUMMARY_FILENAME,
    RUN_META_FILENAME,
    make_run_timestamp,
    prepare_timestamped_run_dir,
    write_json_atomic,
    write_latest_pointer,
)
from cad2bim.pipeline_v01 import run_pipeline_v01


def _run_one(payload: dict) -> dict:
    """单题执行体：供串行与多进程批跑共用。"""
    entry = payload["entry"]
    out_path = Path(payload["out_path"])
    do_eval = payload["do_eval"]
    evidence_policy = payload.get("evidence_policy", "balanced")
    ai_mode = payload.get("ai_mode", "offline_deterministic")
    ai_commit_policy = payload.get("ai_commit_policy", "off")
    wall_opening_mode = payload.get("wall_opening_mode", "elevation_extrusion")
    consolidate_walls = bool(payload.get("consolidate_walls", True))
    max_visual_rechecks = int(payload.get("max_visual_rechecks", 0))
    run_id = payload.get("run_id")
    cid = entry["case_id"]
    cdir = Path(entry["case_dir"])
    odir = out_path / cid
    row: dict = {
        "case_id": cid,
        "case_key": entry["case_key"],
        "status": "failed",
        "evidence_policy": evidence_policy,
        "ai_mode": ai_mode,
        "ai_commit_policy": ai_commit_policy,
        "wall_opening_mode": wall_opening_mode,
        "run_id": run_id,
    }
    t0 = time.perf_counter()
    try:
        summary = run_pipeline_v01(
            cdir,
            odir,
            evidence_policy=evidence_policy,
            run_id=run_id,
            ai_mode=ai_mode,
            ai_commit_policy=ai_commit_policy,
            wall_opening_mode=wall_opening_mode,
            consolidate_walls=consolidate_walls,
            max_visual_rechecks=max_visual_rechecks,
        )
        row.update({
            "status": "ok",
            "run_id": summary.get("run_id") or run_id,
            "generated_at": summary.get("generated_at"),
            "ifc_mtime": summary.get("ifc_mtime"),
            "elapsed_seconds": summary["elapsed_seconds"],
            "views_detected": summary["views_detected"],
            "storey_count": len(summary.get("storeys", [])),
            "storeys_mm": {s["storey_id"]: s["elevation_mm"] for s in summary.get("storeys", [])},
            "elevation_source": summary.get("elevation_source"),
            "alignment_summary": summary.get("alignment_summary"),
            "f1_spacing_checks": summary.get("f1_spacing_checks", []),
            "anti_hallucination": summary.get("anti_hallucination", {}),
            "held_count": summary.get("held_count", 0),
            "contract_passed": summary.get("contract_passed"),
            "contract_violation_count": summary.get("contract_violation_count", 0),
            "envelope_rescued_count": summary.get("envelope_rescued_count", 0),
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
                    "instance_approx_score_100": ev.get("instance_approx_score_100"),
                    "bim_edit_3axis": ev.get("bim_edit_3axis"),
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
                    "categories_prf": {
                        k: {
                            "precision": cats[k]["precision"],
                            "recall": cats[k]["recall"],
                            "f1": cats[k]["f1"],
                        }
                        for k in ("wall", "slab", "column", "beam", "door", "window", "stair", "railing")
                    },
                }
            row["category_counts"] = summary.get("category_counts", {})
    except Exception as exc:
        row["status"] = "failed"
        row["error"] = scrub_secrets(f"{type(exc).__name__}: {exc}")
        row["traceback"] = scrub_secrets(traceback.format_exc())
    row["wall_seconds"] = round(time.perf_counter() - t0, 2)
    return row


def package_submission(out_root: str | Path, zip_path: str | Path, expected_ids: list[str]) -> dict:
    """把各题 IFC 直接放在 zip 根目录，并校验文件数/命名/可解析性。"""
    out_path = Path(out_root).resolve()
    zip_file = Path(zip_path).resolve()
    missing = [cid for cid in expected_ids if not (out_path / cid / f"{cid}.ifc").is_file()]
    if missing:
        raise ValueError(f"缺少题号结果：{missing}")
    zip_file.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_file, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for cid in expected_ids:
            zf.write(out_path / cid / f"{cid}.ifc", arcname=f"{cid}.ifc")
    with zipfile.ZipFile(zip_file) as zf:
        names = zf.namelist()
        if names != [f"{cid}.ifc" for cid in expected_ids]:
            raise ValueError(f"zip 根目录结构不符：{names}")
        for cid in expected_ids:
            info = zf.getinfo(f"{cid}.ifc")
            if info.file_size < 100:
                raise ValueError(f"{cid}.ifc 过小，疑似空文件")
    return {"zip_path": str(zip_file), "files": len(expected_ids), "bytes": zip_file.stat().st_size}


def run_batch_v01(
    pack_dir: str | Path,
    out_root: str | Path,
    do_eval: bool = False,
    cases_filter: list[str] | None = None,
    workers: int = 1,
    package_zip: str | Path | None = None,
    evidence_policy: str = "balanced",
    timestamped: bool = True,
    run_prefix: str = "run",
    ai_mode: str = "offline_deterministic",
    ai_commit_policy: str = "off",
    wall_opening_mode: str = "elevation_extrusion",
    consolidate_walls: bool = True,
    max_visual_rechecks: int = 0,
) -> dict:
    if evidence_policy not in EVIDENCE_POLICIES:
        raise ValueError(f"不支持的证据策略: {evidence_policy!r}，仅允许 {EVIDENCE_POLICIES}")
    if ai_mode not in VALID_AI_MODES:
        raise ValueError(f"不支持的 AI 模式: {ai_mode!r}，仅允许 {sorted(VALID_AI_MODES)}")
    if ai_commit_policy not in VALID_AI_COMMIT_POLICIES:
        raise ValueError(
            f"不支持的 AI 提交策略: {ai_commit_policy!r}，仅允许 {sorted(VALID_AI_COMMIT_POLICIES)}"
        )
    if wall_opening_mode not in VALID_WALL_OPENING_MODES:
        raise ValueError(
            f"不支持的墙洞口导出模式: {wall_opening_mode!r}，仅允许 {sorted(VALID_WALL_OPENING_MODES)}"
        )
    pack_path = Path(pack_dir).resolve()
    base_out_root = Path(out_root).resolve()
    start_ts = make_run_timestamp()
    batch_run_id = start_ts["run_id"]
    start_iso = start_ts["generated_at"]

    if timestamped:
        run_dir, batch_run_id = prepare_timestamped_run_dir(
            base_out_root, prefix=run_prefix, run_id=batch_run_id
        )
    else:
        run_dir = base_out_root
        run_dir.mkdir(parents=True, exist_ok=True)

    scan = scan_case_dirs(pack_path, pack_id=pack_path.name)
    case_entries = scan["cases"]
    if cases_filter:
        wanted = set(cases_filter)
        case_entries = [c for c in case_entries if c["case_id"] in wanted]

    payloads = [
        {
            "entry": entry,
            "out_path": str(run_dir),
            "do_eval": do_eval,
            "evidence_policy": evidence_policy,
            "ai_mode": ai_mode,
            "ai_commit_policy": ai_commit_policy,
            "wall_opening_mode": wall_opening_mode,
            "consolidate_walls": consolidate_walls,
            "max_visual_rechecks": int(max_visual_rechecks),
            "run_id": batch_run_id,
        }
        for entry in case_entries
    ]
    if workers <= 1 or len(payloads) <= 1:
        results = []
        for i, payload in enumerate(payloads, 1):
            row = _run_one(payload)
            results.append(row)
            print(f"[{i}/{len(payloads)}] {row['case_id']} {row['status']} {row['wall_seconds']}s", flush=True)
    else:
        results = [None] * len(payloads)  # type: ignore[list-item]
        # 控制 BLAS/OpenMP 线程，避免多进程互相抢核；单题仍保持可复现。
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run_one, p): i for i, p in enumerate(payloads)}
            for fut in as_completed(futures):
                idx = futures[fut]
                try:
                    row = fut.result()
                except Exception as exc:  # 子进程异常也不吞掉整批
                    entry = case_entries[idx]
                    row = {
                        "case_id": entry["case_id"],
                        "case_key": entry["case_key"],
                        "status": "failed",
                        "run_id": batch_run_id,
                        "error": scrub_secrets(f"{type(exc).__name__}: {exc}"),
                        "wall_seconds": 0.0,
                    }
                results[idx] = row
                print(
                    f"[{sum(r is not None for r in results)}/{len(payloads)}] {row['case_id']} {row['status']} {row.get('wall_seconds', 0)}s",
                    flush=True,
                )
        results = [r for r in results if r is not None]

    ok_rows = [r for r in results if r["status"] == "ok"]
    eval_rows = [r for r in ok_rows if "eval" in r]
    inst_scores = [
        float(r["eval"]["instance_approx_score_100"])
        for r in eval_rows
        if isinstance((r.get("eval") or {}).get("instance_approx_score_100"), (int, float))
    ]
    finish_ts = make_run_timestamp()
    finished_iso = finish_ts["generated_at"]
    finished_epoch = finish_ts["generated_at_epoch"]

    summary_doc = {
        "run_id": batch_run_id,
        "started_at": start_iso,
        "generated_at": finished_iso,
        "generated_at_epoch": finished_epoch,
        "pack_dir": str(pack_path),
        "base_out_root": str(base_out_root),
        "out_root": str(run_dir),
        "timestamped": bool(timestamped),
        "evidence_policy": evidence_policy,
        "ai_mode": ai_mode,
        "ai_commit_policy": ai_commit_policy,
        "total_cases": len(results),
        "ok_cases": len(ok_rows),
        "failed_cases": len(results) - len(ok_rows),
        "avg_approx_score_100": (
            round(sum(r["eval"]["approx_total_score_100"] for r in eval_rows) / len(eval_rows), 2)
            if eval_rows
            else None
        ),
        "avg_instance_score_100": (
            round(sum(inst_scores) / len(inst_scores), 2)
            if inst_scores
            else None
        ),
        "avg_wall_f1": (
            round(sum(r["eval"]["wall_f1"] for r in eval_rows if r["eval"]["wall_f1"] is not None) / len(eval_rows), 4)
            if eval_rows
            else None
        ),
        "cases": results,
        "workers": workers,
    }
    if package_zip:
        expected_ids = [entry["case_id"] for entry in case_entries]
        summary_doc["submission"] = package_submission(run_dir, package_zip, expected_ids)
    write_json_atomic(run_dir / BATCH_SUMMARY_FILENAME, summary_doc)
    write_json_atomic(run_dir / RUN_META_FILENAME, {
        "schema_version": 1,
        "kind": "batch",
        "run_id": batch_run_id,
        "started_at": start_iso,
        "generated_at": finished_iso,
        "generated_at_epoch": finished_epoch,
        "pack_dir": str(pack_path),
        "base_out_root": str(base_out_root),
        "out_root": str(run_dir),
        "timestamped": bool(timestamped),
        "evidence_policy": evidence_policy,
        "ai_mode": ai_mode,
        "ai_commit_policy": ai_commit_policy,
        "total_cases": len(results),
        "ok_cases": len(ok_rows),
        "failed_cases": len(results) - len(ok_rows),
        "cases": [r["case_id"] for r in ok_rows],
    })
    if timestamped and len(ok_rows) > 0:
        latest_ptr = write_latest_pointer(
            base_out_root,
            run_dir,
            run_id=batch_run_id,
            generated_at=finished_iso,
            kind="batch",
            extra={
                "pack_dir": str(pack_path),
                "ok_cases": len(ok_rows),
                "total_cases": len(results),
                "cases": [r["case_id"] for r in ok_rows],
            },
        )
        summary_doc["latest_pointer"] = str(latest_ptr)
    return summary_doc


def _fmt_pct(v) -> str:
    return f"{v*100:.1f}%" if v is not None else "-"


def _print_table(summary_doc: dict) -> None:
    run_id = summary_doc.get("run_id") or "-"
    generated_at = summary_doc.get("generated_at") or "-"
    out_root = summary_doc.get("out_root") or "-"
    meta_line = f"批次号 {run_id} | 生成时间 {generated_at} | 输出目录 {out_root}"
    if summary_doc.get("timestamped"):
        latest_ptr = summary_doc.get("latest_pointer")
        if latest_ptr:
            meta_line += f" | LATEST.json 已更新 ({latest_ptr})"
        elif summary_doc.get("ok_cases", 0) > 0:
            meta_line += " | LATEST.json 已更新"
    print(meta_line)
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
        inst_part = (
            f" | 实例级均分 = {summary_doc['avg_instance_score_100']:.2f}/100"
            if summary_doc.get("avg_instance_score_100") is not None
            else ""
        )
        print(
            f"全包均值：墙 F1 = {summary_doc['avg_wall_f1']*100:.1f}% | "
            f"八类近似总分 = {summary_doc['avg_approx_score_100']:.2f}/100{inst_part}"
        )
    if summary_doc.get("submission"):
        sub = summary_doc["submission"]
        print(f"提交包：{sub['zip_path']}（{sub['files']} 个文件，{sub['bytes']/1024/1024:.2f} MB）")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CAD2BIM v0.1 批量跑通与隔离评测入口")
    parser.add_argument("--pack-dir", required=True, help="题包根目录（含 001..005 子目录）")
    parser.add_argument("--out-root", required=True, help="批量输出根目录")
    parser.add_argument("--eval", action="store_true", help="隔离评测：仅对含 reference.ifc 的题目生成对比报告与图")
    parser.add_argument("--cases", nargs="+", help="可选：只运行指定题号，例如 001 002")
    parser.add_argument("--workers", type=int, default=1, help="并行进程数（默认 1；建议 3–4，避免内存不足）")
    parser.add_argument("--package-zip", type=Path, help="可选：把 IFC 打包为提交 zip（根目录 001.ifc…）")
    parser.add_argument(
        "--evidence-policy",
        choices=list(EVIDENCE_POLICIES),
        default="balanced",
        help="证据门禁策略：strict 仅导出 T1+T2，balanced 允许高置信 T1+T2 与带告警的必要 T3",
    )
    parser.add_argument(
        "--flat",
        action="store_true",
        help="平铺模式：直接输出到 --out-root，不创建 run_YYYYMMDD_HHMMSS 子目录（默认创建时间戳批次目录并更新 LATEST.json）",
    )
    parser.add_argument(
        "--run-prefix",
        default="run",
        help="时间戳批次子目录前缀（默认 'run'，生成 <prefix>_YYYYMMDD_HHMMSS）",
    )
    parser.add_argument(
        "--ai-mode",
        choices=sorted(VALID_AI_MODES),
        default="offline_deterministic",
        help="AI 消歧模式：offline_deterministic（默认离线零网络）或 openai_compatible",
    )
    parser.add_argument(
        "--ai-commit-policy",
        choices=sorted(VALID_AI_COMMIT_POLICIES),
        default="off",
        help="AI 闭环消融策略：off（基线 B）、shadow（对照 C 只记日志不改几何）、commit（对照 D 试建校验提交/回滚）",
    )
    parser.add_argument(
        "--wall-opening-mode",
        choices=sorted(VALID_WALL_OPENING_MODES),
        default="elevation_extrusion",
        help="整墙多洞 IFC 导出模式：elevation_extrusion（立面净轮廓拉伸，默认）、ifc_native_void（原生 IfcOpeningElement+Voids/Fills）或 split_legacy（旧拆分模式）",
    )
    parser.add_argument(
        "--no-consolidate-walls",
        action="store_true",
        help="禁用等几何整墙多洞整合（用于基线前后对照实验）",
    )
    parser.add_argument(
        "--max-visual-rechecks",
        type=int,
        default=0,
        help="多轮视觉定向补查上限（0=单轮 D1，1-2=多轮 D2）",
    )
    args = parser.parse_args(argv)

    summary_doc = run_batch_v01(
        args.pack_dir,
        args.out_root,
        do_eval=args.eval,
        cases_filter=args.cases,
        workers=max(1, args.workers),
        package_zip=args.package_zip,
        evidence_policy=args.evidence_policy,
        timestamped=not args.flat,
        run_prefix=args.run_prefix,
        ai_mode=args.ai_mode,
        ai_commit_policy=args.ai_commit_policy,
        wall_opening_mode=args.wall_opening_mode,
        consolidate_walls=not args.no_consolidate_walls,
        max_visual_rechecks=args.max_visual_rechecks,
    )
    _print_table(summary_doc)
    return 0 if summary_doc["failed_cases"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
