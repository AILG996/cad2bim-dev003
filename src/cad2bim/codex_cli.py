# -*- coding: utf-8 -*-
"""
Codex 线统一端到端转换 CLI（零 latest() 扫描，显式路径传递，零 reference.ifc 读取）。

串联链路：
  P01 -> P02 -> P03 -> P04 -> P05 -> P06 -> P07
    -> P11(逐层墙柱) -> P13(基础/屋面，排除 TEST) -> P25(多层结构)
    -> [P14–P17(代表层) -> P18(楼梯/栏杆，可降级)] -> P26(多层围护合拢)
    -> P27 Stage A(IFC4 导出、独立回读、四类错例对抗与候选清单)
    -> <out_root>/<cid>/<cid>.ifc（可选打包为根目录 001.ifc..010.ifc 提交 ZIP）

严格隔离：挂载 `cad2bim.p27.guard` audit hook，物理阻断 reference.ifc、evaluation/、
pipeline_v01、pipeline/、batch_v01、codex_bridge、showcase 与反重力成品区。
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
import time
import traceback
import zipfile

from cad2bim import p01, p02, p03, p04, p05, p06, p07, p11, p13, p14, p15, p16, p17, p18, p25, p26, p27
from cad2bim.common import sha256_file
from cad2bim.geo.storey_helpers import case_id_from_key
from cad2bim.p02 import dump, load


def _validate_case_id(cid: str) -> str:
    text = str(cid or "").strip()
    if not text or not text.isdigit() or len(text) != 3:
        raise ValueError(f"题号必须为三位数字: {cid!r}")
    return text


def package_ifc_zip(out_root: str | Path, zip_path: str | Path, expected_ids: list[str]) -> dict:
    """将各题 `<cid>.ifc` 直接置于提交 ZIP 根目录，校验命名、完整性与禁含项。"""
    root = Path(out_root).resolve()
    target = Path(zip_path).resolve()
    clean_ids = [_validate_case_id(cid) for cid in expected_ids]
    if not clean_ids:
        raise ValueError("待打包题号列表为空")
    missing = [cid for cid in clean_ids if not (root / cid / f"{cid}.ifc").is_file()]
    if missing:
        raise ValueError(f"缺少导出 IFC 文件: {missing}")

    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for cid in clean_ids:
            src = root / cid / f"{cid}.ifc"
            if src.name.lower() == "reference.ifc":
                raise ValueError("禁止打包 reference.ifc")
            if src.stat().st_size < 100:
                raise ValueError(f"{src} 文件过小，疑似空 IFC")
            zf.write(src, arcname=f"{cid}.ifc")

    with zipfile.ZipFile(target) as zf:
        names = zf.namelist()
        expected_names = [f"{cid}.ifc" for cid in clean_ids]
        if names != expected_names:
            raise ValueError(f"ZIP 根目录结构不符: {names} != {expected_names}")
        if any("reference.ifc" in n.lower() or "/" in n or "\\" in n for n in names):
            raise ValueError(f"ZIP 包含非法嵌套或参考文件: {names}")

    return {
        "zip_path": str(target),
        "files": len(clean_ids),
        "bytes": target.stat().st_size,
        "sha256": sha256_file(target),
        "names": [f"{cid}.ifc" for cid in clean_ids],
    }


def _stage_results(stage, requested, complete, errors, path, failures):
    """只向后传递本阶段完整且无错误的题号，保留同一题两专业的全部诊断。"""
    passed = {case_id_from_key(key) for key in complete}
    ready = []
    for cid in dict.fromkeys(requested):
        details = [e for e in errors if case_id_from_key(e.get("case_key") or e.get("case_id")) == cid]
        if cid in passed and not details:
            ready.append(cid)
            continue
        messages = []
        for detail in details:
            reason = detail.get("error") or "；".join(map(str, detail.get("errors", []))) or str(detail)
            messages.append(f"{detail.get('discipline', '')} {reason}".strip())
        failures.append(dict(
            case_id=cid, status="failed", stage_failed=stage, stage_report=str(path),
            error="；".join(messages) or f"{stage} 未在完整清单中找到该题",
            errors=details, ifc_path=None,
        ))
    return ready


def _run_upstream_p01_to_p07(
    pack_dir: Path,
    pack_id: str,
    work_root: Path,
    case_ids: list[str] | None = None,
) -> tuple[dict[str, Path], list[dict]]:
    p01_run, p01_report = p01.check_pack(pack_dir, pack_id, work_root / "p01")
    manifest = p01_run / "manifest.json"
    complete = [row["case_id"] for row in load(manifest)["cases"]]
    blocked = p01_report.get("blocked", [])
    requested = case_ids or complete + [case_id_from_key(e["case_key"]) for e in blocked]
    failures = []
    ready = _stage_results("P01", requested, complete, blocked, p01_run / "missing_report.json", failures)
    groups = [(manifest, ready)] if ready else []
    for num, module in enumerate((p02, p03, p04, p05, p06, p07), 2):
        stage = f"P{num:02d}"
        next_groups = []
        for source, ids in groups:
            try:
                run, report = module.process(source, work_root / stage.lower(), ids)
            except Exception as exc:
                # 阶段在写批报前异常退出时，拆成单题重跑。每个子批保留自己的真实来源链。
                if len(ids) > 1:
                    groups.extend((source, [cid]) for cid in ids)
                    continue
                failures.append(dict(
                    case_id=ids[0], status="failed", stage_failed=stage, ifc_path=None,
                    error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(),
                ))
                continue
            path = run / "report.json"
            passed = _stage_results(stage, ids, report["complete_cases"], report.get("errors", []), path, failures)
            if passed:
                next_groups.append((path, passed))
        groups = next_groups
    return {cid: path for path, ids in groups for cid in ids}, failures


def _discover_anchor_col_storeys(p07_report_path: Path, cid: str) -> list[str]:
    elev_floors = load(p07_report_path.parent / cid / "elevations.json")["floors"]
    frames = load(p07_report_path.parent / cid / "frames.json")
    return p25._discover_column_storeys(elev_floors, frames)


def _run_case_downstream(
    p07_report_path: Path,
    cid: str,
    work_root: Path,
    out_case_dir: Path,
    *,
    allow_partial_p18: bool = True,
    allow_missing_p13: bool = True,
) -> dict:
    t0 = time.perf_counter()
    row: dict = {
        "case_id": cid,
        "status": "failed",
        "stage_failed": None,
        "ifc_path": None,
        "p18_status": "skipped",
    }
    out_case_dir.mkdir(parents=True, exist_ok=True)
    stage = "P11_discover"
    try:
        col_storeys = _discover_anchor_col_storeys(p07_report_path, cid)
        # 为 P13 选一个已就绪的主柱层（优先第二层或首个有结构板顶且已通过 P07 的楼层）
        elev_floors = {
            f["storey_id"]: f for f in load(p07_report_path.parent / cid / "elevations.json")["floors"]
        }
        anchor_candidates = sorted(
            col_storeys,
            key=lambda sid: (0 if elev_floors.get(sid, {}).get("struct_top_z_mm") is not None else 1, col_storeys.index(sid)),
        )
        stage = "P11_anchor"
        p11_anchor = None
        anchor_sid = None
        row["anchor_errors"] = {}
        for cand_sid in anchor_candidates:
            try:
                p11_anchor, _ = p11.process(p07_report_path, cid, cand_sid, root=work_root, extended=False)
                anchor_sid = cand_sid
                break
            except Exception as exc1:
                try:
                    p11_anchor, _ = p11.process(p07_report_path, cid, cand_sid, root=work_root, extended=True)
                    anchor_sid = cand_sid
                    break
                except Exception as exc2:
                    row["anchor_errors"][cand_sid] = [str(exc1), str(exc2)]

        stage = "P13"
        p13_path = None
        if p11_anchor is not None:
            p13_dir, _ = p13.process(
                p11_anchor, root=work_root, include_demos=False, allow_missing=allow_missing_p13,
            )
            p13_path = p13_dir / "report.json"
        elif not allow_missing_p13:
            raise RuntimeError(f"无可用锚点柱层：{row['anchor_errors']}")

        stage = "P25"
        p25_dir, p25_report = p25.process(
            p07_report_path,
            p13_path,
            cid,
            root=work_root,
            allow_partial_framing=True,
        )

        # 尝试在代表层上跑 P14–P17 -> P18；若图面不足则诚实降级为待核并由 P26 写入 pending.json
        p18_dir: Path | None = None
        stage = "P18_prep"
        try:
            rep_sid = anchor_sid if anchor_sid in p25_report["p11_runs"] else next(iter(p25_report["p11_runs"]), None)
            if rep_sid is None:
                raise ValueError("无可复核的代表柱层")
            rep_p11 = Path(p25_report["p11_runs"][rep_sid])
            allow_xy_only = elev_floors.get(rep_sid, {}).get("struct_top_z_mm") is None
            r14, _ = p14.process(
                rep_p11,
                root=work_root,
                allow_xy_only=allow_xy_only,
                allow_adapted_enclosure=True,
            )
            r15, _ = p15.process(r14, root=work_root)
            r16, _ = p16.process(
                r15,
                root=work_root,
                allow_xy_only=allow_xy_only,
                allow_adapted_enclosure=True,
            )
            r17, _ = p17.process(
                r16,
                root=work_root,
                allow_empty=True,
                allow_xy_only=allow_xy_only,
                allow_stepped_facade=(rep_sid == col_storeys[-1] if col_storeys else False),
            )
            p18_dir, _ = p18.process(r17, root=work_root, allow_partial=allow_partial_p18)
            row["p18_status"] = "ok"
        except Exception as exc_p18:
            row["p18_status"] = f"skipped: {type(exc_p18).__name__}: {exc_p18}"
            if not allow_partial_p18:
                raise

        stage = "P26"
        p26_dir, p26_report = p26.process(
            p25_dir,
            p18_dir,
            root=work_root,
            allow_missing_p18=True,
            allow_partial_enclosure=True,
            allow_adapted_enclosure=True,
        )

        row.update(p25_dir=str(p25_dir), p26_dir=str(p26_dir), coverage=p26_report["coverage"],
                   by_category=p26_report["by_category"], interface_audit=p26_report["interface_audit"])
        if not p26_report["ok"]:
            reasons = list(row["coverage"]["reasons"])
            if not row["interface_audit"]["ok"]:
                reasons.append(f"交接问题 {row['interface_audit']['issue_count']} 项")
            raise ValueError("；".join(reasons) or "P26 未通过")
        stage = "P27"
        p27_dir, candidate = p27.run_stage_a(
            p26_dir,
            root=work_root / "codex_acceptance",
            out_ifc_name=f"{cid}.ifc",
        )
        src_ifc = p27_dir / f"{cid}.ifc"
        dst_ifc = out_case_dir / f"{cid}.ifc"
        shutil.copy2(src_ifc, dst_ifc)
        for fname in ("readback.json", "adversarial.json", "pending.json", "freeze_candidate.json", "viewer3d.html"):
            if (p27_dir / fname).is_file():
                shutil.copy2(p27_dir / fname, out_case_dir / fname)

        row.update(
            status="ok",
            stage_failed=None,
            ifc_path=str(dst_ifc),
            ifc_sha256=sha256_file(dst_ifc),
            components=candidate["components"],
            geometric_elements=candidate["geometric_elements"],
            closed_elements=candidate["closed_elements"],
            ifc_readback_ok=candidate["ifc_readback_ok"],
            adversarial_ok=candidate["adversarial_ok"],
            drawing_coverage_note=candidate["drawing_coverage_note"],
            p27_dir=str(p27_dir),
        )
    except Exception as exc:
        row["stage_failed"] = stage
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["traceback"] = traceback.format_exc()
    row["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    dump(out_case_dir / "codex_cli_summary.json", row)
    return row


def run_pack(
    pack_dir: str | Path,
    out_root: str | Path,
    *,
    pack_id: str | None = None,
    cases: list[str] | None = None,
    package_zip: str | Path | None = None,
    p07_report: str | Path | None = None,
    allow_partial_p18: bool = True,
) -> dict:
    pack_path = Path(pack_dir).resolve()
    out_path = Path(out_root).resolve()
    pid = pack_id or pack_path.name
    work_root = out_path / "_work"
    work_root.mkdir(parents=True, exist_ok=True)
    case_filter = [_validate_case_id(c) for c in cases] if cases else None

    if p07_report is not None:
        p07_path = Path(p07_report).resolve()
        p07_meta = load(p07_path)
        errors = p07_meta.get("errors", [])
        complete = p07_meta["complete_cases"]
        requested = case_filter or [case_id_from_key(k) for k in complete] + [
            case_id_from_key(e["case_key"]) for e in errors
        ]
        results = []
        ready = _stage_results("P07", requested, complete, errors, p07_path, results)
        reports = {cid: p07_path for cid in ready}
    else:
        reports, results = _run_upstream_p01_to_p07(pack_path, pid, work_root, case_filter)
        p07_path = next(iter(reports.values())) if len(set(reports.values())) == 1 else None

    for cid, report_path in reports.items():
        res = _run_case_downstream(
            report_path,
            cid,
            work_root,
            out_path / cid,
            allow_partial_p18=allow_partial_p18,
        )
        results.append(res)
        print(f"[CODEX] {cid}: {res['status']} stage={res.get('stage_failed')} {res['elapsed_seconds']}s", flush=True)

    results.sort(key=lambda r: r["case_id"])
    ok_ids = [r["case_id"] for r in results if r["status"] == "ok"]
    summary = {
        "version": "codex-cli-1.0",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "pack_dir": str(pack_path),
        "pack_id": pid,
        "p07_report": str(p07_path) if p07_path else None,
        "p07_reports": {cid: str(path) for cid, path in reports.items()},
        "total_cases": len(results),
        "ok_cases": len(ok_ids),
        "failed_cases": len(results) - len(ok_ids),
        "reference_read": False,
        "cases": results,
    }
    if package_zip is not None:
        if summary["failed_cases"] or not ok_ids:
            summary["submission_skipped"] = "未全部通过，禁止打包缺题或混入旧 IFC"
        else:
            summary["submission"] = package_ifc_zip(out_path, package_zip, case_filter or ok_ids)
    dump(out_path / "batch_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--case-dir", type=Path, help="单题目录（含 input/ 和 instruction.md）")
    src.add_argument("--pack-dir", type=Path, help="题包根目录（含 001..NNN 子目录）")
    parser.add_argument("--out-dir", type=Path, help="单题输出目录")
    parser.add_argument("--out-root", type=Path, help="批量输出根目录")
    parser.add_argument("--pack-id", default=None, help="题包标识（默认取目录名）")
    parser.add_argument("--cases", nargs="+", help="仅运行指定题号，例如 001 002")
    parser.add_argument("--p07-report", type=Path, help="可选：复用已有 P07 report.json")
    parser.add_argument("--package-zip", type=Path, help="可选：打包根目录 <cid>.ifc 提交 ZIP")
    parser.add_argument("--strict-p18", action="store_true", help="严格要求 P18 楼梯栏杆成功")
    args = parser.parse_args(argv)

    if args.case_dir is not None:
        case_path = args.case_dir.resolve()
        cid = _validate_case_id(case_path.name)
        out_root = (args.out_dir or Path("artifacts/codex_cli") / cid).resolve()
        summary = run_pack(
            case_path.parent,
            out_root,
            pack_id=args.pack_id or case_path.parent.name,
            cases=[cid],
            package_zip=args.package_zip,
            p07_report=args.p07_report,
            allow_partial_p18=not args.strict_p18,
        )
    else:
        out_root = (args.out_root or Path("artifacts/codex_cli_batch")).resolve()
        summary = run_pack(
            args.pack_dir,
            out_root,
            pack_id=args.pack_id,
            cases=args.cases,
            package_zip=args.package_zip,
            p07_report=args.p07_report,
            allow_partial_p18=not args.strict_p18,
        )
    return 0 if summary["failed_cases"] == 0 else 1


if __name__ in ("__main__", "__mp_main__"):
    sys.addaudithook(p27.guard)
if __name__ == "__main__":
    raise SystemExit(main())
