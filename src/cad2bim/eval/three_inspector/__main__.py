"""CLI 入口：将转化后的 IFC4 与可选参考答案 IFC 打包为离线单文件 Three.js r180 检视页（支持单题与批量自动最新模式）。"""

from __future__ import annotations

import argparse
from pathlib import Path

from cad2bim.eval.three_inspector.extract import build_batch_inspector, build_inspector_html
from cad2bim.pipeline.run_registry import resolve_latest_case_ifc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成离线 Three.js r180 精细化模型检视与尺寸对比页（支持单题或批量自动最新模式）")
    # 批量模式参数
    parser.add_argument("--out-root", type=Path, default=None, help="批量输出根目录或具体批次目录（默认自动锁定时间最新批次）")
    parser.add_argument("--pack-dir", type=Path, default=None, help="可选：题包目录（含 <cid>/reference.ifc，仅在 eval 阶段读取）")
    parser.add_argument("--cases", nargs="*", default=None, help="可选：批量模式指定题号列表，如 001 002")
    parser.add_argument("--no-latest", action="store_true", help="禁用自动锁定最新批次，严格使用 --out-root 本身")

    # 单题模式参数（完全向后兼容）
    parser.add_argument("--pred", type=Path, default=None, help="单题模式：转化生成的 IFC 文件路径，或包含最新转换批次的目录")
    parser.add_argument("--case-id", type=str, default=None, help="单题模式：当 --pred 传入批次目录时用于定位题号，如 001")
    parser.add_argument("--ref", type=Path, default=None, help="单题模式可选：参考答案 reference.ifc（仅在 eval 阶段读取）")
    parser.add_argument("--out", type=Path, default=None, help="单题模式：输出单文件 HTML 路径（默认 <pred_dir>/three_inspector.html）")
    parser.add_argument("--title", type=str, default="CAD2BIM 精细化三维检视与尺寸对比")
    parser.add_argument("--subtitle", type=str, default="")

    # 公共参数
    parser.add_argument("--three-dir", type=Path, default=None, help="本地 Three.js + esbuild 目录（含 node_modules）")
    args = parser.parse_args(argv)

    if args.out_root is not None and args.pred is not None:
        parser.error("--out-root（批量模式）与 --pred（单题模式）互斥，请二选一。")
    if args.out_root is None and args.pred is None:
        parser.error("请提供 --out-root（批量自动最新模式）或 --pred（单题模式）。")

    if args.out_root is not None:
        manifest = build_batch_inspector(
            out_root=args.out_root,
            pack_dir=args.pack_dir,
            case_ids=args.cases,
            three_build_dir=args.three_dir,
            latest_only=not args.no_latest,
        )
        print(
            f"BATCH INSPECTOR OK | run_id={manifest['run_id']} | "
            f"conversion_generated_at={manifest['conversion_generated_at'] or '-'} | "
            f"inspector_generated_at={manifest['inspector_generated_at']}"
        )
        print(f"  resolved_out_root : {manifest['resolved_out_root']}")
        print(f"  index_html        : {manifest['index_html']}")
        if manifest.get("latest_redirect_html"):
            print(f"  latest_entry_html : {manifest['latest_redirect_html']}")
        for c in manifest["cases"]:
            sc_txt = f"pooled={c['approx_total_score_100']:.2f}" if c.get("approx_total_score_100") is not None else "pooled=-"
            inst_txt = f"inst={c['instance_approx_score_100']:.2f}" if c.get("instance_approx_score_100") is not None else "inst=-"
            print(
                f"  [{c['case_id']}] pred={c['pred_count']} ref={c['ref_count']} "
                f"exact={c['exact_count']} major={c['major_count']} miss={c['missing_ref_count']} "
                f"{sc_txt} {inst_txt} bytes={c['html_bytes']:,} -> {c['html_path']}"
            )
        return 0

    # 单题模式：支持 --pred 传入目录自动解析最新转换 IFC
    pred_path = Path(args.pred).resolve()
    if pred_path.is_dir():
        pred_path = resolve_latest_case_ifc(pred_path, case_id=args.case_id)
    out_path_arg = args.out if args.out is not None else (pred_path.parent / "three_inspector.html")

    out_path, stats = build_inspector_html(
        pred_ifc=pred_path,
        ref_ifc=args.ref,
        out_html=out_path_arg,
        title=args.title,
        subtitle=args.subtitle,
        three_build_dir=args.three_dir,
    )
    print(
        f"INSPECTOR OK: {out_path} | run_id={stats['run_id']} "
        f"generated_at={stats['generated_at'] or '-'} | "
        f"pred={stats['pred_count']} ref={stats['ref_count']} "
        f"matched={stats['matched_count']} missing={stats['missing_ref_count']} "
        f"bytes={stats['html_bytes']:,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
