# -*- coding: utf-8 -*-
"""单题端到端 cProfile：把「200 s 到底花在哪」测出来，而不是引用旧记录。

用法：
    python scripts/profile_prelim_case.py 004                # 默认 architecture+structure 全链路
    python scripts/profile_prelim_case.py 004 --limit 25 --min 0.5
    python scripts/profile_prelim_case.py 003 004 006        # 多题分别出表

输出：
- 控制台：按 cumtime 排序的 top-N（含 tottime、调用次数、文件:行号）
- pstats 原文落 `artifacts/profile/<case>.prof`，可用 `python -m pstats` 二次挖掘
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def profile_case(case: str, out_dir: Path, limit: int, min_sec: float) -> dict:
    from cad2bim.pipeline_v01 import run_pipeline_v01

    src = ROOT / "data" / "preliminary" / case
    dst = ROOT / "artifacts" / "profile_run" / case
    if not src.is_dir():
        return {"case": case, "error": f"{src} 不存在"}

    out_dir.mkdir(parents=True, exist_ok=True)
    prof_path = out_dir / f"{case}.prof"

    pr = cProfile.Profile()
    t0 = time.perf_counter()
    pr.enable()
    try:
        summary = run_pipeline_v01(str(src), str(dst))
        err = None
    except Exception as exc:  # 记录链路异常，profile 结果照出
        summary, err = None, f"{type(exc).__name__}: {exc}"
    finally:
        pr.disable()
    wall = time.perf_counter() - t0
    pr.dump_stats(prof_path)

    # pipeline 自己在 summary 里报 elapsed_seconds 与 export_summary，直接取真值
    stage = {
        k: v
        for k, v in (summary or {}).items()
        if k in ("elapsed_seconds",) or (isinstance(v, (int, float)) and not isinstance(v, bool))
    }
    export_summary = (summary or {}).get("export_summary") or {}

    sio = io.StringIO()
    ps = pstats.Stats(pr, stream=sio)
    ps.sort_stats("cumulative")
    ps.print_stats(limit)
    text = sio.getvalue()

    rows = _parse_pstats(text, min_sec)
    cats = (summary or {}).get("category_counts") or {}
    return {
        "case": case,
        "wall_s": round(wall, 1),
        "elapsed_s": (summary or {}).get("elapsed_seconds"),
        "error": err,
        "stage_timings": stage,
        "export_summary": export_summary,
        "components": cats,
        "valid_elements": (summary or {}).get("verify_readback", {}).get("valid_element_count"),
        "prof": prof_path.relative_to(ROOT).as_posix(),
        "top": rows,
    }


def _parse_pstats(text: str, min_sec: float) -> list[dict]:
    """解析 pstats 表格行： ncalls  tottime  percall  cumtime  percall  filename:lineno(func)"""
    out = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith(("List of", "Mon", "Sat", "Sun", "Tue", "Wed", "Thu", "Fri", "ncalls", "---", "Sun")):
            continue
        parts = ln.split(None, 5)
        if len(parts) < 5:
            continue
        try:
            ncalls = parts[0].rstrip("<>")
            tot = float(parts[1])
            cum = float(parts[3])
        except ValueError:
            continue
        if cum < min_sec:
            continue
        where = parts[5] if len(parts) > 5 else ""
        out.append(
            {"ncalls": ncalls, "tot_s": round(tot, 2), "cum_s": round(cum, 2), "where": where[:96]}
        )
    return out


def _report(res: dict) -> None:
    print("\n" + "=" * 100)
    print(f"题号 {res['case']}  端到端墙钟 {res['wall_s']} s  (pipeline 自报 {res.get('elapsed_s')} s)  有效件 {res.get('valid_elements')}")
    if res.get("error"):
        print("链路异常:", res["error"])
    if res.get("export_summary"):
        print("export_summary:", json.dumps(res["export_summary"], ensure_ascii=False)[:400])
    print(f"构件: {json.dumps(res.get('components'), ensure_ascii=False)}")
    print(f"pstats: {res['prof']}")
    print("-" * 100)
    print(f"{'ncalls':>12} {'tot':>8} {'cum':>8}  位置")
    for r in res["top"][:25]:
        print(f"{r['ncalls']:>12} {r['tot_s']:>8} {r['cum_s']:>8}  {r['where']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cases", nargs="+", help="题号，如 004 或 003 004 006")
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--min", type=float, default=0.4, help="cumtime 低于此秒数不列出")
    args = ap.parse_args()

    out_dir = ROOT / "artifacts" / "profile"
    allres = []
    for c in args.cases:
        res = profile_case(c, out_dir, args.limit, args.min)
        allres.append(res)
        _report(res)

    (out_dir / "profile_summary.json").write_text(
        json.dumps(allres, ensure_ascii=False, indent=1), "utf-8"
    )
    good = [r for r in allres if "wall_s" in r]
    if good:
        print("\n=== 跨题中位 cumtime top10 ===")
        agg: dict[str, list[float]] = {}
        for r in good:
            for row in r["top"]:
                agg.setdefault(row["where"], []).append(row["cum_s"])
        ranked = sorted(agg.items(), key=lambda kv: -statistics.median(kv[1]))[:10]
        for where, vals in ranked:
            print(f"{statistics.median(vals):>8.2f}s  x{len(vals)}  {where}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
