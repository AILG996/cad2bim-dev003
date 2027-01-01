# -*- coding: utf-8 -*-
"""001 端到端 A/B：展开结果缓存开 vs 关。

同进程内跑两轮（每轮重新 readfile，doc 对象独立，缓存不互相污染），
先关后开，避免第二轮吃到 OS 文件缓存的优势被误算成代码收益——两轮都吃得到。
输出：墙钟、八类构件数、有效件数、水密体积、缓存命中计数。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]  # 本文件在 <repo>/scripts/ 下
sys.path.insert(0, str(REPO / "src"))

CASE = sys.argv[1] if len(sys.argv) > 1 else "001"


def one(enabled: bool) -> dict:
    from cad2bim.pipeline_v01 import run_pipeline_v01
    from cad2bim.views import dxf_utils as du

    du.FILTERED_CACHE_ENABLED = enabled
    du.reset_filtered_cache_stats()
    out = REPO / "artifacts" / ("ab_cache_on" if enabled else "ab_cache_off") / CASE
    t0 = time.perf_counter()
    s = run_pipeline_v01(str(REPO / f"data/preliminary/{CASE}"), str(out))
    wall = time.perf_counter() - t0
    return {
        "enabled": enabled,
        "wall_s": round(wall, 1),
        "cats": s["category_counts"],
        "valid": s["verify_readback"]["valid_element_count"],
        "vol_m3": round(s["verify_readback"]["total_watertight_volume_m3"], 2),
        "cache": du.filtered_cache_stats(),
    }


def main() -> int:
    off = one(False)
    on = one(True)
    print("\n=== 题号", CASE, "===")
    for r in (off, on):
        print(
            f"  缓存{'开' if r['enabled'] else '关'}: {r['wall_s']:>6} s | 有效件 {r['valid']:>6} | "
            f"体积 {r['vol_m3']:>8} m3 | hits={r['cache']['hits']} stored={r['cache']['stored']}"
        )
    same = off["cats"] == on["cats"] and off["valid"] == on["valid"] and abs(off["vol_m3"] - on["vol_m3"]) < 1e-6
    sp = off["wall_s"] / on["wall_s"] if on["wall_s"] else 0
    print(f"\n  加速比 {sp:.2f}x（省 {off['wall_s'] - on['wall_s']:.1f} s）  结果完全一致: {same}")
    if not same:
        print("  !! 构件数漂移  关:", off["cats"], "  开:", on["cats"])
    (REPO.parent / f"ab_cache_{CASE}.json").write_text(
        json.dumps({"case": CASE, "off": off, "on": on, "speedup": round(sp, 2), "identical": same},
                   ensure_ascii=False, indent=1),
        "utf-8",
    )
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
