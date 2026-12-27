# -*- coding: utf-8 -*-
"""实测 `iter_grid_entities` 的 `max_depth` 取值对端到端结果有没有影响。

背景：队友分支把 `max_depth` 从 5 降到 3。当初提到 5 是为了 010 的轴号块嵌套约 5 层，
所以第一反应是"这是回退"。这个脚本用同基线、同代码、只改一个默认值的方式把它跑成事实，
而不是靠读代码猜。

    python scripts/probe_grid_depth.py            # 默认 010 001
    python scripts/probe_grid_depth.py 005 010

判据：视图清单、八类构件数、有效件数、水密体积必须逐项相等才算"无影响"。
"""

from __future__ import annotations

import inspect
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

KEYS = ("views", "cats", "valid", "vol")


def one(depth: int, case: str) -> dict:
    from cad2bim.pipeline_v01 import run_pipeline_v01
    from cad2bim.views import dxf_utils as du

    original = inspect.signature(du.iter_grid_entities).parameters["max_depth"].default
    du.iter_grid_entities.__defaults__ = (depth,)
    t0 = time.perf_counter()
    try:
        s = run_pipeline_v01(str(REPO / f"data/preliminary/{case}"), str(REPO / "artifacts" / f"depth_{depth}" / case))
        err = None
    except Exception as exc:
        s, err = None, f"{type(exc).__name__}: {exc}"
    finally:
        restored = inspect.signature(du.iter_grid_entities).parameters["max_depth"].default
        du.iter_grid_entities.__defaults__ = (original,)
    row = {
        "case": case,
        "depth": depth,
        "wall_s": round(time.perf_counter() - t0, 1),
        "default_before": original,
        "default_after_restore": restored,
    }
    if s is None:
        return {**row, "error": err}
    return {
        **row,
        "views": s["views_detected"],
        "cats": s["category_counts"],
        "valid": s["verify_readback"]["valid_element_count"],
        "vol": round(s["verify_readback"]["total_watertight_volume_m3"], 2),
    }


def main() -> int:
    cases = sys.argv[1:] or ["010", "001"]
    rows = []
    for case in cases:
        for depth in (5, 3):
            r = one(depth, case)
            rows.append(r)
            print(f"  {case} depth={depth}: {r.get('wall_s')}s valid={r.get('valid')} "
                  f"views={len(r.get('views') or [])} cats={r.get('cats')}"
                  + (f" ERR {r['error']}" if r.get("error") else ""), flush=True)

    print("\n=== 逐项比对 ===")
    degraded = []
    for case in cases:
        a = next(x for x in rows if x["case"] == case and x["depth"] == 5)
        b = next(x for x in rows if x["case"] == case and x["depth"] == 3)
        same = all(a.get(k) == b.get(k) for k in KEYS)
        print(f"  {case}: depth5 {a.get('valid')}件/{len(a.get('views') or [])}视图  "
              f"depth3 {b.get('valid')}件/{len(b.get('views') or [])}视图  一致={same}")
        if not same:
            degraded.append(case)
    print("\n结论:", degraded and f"以下题号受影响 {degraded}" or "max_depth 5→3 不影响取轴与构件数（怀疑撤回）")

    out = REPO / "artifacts" / "depth_probe.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"rows": rows, "degraded": degraded}, ensure_ascii=False, indent=1), "utf-8")
    print("明细:", out.relative_to(REPO).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
