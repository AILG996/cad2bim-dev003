"""端到端跑指定题号（默认 010），打印与 PR 表格同口径的指标，用于单点验证。

跑法： python _run_one.py 010        /  python _run_one.py 010 005
"""

import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from cad2bim.pipeline_v01 import run_pipeline_v01  # noqa: E402

KEYS = ("wall", "column", "beam", "slab", "door", "window", "stair", "railing")

for c in (sys.argv[1:] or ["010"]):
    t = time.time()
    try:
        s = run_pipeline_v01(f"data/preliminary/{c}", f"artifacts/prelim/{c}")
        vr = s.get("verify_readback", {})
        cc = s.get("category_counts", {}) or {}
        print(f"{c} OK {round(time.time()-t)}s views={s.get('views_detected')} "
              f"valid={vr.get('valid_element_count')} vol={round(vr.get('total_watertight_volume_m3') or 0, 1)} "
              f"cats={'/'.join(f'{k}:{cc.get(k, 0)}' for k in KEYS)}", flush=True)
        held = Path(f"artifacts/prelim/{c}/held.json")
        if held.exists():
            h = json.loads(held.read_text(encoding="utf-8"))
            items = h.get("items") or []
            print(f"   held={len(items)} reason_codes="
                  f"{sorted({(i.get('reason_code') or '?') for i in items})[:6]}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"{c} ERR {type(e).__name__}: {str(e)[:200]}", flush=True)
        traceback.print_exc(limit=3)
