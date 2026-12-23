"""逐题跑 prelim 10 题，每题完成即打印，产物各自落盘可断点续跑。"""

import json
import sys
import time
from pathlib import Path

from cad2bim.pipeline_v01 import run_pipeline_v01

cases = sys.argv[1:] or ["001", "002", "003", "004", "005", "006", "007", "008", "009", "010"]
for c in cases:
    out = Path(f"artifacts/prelim/{c}")
    t = time.time()
    try:
        s = run_pipeline_v01(f"data/preliminary/{c}", str(out))
        cc = s["category_counts"]
        print(
            f"RESULT {c} OK {round(time.time()-t)}s valid={s['verify_readback']['valid_element_count']} "
            f"vol={round(s['verify_readback']['total_watertight_volume_m3'],1)} "
            f"elev={s.get('elevation_source')} views={len(s['views_detected'])} "
            f"cats={json.dumps(cc)}",
            flush=True,
        )
    except Exception as e:  # noqa: BLE001
        print(f"RESULT {c} ERR {type(e).__name__}: {str(e)[:150]}", flush=True)

print("ALLDONE", flush=True)
