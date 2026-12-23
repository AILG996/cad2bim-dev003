"""重跑指定题并汇报墙/柱/梁数与 inferred 框尺寸。"""

import json
import sys
import time
from pathlib import Path

from cad2bim.pipeline_v01 import run_pipeline_v01

for c in sys.argv[1:]:
    t0 = time.time()
    try:
        s = run_pipeline_v01(f"data/preliminary/{c}", f"artifacts/prelim/{c}")
        cc = s["category_counts"]
        v = json.loads(Path(f"artifacts/prelim/{c}/views.json").read_text(encoding="utf-8"))
        sizes = [
            f"{x['view_id']}:{round(x['width_mm'] / 1000)}x{round(x['height_mm'] / 1000)}m"
            + ("*" if str(x.get("frame_layer", "")).startswith("inferred") else "")
            for x in v
        ]
        print(
            f"RESULT {c} OK {round(time.time()-t0)}s valid={s['verify_readback']['valid_element_count']} "
            f"wall={cc.get('wall')} col={cc.get('column')} beam={cc.get('beam')} "
            f"stair={cc.get('stair')} door={cc.get('door')} win={cc.get('window')} "
            f"slab={cc.get('slab')} rail={cc.get('railing')}",
            flush=True,
        )
        print(f"       frames {' '.join(sizes)}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"RESULT {c} ERR {type(e).__name__}: {str(e)[:130]}", flush=True)
