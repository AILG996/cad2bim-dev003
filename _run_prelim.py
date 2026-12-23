import json, time, traceback
from pathlib import Path
import sys

# 与 _run_all10.py 同样的兜底：未 editable 安装时也能跑。
sys.path.insert(0, str(Path(__file__).parent / "src"))

from cad2bim.pipeline_v01 import run_pipeline_v01
for c in ("002","003","004","005","006","007","008","009","010"):
    t=time.time()
    try:
        s=run_pipeline_v01(f"data/preliminary/{c}", f"artifacts/prelim/{c}")
        print(c,"OK", round(time.time()-t),"s  cats",s["category_counts"],"valid",s["verify_readback"]["valid_element_count"], flush=True)
    except Exception as e:
        print(c,"ERR",str(e)[:160], flush=True)
