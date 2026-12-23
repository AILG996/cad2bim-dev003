import json, time, traceback
from cad2bim.pipeline_v01 import run_pipeline_v01
for c in ("002","003","004","005","006","007","008","009","010"):
    t=time.time()
    try:
        s=run_pipeline_v01(f"data/preliminary/{c}", f"artifacts/prelim/{c}")
        print(c,"OK", round(time.time()-t),"s  cats",s["category_counts"],"valid",s["verify_readback"]["valid_element_count"], flush=True)
    except Exception as e:
        print(c,"ERR",str(e)[:160], flush=True)
