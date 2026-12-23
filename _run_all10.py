import json, time
from pathlib import Path

# 未做 editable 安装时也能直接跑（本机 .venv 即未装 cad2bim，
# 照 RUNBOOK 第 1 节 pip install -e . 亦可，此处兜底避免队友卡住）。
import sys

sys.path.insert(0, str(Path(__file__).parent / "src"))

from cad2bim.pipeline_v01 import run_pipeline_v01
res={}
for c in ("001","002","003","004","005","006","007","008","009","010"):
    t=time.time()
    try:
        s=run_pipeline_v01(f"data/preliminary/{c}", f"artifacts/prelim/{c}")
        cc=s["category_counts"]
        res[c]={"cats":cc,"valid":s["verify_readback"]["valid_element_count"],
                "vol":round(s["verify_readback"]["total_watertight_volume_m3"],1),
                "views":s["views_detected"]}
        print(c,"OK",round(time.time()-t),"s",cc,flush=True)
    except Exception as e:
        res[c]={"err":str(e)[:120]}
        print(c,"ERR",str(e)[:120],flush=True)
json.dump(res,open("artifacts/prelim_run.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("DONE")
