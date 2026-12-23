import sys, re
sys.path.insert(0,"src")
import ezdxf
from cad2bim.views.dxf_utils import get_text_content, get_text_anchor_xy
for c in ("001","002","003","004","005","006","007","008","009","010"):
    doc=ezdxf.readfile(f"data/preliminary/{c}/input/architecture.dxf")
    msp=doc.modelspace()
    hits=[]; nums=[]
    for e in msp.query("TEXT MTEXT"):
        t=(get_text_content(e) or "").strip()
        if "层高" in t or "地上层数" in t: hits.append(t[:30])
        if re.fullmatch(r"\d{1,2}(\.\d{1,2})?\s*[mM]", t): nums.append(t)
    print(f"P{c}: 层高标题{len(hits)} {hits[:3]} | m数{len(nums)} {nums[:6]}")
