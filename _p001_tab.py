import sys, re
sys.path.insert(0,"src")
import ezdxf
from cad2bim.views.dxf_utils import get_text_content, get_text_anchor_xy
doc=ezdxf.readfile("data/preliminary/001/input/architecture.dxf")
msp=doc.modelspace()
for cx,cy in ((225000,301000),(226000,445000)):
    print(f"==== 表区 ({cx//1000},{cy//1000}) ±25m")
    rows=[]
    for e in msp.query("TEXT MTEXT"):
        x,y=get_text_anchor_xy(e)
        if abs(x-cx)<25000 and abs(y-cy)<25000:
            t=(get_text_content(e) or "").strip()
            if t: rows.append((round(y),round(x),t[:40],e.dxf.layer[:12]))
    rows.sort(reverse=True)
    for r in rows[:40]: print("   ",r)
