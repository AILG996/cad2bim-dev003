import sys, math, re
sys.path.insert(0,"src")
import numpy as np, ezdxf
from collections import defaultdict, Counter
from cad2bim.views.dxf_utils import get_text_content, get_text_anchor_xy
from cad2bim.geo.elevation_extractor import ELEV_TEXT_RE

FASS = re.compile(r"^(?:[一二三四五六七八九十\d]+)?\s*(?:建)?(?:立面图|剖面图|[AB]-[0-9]+剖面图|1-1剖面图)$|立面|剖面")
for case in ("001","002","003"):
    doc=ezdxf.readfile(f"data/preliminary/{case}/input/architecture.dxf")
    msp=doc.modelspace()
    fas=[]
    for e in msp.query("TEXT MTEXT"):
        t=get_text_content(e) or ""
        if 2<=len(t)<=18 and re.search(r"(立面图|剖面图)",t):
            x,y=get_text_anchor_xy(e); fas.append((t,round(x/1000,1),round(y/1000,1),e.dxf.layer))
    el=[]
    for e in msp.query("TEXT MTEXT"):
        t=get_text_content(e); m=ELEV_TEXT_RE.match(t) if t else None
        if not m: continue
        v=float(m.group(1))
        if -20<=v<=120:
            x,y=get_text_anchor_xy(e); el.append((x,y,v,e.dxf.layer))
    print(f"--- P{case}: 立/剖面题名 {len(fas)} 个, 标高文字 {len(el)}")
    for f in fas[:8]: print("     ",f)
    # 对每个立面标题，检查其附近 60m 窗口内标高列的竖直规整度
    for t,x,y,ly in fas[:6]:
        near=[p for p in el if abs(p[0]-x*1000)<70000 and abs(p[1]-y*1000)<70000]
        if len(near)<4: continue
        xs=[p[0] for p in near]
        # 找最左一簇(立面标高列通常在图左侧)
        near.sort()
        colx=near[0][0]; c=[p for p in near if abs(p[0]-colx)<800]
        vals=sorted(set(round(p[2],3) for p in c))
        ys=[p[1] for p in sorted(c,key=lambda q:q[1])]
        dv=[v for v in vals]; 
        print(f"      @{(x,y)}m {t[:12]:12s} 窗口标高{len(near)} 最左列{len(c)} 值{dv[:8]}")
