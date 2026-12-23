import sys, math
sys.path.insert(0,"src")
from collections import defaultdict
import ezdxf
from cad2bim.views.dxf_utils import get_text_content, get_text_anchor_xy, get_text_candidate_points
from cad2bim.geo.elevation_extractor import ELEV_TEXT_RE, _collect_axis_circles

def dump(case):
    doc=ezdxf.readfile(f"data/preliminary/{case}/input/architecture.dxf")
    circles=_collect_axis_circles(doc); bb=defaultdict(list); S=2000.
    for cx,cy,r in circles: bb[(int(cx//S),int(cy//S))].append((cx,cy,r))
    v=defaultdict(lambda: {"n":0,"layers":defaultdict(int)})
    for e in doc.modelspace().query("TEXT MTEXT"):
        t=get_text_content(e); m=ELEV_TEXT_RE.match(t) if t else None
        if not m: continue
        val=float(m.group(1))
        if not -20<=val<=120: continue
        lu=e.dxf.layer.upper()
        if "." not in m.group(1) and not any(k in lu for k in ("ELEV","LEVL")) and "标高" not in e.dxf.layer: continue
        inside=False
        for px,py in get_text_candidate_points(e):
            for dx in(-1,0,1):
                for dy in(-1,0,1):
                    for cx,cy,r in bb.get((int(px//S)+dx,int(py//S)+dy),()):
                        if math.hypot(px-cx,py-cy)<=r*1.15: inside=True
            if inside: break
        if inside: continue
        mm=round(val*1000); v[mm]["n"]+=1; v[mm]["layers"][e.dxf.layer]+=1
    print(f"==== P{case} 高频候选 (top20 by n)")
    for mm,d in sorted(v.items(), key=lambda kv:-kv[1]["n"])[:20]:
        print(f"  {mm/1000:8.3f}  n={d['n']:3d}  {dict(d['layers'])}")

for c in ("002","001"): dump(c)
