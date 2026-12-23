import sys, math
sys.path.insert(0,"src")
from collections import defaultdict
import ezdxf
from cad2bim.views.dxf_utils import get_text_content, get_text_anchor_xy, get_text_candidate_points
from cad2bim.geo.elevation_extractor import ELEV_TEXT_RE, _collect_axis_circles

doc=ezdxf.readfile("data/preliminary/001/input/architecture.dxf")
pts=[]
for e in doc.modelspace().query("TEXT MTEXT"):
    t=get_text_content(e); m=ELEV_TEXT_RE.match(t) if t else None
    if not m: continue
    v=float(m.group(1))
    if -20<=v<=120 and ("." in m.group(1) or "ELEV" in e.dxf.layer.upper()):
        x,y=get_text_anchor_xy(e); pts.append((v,x,y,e.dxf.layer))
print("total",len(pts))
# 找 3.6 / 7.2 / 10.8 / 14.4 / 18.0 那些
for v in (3.6,7.2,10.8,14.4,18.0,14.2,18.35,13.24,13.7,3.25):
    hits=[(round(x/1000,1),round(y/1000,1),ly[:18]) for vv,x,y,ly in pts if abs(vv-v)<0.005]
    print(f"{v}: n={len(hits)} {hits[:6]}")
# 看所有 y 值大的地方（可能剖面图在下面）
ys=[(y,round(v,2),round(x/1000,1),ly[:14]) for v,x,y,ly in pts]
ys.sort()
print("最下面10个:",ys[:10])
print("最上面10个:",ys[-10:])
