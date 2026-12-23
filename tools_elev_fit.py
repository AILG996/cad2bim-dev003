import sys, math
sys.path.insert(0,"src")
from collections import defaultdict
import numpy as np, ezdxf
from cad2bim.views.dxf_utils import get_text_content, get_text_anchor_xy, get_text_candidate_points
from cad2bim.geo.elevation_extractor import ELEV_TEXT_RE, _collect_axis_circles

def cols_of(path):
    doc=ezdxf.readfile(path); circles=_collect_axis_circles(doc)
    bb=defaultdict(list); S=2000.0
    for cx,cy,r in circles: bb[(int(cx//S),int(cy//S))].append((cx,cy,r))
    pts=[]
    for e in doc.modelspace().query("TEXT MTEXT"):
        t=get_text_content(e); m=ELEV_TEXT_RE.match(t) if t else None
        if not m: continue
        v=float(m.group(1))
        if not -20<=v<=120: continue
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
        x,y=get_text_anchor_xy(e); pts.append((x,y,v,e.dxf.layer))
    pts.sort()
    out=[]
    for p in pts:
        if not out or abs(p[0]-out[-1][0][0])>800: out.append([p])
        else: out[-1].append(p)
    return out,len(pts)

for case in ("001","002","003","004","009"):
    cols,n=cols_of(f"data/preliminary/{case}/input/architecture.dxf")
    hits=[]
    for col in cols:
        if len(col)<4: continue
        col=sorted(col,key=lambda p:p[1])
        zs=np.array([c[2] for c in col]); ys=np.array([c[1] for c in col])
        A=np.vstack([zs*1000.0,np.ones_like(zs)]).T
        k,y0=np.linalg.lstsq(A,ys,rcond=None)[0]
        if not (0.002<abs(k)<0.06): continue
        resid=np.abs(ys-(A@np.array([k,y0])))
        good=int((resid<=150).sum())
        if good>=max(4,0.6*len(col)): hits.append((good,len(col),round(abs(k),5),col[0][3][:16]))
    hits.sort(reverse=True)
    print(f"P{case}: 标高文字{n} 候选列{len(cols)} 拟合达标{len(hits)} top:{hits[:4]}")
