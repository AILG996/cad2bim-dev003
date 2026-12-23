import sys, math
sys.path.insert(0,"src")
from collections import defaultdict
import ezdxf
from cad2bim.views.dxf_utils import get_text_content, get_text_anchor_xy, get_text_candidate_points
from cad2bim.geo.elevation_extractor import ELEV_TEXT_RE, _collect_axis_circles
from cad2bim.views.plan_splitter import detect_floor_plan_views

def cand_vals(doc):
    circles=_collect_axis_circles(doc); bb=defaultdict(list); S=2000.0
    for cx,cy,r in circles: bb[(int(cx//S),int(cy//S))].append((cx,cy,r))
    vals=defaultdict(int); locs=defaultdict(list)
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
        mm=round(v*1000); vals[mm]+=1
        x,y=get_text_anchor_xy(e); locs[mm].append((round(x),round(y),e.dxf.layer))
    return vals, locs

def best_ap(vals, n):
    """找长度 n 的等差序列（含0），公差 2000-6500"""
    v=sorted(vals)
    if 0 not in vals: return None
    best=None
    for d in range(2000,6501,50):
        seq=[d*i for i in range(n)]
        hits=[s for s in seq if any(abs(s-x)<=60 for x in v)]
        if len(hits)>=n-1:
            score=sum(vals.get(min(v,key=lambda x:abs(x-s)),0) for s in seq)
            if best is None or score>best[0]: best=(score,d,seq,len(hits))
    return best

for case in ("001","002","003","004","005","006","007","008","009","010"):
    doc=ezdxf.readfile(f"data/preliminary/{case}/input/architecture.dxf")
    views=detect_floor_plan_views(doc,"arch")
    phys=sorted({s for v in views if not v.get("is_roof") for s in v.get("storey_ids",[v["view_id"]])})
    n=len(phys)+1
    vals,locs=cand_vals(doc)
    ap=best_ap(vals,n)
    print(f"P{case}: views={[v['view_id'] for v in views]} 需{n}层 候选值{len(vals)} -> {('AP d='+str(ap[1])+' 命中'+str(ap[3])+'/'+str(n)) if ap else 'NO AP'}")
    if ap: print("      ", [round(s/1000,3) for s in ap[2]])
