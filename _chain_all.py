import sys, math
sys.path.insert(0,"src")
from collections import defaultdict
import ezdxf
from cad2bim.views.dxf_utils import get_text_content, get_text_anchor_xy, get_text_candidate_points
from cad2bim.geo.elevation_extractor import ELEV_TEXT_RE, _collect_axis_circles
from cad2bim.views.plan_splitter import detect_floor_plan_views

def cand(doc):
    circles=_collect_axis_circles(doc); bb=defaultdict(list); S=2000.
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
        x,y=get_text_anchor_xy(e); pts.append((x,y,round(v*1000),e.dxf.layer))
    return pts

for case in ("001","004","005","006","007","008","009","010"):
    doc=ezdxf.readfile(f"data/preliminary/{case}/input/architecture.dxf")
    views=detect_floor_plan_views(doc,"arch")
    phys=sorted({s for v in views if not v.get("is_roof") for s in v.get("storey_ids",[v["view_id"]])})
    n=len(phys)+1
    pts=cand(doc)
    buckets=defaultdict(list)
    for x,y,v,ly in pts: buckets[int(x//3000)].append((y,v,ly))
    chains=[]
    for b,items in buckets.items():
        items.sort()
        run=[items[0]]
        for it in items[1:]:
            dv=it[1]-run[-1][1]
            if 2200<=dv<=6500: run.append(it)
            else:
                if len(run)>=4: chains.append(run)
                run=[it]
        if len(run)>=4: chains.append(run)
    # 只保留含0的链，且长度==n
    good=[c for c in chains if any(abs(it[1])<1 for it in c)]
    print(f"P{case}: n={n} pts={len(pts)} chains={len(chains)} 含0链={len(good)} 长度={[len(c) for c in good][:5]}")
    for c in good[:2]: print("     ", [round(it[1]/1000,2) for it in c[:12]])
