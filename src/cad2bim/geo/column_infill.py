"""只裁掉已被明示结构柱完整占据的洞顶补墙端部。传入世界毫米坐标的跨图复核记录。"""
from copy import deepcopy
from math import dist,isfinite

from shapely import Polygon
from shapely.errors import GEOSException

from .host_relink import TOL_MM,check_faces,detail,handles,local_axes,outline,side_of
from .opening_lineage import reconcile_infill


def _require(ok,reason):
    if not ok:
        raise ValueError(reason)


def _resolve(by,r):
    b,o,c=(by[r[k]] for k in ("band","opening","column"))
    parent=by[o["host_id"]]
    bp,op,cp=(v["provenance"] for v in (b,o,c))
    _require(b["category"]==parent["category"]=="wall" and o["category"] in ("window","door")
             and c["category"]=="column" and detail(b)=="opening_infill_wall" and bp.get("sub_role")=="lintel"
             and bp.get("parent_wall_id")==o["host_id"] and bp.get("opening_id")
             and c.get("evidence_tier")=="T1_EXPLICIT" and detail(c)=="column_contour","构件角色或来源不符")
    for e in (b,o,parent,c):
        p=e["provenance"]
        _require(e.get("unit")=="mm" and e["storey_id"]==b["storey_id"]
                 and e.get("geometry_type")=="vertical_extrusion" and not e.get("holes_mm")
                 and not p.get("insert_path") and e["z_top_mm"]>e["z_bottom_mm"],"楼层、单位、块路径或高度不符")
        if e is not c:
            _require(p["file"]==r["plan_file"] and p["view_id"]==r["plan_view"],"平面视图不匹配")
    raw=r["raw_column"]
    _require(cp["file"]==r["struct_file"] and cp["file"]!=op["file"] and cp["view_id"]==raw["view"]
             and handles(c)=={raw["handle"]} and raw["handle"] not in raw["anchors"]
             and len(set(raw["anchors"]))>=3,"柱视图或定位参照不足")
    _require(handles(o)=={r["plan_handle"]} and handles(b)==handles(parent)|handles(o)
             and handles(parent)==set(r["faces"]) and len(handles(parent))>=2
             and check_faces(o,{"source_handles":list(r["faces"])},r["faces"])=="both_faces","门窗或宿主双面线不吻合")
    gap,uv,w,t=local_axes(o)
    band,col=outline(b),outline(c)
    measured=Polygon(raw["points"])
    _require(all(q.is_valid and q.area>1 and q.minimum_rotated_rectangle.symmetric_difference(q).area<.01
                 for q in (band,col,measured)) and col.hausdorff_distance(measured)<=TOL_MM,"结构柱原始截面或墙带形状不符")
    xy=gap.centroid.coords[0]
    a=r["axis"]
    end=[xy[i]+a[i]*w/2 for i in range(2)]
    u,v=uv(end)
    _require(all(isfinite(x) for x in [*a,*r["center"],r["width"],b["thickness_mm"],b["length_mm"]])
             and dist(xy,r["center"])<=TOL_MM and abs(w-r["width"])<=TOL_MM
             and abs(v)<=TOL_MM and abs(abs(u)-w/2)<=TOL_MM and abs(b["thickness_mm"]-t)<=TOL_MM
             and abs(band.area-b["length_mm"]*t)<.01 and abs(b["z_bottom_mm"]-o["z_top_mm"])<=TOL_MM
             and side_of(parent,outline(parent),uv,w,t,o) is not None,"门窗定位、方向、厚度或标高不符")
    _require(c["z_bottom_mm"]<=b["z_bottom_mm"] and c["z_top_mm"]>=b["z_top_mm"]
             and gap.intersection(col).area<.01 and gap.difference(band).area<.01,"柱截面入洞、柱高不足或墙带偏位")
    extra=band.difference(gap)
    _require(extra.geom_type=="Polygon" and extra.area>1 and
             extra.symmetric_difference(band.intersection(col)).area<.01
             and band.union(col).symmetric_difference(gap.union(col)).area<.01,
             "柱未完整占据一侧超长段或裁剪造成空隙")
    for v in by.values():
        if v is c or v["category"]!="column" or not v.get("profile_mm"):
            continue
        if (min(v["z_top_mm"],b["z_top_mm"])>max(v["z_bottom_mm"],b["z_bottom_mm"])
                and outline(v).intersection(band).area>.01):
            raise ValueError("同一处有其他柱相交")
    b["provenance"]["before_column_trim"]={k:deepcopy(b[k]) for k in
           ("profile_mm","length_mm","centerline_mm","center_mm") if k in b}
    b["provenance"]["trim_column_id"]=c["element_id"]
    b["provenance"]["trim_column_handle"]=raw["handle"]
    b.update(profile_mm=[list(p) for p in gap.exterior.coords[:-1]],length_mm=w)
    if "center_mm" in b:
        b["center_mm"]=list(xy)
    if "centerline_mm" in b:
        pts=list(gap.exterior.coords)
        mid=[[(i+j)/2 for i,j in zip(x,y)] for x,y in zip(pts,pts[1:]) if abs(dist(x,y)-t)<=TOL_MM]
        _require(len(mid)==2,"墙带轴线不唯一")
        if dist(mid[0],b["centerline_mm"][0])>dist(mid[1],b["centerline_mm"][0]):
            mid.reverse()
        b["centerline_mm"]=mid
    return dict(band=b["element_id"],opening=o["element_id"],column=c["element_id"],
                shortened_mm=extra.area/t,removed_m3=extra.area*(b["z_top_mm"]-b["z_bottom_mm"])/1e9)


def trim_column_overlaps(elements,facts):
    """整批验证后返回副本。不改柱、门窗、净宽及楼层标高。缺证、冲突或重复执行回退原状。"""
    work=deepcopy(elements)
    try:
        by={v["element_id"]:v for v in work}
        _require(len(by)==len(work),"构件编号冲突")
        edits=[_resolve(by,r) for r in facts]
        _require(bool(edits),"没有经过复核的裁剪记录")
        _,report=reconcile_infill(work)
        valid={(t["band"],t["opening"]) for t in report["links"] if not t["partial"]}
        _require(all((e["band"],e["opening"]) in valid for e in edits),"切分后洞口所属关系冲突")
        return work,dict(status="trimmed",edits=edits,removed_m3=round(sum(x["removed_m3"] for x in edits),8))
    except (TypeError,KeyError,IndexError,ValueError,GEOSException) as exc:
        return deepcopy(elements),dict(status="rollback",edits=[],reason=str(exc))
