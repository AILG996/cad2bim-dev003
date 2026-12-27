"""按原图门扇、门窗表、立面和结构截面进行二次复核，所有长度均为世界毫米。"""
from copy import deepcopy
from hashlib import sha256
from collections import Counter
from math import dist,isfinite
import json
from shapely import Polygon,Point,MultiPoint,LineString,box,union_all
from shapely.errors import GEOSException
from .host_relink import outline,handles,WallIndex,check_faces,local_axes,side_of,TOL_MM


def digest_rows(rows):
    return sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def _need(condition,why):
    if not condition:
        raise ValueError(why)


def _only(items,why):
    items=list(items)
    _need(len(items)==1,why+" 候选数 "+str(len(items)))
    return items[0]


def _ring(p):
    return [list(q) for q in p.exterior.coords[:-1]]


def _wall(a,rect,low,high):
    x,y,X,Y=rect.bounds
    t=a["thickness_mm"]
    horiz=abs(Y-y-t)<.01
    _need(high>low and (horiz or abs(X-x-t)<.01) and rect.area>1,"墙带尺寸不符")
    mid=[(x+X)/2,(y+Y)/2]
    line=[[x,mid[1]],[X,mid[1]]] if horiz else [[mid[0],y],[mid[0],Y]]
    a.update(profile_mm=_ring(rect),centerline_mm=line,length_mm=rect.area/t,z_bottom_mm=low,z_top_mm=high)
    if "height_mm" in a:
        a["height_mm"]=high-low
    if "center_mm" in a:
        a["center_mm"]=mid


def _patch_opening(o,gap,z0,z1,floor,category,code,refs,kind):
    """洞口与框体分别存储，保留门扇原靠墙面和上次字段证据。"""
    before=outline(o)
    old=Polygon(o["void_profile_mm"])
    x,y,X,Y=gap.bounds
    w,t=max(X-x,Y-y),min(X-x,Y-y)
    _need(w>t>0 and abs(o["host_thickness_mm"]-t)<.01 and z1>z0>=floor,"洞宽、高度或宿主厚度不符")
    # 仅调沿墙区间，垂直墙面的进出位置沿用原实体。
    a,b,A,B=before.bounds
    profile=box(x,b,X,B) if X-x>Y-y else box(a,y,A,Y)
    _need(gap.buffer(.01).covers(profile) and abs(profile.area/w-o["thickness_mm"])<.01,"原框截面不适用")
    p=o["provenance"]
    p["before_refinement"]=dict(code=p.get("code"),category=o["category"],host=o.get("host_id"),
            profile=_ring(old),z=[o["z_bottom_mm"],o["z_top_mm"]],fields=deepcopy(p.get("field_evidence",{})),
            warnings=o.get("warnings",[]),fallback_reasons=o.get("fallback_reasons",[]))
    p.update(code=code,dim_source=kind,refinement_refs=sorted(set(refs)),evidence_tier="T2_CONSTRAINED")
    o.update(category=category,ifc_class="IfcDoor" if category=="door" else "IfcWindow",
             center_mm=list(gap.centroid.coords[0]),profile_mm=_ring(profile),void_profile_mm=_ring(gap),
             width_mm=w,height_mm=z1-z0,z_bottom_mm=z0,z_top_mm=z1,sill_mm=z0-floor,
             evidence_tier="T2_CONSTRAINED")
    for key,val in [("position",o["center_mm"]),("width_mm",w),("height_mm",z1-z0),("sill_height_mm",z0-floor),
                    ("category",category),("code",code)]:
        p.setdefault("field_evidence",{})[key]=dict(value=val,source=kind,tier="T2",status="verified",
                                                     handles=p["refinement_refs"])
    for obj in (o,p):
        for name in ("warnings","fallback_reasons"):
            if name in obj:
                obj[name]=[v for v in obj[name] if v.removeprefix("fallback:") not in
                           ("opening_dim_fallback","opening_sill_default_900")]


def _link(obj,anchor,other,parts,refs,role):
    p=obj["provenance"]
    old=obj["host_id"]
    wid=anchor["element_id"]
    _need(wid!=other["element_id"] and refs and set(refs)<=handles(anchor),"新宿主侧墙证据失效")
    members=sorted({v["element_id"] for v in [anchor,other,*parts]})
    group=dict(logical_host_id="wall:"+digest_rows([obj["storey_id"],p["view_id"],sorted(refs)])[:20],
               members=members,anchor_role="jamb",clash_ids=[])
    p.setdefault("host_before_relink",dict(host_id=old,field=deepcopy(p["field_evidence"].get("host_wall"))))
    p.update(host_group=group,adjacent_wall_ids=[wid,other["element_id"]])
    obj["host_id"]=wid
    p["field_evidence"]["host_wall"]=dict(value=wid,handles=sorted(refs),status="verified",tier="T2",source=role)
    return dict(id=obj["element_id"],before=old,anchor=wid,handles=sorted(refs),raw_dxf="both_faces",
                revision=role,**group)


def _doors(by,fact):
    oid=fact["id"]
    obj=by[oid]
    prov=obj["provenance"]
    sid=obj["storey_id"]
    _need(sid==fact["storey"] and obj.get("unit")=="mm" and not prov.get("insert_path"),"门洞作用域不适用")
    gap=box(*fact["box"])
    w,t=fact["width"],obj["host_thickness_mm"]
    ends=fact["ends"]
    _need(len(ends)==2 and all(abs(dist(*q)-t)<.01 for q in ends.values())
          and MultiPoint([pt for v in ends.values()for pt in v]).envelope.hausdorff_distance(gap)<.01
          and abs(gap.area-w*t)<.01 and len(set(fact["refs"]))>=5,"门洞端线、门表或厚度证据冲突")
    bottom=fact["floor"]
    top=bottom+fact["height"]
    kind=fact["kind"]
    if kind=="lift":
        _need(obj["category"]=="window" and len(fact["leafs"])==2 and
              all(abs(max(b-a for a,b in zip(Polygon(v).bounds[:2],Polygon(v).bounds[2:]))-w/2)<1 for v in fact["leafs"]),
              "电梯门缺少成对等宽门扇")
        _need(len(fact["refs"])>=7 and abs(obj["sill_mm"]+bottom-obj["z_bottom_mm"])<1,"电梯楼层证据不全")
    else:
        hinge,a,b=fact["arc"]
        leaf=Polygon(fact["leaf"])
        x,y,X,Y=leaf.bounds
        radius=fact["radius"]
        _need(kind=="swing" and obj["category"]=="door" and leaf.buffer(.01).covers(Point(hinge))
              and min(Point(q).distance(gap.boundary)for q in (a,b))<.01
              and abs(radius+min(X-x,Y-y)/2-w)<.01 and abs(max(X-x,Y-y)-radius)<1
              and all(abs(dist(hinge,q)-radius)<1 for q in (a,b)),"门扇与门洞不闭合")
    bands=[r for r in by.values()if r["category"]=="wall" and r["provenance"].get("opening_id")==oid]
    head=_only((z for z in bands if z["provenance"].get("sub_role")=="lintel"),"门头")
    old=Polygon(obj["void_profile_mm"])
    _need(len(bands)==1+int(kind=="lift") and all(outline(v).hausdorff_distance(old)<1 for v in bands)
          and abs(head["z_bottom_mm"]-obj["z_top_mm"])<1 and head["z_top_mm"]>top,"原洞墙带不唯一")
    if kind=="lift":
        sill=_only((z for z in bands if z["provenance"].get("sub_role")=="sill"),"电梯门下墙")
        _need(sill["z_bottom_mm"]==bottom and sill["z_top_mm"]==obj["z_bottom_mm"],"电梯门下墙范围异常")
        del by[sill["element_id"]]
    _patch_opening(obj,gap,bottom,top,bottom,"door",fact["code"],[*fact["refs"],*ends],kind)
    src=sorted(fact["faces"])
    _need(set(src)==handles(head)-handles(obj) and len(src)>=2
          and check_faces(obj,dict(source_handles=src),fact["faces"])=="both_faces","宿主双面线不符")
    _wall(head,gap,top,head["z_top_mm"])
    _,uv,wide,thick=local_axes(obj)
    sides={}
    for wall in list(by.values()):
        if wall["storey_id"]!=sid or wall["category"]!="wall" or wall is head or not wall.get("profile_mm"):
            continue
        q=wall["provenance"]
        if q.get("file")!=prov["file"] or q.get("view_id")!=prov["view_id"] or q.get("insert_path"):
            continue
        side=side_of(wall,outline(wall),uv,wide,thick,obj)
        if side:
            _need(side not in sides,"门洞同侧多墙")
            sides[side]=wall
    if len(sides)==1:
        # 墙交接处的短墙必须由两条原图端线证明，不直接拉长既有墙。
        ext=fact.get("return")
        _need(ext and len(ext["lines"])==2,"缺少另一侧墙段证据 "+oid)
        rect=box(*ext["box"])
        _need(all(LineString(pts).buffer(.01).covers(LineString(line))
                  for pts,line in zip(ext["lines"].values(),ext["segments"])) and
              MultiPoint([v for seg in ext["segments"] for v in seg]).envelope.hausdorff_distance(rect)<.01,
              "补墙超出原图边界")
        other=by[ext["neighbor"]]
        _need(other["storey_id"]==sid and other["category"]=="wall" and outline(other).touches(rect)
              and other["z_bottom_mm"]==bottom and other["z_top_mm"]==head["z_top_mm"],"补墙接头错位")
        add=deepcopy(other)
        add["element_id"]=head["element_id"]+"-JAMB"
        _need(add["element_id"] not in by,"补墙编号重复")
        add["provenance"].update(handle=next(iter(ext["lines"])),handles=list(ext["lines"]),
                                source_detail="measured_jamb_return",source_opening_id=oid)
        _wall(add,rect,bottom,head["z_top_mm"])
        side=side_of(add,rect,uv,wide,thick,obj)
        _need(side and side not in sides,"补墙位置错误")
        for r in by.values():
            if r["category"] not in ("wall","column","door","window") or not r.get("profile_mm"):
                continue
            if min(r["z_top_mm"],head["z_top_mm"])>max(r["z_bottom_mm"],bottom):
                _need(outline(r).intersection(rect).area<.01,"补墙与其他构件重叠 "+r["element_id"])
        by[add["element_id"]]=add
        sides[side]=add
    _need(len(sides)==2,"门洞双侧未闭合")
    anchor=_only((a for a in sides.values() if set(src)<=handles(a)),"原墙双线")
    other=next(v for v in sides.values() if v is not anchor)
    hp=head["provenance"]
    hp.setdefault("source_parent_wall_id",hp.get("parent_wall_id"))
    hp.update(parent_wall_id=anchor["element_id"],resolved_parent_wall_id=anchor["element_id"])
    return _link(obj,anchor,other,[head],src,kind)
