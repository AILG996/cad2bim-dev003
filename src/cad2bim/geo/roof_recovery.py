"""屋顶层双面墙、出屋面房间、上翻梁和楼梯洞的联合闭合。仅处理已配准的正交证据。"""
from copy import deepcopy
from math import isfinite, pi

from shapely import Polygon, box, union_all
from shapely.errors import GEOSException

from .host_relink import outline
from .revision_joint import need,only,set_z


def recover_roof(elements,facts):
    """不得在生产链静默忽略 held。门与柱冲突时只保留原层柱，不向上推断冲突柱。"""
    try:
        return _recover(deepcopy(elements),facts)
    except (ValueError,TypeError,KeyError,IndexError,GEOSException) as e:
        return deepcopy(elements),dict(status="rollback",reason=str(e),held=[])


def _recover(rows,f):
    sid=f["sid"]
    by={e["element_id"]:e for e in rows}
    need(len(by)==len(rows),"重复编号")
    room=box(*f["room"])
    x0,y0,x1,y1=room.bounds
    t=f["thickness"]
    inner=room.buffer(-t,join_style=2)
    base,roof,pt=f["base"],f["roof_z"],f["top"]
    thickness=f["roof_thickness"]
    parapet=Polygon(f["parapet"])
    hole=box(*f["stair_hole"])
    need(all(isfinite(z) for z in (t,base,roof,pt,thickness,f["top_beam"])) and
         base<f["threshold"]<f["header"]<f["soffit"]<roof<=pt<=f["top_beam"] and
         thickness>1 and t>1 and f["arch_refs"] and f["struct_refs"],"屋面标高或证据不完整")
    need(room.is_valid and inner.area>0 and inner.buffer(1).covers(hole) and
         parapet.is_valid and parapet.intersection(room).area<.1 and
         abs(parapet.boundary.intersection(room.boundary).length-2*t)<1,
         "女儿墙必须在房间两端收口，楼梯洞须在房间内部")
    need(abs(f["soffit"]-f["header"]-f["gap"])<1 and f["gap"]>0,"门头净距冲突")
    cap=only((r for r in rows if r.get("predefined_type")=="ROOF" and r["storey_id"]==sid
              and r["z_top_mm"]==base and outline(r).contains(hole)),"主屋面板")
    need(outline(cap).buffer(1).covers(room) and not hole.is_empty,"小屋面投影超出主屋面")
    need(any(e["category"]=="stair" and e.get("profile_mm") and outline(e).intersects(hole)
             and e["z_top_mm"]>cap["z_bottom_mm"] for e in rows),"缺少对应上行梯段")
    walls=[by[i] for i in f["wall_ids"]]
    need(walls and all(w["category"]=="wall" and w["unit"]=="mm" and w["storey_id"]==sid and
         w["z_bottom_mm"]==base and room.buffer(1).covers(outline(w)) for w in walls),"屋顶墙组不一致")
    changes=[cap["element_id"]]
    added=[]
    held=[]
    refs={"architectural":list(f["arch_refs"]),"structural":list(f["struct_refs"])}
    def change(e):
        e["provenance"]["roof_revision"]=dict(refs,previous_top_mm=e["z_top_mm"])
        changes.append(e["element_id"])
    cap.setdefault("holes_mm",[]).append([list(q) for q in hole.exterior.coords[:-1]])
    need(outline(cap).is_valid,"楼梯洞与原有内环冲突")
    cap["provenance"]["stair_hole_refs"]=list(f["struct_refs"])
    def new(name,cat,poly,lo,hi,handles=None,**fields):
        ident=sid+"-R1-"+name
        need(ident not in by and poly.is_valid and poly.area>1 and not poly.interiors and hi-lo>1,
             "编号冲突或退化构件 "+ident)
        structural=cat in ("column","beam","slab")
        handles=handles or f["struct_refs" if structural else "arch_refs"]
        p=dict(file="structure.dxf" if structural else "architecture.dxf",view_id=sid,handles=list(handles),
               handle=handles[0],insert_path=[],source_type="computed",source_detail="roof_coordination",
               roof_revision=refs,evidence_tier="T2_CONSTRAINED",fallback_reasons=[])
        obj=dict(element_id=ident,category=cat,ifc_class="Ifc"+cat.capitalize(),storey_id=sid,
                 storey_name=cap["storey_name"],geometry_type="vertical_extrusion",unit="mm",
                 profile_mm=[list(q) for q in poly.exterior.coords[:-1]],z_bottom_mm=lo,z_top_mm=hi,
                 host_id=None,parent_id=None,predefined_type=None,provenance=p,
                 evidence_tier="T2_CONSTRAINED",fallback_reasons=[],warnings=[])
        obj.update(fields)
        added.append(ident)
        by[ident]=obj
        rows.append(obj)
        return obj

    ring=new("PARAPET","wall",parapet,base,pt,thickness_mm=t,length_mm=parapet.area/t)
    # 高度由引线定位的各梁独立控制，竖向边梁在横梁内侧收口。
    beams=[]
    for name,s in sorted(f["specs"].items()):
        lo,hi=s["edges"]
        need(abs(hi-lo-s["width"])<1 and s["faces"] and s["leader"],"梁截面证据不一致")
        poly=box(lo,y0+t,hi,y1-t) if s["vertical"] else box(x0,lo,x1,hi)
        if not s["vertical"] and y0+t<=lo and hi<=y1-t:
            poly=poly.intersection(inner)
        need(room.covers(poly),"梁在房间之外")
        obj=new(name,"beam",poly,s["top"]-s["depth"],s["top"],[s["handle"],*s["faces"],s["leader"]],
                width_mm=s["width"],height_mm=s["depth"])
        obj["provenance"]["label"]=name
        beams.append(obj)
    def above(poly):
        return only([b for b in beams if outline(b).buffer(1).covers(poly)],"墙上梁")
    perimeter=[b for b in beams if outline(b).intersection(inner).area<1]
    need(union_all([outline(b) for b in perimeter]).symmetric_difference(room.difference(inner)).area<1,
         "围梁闭合失败")
    for b in perimeter:
        if b["z_top_mm"]<pt:
            new("RIM-"+b["element_id"],"wall",outline(b),b["z_top_mm"],pt,thickness_mm=t)
    slab=new("UPPER","slab",inner,roof-thickness,roof,predefined_type="ROOF",thickness_mm=thickness)
    for w in walls:
        beam=above(outline(w))
        need(w["z_top_mm"]<=beam["z_bottom_mm"],"不可削减已有明标墙高")
        change(w)
        set_z(w,base,beam["z_bottom_mm"])
    opens=[box(*o["box"]) for o in f["openings"]]
    existing=union_all([outline(w) for w in walls]+opens)
    missing=room.difference(inner).difference(existing)
    if not missing.is_empty:
        for n,p in enumerate(getattr(missing,"geoms",[missing])):
            need(abs(p.area-t*t)<1 and p.equals(p.envelope),"墙角以外有未定位缺口")
            new("RETURN-"+str(n),"wall",p,base,above(p)["z_bottom_mm"],thickness_mm=t,length_mm=t)
    exit_door=only([o for o in f["openings"] if o["is_exit"]],"屋面出口")
    need(exit_door["bottom"]==f["threshold"] and exit_door["height"]+f["threshold"]==f["header"],
         "门洞尺寸链不闭合")
    openings=[]
    for o,poly in zip(f["openings"],opens):
        beam=above(poly)
        bot=o["bottom"]
        head=bot+o["height"]
        btm=beam["z_bottom_mm"]
        if o["is_exit"]:
            need(btm==f["soffit"] and beam["z_top_mm"]==f["top_beam"],"上翻梁与出口不符")
        need(base<=bot<head<=btm and all(poly.intersection(outline(w)).area<.01 for w in walls),
             "洞口与梁墙冲突")
        x,y,X,Y=poly.bounds
        w=max(X-x,Y-y)
        near=[e for e in walls if outline(e).distance(poly)<1 and outline(e).boundary.intersection(poly.boundary).length>=t-1]
        need(len(near)==2 and abs(min(X-x,Y-y)-t)<1,"屋面门窗洞边不完整")
        code=o["mark"]
        obj=new(code,"window" if code.startswith("C") else "door",poly,bot,head,o["refs"],host_id=near[0]["element_id"],
                width_mm=w,height_mm=head-bot,sill_mm=bot-base,thickness_mm=t,host_thickness_mm=t,
                void_profile_mm=[list(p) for p in poly.exterior.coords[:-1]],angle_rad=(0 if X-x>Y-y else pi/2),
                center_mm=list(poly.centroid.coords[0]))
        obj["provenance"].update(code=code,adjacent_wall_ids=[q["element_id"] for q in near],field_evidence={
            "host_wall":dict(value=obj["host_id"],status="verified",source="roof_plan_jamb_pair",tier="T2")})
        openings.append(obj["element_id"])
        for key,z0,z1 in (("SILL",base,bot),("HEAD",head,btm)):
            if z1-z0>1:
                band=new(key+"-"+code,"wall",poly,z0,z1,o["refs"],thickness_mm=t,length_mm=w)
                band["provenance"]["opening_id"]=obj["element_id"]
    # 结构图柱与本层建筑门洞确有重合时不推断移柱、切柱或缩门。既有下层柱完全保留。
    existing_columns=[e for e in rows if e["category"]=="column" and e["storey_id"]==sid]
    for c in existing_columns:
        if room.covers(outline(c)):
            stop=above(outline(c))["z_bottom_mm"]
            need(c["z_bottom_mm"]==base and c["z_top_mm"]<=stop,"存量屋面构造柱标高异常")
            change(c)
            set_z(c,base,stop)
    for j,bounds in enumerate(f["columns"]):
        p=box(*bounds)
        below=only([c for c in rows if c["category"]=="column" and c["z_top_mm"]==base and
                    p.hausdorff_distance(outline(c))<1],"下层结构柱")
        conflict=[(k,outline(by[k]).intersection(p)) for k in openings if outline(by[k]).intersection(p).area>.1]
        if conflict:
            held.append(dict(reason="柱截面侵入洞口，暂缓延伸该柱并保留原层柱",lower_column=below["element_id"],
                             footprint_mm=bounds,conflicts=[dict(opening=k,intersection_mm=list(q.bounds))
                                                           for k,q in conflict]))
            continue
        height=max(b["z_top_mm"] for b in beams if outline(b).intersection(p).area>1)
        new("COLUMN-"+str(j+1),"column",p,base,height)
    for name in openings:
        o=by[name]
        for e in rows:
            if e["category"] not in ("wall","column","beam","slab") or not e.get("profile_mm"):
                continue
            if min(o["z_top_mm"],e["z_top_mm"])-max(o["z_bottom_mm"],e["z_bottom_mm"])>1:
                need(outline(e).intersection(outline(o)).area<1,"屋面洞口被堵 "+e["element_id"])
    return rows,dict(status="review" if held else "rebuilt",held=held,changed=changes,added=added,openings=openings,
                     primary=cap["element_id"],upper=slab["element_id"],parapet=ring["element_id"],
                     upstand=above(box(*exit_door["box"]))["element_id"],
                     stair_hole_mm=list(hole.bounds),roof_projection_mm=list(room.bounds))
