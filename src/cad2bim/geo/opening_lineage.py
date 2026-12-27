"""门窗最终编号与分段墙原始编号的可逆映射，禁止按编号后缀或最近距离猜测。"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from math import isfinite

from shapely import Polygon, STRtree
from shapely.errors import GEOSException

from .host_relink import TOL_MM, detail, handles, local_axes, outline


def _scope(e):
    p=e["provenance"]
    return (e["storey_id"],p.get("file"),p.get("view_id"),tuple(p.get("insert_path") or ()))


def _candidate(band, poly, opening, gap, role):
    if (opening.get("unit")!="mm" or band.get("unit")!="mm" or
        _scope(band)!=_scope(opening) or not all(_scope(opening)[:3])):
        return False
    if not handles(opening) or not handles(opening)<=handles(band):
        return False
    if not gap.is_valid or not poly.is_valid or poly.area<=1 or gap.area<=1 or poly.interiors or gap.interiors:
        return False
    if role=="sill":
        z=band["z_top_mm"]-opening["z_bottom_mm"]
    elif role=="lintel":
        z=band["z_bottom_mm"]-opening["z_top_mm"]
    else:
        return False
    values=[band["z_top_mm"]-band["z_bottom_mm"],opening["z_top_mm"]-opening["z_bottom_mm"],
            band["thickness_mm"],opening["host_thickness_mm"]]
    if not all(isfinite(v) and v>TOL_MM for v in values) or not isfinite(z) or abs(z)>TOL_MM:
        return False
    if abs(values[2]-values[3])>TOL_MM or not gap.buffer(TOL_MM).covers(poly):
        return False
    if gap.hausdorff_distance(poly)<=TOL_MM and poly.buffer(TOL_MM).covers(gap):
        return True
    # 洞口长于单条墙带时，仅在全厚矩形子区间内建立所属关系，不填补其余空隙。
    _,project,width,t=local_axes(opening)
    u,v=zip(*(project(q) for q in poly.exterior.coords))
    a,b=min(u),max(u)
    return (a>=-width/2-TOL_MM and b<=width/2+TOL_MM and b-a>TOL_MM
            and abs(min(v)+t/2)<=TOL_MM and abs(max(v)-t/2)<=TOL_MM
            and abs(poly.area-(b-a)*t)<=(b-a)*TOL_MM and
            poly.minimum_rotated_rectangle.symmetric_difference(poly).area<.1)


def _template(destinations,by):
    """同一标准层的多副本必须来自同一图、同一组图元，平面一致，每层恰有一个对象。"""
    openings=[by[k] for k in sorted(destinations)]
    if len(openings)==1:
        return True
    first=openings[0]
    if len({v["storey_id"] for v in openings})!=len(openings):
        return False
    return all(_scope(v)[1:]==_scope(first)[1:] and v["category"]==first["category"]
               and handles(v)==handles(first) and v["provenance"].get("code")==first["provenance"].get("code")
               and Polygon(first["void_profile_mm"]).hausdorff_distance(Polygon(v["void_profile_mm"]))<=TOL_MM
               for v in openings[1:])


def reconcile_infill(elements):
    """仅重建墙带指向门窗的关系。旧编号单独保留。未核实的墙父项一律不写新编号。"""
    by={e["element_id"]:e for e in elements}
    if len(by)!=len(elements):
        raise ValueError("构件编号重复，无法建立可逆映射")
    work=deepcopy(elements)
    openings=[]
    polygons=[]
    for e in elements:
        if (e["category"] not in ("window","door") or not e.get("void_profile_mm") or
                e.get("ifc_class")=="IfcCurtainWall"):
            continue
        try:
            poly=Polygon(e["void_profile_mm"])
            if poly.is_valid and poly.area>1:
                polygons.append(poly)
                openings.append(e)
        except (TypeError,ValueError,GEOSException):
            continue
    tree=STRtree(polygons)
    proposed=[]
    held=[]
    observed=defaultdict(set)
    intervals=defaultdict(list)
    for band in work:
        if band["category"]!="wall" or detail(band)!="opening_infill_wall":
            continue
        p=band["provenance"]
        old=p.get("source_opening_id") or p.get("opening_id")
        role=p.get("sub_role")
        ident=band["element_id"]
        if not old or role not in ("sill","lintel"):
            held.append(dict(band=ident,old=old,reason="缺少原始门窗编号或墙带角色"))
            continue
        try:
            poly=outline(band)
            candidates=[openings[i] for i in tree.query(poly.buffer(TOL_MM))
                        if _candidate(band,poly,openings[i],polygons[i],role)]
        except (TypeError,ValueError,KeyError,GEOSException):
            candidates=[]
        if len(candidates)!=1:
            held.append(dict(band=ident,old=old,reason="作用域、图元、轮廓和竖向接触未唯一闭合",
                             count=len(candidates)))
            continue
        target=candidates[0]["element_id"]
        observed[old].add(target)
        intervals[target,role].append(poly)
        proposed.append((band,old,target,role))
    edges=defaultdict(list)
    duplicates={key for key,parts in intervals.items() if
                any(p.intersection(r).area>.01 for i,p in enumerate(parts) for r in parts[i+1:])}
    ambiguous={src for src,dest in observed.items() if not _template(dest,by)}
    linked=[]
    for band,old,target,role in proposed:
        ident=band["element_id"]
        p=band["provenance"]
        if ((old in by and old!=target) or old in ambiguous or
                (target,role) in duplicates or p.get("opening_id") not in (old,target)):
            held.append(dict(band=ident,old=old,reason="原编号发生复用、冲突或同侧多条墙带"))
            continue
        o=by[target]
        was=p.get("opening_id")
        p.setdefault("source_opening_id",old)
        p["opening_id"]=target
        if old!=target:
            edges[old].append(ident)
        # 墙段合并后原父墙可能已不存在。旧编号只留作来源，不用单个窗顶带充当自己的父件。
        host=o.get("host_id")
        group=o["provenance"].get("host_group") or {}
        if (host in by and host!=ident and by[host]["category"]=="wall" and
                _scope(by[host])==_scope(o) and not group.get("clash_ids") and
                group.get("anchor_role") in ("jamb","paired_jamb") and ident in group.get("members",[]) and
                host in group.get("members",[]) and outline(by[host]).distance(outline(band))<=TOL_MM and
                (handles(band)&handles(by[host]))-handles(o)):
            p["resolved_parent_wall_id"]=host
        else:
            p.pop("resolved_parent_wall_id",None)
        linked.append(dict(band=ident,old=old,opening=target,role=role,
                           changed=was!=target,confirmed_parent=p.get("resolved_parent_wall_id"),
                           partial=outline(band).hausdorff_distance(Polygon(o["void_profile_mm"]))>TOL_MM))
    # 不把远端墙到邻墙的改绑伪装成同一构件的重命名。只导出已消失的门窗旧号。
    mappings=[]
    blocked={h["old"] for h in held}
    for src,ids in sorted(edges.items()):
        if src in blocked:
            continue
        dest=sorted(observed[src])
        mappings.append(dict(old_id=src,new_ids=dest,reason="final_opening_renumber",
                             handles=sorted(handles(by[dest[0]])),band_ids=sorted(ids)))
    return work,dict(links=linked,held=held,lineage=mappings,
                     summary=dict(bands=len(linked)+len(held),verified=len(linked),held=len(held),
                                  corrected=sum(t["changed"] for t in linked),renumbered=len(mappings),
                                  confirmed_parents=sum(bool(t["confirmed_parent"]) for t in linked),
                                  partial=sum(t["partial"] for t in linked),
                                  repeated_floor=sum(len(t["new_ids"])>1 for t in mappings)))


def append_lineage(graph,report):
    """向反重力传入的证据图追加可证旧号映射。先检查冲突，重复提交不增加边。"""
    pending=[]
    known=defaultdict(set)
    for record in graph.lineage_edges.values():
        known[record["old_id"]].update(record["new_ids"])
    for r in report["lineage"]:
        src=r["old_id"]
        dest=r["new_ids"]
        if (not src or not dest or len(set(dest))!=len(dest or []) or src in dest or src in graph.instances
                or any(k not in graph.instances or graph.instances[k].get("category") not in ("door","window")
                       for k in dest)
                or (known[src] and known[src]!=set(dest)) or any(known.get(k) for k in dest)):
            raise ValueError("原有图谱与本次门窗编号关系冲突")
        if not known[src]:
            pending.append(r)
            known[src].update(dest)
    updated=deepcopy(graph)
    for r in pending:
        updated.record_lineage(r["old_id"],r["new_ids"],reason=r["reason"],handles=r["handles"])
    return updated


def sync_relations(graph,elements,report,traces):
    """针对同一批次、同一几何的图谱副本更新宿主及门窗旧号。几何变化后应重新建图。"""
    by={e["element_id"]:e for e in elements}
    if len(by)!=len(elements) or set(graph.instances)!=set(by):
        raise ValueError("必须提供同批构件和图谱")
    for row in report["links"]:
        p=by[row["band"]]["provenance"]
        if (p.get("opening_id")!=row["opening"] or p.get("source_opening_id")!=row["old"]
                or p.get("sub_role")!=row["role"]):
            raise ValueError("墙带已被其他版本修改")
    for row in report["lineage"]:
        if any(handles(by[k])!=set(row["handles"]) for k in row["new_ids"]):
            raise ValueError("门窗句柄不匹配")
    updated=append_lineage(graph,report)
    active=defaultdict(list)
    for rel in updated.relations.values():
        if rel["kind"]=="hosted_by" and rel.get("status")=="active":
            active[rel["src_id"]].append(rel)
    changes={t["element_id"]:t for t in traces if t["status"]=="relink"}
    for k,obj in by.items():
        inst=updated.instances[k]
        if inst.get("category")!=obj["category"] or inst.get("storey_id")!=obj["storey_id"]:
            raise ValueError("构件与图谱的类型或楼层冲突")
        if obj["category"] not in ("window","door"):
            continue
        rows=active.get(k,[])
        if len(rows)>1 or (rows and rows[0]["dst_id"]!=inst.get("host_id")):
            raise ValueError("已有宿主边重复或与实例冲突")
        target=obj.get("host_id")
        if inst.get("host_id")==target:
            continue
        tr=changes.get(k)
        field=obj["provenance"].get("field_evidence",{}).get("host_wall",{})
        if (not tr or not rows or tr.get("preview") or tr.get("clash_ids")
                or tr.get("raw_dxf") not in ("both_faces","double_leaf_faces")
                or tr["previous_host"]!=inst.get("host_id") or tr["anchor"]!=target
                or target not in by or by[target]["category"]!="wall" or by[target]["storey_id"]!=obj["storey_id"]
                or field.get("status")!="verified" or field.get("value")!=target
                or field.get("handles")!=tr["source_handles"]):
            raise ValueError("缺少同批次、已复核的改绑依据")
        inst["host_id"]=target
        inst.setdefault("field_states",{})["host_wall"]={a:field[a] for a in ("tier","status","source")}
        rel=rows[0]
        rel["previous_dst_id"]=rel["dst_id"]
        rel["dst_id"]=target
        rel["support_ids"]=sorted(set(rel.get("support_ids",[]))|set(tr["source_handles"]))
    return updated
