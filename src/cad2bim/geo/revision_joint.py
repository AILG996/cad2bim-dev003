"""修订窗、补墙、两侧墙段和上部简支梁的事务式联合重建。所有输入均为已复量的世界毫米值。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import dist, isfinite

from shapely import LineString, Polygon, union_all
from shapely.errors import GEOSException

from .host_relink import WallIndex, assign_host, handles, local_axes, outline

MM = 1.0
EPS = 1e-5


@dataclass(frozen=True)
class JointFact:
    """由调用方复核版本、图号、比例与引线后传入。窗口定位轮廓须来自原始平面。"""
    revision: str
    storey: str
    mark: str
    plan_handle: str
    plan_outline_mm: tuple[tuple[float, float], ...]
    floor_mm: float
    bottom_mm: float
    top_mm: float
    soffit_mm: float
    depth_mm: float
    sill_mm: float
    width_mm: float
    height_mm: float
    clearance_mm: float
    arch_refs: tuple[str, ...]
    struct_refs: tuple[str, ...]


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def only(items, name):
    rows = list(items)
    need(len(rows) == 1, f"{name}应唯一，实际 {len(rows)}")
    return rows[0]


def check_fact(f):
    vals = (f.floor_mm, f.bottom_mm, f.top_mm, f.soffit_mm, f.depth_mm, f.sill_mm,
            f.width_mm, f.height_mm, f.clearance_mm)
    need(all(isfinite(v) for v in vals), "数值必须有限")
    need(f.revision and f.storey and f.mark and f.plan_handle and f.arch_refs and f.struct_refs, "来源不完整")
    need(min(f.width_mm, f.height_mm, f.depth_mm, f.clearance_mm, f.sill_mm) > MM,
         "仅支持具有正窗台、正净距的常规洞口")
    for delta in (f.bottom_mm-f.floor_mm-f.sill_mm, f.top_mm-f.bottom_mm-f.height_mm,
                  f.soffit_mm-f.top_mm-f.clearance_mm):
        need(abs(delta) <= MM, "完成面、洞口、梁底尺寸链不闭合")
    footprint = Polygon(f.plan_outline_mm)
    need(footprint.is_valid and footprint.area > 1, "平面轮廓无效")
    return footprint


def dimensions(poly):
    """只拆分可闭合的矩形直墙，拒绝异形区域和残余薄片。"""
    need(poly.geom_type == "Polygon" and poly.is_valid and not poly.interiors and poly.area > 1,
         "切分得到不支持的墙段")
    rect = poly.minimum_rotated_rectangle
    need(rect.symmetric_difference(poly).area < .01, "拆分范围不是矩形")
    pts = list(rect.exterior.coords)[:-1]
    lengths = [dist(pts[i], pts[(i+1) % 4]) for i in (0,1)]
    return min(lengths), max(lengths)


def set_z(e, bottom, top):
    need(top-bottom > MM, "生成退化高度")
    e.update(z_bottom_mm=bottom, z_top_mm=top)
    if "height_mm" in e:
        e["height_mm"] = top-bottom


def mark_change(e, f):
    p=e.setdefault("provenance", {})
    p["revision_node"] = dict(revision=f.revision, arch_refs=list(f.arch_refs), struct_refs=list(f.struct_refs),
                              plan_handle=f.plan_handle, target_storey=f.storey)


def wall_piece(original, poly, bottom, top, f, suffix=""):
    e=deepcopy(original)
    e["element_id"] += suffix
    t,length=dimensions(poly)
    need(abs(t-original["thickness_mm"]) <= MM, "梁墙厚度或剩余墙段不适用")
    e["profile_mm"]=[list(p) for p in poly.exterior.coords[:-1]]
    e["length_mm"]=length
    e["thickness_mm"]=t
    if "centerline_mm" in e:
        pts=list(poly.minimum_rotated_rectangle.exterior.coords)
        mids=[[(a+b)/2 for a,b in zip(p,q)] for p,q in zip(pts,pts[1:]) if abs(dist(p,q)-t)<EPS]
        need(len(mids)==2, "短墙轴向不唯一")
        e["centerline_mm"]=mids
    if "center_mm" in e:
        e["center_mm"]=list(poly.centroid.coords[0])
    set_z(e,bottom,top)
    mark_change(e,f)
    e["provenance"]["origin_wall_id"]=original["element_id"]
    return e


def supports(beam, columns, bottom, top):
    """同时复核梁端的接触宽度和承托柱竖向范围。暂不处理悬挑或梁接梁。"""
    poly=outline(beam)
    t,span=dimensions(poly)
    need(abs(t-beam["width_mm"])<=MM and span>t+MM, "梁截面不符")
    pts=list(poly.minimum_rotated_rectangle.exterior.coords)
    ends=[LineString([a,b]) for a,b in zip(pts,pts[1:]) if abs(dist(a,b)-t)<EPS]
    ids=[]
    for face in ends:
        touching=[c["element_id"] for c in columns if c["z_bottom_mm"] <= bottom+MM
                  and c["z_top_mm"] >= top-MM and face.intersection(outline(c).buffer(MM)).length >= t-MM]
        ids.append(only(touching, "梁端支座"))
    need(len(set(ids))==2, "需要两个独立支座")
    return ids


def intersect_volume(a,b):
    dz = min(a["z_top_mm"],b["z_top_mm"])-max(a["z_bottom_mm"],b["z_bottom_mm"])
    if dz <= EPS:
        return 0.
    return outline(a).intersection(outline(b)).area*dz


def verify_section(pieces, beam, hole, strip, f, ceiling):
    """逐层切片证明整条墙带无重叠、无意外空隙，洞口全厚度保留。"""
    zs=sorted({z for e in pieces+[beam] for z in (e["z_top_mm"],e["z_bottom_mm"])}
              | {f.floor_mm, f.bottom_mm, f.top_mm, f.soffit_mm,ceiling})
    for low,high in zip(zs,zs[1:]):
        z=(low+high)/2
        if not f.floor_mm < z < ceiling:
            continue
        active=[outline(e).intersection(strip) for e in pieces+[beam] if e["z_bottom_mm"]<z<e["z_top_mm"]]
        union=union_all(active)
        target=strip.difference(hole) if f.bottom_mm<z<f.top_mm else strip
        need(union.symmetric_difference(target).area < .01, "联合切片缺料或堵洞")
        need(sum(p.area for p in active)-union.area < .01, "联合切片重复占体")


def _rebuild(elements, f):
    target=check_fact(f)
    idx=WallIndex(elements)
    opening=only((e for e in elements if e["category"]=="window" and e["storey_id"]==f.storey
                  and e["provenance"].get("code")==f.mark and f.plan_handle in handles(e)
                  and e.get("void_profile_mm") and Polygon(e["void_profile_mm"]).hausdorff_distance(target)<=MM),
                 "平面目标窗")
    oid=opening["element_id"]
    hole,_,w,_=local_axes(opening)
    need(abs(f.width_mm-w)<=MM and abs(opening["height_mm"]-f.height_mm)<=MM, "洞宽或洞高变化须重查平面")
    need(hole.buffer(MM).covers(outline(opening)) and abs(opening["z_top_mm"]-opening["z_bottom_mm"]-f.height_mm)<=MM,
         "实体超出洞口或既有窗高不符")
    old_fe=opening["provenance"].get("field_evidence",{}).get("sill_height_mm",{})
    if old_fe.get("tier")=="T1" and abs(opening["z_bottom_mm"]-f.bottom_mm)>MM:
        raise ValueError("已存在冲突的明标窗台")
    trace=idx.trace(opening)
    need(trace["status"]=="verified" and not trace["clash_ids"],"先在原图复核宿主，排除洞内穿墙")
    need(opening["provenance"].get("field_evidence",{}).get("host_wall",{}).get("status")=="verified",
         "禁止在预演绑定上重建")
    sides=[idx.by_id[only(trace[k],"洞口侧墙")] for k in ("left","right")]
    bands=[idx.by_id[i] for i in trace["bands"]]
    need(all(outline(b).hausdorff_distance(hole)<EPS for b in bands), "多个洞口共用补墙")
    head=only([b for b in bands if abs(b["z_bottom_mm"]-opening["z_top_mm"])<=MM],"洞顶墙带")
    sill=[b for b in bands if b is not head]
    need(len(sill)<=1 and (not sill or abs(sill[0]["z_bottom_mm"]-f.floor_mm)<=MM), "窗下墙底标高冲突")
    need(sill or abs(opening["z_bottom_mm"]-f.floor_mm)<=MM, "既有窗台带不完整")
    desired_top=f.soffit_mm+f.depth_mm
    beam=only((e for e in elements if e["category"]=="beam" and e.get("geometry_type")=="vertical_extrusion"
               and abs(e["z_top_mm"]-desired_top)<=MM and outline(e).buffer(EPS).covers(hole)), "洞顶梁")
    bid=beam["element_id"]
    top=beam["z_top_mm"]
    need("beam_height_fallback" in (beam.get("fallback_reasons") or []) or
         abs(beam["z_bottom_mm"]-f.soffit_mm)<=MM,"不覆盖独立梁高")
    need(beam["z_bottom_mm"] >= f.soffit_mm-MM, "缩小原梁须单独复核")
    near_cols=[e for e in elements if e["category"]=="column" and e.get("profile_mm")
               and e.get("geometry_type")=="vertical_extrusion" and e["z_bottom_mm"]<top and e["z_top_mm"]>f.soffit_mm]
    cols=supports(beam,near_cols,f.soffit_mm,top)
    slab_ids=[e["element_id"] for e in elements if e["category"]=="slab" and e.get("profile_mm")
              and abs(e["z_top_mm"]-top)<=MM and e["z_bottom_mm"]>=f.soffit_mm-MM
              and outline(e).intersection(outline(beam)).area>1]
    need(slab_ids, "缺少同顶标高的结构板复核")
    ceiling=head["z_top_mm"]
    need(top<=ceiling+EPS and min(f.bottom_mm-f.floor_mm,f.soffit_mm-f.top_mm)>MM,"越层或不满足净距")
    need(all(abs(s["z_top_mm"]-ceiling)<EPS and abs(s["z_bottom_mm"]-f.floor_mm)<EPS for s in sides),
         "邻墙竖向范围不一致")
    original=[opening,beam,*bands,*sides]
    need(all(e.get("unit")=="mm" and e.get("geometry_type")=="vertical_extrusion" for e in original),
         "要求毫米制直拉伸实体")
    old_ids={e["element_id"] for e in original}
    need(not any(e.get("host_id") in old_ids and e["element_id"] not in old_ids for e in elements),
         "拟拆墙段另有门窗，需扩大事务范围")

    replace=deepcopy(opening)
    assign_host(replace,trace)
    set_z(replace,f.bottom_mm,f.top_mm)
    replace["sill_mm"]=f.bottom_mm-f.floor_mm
    mark_change(replace,f)
    replace["provenance"]["previous_sill_evidence"]=deepcopy(old_fe)
    replace["provenance"]["field_evidence"]["sill_height_mm"]=dict(
        value=replace["sill_mm"], tier="T1", source="revision_level_difference",
        status="verified", handles=list(f.arch_refs))
    girder=deepcopy(beam)
    set_z(girder,f.soffit_mm,top)
    mark_change(girder,f)
    girder["provenance"]["field_evidence"] = dict(girder["provenance"].get("field_evidence", {}),
        height_mm=dict(value=top-f.soffit_mm,tier="T1",source="revision_depth",
                       status="verified",handles=list(f.struct_refs)))
    for el,flag in ((replace,"opening_sill_default_900"),(girder,"beam_height_fallback")):
        for state in (el,el["provenance"]):
            state["fallback_reasons"]=[x for x in state.get("fallback_reasons",[]) if x!=flag]
        el["warnings"]=[x for x in el.get("warnings",[]) if flag not in x]
    girder["provenance"]["previous_evidence_tier"]=girder.get("evidence_tier")
    girder["evidence_tier"]=girder["provenance"]["evidence_tier"]="T2_CONSTRAINED"

    pieces=[wall_piece(head,hole,f.top_mm,f.soffit_mm,f),
            wall_piece(sill[0] if sill else head,hole,f.floor_mm,f.bottom_mm,f,"" if sill else "-SILL")]
    for b,role in zip(pieces,("lintel","sill")):
        # 必须按重建后的实际职责写回。新窗台可能由原过梁带派生。
        p=b["provenance"]
        if p.get("opening_id"):
            p.setdefault("source_opening_id",p["opening_id"])
        if p.get("parent_wall_id"):
            p.setdefault("source_parent_wall_id",p["parent_wall_id"])
        anchor=replace["host_id"]
        need(anchor in (s["element_id"] for s in sides) and outline(idx.by_id[anchor]).distance(hole)<=MM,
             "洞边侧墙已失效")
        p.update(opening_id=oid,sub_role=role,parent_wall_id=anchor,resolved_parent_wall_id=anchor)
    # 只在梁投影内截短两侧肩墙，其余原墙保持原高。独立保留梁顶与完成面间既有墙带。
    outs=[]
    strip=outline(beam).intersection(union_all([hole]+[outline(r) for r in sides]))
    dimensions(strip)
    for wall in sides:
        poly=outline(wall)
        under=poly.intersection(strip)
        outside=poly.difference(strip)
        need(under.intersection(hole).area<EPS and under.distance(hole)<=EPS, "墙肩与洞口不邻接")
        pieces.append(wall_piece(wall,under,f.floor_mm,f.soffit_mm,f))
        if outside.area>EPS:
            outs.append(wall_piece(wall,outside,f.floor_mm,ceiling,f,"-OUT"))
    if ceiling-top>EPS:
        cap=wall_piece(head,strip,top,ceiling,f,"-CAP")
        cap["provenance"]["source_detail"]="over_beam_finish_band"
        # 梁顶封带保留原构件和修订来源，不能继续参与洞口的上、下带匹配。
        for field in ("sub_role","opening_id","source_opening_id","parent_wall_id",
                      "source_parent_wall_id","resolved_parent_wall_id"):
            cap["provenance"].pop(field,None)
        pieces.append(cap)
    verify_section(pieces,girder,hole,strip,f,ceiling)
    group=replace["provenance"]["host_group"]
    group["members"]=[e["element_id"] for e in pieces+outs]
    group["clash_ids"]=[]
    changed=[replace,girder,*pieces,*outs]
    ids=[v["element_id"] for v in changed]
    need(len(ids)==len(set(ids)) and not ((set(ids)-old_ids)&idx.by_id.keys()), "衍生编号冲突")
    # 新增占体的区域必须与不参与改动的其他实体互不侵入。
    gained=[]
    for ref,z0,z1 in ((girder,f.soffit_mm,beam["z_bottom_mm"]),
                      (pieces[1],opening["z_bottom_mm"],f.bottom_mm),
                      (replace,opening["z_top_mm"],f.top_mm)):
        if z1>z0+EPS:
            gained.append(dict(ref,z_bottom_mm=z0,z_top_mm=z1))
    other=[e for e in elements if e["element_id"] not in old_ids]
    protected=dict(replace,profile_mm=opening["void_profile_mm"])
    for obj in other:
        if obj.get("geometry_type")=="aggregate_container":
            continue
        for zone in gained+[protected]:
            if min(obj["z_top_mm"],zone["z_top_mm"])-max(obj["z_bottom_mm"],zone["z_bottom_mm"])<=EPS:
                continue
            if obj.get("geometry_type")=="triangulated_mesh":
                vertices=obj["vertices_mm"]
                from shapely import MultiPoint
                envelope=MultiPoint([v[:2] for v in vertices]).convex_hull
                need(envelope.intersection(outline(zone)).area<EPS,"附近存在未复量网格")
            else:
                need(intersect_volume(obj,zone)<.01, "外部实体穿入 "+obj["element_id"])
    log=dict(node=f.revision, window=oid, beam=bid, supports=cols, slabs=slab_ids,
             before_mm=[opening["z_bottom_mm"],opening["z_top_mm"],beam["z_bottom_mm"]],
             after_mm=[f.bottom_mm,f.top_mm,f.soffit_mm],clearance_mm=f.soffit_mm-f.top_mm,
             before_ids=sorted(old_ids),after_ids=ids,changed_wall_ids=ids[2:],
             anchor=replace["host_id"],previous_host=replace["provenance"]["host_before_relink"]["host_id"])
    return other+changed,log


def rebuild_group(elements, facts):
    """以一组修订为事务。任一节点失败退回完整原值，不修改输入。"""
    original=deepcopy(elements)
    work=deepcopy(elements)
    done=set()
    rows=[]
    try:
        for f in facts:
            work,log=_rebuild(work,f)
            need(not done.intersection(log["before_ids"]),"两个修订同时改写同一构件")
            done.update(log["after_ids"])
            rows.append(log)
        need(rows,"没有可用修订")
    except (ValueError, TypeError, KeyError, IndexError, GEOSException) as ex:
        return original,dict(status="rollback",reason=str(ex),nodes=[])
    return work,dict(status="rebuilt",nodes=rows)
