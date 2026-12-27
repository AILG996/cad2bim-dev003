"""墙体切分后重新核对门窗宿主。只给出有几何与图元双重依据的关系，不生成几何。"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from math import atan2, dist, isfinite

from shapely import Polygon, STRtree, box
from shapely.errors import GEOSException

TOL_MM = 1.0


def outline(row):
    """读出外轮廓与现有内环，禁止用包围盒替代精确接触测试。"""
    return Polygon(row["profile_mm"], row.get("holes_mm") or None)


def handles(row):
    return set(row.get("provenance", {}).get("handles") or ())


def detail(row):
    return row.get("provenance", {}).get("source_detail")


def local_axes(opening):
    """根据洞宽确定沿墙单位向量，斜墙和反向绘线都使用同一个局部坐标约定。"""
    poly = Polygon(opening["void_profile_mm"])
    w = float(opening["width_mm"])
    t = float(opening["host_thickness_mm"])
    if (not poly.is_valid or not 0 < t < w - 2 * TOL_MM or
            abs(poly.area - w * t) > TOL_MM * w or not isfinite(w + t)):
        raise ValueError("洞口几何或宽度不适用")
    pts = list(poly.minimum_rotated_rectangle.exterior.coords)
    a, b = max(zip(pts, pts[1:]), key=lambda pair: dist(*pair))
    size = dist(a, b)
    if abs(size - w) > TOL_MM:
        raise ValueError("尺寸与洞口方向不一致")
    ux, uy = (b[0] - a[0]) / size, (b[1] - a[1]) / size
    if ux < -1e-8 or (abs(ux) <= 1e-8 and uy < 0):
        ux, uy = -ux, -uy
    c = poly.centroid

    def uv(p):
        x, y = p[0] - c.x, p[1] - c.y
        return x * ux + y * uy, y * ux - x * uy

    for p in poly.exterior.coords:
        u, v = uv(p)
        if abs(abs(u) - w / 2) > TOL_MM or abs(abs(v) - t / 2) > TOL_MM:
            raise ValueError("只接受矩形洞口")
    return poly, uv, w, t


def side_of(row, poly, uv, width, thickness, opening):
    """墙段必须在洞高内完整贴合某一侧，墙端完整覆盖洞厚且不穿过洞口。"""
    if (row["z_bottom_mm"] > opening["z_bottom_mm"] + TOL_MM or
            row["z_top_mm"] < opening["z_top_mm"] - TOL_MM or
            abs(row["thickness_mm"] - thickness) > TOL_MM or
            row.get("holes_mm") or row.get("geometry_type") != "vertical_extrusion"):
        return None
    us, vs = zip(*(uv(p) for p in row["profile_mm"]))
    lo, hi = min(us), max(us)
    if (abs(min(vs) + thickness / 2) > TOL_MM or
            abs(max(vs) - thickness / 2) > TOL_MM or hi - lo <= TOL_MM or
            abs(poly.area - (hi - lo) * thickness) > (hi - lo + thickness) * TOL_MM):
        return None
    if abs(hi + width / 2) <= TOL_MM:
        return "left"
    if abs(lo - width / 2) <= TOL_MM:
        return "right"
    return None


class WallIndex:
    """索引仅在本次计算中使用。每次切墙后须重建。"""
    def __init__(self, elements):
        self.rows = []
        self.polys = []
        self.by_id = {}
        for el in elements:
            if el["element_id"] in self.by_id:
                raise ValueError("出现重复构件编号")
            self.by_id[el["element_id"]] = el
            if el["category"] == "wall" and el.get("profile_mm"):
                self.rows.append(el)
                self.polys.append(outline(el))
        self.tree = STRtree(self.polys)

    def trace(self, opening):
        """只在门窗和补墙共享原始句柄、补墙与侧墙有共同墙源时选定宿主。"""
        hole, uv, width, thickness = local_axes(opening)
        x0, y0, x1, y1 = hole.bounds
        near = box(x0 - TOL_MM, y0 - TOL_MM, x1 + TOL_MM, y1 + TOL_MM)
        old_id = opening.get("host_id")
        old = self.by_id.get(old_id)
        sid = opening["storey_id"]
        old_dist = (hole.distance(outline(old)) if old and old["category"] == "wall"
                    and old.get("profile_mm") else None)
        out = dict(element_id=opening["element_id"], storey_id=sid, previous_host=old_id,
                   distance_mm=old_dist, left=[], right=[], bands=[], status="held", anchor=None)
        p = opening.get("provenance", {})
        walls = defaultdict(list)
        bands = []
        extended = []
        collisions = []
        for i in self.tree.query(near):
            r = self.rows[i]
            q = r.get("provenance", {})
            if not self.polys[i].is_valid:
                collisions.append(r["element_id"])
                continue
            common_z = min(r["z_top_mm"], opening["z_top_mm"]) - max(r["z_bottom_mm"], opening["z_bottom_mm"])
            if common_z > TOL_MM and self.polys[i].intersection(hole).area > thickness * TOL_MM:
                collisions.append(r["element_id"])
            if (r["storey_id"] != sid or r.get("unit") != "mm" or
                    p.get("file") != q.get("file") or p.get("view_id") != q.get("view_id") or
                    (p.get("insert_path") or []) != (q.get("insert_path") or [])):
                continue
            at_edge = (abs(r["z_top_mm"] - opening["z_bottom_mm"]) <= TOL_MM or
                       abs(r["z_bottom_mm"] - opening["z_top_mm"]) <= TOL_MM)
            linked_handles = handles(r) & handles(opening)
            if detail(r) == "opening_infill_wall":
                if (linked_handles and self.polys[i].hausdorff_distance(hole) <= TOL_MM and at_edge
                        and abs(r["thickness_mm"] - thickness) <= TOL_MM):
                    bands.append(r)
                continue
            if (at_edge and linked_handles and self.polys[i].buffer(TOL_MM).covers(hole)
                    and abs(r["thickness_mm"] - thickness) <= TOL_MM):
                extended.append(r)
                continue
            side = side_of(r, self.polys[i], uv, width, thickness, opening)
            if side:
                walls[side].append(r)
        for side in ("left", "right"):
            out[side] = sorted(r["element_id"] for r in walls[side])
        out["bands"] = sorted(r["element_id"] for r in bands)
        out["clash_ids"] = sorted(collisions)
        if not p.get("file") or not p.get("view_id") or opening.get("unit") != "mm":
            return out
        if any(len(walls[k]) > 1 for k in ("left", "right")):
            return out
        if not bands and walls["left"] and walls["right"]:
            # 连续过梁或窗台带可能服务多个洞，须由两侧墙段共同确认来源。
            bands = extended
            out["bands"] = sorted(r["element_id"] for r in bands)
        if not bands:
            return out
        heads = [r for r in bands if abs(r["z_bottom_mm"] - opening["z_top_mm"]) <= TOL_MM]
        sills = [r for r in bands if abs(r["z_top_mm"] - opening["z_bottom_mm"]) <= TOL_MM]
        if len(heads) > 1 or len(sills) > 1:
            return out
        source = set.intersection(*(handles(r) for r in bands)) - handles(opening)
        # 修订程序可能从已经失效的远端宿主复制了一个补墙带。仅在另一个原始带、
        # 门窗轮廓及侧墙同源时提出候选。实际改写还要等复核器分别检查两组原图线。
        if not source and old_dist is not None and old_dist > TOL_MM and len(heads)==len(sills)==1:
            fresh=[r for r in bands if r["provenance"].get("synthesized_by")]
            if (len(fresh)==1 and len(bands)==2 and not collisions and old["storey_id"]==sid
                    and old.get("unit")=="mm" and old.get("geometry_type")=="vertical_extrusion"
                    and not old.get("holes_mm")):
                copied=fresh[0]
                peer=next(r for r in bands if r is not copied)
                meta=copied["provenance"]
                wrong=handles(copied)-handles(opening)
                candidate=handles(peer)-handles(opening)
                if (len(wrong)>=2 and wrong==handles(old) and len(candidate)>=2
                        and meta.get("opening_id")==opening["element_id"] and meta.get("parent_wall_id")==old_id
                        and meta.get("sub_role")==("sill" if copied in sills else "lintel")
                        and peer["provenance"].get("sub_role")==("lintel" if copied in sills else "sill")
                        and all(not r.get("holes_mm") and r.get("geometry_type")=="vertical_extrusion" for r in bands)
                        and handles(opening)<=handles(copied) and handles(opening)<=handles(peer)
                        and old["provenance"].get("file")==p["file"] and old["provenance"].get("view_id")==p["view_id"]
                        and (old["provenance"].get("insert_path") or [])==(p.get("insert_path") or [])
                        and all(detail(r)=="opening_infill_wall" for r in bands)):
                    source=candidate
                    out["inherited_band"]={"id":copied["element_id"],"peer_id":peer["element_id"],
                                           "old_handles":sorted(wrong)}
        if not source:
            return out
        linked = [(r["element_id"], sorted(source & handles(r))) for side in ("left", "right")
                  for r in walls[side] if source & handles(r)]
        if len(linked) == 1:
            out["anchor"], out["source_handles"] = linked[0]
            out["anchor_role"] = "jamb"
        elif len(linked) == 2 and set(linked[0][1]) == set(linked[1][1]):
            # 同源两侧只代表一面逻辑墙。优先保留原相邻成员，否则用规范方向的左端。
            out["anchor"], out["source_handles"] = next((v for v in linked if v[0] == old_id), linked[0])
            out["anchor_role"] = "paired_jamb"
        elif not linked and not out["left"] and not out["right"] and len(source) >= 2 and "inherited_band" not in out:
            # 洞口占满墙跨时不存在侧墙。以唯一上带（缺失时以下带）作该逻辑墙的物理代表。
            # 不把代表件本身解释成能在其中再次布尔开洞的完整宿主墙。
            if not all(detail(r) == "opening_infill_wall" for r in bands):
                return out
            out["anchor"] = (heads or sills)[0]["element_id"]
            out["source_handles"] = sorted(source)
            out["anchor_role"] = "head_member" if heads else "sill_member"
        else:
            return out
        scope = [p["file"], p["view_id"], sid, p.get("insert_path") or [], out["source_handles"]]
        out["logical_host_id"] = "wall:" + sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()[:20]
        out["members"] = sorted(set(out["bands"] + [a for a, _ in linked]))
        if old_id == out["anchor"]:
            out["status"] = "verified"
        elif old_dist is None or old["storey_id"] != sid or old_dist > TOL_MM:
            out["status"] = "relink"
        else:
            out["status"] = "preserve_touching"
        return out


def assign_host(obj, trace):
    """回写副本时保留原始编号和新证据，避免新旧字段脱节。"""
    if (trace["status"] not in ("verified", "relink") or trace["element_id"] != obj["element_id"]
            or obj.get("host_id") != trace["previous_host"] or obj["storey_id"] != trace["storey_id"]):
        raise ValueError("宿主依据被替换或匹配不唯一")
    obj["host_id"] = trace["anchor"]
    prov = obj.setdefault("provenance", {})
    fe = prov.setdefault("field_evidence", {})
    prov.setdefault("host_before_relink", {"host_id": trace["previous_host"],
                                          "field": deepcopy(fe.get("host_wall"))})
    fe["host_wall"] = dict(value=obj["host_id"], source="reconstructed_wall_group",
                           tier="T2", status="preview" if trace.get("preview") else "verified",
                           handles=trace["source_handles"])
    prov["host_group"] = {k:deepcopy(trace[k]) for k in ("logical_host_id", "members", "anchor_role", "clash_ids")}
    prov["adjacent_wall_ids"] = trace["left"] + trace["right"]


def check_faces(opening, trace, segments_mm):
    """复量源句柄的世界毫米直线，必须分别落在洞厚两面并抵达洞口投影。"""
    _,uv,w,t = local_axes(opening)
    found=set()
    for key in trace["source_handles"]:
        for a,b in segments_mm.get(key, ()):
            x,y=uv(a)
            u,v=uv(b)
            if not all(isfinite(k) for k in (x,y,u,v)):
                continue
            if abs(x-u)<TOL_MM or min(x,u)>w/2+TOL_MM or max(x,u)<-w/2-TOL_MM:
                continue
            for sign in (-1,1):
                if max(abs(y-sign*t/2),abs(v-sign*t/2))<=TOL_MM:
                    found.add(sign)
    return ("not_confirmed","one_face","both_faces")[len(found)]


def double_leaf_span(opening, trace, segments_mm):
    """双扇门中心距与外缘宽度分开复量。须有两条闭合等长镜像门扇和双面墙线端点。"""
    if opening["category"]!="door" or trace.get("anchor_role")!="head_member":
        return None
    _,uv,w,t=local_axes(opening)
    leaves=[]
    for key in handles(opening):
        seg=segments_mm.get(key,())
        if len(seg)!=4 or any(dist(edge[1],seg[(j+1)%4][0])>.1 for j,edge in enumerate(seg)):
            continue
        poly=Polygon([uv(edge[0]) for edge in seg])
        if not poly.is_valid or poly.area<=1 or poly.envelope.symmetric_difference(poly).area>.01:
            continue
        x,y,u,v=poly.bounds
        if (max(abs((v-y)-w/2),abs(abs(x+u)-w))<=TOL_MM and
                TOL_MM<u-x<t/2 and min(abs(y),abs(v))<=t/2+TOL_MM):
            leaves.append((x,y,u,v))
    if len(leaves)!=2:
        return None
    (x,y,u,v),(a,b,c,d)=sorted(leaves)
    if max(abs(x+c),abs(u+a),abs(y-b),abs(v-d))>TOL_MM or not x<u<0<a<c:
        return None
    stops=set()
    for key in trace["source_handles"]:
        for p,q in segments_mm.get(key,()):
            (j,r),(k,s)=sorted((uv(p),uv(q)))
            if k-j<=TOL_MM or abs(r-s)>TOL_MM or abs(abs(r)-t/2)>TOL_MM:
                continue
            if abs(k-x)<=TOL_MM:
                stops.add((-1,r>0))
            if abs(j-c)<=TOL_MM:
                stops.add((1,r>0))
    if any((i,True) in stops and (i,False) in stops for i in (-1,1)):
        return c-x
    return None


def restore_hosts(elements, *, confirm=None, preview=False):
    """默认仅放行原图双面复核通过且没有穿墙的关系。

    confirm(门窗, 候选记录) 返回字符串 both_faces 表示两面均复核成功。
    缺少复核器时保持原绑定。preview 仅用于评估上限，禁止并入正式输出。
    """
    idx = WallIndex(elements)
    out = deepcopy(elements)
    work = {o["element_id"]:o for o in out}
    log = []
    for obj in out:
        if (obj["category"] not in ("window", "door") or obj.get("ifc_class")=="IfcCurtainWall"
                or not obj.get("void_profile_mm")):
            continue
        try:
            trace = idx.trace(obj)
            if trace["status"] == "relink":
                trace["raw_dxf"] = confirm(deepcopy(obj),deepcopy(trace)) if confirm else "unchecked"
                trace["preview"] = preview
                inherited=trace.get("inherited_band")
                if inherited:
                    original=dict(deepcopy(trace),source_handles=inherited["old_handles"],anchor=trace["previous_host"])
                    trace["previous_raw_dxf"]=confirm(deepcopy(obj),deepcopy(original)) if confirm else "unchecked"
                    # 未找到原线段不能作为反证。必须证明这对原线在远端墙自身的位置确实存在。
                    old=idx.by_id[trace["previous_host"]]
                    old_poly=outline(old)
                    pts=list(old_poly.minimum_rotated_rectangle.exterior.coords)
                    start,end=max(zip(pts,pts[1:]),key=lambda pair:dist(*pair))
                    probe=dict(deepcopy(obj),void_profile_mm=deepcopy(old["profile_mm"]),
                               center_mm=list(old_poly.centroid.coords[0]),width_mm=dist(start,end),
                               host_thickness_mm=old["thickness_mm"],
                               angle_rad=atan2(end[1]-start[1],end[0]-start[0]))
                    trace["previous_at_wall"]=confirm(probe,deepcopy(original)) if confirm else "unchecked"
                    if (preview or trace["raw_dxf"]!="both_faces" or trace["previous_raw_dxf"]!="not_confirmed"
                            or trace["previous_at_wall"]!="both_faces" or len(trace["source_handles"])<2 or trace["clash_ids"]
                            or set(trace["source_handles"])!=handles(idx.by_id[inherited["peer_id"]])-handles(obj)):
                        trace.update(status="held",reason="修订补墙缺少新旧两组原图线的排他证据")
                    else:
                        # 只在副本中成对修复，防止只改窗而遗漏补墙。保留源字段以便审计。
                        band=work[inherited["id"]]
                        prior=band["provenance"]
                        corrected=deepcopy(prior)
                        corrected["before_source_repair"]={k:deepcopy(prior.get(k)) for k in
                                                           ("handles","handle","parent_wall_id","opening_id")}
                        corrected.update(handles=list(dict.fromkeys(trace["source_handles"]+obj["provenance"]["handles"])),
                                         handle=trace["source_handles"][0],parent_wall_id=trace["anchor"],
                                         source_recovered_from=inherited["peer_id"])
                        assign_host(obj,trace)
                        band["provenance"]=corrected
                elif not preview and (trace["clash_ids"] or trace["raw_dxf"] not in ("both_faces","double_leaf_faces")):
                    trace.update(status="held", reason="洞内穿墙" if trace["clash_ids"] else "原图双面线未确认")
                else:
                    assign_host(obj, trace)
        except (ValueError, KeyError, TypeError, IndexError, GEOSException) as exc:
            trace = dict(element_id=obj["element_id"], status="held", reason=str(exc))
        log.append(trace)
    return out, log
