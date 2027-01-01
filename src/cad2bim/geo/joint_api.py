"""供单向桥接调用的离线入口。只消费构件副本、图纸几何及已核对的修订记录。"""
from copy import deepcopy

from .host_relink import check_faces, double_leaf_span, restore_hosts, WallIndex
from .opening_lineage import reconcile_infill
from .revision_joint import JointFact, rebuild_group
from .roof_recovery import recover_roof


def from_segments(lookup):
    """按图名、视图、块插入链查找已变换到世界毫米坐标的原图线段。"""
    def confirm(opening,trace):
        p=opening["provenance"]
        group=(p["file"],p["view_id"],tuple(p.get("insert_path") or ()))
        segments=lookup.get(group,{})
        kind=check_faces(opening,trace,segments)
        if kind=="not_confirmed" and double_leaf_span(opening,trace,segments) is not None:
            return "double_leaf_faces"
        return kind
    return confirm


def coordinate(elements, *, confirm=None, window_facts=(), roof_facts=None, with_lineage=False):
    """按宿主、梁窗、屋顶顺序执行。返回副本和报告，任意事务失败则整批回退。

    review 允许在独立目录导出核验副本，调用方须将待核项一同保留。
    没有原图复核器时，不改未知绑定。不得把候选模式的输出传入本入口。
    with_lineage 在改绑之后、几何重建之前对齐原编号，重建完成后再复查已对齐的引用。
    """
    try:
        linked,traces=restore_hosts(elements,confirm=confirm)
        report=dict(status="ok",hosts=traces,windows=None,roof=None,held=[])
        for tr in traces:
            if tr["status"]=="held" and (tr.get("anchor") or (tr.get("distance_mm") or 0)>50):
                report["held"].append(dict(id=tr["element_id"],reason=tr.get("reason","宿主证据不唯一")))
        work=linked
        if with_lineage:
            work,report["infill"]=reconcile_infill(work)
        if window_facts:
            facts=[r if isinstance(r,JointFact) else JointFact(**r) for r in window_facts]
            work,windows=rebuild_group(work,facts)
            if windows["status"]!="rebuilt":
                raise ValueError(windows["reason"])
            report["windows"]=windows
        if roof_facts is not None:
            work,roof=recover_roof(work,roof_facts)
            if roof["status"]=="rollback":
                raise ValueError(roof["reason"])
            report["roof"]=roof
            report["held"].extend(roof["held"])
        if with_lineage:
            before=report["infill"]
            if window_facts or roof_facts is not None:
                work,after=reconcile_infill(work)
                links={(r["band"],r["opening"],r["role"]) for r in after["links"]}
                if any((r["band"],r["opening"],r["role"]) not in links for r in before["links"]):
                    raise ValueError("重建导致已确认的墙带失去门窗引用")
                report["infill_final"]=after
            report["held"].extend(dict(id=r["band"],reason=r["reason"],kind="infill")
                                  for r in report.get("infill_final",before)["held"])
        if report["held"]:
            report["status"]="review"
        # 防止切墙后引用不存在的编号，或新成员从原图作用域中消失。
        index=WallIndex(work)
        admitted={t["element_id"] for t in traces if t["status"]=="relink"}
        for oid in admitted:
            obj=index.by_id[oid]
            host=index.by_id[obj["host_id"]]
            group=obj["provenance"]["host_group"]
            if (host["category"]!="wall" or host["storey_id"]!=obj["storey_id"] or
                obj["host_id"] not in group["members"] or
                any(k not in index.by_id for k in group["members"]) or
                index.trace(obj)["status"]!="verified"):
                raise ValueError("联合重建后宿主失效 "+oid)
        return work,report
    except (KeyError,ValueError,IndexError,TypeError,AttributeError) as exc:
        return deepcopy(elements),dict(status="rollback",reason=str(exc),hosts=[],windows=None,roof=None,held=[])
