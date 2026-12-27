"""切墙编号、修订生成墙带、列柱端部与图谱更新的合成负例。"""
from copy import deepcopy
import pytest
from cad2bim.geo.host_relink import restore_hosts
from cad2bim.geo.opening_lineage import reconcile_infill,append_lineage,sync_relations
from cad2bim.geo.column_infill import trim_column_overlaps
from cad2bim.geo.joint_api import coordinate
from test_revision_joint import demo,confirm,ring


def scene():
    rows,f,lines=demo()
    for band,kind in zip(rows[3:5],("sill","lintel")):
        band["provenance"].update(sub_role=kind,opening_id="pre",parent_wall_id="far")
    return rows,f,lines


def inherited():
    rows,f,lines=scene()
    rows[5]["provenance"]["handles"]=["z","y2"]
    rows[3]["provenance"].update(synthesized_by="synthetic",opening_id="opening",handles=["z","y2","o"])
    lines.update(z=[[(7000,-100),(8400,-100)]],y2=[[(7000,100),(8400,100)]])
    return rows,f,lines


def test_revision_and_band_repair():
    rows,f,lines=inherited()
    original=deepcopy(rows)
    fix,log=restore_hosts(rows,confirm=confirm(lines))
    assert rows==original and [a["element_id"] for a,b in zip(rows,fix) if a!=b]==["opening","bottom"]
    assert fix[0]["host_id"]=="left" and log[0]["previous_at_wall"]=="both_faces"
    assert fix[3]["provenance"]["before_source_repair"]["parent_wall_id"]=="far"
    assert restore_hosts(fix,confirm=confirm(lines))[0]==fix
    work,report=coordinate(rows,confirm=confirm(lines),window_facts=[f],with_lineage=True)
    assert report["status"]=="ok",report.get("reason")
    assert report["infill"]["summary"]["corrected"]==1
    assert report["infill_final"]["summary"]["corrected"]==0
    index={a["element_id"]:a["provenance"] for a in work}
    assert index["head"]["parent_wall_id"]=="left" and index["head"]["source_parent_wall_id"]=="far"
    assert index["bottom"]["sub_role"]=="sill" and index["head"]["source_opening_id"]=="pre"
    assert "opening_id" not in index["head-CAP"] and "sub_role" not in index["head-CAP"]


@pytest.mark.parametrize("fault",["preview","old_missing","both_at_gap","new_missing","copied_twice","no_flag","other_owner","wrong_view","no_confirm"])
def test_inherited_hold(fault):
    rows,_,lines=inherited()
    if fault=="old_missing":
        del lines["z"]
    elif fault=="both_at_gap":
        lines["z"]+=lines["a"]
        lines["y2"]+=lines["b"]
    elif fault=="new_missing":
        del lines["a"]
    elif fault=="copied_twice":
        rows[4]["provenance"]["synthesized_by"]="both"
    elif fault=="no_flag":
        del rows[3]["provenance"]["synthesized_by"]
    elif fault=="other_owner":
        rows[3]["provenance"]["opening_id"]="other"
    elif fault=="wrong_view":
        rows[5]["provenance"]["view_id"]="other"
    work,_=restore_hosts(rows,confirm=None if fault=="no_confirm" else confirm(lines),preview=fault=="preview")
    assert work==rows


@pytest.mark.parametrize("fault",["dup","level","view","handles","z","wrong_thickness","overlap","active","reused"])
def test_bad_link(fault):
    rows,_,_=scene()
    w=rows[3]
    if fault=="dup":
        rows.append(dict(rows[0],element_id="other"))
    if fault=="level":
        w["storey_id"]="x"
    if fault=="view":
        w["provenance"]["view_id"]="bad"
    if fault=="handles":
        w["provenance"]["handles"]=["a","b"]
    if fault=="z":
        w["z_top_mm"]-=2
    if fault=="wrong_thickness":
        w["thickness_mm"]-=10
    if fault=="overlap":
        rows.append(dict(w,element_id="repeat"))
    if fault=="active":
        w["provenance"]["opening_id"]="far"
    if fault=="reused":
        w["provenance"]["source_opening_id"]="prior"
    data,log=reconcile_infill(rows)
    assert data[3]==w and log["held"]


def test_multiple_levels_and_partial_bands():
    a,_,_=scene()
    a[3]["profile_mm"]=ring(1000,-100,1280,100)
    a.append(dict(a[3],element_id="fragment",profile_mm=ring(1850,-100,2200,100)))
    b=deepcopy(a)
    for e in b:
        e["storey_id"]="L2"
        e["element_id"]+="x"
        e["z_bottom_mm"]+=3300
        e["z_top_mm"]+=3300
    out,log=reconcile_infill(a+b)
    assert log["summary"]["partial"]==4 and log["summary"]["verified"]==6
    assert log["lineage"][0]["new_ids"]==["opening","openingx"]
    assert reconcile_infill(out)[0]==out and "source_opening_id" not in a[3]["provenance"]
    b[0]["provenance"]["code"]="different"
    assert reconcile_infill(b+a)[1]["summary"]["verified"]==0


class Graph:
    def __init__(self,rows):
        self.instances={r["element_id"]:{k:r[k] for k in ("category","storey_id","host_id")} for r in rows}
        self.relations={"a":dict(kind="hosted_by",src_id="opening",dst_id="far",status="active")}
        self.lineage_edges={}

    def record_lineage(self,src,dest,**kw):
        self.lineage_edges[str(len(self.lineage_edges))]=dict(old_id=src,new_ids=dest,**kw)


def test_graph_atomic_and_idempotent():
    rows,_,lines=scene()
    linked,tr=restore_hosts(rows,confirm=confirm(lines))
    work,log=reconcile_infill(linked)
    g=Graph(rows)
    fixed=sync_relations(g,work,log,tr)
    assert fixed.relations["a"]["dst_id"]=="left" and fixed.instances["opening"]["host_id"]=="left"
    assert g.relations["a"]["dst_id"]=="far" and not g.lineage_edges
    assert fixed.__dict__==sync_relations(fixed,work,log,tr).__dict__
    with pytest.raises(ValueError):
        sync_relations(g,work,log,[])
    g.record_lineage("pre",["wrong"])
    with pytest.raises(ValueError):
        append_lineage(g,log)
    assert len(g.lineage_edges)==1


def corner():
    rows,_,lines=scene()
    rows[0]["host_id"]="left"
    rows[4].update(profile_mm=ring(1000,-100,2500,100),length_mm=1500,
                   centerline_mm=[[1000,0],[2500,0]])
    rows[4]["provenance"]["parent_wall_id"]="left"
    col=dict(rows[7],element_id="corner",profile_mm=ring(2200,-200,2500,200),
             z_top_mm=3100,evidence_tier="T1_EXPLICIT",
             provenance=dict(file="struct",view_id="struct1",handles=["s"],source_detail="column_contour"))
    rows.append(col)
    fact=dict(band="head",opening="opening",column="corner",plan_view="plan",plan_file="drawing",
              struct_file="struct",plan_handle="o",center=[1600,0],axis=[1,0],width=1200,faces=lines,
              raw_column=dict(points=col["profile_mm"],view="struct1",handle="s",anchors=["p","q","r"]))
    return [e for e in rows if e["element_id"]!="right"],fact


def test_corner():
    rows,f=corner()
    result,log=trim_column_overlaps(rows,[f])
    assert log["status"]=="trimmed" and log["removed_m3"]==pytest.approx(.06)
    assert [x["element_id"] for x,y in zip(rows,result) if x!=y]==["head"]
    assert reconcile_infill(result)[1]["summary"]["verified"]==2
    assert trim_column_overlaps(result,[f])[0]==result


@pytest.mark.parametrize("fault",["height","axis","center","sign","insert","column","scope","duplicate","missing","other_column","width"])
def test_corner_no_guess(fault):
    rows,f=corner()
    if fault=="height":
        rows[-1]["z_top_mm"]-=10
    if fault=="axis":
        f["axis"]=[0,1]
    if fault=="center":
        f["center"]=[1605,0]
    if fault=="sign":
        f["raw_column"]["anchors"]=["p","s","q"]
    if fault=="insert":
        f["plan_handle"]="x"
    if fault=="column":
        f["raw_column"]["points"]=ring(2200,-200,2450,200)
    if fault=="scope":
        f["struct_file"]="other"
    if fault=="other_column":
        rows.append(dict(rows[-1],element_id="other"))
    if fault=="width":
        f["width"]=800
    result,log=trim_column_overlaps(rows,[f,f] if fault=="duplicate" else [] if fault=="missing" else [f])
    assert result==rows and log["status"]=="rollback"
