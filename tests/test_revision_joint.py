"""合成几何离线回归，全部为任意构造的毫米样本。"""
from copy import deepcopy
from dataclasses import replace

import pytest
from shapely import box
from shapely.affinity import rotate
from shapely.geometry import Polygon

from cad2bim.geo.host_relink import restore_hosts, double_leaf_span
from cad2bim.geo.joint_api import coordinate,from_segments
from cad2bim.geo.revision_joint import JointFact,rebuild_group
from cad2bim.geo.roof_recovery import recover_roof


def ring(x0,y0,x1,y1):
    return list(box(x0,y0,x1,y1).exterior.coords)[:-1]


def demo():
    def make(key,cat,x0,x1,lo,hi,t,handles):
        return dict(element_id=key,category=cat,storey_id="L",unit="mm",
                    geometry_type="vertical_extrusion",profile_mm=ring(x0,-t/2,x1,t/2),
                    thickness_mm=t,z_bottom_mm=lo,z_top_mm=hi,host_id=None,
                    provenance=dict(file="drawing",view_id="plan",handles=handles,field_evidence={}))
    win=make("opening","window",1000,2200,700,2100,60,["o"])
    win.update(void_profile_mm=ring(1000,-100,2200,100),host_thickness_mm=200,
               width_mm=1200,height_mm=1400,host_id="far",sill_mm=700)
    win["provenance"]["code"]="mark"
    els=[win,make("left","wall",-1000,1000,0,3100,200,["a","b"]),
         make("right","wall",2200,4010,0,3100,200,["x","y"]),
         make("bottom","wall",1000,2200,0,700,200,["o","a","b"]),
         make("head","wall",1000,2200,2100,3100,200,["o","a","b"]),
         make("far","wall",7000,8400,0,3100,200,["z"]),
         make("beam","beam",400,2800,2500,3000,300,["beam"]),
         make("pillarA","column",100,400,0,3000,500,["p"]),
         make("pillarB","column",2800,3100,0,3000,500,["q"]),
         make("deck","slab",0,4000,2880,3000,800,["s"])]
    for band in els[3:5]:
        band["provenance"]["source_detail"]="opening_infill_wall"
    els[6].update(width_mm=300,height_mm=500,fallback_reasons=["beam_height_fallback"])
    fact=JointFact("rev","L","mark","o",tuple(win["void_profile_mm"]),0,800,2200,2300,
                   700,800,1200,1400,100,("title","bottom"),("depth","soffit"))
    lines={"a":[[(0,-100),(1000,-100)]],"b":[[(0,100),(1000,100)]]}
    return els,fact,lines


def confirm(lines):
    return from_segments({("drawing","plan",()):lines})


@pytest.mark.parametrize("angle",[0,27,90,180,-38])
def test_world_faces_and_idempotence(angle):
    from shapely import LineString
    rows,_,lines=demo()
    for r in rows:
        for k in ("profile_mm","void_profile_mm"):
            if k in r:
                r[k]=list(rotate(Polygon(r[k]),angle,origin=(0,0)).exterior.coords)[:-1]
    lines={k:[list(rotate(LineString(s[0]),angle,origin=(0,0)).coords)] for k,s in lines.items()}
    old=deepcopy(rows)
    linked,log=restore_hosts(rows,confirm=confirm(lines))
    assert rows==old and linked[0]["host_id"]=="left" and log[0]["raw_dxf"]=="both_faces"
    repeat,log=restore_hosts(linked,confirm=confirm(lines))
    assert repeat==linked and log[0]["status"]=="verified"


@pytest.mark.parametrize("fault",["one_face","different_level","insert","duplicate","clash","unrelated","unknown"])
def test_no_guess(fault):
    e,_,lines=demo()
    if fault=="one_face":
        del lines["b"]
    if fault=="different_level":
        e[1]["storey_id"]="other"
    if fault=="insert":
        e[1]["provenance"]["insert_path"]=["copy"]
    if fault=="duplicate":
        e.append(dict(e[1],element_id="other"))
    if fault=="clash":
        e.append(dict(e[3],element_id="clash",z_top_mm=2000))
    if fault=="unrelated":
        e[1]["provenance"]["handles"]=["unrelated"]
    out,_=restore_hosts(e,confirm=None if fault=="unknown" else confirm(lines))
    assert out==e


def test_joint_and_residual_z():
    e,f,l=demo()
    result,log=coordinate(e,confirm=confirm(l),window_facts=[f])
    assert log["status"]=="ok",log
    by={v["element_id"]:v for v in result}
    assert by["left"]["z_top_mm"]==2300 and by["left-OUT"]["z_top_mm"]==3100
    assert by["head"]["z_top_mm"]-by["head"]["z_bottom_mm"]==100
    assert by["beam"]["z_top_mm"]==3000 and by["beam"]["height_mm"]==700
    assert by["opening"]["sill_mm"]==800 and e[0]["sill_mm"]==700
    again,status=coordinate(result,confirm=confirm(l),window_facts=[f])
    assert status["status"]=="rollback" and again==result


@pytest.mark.parametrize("fault",["wrong_floor","wrong_handle","wrong_clearance","unsupported","prior_evidence","repeat","bad_roof","bad_z","external"])
def test_atomic(fault):
    e,f,l=demo()
    windows=[f]
    if fault=="wrong_floor":
        windows=[replace(f,storey="other")]
    if fault=="wrong_handle":
        windows=[replace(f,plan_handle="unrelated")]
    if fault=="wrong_clearance":
        windows=[replace(f,clearance_mm=999)]
    if fault=="unsupported":
        e.pop(7)
    if fault=="prior_evidence":
        e[0]["provenance"]["field_evidence"]["sill_height_mm"]={"tier":"T1"}
    if fault=="repeat":
        windows.append(f)
    if fault=="bad_z":
        windows=[replace(f,soffit_mm=float("nan"))]
    if fault=="external":
        e.append(dict(e[-1],element_id="slab2",z_bottom_mm=2350,z_top_mm=2450))
    old=deepcopy(e)
    out,report=coordinate(e,confirm=confirm(l),window_facts=windows,roof_facts={} if fault=="bad_roof" else None)
    assert report["status"]=="rollback" and out==old==e


def test_shadow_cannot_change_geometry():
    e,f,l=demo()
    p,_=restore_hosts(e,preview=True)
    assert rebuild_group(p,[f])[1]["status"]=="rollback"


def test_asymmetric_door_leaf_rejected():
    e,_,lines=demo()
    door=e[0]
    door["category"]="door"
    door["provenance"]["handles"]=["u","v"]
    def edges(p):
        return list(zip(p,p[1:]+p[:1]))
    lines.update(u=edges(ring(980,0,1020,600)),v=edges(ring(2180,0,2220,600)),
                 a=[[(0,-100),(980,-100)]],b=[[(0,100),(980,100)]])
    trace=dict(anchor_role="head_member",source_handles=["a","b"])
    assert double_leaf_span(door,trace,lines)==1240
    lines["v"]=edges(ring(2180,0,2240,600))
    assert double_leaf_span(door,trace,lines) is None


def test_roof_missing_evidence():
    e,_,_=demo()
    out,log=recover_roof(e,{})
    assert out==e and log["status"]=="rollback"
