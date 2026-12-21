"""写出一段沿全局 Y 方向的墙，再独立读取实际的三角网格。"""
import numpy as np
import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.unit
from ifcopenshell.api import project, root, context, unit, aggregate, spatial, geometry


def write_ifc(wall, path):
    """模型声明为毫米。IfcOpenShell 的墙体创建接口接收米，在这里换算一次。"""
    model = project.create_file(version="IFC4")

    def create(kind,name):
        return root.create_entity(model,ifc_class=kind,name=name)

    site_project = create("IfcProject","首层单段墙体验")
    mm = unit.add_si_unit(model,unit_type="LENGTHUNIT",prefix="MILLI")
    unit.assign_unit(model,units=[mm])
    main = context.add_context(model,context_type="Model")
    body = context.add_context(model,context_type="Model",context_identifier="Body",
                               target_view="MODEL_VIEW",parent=main)
    parent = site_project
    for cls, name in (("IfcSite","场地"),("IfcBuilding","示例建筑"),("IfcBuildingStorey","首层")):
        obj=create(cls,name)
        aggregate.assign_object(model,products=[obj],relating_object=parent)
        parent=obj
    parent.Elevation=0.
    element = create("IfcWall","候选墙段 " + " / ".join(e["id"] for e in wall["edges"]))
    element.Description="仅转换一段建筑墙线，高度按首层层高估算，未扣除梁和洞口。"
    spatial.assign_container(model,products=[element],relating_structure=parent)
    shape=geometry.add_wall_representation(model,context=body,length=wall["length_mm"]/1000,
               thickness=wall["thickness_mm"]/1000,height=wall["height_mm"]/1000)
    geometry.assign_representation(model,product=element,representation=shape)
    # 局部 X 顺着墙长，转到全局 +Y。局部 Y 指向全局 -X，所以从右下角放置。
    pos = np.eye(4)
    pos[:2,:2]=[[0,-1],[1,0]]
    pos[:2,3]=[(wall["x_mm"]+wall["thickness_mm"])/1000,wall["y_mm"]/1000]
    geometry.edit_object_placement(model,product=element,matrix=pos,is_si=True)
    model.write(str(path))


def read_mesh(element):
    """用几何内核读取世界坐标，不复用写文件前的尺寸。几何内核默认返回米。"""
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords",True)
    shape = ifcopenshell.geom.create_shape(settings,element)
    points=np.array(shape.geometry.verts).reshape(-1,3)*1000
    faces=np.array(shape.geometry.faces).reshape(-1,3)
    return points, faces


def inspect_ifc(path,wall):
    """对比六个边界并从封闭网格独立计算体积，发现单位、方向或平移错误即停止。"""
    model=ifcopenshell.open(str(path))
    elements=model.by_type("IfcWall")
    if len(elements)!=1 or model.schema!="IFC4" or ifcopenshell.util.unit.calculate_unit_scale(model)!=.001:
        raise ValueError("模型应声明为 IFC4、毫米，且只有一段墙。")
    v,f=read_mesh(elements[0])
    lo,hi=v.min(axis=0),v.max(axis=0)
    want=np.array([wall["x_mm"],wall["y_mm"],0])
    size=np.array([wall["thickness_mm"],wall["length_mm"],wall["height_mm"]])
    err=np.max(np.abs([lo-want,hi-want-size]))
    if err>0.001:
        raise ValueError(f"墙体边界偏差 {err:.4f} 毫米，检查坐标变换。")
    from collections import Counter
    edges=Counter(tuple(sorted((a,b))) for face in f for a,b in zip(face,np.roll(face,1)))
    if set(edges.values())!={2}:
        raise ValueError("网格不闭合。")
    a,b,c=(v[f]-lo).transpose(1,0,2)
    volume=abs(float(np.sum(np.cross(a,b)*c)))/6e9
    if abs(volume-np.prod(size)/1e9)>1e-7:
        raise ValueError("回读体积与长方体手算值不符。")
    return dict(vertices_mm=v.tolist(),faces=f.tolist(),min_mm=lo.tolist(),max_mm=hi.tolist(),
                volume_m3=volume,max_error_mm=float(err))
