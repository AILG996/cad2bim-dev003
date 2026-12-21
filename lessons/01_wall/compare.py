"""转换完成以后，独立打开公开参考模型作对照。这里不写 IFC，也不更新识别规则。"""
from pathlib import Path
import json
from itertools import product
import numpy as np
import ifcopenshell
from ifc_wall import read_mesh,inspect_ifc

HERE = Path(__file__).resolve().parent
RESULT=HERE/"result"


def find_match(reference, mesh):
    """在同一坐标系中按包围盒交并比找唯一匹配。仅把无开洞的轴对齐长方体作为本课参照。"""
    lo,hi=np.array(mesh["min_mm"]),np.array(mesh["max_mm"])
    model=ifcopenshell.open(str(reference))
    matches=[]
    for obj in model.by_type("IfcWall"):
        v,f=read_mesh(obj)
        a,b=v.min(axis=0),v.max(axis=0)
        overlap=np.prod(np.maximum(0,np.minimum(hi,b)-np.maximum(lo,a)))
        if overlap<=0:
            continue
        ratio=overlap/(np.prod(b-a)+np.prod(hi-lo)-overlap)
        matches.append((ratio,obj,v,a,b))
    matches.sort(key=lambda x:x[0],reverse=True)
    if not matches or matches[0][0]<0.25 or (len(matches)>1 and matches[0][0]-matches[1][0]<0.1):
        raise ValueError("没有唯一可信的候选参考墙。请检查坐标和范围，暂不出对照结论。")
    ratio,obj,v,a,b=matches[0]
    # 有洞、斜墙或复杂轮廓不能只凭包围盒断言尺寸一致。
    corners={tuple(row) for row in np.round(list(product(*zip(a,b))),3)}
    if len(v)!=8 or len(corners)!=8 or {tuple(x) for x in np.round(v,3)}!=corners:
        raise ValueError("匹配对象不是简单长方体，本课的对照方法不适用。")
    return dict(step_id=obj.id(),guid=obj.GlobalId,schema=model.schema,score=float(ratio),
                candidate_count=len(matches),min_mm=a.tolist(),max_mm=b.tolist(),
                plan_error_mm=float(max(abs(a[:2]-lo[:2]).max(),abs(b[:2]-hi[:2]).max())))


def compare():
    data=json.loads((RESULT/"evidence.json").read_text(encoding="utf-8"))
    data["mesh"]=inspect_ifc(RESULT/"wall.ifc",data["wall"])
    ref=HERE.parents[1]/"data"/"sample"/"001"/"reference.ifc"
    data["reference"]=find_match(ref,data["mesh"])
    page=(HERE/"view.html").read_text(encoding="utf-8")
    # 只嵌入这一次的可视化数据，浏览器离线即可查看。
    embedded=json.dumps(data,ensure_ascii=False,allow_nan=False).replace("<",r"\u003c")
    out=HERE/"01_墙段对照.html"
    out.write_text(page.replace("__DATA__",embedded),encoding="utf-8")
    print("独立对照",data["reference"])
    print("对照页",out)


if __name__=="__main__":
    compare()
