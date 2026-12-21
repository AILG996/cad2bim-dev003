"""第一轮只完成一个可观察动作。运行 python run.py 后打开本目录的对照页。"""
from pathlib import Path
import inspect
import json
from read_wall import read_spec,read_plan,choose_pair,measure_pair
from ifc_wall import write_ifc,inspect_ifc

HERE=Path(__file__).resolve().parent
# 这里只指定练习资料所在的目录。所有几何来自图纸和说明。
SOURCE=HERE.parents[1]/"data"/"sample"/"001"


def convert(source,output):
    """读取输入并输出墙体与过程记录。生成环节不使用参考模型。"""
    spec=read_spec((source/"instruction.md").read_text(encoding="utf-8-sig"))
    plan,edges=read_plan(source/"input"/"architecture.dxf",spec)
    wall,count=choose_pair(edges)
    # 本次有意保留可检验的假设。层高不一定等于实际墙高。
    wall["height_mm"]=spec["floor_mm"]
    output.mkdir(exist_ok=True,parents=True)
    path=output/"wall.ifc"
    write_ifc(wall,path)
    mesh=inspect_ifc(path,wall)
    data=dict(spec=spec,wall=wall,count=count,plan=plan,mesh=mesh,code=inspect.getsource(measure_pair))
    (output/"evidence.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    print("墙边候选对数",count,"选中",[e["id"] for e in wall["edges"]])
    print("回读边界（毫米）",mesh["min_mm"],mesh["max_mm"])
    print("网格体积（立方米）",mesh["volume_m3"],"最大边界误差（毫米）",mesh["max_error_mm"])
    return data


if __name__=="__main__":
    convert(SOURCE,HERE/"result")
