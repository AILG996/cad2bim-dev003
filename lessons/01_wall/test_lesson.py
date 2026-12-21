"""从工程目录运行 python -m pytest lessons/01_wall/test_lesson.py -q。"""
from pathlib import Path
import shutil
import pytest
import ifcopenshell
from ifcopenshell.validate import validate, json_logger
from read_wall import measure_pair, read_spec, choose_pair
from run import convert, SOURCE
from ifc_wall import inspect_ifc


def edge(x,low,high):
    return dict(x_mm=x,low_mm=low,high_mm=high,layer="WALL")


def test_move_both_edges():
    assert measure_pair(edge(-120,0,4000),edge(120,0,4000)) == (4000,240)
    assert measure_pair(edge(-20,0,4000),edge(220,0,4000)) == (4000,240)


def test_partial_overlap_and_order():
    a,b=edge(200,1000,3500),edge(0,0,2000)
    assert measure_pair(a,b)==measure_pair(b,a)==(1000,200)


def test_disjoint_or_same_line():
    for other in (edge(100,1200,1500),edge(0,300,400)):
        with pytest.raises(ValueError):
            measure_pair(edge(0,0,1000),other)


def test_reject_different_endpoints():
    with pytest.raises(ValueError):
        choose_pair([edge(0,0,3000),edge(200,20,3000)])


def test_reject_unknown_units():
    text=(SOURCE/"instruction.md").read_text(encoding="utf-8-sig")
    with pytest.raises(ValueError):
        read_spec(text.replace("图纸单位为毫米","图纸单位不明"))


def test_conversion_without_reference(tmp_path):
    # 把仅有的两份练习输入复制到隔离目录，证明转换不需要答案文件。
    src=tmp_path/"lesson"
    (src/"input").mkdir(parents=True)
    for name in ("instruction.md","input/architecture.dxf"):
        shutil.copyfile(SOURCE/name,src/name)
    result=convert(src,tmp_path/"out")
    path=tmp_path/"out"/"wall.ifc"
    obj=ifcopenshell.open(str(path))
    issues=json_logger()
    validate(obj,issues)
    assert not issues.statements,issues.statements
    assert [e["id"] for e in result["wall"]["edges"]]==["E78A","E78B"]
    assert result["mesh"]["min_mm"]==pytest.approx([-120,7720,0],abs=.001)
    assert result["mesh"]["max_mm"]==pytest.approx([120,10860,3900],abs=.001)
    assert result["mesh"]["volume_m3"]==pytest.approx(3.14*.24*3.9,abs=1e-8)
    # 故意把预期位置移错 100 毫米，回读应识别这个问题。
    wrong=dict(result["wall"],x_mm=result["wall"]["x_mm"]+100)
    with pytest.raises(ValueError,match="边界偏差"):
        inspect_ifc(path,wrong)
