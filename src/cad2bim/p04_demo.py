"""合成小图。旋转基准、两扇共享子块的门、故意构造的环和未支持对象。"""

import ezdxf


def sample_document():
    doc = ezdxf.new("R2013", setup=True)
    doc.header["$INSUNITS"] = 4
    msp = doc.modelspace()
    baseline = doc.blocks.new("旋转基准")
    baseline.add_line((0, 0), (100, 0))
    baseline.add_text("终点", height=14, dxfattribs={"insert": (102, 0)})
    msp.add_blockref("旋转基准", (200, 0), dxfattribs={"rotation": 90})
    leaf = doc.blocks.new("共享门扇", base_point=(10, 5))
    leaf.add_line((10, 5), (110, 5))
    leaf.add_arc((10, 5), 100, 0, 90)
    leaf.add_line((10, 5), (10, 105))
    leaf.add_text("门", height=22, dxfattribs={"insert": (38, 35)})
    parent = doc.blocks.new("门组件")
    child = parent.add_blockref("共享门扇", (0, 0))
    child.add_attrib("编号", "M01", (16, -40), dxfattribs={"height": 18})
    left = msp.add_blockref("门组件", (360, 0))
    right = msp.add_blockref("门组件", (710, 0), dxfattribs={"xscale": -1})
    for ent, name in [(left, "左侧"), (right, "右侧")]:
        ent.add_attrib("位置", name, (ent.dxf.insert.x - 14, 123), dxfattribs={"height": 16})
    msp.add_line((165, -65), (745, -65))
    dim = msp.add_linear_dim(
        base=(360, -108),
        p1=(360, 0),
        p2=(710, 0),
        text="<>",
        override={"dimtxt": 14, "dimlfac": 1, "dimdec": 0},
    )
    dim.render()
    msp.add_mtext("共享子块", dxfattribs={"insert": (467, 148), "char_height": 17})
    a = doc.blocks.new("循环A")
    b = doc.blocks.new("循环B")
    a.add_blockref("循环B", (0, 0))
    b.add_blockref("循环A", (0, 0))
    msp.add_blockref("循环A", (180, -40))
    msp.add_xline((0, 0), (1, 0))
    # 环引用后继续读到此点，验证其他分支可以正常处理。
    msp.add_point((200, 100))
    return doc
