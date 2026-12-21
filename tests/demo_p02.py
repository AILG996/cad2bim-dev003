"""构造独立验收样本，经 P01 生成隔离清单后再走 P02，不改动公开题。"""

from pathlib import Path
from tempfile import TemporaryDirectory

import ezdxf

from cad2bim.p01 import check_pack
from cad2bim.p02 import build_viewer, process


def fixture(root: Path, output: Path):
    folder = root / "901"
    (folder / "input").mkdir(parents=True)
    text = """# 合成验收样例 · 901
仅供读图测试，输出 901.ifc。文件仅支持 IFC4，可用毫米，并在文件中声明单位。图纸单位为毫米。
## 建模范围
建出墙。设备不用建。
## 轴线和标高
以首层建筑平面 1 轴与 A 轴的交点为平面原点 (0, 0)，首层完成面为 0 米。正 X 由 1 轴指向 2 轴，两轴间距 1 米。正 Y 由 A 轴指向 B 轴，两轴间距 1 米。
## 建模要求
仅用于验证线段方向。
"""
    (folder / "instruction.md").write_text(text, encoding="utf8")
    focus = ""
    for name in ("architecture", "structure"):
        doc = ezdxf.new("R2013", setup=True)
        doc.header["$INSUNITS"] = 0 if name == "architecture" else 4
        space = doc.modelspace()
        ends = [
            ("纯竖向", (25, 0, -2), (25, 0, 8)),
            ("向右", (0, 5, 0), (20, 5, 0)),
            ("向左", (20, -5, 0), (0, -5, 0)),
            ("重合", (5, 0, 0), (5, 0, 0)),
            ("近重合", (15, 0, 0), (15, 0.0000001, 0)),
        ]
        for i, (layer, a, b) in enumerate(ends):
            doc.layers.add(layer, color=i + 1, linetype="DASHED" if i == 1 else "Continuous")
            ent = space.add_line(a, b, dxfattribs={"layer": layer})
            if i == 0 and name == "architecture":
                focus = "901:architecture:" + ent.dxf.handle
        block = doc.blocks.new("内部测试", base_point=(1, 2, 3))
        block.add_line((10, 10), (12, 12))
        space.add_blockref(block.name, (8, 9))
        space.add_lwpolyline([(0, 0), (20, 10)])
        doc.layout().add_line((0, 0), (1, 1))
        doc.saveas(folder / "input" / f"{name}.dxf")
    run, report = check_pack(root, "synthetic", output, expected=["901"])
    if report["blocked"]:
        raise ValueError(report["blocked"])
    return run / "manifest.json", focus


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        manifest, focus = fixture(Path(temp), Path("artifacts/p02/demo_source"))
        run, report = process(manifest, Path("artifacts/p02"))
        build_viewer(run, report, focus)
        print(run / "index.html")
