# 体验 01　两条墙边怎样变成一段三维墙

**先打开 [墙段对照页](01_墙段对照.html)，今天只看一段墙。** 先点“重叠看”，再写一句你观察到的差别。你可以下载本地记录，也可以直接在讨论里说。程序不会根据选择自动改模型。

## 你只需要做两件事

1. **当样本裁判**　橙色表示公开参考，绿色表示本次估算。以虚线 0 为界，看看上下两端分别多了什么、少了什么。先记录现象，原因可以留空。
2. **当实习生**　只读页面底部的 `measure_pair`。猜一猜两条边都右移 100 毫米后，墙厚会不会变，再点按钮看结果。模拟不写入模型。

## 程序完成了哪几个动作

| 动作 | 代码位置 | 用什么核实 |
| --- | --- | --- |
| 从说明提取原点、轴距与层高 | [read_wall.py](read_wall.py) 的 read_spec | 对照 [001 说明](../../data/sample/001/instruction.md) |
| 在首层范围读取两端对齐的墙边 | read_plan、choose_pair | 5 对竖直候选中按长度选最长的一对，编号 E78A 与 E78B |
| 量长、量厚 | measure_pair | 10860 − 7720 = 3140 毫米，120 − (−120) = 240 毫米 |
| 先按层高估算墙高 | [run.py](run.py) 的 convert | 查看 height_mm 是怎样取值的 |
| 写出并重读 | [ifc_wall.py](ifc_wall.py) | [wall.ifc](result/wall.ifc) 的几何体积为 3.14 × 0.24 × 3.9 = 2.93904 立方米 |
| 独立查看参考 | [compare.py](compare.py) | 两个文件在同一坐标下只有一段相交参考墙，按长方体的八个顶点比较 |

## 怎样回到正式工程

本次对照时，[v0.1 构件清单](../../artifacts/sample/001/parts_v01.json) 中的 `W-F1-036` 来自同一对图元，平面和上下标高与练习结果一致。[主程序](../../src/cad2bim/pipeline_v01.py) 先用相邻两层的完成面标高确定上下端，再交给墙体识别函数。可以在文件里查找 `storey_elev_map` 和 `detect_walls_in_view`。

**[已自检]** 首次转换使用已安装的 Python 3.13、ezdxf 1.4.5、IfcOpenShell 0.9.0.post1 和 NumPy 2.5.5。生成端只读公开 001 建筑 DXF 和说明，隔离目录不含参考文件也可跑通。正式工程和本课分别有 10 项与 6 项测试，本次合计 16 项通过。

**待你判断**　输出范围为 0 到 3900 毫米。参考墙为 −800 到 2500 毫米。两端都有差异，只调总高度无法同时对齐。下一轮由你选先查墙底还是墙顶，再找图纸证据。不要把参考数值填回程序。

**范围**　只支持这一种带明确原点及轴向的说明和首层竖直等长墙边。暂未接入结构图、墙与梁的交接、基础及洞口。没有改动工程主线、正式产物、进度表或原始资料。

## 重新运行

直接查看页面无需安装程序。要重算请双击本目录的“重跑本课.cmd”。会更新本目录的 result 文件夹内两份练习结果和对照页。仅运行转换时，在本目录执行 `python run.py`。生成后单独执行 `python compare.py` 才会读取公开参考并刷新页面。

在 D 盘的开发003 工程目录执行 `python -m pytest -q tests lessons/01_wall/test_lesson.py --tb=short` 可复核测试。几何和数据应保持一致，IFC 创建时间及对象内部标识可能变化。

沿用项目的 Python 依赖。[ezdxf](https://github.com/mozman/ezdxf) 读取图纸，[IfcOpenShell](https://github.com/IfcOpenShell/IfcOpenShell) 写出实体并回读网格。墙体接口接收米，代码在写入入口统一换算。参见 [add_wall_representation](https://docs.ifcopenshell.org/autoapi/ifcopenshell/api/geometry/add_wall_representation/index.html)。
