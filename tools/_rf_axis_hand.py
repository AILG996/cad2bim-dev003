# -*- coding: utf-8 -*-
"""R139 · 005 RF 镜像还原的取证第一步: 轴号顺序到底说明什么?

上一轮已确立单点根因链: RF 视图 det=-1 被 alignment gate 拒建框
  -> 同时导致 005 slab 7.4% / wall 6.0% / railing 全类 partwise=0.00。
R100 我试过"放宽 det<0"打穿反幻觉测试并回退; 本轮走正确路子: **修正输入而不是放宽判据**——
先用图面轴号自身顺序判定该视图确实是镜像绘制, 再施加一次反射还原, 然后让还原后的坐标
重新走**原有** alignment gate(残差/P07/镜像检查一条不放松)。

本脚本只负责第一步取证, 必须回答三个问题才允许进入实现:
  Q1 同题已建框的 F1~F5 里, 字母轴沿哪个坐标递增? 数字轴沿哪个坐标递增? (建立"标准手性"基线)
  Q2 RF 与之相比, 是**两个都反**(=旋转180°, 手性不变, det=+1, 本不该被拒) 还是**只有一个反**
     (=镜像, det=-1, 与实测 det=-1.000 吻合)?
  Q3 RF 的轴间距序列与 F5 是否一致(镜像不改变间距), 若一致则反射后能对齐; 若不一致,
     说明 det=-1 来自轴号误识别, **不能反射还原**, 维持 held 才是对的。
只读取证, 不改任何生产代码。
用法: python tools/_rf_axis_hand.py [case]
"""
import json
import os
import sys

import numpy as np
import ezdxf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from cad2bim.geo.grid_aligner import _extract_axes_in_view  # noqa: E402

case = sys.argv[1] if len(sys.argv) > 1 else "005"
doc = ezdxf.readfile(os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf"))
art = os.path.join(ROOT, "artifacts", "sample_v2", case)
views = json.load(open(os.path.join(art, "views.json"), encoding="utf-8"))
views = views if isinstance(views, list) else views.get("views", [])
frames = json.load(open(os.path.join(art, "frames.json"), encoding="utf-8"))
if isinstance(frames, dict):
    frames = frames.get("frames") or list(frames.values())
have = {f.get("view_id") for f in frames if isinstance(f, dict)}

spec = json.load(open(os.path.join(art, "spec.json"), encoding="utf-8")) if os.path.exists(
    os.path.join(art, "spec.json")) else {}
print("case=%s  spec 键=%s" % (case, list(spec)[:8]))
for k in ("pos_x_axes", "pos_y_axes", "origin_axes"):
    if k in spec:
        print("   %s = %s" % (k, spec[k]))

rows = {}
print("\n视图   有frame  字母轴(名@坐标)                     数字轴(名@坐标)")
for v in views:
    vid = v.get("view_id")
    bb = v.get("bbox_mm")
    if not bb:
        continue
    try:
        va, ha = _extract_axes_in_view(doc, bb)
    except Exception as e:  # noqa: BLE001
        print("%-6s 提取失败 %s" % (vid, e))
        continue
    letters = {k: val for k, val in va.items() if str(k).isalpha()}
    letters2 = {k: val for k, val in ha.items() if str(k).isalpha()}
    digits = {k: val for k, val in va.items() if str(k).isdigit()}
    digits2 = {k: val for k, val in ha.items() if str(k).isdigit()}
    L = letters or letters2
    D = digits or digits2
    lside = "v" if letters else "h"
    dside = "v" if digits else "h"
    rows[vid] = {"L": L, "D": D, "lside": lside, "dside": dside}
    print("%-6s %-7s  %s轴 %s" % (vid, "有" if vid in have else "**无**", lside,
                                  sorted(L.items(), key=lambda x: x[1])[:6]))
    print("        %-7s  %s轴 %s" % ("", dside, sorted(D.items(), key=lambda x: x[1])[:6]))

ok = [k for k in rows if k in have]
if ok and "RF" in rows:
    ref = ok[0]
    print("\n=== 手性对照(以 %s 为基线) ===" % ref)
    for vid, d in rows.items():
        # 同名字母轴在两个视图里的相对顺序是否一致
        common = [k for k in d["L"] if k in rows[ref]["L"]]
        if len(common) >= 2:
            a = sorted(common, key=lambda k: d["L"][k])
            b = sorted(common, key=lambda k: rows[ref]["L"][k])
            print("   %-4s 字母轴顺序 %s vs 基线 %s -> %s"
                  % (vid, "".join(a), "".join(b), "同向" if a == b else "**反向**"))
        cd = [k for k in d["D"] if k in rows[ref]["D"]]
        if len(cd) >= 2:
            a2 = sorted(cd, key=lambda k: d["D"][k])
            b2 = sorted(cd, key=lambda k: rows[ref]["D"][k])
            print("   %-4s 数字轴顺序 %s vs 基线 %s -> %s"
                  % (vid, "".join(a2), "".join(b2), "同向" if a2 == b2 else "**反向**"))
    # 间距序列一致性(镜像不应改变间距)
    print("\n=== 间距序列一致性(Q3) ===")
    for vid, d in rows.items():
        for tag, mp in (("字母", d["L"]), ("数字", d["D"])):
            vals = sorted(mp.values())
            if len(vals) >= 3:
                gaps = [round(vals[i + 1] - vals[i]) for i in range(len(vals) - 1)]
                print("   %-4s %s轴 间距 %s" % (vid, tag, gaps[:8]))
