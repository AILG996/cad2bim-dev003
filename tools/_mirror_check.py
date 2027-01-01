# -*- coding: utf-8 -*-
"""R95 · 005 RF 坡屋顶平面: det=-1 的镜像到底是"仰视投影"还是"轴号识别错了"?

现状: grid_aligner.py:825-832 用轴号坐标递增方向推出正 X/Y 基向量 ux_vec/uy_vec,
      若 det<0(左手系) 直接 raise 拒绝建框 -> 005 RF 整层不建(参考 z>=19000 带 6.0% 墙点候选为 0)。
      held.json 里另一处同类记录是 `det=-1.000` 的"朝向标志异常"。
判据(全程只用图面信息, 不读参考件):
  取 005 已建框的标准层(F1)与未建框的 RF, 分别提取各自视图框内的字母轴号(数字轴同理)与 x 坐标,
  比较"字母顺序 vs x 递增方向":
    同号同向  -> RF 与标准层手性一致, det=-1 另有原因(轴号误识别/缺轴), **不可反射还原**;
    同号反向  -> RF 确为镜像投影(仰视/第三角), **反射还原后再过原 gate 是正确做法**;
    RF 取不到轴号 -> 该视图根本没有可用轴号证据, 维持 held 是对的, ①关闭。
用法: python tools/_mirror_check.py [case]
"""
import json
import os
import re
import sys

import ezdxf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

case = sys.argv[1] if len(sys.argv) > 1 else "005"
art = os.path.join(ROOT, "artifacts", "sample_v2", case)
doc = ezdxf.readfile(os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf"))

views = json.load(open(os.path.join(art, "views.json"), encoding="utf-8"))
views = views if isinstance(views, list) else views.get("views", [])
frames = json.load(open(os.path.join(art, "frames.json"), encoding="utf-8"))
if isinstance(frames, dict):
    frames = frames.get("frames") or list(frames.values())
fmap = {f.get("view_id"): f for f in frames if isinstance(f, dict)}

LET = re.compile(r"^[A-K]$")
NUM = re.compile(r"^[1-9][0-9]?$")


def texts_in(bbox):
    x0, y0, x1, y1 = bbox
    out = []
    for e in doc.modelspace():
        et = e.dxftype()
        if et in ("TEXT", "MTEXT"):
            try:
                s = (e.dxf.text if et == "TEXT" else e.text).strip()
                ins = e.dxf.insert
                out.append((s, float(ins.x), float(ins.y)))
            except Exception:  # noqa: BLE001
                continue
        elif et == "INSERT":
            try:
                for a in e.attribs:
                    out.append((str(a.dxf.text).strip(), float(e.dxf.insert.x), float(e.dxf.insert.y)))
            except Exception:  # noqa: BLE001
                continue
    return [(s, x, y) for s, x, y in out
            if s and x0 <= x <= x1 and y0 <= y <= y1]


print("case=%s  views=%d frames=%d (已建框: %s)"
      % (case, len(views), len(fmap), sorted(fmap)))

for v in views:
    vid = v.get("view_id")
    bb = v.get("bbox_mm")
    if not bb:
        continue
    ts = texts_in(bb)
    letters = sorted([(s, x, y) for s, x, y in ts if LET.fullmatch(s)], key=lambda t: t[1])
    nums = sorted([(s, x, y) for s, x, y in ts if NUM.fullmatch(s)], key=lambda t: t[2])
    tag = "已建框" if vid in fmap else "**未建框**"
    print("\n--- %s (%s) 文字 %d 个 ---" % (vid, tag, len(ts)))
    if letters:
        seq = "".join(s for s, _x, _y in letters)
        xs = [round(x) for _s, x, _y in letters]
        print("    字母轴 %s | 按 x 递增排序 = %s | x值 %s" % (
            " ".join("%s@%d" % (s, x) for s, x, _y in letters[:10]), seq, xs[:10]))
        asc = seq == "".join(sorted(seq))
        print("    => 字母顺序与 x 递增同向: %s" % ("是(标准)" if asc else "否(反向=>镜像特征)"))
    else:
        print("    字母轴: 视图框内一个都没取到")
    if nums:
        seqn = "".join(s for s, _x, _y in nums)
        print("    数字轴按 y 递增 = %s" % seqn)
    fr = fmap.get(vid)
    if fr:
        va = fr.get("v_axes_dxf_mm") or []
        print("    已建框记录的 v_axes 条数=%d 样例=%s" % (len(va), str(va[:3])[:120]))
