# -*- coding: utf-8 -*-
"""R78 · 反查参考件 IfcRailing 的 DXF handle, 看它们的**真实来源图层与线段长度**。

为什么这样查: 参考件的构件 Name 形如 `栏杆扶手:900mm:878782`, 末段就是源 DXF 的 entity handle。
  这是唯一能"不靠猜"就把参考的 17 件栏杆对应回图纸实体的路径, 一次到位回答:
    - F1 层 z 0..900 那 5 件, 到底画在哪个图层、是不是单根短线;
    - 它们与被 `ln > 10000` 上限挡掉的那批 14~21m 长线是不是同一批(决定该不该放宽上限);
    - 以及它们是否在块内(通道 A 的 max_depth 展开是否覆盖到)。
用法: python tools/_ref_rail_handles.py [case ...]
"""
import json
import os
import re
import sys

import ezdxf
import ifcopenshell

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))

# 终端是 GBK, 直接 print 中文图层名会乱码; 统一落到 UTF-8 文件再读
_OUT = open(os.path.join(ROOT, "artifacts", "_ref_rail_handles.txt"), "w", encoding="utf-8")


import builtins


def print(*args, **kw):  # noqa: A001 - 局部遮蔽, 仅为强制 UTF-8 落盘
    builtins.print(*args, file=_OUT, flush=True)

for case in (sys.argv[1:] or ["001"]):
    ref = os.path.join(ROOT, "data", "sample", case, "reference.ifc")
    dx = os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf")
    st = os.path.join(ROOT, "data", "sample", case, "input", "structure.dxf")
    if not os.path.exists(ref):
        print("skip", case)
        continue
    m = ifcopenshell.open(ref)
    handles = []
    pat = re.compile(r"([0-9A-Fa-f]{4,})\s*$")
    for e in m:
        if e.is_a() != "IfcRailing":
            continue
        nm = str(getattr(e, "Name", "") or "")
        g = pat.search(nm)
        handles.append((nm, g.group(1) if g else None))
    print("\n===== %s : reference IfcRailing %d 件, Name 末段抽到 handle %d 个 ====="
          % (case, len(handles), sum(1 for _n, h in handles if h)))
    for nm, h in handles[:20]:
        print("   %-42s -> %s" % (nm[:42], h))

    for path in (dx, st):
        if not os.path.exists(path):
            continue
        doc = ezdxf.readfile(path)
        want = {h.upper() for _n, h in handles if h}
        found = {}
        for blk in doc.blocks:          # 遍历整个块表(含模型空间与各块定义内实体)
            for e in blk:
                try:
                    h = e.dxf.handle.upper()
                except Exception:  # noqa: BLE001
                    continue
                if h in want:
                    found[h] = e
        print("\n--- %s 命中 %d/%d ---" % (os.path.basename(path), len(found), len(want)))
        for h, e in found.items():
            et = e.dxftype()
            lay = e.dxf.layer
            info = ""
            if et == "LINE":
                s, t = e.dxf.start, e.dxf.end
                info = "len=%.0f  (%.0f,%.0f)->(%.0f,%.0f)" % (
                    ((t.x - s.x) ** 2 + (t.y - s.y) ** 2) ** 0.5, s.x, s.y, t.x, t.y)
            elif et == "LWPOLYLINE":
                pts = [(p[0], p[1]) for p in e.get_points("xy")]
                tot = sum(((pts[i + 1][0] - pts[i][0]) ** 2 + (pts[i + 1][1] - pts[i][1]) ** 2) ** 0.5
                          for i in range(len(pts) - 1))
                info = "verts=%d 折线总长=%.0f closed=%s" % (len(pts), tot, e.closed)
            else:
                info = "(非线段类型)"
            # 所属块名(判断是否在块定义里)
            owner = ""
            try:
                owner = e.dxf.owner
            except Exception:  # noqa: BLE001
                pass
            blk = ""
            if owner:
                try:
                    blk = doc.blocks.get(owner).name
                except Exception:  # noqa: BLE001
                    blk = "?"
            print("   %s  layer=%-34r type=%-11s block=%-14s %s"
                  % (h, lay, et, blk[:14], info))
