# -*- coding: utf-8 -*-
"""R78b · F1 框内那两个"非英文栏杆图层"到底是什么(层名/类型/长度/几何)。

已知: _is_railing_layer 命中的图层里, A-FLOR-RAIL 是 14~21m 长线, 而 tests/test_batch_001_005.py:457-496
      有一条**刻意写的反例守卫**——"F1 的那条 15m 散水线不应建成 railing"(`ln > 10000` 上限就是为它存在的),
      我按 R75 工单去放宽它, 当场把这条测试打穿, 已回退。
      => 说明 F1 的 14~21m 长线**本来就该被丢**, 参考件 0..900 带的短栏板必然来自别处。
      iter_filtered_entities(max_depth=2) 比 msp 直扫多出的 19 个实体来自两个中文图层, 本探针查它。
"""
import json
import math
import os
import sys

import builtins
import ezdxf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from cad2bim.views.dxf_utils import iter_filtered_entities  # noqa: E402
from cad2bim.elements.stair_railing_detector import _is_railing_layer  # noqa: E402

out = open(os.path.join(ROOT, "artifacts", "_rail_layers.txt"), "w", encoding="utf-8")


def P(*a):
    builtins.print(*a, file=out, flush=True)


case = sys.argv[1] if len(sys.argv) > 1 else "001"
doc = ezdxf.readfile(os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf"))

# 全部图层名(含中文), 以及 _is_railing_layer 对它们的态度
rows = {}
for blk in doc.blocks:
    for e in blk:
        try:
            lay = e.dxf.layer
        except Exception:  # noqa: BLE001
            continue
        r = rows.setdefault(lay, [0, set()])
        r[0] += 1
        r[1].add(e.dxftype())

cand = [l for l in rows if any(k in l for k in ("栏杆", "扶手", "栏板", "护栏", "RAIL"))]
P("图层名含栏杆/扶手/栏板/护栏/RAIL 的全部图层:")
for l in sorted(cand, key=lambda x: -rows[x][0]):
    P("   %-44r n=%-4d types=%s  _is_railing_layer=%s"
      % (l, rows[l][0], sorted(rows[l][1]), _is_railing_layer(l)))

vb = {}
d = json.load(open(os.path.join(ROOT, "artifacts", "sample_v2", case, "views.json"), encoding="utf-8"))
for v in (d if isinstance(d, list) else d.get("views", [])):
    vb[v.get("view_id") or v.get("id")] = v.get("bbox_mm") or v.get("bbox")

P("\n每个候选图层在各视图框内的子段长度分布:")
for vid, bb in vb.items():
    if not bb:
        continue
    x0, y0, x1, y1 = bb
    acc = {}
    for blk in doc.blocks:
        for e in blk:
            try:
                lay = e.dxf.layer
            except Exception:  # noqa: BLE001
                continue
            if lay not in cand:
                continue
            et = e.dxftype()
            pairs = []
            if et == "LINE":
                s, t = e.dxf.start, e.dxf.end
                pairs = [((s.x, s.y), (t.x, t.y))]
            elif et == "LWPOLYLINE":
                pts = [(p[0], p[1]) for p in e.get_points("xy")]
                if e.closed and len(pts) > 2:
                    pts.append(pts[0])
                pairs = list(zip(pts, pts[1:]))
            else:
                acc.setdefault(lay, []).append(("非线段", et, 0.0))
                continue
            for a, b in pairs:
                mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
                if x0 <= mx <= x1 and y0 <= my <= y1:
                    acc.setdefault(lay, []).append(("段", et, math.hypot(b[0] - a[0], b[1] - a[1])))
    for lay, items in sorted(acc.items()):
        L = sorted(x[2] for x in items if x[2] > 0)
        if not L:
            P("  %-4s %-40r 无线段(类型: %s)" % (vid, lay, sorted({x[1] for x in items})))
            continue
        le10 = sum(1 for x in L if x <= 10000)
        P("  %-4s %-40r n=%-3d 中位=%8.0f 最长=%9.0f <=10000mm:%d  >10000mm:%d"
          % (vid, lay, len(L), L[len(L) // 2], L[-1], le10, len(L) - le10))
P("\n(判读: 若 F1 存在 <=10000mm 的栏杆线段却不建, 说明卡在其它过滤;"
  " 若 F1 只有 >10000mm 长线, 则该层证据本就与参考件的短栏板无关。)")
