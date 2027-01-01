# -*- coding: utf-8 -*-
"""R179 · prelim 建框失败的另一半真相: 标题可能本来就写在图框**外面**。

本轮实测(prelim_v4 全景):
  建框率 100% 的题: 001/003/006/007/008/009
  建框率不足: 005=0%(已修 0->98 构件) / **010=0%** / 004=40% / 002=75%
  而 _prelim_frame_gain 显示:
    010 有 **26 个候选框**, 但 **9 个标题命中 0 个框**(不是没框, 是标题不在框里)
    002 有 6 个框, 标题只命中那个巨型容器(真框没包住标题)
    004 只有 F5 的标题命中 INSERT:A1
`plan_splitter` 的认领判据是 `x0<=t.x<=x1 and y0<=t.y<=y1`(**标题中心必须落在框内**)。
但工程出图里**图名写在图框外**(下方标题栏、左侧竖排图名)是常见画法, 此时该判据必然 0 命中,
表现就是"明明有图框, 却全部退化成 fallback / 建不起 frame"。

本脚本只量一件事: 每个标题到**最近候选框**的距离, 以及它相对该框的**方位**
(下/上/左/右/内)。若普遍是"框下方 0~8m"这类短距, 则修法就是把认领判据从
"中心在框内"扩展为"中心在框内 或 距框边缘 <= D 且方位符合图名习惯", 属**修正输入识别**, 不放宽任何门禁。
"""
import os
import sys

import ezdxf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from cad2bim.views.plan_splitter import _collect_candidate_frames, parse_floor_plan_title  # noqa: E402
from cad2bim.views.dxf_utils import get_text_content, get_text_anchor_xy  # noqa: E402

for case in (sys.argv[1:] or ["010", "002", "004"]):
    p = os.path.join(ROOT, "data", "preliminary", case, "input", "architecture.dxf")
    if not os.path.exists(p):
        continue
    try:
        doc = ezdxf.readfile(p)
    except Exception as e:
        print("%s 读取失败 %s" % (case, str(e)[:40]))
        continue
    msp = doc.modelspace()
    allf = list(_collect_candidate_frames(msp, 15000.0, 10000.0))
    titles = {}
    for ent in msp.query("TEXT MTEXT"):
        try:
            t = parse_floor_plan_title(str(get_text_content(ent) or "").strip())
        except Exception:
            continue
        if t and t["view_id"] not in titles:
            try:
                x, y = get_text_anchor_xy(ent)
            except Exception:
                continue
            titles[t["view_id"]] = (float(x), float(y))
    print("\n########## prelim/%s  候选框 %d 个, 标题 %d 个 ##########" % (case, len(allf), len(titles)))
    if not allf or not titles:
        print("   框或标题为空, 无法判断")
        continue

    def d2box(b, x, y):
        dx = max(b[0] - x, 0.0, x - b[2])
        dy = max(b[1] - y, 0.0, y - b[3])
        return (dx * dx + dy * dy) ** 0.5

    ds, dirs = [], []
    for vid, (x, y) in sorted(titles.items()):
        hits = [f for f in allf if f[0] <= x <= f[2] and f[1] <= y <= f[3]]
        if hits:
            print("   %-6s 在框内 (%d 个)" % (vid, len(hits)))
            continue
        f = min(allf, key=lambda b: d2box(b, x, y))
        d = d2box(f, x, y)
        cx, cy = (f[0] + f[2]) / 2, (f[1] + f[3]) / 2
        if y < f[1]:
            pos = "框下方"
        elif y > f[3]:
            pos = "框上方"
        elif x < f[0]:
            pos = "框左侧"
        else:
            pos = "框右侧"
        ds.append(d)
        dirs.append(pos)
        print("   %-6s 框外, 距最近框 %8.0f mm  %s  框=%.0fx%.0fm@%s"
              % (vid, d, pos, (f[2] - f[0]) / 1000, (f[3] - f[1]) / 1000, str(f[4])[:12]))
    if ds:
        D = np.array(ds)
        print("   => 框外标题 %d 个; 到最近框距离 p10/50/90 = %.0f / %.0f / %.0f mm"
              % (len(D), np.percentile(D, 10), np.percentile(D, 50), np.percentile(D, 90)))
        for th in (3000, 8000, 20000, 60000):
            print("      <= %6d mm: %d/%d" % (th, int((D <= th).sum()), len(D)))
        import collections
        print("      方位分布:", dict(collections.Counter(dirs)))
