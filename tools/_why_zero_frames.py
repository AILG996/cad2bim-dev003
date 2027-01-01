# -*- coding: utf-8 -*-
"""R172 · prelim/005 一个 frame 都建不起来(实测 frames=0, 5 个视图全空), 查它的图框到底长什么样。

已确认的事实链:
  - R171 用新代码重跑 prelim, 八题 v3/v4 四项指标(frames/view_id/views/held)全部一致 => R164 零回归;
  - 但 prelim 侧收益≈0, 因为标题"没有真图框可优先";
  - 本轮对比暴露 prelim 的真实惨状: **005 frames=0**(5 视图), 004 只有 2/5 frame, 002 只有 3/4;
    sample 五题最少也有 4 个 frame, 从未出现 0。
  - R169 修正探针后实测: prelim/005 的 `_collect_candidate_frames` 返回 **0 个候选框**(阈值 15x10m)。
所以问题非常具体: **这题的图框为什么一个都收集不到?** 可能性:
  (a) 图框不是一条闭合多段线, 而是**四条独立 LINE** 拼成 -> LWPOLYLINE/POLYLINE 收集器看不见;
  (b) 图框在 INSERT 块内(块名不含关键词, 或被 min_hits 过滤掉);
  (c) 图框是闭合多段线但**尺寸低于 15000x10000 mm 阈值**(图纸比例小, 例如按 1:100 出图 -> 11.9x8.4 m);
  (d) 图纸根本没有图框(只有轴网与图名) -> 那 0 frame 是分幅判据过严, 应走兜底而不是归零。
本脚本分别验证四条: 统计实体类型/图层、列最大闭合多段线尺寸、扫 INSERT 内多段线、
并按 (c) 用更低阈值重试收集。只读诊断。
"""
import os
import re
import sys
from collections import Counter

import ezdxf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from cad2bim.views.plan_splitter import _collect_candidate_frames  # noqa: E402

case = sys.argv[1] if len(sys.argv) > 1 else "005"
pack = "preliminary"
p = os.path.join(ROOT, "data", pack, case, "input", "architecture.dxf")
doc = ezdxf.readfile(p)
msp = doc.modelspace()

print("########## %s/%s ##########" % (pack, case))
print("图层数 = %d, 块定义数 = %d" % (len(list(doc.layers)), len(list(doc.blocks))))

# (a)(c) 全图闭合多段线尺寸排行
pl = []
for blk in doc.blocks:
    for e in blk:
        try:
            if e.dxftype() != "LWPOLYLINE":
                continue
            pts = [(float(q[0]), float(q[1])) for q in e.get_points("xy")]
        except Exception:  # noqa: BLE001
            continue
        if len(pts) < 4:
            continue
        xs = [q[0] for q in pts]
        ys = [q[1] for q in pts]
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        if w * h < 1e8:      # <100 m2 不看
            continue
        pl.append((blk.name, e.dxf.layer, w, h, len(pts), bool(e.closed)))
pl.sort(key=lambda x: -x[2] * x[3])
print("\n(a)(c) 图中 >=100 m2 的闭合/大 LWPOLYLINE 共 %d 个, 前 12:" % len(pl))
for bn, ly, w, h, n, cl in pl[:12]:
    print("   blk=%-16r layer=%-20r %6.1f x %6.1f m  点=%-3d 闭合=%s"
          % (bn[:16], str(ly)[:20], w / 1000, h / 1000, n, cl))

# (a) 是否有四条独立 LINE 拼成的大矩形
biglines = []
for blk in doc.blocks:
    for e in blk:
        try:
            if e.dxftype() != "LINE":
                continue
            s, t = e.dxf.start, e.dxf.end
        except Exception:  # noqa: BLE001
            continue
        L = ((t.x - s.x) ** 2 + (t.y - s.y) ** 2) ** 0.5
        if L > 20000.0:
            biglines.append((blk.name, e.dxf.layer, L))
print("\n(a) 长度 >20 m 的独立 LINE 共 %d 条 (前 6 图层统计: %s)"
      % (len(biglines), dict(Counter(b[1] for b in biglines).most_common(6))))

# (b) INSERT 块统计
ins = Counter()
for e in msp.query("INSERT"):
    try:
        ins[(e.dxf.name, e.dxf.layer)] += 1
    except Exception:  # noqa: BLE001
        continue
print("\n(b) msp 里 INSERT 前 8: %s" % dict(list(ins.most_common(8))))

# (c) 降阈值重试收集
for wmin, hmin in ((15000.0, 10000.0), (8000.0, 6000.0), (4000.0, 3000.0)):
    got = list(_collect_candidate_frames(msp, wmin, hmin))
    print("(c) 阈值 %6.0f x %6.0f mm -> 候选框 %d 个%s"
          % (wmin, hmin, len(got), ("  例: " + ", ".join("%.0fx%.0f" % ((f[2]-f[0])/1000, (f[3]-f[1])/1000)
                                                        for f in got[:4])) if got else ""))

# (d) 轴网与图名是否存在(证明图纸有内容, 只是没图框)
gv = sum(1 for e in doc.modelspace() if e.dxftype() in ("LINE", "LWPOLYLINE"))
print("\n(d) msp LINE/LWPOLYLINE 共 %d 个; 文字 %d 个"
      % (gv, sum(1 for _ in msp.query("TEXT MTEXT"))))
