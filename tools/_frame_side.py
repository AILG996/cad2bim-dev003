# -*- coding: utf-8 -*-
"""R157 · 剔除容器框的副作用诊断: 为什么 005 的 F1 图框也被删了?

R156 实施后实测(005/architecture.dxf):
  好的一面: RF 的 frame_layer 从 "0#split" 变成真正的 "图框", bbox 从 163x409m 变成 **84x42m**,
            frames 数仍是 5, 但成员从 [F1..F5] 变成 [F2,F3,F4,F5,**RF**] —— RF 建起框了。
  坏的一面: **F1 的图框被同一条规则删掉了**, F1 退化成 "inferred#no-frame"(47x34m)。
            说明 F1 那张图框内部也完整包住了 >=2 个更小的候选矩形(极可能是框内的
            轴测/节点详图小框), 与"整幅底图外包络"被同一判据误伤。
所以不能靠"内含个数"单独定夺, 必须再加**尺度**这一维:
  真图框内部的小框数量少且面积极小(详图), 容器矩形的内部框则是**同量级的完整图框**。
本脚本把每个候选框的内部情况(个数/最大内部面积比/内部框自身尺寸)打印出来, 用于定阈值。
"""
import os
import sys

import ezdxf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from cad2bim.views.plan_splitter import _collect_candidate_frames  # noqa: E402


def area(f):
    return max(0.0, f[2] - f[0]) * max(0.0, f[3] - f[1])


def contains(o, i, tol=200.0):
    return (o[0] - tol <= i[0] and o[1] - tol <= i[1]
            and o[2] + tol >= i[2] and o[3] + tol >= i[3])


case = sys.argv[1] if len(sys.argv) > 1 else "005"
doc = ezdxf.readfile(os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf"))
allf = list(_collect_candidate_frames(doc.modelspace(), 30000.0, 20000.0))
print("case=%s 候选框 %d 个" % (case, len(allf)))

def collect_raw(msp, wmin, hmin):
    import inspect
    src = inspect.getsource(_collect_candidate_frames)
    return src

med = sorted(area(f) for f in allf)
m_area = med[len(med) // 2]
print("候选框面积中位 = %.0f m2 (%.0f x %.0f m 量级)"
      % (m_area / 1e6, (m_area ** 0.5) / 1000, (m_area ** 0.5) / 1000))

print("\n图层                 尺寸(m)        面积m2  内含候选 内部最大占比 内部同量级(>=0.25x)个数")
for f in sorted(allf, key=lambda x: -area(x)):
    ins = [g for g in allf if g is not f and contains(f, g)]
    big = [g for g in ins if area(g) >= 0.25 * area(f)]
    rmax = max((area(g) / area(f) for g in ins), default=0.0)
    w, h = f[2] - f[0], f[3] - f[1]
    flag = ""
    if f[4] not in ("图框",) and w > 120000:
        flag = "  <== 巨型非图框层"
    print("  %-20r %5.0f x %5.0f %8.0f %6d %10.3f %10d%s"
          % (str(f[4])[:20], w / 1000, h / 1000, area(f) / 1e6, len(ins), rmax, len(big), flag))
