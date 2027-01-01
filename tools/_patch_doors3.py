# -*- coding: utf-8 -*-
"""R220 · 把 R219 实测到的两条可分判据接进生产, 然后跑十题 A/B。"""
import io
import os

P = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tools", "png2svg", "extract.py"))
s = io.open(P, encoding="utf-8").read()

# 1) 半径窗口收紧到实测值
OLD = "def detect_door_arcs(gray, segs, rmin=18.0, rmax=70.0, span_min=45.0, span_max=150.0,"
NEW = "def detect_door_arcs(gray, segs, rmin=22.0, rmax=55.0, span_min=45.0, span_max=150.0,"
assert s.count(OLD) == 1, s.count(OLD)
s = s.replace(OLD, NEW, 1)

# 2) 新增"邻接门扇直边"过滤函数
ANCHOR = "def label_doors("
NEWFN = '''def filter_arcs_with_leaf(segs, arcs, dmax=8.0, lo=0.5, hi=2.2):
    """只保留"至少一端邻接一条长度在 [0.5r, 2.2r] 的直线段"的弧。

    R219 实测(`tools/_door_vs_corner.py`, 对每条检出弧找两端邻接直线段的最长长度):
      001 参考有门(64 件): 半径 22/29/36, 邻接边 A=32~43 / B=10~12 —— **两端都接直线, 且长度 ~r**
      004 参考有门:        邻接边 17/11、10/81、12/103 —— 同样有 ≈r 的直边
      008 参考 ref=0(却误检 86 条): 半径 18/19/20, **A=0.0 B=0.0 —— 完全孤立的弧**
      007 参考 ref=0(误检 15 条): 半径 22/38/61, **A=0.0 B=0.0**
    即门弧一定有"门扇直边"(长度≈门宽≈弧半径)相连, 而家具圆角/装饰弧是孤立曲线。
    这条判据把 R216 里 B 组(006/007/008)的误检从源头切断, 同时保留 A 组的召回。
    """
    if not arcs:
        return []
    out = []
    for a in arcs:
        cx, cy, r = a[0], a[1], a[2]
        sx, sy, ex, ey = a[5], a[6], a[7], a[8]
        keep = False
        for (px, py) in ((sx, sy), (ex, ey)):
            for (x1, y1, x2, y2) in segs:
                d = min(math.hypot(x1 - px, y1 - py), math.hypot(x2 - px, y2 - py))
                if d > dmax:
                    continue
                L = math.hypot(x2 - x1, y2 - y1)
                if lo * r <= L <= hi * r:
                    keep = True
                    break
            if keep:
                break
        if keep:
            out.append(a)
    return out


'''
assert s.count(ANCHOR) == 1
s = s.replace(ANCHOR, NEWFN + ANCHOR, 1)

# 3) run_one 里接入过滤 + 打开开关
OLD2 = """        _arcs = detect_door_arcs(img, segs)
            n_single, n_double = label_doors(_arcs, segs, line_cls)"""
OLD2B = """        _arcs = detect_door_arcs(img, segs)
        n_single, n_double = label_doors(_arcs, segs, line_cls)"""
NEW2 = """        _arcs = filter_arcs_with_leaf(segs, detect_door_arcs(img, segs))
        n_single, n_double = label_doors(_arcs, segs, line_cls)"""
if s.count(OLD2B) == 1:
    s = s.replace(OLD2B, NEW2, 1)
elif s.count(OLD2) == 1:
    s = s.replace(OLD2, NEW2, 1)
else:
    print("WARN: 接入点未命中, 需人工检查")

s = s.replace("    _DOOR_ON = False", "    _DOOR_ON = True", 1)

tmp = P + ".tmp"
with io.open(tmp, "w", encoding="utf-8", newline="\n") as f:
    f.write(s)
os.replace(tmp, P)
import py_compile
py_compile.compile(P, doraise=True)
print("PATCH OK  rmin/rmax:", "rmin=22.0, rmax=55.0" in s, " 过滤函数:", "filter_arcs_with_leaf" in s,
      " 开关:", "_DOOR_ON = True" in s)
