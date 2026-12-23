"""回退本轮新加的「虚线共线累加」通道（实测证明对 15 题零产出、整图尺度会产生假轴）。

按**行标志**定位删除，不依赖换行符写法（本文件是 CRLF）。保留上一轮已验证的
INSERT 块几何判据与 dxf_utils 的三条改动。原子写。
"""

import os

p = "src/cad2bim/geo/grid_aligner.py"
lines = open(p, encoding="utf-8").read().splitlines(keepends=True)
n0 = len(lines)


def find(pred, start=0):
    for i in range(start, len(lines)):
        if pred(lines[i]):
            return i
    raise SystemExit(f"anchor not found from line {start}")


drop = set()


def mark(a, b):
    """标记闭区间 [a, b] 行号待删。"""
    for i in range(a, b + 1):
        drop.add(i)


# 1) 整个 _merge_collinear_runs 函数：从 def 行到下一个 def 行之前
a = find(lambda l: l.startswith("def _merge_collinear_runs("))
b = find(lambda l: l.startswith("def _extract_axes_in_view("), a + 1)
mark(a, b - 1)

# 2) v_runs/h_runs 声明块（含其上两条注释）
a = find(lambda l: "虚线轴线通道" in l)
b = find(lambda l: l.strip().startswith("h_runs: list["), a)
mark(a, b)

# 3) LINE 分支 else（以注释行定位，删到该块最后一行）
a = find(lambda l: "短段不再直接丢弃" in l)
a -= 1  # 上面的 else:
b = find(lambda l: "max(s.x, t.x)" in l, a)
mark(a, b)

# 4) LWPOLYLINE 分支 else（无注释，按两个 append 定位）
a = find(lambda l: "min(ay, by)" in l)
a -= 2  # else: 与 if dx <= 10.0:
b = find(lambda l: "max(ax, bx)" in l, a)
mark(a, b)

# 5) 补全段：从注释首行到 v_clusters 之前
a = find(lambda l: "虚线轴线补全" in l)
b = find(lambda l: l.strip().startswith("v_clusters = _cluster_coords_with_counts"), a)
mark(a, b - 1)

out = [l for i, l in enumerate(lines) if i not in drop]
s = "".join(out)
for bad in ("v_runs", "h_runs", "_merge_collinear_runs", "短段不再直接丢弃", "虚线轴线补全"):
    if bad in s:
        raise SystemExit(f"residual {bad!r}: {[l.strip() for l in s.splitlines() if bad in l][:4]}")
# 上一轮的 INSERT 几何判据必须还在
if "block_has_axis_bubble_geometry" not in s:
    raise SystemExit("REGRESSION:上一轮的 INSERT 判据被误删")

tmp = p + ".tmp"
open(tmp, "w", encoding="utf-8", newline="").write(s)
os.replace(tmp, p)
print(f"dropped {len(drop)} lines: {n0} -> {len(out)}")
