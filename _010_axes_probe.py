"""轴号落点全景 + mechga 式「标签贴线」证据打分（借鉴 core/axes.py 思路，非其代码）。

用法： python _010_axes_probe.py [case] [prefix]
默认 case=010 prefix=（不过滤）。005 用 `python _010_axes_probe.py 005 D` 裁决 D- 标签
到底是定位轴（贴长轴线）还是图例（悬空）。
"""

import sys
import collections

import ezdxf

sys.path.insert(0, "src")

from cad2bim.geo.grid_aligner import VALID_AXIS_LABEL_RE  # noqa: E402
from cad2bim.views.dxf_utils import (  # noqa: E402
    get_text_candidate_points,
    is_grid_bubble_layer,
    iter_grid_entities,
)

case = sys.argv[1] if len(sys.argv) > 1 else "010"
prefix = (sys.argv[2] if len(sys.argv) > 2 else "").upper()
WANT = ("1", "2", "3", "4", "A", "B", "E", "F") if not prefix else None

doc = ezdxf.readfile(f"data/preliminary/{case}/input/architecture.dxf")
flat = list(iter_grid_entities(doc))

labels = collections.defaultdict(list)  # label -> [(x,y)]
circles = []
long_lines = []  # (固定轴, lo, hi, orient) 任意图层 ≥4000 的直长线段，做贴线证据
for e in flat:
    if e.dxftype() in ("TEXT", "MTEXT", "ATTDEF", "ATTRIB"):
        try:
            t = (e.text if e.dxftype() == "MTEXT" else e.dxf.get("text", "") or "").strip()
        except Exception:  # noqa: BLE001
            continue
        if prefix:
            if not t.upper().startswith(prefix):
                continue
        elif t not in WANT:
            continue
        for px, py in get_text_candidate_points(e):
            labels[t].append((round(px), round(py)))
    elif e.dxftype() == "CIRCLE":
        try:
            r = float(e.dxf.radius)
            c = e.dxf.center
        except Exception:  # noqa: BLE001
            continue
        if 150.0 <= r <= 1500.0:
            circles.append((round(float(c.x)), round(float(c.y))))
    elif e.dxftype() == "LINE":
        try:
            s, g = e.dxf.start, e.dxf.end
            dx, dy = abs(g.x - s.x), abs(g.y - s.y)
            if dx < 10 and dy >= 4000:
                long_lines.append(((s.x + g.x) / 2, min(s.y, g.y), max(s.y, g.y), "v"))
            elif dy < 10 and dx >= 4000:
                long_lines.append(((s.y + g.y) / 2, min(s.x, g.x), max(s.x, g.x), "h"))
        except Exception:  # noqa: BLE001
            continue

print(f"case={case} prefix={prefix or '(无)'}  长直线(任意层≥4000): v={sum(1 for l in long_lines if l[3]=='v')} h={sum(1 for l in long_lines if l[3]=='h')}")
print("标签出现次数（世界坐标层，含块内展开）:")
for k in sorted(labels):
    pts = labels[k]
    print(f"  {k}: {len(pts)} 处  样例 {pts[:6]}")


def on_line_evidence(px: float, py: float, tol: float = 1200.0):
    """mechga 思路：标签是否贴在与其走向一致的长线上（横排标签贴长竖线=竖轴号等）。"""
    n = 0
    for fixed, lo, hi, orient in long_lines:
        if orient == "v" and abs(fixed - px) <= tol and lo - 800 <= py <= hi + 800:
            n += 1
        elif orient == "h" and abs(fixed - py) <= tol and lo - 800 <= px <= hi + 800:
            n += 1
    return n


if prefix:
    print("\n「贴线证据」打分（mechga _score_cluster 思路：count×邻近系数）:")
    by_lbl = {k: v for k, v in labels.items()}
    for k in sorted(by_lbl):
        pts = by_lbl[k]
        on = sum(1 for (px, py) in pts if on_line_evidence(px, py) > 0)
        prox = 1.0 + 2.0 * (on / max(1, len(pts)))
        print(f"  {k}: n={len(pts)} 贴线={on} score={len(pts) * prox:.1f} 样例贴线判定"
              f" {[ (p, on_line_evidence(*p)) for p in pts[:4] ]}")


# F1 框附近（X∈[120k,190k], Y∈[-90k,-40k]）里 A/B/1/2 的落点
print("\nF1 框邻域（X∈[110000,200000], Y∈[-95000,-40000]）内的目标标签:")
for k in ("1", "2", "A", "B"):
    pts = [p for p in labels.get(k, []) if 110000 <= p[0] <= 200000 and -95000 <= p[1] <= -40000]
    print(f"  {k}: {len(pts)} 处 {pts[:8]}")

print("\nF1 bbox 当前 = [134186,-65078,172362,-48841]")
# 每个标签到 F1 框的最短偏移
for k in ("A", "B"):
    for px, py in labels.get(k, []):
        dx = max(134186 - px, px - 172362, 0)
        dy = max(-65078 - py, py + 48841, 0)
        if dx + dy < 60000:
            print(f"  {k}@({px},{py}) 距F1框偏移 dx={dx} dy={dy}")

# 圆与标签的邻近统计：A/B 标签 1500mm 内有没有气泡圆
print("\nA/B 标签旁气泡圆检查（1500mm）:")
for k in ("A", "B"):
    for px, py in labels.get(k, [])[:10]:
        near = [c for c in circles if abs(c[0] - px) <= 1500 and abs(c[1] - py) <= 1500]
        print(f"  {k}@({px},{py}) 附近圆 {len(near)} 个 {near[:3]}")
