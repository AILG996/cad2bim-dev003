import math
import sys
from collections import defaultdict

import ezdxf

sys.path.insert(0, "src")
from cad2bim.geo.elevation_extractor import _collect_axis_circles  # noqa: E402
from cad2bim.views.dxf_utils import (  # noqa: E402
    get_text_anchor_xy,
    get_text_candidate_points,
    get_text_content,
)

ELEV_RE = __import__("re").compile(r"^(?:%%[pP]|±|\+)?(-?\d+(?:\.\d{1,3})?)(?:\s*[\(（]([^\)）]{1,12})[\)）])?$")


def chains(path, label):
    doc = ezdxf.readfile(path)
    circles = _collect_axis_circles(doc)
    bb = defaultdict(list)
    for cx, cy, r in circles:
        bb[(int(cx // 2000), int(cy // 2000))].append((cx, cy, r))
    pts = []
    for e in doc.modelspace().query("TEXT MTEXT"):
        t = get_text_content(e)
        m = ELEV_RE.match(t) if t else None
        if not m:
            continue
        v = float(m.group(1))
        if not -20 <= v <= 120:
            continue
        lu = e.dxf.layer.upper()
        if "." not in m.group(1) and not any(k in lu for k in ("ELEV", "LEVL")) and "标高" not in e.dxf.layer:
            continue
        inside = False
        for px, py in get_text_candidate_points(e):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for cx, cy, r in bb.get((int(px // 2000) + dx, int(py // 2000) + dy), ()):
                        if math.hypot(px - cx, py - cy) <= r * 1.15:
                            inside = True
            if inside:
                break
        if inside:
            continue
        x, y = get_text_anchor_xy(e)
        pts.append((x, y, round(v * 1000), e.dxf.layer))

    buckets = defaultdict(list)
    for x, y, v, ly in pts:
        buckets[int(x // 3000)].append((y, v, ly))
    out = []
    for b, items in buckets.items():
        items.sort()
        run = [items[0]]
        for it in items[1:]:
            if 2200 <= it[1] - run[-1][1] <= 6500:
                run.append(it)
            else:
                if len(run) >= 4:
                    out.append(run)
                run = [it]
        if len(run) >= 4:
            out.append(run)
    print(f"### {label}: 候选点{len(pts)} 链{len(out)}")
    seen = set()
    for run in out[:6]:
        key = tuple(v for _, v, _ in run)
        if key in seen:
            continue
        seen.add(key)
        dz = [run[i + 1][1] - run[i][1] for i in range(len(run) - 1)]
        dy = [run[i + 1][0] - run[i][0] for i in range(len(run) - 1)]
        ratios = [round(a / b, 3) for a, b in zip(dy, dz) if b]
        layers = sorted({r[2] for r in run})
        print(f"   len{len(run)} vals={[round(v/1000,2) for v in key[:8]]} ΔY/Δz={ratios[:6]} layers={layers[:2]}")


for c in ("002", "003", "006", "009"):
    chains(f"data/preliminary/{c}/input/architecture.dxf", f"P{c} arch")
