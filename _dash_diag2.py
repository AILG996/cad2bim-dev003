"""聚焦验证：虚线共线累加在 010 **整图**上能不能拼出轴网，以及拼出的轴与轴号圆是否对齐。

目的：区分「合并通道无效」与「通道有效但被视图 bbox 挡住」。
只读诊断。跑法： python _dash_diag2.py [010 005 004]
"""

import collections
import sys

import ezdxf

sys.path.insert(0, "src")

from cad2bim.geo.grid_aligner import _merge_collinear_runs  # noqa: E402
from cad2bim.views.dxf_utils import (  # noqa: E402
    get_text_candidate_points,
    is_grid_bubble_layer,
    is_grid_line_layer,
    iter_grid_entities,
)

VALID = __import__("cad2bim.geo.grid_aligner", fromlist=["VALID_AXIS_LABEL_RE"]).VALID_AXIS_LABEL_RE


def segs_of(e):
    et = e.dxftype()
    try:
        out = []
        if et == "LINE":
            out.append(((e.dxf.start.x, e.dxf.start.y), (e.dxf.end.x, e.dxf.end.y)))
        elif et == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in e.get_points()]
            out.extend(zip(pts, pts[1:]))
            if e.closed and len(pts) >= 3:
                out.append((pts[-1], pts[0]))
        return out
    except Exception:  # noqa: BLE001
        return []


for case in (sys.argv[1:] or ["010", "005", "004"]):
    for kind in ("architecture", "structure"):
        try:
            doc = ezdxf.readfile(f"data/preliminary/{case}/input/{kind}.dxf")
        except Exception as e:  # noqa: BLE001
            print(f"{case}/{kind} read fail {str(e)[:50]}")
            continue
        flat = list(iter_grid_entities(doc))
        vr, hr = [], []
        long_v = long_h = 0
        bubbles = []
        for e in flat:
            try:
                ly = e.dxf.layer
            except Exception:  # noqa: BLE001
                ly = ""
            if e.dxftype() == "CIRCLE" and is_grid_bubble_layer(ly):
                try:
                    r = float(e.dxf.radius)
                    c = e.dxf.center
                    if 120.0 <= r <= 1500.0:
                        bubbles.append((float(c.x), float(c.y)))
                except Exception:  # noqa: BLE001
                    pass
                continue
            if e.dxftype() in ("TEXT", "MTEXT") and VALID.match((e.dxf.text or "").strip() if e.dxftype() == "TEXT" else ""):
                pass
            if not is_grid_line_layer(ly):
                continue
            for (ax, ay), (bx, by) in segs_of(e):
                dx, dy = abs(bx - ax), abs(by - ay)
                if dx < 10.0 and dy >= 4000.0:
                    long_v += 1
                elif dy < 10.0 and dx >= 4000.0:
                    long_h += 1
                elif dx <= 10.0:
                    vr.append(((ax + bx) / 2, min(ay, by), max(ay, by)))
                elif dy <= 10.0:
                    hr.append(((ay + by) / 2, min(ax, bx), max(ax, bx)))
        mv = _merge_collinear_runs(vr)
        mh = _merge_collinear_runs(hr)
        xs = sorted(c for c, _ in mv)
        bs = sorted(x for x, _ in bubbles)
        # 合并轴与轴号圆的对齐度：每条合并轴在 150mm 内是否有气泡
        hit = sum(1 for x in xs if any(abs(x - b) <= 150.0 for b in bs))
        print(f"{case}/{kind}: longV={long_v} longH={long_h} | shortV={len(vr)}->mergedV={len(mv)} "
              f"| shortH={len(hr)}->mergedH={len(mh)} | bubbles={len(bubbles)} mergedV_hit_bubble={hit}/{len(xs)}")
        if xs:
            sp = [round(xs[i + 1] - xs[i]) for i in range(min(len(xs) - 1, 14))]
            print(f"   merged v-axis xs(head): {[round(x) for x in xs[:12]]}  spacings: {sp}")
