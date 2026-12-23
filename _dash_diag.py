"""010 轴线为 0 的真因量化：区分「虚线拆段」与「实体根本取不到（代理对象）」。

只读诊断，不改任何产物。跑法： python _dash_diag.py [010]
"""

import collections
import json
import sys

import ezdxf

sys.path.insert(0, "src")

from cad2bim.geo.grid_aligner import _merge_collinear_runs  # noqa: E402
from cad2bim.views.dxf_utils import is_grid_line_layer, iter_grid_entities  # noqa: E402

case = sys.argv[1] if len(sys.argv) > 1 else "010"

for kind in ("architecture", "structure"):
    path = f"data/preliminary/{case}/input/{kind}.dxf"
    try:
        doc = ezdxf.readfile(path)
    except Exception as e:  # noqa: BLE001
        print(f"[{kind}] read fail {e}")
        continue
    print("=" * 78)
    print(f"[{kind}] {path}")

    # 1) modelspace 顶层实体类型分布 —— 代理对象占多少
    top = collections.Counter(e.dxftype() for e in doc.modelspace())
    print("  TOP types:", dict(sorted(top.items(), key=lambda kv: -kv[1])[:10]))

    # 2) 展开后：网格层的段，按方向与长度分桶
    flat = list(iter_grid_entities(doc))
    tcnt = collections.Counter(e.dxftype() for e in flat)
    print("  FLATTENED types:", dict(sorted(tcnt.items(), key=lambda kv: -kv[1])[:10]))

    lay = collections.Counter()
    n_v = n_h = n_slant = 0
    seg_len_v = collections.Counter()
    for e in flat:
        et = e.dxftype()
        try:
            ly = e.dxf.layer
        except Exception:  # noqa: BLE001
            ly = ""
        if et == "LINE":
            segs = [((e.dxf.start.x, e.dxf.start.y), (e.dxf.end.x, e.dxf.end.y))]
        elif et == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in e.get_points()]
            segs = list(zip(pts, pts[1:]))
            if e.closed and len(pts) >= 3:
                segs.append((pts[-1], pts[0]))
        else:
            continue
        for (ax, ay), (bx, by) in segs:
            dx, dy = abs(bx - ax), abs(by - ay)
            if dx < 10.0 and dy >= 4000.0:
                n_v += 1
            elif dy < 10.0 and dx >= 4000.0:
                n_h += 1
            elif dx <= 10.0:
                n_slant += 1
                if is_grid_line_layer(ly):
                    lay["VERT_short|" + ly] += 1
                    b = int(dy // 1000) * 1000
                    seg_len_v[b] += 1
            elif dy <= 10.0:
                n_h2 = 0  # noqa: F841
                n_slant += 1
                if is_grid_line_layer(ly):
                    lay["HORI_short|" + ly] += 1
                    b = int(dx // 1000) * 1000
                    seg_len_v[b] += 1
    print(f"  single-seg pass: vertical>=4000 -> {n_v} | horizontal>=4000 -> {n_h} | short(axis-aligned) -> {n_slant}")
    print("  short seg layers:", dict(sorted(lay.items(), key=lambda kv: -kv[1])[:12]))
    print("  short seg len buckets(mm):", dict(sorted(seg_len_v.items())[:12]))

    # 3) 按每个视图 bbox 跑合并通道，看能补几条轴
    try:
        views = json.load(open(f"artifacts/prelim/{case}/views.json", encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        print("  views.json fail", e)
        views = []
    for v in views:
        if v.get("discipline") == "arch" and kind != "architecture":
            continue
        if v.get("discipline") == "struct" and kind != "structure":
            continue
        x0, y0, x1, y1 = v["bbox_mm"]
        vr, hr = [], []
        for e in flat:
            et = e.dxftype()
            try:
                ly = e.dxf.layer
            except Exception:  # noqa: BLE001
                ly = ""
            if not is_grid_line_layer(ly):
                continue
            if et == "LINE":
                sg = [((e.dxf.start.x, e.dxf.start.y), (e.dxf.end.x, e.dxf.end.y))]
            elif et == "LWPOLYLINE":
                pts = [(float(p[0]), float(p[1])) for p in e.get_points()]
                sg = list(zip(pts, pts[1:]))
            else:
                continue
            for (ax, ay), (bx, by) in sg:
                mx, my = (ax + bx) / 2, (ay + by) / 2
                if not (x0 <= mx <= x1 and y0 <= my <= y1):
                    continue
                dx, dy = abs(bx - ax), abs(by - ay)
                if dx <= 10.0 and dy < 4000.0:
                    vr.append((mx, min(ay, by), max(ay, by)))
                elif dy <= 10.0 and dx < 4000.0:
                    hr.append((my, min(ax, bx), max(ax, bx)))
        mv = _merge_collinear_runs(vr)
        mh = _merge_collinear_runs(hr)
        print(f"  view {v['view_id']}: short v-runs={len(vr)} -> merged {len(mv)} | "
              f"short h-runs={len(hr)} -> merged {len(mh)}")
