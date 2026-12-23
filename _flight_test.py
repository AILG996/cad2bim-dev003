"""验证：放宽 gap 下限到 130mm + Stairway 的 aspect 过滤，能否安全识别 001 踏步组。

对照两套判据：
  (a) 现行：180 <= gap <= 380
  (b) 放宽：130 <= gap <= 380 且 aspect = 线长/间距 ∈ [2, 25]（借自 Stairway，
      <2 判为填充斜线，>25 判为表格行）
"""

import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import ezdxf

sys.path.insert(0, "src")
from cad2bim.geo.grid_aligner import align_all_floor_views, apply_transform_2d  # noqa: E402
from cad2bim.io.spec_parser import parse_instruction  # noqa: E402
from cad2bim.views.dxf_utils import iter_filtered_entities  # noqa: E402
from cad2bim.views.plan_splitter import detect_floor_plan_views  # noqa: E402

d = Path("data/preliminary/001")
doc = ezdxf.readfile(str(d / "input/architecture.dxf"))
views = detect_floor_plan_views(doc, "arch")
frames = align_all_floor_views(doc, views, parse_instruction(d / "instruction.md"))
spec = parse_instruction(d / "instruction.md")


def is_cand(layer: str) -> bool:
    return bool(re.search("楼梯|楼、电梯|LT|STAIR|踏步", layer, re.I))


def collect(bbox, mat):
    x0, y0, x1, y1 = bbox
    segs = []
    for ent in iter_filtered_entities(doc, is_cand):
        et = ent.dxftype()
        pairs = []
        if et == "LINE":
            s, t = ent.dxf.start, ent.dxf.end
            pairs = [((s.x, s.y), (t.x, t.y))]
        elif et == "LWPOLYLINE":
            p = [(float(a[0]), float(a[1])) for a in ent.get_points()]
            pairs = list(zip(p, p[1:]))
        else:
            continue
        for pa, pb in pairs:
            mx, my = (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            ga, gb = apply_transform_2d(pa, mat), apply_transform_2d(pb, mat)
            ln = math.hypot(gb[0] - ga[0], gb[1] - ga[1])
            if not (700.0 <= ln <= 2800.0):
                continue
            ang = math.atan2(gb[1] - ga[1], gb[0] - ga[0])
            if ang < 0:
                ang += math.pi
            ux, uy = math.cos(ang), math.sin(ang)
            nx, ny = -uy, ux
            u0, u1 = sorted((ga[0] * ux + ga[1] * uy, gb[0] * ux + gb[1] * uy))
            segs.append(
                {
                    "ang_deg": round(math.degrees(ang), 1),
                    "ux": ux, "uy": uy, "nx": nx, "ny": ny,
                    "u0": u0, "u1": u1, "len": ln,
                    "n": ((ga[0] + gb[0]) * 0.5) * nx + ((ga[1] + gb[1]) * 0.5) * ny,
                }
            )
    return segs


def flights(segs, gap_lo, use_aspect):
    if len(segs) < 5:
        return []
    by_ang = defaultdict(list)
    for s in segs:
        by_ang[int(round(s["ang_deg"] / 2.0)) % 90].append(s)
    out = []
    for bs in by_ang.values():
        if len(bs) < 5:
            continue
        used = [False] * len(bs)
        for i in range(len(bs)):
            if used[i]:
                continue
            ref = bs[i]
            grp = [ref]
            used[i] = True
            for j in range(i + 1, len(bs)):
                if used[j]:
                    continue
                c = bs[j]
                ov = min(ref["u1"], c["u1"]) - max(ref["u0"], c["u0"])
                if c["len"] > 0 and (ov / min(ref["len"], c["len"])) >= 0.70 and abs(c["len"] - ref["len"]) <= 350:
                    grp.append(c)
                    used[j] = True
            if len(grp) < 5:
                continue
            grp.sort(key=lambda g: g["n"])
            ded = [grp[0]]
            for g in grp[1:]:
                if abs(g["n"] - ded[-1]["n"]) >= 80:
                    ded.append(g)
            runs = [[ded[0]]]
            for g in ded[1:]:
                gap = g["n"] - runs[-1][-1]["n"]
                if gap_lo <= gap <= 380:
                    runs[-1].append(g)
                else:
                    runs.append([g])
            for run in runs:
                if len(run) < 5:
                    continue
                gaps = [run[k + 1]["n"] - run[k]["n"] for k in range(len(run) - 1)]
                tread = statistics.median(gaps)
                flight_w = statistics.median(g["u1"] - g["u0"] for g in run)
                if use_aspect:
                    aspect = flight_w / tread if tread else 0
                    if not (2.0 <= aspect <= 25.0):
                        continue
                    cv = statistics.pstdev(gaps) / statistics.mean(gaps) if statistics.mean(gaps) else 9
                    if cv > 0.35:
                        continue
                if not (700 <= flight_w <= 2800 and 1000 <= (run[-1]["n"] - run[0]["n"]) <= 7000):
                    continue
                out.append(
                    {
                        "treads": len(run),
                        "tread_mm": round(tread),
                        "width_mm": round(flight_w),
                        "run_len_mm": round(run[-1]["n"] - run[0]["n"]),
                        "aspect": round(flight_w / tread, 1) if tread else None,
                    }
                )
    return out


for vid, fr in frames.items():
    v = next(x for x in views if x["view_id"] == vid)
    mat = fr["transform_2d"]
    segs = collect(v["bbox_mm"], mat)
    a = flights(segs, 180, False)
    b = flights(segs, 130, True)
    print(f"\n{vid}: 候选踏步段 {len(segs)}")
    print(f"   (a) 现行判据  gap>=180        -> {len(a)} 条梯段 {a[:2]}")
    print(f"   (b) 放宽+aspect gap>=130 cv<=.35 -> {len(b)} 条梯段 {b[:3]}")
