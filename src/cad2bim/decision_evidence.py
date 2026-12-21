"""方案决策的只读建筑图证据。只接受明确支持的范围，不把全图同名数字当作局部依据。"""

import math
import re
from statistics import median
from pathlib import Path

import ezdxf

from cad2bim.elements.stair_railing_detector import _detect_flights_from_steps, _extract_step_segments
from cad2bim.geo.grid_aligner import align_all_floor_views
from cad2bim.views.dxf_utils import get_text_anchor_xy, get_text_content
from cad2bim.views.plan_splitter import CN_NUM_MAP, detect_floor_plan_views

# 仅用于同一 CAD 标注数值的比较，跟比赛空间匹配容差无关。
TOL_MM = 0.01
STAIR = re.compile(r"北侧([一二三四五六七八九十首])至([一二三四五六七八九十])层楼梯踏步")
DOORS = re.compile(r"([一二三四五六七八九十首])层(.+?)的两樘门")


def _view(views, floor):
    hits = [v for v in views if f"F{floor}" in v["storey_ids"]]
    return hits[0] if len(hits) == 1 else None


def _stairs(doc, views, frames, match):
    lo, hi = (CN_NUM_MAP[c] for c in match.groups())
    rows = []
    note = "暂按对齐后的 +Y 一侧识别北侧，指北针未核验。每段楼梯取各间隔的中位数，计一次。"
    if lo > hi:
        return [], "楼层范围无效。"
    seen = set()
    for floor in range(lo, hi + 1):
        view = _view(views, floor)
        if not view:
            return [], f"第 {floor} 层平面没有唯一定位。"
        if view["view_id"] in seen:
            continue
        seen.add(view["view_id"])
        frame = frames[view["view_id"]]
        axes = list(frame["global_y_axes_mm"].values())
        if len(axes) < 2 or frame.get("is_mirrored"):
            return [], f"第 {floor} 层缺少可靠的正方向依据。"
        mid = (min(axes) + max(axes)) / 2
        segs = _extract_step_segments(doc, view["bbox_mm"], frame["transform_2d"])
        north = [f for f in _detect_flights_from_steps(segs) if f["poly"].centroid.y > mid]
        if not north:
            return [], f"第 {floor} 层没有识别到北侧梯段。"
        north.sort(key=lambda f: (-f["step_count"], f["n0"], f["u0"]))
        for flight in north:
            # 反查各踏步线的句柄，保留所有实测间隔，避免依赖无序的抽样结果。
            points = sorted(
                (s["n"], s["handle"])
                for s in segs
                if flight["n0"] <= s["n"] <= flight["n1"]
                and s["u0"] <= flight["uc"] <= s["u1"]
                and abs(s["ux"] * flight["ux"] + s["uy"] * flight["uy"]) > 0.999
            )
            if len(points) != flight["step_count"] + 1:
                return [], f"第 {floor} 层踏步线不能唯一追溯。"
            gaps = [round(b[0] - a[0], 6) for a, b in zip(points, points[1:])]
            pitch = median(gaps)
            span = round(flight["length_mm"], 6)
            rows.append(
                {
                    "view": view["view_id"],
                    "handles": [pt[1] for pt in points],
                    "width_mm": pitch,
                    "span_mm": span,
                    "intervals": len(gaps),
                    "gaps_mm": gaps,
                    "span_diff_mm": round(span - len(gaps) * pitch, 6),
                }
            )
    return rows, note


def _doors(doc, views, match):
    floor, room = match.groups()
    view = _view(views, CN_NUM_MAP[floor])
    if not view:
        return [], "门所在楼层没有唯一定位。"
    x0, y0, x1, y1 = view["bbox_mm"]
    labels, codes, dims = [], [], []
    for ent in doc.modelspace():
        if ent.dxftype() not in {"TEXT", "MTEXT"}:
            continue
        pt = get_text_anchor_xy(ent)
        if not (x0 <= pt[0] <= x1 and y0 <= pt[1] <= y1):
            continue
        text = get_text_content(ent).strip()
        layer = ent.dxf.layer.upper()
        record = (pt, ent.dxf.handle, text)
        if room in text and len(text) <= 32:
            labels.append(record)
        if re.fullmatch(r"M\d{4}", text) and ("WIND" in layer or "DOOR" in layer or "门" in layer):
            codes.append(record)
        if re.fullmatch(r"\d{3,4}", text) and ("DIM" in layer or "标注" in layer):
            dims.append(record)
    if len(labels) != 1 or not dims:
        return [], "没有找到唯一的房间名或对应尺寸标注。"
    center, label, _ = labels[0]
    pairs = []
    # 只认同编号且共线、分处房间文字两侧的两樘门。近邻搜索范围取一倍标称门宽。
    for i, a in enumerate(codes):
        for b in codes[i + 1 :]:
            if a[2] != b[2]:
                continue
            if not any(
                abs(a[0][axis] - b[0][axis]) <= TOL_MM
                and min(a[0][1 - axis], b[0][1 - axis])
                < center[1 - axis]
                < max(a[0][1 - axis], b[0][1 - axis])
                and abs(center[axis] - a[0][axis]) <= abs(a[0][1 - axis] - b[0][1 - axis])
                for axis in (0, 1)
            ):
                continue
            width = int(a[2][1:3]) * 100
            rows = []
            for pt, h, code in (a, b):
                dpos, dh, value = min(dims, key=lambda d: (math.dist(d[0], pt), d[1]))
                if math.dist(dpos, pt) > width or int(value) != width:
                    break
                rows.append(
                    {
                        "view": view["view_id"],
                        "handles": [h, dh],
                        "room_handle": label,
                        "door_code": code,
                        "width_mm": int(value),
                        "label_distance_mm": round(math.dist(dpos, pt), 3),
                    }
                )
            if len(rows) == 2 and rows[0]["handles"][1] != rows[1]["handles"][1]:
                pairs.append(rows)
    if len(pairs) != 1:
        return [], "未能唯一匹配同一房间的两樘门及其尺寸标注。"
    return pairs[0], "结合房间名、同排门号和各自最近的尺寸标注判断。门号与房间的关联仍需核对墙体边界。"


def collect(path: Path, spec: dict) -> list[tuple[list, str]]:
    """每个选项组单独返回图纸证据和局限。文件损坏或单位冲突不能冒充无证据。"""
    choices = spec["choices"]
    if not choices:
        return []
    result: list[tuple[list, str]] = []
    doc = None
    views: list[dict] = []
    frames = None
    for item in choices:
        stair = STAIR.fullmatch(item["object"])
        doors = DOORS.fullmatch(item["object"])
        if not stair and not doors:
            note = (
                "尚未核实卫生间分层与降板的实际构造。"
                if "卫生间" in item["object"]
                else "尚未核实栏板的类别及防护范围。"
            )
            result.append(([], note))
            continue
        if spec["unit"] != "mm":
            result.append(([], "此项读图规则只支持题面明确声明毫米的图纸。"))
            continue
        if doc is None:
            doc = ezdxf.readfile(path, errors="strict")
            if doc.header.get("$INSUNITS") not in (None, 0, 4):
                raise ValueError("图纸单位与题面毫米冲突，停止决策")
            views = detect_floor_plan_views(doc)
            if views:
                frames = align_all_floor_views(doc, views, spec)
        checks = (frames or {}).get("F1", {}).get("spacing_checks", [])
        if not checks or not all(c["ok_10mm"] for c in checks):
            result.append(([], "首层轴距未通过复核，暂不采用图面尺寸。"))
            continue
        if stair:
            result.append(_stairs(doc, views, frames, stair))
        else:
            result.append(_doors(doc, views, doors))
    return result
