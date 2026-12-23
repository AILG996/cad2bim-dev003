"""移植 cad2revit-mcp 的「空白带递归切分 + plan-like 闸门」到本仓库。

来源：https://github.com/lizhengyang-byte/cad2revit-mcp
      src/cad2revit_mcp/engine/regions.py  (_largest_gap / _plan_like /
      _split_by_whitespace / _assign_by_nearest_label)

原设计要点（README）：楼层切分只认两类证据——平面标题与平面间空白带，
**不认图框与图层命名**，因此不需要用户先把图纸整理成模板。

本仓库现状缺口：部分初赛图纸既没有标准图框多段线（P005 候选图框数=0），
图名数量又少于实际层数（P004/P010），此时只能靠几何分区补。
移植后作为「标题锚定」之外的第二套分区证据，两者取并集。

适配点：
  * 单位沿用本仓库统一的毫米；gap_min 默认 8000mm（图与图之间的典型留白）
  * 图元 bbox 直接取模型空间实体与**未展开**的顶层 INSERT —— 一个图框块本身就是一张图
  * plan-like 闸门沿用原作者判据：闭合轮廓≥1 或 块≥2 或 ≥1500mm 长线≥5
"""

from pathlib import Path

p = Path("src/cad2bim/views/plan_splitter.py")
t = p.read_text(encoding="utf-8")

code = '''

# ---------------------------------------------------------------------------
# 空白带分区（移植自 cad2revit-mcp engine/regions.py，单位毫米）
# ---------------------------------------------------------------------------

_SHEET_GAP_MIN_MM = 8000.0
_SHEET_MAX_DEPTH = 6
_SHEET_MIN_ITEMS = 12


def _collect_sheet_item_boxes(doc, gap_min: float = _SHEET_GAP_MIN_MM):
    """收集可用于分区的图元包围盒。

    顶层 INSERT 不展开：一个图框块（如 AR_SHEET_01）本身就是一张图纸，
    展开反而会把它内部的构件打散成碎片。
    """
    items: list[dict] = []
    msp = doc.modelspace()
    for ent in msp:
        et = ent.dxftype()
        try:
            if et == "LINE":
                s, e = ent.dxf.start, ent.dxf.end
                box = (float(s.x), float(s.y), float(e.x), float(e.y))
                length = math.hypot(box[2] - box[0], box[3] - box[1])
                kind = "segment"
            elif et in ("LWPOLYLINE", "POLYLINE"):
                pts = [(float(a[0]), float(a[1])) for a in ent.get_points()] if et == "LWPOLYLINE" else [
                    (float(v.dxf.start.x), float(v.dxf.start.y)) for v in ent.vertices
                ]
                if len(pts) < 2:
                    continue
                xs = [q[0] for q in pts]
                ys = [q[1] for q in pts]
                box = (min(xs), min(ys), max(xs), max(ys))
                kind = "polyline"
                length = 0.0
                is_closed = bool(getattr(ent, "closed", False))
            elif et == "INSERT":
                from ezdxf import bbox as _ezbbox

                ext = _ezbbox.extents([ent], fast=True)
                if not ext.has_data:
                    continue
                mn, mx = ext.min, ext.max
                box = (float(mn[0]), float(mn[1]), float(mx[0]), float(mx[1]))
                kind = "block"
                length = 0.0
            else:
                continue
        except Exception:  # noqa: BLE001
            continue
        box = (min(box[0], box[2]), min(box[1], box[3]), max(box[0], box[2]), max(box[1], box[3]))
        rec = {"box": box, "kind": kind}
        if kind == "segment":
            rec["length"] = length
        elif kind == "polyline":
            rec["closed"] = is_closed
        items.append(rec)
    return items


def _largest_gap_on_axis(boxes, axis: int):
    """返回某轴上最宽空白带 (gap_width, gap_start, gap_end)。"""
    spans = sorted((b[axis], b[axis + 2]) if axis == 0 else (b[1], b[3]) for b in boxes)
    if len(spans) < 2:
        return (0.0, 0.0, 0.0)
    best = (0.0, 0.0, 0.0)
    reach = spans[0][1]
    for lo, hi in spans[1:]:
        if lo - reach > best[0]:
            best = (lo - reach, reach, lo)
        reach = max(reach, hi)
    return best


def _plan_like_group(items) -> bool:
    """一组图元是否像一张平面图（而非图签/图例/详图）。沿用原作者判据。"""
    if len(items) < 6:
        return False
    closed = sum(1 for it in items if it["kind"] == "polyline" and it.get("closed"))
    blocks = sum(1 for it in items if it["kind"] == "block")
    long_lines = sum(1 for it in items if it["kind"] == "segment" and it.get("length", 0.0) >= 1500.0)
    return closed >= 1 or blocks >= 2 or long_lines >= 5


def _split_by_whitespace(items, gap_min: float, depth: int = 0):
    """沿最宽空白带递归切分，仅当两半都像平面图时才切。"""
    if depth >= _SHEET_MAX_DEPTH or len(items) < _SHEET_MIN_ITEMS:
        return [items]
    boxes = [it["box"] for it in items]
    gap_x = _largest_gap_on_axis(boxes, 0)
    gap_y = _largest_gap_on_axis(boxes, 1)
    use_x = gap_x[0] >= gap_y[0]
    gap = gap_x if use_x else gap_y
    if gap[0] < gap_min:
        return [items]
    cut = (gap[1] + gap[2]) / 2.0
    axis = 0 if use_x else 1
    left = [it for it in items if 0.5 * (it["box"][axis] + it["box"][axis + 2]) < cut]
    right = [it for it in items if 0.5 * (it["box"][axis] + it["box"][axis + 2]) >= cut]
    if not _plan_like_group(left) or not _plan_like_group(right):
        return [items]
    return _split_by_whitespace(left, gap_min, depth + 1) + _split_by_whitespace(right, gap_min, depth + 1)


def detect_sheet_regions(doc, gap_min: float = _SHEET_GAP_MIN_MM) -> list[list[float]]:
    """返回几何上独立、且看起来像平面图的区域包围盒列表 [x0,y0,x1,y1]。"""
    items = _collect_sheet_item_boxes(doc, gap_min=gap_min)
    if len(items) < _SHEET_MIN_ITEMS:
        return []
    groups = _split_by_whitespace(items, gap_min)
    out: list[list[float]] = []
    for grp in groups:
        if not grp or not _plan_like_group(grp):
            continue
        xs0 = min(it["box"][0] for it in grp)
        ys0 = min(it["box"][1] for it in grp)
        xs1 = max(it["box"][2] for it in grp)
        ys1 = max(it["box"][3] for it in grp)
        out.append([float(xs0), float(ys0), float(xs1), float(ys1)])
    return out

'''

marker = "def parse_floor_plan_title("
assert marker in t
t = t.replace(marker, code.lstrip("\n") + "\n" + marker, 1)
p.write_text(t, encoding="utf-8")
compile(t, str(p), "exec")
print("sheet-region detection transplanted")
