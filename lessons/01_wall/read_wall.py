"""体验 01，只在首层建筑图中查找一对上下端齐平的竖直墙边。"""
import re
from itertools import combinations
import ezdxf

# 这些是第一轮筛选条件，单位为毫米。不是图纸答案，也不是赛规。
ALIGN_MM = 0.01
MIN_THICKNESS_MM = 60
MAX_THICKNESS_MM = 450
MIN_SPAN_MM = 500


def read_spec(text):
    """只支持公开 001 这种明确写出原点、轴距和首二层标高的说明。"""
    def numbers(pattern):
        match = re.search(pattern, text)
        if not match:
            raise ValueError("找不到本课所需的说明字段，不能沿用其他图纸的值。")
        return [float(x) for x in match.groups()]

    if "图纸单位为毫米" not in text or "正 X 由 1 轴指向 3 轴，正 Y 由 A 轴指向 F 轴" not in text:
        raise ValueError("本课只支持明确标注毫米、轴向与首个示例相同的图纸。")
    origin = numbers(r"在建筑 DXF 中的坐标为 \(([-\d.]+),\s*([-\d.]+)\) 毫米")
    a, b, c = numbers(r"1 至 2 轴间距 ([\d.]+) 毫米，2 至 3 轴间距 ([\d.]+) 毫米，A 至 F 轴间距 ([\d.]+) 毫米")
    z0, z1 = numbers(r"首层、二层、三层完成面标高依次为 ([-\d.]+)、([-\d.]+)、")
    if z0 != 0 or z1 <= z0 or min(a,b,c) <= 0:
        raise ValueError("本次试验要求首层标高为零，轴距和层高均为正。")
    return dict(origin_mm=origin, width_mm=a+b, depth_mm=c, floor_mm=(z1-z0)*1000)


def read_plan(path, spec):
    """保留首层周围的直线作背景，候选只来自墙层的顶层 LINE。"""
    doc = ezdxf.readfile(path)
    if doc.units != 4:
        raise ValueError("本课只接受文件头和说明都明确为毫米的样本。")
    ox, oy = spec["origin_mm"]
    margin = MAX_THICKNESS_MM
    width, depth = spec["width_mm"], spec["depth_mm"]
    plan, edges = [], []
    for entity in doc.modelspace().query("LINE"):
        d = entity.dxf
        x, y = d.start.x-ox, d.start.y-oy
        u, v = d.end.x-ox, d.end.y-oy
        if min(x,u) < -margin or max(x,u) > width+margin:
            continue
        if min(y,v) < -margin or max(y,v) > depth+margin:
            continue
        layer = d.layer.upper()
        if "WALL" not in layer and "STRS" not in layer and "D&W" not in layer:
            continue
        plan.append([round(n, 3) for n in (x,y,u,v)])
        if not layer.endswith("WALL") or abs(x-u) > ALIGN_MM or abs(v-y)<MIN_SPAN_MM:
            continue
        if max(abs(d.start.z),abs(d.end.z))>ALIGN_MM:
            continue
        edges.append(dict(id=d.handle,layer=d.layer,x_mm=(x+u)/2,low_mm=min(y,v),
                          high_mm=max(y,v),start_raw=list(d.start),end_raw=list(d.end)))
    return plan, edges


def measure_pair(left, right):
    """两条平行竖线之间的距离是候选墙厚，沿墙重合的部分是候选墙长。"""
    # 无论原图从哪头画，low_mm 都是较小的纵坐标。
    start_mm = max(left["low_mm"], right["low_mm"])
    end_mm = min(left["high_mm"], right["high_mm"])
    length_mm = end_mm - start_mm
    thickness_mm = abs(right["x_mm"] - left["x_mm"])
    if length_mm <= 0 or thickness_mm <= 0:
        raise ValueError("两条线没有重叠区间，或厚度为零。")
    return length_mm, thickness_mm


def choose_pair(edges):
    """这一步只挑最容易手算的一段，尚不能判定洞口、梁柱或完整墙界面。"""
    pairs = []
    for a,b in combinations(sorted(edges,key=lambda e:e["x_mm"]),2):
        if a["layer"] != b["layer"]:
            continue
        if any(abs(a[k]-b[k])>ALIGN_MM for k in ("low_mm","high_mm")):
            continue
        if not MIN_THICKNESS_MM <= b["x_mm"]-a["x_mm"] <= MAX_THICKNESS_MM:
            continue
        length,thick = measure_pair(a,b)
        if length >= MIN_SPAN_MM:
            pairs.append(dict(edges=[a,b], length_mm=length, thickness_mm=thick,
                              x_mm=a["x_mm"], y_mm=max(a["low_mm"],b["low_mm"])))
    if not pairs:
        raise ValueError("找不到上下端对齐的竖直墙边，请查看图层与筛选条件。")
    return max(pairs, key=lambda p:p["length_mm"]),len(pairs)
