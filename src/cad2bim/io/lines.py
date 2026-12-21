"""P02 只读快照。坐标为 DXF 世界坐标原值，不应用图块变换或单位换算。"""

from collections import Counter
from math import dist, isfinite
from pathlib import Path
from time import perf_counter

import ezdxf

from cad2bim.defaults import DEGENERATE_LINE_EPS


def xyz(point) -> list[float]:
    """拒绝非有限坐标，避免把错误数据交给画布或后续几何计算。"""
    values = list(map(float, point))
    if len(values) != 3 or not all(map(isfinite, values)):
        raise ValueError(f"无效三维坐标 {values}")
    return values


def classify(start, end, eps=DEGENERATE_LINE_EPS) -> tuple[str, str | None]:
    """严格小于阈值才隔离。先看三维，再查纯 Z 方向。"""
    if not isfinite(eps) or eps <= 0:
        raise ValueError("三维重合容差必须为有限正数")
    gap = dist(start, end)
    if gap < eps:
        return "degenerate", "exact" if gap == 0 else "near"
    if start[:2] == end[:2]:
        return "vertical", None
    return "regular", None


def read_dxf_header(doc) -> dict:
    """未声明的值保留为空，显式的 0 仍为 0。"""
    return {name: doc.header.get(name) for name in ("$ACADVER", "$INSUNITS", "$MEASUREMENT")}


def extract_tables(doc) -> tuple[dict, dict]:
    layers = {}
    for layer in doc.layers:
        layers[layer.dxf.name] = {
            "handle": layer.dxf.handle,
            "color": layer.color,
            "true_color": layer.dxf.get("true_color"),
            "linetype": layer.dxf.linetype,
            "off": layer.is_off(),
            "frozen": layer.is_frozen(),
            "locked": layer.is_locked(),
        }
    types = {}
    for line_type in doc.linetypes:
        types[line_type.dxf.name] = {
            "handle": line_type.dxf.handle,
            "description": line_type.dxf.description,
            "pattern": [tag.value for tag in line_type.pattern_tags.tags if tag.code == 49],
        }
    return layers, types


def summarize_blocks(doc) -> list[dict]:
    """记录块定义，不遍历块内实体。布局对应的特殊块单独标记。"""
    return [
        {
            "name": block.name,
            "handle": block.block.dxf.handle,
            "base_point": xyz(block.block.dxf.base_point),
            "is_layout": block.is_any_layout,
        }
        for block in doc.blocks
    ]


def snapshot_modelspace(msp, file_tag: str) -> tuple[dict, list[dict]]:
    """保持模型空间迭代次序。只取 LINE 实体，不拆多段线和 INSERT。"""
    counts: Counter[str] = Counter()
    index = []
    lines = []
    handles = set()
    for order, entity in enumerate(msp):
        kind = entity.dxftype()
        handle = entity.dxf.handle
        if not handle or handle in handles:
            raise ValueError(f"{file_tag} 顶层图元句柄缺失或重复 {handle}")
        handles.add(handle)
        counts[kind] += 1
        row = {
            "order": order,
            "handle": handle,
            "type": kind,
            "layer": entity.dxf.get("layer", "0"),
            "linetype": entity.dxf.get("linetype", "BYLAYER"),
        }
        if kind == "INSERT":
            row.update(block_name=entity.dxf.name, insert=xyz(entity.dxf.insert))
        index.append(row)
        if kind != "LINE":
            continue
        if not entity.dxf.hasattr("start") or not entity.dxf.hasattr("end"):
            raise ValueError(f"{file_tag} 直线 {handle} 缺少端点")
        start = xyz(entity.dxf.start)
        end = xyz(entity.dxf.end)
        category, reason = classify(start, end)
        lines.append(
            {
                **row,
                "file": file_tag,
                "raw_start": start,
                "raw_end": end,
                "kind": category,
                "reason": reason,
                "is_degenerate": category == "degenerate",
                "is_vertical": category == "vertical",
            }
        )
    by_class = Counter(line["reason"] or line["kind"] for line in lines)
    stats = {
        "scope": "ModelSpace/top-level",
        "entity_counts": dict(counts),
        "total": len(index),
        "line_counts": {k: by_class[k] for k in ("regular", "vertical", "exact", "near")},
        "degenerate_eps_raw": DEGENERATE_LINE_EPS,
        "entities": index,
    }
    return stats, lines


def read_drawing(path: Path) -> tuple[dict, dict, list[dict]]:
    begin = perf_counter()
    # 由 DXF 版本和代码页决定编码。解码失败时报告该图，禁止静默替换字符。
    doc = ezdxf.readfile(path, errors="strict")
    header = read_dxf_header(doc)
    layers, linetypes = extract_tables(doc)
    blocks = summarize_blocks(doc)
    stats, lines = snapshot_modelspace(doc.modelspace(), path.name)
    meta = {
        "header": header,
        "acadver": header["$ACADVER"],
        "insunits": header["$INSUNITS"],
        "measurement": header["$MEASUREMENT"],
        "encoding": doc.output_encoding,
        "layers": layers,
        "linetypes": linetypes,
        "blocks": blocks,
        "entity_counts": stats["entity_counts"],
        "read_seconds": round(perf_counter() - begin, 3),
        "coordinate_system": "WCS",
        "unit_converted": False,
    }
    return meta, stats, lines
