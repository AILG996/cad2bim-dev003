"""P03 的单位判定、原始坐标到毫米的单次换算，以及有向直线量距。"""

import math
import numpy as np

from cad2bim.defaults import INSUNITS_TO_MM_MAP, SPEC_UNIT_TO_MM_MAP, UNIT_FACTOR_REL_TOL
from cad2bim.exceptions import AlreadyConvertedError, UnitConflictError, InvalidGeometryError
from cad2bim.io.lines import xyz

AXIS_TOLERANCE_MM = 10.0


def resolve_unit_factor(header_insunits, spec_unit):
    """题意必须有明确单位。单位码 0 可按题规换算，但必须留下告警。"""
    factor = SPEC_UNIT_TO_MM_MAP.get(spec_unit)
    if factor is None:
        raise UnitConflictError(f"题规缺少有效图纸单位，收到 {spec_unit!r}")
    if type(header_insunits) is not int or header_insunits not in INSUNITS_TO_MM_MAP:
        raise UnitConflictError(f"$INSUNITS 缺失或不支持，收到 {header_insunits!r}")
    if header_insunits == 0:
        return factor, "instruction", f"WARNING $INSUNITS=0 未指定单位，依据题规采用 {spec_unit}"
    header_factor = INSUNITS_TO_MM_MAP[header_insunits]
    if header_factor is None or not math.isclose(header_factor, factor, rel_tol=UNIT_FACTOR_REL_TOL):
        raise UnitConflictError(f"$INSUNITS={header_insunits} 与题规 {spec_unit} 冲突，禁止换算")
    return factor, "instruction+INSUNITS", None


def spacing_checks(spacings, axes, factor):
    """只比较同一图框、同一方向、明确标有这两个轴号的坐标。"""
    rows = []
    for sp in spacings:
        a, b = sp["from_axis"], sp["to_axis"]
        expected = sp["distance_mm"]
        for direction, coords in zip(("X", "Y"), axes, strict=True):
            if a not in coords or b not in coords:
                continue
            measured = abs(coords[b] - coords[a]) * factor
            error = measured - expected
            rows.append(
                {
                    "pair": f"{a}-{b}",
                    "direction": direction,
                    "raw_coords": [coords[a], coords[b]],
                    "source_line": sp["source_line"],
                    "expected_mm": expected,
                    "measured_mm": measured,
                    "error_mm": error,
                    "ok": math.isfinite(error) and expected > 0 and abs(error) <= AXIS_TOLERANCE_MM,
                }
            )
    return rows


def check_axis_evidence(checks):
    for row in checks:
        if not row["ok"]:
            raise UnitConflictError(
                f"{row['pair']} 轴间距实测 {row['measured_mm']:g} mm，"
                f"题规 {row['expected_mm']:g} mm，超出 {AXIS_TOLERANCE_MM:g} mm 容差"
            )


def convert_geometry_to_mm(records, factor, source="explicit"):
    """逐条创建独立副本，不改原始值、坐标系或端点顺序。防止半转换结果流出。"""
    if isinstance(factor, bool) or not math.isfinite(factor) or factor <= 0:
        raise UnitConflictError("换算因子必须是有限正数")
    converted = []
    for row in records:
        if row.get("unit_converted", False) is not False or "mm_start" in row or "mm_end" in row:
            raise AlreadyConvertedError(f"{row.get('handle', '')} 已换算，禁止重复处理")
        item = dict(row, factor_to_mm=factor, unit_source=source, unit_converted=True)
        for end in ("start", "end"):
            raw = xyz(row["raw_" + end])
            item["raw_" + end] = raw
            item["mm_" + end] = xyz(v * factor for v in raw)
        converted.append(item)
    return converted


def compute_line_metrics(lines):
    """保留隔离记录以便复核。纯竖向没有平面角度，三维长度仍然有效。"""
    result = []
    for line in lines:
        if line.get("unit_converted") is not True:
            raise InvalidGeometryError("须先统一到毫米")
        start, end = xyz(line["mm_start"]), xyz(line["mm_end"])
        dx, dy, dz = (b - a for a, b in zip(start, end))
        length = math.hypot(dx, dy)
        spatial = math.hypot(dx, dy, dz)
        if not math.isfinite(spatial):
            raise InvalidGeometryError("距离超出有限数值范围")
        active = not line.get("is_degenerate") and length > 0
        result.append(
            dict(
                line,
                dx_mm=dx,
                dy_mm=dy,
                dz_mm=dz,
                length_mm=length,
                length_3d_mm=spatial,
                angle_rad=math.atan2(dy, dx) if active else None,
                planar_valid=active,
            )
        )
    return result


def summarize_length_stats(lines):
    """分位数用线性插值，只统计有效平面直线。"""
    lengths = [line["length_mm"] for line in lines if line["planar_valid"]]
    percentiles = (0, 5, 25, 50, 75, 95, 100)
    names = ("min_mm", "p05_mm", "p25_mm", "p50_mm", "p75_mm", "p95_mm", "max_mm")
    values = np.percentile(lengths, percentiles).tolist() if lengths else [None] * len(names)
    return {"count": len(lengths), "excluded": len(lines) - len(lengths), **dict(zip(names, values))}
