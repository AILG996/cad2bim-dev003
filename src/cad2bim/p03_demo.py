"""用同一视口展示不同单位的两条边，以及重复换算的真实拦截结果。"""

from copy import deepcopy
from cad2bim.exceptions import AlreadyConvertedError, UnitConflictError
from cad2bim.geo.measure import (
    compute_line_metrics,
    convert_geometry_to_mm,
    resolve_unit_factor,
    summarize_length_stats,
)


def demo_data():
    definitions = [
        ("A1", "上边 · 1 米", "m", [0, 1], [1, 1]),
        ("A2", "下边 · 1000 毫米", "mm", [0, 0], [1000, 0]),
        ("A3", "左边 · 向上", "mm", [0, 0], [0, 1000]),
        ("A4", "右边 · 向下", "mm", [1000, 1000], [1000, 0]),
        ("A5", "斜线 · 3、4、5", "mm", [500, 500], [503, 504]),
    ]
    lines = []
    for handle, layer, unit, a, b in definitions:
        factor, source, _ = resolve_unit_factor(6 if unit == "m" else 4, unit)
        row = {"handle": handle, "layer": layer, "unit": unit, "raw_start": a + [0], "raw_end": b + [0]}
        lines.extend(convert_geometry_to_mm([row], factor, source))
    metrics = compute_line_metrics(lines)
    results = [[r["layer"], f"×{r['factor_to_mm']:g}", f"{r['length_mm']:g} mm"] for r in metrics]
    saved = deepcopy(lines)
    try:
        convert_geometry_to_mm(lines, 1000)
    except AlreadyConvertedError as exc:
        if lines != saved:
            raise RuntimeError("拦截后原值发生改变") from exc
        results.append(["重复换算", "再乘 1000", f"AlreadyConvertedError · {exc}，原值未变"])
    else:
        raise RuntimeError("未拦截二次换算")
    for code, trial_unit in [(6, "mm"), (0, None)]:
        try:
            resolve_unit_factor(code, trial_unit)
        except UnitConflictError as exc:
            results.append(["证据不足或冲突", f"单位码 {code}，题规 {trial_unit or '缺失'}", str(exc)])
        else:
            raise RuntimeError("未拦截无效单位")
    drawing = {
        "case_id": "自测",
        "discipline": "architecture",
        "file": "等长正方形",
        "header": {},
        "line_count": len(lines),
        "total": len(lines),
        "regular": len(lines),
        "exact": 0,
        "near": 0,
        "vertical": 0,
        "stats": summarize_length_stats(metrics),
        "audit": {"axis_checks": [], "warnings": [], "instruction": {"unit": "mm"}, "factor_to_mm": 1},
    }
    report = {
        "pack_id": "synthetic",
        "demo": results,
        "drawings": [drawing],
        "errors": [],
        "complete_cases": [],
        "focus": "",
    }
    payload = {
        "meta": {
            "layers": {r["layer"]: {"linetype": "Continuous"} for r in lines},
            "linetypes": {},
            "blocks": [],
            "entity_counts": {"LINE": len(lines)},
        },
        "lines": [
            [
                r["handle"],
                r["layer"],
                "Continuous",
                r["mm_start"],
                r["mm_end"],
                "regular",
                n,
                [
                    r["raw_start"],
                    r["raw_end"],
                    r["dx_mm"],
                    r["dy_mm"],
                    r["dz_mm"],
                    r["length_mm"],
                    r["length_3d_mm"],
                    r["angle_rad"],
                    r["unit"],
                    r["factor_to_mm"],
                ],
            ]
            for n, r in enumerate(metrics)
        ],
    }
    return report, payload, metrics
