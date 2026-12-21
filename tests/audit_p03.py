"""独立复核公开样题的每一条线。直接读 DXF 组码，用十进制差值重算距离。"""

import csv
import math
import sys
from decimal import Decimal
from pathlib import Path
from audit_p02 import load, scan


def audit(run):
    report = load(run / "report.json")
    p2 = load(Path(report["p02_report"]))
    original = load(Path(p2["p01_manifest"]))
    assert report["pack_id"] == "sample" and not report["errors"]
    assert len(report["drawings"]) == 10 and len(report["complete_cases"]) == 5
    total = active = warnings = axes = 0
    peak = axis_peak = 0.0
    for case in original["cases"]:
        cid = case["case_id"]
        text = Path(case["instruction_md"]).read_text(encoding="utf-8-sig")
        assert "图纸单位为毫米" in text
        for name, key in (("architecture", "arch_dxf"), ("structure", "struct_dxf")):
            folder = run / cid / name
            header, _, rows = scan(Path(case[key]))
            unit = load(folder / "unit_audit.json")
            code = header["$INSUNITS"]
            assert code in (0, 4) and code == unit["insunits"] and unit["factor_to_mm"] == 1
            assert (unit["status"] == "WARNING") == (code == 0)
            if code == 0:
                assert "$INSUNITS=0" in " ".join(unit["warnings"])
                warnings += 1
            assert unit["axis_checks"]
            for check in unit["axis_checks"]:
                a, b = check["raw_coords"]
                error = abs(abs(a - b) - check["expected_mm"])
                assert error <= 10 and check["ok"]
                axes += 1
                axis_peak = max(axis_peak, error)
            converted = load(folder / "lines.json")
            metrics = load(folder / "lines_metrics.json")
            lengths = []
            for (handle, layer, lt, start, end, kind), mm, r in zip(rows, converted, metrics, strict=True):
                total += 1
                assert handle == r["handle"] == mm["handle"]
                assert mm["raw_start"] == mm["mm_start"] == start
                assert mm["raw_end"] == mm["mm_end"] == end
                assert mm["unit_converted"] and all(r[k] == v for k, v in mm.items())
                x, y, z = [Decimal(str(v)) - Decimal(str(u)) for u, v in zip(start, end)]
                length = float((x * x + y * y).sqrt())
                spatial = float((x * x + y * y + z * z).sqrt())
                for key2, value in zip(
                    ("dx_mm", "dy_mm", "dz_mm", "length_mm", "length_3d_mm"),
                    (float(x), float(y), float(z), length, spatial),
                ):
                    error = abs(r[key2] - value)
                    assert error < 0.01, (cid, name, handle, key2, error)
                    peak = max(peak, error)
                assert r["planar_valid"] == (kind == "regular")
                if not r["planar_valid"]:
                    assert r["angle_rad"] is None
                    continue
                angle = r["angle_rad"]
                assert abs(length * math.cos(angle) - float(x)) < 0.01
                assert abs(length * math.sin(angle) - float(y)) < 0.01
                lengths.append(length)
                if cid == "001" and name == "architecture" and handle == "E7BE":
                    assert (x, y, length) == (-120, 0, 120)
                    print("E7BE", x, y, length)
            active += len(lengths)
            with (folder / "length_stats.csv").open(encoding="utf-8-sig") as f:
                stats = next(csv.DictReader(f))
            assert int(stats["count"]) == len(lengths)
            assert int(stats["excluded"]) == len(rows) - len(lengths)
            lengths.sort()
            for col, q in zip(
                ("min_mm", "p05_mm", "p25_mm", "p50_mm", "p75_mm", "p95_mm", "max_mm"),
                (0, 0.05, 0.25, 0.5, 0.75, 0.95, 1),
            ):
                index = (len(lengths) - 1) * q
                a, b = lengths[math.floor(index)], lengths[math.ceil(index)]
                assert abs(float(stats[col]) - (a + (b - a) * (index % 1))) < 0.01
            print(cid, name, len(rows), len(lengths), flush=True)
    print(
        "总线数",
        total,
        "有效",
        active,
        "隔离",
        total - active,
        "单位告警",
        warnings,
        "轴距",
        axes,
        "轴距最大误差",
        axis_peak,
        "坐标差和长度最大误差",
        peak,
        "mm",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("独立复核需要开启断言")
    audit(Path(sys.argv[1]))
