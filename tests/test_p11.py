# -*- coding: utf-8 -*-
"""P11 真实偏心柱：视图范围过滤 + 真实批次识别回归。"""

from pathlib import Path

import pytest

from cad2bim.p11 import _candidate_views, _select_view, _view_rows, resolve_inputs

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def test_view_rows_excludes_other_sheets_same_mark():
    """同名柱表在别的图框里还有一份：只保留当前视图范围，避免 KZ4 匹配到 3 项。"""
    rows = [
        {"layer": "COLU", "bbox_mm": [100, 100, 200, 200]},
        {"layer": "柱表文字", "bbox_mm": [500, 500, 510, 510]},
        {"layer": "柱表文字", "bbox_mm": [9000, 9000, 9010, 9010]},
        {"layer": "DIMENSION", "bbox_mm": [100, 100, 110, 110]},
    ]
    kept = _view_rows(rows, [0, 0, 1000, 1000])
    assert len(kept) == 2
    assert all(r["layer"] != "DIMENSION" for r in kept)
    assert all(r["bbox_mm"][0] < 1000 for r in kept)


@pytest.mark.skipif(
    not (ARTIFACTS / "p04" / "sample").is_dir()
    or not (ARTIFACTS / "p07" / "sample").is_dir(),
    reason="需要先跑 P04–P07 生成真实批次 artifacts",
)
def test_p11_recognizes_real_eccentric_columns():
    """真实 001 的 F2 墙柱平面：应识别出多根真实柱，且至少一根存在 >20 mm 偏心。"""
    inputs = resolve_inputs("001", ARTIFACTS)
    rows = __import__("json").loads(
        (inputs["p04"] / "001" / "structure" / "flat_geometry.json").read_text(encoding="utf-8")
    )
    levels = __import__("json").loads(
        (inputs["p07"] / "001" / "elevations.json").read_text(encoding="utf-8")
    )
    candidates = _candidate_views(inputs, "001")
    chosen, found, held = _select_view(candidates, rows, levels, ["1", "A"])
    assert "墙柱" in chosen["grid"]["title"]
    assert len(found) >= 10
    assert any((e["offset_mm"][0] ** 2 + e["offset_mm"][1] ** 2) ** 0.5 > 20 for e in found)
    assert all(e["ifc_class"] == "IfcColumn" for e in found)
