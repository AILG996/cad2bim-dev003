# -*- coding: utf-8 -*-
"""WP4 回归测试：框架结构一致性门禁与 HATCH/INSERT 柱偏心复核（不误伤 LWPOLYLINE 实线柱）。"""

from __future__ import annotations

import ezdxf

from cad2bim.adapters.codex_bridge import audit_frame_structure_consistency
from cad2bim.elements.column_detector import _refine_hatch_column_eccentricity_with_dims


def _col(eid: str, sid: str, zb: float, zt: float, src: str = "column_contour", x0: float = 0.0, x1: float = 400.0) -> dict:
    return {
        "element_id": eid,
        "category": "column",
        "storey_id": sid,
        "profile_mm": [[x0, 0.0], [x1, 0.0], [x1, 400.0], [x0, 400.0]],
        "z_bottom_mm": zb,
        "z_top_mm": zt,
        "provenance": {"file": "structure.dxf", "view_id": "ST-01", "handles": ["C1"], "source_type": src},
    }


def test_frame_structure_consistency_detects_vertical_gap_and_missing_handle():
    storeys = [
        {"storey_id": "F1", "elevation_mm": 0.0},
        {"storey_id": "F2", "elevation_mm": 3900.0},
    ]
    # 正常连续柱
    ok_res = audit_frame_structure_consistency(
        {"F1": [_col("C1", "F1", -800, 3800)], "F2": [_col("C2", "F2", 3800, 7100)]},
        {},
        [{"element_id": "S1", "storey_id": "F2", "predefined_type": "FLOOR", "profile_mm": [[0, 0], [5000, 0], [5000, 5000], [0, 5000]], "provenance": {"handles": ["H1"]}}],
        storeys,
    )
    assert ok_res["column_vertical_gap_count"] == 0
    assert ok_res["all_struct_handles_present"] is True

    # 100 mm 竖向断层 + 无句柄楼板
    bad_res = audit_frame_structure_consistency(
        {"F1": [_col("C1", "F1", -800, 3800)], "F2": [_col("C2", "F2", 3900, 7100)]},
        {},
        [{"element_id": "S1", "storey_id": "F2", "predefined_type": "FLOOR", "profile_mm": [[0, 0], [5000, 0], [5000, 5000], [0, 5000]], "provenance": {"handles": []}}],
        storeys,
    )
    assert bad_res["column_vertical_gap_count"] == 1
    assert bad_res["column_vertical_gaps_sample"][0]["gap_mm"] == 100.0
    assert bad_res["all_struct_handles_present"] is False
    assert bad_res["missing_handles_by_struct_category"]["slab"] == 1


def test_dim_eccentricity_refinement_skips_lwpolyline_columns():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_linear_dim(base=(200, -300), p1=(0, 0), p2=(450, 0), dimstyle="EZDXF", override={"dimtxt": 100}).render()
    plans = [{"view_id": "ST-01", "bbox_mm": [-1000, -1000, 2000, 2000], "frame": {"transform_2d": [[1, 0, 0], [0, 1, 0]]}}]

    c_poly = _col("C-POLY", "F2", 3800, 7100, src="column_contour", x0=0, x1=400)
    c_hatch = _col("C-HATCH", "F2", 3800, 7100, src="column_hatch", x0=0, x1=400)
    n = _refine_hatch_column_eccentricity_with_dims(doc, plans, {"F2": [c_poly, c_hatch]})
    assert n == 1
    assert not c_poly["provenance"].get("eccentricity_refined")
    assert c_hatch["provenance"].get("eccentricity_refined") is True
    assert c_hatch["provenance"]["eccentricity_dim_mismatch_mm"] == -50.0
