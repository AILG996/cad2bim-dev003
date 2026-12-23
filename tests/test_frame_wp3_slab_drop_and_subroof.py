# -*- coding: utf-8 -*-
"""WP3 回归测试：楼板跨标高梁过滤、正证据洞口保留、Codex subroof 等坡屋面与分阶基础、句柄溯源。"""

from __future__ import annotations

from shapely.geometry import Polygon, box

from cad2bim.adapters.codex_bridge import (
    audit_batch_with_p08,
    build_codex_pitched_roof,
    normalize_provenance_for_p08,
)
from cad2bim.elements.slab_detector import (
    _poly_to_slab_records,
    _polygonize_slab_region,
    build_approx_slabs_from_walls,
    build_pitched_roof_from_facets,
)


def _rect_elem(eid: str, cat: str, sid: str, x0: float, y0: float, x1: float, y1: float, zb: float, zt: float, hdl: str) -> dict:
    return {
        "element_id": eid,
        "category": cat,
        "storey_id": sid,
        "profile_mm": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        "z_bottom_mm": zb,
        "z_top_mm": zt,
        "provenance": {"file": "structure.dxf", "view_id": sid, "handles": [hdl], "source_type": "computed"},
    }


def test_cross_elevation_podium_beams_do_not_pollute_floor_slab():
    # F4 主板 0..10m x 0..10m，z_top=12850；额外存在 13550 的裙房屋面梁 10..20m
    walls = {
        "F4": [
            _rect_elem("W1", "wall", "F4", 0, 0, 10000, 200, 12900, 16800, "W1H"),
            _rect_elem("W2", "wall", "F4", 9800, 0, 10000, 10000, 12900, 16800, "W2H"),
            _rect_elem("W3", "wall", "F4", 0, 9800, 10000, 10000, 12900, 16800, "W3H"),
            _rect_elem("W4", "wall", "F4", 0, 0, 200, 10000, 12900, 16800, "W4H"),
        ]
    }
    beams = {
        "F4": [
            _rect_elem("B-MAIN", "beam", "F4", 0, 4800, 10000, 5100, 12250, 12850, "BM1"),
            _rect_elem("B-POD1", "beam", "F4", 10000, 0, 20000, 300, 12950, 13550, "BP1"),
            _rect_elem("B-POD2", "beam", "F4", 19700, 0, 20000, 10000, 12950, 13550, "BP2"),
            _rect_elem("B-POD3", "beam", "F4", 10000, 9700, 20000, 10000, 12950, 13550, "BP3"),
        ]
    }
    elev_map = {
        "F4": {
            "storey_name": "四层",
            "z_bottom_mm": 12900.0,
            "z_top_mm": 16800.0,
            "arch_finish_z_mm": 12900.0,
            "struct_top_z_mm": 12850.0,
            "struct_level_fallback": False,
        }
    }
    slabs = build_approx_slabs_from_walls(walls, elev_map, beams_by_storey=beams, allow_auto_pad_footing=False)
    f4_floor = next(s for s in slabs if s["element_id"].startswith("S-F4-FLOOR"))
    ext = Polygon(f4_floor["profile_mm"])
    # 13550 裙房屋面梁不可把 F4 12850 楼板外扩到 x=20000
    assert ext.bounds[2] <= 10200.0
    assert f4_floor["provenance"]["handles"]
    normalize_provenance_for_p08(slabs)
    audit = audit_batch_with_p08(slabs, [{"storey_id": "F4", "storey_name": "四层", "elevation_mm": 12900.0}])
    assert audit["rejected_count"] == 0


def test_polygonize_keeps_normal_bay_and_cuts_labeled_void():
    # 外框 18.6m x 10m：左跨 9m x 9.4m（84.6 m² 常规柱网），右跨 9m x 9.4m
    beams = [
        _rect_elem("B1", "beam", "F2", 0, 0, 18600, 300, 3200, 3800, "H1"),
        _rect_elem("B2", "beam", "F2", 0, 9700, 18600, 10000, 3200, 3800, "H2"),
        _rect_elem("B3", "beam", "F2", 0, 0, 300, 10000, 3200, 3800, "H3"),
        _rect_elem("B4", "beam", "F2", 18300, 0, 18600, 10000, 3200, 3800, "H4"),
        _rect_elem("B5", "beam", "F2", 9000, 0, 9300, 10000, 3200, 3800, "H5"),
    ]
    env = box(0, 0, 18600, 10000)

    # 无洞口文字 -> 正常 9m x 9.4m 柱网完全填实
    geom_no_void, info0 = _polygonize_slab_region([], [], beams, env, void_texts=[])
    assert geom_no_void is not None
    assert info0["preserved_voids"] == 0
    assert len(list(geom_no_void.interiors)) == 0

    # 有“中庭”文字 -> 仅在命中洞口文字处保留真实内环
    geom_void, info1 = _polygonize_slab_region([], [], beams, env, void_texts=[(4500.0, 5000.0, "中庭上空")])
    assert geom_void is not None
    assert info1["preserved_voids"] == 1
    assert len(list(geom_void.interiors)) == 1


def test_codex_subroof_pitched_roof_and_fallback():
    # 四坡等坡屋面 10m x 6m：4 条外檐 + 4 条斜脊 + 1 条正脊 (3000,3000)-(7000,3000)
    # 檐口 z=10000，正脊 z=11500（slope=0.5）
    segs = [
        ((0, 0), (10000, 0)),
        ((10000, 0), (10000, 6000)),
        ((10000, 6000), (0, 6000)),
        ((0, 6000), (0, 0)),
        ((0, 0), (3000, 3000)),
        ((0, 6000), (3000, 3000)),
        ((10000, 0), (7000, 3000)),
        ((10000, 6000), (7000, 3000)),
        ((3000, 3000), (7000, 3000)),
    ]
    handles = [f"RH{i}" for i in range(len(segs))]
    # 文字锚点偏离棱线 120 mm（验证吸附投影）
    spots = [(5000.0, 120.0, 10000.0), (5000.0, 3120.0, 11500.0)]
    roofs = build_codex_pitched_roof(
        segs, spots, "F3", "三层", top_eave_z_mm=10000.0, roof_thickness_mm=140.0, roof_line_handles=handles
    )
    assert roofs is not None and len(roofs) == 4
    assert roofs[0]["provenance"]["codex_subroof"] is True
    assert roofs[0]["provenance"]["handles"]
    assert roofs[0]["provenance"]["roof_control_residual_mm"] <= 1.0

    # 开放悬挂线段 -> subroof 安全返回 None，build_pitched_roof_from_facets 不崩
    bad = build_codex_pitched_roof(segs[:-2], spots, "F3", "三层", top_eave_z_mm=10000.0)
    assert bad is None
    assert build_pitched_roof_from_facets(segs[:-2], spots, "F3", "三层", top_eave_z_mm=10000.0, strict=True) == []


def test_poly_to_slab_records_carries_real_handles_and_passes_p08():
    recs = _poly_to_slab_records(
        box(0, 0, 5000, 5000),
        "S-F2-FLOOR",
        "FLOOR",
        "F2",
        "二层",
        3800.0,
        120.0,
        "beam_col_polygonize_slab",
        source_handles=["A1", "B2"],
        source_file="structure.dxf",
    )
    assert len(recs) == 1
    assert recs[0]["provenance"]["handles"] == ["A1", "B2"]
    assert recs[0]["provenance"]["file"] == "structure.dxf"
    normalize_provenance_for_p08(recs)
    audit = audit_batch_with_p08(recs, [{"storey_id": "F2", "storey_name": "二层", "elevation_mm": 3900.0}])
    assert audit["missing_handle_count"] == 0
    assert audit["rejected_count"] == 0
