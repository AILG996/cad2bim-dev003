# -*- coding: utf-8 -*-
"""
P1B 回归与单元测试：
1. slab_detector.py：多标高退台裙房屋面（按 13.55m / 9.55m 梁簇分区定高，未覆盖区仍保留上层默认屋面，排除上层塔楼内梁）；
2. slab_detector.py：出屋面通高闭合墙体屋面盖板（S-PENTHOUSE-WALL-CAP-*，拒收单道直墙/L型墙/女儿墙，防同标高重复建板）；
3. pipeline_v01.py：
   - _extract_rf_parapet_top_z_mm 解析行内与引出线分离女儿墙顶标高并拒绝越界值；
   - _refine_rf_penthouse_vs_parapet_walls 区分紧凑楼梯间/室内机房墙与外圈真女儿墙；
   - _extend_rf_columns_to_penthouse_roof 向通高非女儿墙 RF 机房墙延伸柱顶并忽略女儿墙。
"""

from __future__ import annotations

import ezdxf
import numpy as np
import pytest
from shapely.geometry import Polygon

from cad2bim.elements.slab_detector import (
    build_approx_slabs_from_walls,
    build_penthouse_wall_enclosure_roofs,
)
from cad2bim.pipeline_v01 import (
    _extend_rf_columns_to_penthouse_roof,
    _extract_rf_parapet_top_z_mm,
    _refine_rf_penthouse_vs_parapet_walls,
)


def _rect_poly(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _make_wall(
    eid: str,
    storey_id: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    zb: float,
    zt: float,
    *,
    thick: float = 200.0,
    role: str | None = None,
    source_type: str = "computed_double_line",
) -> dict:
    dx, dy = x1 - x0, y1 - y0
    ln = float(np.hypot(dx, dy))
    nx, ny = -dy / ln * (thick * 0.5), dx / ln * (thick * 0.5)
    prov: dict = {
        "file": "architecture.dxf",
        "view_id": storey_id,
        "handles": [f"H_{eid}"],
        "source_type": source_type,
    }
    if role is not None:
        prov["rf_wall_role"] = role
    return {
        "element_id": eid,
        "category": "wall",
        "ifc_class": "IfcWall",
        "predefined_type": None,
        "storey_id": storey_id,
        "storey_name": storey_id,
        "geometry_type": "vertical_extrusion",
        "profile_mm": [
            [x0 - nx, y0 - ny],
            [x1 - nx, y1 - ny],
            [x1 + nx, y1 + ny],
            [x0 + nx, y0 + ny],
        ],
        "centerline_mm": [[x0, y0], [x1, y1]],
        "thickness_mm": thick,
        "length_mm": ln,
        "z_bottom_mm": zb,
        "z_top_mm": zt,
        "provenance": prov,
    }


def _make_beam(
    eid: str,
    storey_id: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z_top: float,
    *,
    width: float = 300.0,
    height: float = 600.0,
) -> dict:
    dx, dy = x1 - x0, y1 - y0
    ln = float(np.hypot(dx, dy))
    nx, ny = -dy / ln * (width * 0.5), dx / ln * (width * 0.5)
    return {
        "element_id": eid,
        "category": "beam",
        "ifc_class": "IfcBeam",
        "predefined_type": None,
        "storey_id": storey_id,
        "storey_name": storey_id,
        "geometry_type": "vertical_extrusion",
        "profile_mm": [
            [x0 - nx, y0 - ny],
            [x1 - nx, y1 - ny],
            [x1 + nx, y1 + ny],
            [x0 + nx, y0 + ny],
        ],
        "centerline_mm": [[x0, y0], [x1, y1]],
        "width_mm": width,
        "height_mm": height,
        "z_bottom_mm": z_top - height,
        "z_top_mm": z_top,
        "provenance": {
            "file": "structure.dxf",
            "view_id": storey_id,
            "handles": [f"H_{eid}"],
            "source_type": "struct_double_line_beam",
        },
    }


def _make_beam_grid(
    prefix: str,
    storey_id: str,
    xs: list[float],
    ys: list[float],
    z_top: float,
) -> list[dict]:
    beams: list[dict] = []
    idx = 0
    for y in ys:
        for xa, xb in zip(xs[:-1], xs[1:]):
            idx += 1
            beams.append(_make_beam(f"{prefix}-X{idx}", storey_id, xa, y, xb, y, z_top))
    for x in xs:
        for ya, yb in zip(ys[:-1], ys[1:]):
            idx += 1
            beams.append(_make_beam(f"{prefix}-Y{idx}", storey_id, x, ya, x, yb, z_top))
    return beams


def _make_col(eid: str, storey_id: str, cx: float, cy: float, zb: float, zt: float, size: float = 500.0) -> dict:
    hs = size * 0.5
    return {
        "element_id": eid,
        "category": "column",
        "ifc_class": "IfcColumn",
        "predefined_type": None,
        "storey_id": storey_id,
        "storey_name": storey_id,
        "geometry_type": "vertical_extrusion",
        "profile_mm": _rect_poly(cx - hs, cy - hs, cx + hs, cy + hs),
        "z_bottom_mm": zb,
        "z_top_mm": zt,
        "provenance": {
            "file": "architecture.dxf",
            "view_id": storey_id,
            "handles": [f"H_{eid}"],
            "source_type": "column_contour",
        },
    }


def _make_box_walls(
    prefix: str,
    storey_id: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    zb: float,
    zt: float,
    *,
    role: str | None = None,
    source_type: str = "computed_double_line",
) -> list[dict]:
    return [
        _make_wall(f"{prefix}-S", storey_id, x0, y0, x1, y0, zb, zt, role=role, source_type=source_type),
        _make_wall(f"{prefix}-N", storey_id, x0, y1, x1, y1, zb, zt, role=role, source_type=source_type),
        _make_wall(f"{prefix}-W", storey_id, x0, y0, x0, y1, zb, zt, role=role, source_type=source_type),
        _make_wall(f"{prefix}-E", storey_id, x1, y0, x1, y1, zb, zt, role=role, source_type=source_type),
    ]


def test_multi_elevation_setback_podium_roofs_double_height_and_fallback():
    """
    双层通高裙房（F2 -> F3）：
    - Wing A (400 m², 8m 柱网) 屋面梁在 13550 mm -> 屋面板归 F4、z_top = 13550；
    - Wing B (256 m², 8m 柱网) 屋面梁在 9550 mm -> 屋面板归 F3、z_top = 9550；
    - Wing C (100 m²) 无高标高梁 -> 回退至 F3 默认屋面 8950 mm；
    - 主塔楼 F3 (8950) 与 F4 (12850) 内部楼面梁不得污染退台屋面定高。
    """
    storey_elev_map = {
        "F2": {"storey_name": "二层", "z_bottom_mm": 5100.0, "z_top_mm": 9000.0, "struct_top_z_mm": 5050.0},
        "F3": {"storey_name": "三层", "z_bottom_mm": 9000.0, "z_top_mm": 12900.0, "struct_top_z_mm": 8950.0},
        "F4": {"storey_name": "四层", "z_bottom_mm": 12900.0, "z_top_mm": 16800.0, "struct_top_z_mm": 12850.0},
    }

    # F2 占整块 [0, 48000] x [0, 40000]；F3/F4 主塔楼退台至 [0, 48000] x [0, 16000]
    walls_by_storey = {
        "F2": _make_box_walls("W-F2", "F2", 0.0, 0.0, 48000.0, 40000.0, 5100.0, 9000.0),
        "F3": _make_box_walls("W-F3", "F3", 0.0, 0.0, 48000.0, 16000.0, 9000.0, 12900.0),
        "F4": _make_box_walls("W-F4", "F4", 0.0, 0.0, 48000.0, 16000.0, 12900.0, 16800.0),
    }

    # F2 楼面梁 + F3/F4 主塔楼内部梁 + Wing A (13550) + Wing B (9550)，Wing C (x=38000..48000) 无梁
    beams_by_storey = {
        "F2": _make_beam_grid("B-F2", "F2", [0.0, 8000.0, 16000.0, 24000.0, 32000.0, 40000.0, 48000.0], [0.0, 8000.0, 16000.0, 24000.0, 32000.0, 40000.0], 5050.0),
        "F3": (
            _make_beam_grid("B-F3-TWR", "F3", [0.0, 8000.0, 16000.0, 24000.0, 32000.0, 40000.0, 48000.0], [0.0, 8000.0, 16000.0], 8950.0)
            + _make_beam_grid("B-WING-B", "F3", [20000.0, 28000.0, 36000.0], [18000.0, 26000.0, 34000.0], 9550.0)
        ),
        "F4": (
            _make_beam_grid("B-F4-TWR", "F4", [0.0, 8000.0, 16000.0, 24000.0, 32000.0, 40000.0, 48000.0], [0.0, 8000.0, 16000.0], 12850.0)
            + _make_beam_grid("B-WING-A", "F4", [1000.0, 9000.0, 17000.0], [18000.0, 26000.0, 34000.0, 39500.0], 13550.0)
        ),
    }

    slabs = build_approx_slabs_from_walls(
        walls_by_storey,
        storey_elev_map,
        slab_thickness_mm=120.0,
        beams_by_storey=beams_by_storey,
        polygonize_slabs=False,
        allow_auto_pad_footing=False,
    )

    setback_roofs = [
        s for s in slabs
        if s.get("predefined_type") == "ROOF" and (s.get("provenance") or {}).get("source_type") == "setback_podium_roof"
    ]
    by_z = {round(float(s["z_top_mm"]), 0): s for s in setback_roofs}
    assert {13550.0, 9550.0, 8950.0}.issubset(by_z.keys()), f"Got setback Zs: {sorted(by_z.keys())}"

    wing_a = by_z[13550.0]
    wing_b = by_z[9550.0]
    wing_c = by_z[8950.0]

    assert wing_a["storey_id"] == "F4"
    assert wing_b["storey_id"] == "F3"
    assert wing_c["storey_id"] == "F3"

    pa = Polygon(wing_a["profile_mm"], wing_a.get("holes_mm") or [])
    pb = Polygon(wing_b["profile_mm"], wing_b.get("holes_mm") or [])
    pc = Polygon(wing_c["profile_mm"], wing_c.get("holes_mm") or [])
    assert pa.area / 1e6 == pytest.approx(16.0 * 21.5, rel=0.12)
    assert pb.area / 1e6 == pytest.approx(16.0 * 16.0, rel=0.15)
    assert pc.area / 1e6 >= 100.0
    # 8950 兜底板绝不与 13550 / 9550 梁簇分区重叠
    assert pc.intersection(pa).area < 1e4
    assert pc.intersection(pb).area < 1e4
    assert pa.intersection(pb).area < 1e4
    # 溯源句柄非空（P08 零缺句柄）
    for s in setback_roofs:
        assert (s.get("provenance") or {}).get("handles"), f"Missing handles on {s['element_id']}"


def test_penthouse_wall_enclosure_roof_cap_and_non_parapet_guard():
    """
    - RF 闭合通高机房墙（含 1200 mm 门洞缺口，面积 30 m²）生成 S-PENTHOUSE-WALL-CAP-1（z=22380..22500，带墙句柄）；
    - 单道直墙、L 型两道墙、以及标为 parapet 的闭合女儿墙均不得触发误生盖板；
    - 若已有同标高（±400 mm）ROOF 盖板覆盖 >= 50%，不再重复生成。
    """
    storey_elev_map = {
        "F5": {"storey_name": "五层", "z_bottom_mm": 15600.0, "z_top_mm": 19500.0},
        "RF": {"storey_name": "屋顶层", "z_bottom_mm": 19500.0, "z_top_mm": 21000.0},
    }
    # 闭合 6m x 5m 机房（西墙留 1200 mm 门洞缺口）
    ph_walls = [
        _make_wall("W-RF-PH-001", "RF", 2000.0, 2000.0, 8000.0, 2000.0, 19500.0, 22500.0, role="penthouse"),
        _make_wall("W-RF-PH-002", "RF", 2000.0, 7000.0, 8000.0, 7000.0, 19500.0, 22500.0, role="penthouse"),
        _make_wall("W-RF-PH-003", "RF", 8000.0, 2000.0, 8000.0, 7000.0, 19500.0, 22500.0, role="penthouse"),
        _make_wall("W-RF-PH-004A", "RF", 2000.0, 2000.0, 2000.0, 3800.0, 19500.0, 22500.0, role="penthouse"),
        _make_wall("W-RF-PH-004B", "RF", 2000.0, 5000.0, 2000.0, 7000.0, 19500.0, 22500.0, role="penthouse"),
    ]
    # 干扰项：1) 单道 15m 高直墙；2) L 型两道高墙；3) 标为 parapet 的闭合女儿墙
    single_wall = [_make_wall("W-RF-STR", "RF", 15000.0, 2000.0, 30000.0, 2000.0, 19500.0, 22500.0, role="penthouse")]
    l_walls = [
        _make_wall("W-RF-L1", "RF", 15000.0, 10000.0, 25000.0, 10000.0, 19500.0, 22500.0, role="penthouse"),
        _make_wall("W-RF-L2", "RF", 15000.0, 10000.0, 15000.0, 20000.0, 19500.0, 22500.0, role="penthouse"),
    ]
    parapet_box = _make_box_walls(
        "W-RF-PP", "RF", 20000.0, 20000.0, 28000.0, 26000.0, 19500.0, 22500.0,
        role="parapet", source_type="roof_parapet_wall",
    )

    slabs = build_approx_slabs_from_walls(
        {"F5": _make_box_walls("W-F5", "F5", 0.0, 0.0, 35000.0, 30000.0, 15600.0, 19500.0)},
        storey_elev_map,
        slab_thickness_mm=120.0,
        rf_walls=ph_walls + single_wall + l_walls + parapet_box,
        polygonize_slabs=False,
        allow_auto_pad_footing=False,
    )

    wall_caps = [
        s for s in slabs
        if (s.get("provenance") or {}).get("source_type") == "penthouse_wall_enclosure_roof"
    ]
    assert len(wall_caps) == 1
    cap = wall_caps[0]
    assert cap["element_id"] == "S-PENTHOUSE-WALL-CAP-1"
    assert cap["predefined_type"] == "ROOF"
    assert cap["storey_id"] == "RF"
    assert cap["z_top_mm"] == pytest.approx(22500.0)
    assert cap["z_bottom_mm"] == pytest.approx(22380.0)
    cap_poly = Polygon(cap["profile_mm"])
    assert cap_poly.area / 1e6 == pytest.approx(30.0, rel=0.15)
    assert set((cap.get("provenance") or {}).get("handles") or []).intersection(
        {"H_W-RF-PH-001", "H_W-RF-PH-002", "H_W-RF-PH-003"}
    )

    # 幂等性：传入已含该屋面盖板的 existing_slabs 时不得重复生成
    dup_caps = build_penthouse_wall_enclosure_roofs(ph_walls, slabs, storey_elev_map, slab_thickness_mm=120.0)
    assert dup_caps == []


def test_extract_rf_parapet_top_z_mm_patterns_and_bounds():
    """验证女儿墙顶标高解析：行内标注、括号后缀、分离引出线对及越界拒绝。"""
    bbox = [0.0, 0.0, 50000.0, 40000.0]

    # Case 1: 行内 女儿墙顶标高24.900（002 式）
    doc1 = ezdxf.new("R2010")
    msp1 = doc1.modelspace()
    msp1.add_text("女儿墙顶标高24.900", dxfattribs={"insert": (10000.0, 10000.0)})
    msp1.add_text("女儿墙顶标高24.900", dxfattribs={"insert": (25000.0, 10000.0)})
    # 框外干扰文本不得参与
    msp1.add_text("女儿墙顶标高23.100", dxfattribs={"insert": (80000.0, 10000.0)})
    assert _extract_rf_parapet_top_z_mm(doc1, bbox, rf_z_mm=21850.0) == pytest.approx(24900.0)

    # Case 2: 行内 21.3(女儿墙)
    doc2 = ezdxf.new("R2010")
    doc2.modelspace().add_text("21.3(女儿墙)", dxfattribs={"insert": (12000.0, 15000.0)})
    assert _extract_rf_parapet_top_z_mm(doc2, bbox, rf_z_mm=19500.0) == pytest.approx(21300.0)

    # Case 3: 分离引出线对（003 式：女儿墙顶标高 + 邻近 21.300 / 20.400 / 22.200 -> 中位数 21300）
    doc3 = ezdxf.new("R2010")
    msp3 = doc3.modelspace()
    for idx, val in enumerate(["20.400", "21.300", "21.300", "22.200"]):
        x = 5000.0 + idx * 8000.0
        msp3.add_text("女儿墙顶标高", dxfattribs={"insert": (x, 10000.0)})
        msp3.add_text(val, dxfattribs={"insert": (x - 100.0, 10900.0)})
    assert _extract_rf_parapet_top_z_mm(doc3, bbox, rf_z_mm=19500.0) == pytest.approx(21300.0)

    # Case 4: 越界值（高差 < 400 mm 或 > 3500 mm）必须拒绝并返回 None
    doc4 = ezdxf.new("R2010")
    msp4 = doc4.modelspace()
    msp4.add_text("19.7(女儿墙)", dxfattribs={"insert": (10000.0, 10000.0)})  # +200 mm < 400
    msp4.add_text("女儿墙顶标高25.000", dxfattribs={"insert": (20000.0, 10000.0)})  # +5500 mm > 3500
    assert _extract_rf_parapet_top_z_mm(doc4, bbox, rf_z_mm=19500.0) is None


def test_refine_rf_penthouse_vs_parapet_and_extend_rf_columns():
    """
    - 紧凑楼梯间墙（含内墙 + RF 柱 + 楼梯井）被误标为 parapet 时提升为 penthouse 且不被压为 1100 mm；
    - 外圈真女儿墙保留为 parapet 并采用显式女儿墙高度；
    - _extend_rf_columns_to_penthouse_roof 仅向通高非女儿墙 RF 机房墙延伸柱顶，忽略短/高女儿墙。
    """
    rf_z = 21850.0
    roof_slab = {
        "element_id": "S-F5-CAP",
        "category": "slab",
        "ifc_class": "IfcSlab",
        "predefined_type": "ROOF",
        "storey_id": "RF",
        "profile_mm": _rect_poly(0.0, 0.0, 24000.0, 28000.0),
        "z_bottom_mm": 21150.0,
        "z_top_mm": 21850.0,
        "provenance": {"source_type": "wall_col_beam_envelope_roof"},
    }
    # 紧凑楼梯间围墙（x=15000..22400, y=0..6100，占屋面面积 6.7%）最初全误标为 parapet
    stair_pp_walls = _make_box_walls(
        "W-STAIR", "RF", 15000.0, 0.0, 22400.0, 6100.0, rf_z, rf_z + 1100.0,
        role="parapet", source_type="roof_parapet_wall",
    )
    # 远端独立外圈真女儿墙（位于北侧屋顶边缘 y=28000，无柱无楼梯无内墙）
    true_parapet = _make_wall(
        "W-NORTH-PP", "RF", 0.0, 28000.0, 24000.0, 28000.0, rf_z, rf_z + 1100.0,
        role="parapet", source_type="roof_parapet_wall",
    )
    stair_cols = [
        _make_col("C-RF-001", "RF", 15000.0, 0.0, rf_z, rf_z + 1500.0),
        _make_col("C-RF-002", "RF", 22400.0, 0.0, rf_z, rf_z + 1500.0),
        _make_col("C-RF-003", "RF", 15000.0, 6100.0, rf_z, rf_z + 1500.0),
        _make_col("C-RF-004", "RF", 22400.0, 6100.0, rf_z, rf_z + 1500.0),
    ]
    parapet_col = _make_col("C-RF-PP", "RF", 12000.0, 28000.0, rf_z, rf_z + 1500.0)
    f5_stairwell = Polygon(_rect_poly(16500.0, 3000.0, 22000.0, 5800.0))

    pp_out, ph_out = _refine_rf_penthouse_vs_parapet_walls(
        stair_pp_walls + [true_parapet],
        [],
        rf_z,
        all_slabs=[roof_slab],
        rf_columns=stair_cols + [parapet_col],
        stairwells_by_storey={"F5": [f5_stairwell]},
        storey_elev_map={
            "F5": {"storey_name": "五层", "z_bottom_mm": 17950.0, "z_top_mm": 21850.0},
            "RF": {"storey_name": "屋顶层", "z_bottom_mm": 21850.0, "z_top_mm": 23350.0},
        },
        explicit_parapet_top_z_mm=24900.0,
        parapet_h_mm=3050.0,
    )

    assert {w["element_id"] for w in pp_out} == {"W-NORTH-PP"}
    assert pp_out[0]["z_top_mm"] == pytest.approx(24900.0)
    assert pp_out[0]["provenance"]["rf_wall_role"] == "parapet"

    assert {w["element_id"] for w in ph_out} == {"W-STAIR-S", "W-STAIR-N", "W-STAIR-W", "W-STAIR-E"}
    for hw in ph_out:
        assert hw["z_top_mm"] == pytest.approx(24900.0)
        assert hw["provenance"]["rf_wall_role"] == "penthouse"
        assert hw["provenance"]["source_type"] == "computed_double_line"

    # 柱顶延伸：4 根楼梯间柱延伸至 24900，北侧贴高女儿墙的柱不得被女儿墙拉高
    ext_cnt = _extend_rf_columns_to_penthouse_roof(
        stair_cols + [parapet_col],
        rf_z,
        all_slabs=[roof_slab],
        all_beams=[],
        all_walls=ph_out + pp_out,
    )
    assert ext_cnt == 4
    for sc in stair_cols:
        assert sc["z_top_mm"] == pytest.approx(24900.0)
    assert parapet_col["z_top_mm"] == pytest.approx(rf_z + 1500.0)
