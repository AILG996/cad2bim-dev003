# -*- coding: utf-8 -*-
"""Task 5 TDD tests: MIF layer decoding, slab thickness specs, drop-slab cutting, 4-channel footings, and shared-frame splitting."""

from __future__ import annotations

from pathlib import Path

import ezdxf
import pytest
from shapely.geometry import Point, Polygon, box

from cad2bim.adapters.codex_bridge import audit_batch_with_p08, normalize_provenance_for_p08
from cad2bim.elements.slab_detector import (
    _extract_explicit_struct_drop_zones,
    _extract_footings_from_struct,
    _parse_foundation_schedule,
    _poly_to_exact_profile_and_holes,
    apply_area_conserving_drop_slabs,
    build_approx_slabs_from_walls,
    extract_wall_closed_room_polygon,
)
from cad2bim.ifc_engine.builder import export_elements_to_ifc
from cad2bim.ifc_engine.verifier import verify_ifc_independent
from cad2bim.views.dxf_utils import (
    block_contains_grid,
    decode_layer_name,
    is_grid_bubble_layer,
    is_grid_line_layer,
)
from cad2bim.views.struct_splitter import (
    _collect_doc_slab_spec_texts,
    detect_and_align_struct_views,
    parse_slab_thickness_specs,
)

_IDENT = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


# ---------------------------------------------------------------------------
# Test 1: AutoCAD MIF Chinese Layer Name Decoding & Grid Predicates
# ---------------------------------------------------------------------------


def test_mif_layer_decoding_and_grid_predicates():
    mif_bubble = r"\M+5B9AB\M+5D3C3-\M+5D6E1\M+5CFDF\M+5B1EA\M+5D7A2"
    mif_footing = r"\M+5B3D0\M+5CCA8"
    mif_detail_axis = r"\M+5CFEA\M+5CDBC-\M+5D6E1\M+5CFDF"
    mif_axis = r"\M+5D6E1\M+5CFDF"

    assert decode_layer_name(mif_bubble) == "公用-轴线标注"
    assert decode_layer_name(mif_footing) == "承台"
    assert decode_layer_name(mif_detail_axis) == "详图-轴线"
    assert decode_layer_name(mif_axis) == "轴线"

    assert is_grid_bubble_layer(mif_bubble) is True
    assert is_grid_line_layer(mif_bubble) is False
    assert is_grid_line_layer(mif_detail_axis) is True
    assert is_grid_line_layer(mif_axis) is True

    # Backward compatibility for ASCII and plain UTF-8 Chinese layers
    assert is_grid_line_layer("AXIS") is True
    assert is_grid_line_layer("DOTE") is True
    assert is_grid_line_layer("AXIS_TEXT") is False
    assert is_grid_bubble_layer("AXIS_IDEN") is True
    assert is_grid_bubble_layer("公用-轴线标注") is True

    # block_contains_grid with MIF-encoded block/layer names
    doc = ezdxf.new("R2010")
    blk_mif_name = doc.blocks.new(name=r"\M+5D6E1\M+5CFDF_BLK")
    blk_mif_name.add_line((0, 0), (5000, 0), dxfattribs={"layer": "0"})
    blk_mif_layer = doc.blocks.new(name="GENERIC_GRID_BLK")
    blk_mif_layer.add_line((0, 0), (5000, 0), dxfattribs={"layer": mif_detail_axis})
    blk_mif_layer.add_circle((0, -500), radius=400, dxfattribs={"layer": mif_bubble})
    blk_mif_layer.add_circle((5000, -500), radius=400, dxfattribs={"layer": mif_bubble})

    cache: dict[str, bool] = {}
    assert block_contains_grid(doc, r"\M+5D6E1\M+5CFDF_BLK", cache) is True
    assert block_contains_grid(doc, "GENERIC_GRID_BLK", cache) is True


# ---------------------------------------------------------------------------
# Test 2: Slab Thickness Specs (Composite, Hollow-Core, Split Same-Line, Exclusions, Finish Diff)
# ---------------------------------------------------------------------------


def test_parse_slab_thickness_specs_all_patterns():
    # 2a. Composite slab total thickness (prefer 130 over layer h=60 / h=70)
    res_comp = parse_slab_thickness_specs([
        ("2.本图未注明板均为叠合板，其板厚为130mm,叠合层h=60mm，现浇层h=70", 100.0, 200.0),
    ])
    assert res_comp["default_thickness_mm"] == pytest.approx(130.0)
    assert res_comp["evidence"]

    # 2b. Hollow-core slab shaded 290 mm & default 340 mm
    res_hollow = parse_slab_thickness_specs([
        ("阴影区域    空心板厚度为290mm，上翼缘现浇层厚度为60mm、下翼缘现浇层厚度为60mm;", 100.0, 1000.0),
        ("其余部分空心板厚度为340mm，上翼缘现浇层厚度为60mm、下翼缘现浇层厚度为60mm;", 100.0, 500.0),
    ])
    assert res_hollow["hollow_shaded_mm"] == pytest.approx(290.0)
    assert res_hollow["hollow_default_mm"] == pytest.approx(340.0)

    # 2c. Split same-line text stitching
    res_split = parse_slab_thickness_specs([
        ("注：楼板厚度均为", 1000.0, 500.0),
        ("120mm", 2600.0, 502.0),
    ])
    assert res_split["default_thickness_mm"] == pytest.approx(120.0)

    # 2d. Pipe shaft exclusion (ignored when alone AND does not override real default)
    res_pipe_only = parse_slab_thickness_specs([
        ("9.4.6 管道井（通风井道除外）待设备安装完毕后封板，板厚及配筋见平面（未注明的板厚100mm）", 100.0, 200.0),
    ])
    assert res_pipe_only["default_thickness_mm"] is None

    res_pipe_with_real = parse_slab_thickness_specs([
        ("管道井...未注明的板厚100mm", 100.0, 600.0),
        ("2.本图未注明板均为叠合板，其板厚为130mm,叠合层h=60mm，现浇层h=70", 100.0, 200.0),
    ])
    assert res_pipe_with_real["default_thickness_mm"] == pytest.approx(130.0)

    # 2e. Arch-struct finish diff (m and mm)
    res_diff = parse_slab_thickness_specs([
        ("结构板顶标高较建筑完成面低0.05m", 100.0, 200.0),
    ])
    assert res_diff["arch_struct_finish_diff_mm"] == pytest.approx(50.0)

    res_diff_eq = parse_slab_thickness_specs([
        ("结构标高=建筑标高-0.05", 100.0, 200.0),
    ])
    assert res_diff_eq["arch_struct_finish_diff_mm"] == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# Test 3: Area-Conserving Drop-Slab Cutting + Wall-Closing Room Extraction + IFC Export/Verify
# ---------------------------------------------------------------------------


def _make_rect_elem(eid: str, cat: str, sid: str, x0: float, y0: float, x1: float, y1: float, zb: float, zt: float, hdl: str) -> dict:
    return {
        "element_id": eid,
        "category": cat,
        "ifc_class": "IfcWall" if cat == "wall" else "IfcSlab",
        "storey_id": sid,
        "storey_name": "五层",
        "geometry_type": "vertical_extrusion",
        "profile_mm": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        "z_bottom_mm": zb,
        "z_top_mm": zt,
        "provenance": {"file": "architecture.dxf", "view_id": sid, "handles": [hdl], "source_type": "computed_double_line"},
        "confidence": 0.85,
        "warnings": [],
    }


def test_area_conserving_drop_slab_wall_closing_and_ifc_verify(tmp_path: Path):
    # Main slab 10000 x 8000 (z_top=16450, thk=120)
    main_slab = {
        "element_id": "S-F5-FLOOR",
        "category": "slab",
        "ifc_class": "IfcSlab",
        "predefined_type": "FLOOR",
        "storey_id": "F5",
        "storey_name": "五层",
        "geometry_type": "vertical_extrusion",
        "profile_mm": [[0.0, 0.0], [10000.0, 0.0], [10000.0, 8000.0], [0.0, 8000.0]],
        "thickness_mm": 120.0,
        "z_bottom_mm": 16330.0,
        "z_top_mm": 16450.0,
        "host_id": None,
        "parent_id": None,
        "provenance": {
            "file": "structure.dxf",
            "view_id": "F5",
            "handles": ["SLAB_H1", "SLAB_H2"],
            "source_type": "beam_col_polygonize_slab",
        },
        "confidence": 0.8,
        "warnings": [],
    }

    # Bathroom enclosed by 4 interior walls: x in [2000..5200], y in [2000..4700] (200mm wall thickness),
    # with a 900 mm doorway gap on the south wall (x in [3150..4050])
    walls_f5 = [
        # Perimeter walls of the 10000x8000 floor
        _make_rect_elem("W-P1", "wall", "F5", 0, 0, 10000, 200, 16500, 19800, "WP1"),
        _make_rect_elem("W-P2", "wall", "F5", 9800, 0, 10000, 8000, 16500, 19800, "WP2"),
        _make_rect_elem("W-P3", "wall", "F5", 0, 7800, 10000, 8000, 16500, 19800, "WP3"),
        _make_rect_elem("W-P4", "wall", "F5", 0, 0, 200, 8000, 16500, 19800, "WP4"),
        # Bathroom 4 walls with 900 mm doorway gap on south wall (x=3150..4050)
        _make_rect_elem("W-B-W", "wall", "F5", 2000, 2000, 2200, 4700, 16500, 19800, "WB1"),
        _make_rect_elem("W-B-E", "wall", "F5", 5000, 2000, 5200, 4700, 16500, 19800, "WB2"),
        _make_rect_elem("W-B-N", "wall", "F5", 2000, 4500, 5200, 4700, 16500, 19800, "WB3"),
        _make_rect_elem("W-B-S1", "wall", "F5", 2000, 2000, 3150, 2200, 16500, 19800, "WB4"),
        _make_rect_elem("W-B-S2", "wall", "F5", 4050, 2000, 5200, 2200, 16500, 19800, "WB5"),
    ]
    from shapely.ops import unary_union

    floor_poly = Polygon(main_slab["profile_mm"])
    walls_union = unary_union([Polygon(w["profile_mm"]) for w in walls_f5])
    room_poly = extract_wall_closed_room_polygon(floor_poly, walls_union, Point(3600.0, 3350.0))
    assert room_poly is not None
    # Clear interior bathroom area is (5000-2200) x (4500-2200) = 2800 x 2300 = 6.44e6 mm^2
    assert room_poly.area == pytest.approx(2800.0 * 2300.0, rel=0.05)

    main_pieces, drop_pieces = apply_area_conserving_drop_slabs(
        main_slab,
        [
            {
                "polygon": room_poly,
                "z_top_mm": 16050.0,
                "thickness_mm": 120.0,
                "label": "卫生间",
                "handles": ["ROOM_LBL_H1"],
                "source_type": "decision_wall_closed_drop_slab",
            }
        ],
    )
    assert len(main_pieces) >= 1
    assert len(drop_pieces) == 1

    # Strict area conservation (< 1.0 mm^2)
    def _slab_area(rec: dict) -> float:
        return Polygon(rec["profile_mm"], rec.get("holes_mm") or []).area

    total_after = sum(_slab_area(p) for p in main_pieces) + sum(_slab_area(d) for d in drop_pieces)
    assert abs(total_after - floor_poly.area) < 1.0

    # Zero 2D/3D overlap between main pieces and drop pieces
    for mp in main_pieces:
        mp_g = Polygon(mp["profile_mm"], mp.get("holes_mm") or [])
        for dp in drop_pieces:
            dp_g = Polygon(dp["profile_mm"], dp.get("holes_mm") or [])
            assert mp_g.intersection(dp_g).area < 1.0

    # Check drop elevation & non-empty provenance handles on every returned piece
    dp0 = drop_pieces[0]
    assert dp0["z_top_mm"] == pytest.approx(16050.0)
    assert dp0["z_bottom_mm"] == pytest.approx(15930.0)
    assert dp0["thickness_mm"] == pytest.approx(120.0)
    for rec in main_pieces + drop_pieces:
        assert rec["provenance"]["handles"], f"empty handles on {rec['element_id']}"

    # End-to-end build_approx_slabs_from_walls with decisions_res + room_labels_by_storey
    elev_map = {
        "F5": {
            "storey_name": "五层",
            "z_bottom_mm": 16500.0,
            "z_top_mm": 19800.0,
            "struct_top_z_mm": 16450.0,
            "struct_level_fallback": False,
        }
    }
    decisions_res = {
        "choices": [
            {
                "id": "SYN:1",
                "object": "五层卫生间",
                "option": {"method": "结构图降板", "struct_top_z_mm": 16050.0, "thickness_mm": 120.0},
            }
        ]
    }
    held: list[dict] = []
    slabs_e2e = build_approx_slabs_from_walls(
        {"F5": walls_f5},
        elev_map,
        slab_thickness_mm=120.0,
        decisions_res=decisions_res,
        room_labels_by_storey={"F5": [{"name": "卫生间", "xy_mm": (3600.0, 3350.0), "handle": "LBL_WC1"}]},
        allow_auto_pad_footing=False,
        held_out=held,
    )
    e2e_drops = [s for s in slabs_e2e if abs(float(s["z_top_mm"]) - 16050.0) < 1.0]
    assert len(e2e_drops) == 1
    assert not any(h.get("reason_code") == "drop_slab_contour_pending_verification" for h in held)

    # Export to IFC4 and independently verify watertight geometry with 0 failures
    storeys = [{"storey_id": "F5", "storey_name": "五层", "elevation_mm": 16500.0}]
    all_out = main_pieces + drop_pieces
    normalize_provenance_for_p08(all_out)
    audit = audit_batch_with_p08(all_out, storeys)
    assert audit["missing_handle_count"] == 0
    assert audit["rejected_count"] == 0

    ifc_path = tmp_path / "drop_slab_verify.ifc"
    export_elements_to_ifc(all_out, storeys, ifc_path, project_name="TestDropSlab")
    rep = verify_ifc_independent(ifc_path, expected_count=len(all_out))
    assert rep["failed_element_count"] == 0, f"IFC verification failed: {rep}"
    assert rep["valid_element_count"] == len(all_out)
    assert rep["total_watertight_volume_m3"] > 0.0


def test_hollow_core_shaded_hatch_and_s_hole_cutout():
    """Hollow-core slab view with shaded HATCH (290 mm) vs default (340 mm) and an S-HOLE cutout."""
    doc_s = ezdxf.new("R2010")
    msp = doc_s.modelspace()
    # Shaded hatch region [0..4000, 0..4000] on layer '板厚' (290 mm)
    hatch = msp.add_hatch(dxfattribs={"layer": "板厚"})
    hatch.set_pattern_fill("GRASS", scale=1.0)
    hatch.paths.add_polyline_path([(0, 0), (4000, 0), (4000, 4000), (0, 4000)], is_closed=True)
    # S-HOLE cutout [6000..7500, 2000..3500]
    msp.add_lwpolyline(
        [(6000, 2000), (7500, 2000), (7500, 3500), (6000, 3500)],
        close=True,
        dxfattribs={"layer": "S-HOLE"},
    )

    walls = {
        "F2": [
            _make_rect_elem("W1", "wall", "F2", 0, 0, 10000, 200, 3600, 7200, "W1H"),
            _make_rect_elem("W2", "wall", "F2", 9800, 0, 10000, 8000, 3600, 7200, "W2H"),
            _make_rect_elem("W3", "wall", "F2", 0, 7800, 10000, 8000, 3600, 7200, "W3H"),
            _make_rect_elem("W4", "wall", "F2", 0, 0, 200, 8000, 3600, 7200, "W4H"),
        ]
    }
    elev_map = {
        "F2": {
            "storey_name": "二层",
            "z_bottom_mm": 3600.0,
            "z_top_mm": 7200.0,
            "struct_top_z_mm": 3550.0,
            "struct_level_fallback": False,
        }
    }
    struct_info = {
        "hollow_default_thickness_mm": 340.0,
        "hollow_shaded_thickness_mm": 290.0,
        "slab_plans": [
            {
                "view_id": "ST-HC",
                "titles": ["二层空心板结构施工图"],
                "target_storey_ids": ["F2"],
                "bbox_mm": [-2000.0, -2000.0, 12000.0, 10000.0],
                "frame": {"transform_2d": _IDENT},
                "slab_thickness_specs": {
                    "default_thickness_mm": None,
                    "hollow_default_mm": 340.0,
                    "hollow_shaded_mm": 290.0,
                    "arch_struct_finish_diff_mm": None,
                    "evidence": [],
                },
            }
        ],
    }

    slabs = build_approx_slabs_from_walls(
        walls,
        elev_map,
        slab_thickness_mm=120.0,
        struct_info=struct_info,
        doc_struct=doc_s,
        allow_auto_pad_footing=False,
    )
    thks = sorted(round(float(s["thickness_mm"]), 1) for s in slabs)
    assert 290.0 in thks and 340.0 in thks, f"expected 290 & 340 mm slabs, got {thks}"
    # Verify S-HOLE cutout reduced total area by ~1500x1500 = 2.25e6 mm^2
    total_area = sum(Polygon(s["profile_mm"], s.get("holes_mm") or []).area for s in slabs)
    assert total_area == pytest.approx(10000.0 * 8000.0 - 1500.0 * 1500.0, abs=5000.0)


# ---------------------------------------------------------------------------
# Test 4: Four-Channel Footings (LINE polygonize + INSERT block + MIF '承台' + Schedule Table)
# ---------------------------------------------------------------------------


def test_four_channel_footings_line_polygonize_insert_mif_and_schedule():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    mif_ct = r"\M+5B3D0\M+5CCA8"  # '承台'

    # Channel 3: 1 footing drawn as 4 loose LINEs on MIF layer '承台' (1500 x 1500)
    pts_line_ft = [(1000.0, 1000.0), (2500.0, 1000.0), (2500.0, 2500.0), (1000.0, 2500.0)]
    for i in range(4):
        msp.add_line(pts_line_ft[i], pts_line_ft[(i + 1) % 4], dxfattribs={"layer": mif_ct})
    msp.add_text("CT1", height=250.0, dxfattribs={"layer": "TEXT", "insert": (1750.0, 1750.0)})

    # Channel 2: 1 footing as an INSERT block 'CT1' (1200 x 1200 centered at 6000, 1750)
    blk = doc.blocks.new(name="CT1")
    blk.add_lwpolyline(
        [(-600.0, -600.0), (600.0, -600.0), (600.0, 600.0), (-600.0, 600.0)],
        close=True,
        dxfattribs={"layer": "0"},
    )
    msp.add_blockref("CT1", (6000.0, 1750.0), dxfattribs={"layer": mif_ct})

    # Channel 4: Foundation Schedule row CT1 -> 1200x1200 h=800
    msp.add_text("承台表", height=350.0, dxfattribs={"layer": "TEXT", "insert": (10000.0, 5000.0)})
    msp.add_text("CT1", height=250.0, dxfattribs={"layer": "TEXT", "insert": (10000.0, 4200.0)})
    msp.add_text("1200x1200", height=250.0, dxfattribs={"layer": "TEXT", "insert": (11500.0, 4200.0)})
    msp.add_text("h=800", height=250.0, dxfattribs={"layer": "TEXT", "insert": (13200.0, 4200.0)})

    struct_info = {
        "foundation_plans": [
            {
                "view_id": "ST-F1",
                "titles": ["基础平面布置图"],
                "bbox_mm": [0.0, 0.0, 9000.0, 6000.0],
                "frame": {"transform_2d": _IDENT},
            }
        ],
    }

    fts = _extract_footings_from_struct(doc, struct_info, "F1", "首层", 0.0, 120.0)
    assert len(fts) == 2, f"expected 2 footings (LINE polygonize + INSERT block), got {len(fts)}: {fts}"
    for ft in fts:
        assert ft["ifc_class"] == "IfcFooting"
        assert ft["provenance"]["handles"], f"missing handles on footing {ft}"
        thk = round(float(ft["z_top_mm"]) - float(ft["z_bottom_mm"]), 1)
        assert thk == pytest.approx(800.0), f"expected schedule thickness 800 mm, got {thk}"

    areas = sorted(round(Polygon(ft["profile_mm"]).area) for ft in fts)
    assert areas[0] == pytest.approx(1200.0 * 1200.0, rel=0.01)
    assert areas[1] == pytest.approx(1500.0 * 1500.0, rel=0.01)


# ---------------------------------------------------------------------------
# Test 5: Multi-Plan Shared Structural Frame Splitting
# ---------------------------------------------------------------------------


def test_multi_plan_shared_structural_frame_splitting():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # Single outer sheet frame containing TWO side-by-side floor plans:
    # Left plan (x=5000..15000): 一层梁平法施工图
    # Right plan (x=30000..40000): 五层梁平法施工图
    msp.add_lwpolyline(
        [(0.0, 0.0), (50000.0, 0.0), (50000.0, 26000.0), (0.0, 26000.0)],
        close=True,
        dxfattribs={"layer": "TK"},
    )
    for ox, title in [(5000.0, "一层梁平法施工图"), (30000.0, "五层梁平法施工图")]:
        msp.add_text(title, height=600.0, dxfattribs={"layer": "TEXT", "insert": (ox + 3000.0, 2000.0)})
        for x, lbl in ((ox, "1"), (ox + 5000.0, "2"), (ox + 10000.0, "3")):
            msp.add_line((x, 6000.0), (x, 22000.0), dxfattribs={"layer": "AXIS"})
            msp.add_circle((x, 5000.0), radius=400.0, dxfattribs={"layer": "AXIS"})
            msp.add_text(lbl, height=350.0, dxfattribs={"layer": "AXIS_TEXT", "insert": (x - 50.0, 4950.0)})
        for y, lbl in ((8000.0, "A"), (14000.0, "B"), (20000.0, "C")):
            msp.add_line((ox - 1000.0, y), (ox + 11000.0, y), dxfattribs={"layer": "AXIS"})
            msp.add_circle((ox - 1800.0, y), radius=400.0, dxfattribs={"layer": "AXIS"})
            msp.add_text(lbl, height=350.0, dxfattribs={"layer": "AXIS_TEXT", "insert": (ox - 1850.0, y - 50.0)})
        # Beam double-lines + labels
        for y in (8000.0, 14000.0, 20000.0):
            msp.add_line((ox, y - 150.0), (ox + 10000.0, y - 150.0), dxfattribs={"layer": "S_BEAM"})
            msp.add_line((ox, y + 150.0), (ox + 10000.0, y + 150.0), dxfattribs={"layer": "S_BEAM"})
        for x in (ox, ox + 5000.0, ox + 10000.0):
            msp.add_line((x - 150.0, 8000.0), (x - 150.0, 20000.0), dxfattribs={"layer": "S_BEAM"})
            msp.add_line((x + 150.0, 8000.0), (x + 150.0, 20000.0), dxfattribs={"layer": "S_BEAM"})
        msp.add_text("KL1(2) 300x600", height=250.0, dxfattribs={"layer": "S_BEAM_TEXT", "insert": (ox + 2500.0, 8400.0)})
        msp.add_text("KL2(2) 300x600", height=250.0, dxfattribs={"layer": "S_BEAM_TEXT", "insert": (ox + 2500.0, 14400.0)})

    spec = {
        "origin_axes": ["1", "A"],
        "pos_x_axes": ["1", "2"],
        "pos_y_axes": ["A", "B"],
        "axis_spacings_mm": [
            {"from_axis": "1", "to_axis": "2", "distance_mm": 5000.0},
            {"from_axis": "A", "to_axis": "B", "distance_mm": 6000.0},
        ],
    }
    f1_frame = {
        "global_x_axes_mm": {"1": 0.0, "2": 5000.0, "3": 10000.0},
        "global_y_axes_mm": {"A": 0.0, "B": 6000.0, "C": 12000.0},
        "origin_dxf_mm": [5000.0, 8000.0],
        "transform_2d": [[1.0, 0.0, -5000.0], [0.0, 1.0, -8000.0], [0.0, 0.0, 1.0]],
    }
    storeys = [
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
        {"storey_id": "F5", "storey_name": "五层", "elevation_mm": 14400.0},
    ]

    info = detect_and_align_struct_views(doc, f1_frame, storeys, spec)
    assert len(info["held_views"]) == 0, f"mixed frame should have been split, held={info['held_views']}"
    assert len(info["beam_plans"]) == 2
    covered = {sid for p in info["beam_plans"] for sid in p["target_storey_ids"]}
    assert covered == {"F1", "F5"}


# ---------------------------------------------------------------------------
# Fix Round 1 Regression Tests (Critical #1 + Important #2-#6)
# ---------------------------------------------------------------------------


def test_fix_r1_1_hollow_shaded_and_decision_drop_straddling_unique_ids_p08(tmp_path: Path):
    """Critical #1: Hollow-core shaded bay + decision drop slab straddling boundary -> unique IDs, P08=0, area conserved."""
    doc_s = ezdxf.new("R2010")
    msp = doc_s.modelspace()
    # Shaded hollow-core bay covers LEFT half x in [0..3600], y in [0..8000] (290 mm)
    # Bathroom interior is x in [2200..5000], y in [2200..4500] -> STRADDLES x=3600 shaded/unshaded seam!
    hatch = msp.add_hatch(dxfattribs={"layer": "板厚"})
    hatch.set_pattern_fill("GRASS", scale=1.0)
    hatch.paths.add_polyline_path([(0, 0), (3600, 0), (3600, 8000), (0, 8000)], is_closed=True)

    walls_f5 = [
        _make_rect_elem("W-P1", "wall", "F5", 0, 0, 10000, 200, 16500, 19800, "WP1"),
        _make_rect_elem("W-P2", "wall", "F5", 9800, 0, 10000, 8000, 16500, 19800, "WP2"),
        _make_rect_elem("W-P3", "wall", "F5", 0, 7800, 10000, 8000, 16500, 19800, "WP3"),
        _make_rect_elem("W-P4", "wall", "F5", 0, 0, 200, 8000, 16500, 19800, "WP4"),
        _make_rect_elem("W-B-W", "wall", "F5", 2000, 2000, 2200, 4700, 16500, 19800, "WB1"),
        _make_rect_elem("W-B-E", "wall", "F5", 5000, 2000, 5200, 4700, 16500, 19800, "WB2"),
        _make_rect_elem("W-B-N", "wall", "F5", 2000, 4500, 5200, 4700, 16500, 19800, "WB3"),
        _make_rect_elem("W-B-S1", "wall", "F5", 2000, 2000, 3150, 2200, 16500, 19800, "WB4"),
        _make_rect_elem("W-B-S2", "wall", "F5", 4050, 2000, 5200, 2200, 16500, 19800, "WB5"),
    ]
    elev_map = {
        "F5": {
            "storey_name": "五层",
            "z_bottom_mm": 16500.0,
            "z_top_mm": 19800.0,
            "struct_top_z_mm": 16450.0,
            "struct_level_fallback": False,
        }
    }
    struct_info = {
        "hollow_default_thickness_mm": 340.0,
        "hollow_shaded_thickness_mm": 290.0,
        "slab_plans": [
            {
                "view_id": "ST-HC5",
                "titles": ["五层空心板结构施工图"],
                "target_storey_ids": ["F5"],
                "bbox_mm": [-2000.0, -2000.0, 12000.0, 10000.0],
                "frame": {"transform_2d": _IDENT},
                "slab_thickness_specs": {
                    "default_thickness_mm": None,
                    "hollow_default_mm": 340.0,
                    "hollow_shaded_mm": 290.0,
                    "arch_struct_finish_diff_mm": None,
                    "evidence": [],
                },
            }
        ],
    }
    decisions_res = {
        "choices": [
            {
                "id": "SYN:DROP",
                "object": "五层卫生间",
                "option": {"method": "结构图降板", "struct_top_z_mm": 16050.0, "thickness_mm": 120.0},
            }
        ]
    }
    held: list[dict] = []
    slabs = build_approx_slabs_from_walls(
        {"F5": walls_f5},
        elev_map,
        slab_thickness_mm=120.0,
        struct_info=struct_info,
        doc_struct=doc_s,
        decisions_res=decisions_res,
        room_labels_by_storey={"F5": [{"name": "卫生间", "xy_mm": (3500.0, 3350.0), "handle": "WC_H1"}]},
        allow_auto_pad_footing=False,
        held_out=held,
    )
    assert not any(h.get("reason_code") == "drop_slab_contour_pending_verification" for h in held)

    # Global uniqueness of element_id
    eids = [s["element_id"] for s in slabs]
    assert len(eids) == len(set(eids)), f"duplicate element_ids: {eids}"
    assert any("HOLLOW-SHADED" in eid for eid in eids)
    assert any("-DROP-" in eid for eid in eids)

    # Full bathroom interior (2800 x 2300 = 6.44e6 mm^2) cut across BOTH shaded and unshaded pieces
    drop_slabs = [s for s in slabs if abs(float(s["z_top_mm"]) - 16050.0) < 1.0]
    drop_area = sum(Polygon(s["profile_mm"], s.get("holes_mm") or []).area for s in drop_slabs)
    assert drop_area == pytest.approx(2800.0 * 2300.0, abs=10.0)

    # Exact total area conservation across all slabs (main 340 + shaded 290 + drop 120 == 10000x8000)
    total_area = sum(Polygon(s["profile_mm"], s.get("holes_mm") or []).area for s in slabs)
    assert abs(total_area - 10000.0 * 8000.0) < 1.0

    # P08 audit & IFC independent verification pass with 0 failures
    storeys = [{"storey_id": "F5", "storey_name": "五层", "elevation_mm": 16500.0}]
    normalize_provenance_for_p08(slabs)
    audit = audit_batch_with_p08(slabs, storeys)
    assert audit["rejected_count"] == 0, f"P08 rejected coexisting shaded+drop slabs: {audit}"

    ifc_path = tmp_path / "coexist_shaded_drop.ifc"
    export_elements_to_ifc(slabs, storeys, ifc_path, project_name="TestCoexist")
    rep = verify_ifc_independent(ifc_path, expected_count=len(slabs))
    assert rep["failed_element_count"] == 0


def test_fix_r1_2_exact_profile_p08_ring_and_hole_strictness():
    """Important #2: Rounded vertex dedup, contains_properly, and pairwise hole disjointness for P08."""
    # Near-duplicate vertices that collapse under round(..., 3) -> deduplicated cleanly and passes P08
    near_dup_poly = Polygon([
        (0.0, 0.0), (0.0001, 0.0), (5000.0, 0.0), (5000.0, 4000.0), (0.0, 4000.0)
    ])
    res_ok = _poly_to_exact_profile_and_holes(near_dup_poly)
    assert res_ok is not None
    outer_c, holes_c = res_ok
    assert len(outer_c) == 4 and holes_c == []

    # Hole touching outer boundary at a single corner -> violates contains_properly -> rejected (None)
    touch_outer = Polygon(
        [(0.0, 0.0), (5000.0, 0.0), (5000.0, 4000.0), (0.0, 4000.0)],
        holes=[[(0.0, 1000.0), (1000.0, 1000.0), (1000.0, 2000.0), (0.0, 2000.0)]],
    )
    assert _poly_to_exact_profile_and_holes(touch_outer) is None

    # Two interior holes sharing a corner vertex (2000, 2000) -> violates pairwise disjointness -> rejected (None)
    touch_holes = Polygon(
        [(0.0, 0.0), (6000.0, 0.0), (6000.0, 6000.0), (0.0, 6000.0)],
        holes=[
            [(1000.0, 1000.0), (2000.0, 1000.0), (2000.0, 2000.0), (1000.0, 2000.0)],
            [(2000.0, 2000.0), (3000.0, 2000.0), (3000.0, 3000.0), (2000.0, 3000.0)],
        ],
    )
    assert _poly_to_exact_profile_and_holes(touch_holes) is None

    # Strictly disjoint interior holes -> accepted and passes P08 audit with 0 rejections
    valid_two_holes = Polygon(
        [(0.0, 0.0), (6000.0, 0.0), (6000.0, 6000.0), (0.0, 6000.0)],
        holes=[
            [(1000.0, 1000.0), (2000.0, 1000.0), (2000.0, 2000.0), (1000.0, 2000.0)],
            [(3000.0, 3000.0), (4000.0, 3000.0), (4000.0, 4000.0), (3000.0, 4000.0)],
        ],
    )
    res_2h = _poly_to_exact_profile_and_holes(valid_two_holes)
    assert res_2h is not None
    rec = {
        "element_id": "S-F2-TEST",
        "category": "slab",
        "ifc_class": "IfcSlab",
        "predefined_type": "FLOOR",
        "storey_id": "F2",
        "storey_name": "二层",
        "geometry_type": "vertical_extrusion",
        "profile_mm": res_2h[0],
        "holes_mm": res_2h[1],
        "z_bottom_mm": 3480.0,
        "z_top_mm": 3600.0,
        "provenance": {"file": "structure.dxf", "view_id": "F2", "handles": ["H1"], "source_type": "beam_col_polygonize_slab"},
        "confidence": 0.85,
        "warnings": [],
    }
    normalize_provenance_for_p08([rec])
    audit = audit_batch_with_p08([rec], [{"storey_id": "F2", "storey_name": "二层", "elevation_mm": 3600.0}])
    assert audit["rejected_count"] == 0


def test_fix_r1_3_f1_bare_negative_elevation_not_double_dropped():
    """Important #3: F1 base_z_top_mm=-50.0 with bare '-0.050' text is NOT double-dropped to -100.0."""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_lwpolyline([(1000, 1000), (3000, 1000), (3000, 3000), (1000, 3000)], close=True, dxfattribs={"layer": "S_SLAB"})
    msp.add_text("-0.050", height=250, dxfattribs={"layer": "TEXT", "insert": (2000, 2000)})

    plan = {"view_id": "ST-F1", "bbox_mm": [0, 0, 5000, 5000], "frame": {"transform_2d": _IDENT}}
    # On F1 (base_z_top_mm = -50.0): bare '-0.050' is absolute elevation, NOT a relative drop!
    zones_f1 = _extract_explicit_struct_drop_zones(doc, plan, base_z_top_mm=-50.0, slab_thk_mm=120.0)
    assert zones_f1 == []

    # On F2 (base_z_top_mm = 3550.0): bare '-0.050' IS a valid relative drop -> 3500.0
    zones_f2 = _extract_explicit_struct_drop_zones(doc, plan, base_z_top_mm=3550.0, slab_thk_mm=120.0)
    assert len(zones_f2) == 1 and zones_f2[0]["z_top_mm"] == pytest.approx(3500.0)

    # On F1 with explicit 'H-0.050': IS a valid relative drop -> -100.0
    doc2 = ezdxf.new("R2010")
    msp2 = doc2.modelspace()
    msp2.add_lwpolyline([(1000, 1000), (3000, 1000), (3000, 3000), (1000, 3000)], close=True, dxfattribs={"layer": "S_SLAB"})
    msp2.add_text("H-0.050", height=250, dxfattribs={"layer": "TEXT", "insert": (2000, 2000)})
    zones_f1_rel = _extract_explicit_struct_drop_zones(doc2, plan, base_z_top_mm=-50.0, slab_thk_mm=120.0)
    assert len(zones_f1_rel) == 1 and zones_f1_rel[0]["z_top_mm"] == pytest.approx(-100.0)


def test_fix_r1_4_foundation_schedule_tight_rows_and_spaced_dim_no_misparsing():
    """Important #4: Rows 300 mm apart + 'CT1 1200 x 1200' + far-away noise do not fuse or overwrite thickness."""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_text("承台表", height=300.0, dxfattribs={"layer": "TEXT", "insert": (10000.0, 4800.0)})
    # Row 1 (y=4200): CT1 1200 x 1200 h=800
    msp.add_text("CT1", height=220.0, dxfattribs={"layer": "TEXT", "insert": (10000.0, 4200.0)})
    msp.add_text("1200 x 1200", height=220.0, dxfattribs={"layer": "TEXT", "insert": (11500.0, 4200.0)})
    msp.add_text("h=800", height=220.0, dxfattribs={"layer": "TEXT", "insert": (13200.0, 4200.0)})
    # Row 2 (y=3900, only 300 mm below Row 1!): CT2 1500x1500 h=950
    msp.add_text("CT2", height=220.0, dxfattribs={"layer": "TEXT", "insert": (10000.0, 3900.0)})
    msp.add_text("1500x1500", height=220.0, dxfattribs={"layer": "TEXT", "insert": (11500.0, 3900.0)})
    msp.add_text("h=950", height=220.0, dxfattribs={"layer": "TEXT", "insert": (13200.0, 3900.0)})
    # Plan label with space before 'x' (must NOT be misparsed as thickness=1200!)
    msp.add_text("CT1 1200 x 1200", height=220.0, dxfattribs={"layer": "TEXT", "insert": (2000.0, 2000.0)})
    # Distant noise 10m to the right on same Y=4200 (must NOT overwrite CT1 h=800!)
    msp.add_text("h=500", height=220.0, dxfattribs={"layer": "TEXT", "insert": (24000.0, 4200.0)})

    sched, _ = _parse_foundation_schedule(doc)
    assert "CT1" in sched and "CT2" in sched
    assert sched["CT1"]["thickness_mm"] == pytest.approx(800.0)
    assert sched["CT1"]["width_mm"] == pytest.approx(1200.0)
    assert sched["CT2"]["thickness_mm"] == pytest.approx(950.0)
    assert sched["CT2"]["width_mm"] == pytest.approx(1500.0)


def test_fix_r1_5_post_p07_partial_recovery_records_failed_sibling_in_held():
    """Important #5: Post-P07 shared-frame partial recovery logs the failed sibling sub-view to held_views."""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    msp.add_lwpolyline(
        [(0.0, 0.0), (50000.0, 0.0), (50000.0, 40000.0), (0.0, 40000.0)],
        close=True,
        dxfattribs={"layer": "TK"},
    )
    # Left plan (x=4000..9000): valid 2x2 grid (1-2=5000, A-B=6000) -> passes spec_direct after split,
    # while total matched axes = 4 (< 5) so whole-frame grid_shift does not short-circuit post-P07 recovery.
    ox = 4000.0
    msp.add_text("一层梁平法施工图", height=600.0, dxfattribs={"layer": "TEXT", "insert": (ox + 2000.0, 2000.0)})
    for x, lbl in ((ox, "1"), (ox + 5000.0, "2")):
        msp.add_line((x, 6000.0), (x, 18000.0), dxfattribs={"layer": "AXIS"})
        msp.add_circle((x, 5000.0), radius=400.0, dxfattribs={"layer": "AXIS"})
        msp.add_text(lbl, height=350.0, dxfattribs={"layer": "AXIS_TEXT", "insert": (x - 50.0, 4950.0)})
    for y, lbl in ((8000.0, "A"), (14000.0, "B")):
        msp.add_line((ox - 1000.0, y), (ox + 6000.0, y), dxfattribs={"layer": "AXIS"})
        msp.add_circle((ox - 1800.0, y), radius=400.0, dxfattribs={"layer": "AXIS"})
        msp.add_text(lbl, height=350.0, dxfattribs={"layer": "AXIS_TEXT", "insert": (ox - 1850.0, y - 50.0)})
    for y in (8000.0, 14000.0):
        msp.add_line((ox, y - 150.0), (ox + 5000.0, y - 150.0), dxfattribs={"layer": "S_BEAM"})
        msp.add_line((ox, y + 150.0), (ox + 5000.0, y + 150.0), dxfattribs={"layer": "S_BEAM"})
    msp.add_text("KL1(1) 300x600", height=250.0, dxfattribs={"layer": "S_BEAM_TEXT", "insert": (ox + 2000.0, 8400.0)})
    msp.add_text("KL2(1) 300x600", height=250.0, dxfattribs={"layer": "S_BEAM_TEXT", "insert": (ox + 2000.0, 14400.0)})

    # Right plan (x=30000..42000): 2 bubbles per axis so whole-frame alignment picks it and FAILS P07
    # (axis 3 is +12000 instead of +10000, axis C is +14000 instead of +12000 -> 2000mm holdout error).
    # Small title height (< 0.6 * 600) bypasses proactive _join_baseline_titles so post-P07 recovery executes!
    ox2 = 30000.0
    msp.add_text("五层梁平法施工图", height=300.0, dxfattribs={"layer": "TEXT", "insert": (ox2 + 3000.0, 2000.0)})
    for x, lbl in ((ox2, "1"), (ox2 + 5000.0, "2"), (ox2 + 12000.0, "3")):
        msp.add_line((x, 6000.0), (x, 26000.0), dxfattribs={"layer": "AXIS"})
        for by in (5000.0, 27000.0):
            msp.add_circle((x, by), radius=400.0, dxfattribs={"layer": "AXIS"})
            msp.add_text(lbl, height=350.0, dxfattribs={"layer": "AXIS_TEXT", "insert": (x - 50.0, by - 50.0)})
    for y, lbl in ((10000.0, "A"), (16000.0, "B"), (24000.0, "C")):
        msp.add_line((ox2 - 1000.0, y), (ox2 + 13000.0, y), dxfattribs={"layer": "AXIS"})
        for bx in (ox2 - 1800.0, ox2 + 13800.0):
            msp.add_circle((bx, y), radius=400.0, dxfattribs={"layer": "AXIS"})
            msp.add_text(lbl, height=350.0, dxfattribs={"layer": "AXIS_TEXT", "insert": (bx - 50.0, y - 50.0)})
    for y in (10000.0, 16000.0, 24000.0):
        msp.add_line((ox2, y - 150.0), (ox2 + 12000.0, y - 150.0), dxfattribs={"layer": "S_BEAM"})
        msp.add_line((ox2, y + 150.0), (ox2 + 12000.0, y + 150.0), dxfattribs={"layer": "S_BEAM"})
    msp.add_text("KL3(2) 300x600", height=250.0, dxfattribs={"layer": "S_BEAM_TEXT", "insert": (ox2 + 3500.0, 10400.0)})
    msp.add_text("KL4(2) 300x600", height=250.0, dxfattribs={"layer": "S_BEAM_TEXT", "insert": (ox2 + 3500.0, 16400.0)})

    spec = {
        "origin_axes": ["1", "A"],
        "pos_x_axes": ["1", "2"],
        "pos_y_axes": ["A", "B"],
        "axis_spacings_mm": [
            {"from_axis": "1", "to_axis": "2", "distance_mm": 5000.0},
            {"from_axis": "A", "to_axis": "B", "distance_mm": 6000.0},
        ],
    }
    f1_frame = {
        "global_x_axes_mm": {"1": 0.0, "2": 5000.0, "3": 10000.0},
        "global_y_axes_mm": {"A": 0.0, "B": 6000.0, "C": 12000.0},
        "origin_dxf_mm": [4000.0, 8000.0],
        "transform_2d": [[1.0, 0.0, -4000.0], [0.0, 1.0, -8000.0], [0.0, 0.0, 1.0]],
    }
    storeys = [
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
        {"storey_id": "F5", "storey_name": "五层", "elevation_mm": 14400.0},
    ]

    info = detect_and_align_struct_views(doc, f1_frame, storeys, spec)
    assert len(info["beam_plans"]) == 1
    assert info["beam_plans"][0]["target_storey_ids"] == ["F1"]
    assert info["beam_plans"][0]["view_id"].startswith("ST-01-")
    assert len(info["held_views"]) == 1, f"failed sibling sub-view must be recorded in held_views, got {info['held_views']}"
    assert info["held_views"][0]["reason_code"] == "alignment_gate_failed"
    assert info["held_views"][0]["evidence_summary"].get("parent_view_id") == "ST-01"
    assert "五层梁平法施工图" in " ".join(info["held_views"][0]["evidence_summary"]["titles"])


def test_fix_r1_6_comma_clause_finish_diff_and_isolated_block_stitching():
    """Important #6: Comma clause keeps default thickness + finish diff; block texts stitch in block-local coords."""
    # 6a. Same clause has BOTH default thickness AND finish diff
    res = parse_slab_thickness_specs([
        ("未注明楼板厚度均为120mm，建筑面层厚50mm", 100.0, 200.0),
    ])
    assert res["default_thickness_mm"] == pytest.approx(120.0)
    assert res["arch_struct_finish_diff_mm"] == pytest.approx(50.0)

    # 6b. Split same-line text inside a referenced block stitches cleanly without colliding with modelspace (0, 0)
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # Unrelated pipe-shaft text sitting at modelspace (0, 0) — would poison block text if coords were mixed!
    msp.add_text("管道井", height=250.0, dxfattribs={"layer": "TEXT", "insert": (-500.0, 0.0)})

    note_blk = doc.blocks.new(name="NOTE_BLK")
    note_blk.add_text("注：楼板厚度均为", height=250.0, dxfattribs={"layer": "TEXT", "insert": (0.0, 0.0)})
    note_blk.add_text("130mm", height=250.0, dxfattribs={"layer": "TEXT", "insert": (1800.0, 0.0)})
    msp.add_blockref("NOTE_BLK", (50000.0, 50000.0), dxfattribs={"layer": "0"})

    collected = _collect_doc_slab_spec_texts(doc)
    res_blk = parse_slab_thickness_specs(collected)
    assert res_blk["default_thickness_mm"] == pytest.approx(130.0)
