# -*- coding: utf-8 -*-
"""Task 6 TDD tests: orthogonal L/T/+ dark columns, shear wall BFR fusion, P15 wall merging, and cross-discipline audit."""

from __future__ import annotations

from pathlib import Path

import ezdxf
from shapely.geometry import Polygon

from cad2bim.adapters.codex_bridge import (
    audit_batch_with_p08,
    merge_collinear_wall_runs_via_codex,
    normalize_provenance_for_p08,
)
from cad2bim.elements.column_detector import (
    _is_column_layer,
    _valid_col_poly,
    parse_column_schedule_table,
)
from cad2bim.elements.wall_detector import (
    detect_shear_walls_from_struct,
    fuse_arch_and_struct_walls,
)
from cad2bim.ifc_engine.builder import export_elements_to_ifc
from cad2bim.ifc_engine.verifier import verify_ifc_independent
from cad2bim.pipeline.cross_discipline_audit import audit_arch_struct_alignment

_IDENT = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


# ---------------------------------------------------------------------------
# Test 1: Orthogonal L/T/+ dark column unlock, corridor strip rejection,
#         MIF layer decoding, and Column Schedule Table parsing
# ---------------------------------------------------------------------------
def test_orthogonal_dark_columns_mif_layers_and_schedule_table():
    # 1a. 600x600 limb-200 L-column (rect = 200000/360000 = 0.556) -> accepted with 6-vertex L profile
    l_poly = Polygon([(0, 0), (600, 0), (600, 200), (200, 200), (200, 600), (0, 600)])
    vp_l = _valid_col_poly(l_poly)
    assert vp_l is not None
    assert len(list(vp_l.exterior.coords)[:-1]) == 6
    assert abs(vp_l.area - 200_000.0) < 1.0

    # 1b. T-column (8 vertices): 800x200 flange + 200x400 web (rect = 240000/480000 = 0.50)
    t_poly = Polygon([
        (0, 400), (300, 400), (300, 0), (500, 0),
        (500, 400), (800, 400), (800, 600), (0, 600),
    ])
    vp_t = _valid_col_poly(t_poly)
    assert vp_t is not None
    assert len(list(vp_t.exterior.coords)[:-1]) == 8
    assert abs(vp_t.area - 240_000.0) < 1.0

    # 1c. +-column (12 vertices): 800x800 cross with 200 mm limbs
    plus_poly = Polygon([
        (300, 0), (500, 0), (500, 300), (800, 300),
        (800, 500), (500, 500), (500, 800), (300, 800),
        (300, 500), (0, 500), (0, 300), (300, 300),
    ])
    vp_plus = _valid_col_poly(plus_poly)
    assert vp_plus is not None
    assert len(list(vp_plus.exterior.coords)[:-1]) == 12
    assert abs(vp_plus.area - 280_000.0) < 1.0

    # 1d. Slender corridor wall strip (5000x200) -> rejected
    corridor_strip = Polygon([(0, 0), (5000, 0), (5000, 200), (0, 200)])
    assert _valid_col_poly(corridor_strip) is None

    # 1e. Long L-shaped corridor wall (4000x3500 limb 200) -> rejected
    long_l_wall = Polygon([(0, 0), (4000, 0), (4000, 200), (200, 200), (200, 3500), (0, 3500)])
    assert _valid_col_poly(long_l_wall) is None

    # 1f. Existing rectangular column still accepted (zero regression)
    rect_col = Polygon([(0, 0), (500, 0), (500, 500), (0, 500)])
    assert _valid_col_poly(rect_col) is not None

    # 1g. MIF-encoded column layer names decoded automatically
    # \M+5D6F9 = '柱', S-\M+5CCEE\M+5B3E4-\M+5D6F9\M+5C7BD = 'S-填充-柱墙'
    assert _is_column_layer(r"\M+5D6F9", allow_hatch_layer=False) is True
    assert _is_column_layer(r"S-\M+5CCEE\M+5B3E4-\M+5D6F9\M+5C7BD", allow_hatch_layer=True) is True

    # 1h. parse_column_schedule_table on synthetic DXF 柱表 (both direct modelspace & nested block)
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_text("柱表", height=350.0, dxfattribs={"insert": (1000.0, 5000.0)})
    msp.add_text("柱号", height=250.0, dxfattribs={"insert": (0.0, 4200.0)})
    msp.add_text("截面(bxh)", height=250.0, dxfattribs={"insert": (2000.0, 4200.0)})
    msp.add_text("KZ1", height=250.0, dxfattribs={"insert": (0.0, 3500.0)})
    msp.add_text("500x500", height=250.0, dxfattribs={"insert": (2000.0, 3500.0)})
    msp.add_text("YBZ1", height=250.0, dxfattribs={"insert": (0.0, 2800.0)})
    msp.add_text("200×600", height=250.0, dxfattribs={"insert": (2000.0, 2800.0)})

    # Also put another schedule inside a nested block (verify block recursion + cycle safety)
    blk = doc.blocks.new(name="COL_SCHED_BLK")
    blk.add_text("剪力墙边缘构件表", height=350.0, dxfattribs={"insert": (0.0, 1000.0)})
    blk.add_text("GBZ2", height=250.0, dxfattribs={"insert": (0.0, 300.0)})
    blk.add_text("300x700", height=250.0, dxfattribs={"insert": (2000.0, 300.0)})
    msp.add_blockref("COL_SCHED_BLK", (10000.0, 0.0))

    sched = parse_column_schedule_table(doc)
    assert sched["KZ1"] == (500.0, 500.0)
    assert sched["YBZ1"] == (200.0, 600.0)
    assert sched["GBZ2"] == (300.0, 700.0)


# ---------------------------------------------------------------------------
# Test 2: Structural Shear Wall S-WALL Extraction & BFR Fusion
# ---------------------------------------------------------------------------
def test_shear_wall_extraction_and_bfr_fusion():
    doc_struct = ezdxf.new("R2010")
    msp = doc_struct.modelspace()
    # F1 shear wall (250 mm thick, 4000 mm long) on MIF-encoded S-填充-柱墙 layer
    sw_f1_ent = msp.add_lwpolyline(
        [(0.0, -25.0), (4000.0, -25.0), (4000.0, 225.0), (0.0, 225.0)],
        close=True,
        dxfattribs={"layer": r"S-\M+5CCEE\M+5B3E4-\M+5D6F9\M+5C7BD"},
    )
    # B1 basement shear wall (300 mm thick, 5000 mm long) as paired double-line on S-WALL
    sw_b1_a = msp.add_line((0.0, 10000.0), (5000.0, 10000.0), dxfattribs={"layer": "S-WALL"})
    sw_b1_b = msp.add_line((0.0, 10300.0), (5000.0, 10300.0), dxfattribs={"layer": "S-WALL"})

    struct_info = {
        "column_plans": [
            {
                "view_id": "ST-F1",
                "bbox_mm": [-1000.0, -1000.0, 8000.0, 5000.0],
                "frame": {"transform_2d": _IDENT},
                "titles": ["一层墙柱平法施工图"],
                "target_storey_ids": ["F1"],
                "is_dedicated_col_plan": True,
            },
            {
                "view_id": "ST-B1",
                "bbox_mm": [-1000.0, 8000.0, 8000.0, 15000.0],
                "frame": {"transform_2d": _IDENT},
                "titles": ["地下室墙柱平法施工图"],
                "target_storey_ids": ["B1"],
                "is_dedicated_col_plan": True,
            },
        ],
        "beam_plans": [],
        "slab_plans": [],
    }
    storey_elev_map = {
        "B1": {"storey_name": "地下室", "z_bottom_mm": -3600.0, "z_top_mm": 0.0, "struct_top_z_mm": -3600.0, "struct_next_top_z_mm": -50.0},
        "F1": {"storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 3600.0, "struct_top_z_mm": -50.0, "struct_next_top_z_mm": 3550.0},
    }

    sw_by_storey = detect_shear_walls_from_struct(doc_struct, struct_info, storey_elev_map)
    assert len(sw_by_storey.get("F1", [])) == 1
    assert len(sw_by_storey.get("B1", [])) == 1
    sw_f1 = sw_by_storey["F1"][0]
    sw_b1 = sw_by_storey["B1"][0]
    assert sw_f1["provenance"]["file"] == "structure.dxf"
    assert sw_f1_ent.dxf.handle in sw_f1["provenance"]["handles"]
    assert sw_f1["provenance"]["source_type"] == "struct_shear_wall"
    assert sw_f1["evidence_tier"] == "T1_EXPLICIT"
    assert abs(sw_f1["thickness_mm"] - 250.0) <= 1.0
    assert sw_b1_a.dxf.handle in sw_b1["provenance"]["handles"]
    assert sw_b1_b.dxf.handle in sw_b1["provenance"]["handles"]
    assert abs(sw_b1["thickness_mm"] - 300.0) <= 1.0

    # Arch walls on F1: one 200 mm wall overlapped > 70% by sw_f1, plus one non-overlapping partition wall
    arch_walls = [
        {
            "element_id": "W-F1-001",
            "category": "wall",
            "ifc_class": "IfcWall",
            "predefined_type": None,
            "storey_id": "F1",
            "storey_name": "首层",
            "geometry_type": "vertical_extrusion",
            "profile_mm": [[0.0, 0.0], [4000.0, 0.0], [4000.0, 200.0], [0.0, 200.0]],
            "centerline_mm": [[0.0, 100.0], [4000.0, 100.0]],
            "thickness_mm": 200.0,
            "length_mm": 4000.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": "F1",
                "handles": ["ARCH_H1", "ARCH_H2"],
                "layers": ["A-WALL"],
                "source_type": "computed_double_line",
            },
            "confidence": 0.7,
        },
        {
            "element_id": "W-F1-002",
            "category": "wall",
            "ifc_class": "IfcWall",
            "predefined_type": None,
            "storey_id": "F1",
            "storey_name": "首层",
            "geometry_type": "vertical_extrusion",
            "profile_mm": [[0.0, 4000.0], [3000.0, 4000.0], [3000.0, 4120.0], [0.0, 4120.0]],
            "centerline_mm": [[0.0, 4060.0], [3000.0, 4060.0]],
            "thickness_mm": 120.0,
            "length_mm": 3000.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": "F1",
                "handles": ["ARCH_P1", "ARCH_P2"],
                "layers": ["A-WALL"],
                "source_type": "computed_double_line",
            },
            "confidence": 0.7,
        },
    ]

    all_struct_walls = sw_by_storey["F1"] + sw_by_storey["B1"]
    fused = fuse_arch_and_struct_walls(arch_walls, all_struct_walls, overlap_ratio_thresh=0.55)
    assert len(fused) == 3

    f1_fused = [w for w in fused if w["storey_id"] == "F1"]
    b1_fused = [w for w in fused if w["storey_id"] == "B1"]
    assert len(f1_fused) == 2
    assert len(b1_fused) == 1

    # Overlapped F1 arch wall adopted 250 mm concrete shear wall geometry + merged handles
    upgraded = next(w for w in f1_fused if abs(w["thickness_mm"] - 250.0) <= 1.0)
    assert upgraded.get("predefined_type") == "SHEAR"
    assert upgraded.get("material") == "concrete"
    assert "ARCH_H1" in upgraded["provenance"]["handles"]
    assert "ARCH_H2" in upgraded["provenance"]["handles"]
    assert sw_f1_ent.dxf.handle in upgraded["provenance"]["handles"]

    # Non-overlapping partition wall untouched
    partition = next(w for w in f1_fused if abs(w["thickness_mm"] - 120.0) <= 1.0)
    assert partition["provenance"]["handles"] == ["ARCH_P1", "ARCH_P2"]

    # Missing basement shear wall supplemented
    supp_b1 = b1_fused[0]
    assert supp_b1["provenance"]["source_type"] == "struct_shear_wall_supplemented"
    assert sw_b1_a.dxf.handle in supp_b1["provenance"]["handles"]


# ---------------------------------------------------------------------------
# Test 3: P15 Wall Corner Trimming + Collinear Wall-Run Merging + Opening Guard
# ---------------------------------------------------------------------------
def _make_rect_wall(
    eid: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    thick: float,
    handles: list[str],
    storey_id: str = "F1",
    zb: float = 0.0,
    zt: float = 3600.0,
) -> dict:
    if abs(y1 - y0) < 1e-6:
        # Horizontal wall along X
        xmin, xmax = min(x0, x1), max(x0, x1)
        ym = y0
        prof = [[xmin, ym - thick / 2], [xmax, ym - thick / 2], [xmax, ym + thick / 2], [xmin, ym + thick / 2]]
        cl = [[xmin, ym], [xmax, ym]]
        length = xmax - xmin
    else:
        # Vertical wall along Y
        ymin, ymax = min(y0, y1), max(y0, y1)
        xm = x0
        prof = [[xm - thick / 2, ymin], [xm + thick / 2, ymin], [xm + thick / 2, ymax], [xm - thick / 2, ymax]]
        cl = [[xm, ymin], [xm, ymax]]
        length = ymax - ymin
    return {
        "element_id": eid,
        "category": "wall",
        "ifc_class": "IfcWall",
        "predefined_type": None,
        "storey_id": storey_id,
        "storey_name": "首层",
        "geometry_type": "vertical_extrusion",
        "profile_mm": prof,
        "centerline_mm": cl,
        "thickness_mm": thick,
        "length_mm": length,
        "z_bottom_mm": zb,
        "z_top_mm": zt,
        "host_id": None,
        "parent_id": None,
        "provenance": {
            "file": "architecture.dxf",
            "view_id": storey_id,
            "handles": list(handles),
            "layers": ["A-WALL"],
            "source_type": "computed_double_line",
        },
        "confidence": 0.7,
        "warnings": [],
    }


def test_p15_corner_trimming_collinear_merging_and_opening_preservation(tmp_path: Path):
    # 3a. L-corner: horizontal wall stops 100 mm short of vertical wall face (x=2800 vs x=2900),
    #     vertical wall stops 100 mm short of horizontal wall face (y=300 vs y=200)
    w_corner_h = _make_rect_wall("W-LH", 0.0, 100.0, 2800.0, 100.0, 200.0, ["LH1", "LH2"])
    w_corner_v = _make_rect_wall("W-LV", 3000.0, 300.0, 3000.0, 3000.0, 200.0, ["LV1", "LV2"])

    trimmed = merge_collinear_wall_runs_via_codex([w_corner_h, w_corner_v], openings=[])
    assert len(trimmed) == 2
    p_h = Polygon(trimmed[0]["profile_mm"])
    p_v = Polygon(trimmed[1]["profile_mm"])
    assert p_h.is_valid and p_v.is_valid
    assert p_h.distance(p_v) <= 1.0, f"L-corner should close tightly, got gap={p_h.distance(p_v)}"
    # Outer corner [2900..3100] x [0..200] covered tightly
    assert p_h.union(p_v).bounds == (0.0, 0.0, 3100.0, 3000.0)

    # 3b. Three collinear 200 mm wall segments (touching / 40 mm tiny gap, no openings) -> merge into 1 run
    w_c1 = _make_rect_wall("W-C1", 0.0, 5000.0, 2000.0, 5000.0, 200.0, ["H1A", "H1B"])
    w_c2 = _make_rect_wall("W-C2", 2040.0, 5000.0, 4000.0, 5000.0, 200.0, ["H2A", "H2B"])
    w_c3 = _make_rect_wall("W-C3", 4000.0, 5000.0, 6000.0, 5000.0, 200.0, ["H3A", "H3B"])

    merged_3 = merge_collinear_wall_runs_via_codex([w_c1, w_c2, w_c3], openings=[])
    assert len(merged_3) == 1
    run = merged_3[0]
    assert abs(run["length_mm"] - 6000.0) <= 1.0
    assert set(run["provenance"]["handles"]) == {"H1A", "H1B", "H2A", "H2B", "H3A", "H3B"}
    assert Polygon(run["profile_mm"]).is_valid

    # 3c. Two collinear wall segments separated by a door opening -> MUST NOT merge across the door!
    w_d1 = _make_rect_wall("W-D1", 0.0, 8000.0, 2000.0, 8000.0, 200.0, ["D1A", "D1B"])
    w_d2 = _make_rect_wall("W-D2", 2050.0, 8000.0, 4000.0, 8000.0, 200.0, ["D2A", "D2B"])
    door_op = {
        "element_id": "D-F1-001",
        "category": "door",
        "ifc_class": "IfcDoor",
        "storey_id": "F1",
        "geometry_type": "vertical_extrusion",
        "profile_mm": [[1950.0, 7900.0], [2850.0, 7900.0], [2850.0, 8100.0], [1950.0, 8100.0]],
        "z_bottom_mm": 0.0,
        "z_top_mm": 2100.0,
        "provenance": {"file": "architecture.dxf", "view_id": "F1", "handles": ["DOOR_H1"], "source_type": "insert_block"},
        "confidence": 0.85,
    }
    not_merged = merge_collinear_wall_runs_via_codex([w_d1, w_d2], openings=[door_op])
    assert len(not_merged) == 2

    # 3d. IFC4 export verification: failed_element_count == 0
    storeys = [{"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0}]
    all_walls = trimmed + merged_3 + not_merged
    normalize_provenance_for_p08(all_walls)
    p08 = audit_batch_with_p08(all_walls, storeys)
    assert p08["rejected_count"] == 0
    ifc_path = tmp_path / "merged_walls.ifc"
    export_elements_to_ifc(all_walls, storeys, ifc_path)
    verify = verify_ifc_independent(ifc_path, expected_count=len(all_walls))
    assert verify["failed_element_count"] == 0


# ---------------------------------------------------------------------------
# Test 4: Cross-Discipline Audit Engine (clean baseline + 5 synthetic faults)
# ---------------------------------------------------------------------------
def _make_col(eid: str, sid: str, cx: float, cy: float, zb: float, zt: float, size: float = 400.0) -> dict:
    hs = size / 2.0
    return {
        "element_id": eid,
        "category": "column",
        "ifc_class": "IfcColumn",
        "storey_id": sid,
        "geometry_type": "vertical_extrusion",
        "profile_mm": [[cx - hs, cy - hs], [cx + hs, cy - hs], [cx + hs, cy + hs], [cx - hs, cy + hs]],
        "z_bottom_mm": zb,
        "z_top_mm": zt,
        "provenance": {"file": "structure.dxf", "view_id": sid, "handles": [f"H_{eid}"], "source_type": "column_contour"},
    }


def _make_slab(eid: str, sid: str, x0: float, y0: float, x1: float, y1: float, zb: float, zt: float) -> dict:
    return {
        "element_id": eid,
        "category": "slab",
        "ifc_class": "IfcSlab",
        "predefined_type": "FLOOR",
        "storey_id": sid,
        "geometry_type": "vertical_extrusion",
        "profile_mm": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        "z_bottom_mm": zb,
        "z_top_mm": zt,
        "provenance": {"file": "structure.dxf", "view_id": sid, "handles": [f"H_{eid}"], "source_type": "beam_col_polygonize_slab"},
    }


def _make_beam(eid: str, sid: str, x0: float, y0: float, x1: float, y1: float, zb: float, zt: float, w: float = 250.0) -> dict:
    hw = w / 2.0
    if abs(y1 - y0) < 1e-6:
        xmin, xmax = min(x0, x1), max(x0, x1)
        prof = [[xmin, y0 - hw], [xmax, y0 - hw], [xmax, y0 + hw], [xmin, y0 + hw]]
    else:
        ymin, ymax = min(y0, y1), max(y0, y1)
        prof = [[x0 - hw, ymin], [x0 + hw, ymin], [x0 + hw, ymax], [x0 - hw, ymax]]
    return {
        "element_id": eid,
        "category": "beam",
        "ifc_class": "IfcBeam",
        "storey_id": sid,
        "geometry_type": "vertical_extrusion",
        "profile_mm": prof,
        "centerline_mm": [[x0, y0], [x1, y1]],
        "width_mm": w,
        "z_bottom_mm": zb,
        "z_top_mm": zt,
        "provenance": {"file": "structure.dxf", "view_id": sid, "handles": [f"H_{eid}"], "source_type": "struct_double_line_beam"},
    }


def _build_aligned_2storey_elements() -> tuple[list[dict], list[dict], dict]:
    storeys = [
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
        {"storey_id": "F2", "storey_name": "二层", "elevation_mm": 3600.0},
    ]
    dual_levels = {
        "F1": {"arch_finish_z_mm": 0.0, "struct_top_z_mm": -50.0},
        "F2": {"arch_finish_z_mm": 3600.0, "struct_top_z_mm": 3550.0},
    }
    # 5 grid intersections: (0,0), (6000,0), (12000,0), (0,6000), (6000,6000)
    col_pts = [(0.0, 0.0), (6000.0, 0.0), (12000.0, 0.0), (0.0, 6000.0), (6000.0, 6000.0)]
    els: list[dict] = []
    for sid, zb, zt, sb_zt in [("F1", -50.0, 3550.0, -50.0), ("F2", 3550.0, 7150.0, 3550.0)]:
        # Horizontal walls along y=0 and y=6000
        els.append(_make_rect_wall(f"W-{sid}-H1", 0.0, 0.0, 12000.0, 0.0, 200.0, [f"WH1_{sid}"], sid, zb, zt))
        els.append(_make_rect_wall(f"W-{sid}-H2", 0.0, 6000.0, 12000.0, 6000.0, 200.0, [f"WH2_{sid}"], sid, zb, zt))
        # Vertical walls at x=0, x=6000, x=12000
        els.append(_make_rect_wall(f"W-{sid}-V1", 0.0, 0.0, 0.0, 6000.0, 200.0, [f"WV1_{sid}"], sid, zb, zt))
        els.append(_make_rect_wall(f"W-{sid}-V2", 6000.0, 0.0, 6000.0, 6000.0, 200.0, [f"WV2_{sid}"], sid, zb, zt))
        els.append(_make_rect_wall(f"W-{sid}-V3", 12000.0, 0.0, 12000.0, 6000.0, 200.0, [f"WV3_{sid}"], sid, zb, zt))
        # Columns centered at intersections
        for k, (cx, cy) in enumerate(col_pts, 1):
            els.append(_make_col(f"C-{sid}-{k:02d}", sid, cx, cy, zb, zt))
        # Main floor slab matching dual_levels["struct_top_z_mm"]
        els.append(_make_slab(f"SL-{sid}-01", sid, 0.0, 0.0, 12000.0, 6000.0, sb_zt - 120.0, sb_zt))
        # Beam connecting columns at y=0, flush with slab top
        els.append(_make_beam(f"B-{sid}-01", sid, 0.0, 0.0, 6000.0, 0.0, sb_zt - 500.0, sb_zt))
        # Door safely mid-wall (no column clash)
        els.append({
            "element_id": f"D-{sid}-01",
            "category": "door",
            "ifc_class": "IfcDoor",
            "storey_id": sid,
            "geometry_type": "vertical_extrusion",
            "profile_mm": [[2500.0, -100.0], [3400.0, -100.0], [3400.0, 100.0], [2500.0, 100.0]],
            "z_bottom_mm": zb,
            "z_top_mm": zb + 2100.0,
            "provenance": {"file": "architecture.dxf", "view_id": sid, "handles": [f"HD_{sid}"], "source_type": "insert_block"},
        })
    return els, storeys, dual_levels


def test_cross_discipline_audit_clean_and_five_misalignment_codes():
    # 4a. Clean aligned 2-storey model -> status == "OK", high_count == 0
    clean_els, storeys, dual_levels = _build_aligned_2storey_elements()
    ok_rep = audit_arch_struct_alignment(clean_els, storeys, dual_levels)
    assert ok_rep["status"] == "OK", f"Expected OK on clean model, got {ok_rep}"
    assert ok_rep["summary"]["high_count"] == 0
    assert ok_rep["summary"]["medium_count"] == 0

    # 4b. Inject all 5 misalignments simultaneously
    faulty_els, _, _ = _build_aligned_2storey_elements()
    storeys_3 = [
        {"storey_id": "B1", "storey_name": "地下室", "elevation_mm": -3600.0},
        *storeys,
    ]
    # (a) Shift all 5 columns on F2 by (+120, 0) mm from wall intersections -> SYSTEMATIC_XY_DRIFT
    for el in faulty_els:
        if el["category"] == "column" and el["storey_id"] == "F2":
            el["profile_mm"] = [[x + 120.0, y] for x, y in el["profile_mm"]]

    # (b) B1 -> F1 column vertical gap of 590 mm -> COLUMN_VERTICAL_GAP
    # F1 column C-F1-01 has z_bottom = -50.0; place B1 column directly under it with z_top = -640.0 (gap = 590 mm)
    faulty_els.append(_make_col("C-B1-01", "B1", 0.0, 0.0, -3600.0, -640.0))

    # (c) F2 slab top offset 80 mm from dual_levels["F2"]["struct_top_z_mm"] (3550 -> 3630) -> SLAB_LEVEL_MISMATCH
    for el in faulty_els:
        if el["element_id"] == "SL-F2-01":
            el["z_bottom_mm"] = 3510.0
            el["z_top_mm"] = 3630.0

    # (d) Door overlapping a structural column on F1 -> OPENING_COLUMN_CLASH
    faulty_els.append({
        "element_id": "D-F1-CLASH",
        "category": "door",
        "ifc_class": "IfcDoor",
        "storey_id": "F1",
        "geometry_type": "vertical_extrusion",
        "profile_mm": [[-100.0, -100.0], [800.0, -100.0], [800.0, 100.0], [-100.0, 100.0]],
        "z_bottom_mm": 0.0,
        "z_top_mm": 2100.0,
        "provenance": {"file": "architecture.dxf", "view_id": "F1", "handles": ["HD_CLASH"], "source_type": "insert_block"},
    })

    # (e) Detached floating beam on F1 (2000 mm long, nowhere near any column/wall/beam) -> BEAM_FLOATING_END
    faulty_els.append(_make_beam("B-F1-FLOAT", "F1", 2000.0, 3000.0, 4000.0, 3000.0, -550.0, -50.0))

    rep = audit_arch_struct_alignment(faulty_els, storeys_3, dual_levels)
    assert rep["status"] == "CRITICAL_DRIFT"
    codes_found = set(rep["summary"]["issue_counts_by_code"].keys())
    expected_codes = {
        "SYSTEMATIC_XY_DRIFT",
        "COLUMN_VERTICAL_GAP",
        "SLAB_LEVEL_MISMATCH",
        "OPENING_COLUMN_CLASH",
        "BEAM_FLOATING_END",
    }
    assert expected_codes.issubset(codes_found), f"Missing codes: {expected_codes - codes_found}; got {codes_found}"

    # Verify review_queue ranks HIGH before MEDIUM and reports accurate metric_mm
    queue = rep["review_queue"]
    assert len(queue) >= 5
    sev_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    ranks = [sev_order[item["severity"]] for item in queue]
    assert ranks == sorted(ranks), "review_queue must rank HIGH > MEDIUM > LOW"
    assert queue[0]["severity"] == "HIGH"

    by_code = {item["code"]: item for item in queue}
    assert abs(by_code["SYSTEMATIC_XY_DRIFT"]["metric_mm"] - 120.0) <= 1.0
    assert abs(by_code["COLUMN_VERTICAL_GAP"]["metric_mm"] - 590.0) <= 1.0
    assert abs(by_code["SLAB_LEVEL_MISMATCH"]["metric_mm"] - 80.0) <= 1.0
    assert rep["xy_drift_by_storey"]["F2"]["systematic_drift"] is True
    assert abs(rep["xy_drift_by_storey"]["F2"]["median_dx_mm"] - 120.0) <= 1.0


def test_edge_cases_column_table_orientation_t_junction_hatch_and_audit_extras(tmp_path: Path):
    from cad2bim.elements.column_detector import detect_columns_in_arch_view

    # A. Column-oriented schedule table + self-referential recursive block guard
    doc_sched = ezdxf.new("R2010")
    msp = doc_sched.modelspace()
    msp.add_text("框架柱表", height=300.0, dxfattribs={"insert": (2000.0, 5000.0)})
    msp.add_text("KZ3", height=250.0, dxfattribs={"insert": (1000.0, 4000.0)})
    msp.add_text("AZ1", height=250.0, dxfattribs={"insert": (3000.0, 4000.0)})
    msp.add_text("600x600", height=250.0, dxfattribs={"insert": (1000.0, 3200.0)})
    msp.add_text("250x550", height=250.0, dxfattribs={"insert": (3000.0, 3200.0)})
    # Mutually recursive blocks (must terminate safely)
    b_a = doc_sched.blocks.new(name="CYC_A")
    b_b = doc_sched.blocks.new(name="CYC_B")
    b_a.add_blockref("CYC_B", (0.0, 0.0))
    b_b.add_blockref("CYC_A", (0.0, 0.0))
    msp.add_blockref("CYC_A", (0.0, 0.0))

    sched = parse_column_schedule_table(doc_sched)
    assert sched["KZ3"] == (600.0, 600.0)
    assert sched["AZ1"] == (250.0, 550.0)

    # B. End-to-end MIF-encoded L-column extraction + IFC4 export
    doc_col = ezdxf.new("R2010")
    doc_col.modelspace().add_lwpolyline(
        [(0, 0), (600, 0), (600, 200), (200, 200), (200, 600), (0, 600)],
        close=True,
        dxfattribs={"layer": r"\M+5D6F9"},
    )
    cols = detect_columns_in_arch_view(
        doc_col,
        {"view_id": "F1", "storey_name": "首层", "bbox_mm": [-1000, -1000, 3000, 3000]},
        {"transform_2d": _IDENT},
        0.0,
        3600.0,
    )
    assert len(cols) == 1
    assert len(cols[0]["profile_mm"]) == 6
    normalize_provenance_for_p08(cols)
    storeys = [{"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0}]
    assert audit_batch_with_p08(cols, storeys)["rejected_count"] == 0
    ifc_col = tmp_path / "l_col.ifc"
    export_elements_to_ifc(cols, storeys, ifc_col)
    assert verify_ifc_independent(ifc_col, expected_count=1)["failed_element_count"] == 0

    # C. Solid HATCH shear wall extraction + P08 zero rejection
    doc_sw = ezdxf.new("R2010")
    h_ent = doc_sw.modelspace().add_hatch(dxfattribs={"layer": "Pkpm_S_Wall"})
    h_ent.paths.add_polyline_path([(0.0, 0.0), (3000.0, 0.0), (3000.0, 250.0), (0.0, 250.0)], is_closed=True)
    sw_map = detect_shear_walls_from_struct(
        doc_sw,
        {
            "column_plans": [{
                "view_id": "ST-1",
                "bbox_mm": [-1000, -1000, 5000, 5000],
                "frame": {"transform_2d": _IDENT},
                "titles": ["一层剪力墙平面图"],
                "target_storey_ids": ["F1"],
                "is_dedicated_col_plan": True,
            }]
        },
        {"F1": {"storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 3600.0}},
    )
    assert len(sw_map.get("F1", [])) == 1
    fused_sw = fuse_arch_and_struct_walls([], sw_map["F1"])
    normalize_provenance_for_p08(fused_sw)
    p08_sw = audit_batch_with_p08(fused_sw, storeys)
    assert p08_sw["rejected_count"] == 0
    assert p08_sw["tier_counts"]["T1_EXPLICIT"] == 1

    # D. T-junction trimming + thickness mismatch non-merge + opening blocking L-corner extension
    w_thru = _make_rect_wall("W-THRU", 0.0, 100.0, 6000.0, 100.0, 200.0, ["T1", "T2"])
    w_abut = _make_rect_wall("W-ABUT", 3000.0, 300.0, 3000.0, 3000.0, 200.0, ["A1", "A2"])
    t_res = merge_collinear_wall_runs_via_codex([w_thru, w_abut], openings=[])
    assert len(t_res) == 2
    assert Polygon(t_res[0]["profile_mm"]).distance(Polygon(t_res[1]["profile_mm"])) <= 1.0
    assert Polygon(t_res[0]["profile_mm"]).intersection(Polygon(t_res[1]["profile_mm"])).area <= 1.0

    # Thickness mismatch (200 vs 250 -> diff 50 > 15 mm) must NOT merge
    w_t200 = _make_rect_wall("W-200", 0.0, 4000.0, 2000.0, 4000.0, 200.0, ["M1"])
    w_t250 = _make_rect_wall("W-250", 2000.0, 4000.0, 4000.0, 4000.0, 250.0, ["M2"])
    assert len(merge_collinear_wall_runs_via_codex([w_t200, w_t250])) == 2

    # L-corner blocked by a door right at the corner gap -> must NOT extend through the door
    w_blk_h = _make_rect_wall("W-BH", 0.0, 100.0, 2800.0, 100.0, 200.0, ["BH1"])
    w_blk_v = _make_rect_wall("W-BV", 3000.0, 300.0, 3000.0, 3000.0, 200.0, ["BV1"])
    corner_door = {
        "element_id": "D-CORNER",
        "category": "door",
        "ifc_class": "IfcDoor",
        "storey_id": "F1",
        "geometry_type": "vertical_extrusion",
        "profile_mm": [[2800.0, 0.0], [3100.0, 0.0], [3100.0, 300.0], [2800.0, 300.0]],
        "z_bottom_mm": 0.0,
        "z_top_mm": 2100.0,
    }
    blk_res = merge_collinear_wall_runs_via_codex([w_blk_h, w_blk_v], openings=[corner_door])
    assert Polygon(blk_res[0]["profile_mm"]).distance(Polygon(blk_res[1]["profile_mm"])) > 50.0

    # E. Audit extras: COLUMN_OUTSIDE_ARCH_ENVELOPE, COLUMN_VERTICAL_OVERLAP, SLAB_BEAM_TOP_OFFSET,
    #    and basement storey without arch walls skipped for orphan check
    els_ex, sts_ex, dl_ex = _build_aligned_2storey_elements()
    sts_ex_b1 = [{"storey_id": "B1", "storey_name": "地下室", "elevation_mm": -3600.0}, *sts_ex]
    # Orphan column on F1 (2000 mm outside arch hull) -> flagged
    els_ex.append(_make_col("C-F1-ORPHAN", "F1", 15000.0, 3000.0, -50.0, 3550.0))
    # Basement column with no arch walls on B1 (overlapping F1 column by 150 mm vertically!)
    # -> NOT flagged as orphan (no arch walls on B1), YES flagged as COLUMN_VERTICAL_OVERLAP
    els_ex.append(_make_col("C-B1-OV", "B1", 0.0, 0.0, -3600.0, 100.0))
    # Beam on F1 with top offset 90 mm from slab (-50 vs +40) -> SLAB_BEAM_TOP_OFFSET
    els_ex.append(_make_beam("B-F1-OFF", "F1", 0.0, 6000.0, 6000.0, 6000.0, -460.0, 40.0))

    rep_ex = audit_arch_struct_alignment(els_ex, sts_ex_b1, {"dual_levels": dl_ex})
    codes_ex = set(rep_ex["summary"]["issue_counts_by_code"].keys())
    assert "COLUMN_OUTSIDE_ARCH_ENVELOPE" in codes_ex
    assert "COLUMN_VERTICAL_OVERLAP" in codes_ex
    assert "SLAB_BEAM_TOP_OFFSET" in codes_ex
    assert rep_ex["xy_drift_by_storey"]["B1"]["orphan_column_count"] == 0
    assert rep_ex["xy_drift_by_storey"]["F1"]["orphan_column_count"] == 1


# ---------------------------------------------------------------------------
# Fix Round 1 Regression Tests (5 Important Cross-Module Geometry Fixes)
# ---------------------------------------------------------------------------
def test_fix1_l_shaped_shear_wall_survives_p15_merge_without_flattening():
    """L-shaped shear wall with both 6-vertex profile_mm and 2-point centerline_mm passes through untouched."""
    l_profile = [[0.0, 0.0], [2500.0, 0.0], [2500.0, 250.0], [250.0, 250.0], [250.0, 2000.0], [0.0, 2000.0]]
    l_wall = {
        "element_id": "SW-F1-L01",
        "category": "wall",
        "ifc_class": "IfcWall",
        "predefined_type": "SHEAR",
        "storey_id": "F1",
        "storey_name": "首层",
        "geometry_type": "vertical_extrusion",
        "profile_mm": l_profile,
        "centerline_mm": [[0.0, 1000.0], [2500.0, 1000.0]],
        "thickness_mm": 250.0,
        "length_mm": 2500.0,
        "z_bottom_mm": 0.0,
        "z_top_mm": 3600.0,
        "material": "concrete",
        "provenance": {"file": "structure.dxf", "view_id": "ST-01", "handles": ["SWL1"], "source_type": "struct_shear_wall"},
        "confidence": 0.85,
    }
    res = merge_collinear_wall_runs_via_codex([l_wall], openings=[])
    assert len(res) == 1
    assert len(res[0]["profile_mm"]) == 6
    assert abs(Polygon(res[0]["profile_mm"]).area - Polygon(l_profile).area) < 1.0


def test_fix2_long_arch_wall_embedded_shear_pier_remainder_chained_fuse_then_merge():
    """Long arch wall + short embedded shear pier updates remainder centerline_mm/length_mm and survives chained merge."""
    long_arch = _make_rect_wall("W-F1-LONG", 0.0, 100.0, 10000.0, 100.0, 200.0, ["A1", "A2"])
    short_shear = {
        **_make_rect_wall("SW-F1-PIER", 0.0, 100.0, 2500.0, 100.0, 250.0, ["S1", "S2"]),
        "predefined_type": "SHEAR",
        "material": "concrete",
        "provenance": {"file": "structure.dxf", "view_id": "ST-01", "handles": ["S1", "S2"], "source_type": "struct_shear_wall"},
    }
    fused = fuse_arch_and_struct_walls([long_arch], [short_shear], overlap_ratio_thresh=0.55)
    assert len(fused) == 2
    rem = next(w for w in fused if w["element_id"].endswith("-REM1"))
    # Remainder must span ~[2505, 10000] (~7495 mm), NOT stale 10000 mm!
    assert abs(rem["length_mm"] - 7495.0) <= 20.0
    cl_xs = sorted([rem["centerline_mm"][0][0], rem["centerline_mm"][1][0]])
    assert cl_xs[0] >= 2490.0 and abs(cl_xs[1] - 10000.0) <= 10.0

    # Chained fuse -> merge must NOT resurrect the full 10000 mm overlapping wall
    merged = merge_collinear_wall_runs_via_codex(fused, openings=[])
    assert len(merged) == 2
    rem_after = next(w for w in merged if w["element_id"].endswith("-REM1"))
    pier_after = next(w for w in merged if w.get("predefined_type") == "SHEAR")
    assert Polygon(rem_after["profile_mm"]).intersection(Polygon(pier_after["profile_mm"])).area <= 1.0
    assert abs(rem_after["length_mm"] - 7495.0) <= 20.0


def test_fix3_1to1_lt_dark_column_plan_not_skipped_by_median_short_side():
    """1:1 plan of 1000x1200 L-shaped dark columns (limb 250 mm) must NOT be misclassified as 2:1 detail."""
    from cad2bim.elements.column_detector import _median_short_side_mm, detect_columns_from_struct

    # 1000x1200 L-column with 250 mm limb -> rect=487500/1200000=0.406, MRR short side is 1000 mm (>= 950!), true limb is 250 mm
    l_pts_1 = [(0, 0), (1200, 0), (1200, 250), (250, 250), (250, 1000), (0, 1000)]
    l_pts_2 = [(4000, 0), (5200, 0), (5200, 250), (4250, 250), (4250, 1000), (4000, 1000)]
    p1, p2 = Polygon(l_pts_1), Polygon(l_pts_2)
    assert _valid_col_poly(p1) is not None
    assert _median_short_side_mm([(p1, "H1"), (p2, "H2")]) == 250.0

    # Also verify hollow polygon is rejected by _valid_col_poly
    hollow = Polygon([(0, 0), (600, 0), (600, 600), (0, 600)], [[(200, 200), (400, 200), (400, 400), (200, 400)]])
    assert _valid_col_poly(hollow) is None

    # End-to-end detect_columns_from_struct keeps the 1:1 dark-column plan
    doc = ezdxf.new("R2010")
    doc.modelspace().add_lwpolyline(l_pts_1, close=True, dxfattribs={"layer": "S-COL"})
    doc.modelspace().add_lwpolyline(l_pts_2, close=True, dxfattribs={"layer": "S-COL"})
    struct_info = {
        "column_plans": [{
            "view_id": "ST-COL-1",
            "bbox_mm": [-1000, -1000, 7000, 3000],
            "frame": {"transform_2d": _IDENT},
            "titles": ["一层柱平面图"],
            "target_storey_ids": ["F1"],
            "is_dedicated_col_plan": True,
        }]
    }
    elev_map = {"F1": {"storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 3600.0, "struct_top_z_mm": 0.0, "struct_next_top_z_mm": 3600.0}}
    cols_by_s = detect_columns_from_struct(doc, struct_info, elev_map, {}, fill_gaps=False)
    assert len(cols_by_s.get("F1", [])) == 2


def test_fix4_square_and_compact_columns_on_mixed_col_wall_layer_rejected_by_shear_wall_detector():
    """500x500 square column & compact 800x800 L-dark-column on S-填充-柱墙 must NOT leak into shear walls."""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    mixed_layer = r"S-\M+5CCEE\M+5B3E4-\M+5D6F9\M+5C7BD"  # S-填充-柱墙
    # 500x500 square column -> MUST be rejected
    msp.add_lwpolyline([(0, 0), (500, 0), (500, 500), (0, 500)], close=True, dxfattribs={"layer": mixed_layer})
    # Compact 800x800 L-shaped dark column -> MUST be rejected on mixed 柱墙 layer
    msp.add_lwpolyline(
        [(2000, 0), (2800, 0), (2800, 200), (2200, 200), (2200, 800), (2000, 800)],
        close=True,
        dxfattribs={"layer": mixed_layer},
    )
    # Real 250x4000 concrete shear wall -> MUST be extracted
    real_sw = msp.add_lwpolyline(
        [(0, 3000), (4000, 3000), (4000, 3250), (0, 3250)],
        close=True,
        dxfattribs={"layer": mixed_layer},
    )

    sw_map = detect_shear_walls_from_struct(
        doc,
        {
            "column_plans": [{
                "view_id": "ST-MIX",
                "bbox_mm": [-1000, -1000, 6000, 5000],
                "frame": {"transform_2d": _IDENT},
                "titles": ["一层墙柱平面图"],
                "target_storey_ids": ["F1"],
                "is_dedicated_col_plan": True,
            }]
        },
        {"F1": {"storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 3600.0}},
    )
    f1_sws = sw_map.get("F1", [])
    assert len(f1_sws) == 1
    assert real_sw.dxf.handle in f1_sws[0]["provenance"]["handles"]


def test_fix5_opening_split_arch_subwalls_over_65pct_do_not_pave_over_opening_in_bfr_fusion():
    """Opening-split arch walls (first sub-wall >= 65% of struct shear wall) must NOT pave across the opening."""
    # Continuous 5000 mm x 250 mm structural shear wall spanning x in [0, 5000]
    cont_shear = {
        **_make_rect_wall("SW-F1-CONT", 0.0, 100.0, 5000.0, 100.0, 250.0, ["SW_H1", "SW_H2"]),
        "predefined_type": "SHEAR",
        "material": "concrete",
        "provenance": {"file": "structure.dxf", "view_id": "ST-01", "handles": ["SW_H1", "SW_H2"], "source_type": "struct_shear_wall"},
    }
    # Arch walls split around a 900 mm door at [3500, 4400]:
    # sub-wall 1 is 3500 mm (70% >= 65% of 5000 mm!), sub-wall 2 is 600 mm
    arch_left = _make_rect_wall("W-F1-L", 0.0, 100.0, 3500.0, 100.0, 200.0, ["AL1", "AL2"])
    arch_right = _make_rect_wall("W-F1-R", 4400.0, 100.0, 5000.0, 100.0, 200.0, ["AR1", "AR2"])
    # Plus an opening_infill_wall lintel above the door (z=2100..3600)
    arch_lintel = {
        **_make_rect_wall("W-F1-LINTEL", 3500.0, 100.0, 4400.0, 100.0, 200.0, ["AI1"], zb=2100.0, zt=3600.0),
        "host_id": "D-F1-01",
        "provenance": {
            "file": "architecture.dxf",
            "view_id": "F1",
            "handles": ["AI1"],
            "source_type": "opening_infill_wall",
            "source_detail": "opening_infill_wall",
        },
    }

    fused = fuse_arch_and_struct_walls([arch_left, arch_right, arch_lintel], [cont_shear], overlap_ratio_thresh=0.55)
    assert len(fused) == 3

    door_void = Polygon([(3500.0, -50.0), (4400.0, -50.0), (4400.0, 250.0), (3500.0, 250.0)])
    full_height_walls = [w for w in fused if float(w["z_bottom_mm"]) < 100.0]
    assert len(full_height_walls) == 2
    for fw in full_height_walls:
        # Door opening [3500, 4400] must remain completely unobstructed by full-height walls!
        assert Polygon(fw["profile_mm"]).intersection(door_void).area <= 1.0
        assert abs(fw["thickness_mm"] - 250.0) <= 1.0
        assert fw["material"] == "concrete"
        assert fw["provenance"]["file"] == "architecture.dxf"
        assert fw["provenance"]["handle"] == fw["provenance"]["handles"][0]
        assert "SW_H1" in fw["provenance"]["handles"]

    lintel_out = next(w for w in fused if w["element_id"] == "W-F1-LINTEL")
    assert lintel_out["z_bottom_mm"] == 2100.0 and lintel_out["z_top_mm"] == 3600.0
    assert abs(lintel_out["thickness_mm"] - 250.0) <= 1.0


def test_cross_discipline_audit_allows_flush_edge_columns_and_filled_struct_level():
    """Flush-edge 350x350 columns on 240 mm walls (+55 mm center ecc) and filled struct levels must not false-alarm."""
    storeys = [{"storey_id": "F2", "storey_name": "二层", "elevation_mm": 3900.0}]
    zb, zt = 3900.0, 7500.0

    def _build_flush_frame(extra_dx: float = 0.0) -> list[dict]:
        els: list[dict] = [
            # 240 mm exterior/frame walls: wall X in [wx - 120, wx + 120], Y in [wy - 120, wy + 120]
            _make_rect_wall("W-F2-H1", 0.0, 0.0, 12000.0, 0.0, 240.0, ["WH1"], "F2", zb, zt),
            _make_rect_wall("W-F2-H2", 0.0, 12000.0, 12000.0, 12000.0, 240.0, ["WH2"], "F2", zb, zt),
            _make_rect_wall("W-F2-V1", 0.0, 0.0, 0.0, 12000.0, 240.0, ["WV1"], "F2", zb, zt),
            _make_rect_wall("W-F2-V2", 6000.0, 0.0, 6000.0, 12000.0, 240.0, ["WV2"], "F2", zb, zt),
            _make_rect_wall("W-F2-V3", 12000.0, 0.0, 12000.0, 12000.0, 240.0, ["WV3"], "F2", zb, zt),
            # Slab & beam leveled to arch finish 3900.0 mm
            _make_slab("SL-F2-01", "F2", 0.0, 0.0, 12000.0, 12000.0, 3780.0, 3900.0),
            _make_beam("B-F2-01", "F2", 55.0 + extra_dx, 55.0, 6055.0 + extra_dx, 55.0, 3400.0, 3900.0),
        ]
        # 6 columns (350x350) strictly outer-edge flush with 240 mm walls:
        # center ecc = (350 - 240) / 2 = +55.0 mm in X (4 at corners + 2 on single vertical walls)
        flush_col_centers = [
            (55.0, 55.0),
            (6055.0, 55.0),
            (55.0, 11945.0),
            (6055.0, 11945.0),
            (55.0, 6000.0),
            (6055.0, 6000.0),
        ]
        for idx, (cx, cy) in enumerate(flush_col_centers, 1):
            els.append(_make_col(f"C-F2-{idx:02d}", "F2", cx + extra_dx, cy, zb, zt, size=350.0))
        return els

    # 1 & 3. Flush-edge columns (+55 mm) + struct_fill_to_arch_applied=True -> zero false positives
    dual_levels_filled = {
        "F2": {
            "arch_finish_z_mm": 3900.0,
            "raw_struct_top_z_mm": 3800.0,
            "struct_top_z_mm": 3900.0,
            "struct_fill_to_arch_applied": True,
        }
    }
    rep_ok = audit_arch_struct_alignment(_build_flush_frame(0.0), storeys, dual_levels_filled)
    assert rep_ok["status"] == "OK", f"Expected OK on flush-edge + filled level, got {rep_ok}"
    assert rep_ok["xy_drift_by_storey"]["F2"]["systematic_drift"] is False
    assert rep_ok["xy_drift_by_storey"]["F2"]["flush_aligned_count"] == 6
    assert "SLAB_LEVEL_MISMATCH" not in rep_ok["summary"]["issue_counts_by_code"]

    # 3b. Even if dual_levels still carries raw struct_top_z_mm=3800.0 while struct_fill_to_arch_applied=True,
    #     arch_finish_z_mm=3900.0 is respected and zero SLAB_LEVEL_MISMATCH is raised.
    dual_levels_raw_with_flag = {
        "F2": {
            "arch_finish_z_mm": 3900.0,
            "raw_struct_top_z_mm": 3800.0,
            "struct_top_z_mm": 3800.0,
            "struct_fill_to_arch_applied": True,
        }
    }
    rep_flag = audit_arch_struct_alignment(_build_flush_frame(0.0), storeys, dual_levels_raw_with_flag)
    assert rep_flag["status"] == "OK"
    assert "SLAB_LEVEL_MISMATCH" not in rep_flag["summary"]["issue_counts_by_code"]

    # 2. Additional rigid shift of +80 mm breaks flush alignment -> triggers SYSTEMATIC_XY_DRIFT (HIGH)
    rep_shift = audit_arch_struct_alignment(_build_flush_frame(80.0), storeys, dual_levels_filled)
    assert rep_shift["status"] == "CRITICAL_DRIFT"
    assert rep_shift["xy_drift_by_storey"]["F2"]["systematic_drift"] is True
    assert "SYSTEMATIC_XY_DRIFT" in rep_shift["summary"]["issue_counts_by_code"]
    drift_finding = next(f for f in rep_shift["review_queue"] if f["code"] == "SYSTEMATIC_XY_DRIFT")
    assert drift_finding["severity"] == "HIGH"
    assert abs(drift_finding["metric_mm"] - 135.0) <= 1.0



