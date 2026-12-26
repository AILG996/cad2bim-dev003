# -*- coding: utf-8 -*-
"""
Unit tests for Task 9B:
- Test 1: CADTransformer Random-Layer full obfuscation + offline geometric/textual role recovery
- Test 2: 90° & 180° rigid rotation invariance of grid alignment (`det_r == +1.0`, `< 1 mm`) & wall/column geometry
- Test 3: `compare_v01.py` targeted fixes (k=7 Hungarian cardinality-first, 3c zero-opening identity,
          roof-boundary & narrow-mezzanine per-storey bucketing)
"""

from __future__ import annotations

import math
from pathlib import Path

import ezdxf
import numpy as np
import pytest
import trimesh

from cad2bim.agent.disambiguator import map_unknown_layers
from cad2bim.elements.column_detector import detect_columns_in_arch_view
from cad2bim.elements.wall_detector import detect_walls_in_view
from cad2bim.eval.compare_v01 import (
    ALL_CATS,
    _compute_bim_edit_3axis,
    _compute_per_storey_f1,
    compute_instance_matching_50mm,
)
from cad2bim.eval.perturbation_bench import (
    extract_layer_feature_profiles,
    obfuscate_dxf_layers,
    rotate_dxf_plan,
    run_perturbation_stress_test,
)
from cad2bim.geo.grid_aligner import align_floor_view


def _make_box_mm(x0: float, y0: float, z0: float, x1: float, y1: float, z1: float) -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=[x1 - x0, y1 - y0, z1 - z0])
    mesh.apply_translation([(x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5])
    return mesh


def _build_synthetic_arch_struct_dxf(path: Path) -> None:
    """Build a synthetic DXF with 6 canonical layers: AXIS, AXIS_TEXT, WALL, S-COL, S-BEAM-TEXT, S-SLAB-TEXT."""
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 4  # mm
    msp = doc.modelspace()

    for ly in ("AXIS", "AXIS_TEXT", "WALL", "S-COL", "S-BEAM-TEXT", "S-SLAB-TEXT"):
        if not doc.layers.has_entry(ly):
            doc.layers.add(ly)

    # 1. Grid lines (AXIS): X = 0, 6000, 12000; Y = 0, 4800
    x_axes = [("1", 0.0), ("2", 6000.0), ("3", 12000.0)]
    y_axes = [("A", 0.0), ("B", 4800.0)]

    for lbl, x in x_axes:
        msp.add_line((x, -1800.0), (x, 6600.0), dxfattribs={"layer": "AXIS"})
        # Bubbles at bottom & top
        for by in (-2200.0, 7000.0):
            msp.add_circle((x, by), radius=400.0, dxfattribs={"layer": "AXIS_TEXT"})
            msp.add_text(
                lbl,
                height=350.0,
                dxfattribs={"layer": "AXIS_TEXT", "insert": (x, by)},
            )

    for lbl, y in y_axes:
        msp.add_line((-1800.0, y), (13800.0, y), dxfattribs={"layer": "AXIS"})
        for bx in (-2200.0, 14200.0):
            msp.add_circle((bx, y), radius=400.0, dxfattribs={"layer": "AXIS_TEXT"})
            msp.add_text(
                lbl,
                height=350.0,
                dxfattribs={"layer": "AXIS_TEXT", "insert": (bx, y)},
            )

    # 2. Double-line walls (WALL, 200mm thick) along perimeter & center
    # Horizontal walls at Y=0 and Y=4800 (span X=250..5750 and X=6250..11750)
    for wy in (0.0, 4800.0):
        for sx0, sx1 in ((250.0, 5750.0), (6250.0, 11750.0)):
            msp.add_line((sx0, wy - 100.0), (sx1, wy - 100.0), dxfattribs={"layer": "WALL"})
            msp.add_line((sx0, wy + 100.0), (sx1, wy + 100.0), dxfattribs={"layer": "WALL"})

    # Vertical walls at X=0, X=6000, X=12000 (span Y=250..4550)
    for wx in (0.0, 6000.0, 12000.0):
        msp.add_line((wx - 100.0, 250.0), (wx - 100.0, 4550.0), dxfattribs={"layer": "WALL"})
        msp.add_line((wx + 100.0, 250.0), (wx + 100.0, 4550.0), dxfattribs={"layer": "WALL"})

    # Also add a block definition with an entity on WALL to verify block layer obfuscation
    blk = doc.blocks.new(name="WALL_DETAIL_BLK")
    blk.add_line((0.0, 0.0), (500.0, 0.0), dxfattribs={"layer": "WALL"})

    # 3. Square columns (S-COL, 500x500mm) at all 6 grid intersections
    for _, cx in x_axes:
        for _, cy in y_axes:
            pts = [
                (cx - 250.0, cy - 250.0),
                (cx + 250.0, cy - 250.0),
                (cx + 250.0, cy + 250.0),
                (cx - 250.0, cy + 250.0),
            ]
            msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": "S-COL"})

    # 4. Beam pingfa texts (S-BEAM-TEXT)
    beam_labels = [
        ("KL1(2) 300x600", (3000.0, 400.0)),
        ("KL2(2) 300x600", (9000.0, 400.0)),
        ("L1(1) 250x500", (3000.0, 4400.0)),
        ("WKL1(2) 300x650", (9000.0, 4400.0)),
    ]
    for txt, pos in beam_labels:
        msp.add_text(txt, height=250.0, dxfattribs={"layer": "S-BEAM-TEXT", "insert": pos})

    # 5. Slab thickness notes (S-SLAB-TEXT)
    slab_labels = [
        ("h=120", (3000.0, 2400.0)),
        ("H=150", (9000.0, 2400.0)),
        ("板厚120", (3000.0, 2000.0)),
        ("h=110", (9000.0, 2000.0)),
    ]
    for txt, pos in slab_labels:
        msp.add_text(txt, height=250.0, dxfattribs={"layer": "S-SLAB-TEXT", "insert": pos})

    path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(str(path))


def _compute_msp_bbox_mm(doc) -> list[float]:
    xs: list[float] = []
    ys: list[float] = []
    for ent in doc.modelspace():
        et = ent.dxftype()
        if et == "LINE":
            xs.extend([float(ent.dxf.start.x), float(ent.dxf.end.x)])
            ys.extend([float(ent.dxf.start.y), float(ent.dxf.end.y)])
        elif et == "CIRCLE":
            cx, cy = float(ent.dxf.center.x), float(ent.dxf.center.y)
            r = float(ent.dxf.radius)
            xs.extend([cx - r, cx + r])
            ys.extend([cy - r, cy + r])
        elif et == "LWPOLYLINE":
            for p in ent.get_points("xy"):
                xs.append(float(p[0]))
                ys.append(float(p[1]))
        elif et in ("TEXT", "MTEXT") and ent.dxf.hasattr("insert"):
            xs.append(float(ent.dxf.insert.x))
            ys.append(float(ent.dxf.insert.y))
    return [min(xs) - 500.0, min(ys) - 500.0, max(xs) + 500.0, max(ys) + 500.0]


# ---------------------------------------------------------------------------
# Test 1: Full Random-Layer Obfuscation + Offline Layer Role Recovery
# ---------------------------------------------------------------------------

def test_random_layer_obfuscation_and_offline_role_recovery(tmp_path: Path) -> None:
    src_dxf = tmp_path / "orig.dxf"
    obf_dxf = tmp_path / "obf.dxf"
    obf_dxf_2 = tmp_path / "obf_2.dxf"
    obf_preserve_dxf = tmp_path / "obf_preserve.dxf"
    _build_synthetic_arch_struct_dxf(src_dxf)

    # Full obfuscation (preserve_grid_layers=False)
    res1 = obfuscate_dxf_layers(src_dxf, obf_dxf, seed=42, preserve_grid_layers=False)
    res2 = obfuscate_dxf_layers(src_dxf, obf_dxf_2, seed=42, preserve_grid_layers=False)
    assert res1["obfuscated_count"] == 6
    assert res1["layer_map"] == res2["layer_map"]  # deterministic for same seed
    assert set(res1["layer_map"].keys()) == {"AXIS", "AXIS_TEXT", "WALL", "S-COL", "S-BEAM-TEXT", "S-SLAB-TEXT"}
    assert set(res1["layer_map"].values()) == {f"OBF_L{i:02d}" for i in range(1, 7)}
    for orig, obf in res1["layer_map"].items():
        assert res1["reverse_map"][obf] == orig

    # Verify zero original semantic layer names remain in modelspace, blocks, or layer table
    doc_obf = ezdxf.readfile(str(obf_dxf))
    table_layers = {ly.dxf.name for ly in doc_obf.layers}
    assert not (table_layers & set(res1["layer_map"].keys()))
    for ent in doc_obf.modelspace():
        assert ent.dxf.layer not in res1["layer_map"]
    blk_layers = {ent.dxf.layer for ent in doc_obf.blocks.get("WALL_DETAIL_BLK")}
    assert blk_layers == {res1["layer_map"]["WALL"]}

    # Verify preserve_grid_layers=True preserves AXIS and AXIS_TEXT
    res_pres = obfuscate_dxf_layers(src_dxf, obf_preserve_dxf, seed=42, preserve_grid_layers=True)
    assert "AXIS" not in res_pres["layer_map"]
    assert "AXIS_TEXT" not in res_pres["layer_map"]
    assert res_pres["obfuscated_count"] == 4

    # Extract purely geometric & textual profiles from obfuscated DXF (zero layer-name priors!)
    profiles = extract_layer_feature_profiles(obf_dxf)
    assert set(res1["reverse_map"].keys()).issubset(set(profiles.keys()))

    recovered = map_unknown_layers(profiles, mode="offline_deterministic")
    expected_orig_roles = {
        "AXIS": "grid_line",
        "AXIS_TEXT": "grid_bubble",
        "WALL": "wall",
        "S-COL": "column",
        "S-BEAM-TEXT": "beam_text",
        "S-SLAB-TEXT": "slab_text",
    }
    for orig_name, expected_role in expected_orig_roles.items():
        obf_name = res1["layer_map"][orig_name]
        assert recovered[obf_name] == expected_role, (
            f"Layer {orig_name} -> {obf_name}: expected {expected_role}, got {recovered[obf_name]} "
            f"(profile={profiles[obf_name]})"
        )

    # Also verify run_perturbation_stress_test wrapper (non-mutating, run_pipeline=False)
    case_dir = tmp_path / "synthetic_case"
    (case_dir / "input").mkdir(parents=True)
    _build_synthetic_arch_struct_dxf(case_dir / "input" / "architecture.dxf")
    (case_dir / "instruction.md").write_text("# Synthetic test case\n", encoding="utf-8")
    out_dir = tmp_path / "stress_out"

    stress_res = run_perturbation_stress_test(case_dir, out_dir, angle_deg=90.0, seed=42, run_pipeline=False)
    assert stress_res["obfuscation"]["architecture"]["recovery_accuracy"] == pytest.approx(1.0)
    assert stress_res["rotation"]["angle_deg"] == 90.0
    assert stress_res["rotation"]["architecture"]["entity_count"] > 0
    # Verify original case_dir was NOT mutated
    orig_doc_check = ezdxf.readfile(str(case_dir / "input" / "architecture.dxf"))
    assert orig_doc_check.layers.has_entry("WALL")


# ---------------------------------------------------------------------------
# Test 2: 90° & 180° Rigid Rotation Preserves Grid Alignment & Wall/Column Geometry
# ---------------------------------------------------------------------------

def test_rigid_rotation_90_180_preserves_grid_alignment_and_geometry(tmp_path: Path) -> None:
    src_dxf = tmp_path / "arch_0.dxf"
    _build_synthetic_arch_struct_dxf(src_dxf)

    spec = {
        "origin_axes": ["1", "A"],
        "pos_x_axes": ["1", "3"],
        "pos_y_axes": ["A", "B"],
        "spacings": [
            {"pair": "1-2", "dist_mm": 6000.0},
            {"pair": "2-3", "dist_mm": 6000.0},
            {"pair": "A-B", "dist_mm": 4800.0},
        ],
    }

    doc_0 = ezdxf.readfile(str(src_dxf))
    view_0 = {"view_id": "F1", "storey_name": "F1", "discipline": "arch", "bbox_mm": _compute_msp_bbox_mm(doc_0)}
    frame_0 = align_floor_view(doc_0, view_0, spec)
    walls_0, _ = detect_walls_in_view(doc_0, view_0, frame_0, z_bottom_mm=0.0, z_top_mm=3000.0)
    cols_0 = detect_columns_in_arch_view(doc_0, view_0, frame_0, z_bottom_mm=0.0, z_top_mm=3000.0, include_hatch=False)

    assert len(walls_0) >= 5
    assert len(cols_0) == 6

    def _sorted_centroids(elems: list[dict]) -> list[tuple[float, float]]:
        pts = []
        for e in elems:
            poly = np.asarray(e["profile_mm"], dtype=float)
            cx, cy = float(np.mean(poly[:, 0])), float(np.mean(poly[:, 1]))
            pts.append((round(cx, 2), round(cy, 2)))
        return sorted(pts)

    base_wall_c = _sorted_centroids(walls_0)
    base_col_c = _sorted_centroids(cols_0)

    for angle in (90.0, 180.0):
        rot_dxf = tmp_path / f"arch_rot_{int(angle)}.dxf"
        rot_info = rotate_dxf_plan(src_dxf, rot_dxf, angle_deg=angle)
        assert rot_info["angle_deg"] == angle
        assert rot_info["entity_count"] > 0

        doc_r = ezdxf.readfile(str(rot_dxf))
        view_r = {"view_id": "F1", "storey_name": "F1", "discipline": "arch", "bbox_mm": _compute_msp_bbox_mm(doc_r)}
        frame_r = align_floor_view(doc_r, view_r, spec)

        assert frame_r["det_r"] == pytest.approx(1.0, abs=1e-6)
        assert frame_r["p07_qc"]["passed"] is True
        assert frame_r["shared_axis_max_err_mm"] < 1.0
        for lbl, gx0 in frame_0["global_x_axes_mm"].items():
            assert abs(frame_r["global_x_axes_mm"][lbl] - gx0) < 1.0
        for lbl, gy0 in frame_0["global_y_axes_mm"].items():
            assert abs(frame_r["global_y_axes_mm"][lbl] - gy0) < 1.0

        walls_r, _ = detect_walls_in_view(doc_r, view_r, frame_r, z_bottom_mm=0.0, z_top_mm=3000.0)
        cols_r = detect_columns_in_arch_view(doc_r, view_r, frame_r, z_bottom_mm=0.0, z_top_mm=3000.0, include_hatch=False)

        assert len(walls_r) == len(walls_0)
        assert len(cols_r) == len(cols_0)

        rot_wall_c = _sorted_centroids(walls_r)
        rot_col_c = _sorted_centroids(cols_r)
        for (x0, y0), (xr, yr) in zip(base_wall_c, rot_wall_c):
            assert math.hypot(xr - x0, yr - y0) < 1.0
        for (x0, y0), (xr, yr) in zip(base_col_c, rot_col_c):
            assert math.hypot(xr - x0, yr - y0) < 1.0


# ---------------------------------------------------------------------------
# Test 3: `compare_v01` Targeted Fixes
# ---------------------------------------------------------------------------

def test_compare_v01_hungarian_cardinality_first_k7() -> None:
    """Fix 1: On a k=7 connected component, cardinality-7 (7 x ~0.55) MUST beat cardinality-6 (6 x 1.0)."""
    # Build 7 overlapping slabs R_0..R_6 along X with length 2000mm and step 930mm:
    # - Adjacent overlap = 1070mm -> all 7 shifted edges have F1 in [0.50, 0.60], sum ~3.84 (mean ~0.55)
    # - Non-adjacent overlap (step 1860mm) = 140mm -> F1 < 0.25 (no edge)
    # - P_0..P_5 coincide with R_0..R_5 (F1 = 1.0), and P_6 sits at [-930, 1070] overlapping ONLY R_0 (~0.55).
    # - With legacy base_w=2.0: 6*(2+1.0)=18.0 > 7*2.0+3.84=17.84 -> wrongly picks tp=6!
    # - With base_w=min(|P|,|R|)+1=8.0: 7*8.0+3.84=59.84 > 6*(8+1.0)=54.0 -> guarantees tp=7!
    step = 930.0
    length = 2000.0
    ref_meshes = [_make_box_mm(i * step, 0.0, 0.0, i * step + length, 2000.0, 120.0) for i in range(7)]
    pred_meshes = [_make_box_mm(i * step, 0.0, 0.0, i * step + length, 2000.0, 120.0) for i in range(6)]
    pred_meshes.append(_make_box_mm(-step, 0.0, 0.0, -step + length, 2000.0, 120.0))

    res = compute_instance_matching_50mm(pred_meshes, ref_meshes, tol_mm=50.0, match_f1_thresh=0.5)
    assert res["tp"] == 7
    assert res["fp"] == 0
    assert res["fn"] == 0
    assert res["instance_f1"] == pytest.approx(1.0, abs=0.01)


def test_compare_v01_topology_3c_zero_opening_identity() -> None:
    """Fix 2: Zero doors/windows with identical IfcRelVoidsElement count must score 100.0 (not capped at 0.5)."""
    slab_mesh = _make_box_mm(0.0, 0.0, 0.0, 4000.0, 3000.0, 120.0)
    inst = {
        "ifc_class": "IfcSlab",
        "predefined_type": "FLOOR",
        "category": "slab",
        "storey_name": "F1",
        "has_storey": True,
        "is_element_aggregate_child": False,
        "aggregate_parent_cat": None,
        "has_explicit_host": False,
        "z_min_mm": 0.0,
        "z_max_mm": 120.0,
        "z_center_mm": 60.0,
        "aabb_min": slab_mesh.bounds[0],
        "aabb_max": slab_mesh.bounds[1],
        "mesh": slab_mesh,
    }
    bundle = {
        "meshes_by_cat": {c: ([slab_mesh] if c == "slab" else []) for c in ALL_CATS},
        "instances_by_cat": {c: ([inst] if c == "slab" else []) for c in ALL_CATS},
        "storeys": [{"name": "F1", "elevation_mm": 0.0, "step_id": 1}],
        "topology_stats": {
            "total_eval_products": 1,
            "storey_assigned_count": 1,
            "storey_elevations_mm": [0.0],
            "aggregate_child_count": 0,
            "aggregate_parent_cats": [],
            "voids_count": 4,
            "fills_count": 0,
            "opening_count": 0,
            "opening_hosted_count": 0,
        },
    }
    per_cat = {
        c: {"involved": (c == "slab"), "f1": (1.0 if c == "slab" else None)}
        for c in ALL_CATS
    }
    axes = _compute_bim_edit_3axis(bundle, bundle, per_cat, approx_total_score_100=100.0)
    assert axes["topology_score"] == pytest.approx(100.0, abs=0.01)


def _make_bundle_inst(mesh: trimesh.Trimesh, cat: str, storey_name: str | None) -> dict:
    b = mesh.bounds
    return {
        "category": cat,
        "storey_name": storey_name,
        "z_min_mm": float(b[0, 2]),
        "z_max_mm": float(b[1, 2]),
        "z_center_mm": float(0.5 * (b[0, 2] + b[1, 2])),
        "mesh": mesh,
    }


def test_compare_v01_per_storey_roof_boundary_and_narrow_mezzanine() -> None:
    """Fix 3: Roof beams/slabs (`z_top == elev_RF`) stay in RF; narrow auxiliary storey doesn't steal F4."""
    # 3a. Roof-boundary test: F1(0), F2(3600), RF(7200)
    storeys_rf = [
        {"name": "F1", "elevation_mm": 0.0, "step_id": 1},
        {"name": "F2", "elevation_mm": 3600.0, "step_id": 2},
        {"name": "RF", "elevation_mm": 7200.0, "step_id": 3},
    ]
    w_f2 = _make_box_mm(0.0, 0.0, 3600.0, 4000.0, 200.0, 7200.0)
    beam_rf = _make_box_mm(0.0, 0.0, 6600.0, 4000.0, 300.0, 7200.0)  # z_top == 7200 == elev_RF
    slab_rf = _make_box_mm(0.0, 0.0, 7080.0, 4000.0, 3000.0, 7200.0)  # z_top == 7200 == elev_RF

    bundle_rf = {
        "storeys": storeys_rf,
        "instances_by_cat": {
            c: (
                [_make_bundle_inst(w_f2, "wall", "F2")] if c == "wall"
                else [_make_bundle_inst(beam_rf, "beam", "RF")] if c == "beam"
                else [_make_bundle_inst(slab_rf, "slab", "RF")] if c == "slab"
                else []
            )
            for c in ALL_CATS
        },
    }
    psf_rf = _compute_per_storey_f1(bundle_rf, bundle_rf, tol_mm=50.0)
    assert list(psf_rf.keys()) == ["F1", "F2", "RF"]
    assert psf_rf["RF"]["beam"] is not None and psf_rf["RF"]["beam"] > 0.95
    assert psf_rf["RF"]["slab"] is not None and psf_rf["RF"]["slab"] > 0.95
    assert psf_rf["F2"]["beam"] is None
    assert psf_rf["F2"]["slab"] is None
    assert psf_rf["F2"]["wall"] is not None and psf_rf["F2"]["wall"] > 0.95

    # 3b. Narrow auxiliary storey (< 500mm gap): F3(7200), F4(10800), 裙房顶(10860), F5(14400)
    storeys_narrow = [
        {"name": "F3", "elevation_mm": 7200.0, "step_id": 1},
        {"name": "F4", "elevation_mm": 10800.0, "step_id": 2},
        {"name": "裙房顶", "elevation_mm": 10860.0, "step_id": 3},
        {"name": "F5", "elevation_mm": 14400.0, "step_id": 4},
    ]
    w_f4_ref = _make_box_mm(0.0, 0.0, 10800.0, 4000.0, 200.0, 14400.0)
    w_f4_pred = _make_box_mm(0.0, 10.0, 10800.0, 4000.0, 210.0, 14400.0)
    ref_narrow = {
        "storeys": storeys_narrow,
        "instances_by_cat": {
            c: ([_make_bundle_inst(w_f4_ref, "wall", "F4")] if c == "wall" else [])
            for c in ALL_CATS
        },
    }
    pred_narrow = {
        "storeys": storeys_narrow,
        "instances_by_cat": {
            c: ([_make_bundle_inst(w_f4_pred, "wall", "F4")] if c == "wall" else [])
            for c in ALL_CATS
        },
    }
    psf_narrow = _compute_per_storey_f1(pred_narrow, ref_narrow, tol_mm=50.0)
    assert list(psf_narrow.keys()) == ["F3", "F4", "裙房顶", "F5"]
    assert psf_narrow["F4"]["wall"] is not None and psf_narrow["F4"]["wall"] > 0.95
    assert psf_narrow["裙房顶"]["wall"] is None
