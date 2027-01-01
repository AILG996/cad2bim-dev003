# -*- coding: utf-8 -*-
"""
Anti-regression & capability tests for:
- Handle-preserving fragmented baseline text stitching & legend/shaded drop-slab parsing;
- Stacked multi-storey elevation column binding for standard-floor slab plans;
- SurfaceRole arithmetic engine & `slab_scope_v1` pure-ID AI binding validator;
- Quoted-swatch legend HATCH (relaxed scale/layer) & shaded-drop area-conserving cutout;
- Beam-grid open-bay roof closure & independent top cap roof recovery (no blind lower copy);
- Stratified `audit_roof_partition_coverage`, `audit_bim_vs_cad_section_z`, and
  independent `<= 5 mm` local 40 mm drop-step verification.
"""

from __future__ import annotations

import ezdxf
import numpy as np
import pytest
from shapely.geometry import Polygon, box

from cad2bim.agent.contract_compiler import audit_roof_partition_coverage
from cad2bim.agent.section_z_audit import (
    audit_bim_vs_cad_section_z,
    audit_slab_z_and_local_steps_from_ifc,
)
from cad2bim.agent.slab_elevation_resolver import (
    SurfaceRole,
    build_slab_scope_packet,
    resolve_slab_zone_z,
    validate_slab_scope_response,
)
from cad2bim.elements.slab_detector import (
    _extract_legend_and_shaded_slab_zones,
    _resolve_storey_slab_thickness_and_plan,
    build_approx_slabs_from_walls,
)
from cad2bim.views.struct_splitter import (
    _resolve_stacked_storey_elev_column,
    parse_slab_thickness_specs,
)


def test_fragmented_baseline_stitch_and_shaded_drop_handles():
    fragments = [
        ("注：楼板厚度均为", 1000.0, 5000.0, "H1"),
        ("100mm", 3800.0, 5000.0, "H2"),
        ("，阴影部分的楼板标高降", 5400.0, 5000.0, "H3"),
        ("40mm", 9300.0, 5000.0, "H4"),
        ("。", 10700.0, 5000.0, "H5"),
    ]
    specs = parse_slab_thickness_specs(fragments)
    assert specs["primary_default_thickness_mm"] == 100.0
    assert specs["default_thickness_mm"] == 100.0
    assert specs["shaded_drop_mm"] == 40.0
    assert specs["shaded_drop_handles"] == ["H1", "H2", "H3", "H4", "H5"]


def test_quoted_legend_rules_do_not_pollute_primary_default_thickness():
    texts = [
        ("图中用“        ”标出的楼板，板厚200mm，配筋双层双向", 1000.0, 1000.0, "H_L1"),
        ("图中用“        ”标出的楼板，板顶标高为Hs-0.10；", 1000.0, 2000.0, "H_L2"),
        ("h=140", 5000.0, 8000.0, "H_P1"),
    ]
    specs = parse_slab_thickness_specs(texts)
    assert specs["primary_default_thickness_mm"] is None
    assert specs["default_thickness_mm"] == 140.0
    kinds = {r["kind"]: r for r in specs["legend_quoted_rules"]}
    assert kinds["local_thickness"]["thickness_mm"] == 200.0
    assert kinds["drop_offset"]["drop_mm"] == 100.0

    # When sibling plan has explicit primary_default=120mm, resolver prefers 120mm over local h=140
    struct_info = {
        "slab_plans": [
            {"view_id": "P_LOCAL", "target_storey_ids": ["F2"], "titles": ["二层板配筋图"], "slab_thickness_specs": specs},
            {
                "view_id": "P_MAIN",
                "target_storey_ids": ["F2"],
                "titles": ["二层结构平面布置图"],
                "slab_thickness_specs": parse_slab_thickness_specs([("4、图中未注明板厚均为120mm。", 0.0, 0.0, "H_M1")]),
            },
        ]
    }
    thk, _, matched = _resolve_storey_slab_thickness_and_plan(struct_info, "F2", 120.0)
    assert thk == 120.0
    assert matched["view_id"] == "P_MAIN"


def test_stacked_storey_elevation_column_resolves_standard_floors():
    arch_storeys = [
        {"storey_id": "F1", "elevation_mm": 0.0},
        {"storey_id": "F2", "elevation_mm": 5100.0},
        {"storey_id": "F3", "elevation_mm": 9000.0},
        {"storey_id": "F4", "elevation_mm": 12900.0},
        {"storey_id": "F5", "elevation_mm": 16800.0},
        {"storey_id": "F6", "elevation_mm": 20700.0},
        {"storey_id": "F7", "elevation_mm": 24600.0},
    ]
    in_frame = [
        (86147.0, 1563.0, "24.550"),
        (86147.0, 880.5, "20.650"),
        (86207.0, 198.0, "16.750"),
        (86207.0, -484.5, "12.850"),
        (86537.0, -1167.0, "8.950"),
        (73845.0, -935.0, "标准层楼板结构平面图"),
    ]
    sids, ev_map = _resolve_stacked_storey_elev_column(in_frame, arch_storeys)
    assert sids == ["F3", "F4", "F5", "F6", "F7"]
    assert ev_map == {
        "F3": 8950.0,
        "F4": 12850.0,
        "F5": 16750.0,
        "F6": 20650.0,
        "F7": 24550.0,
    }


def test_surface_role_arithmetic_and_guards():
    # 1. Standard 40 mm drop on structural top: both top and bottom shift by 40 mm
    r_drop = resolve_slab_zone_z(
        base_z_mm=8950.0,
        base_role=SurfaceRole.STRUCTURAL_TOP,
        default_thickness_mm=100.0,
        drop_offset_mm=40.0,
    )
    assert r_drop["ok"] is True
    assert r_drop["z_top_mm"] == 8910.0
    assert r_drop["z_bottom_mm"] == 8810.0
    assert r_drop["effective_drop_mm"] == 40.0

    # 2. Local thickening: top stays fixed, only bottom drops
    r_thk = resolve_slab_zone_z(
        base_z_mm=10500.0,
        base_role=SurfaceRole.STRUCTURAL_TOP,
        default_thickness_mm=120.0,
        local_thickness_mm=200.0,
    )
    assert r_thk["ok"] is True
    assert r_thk["z_top_mm"] == 10500.0
    assert r_thk["z_bottom_mm"] == 10300.0
    assert r_thk["effective_drop_mm"] == 0.0

    # 3. Block applying structural drop directly to ARCH_FINISH without verified finish diff
    r_bad_datum = resolve_slab_zone_z(
        base_z_mm=7200.0,
        base_role=SurfaceRole.ARCH_FINISH,
        default_thickness_mm=120.0,
        drop_offset_mm=100.0,
    )
    assert r_bad_datum["ok"] is False
    assert r_bad_datum["status"] == "datum_conflict"

    # 4. Block inconsistent absolute + relative drop (no double deduction)
    r_conflict = resolve_slab_zone_z(
        base_z_mm=7100.0,
        base_role=SurfaceRole.STRUCTURAL_TOP,
        default_thickness_mm=120.0,
        drop_offset_mm=100.0,
        absolute_z_top_mm=7100.0,
    )
    assert r_conflict["ok"] is False
    assert r_conflict["status"] == "elevation_conflict"


def test_slab_scope_v1_protocol_validation():
    pkt = build_slab_scope_packet(
        packet_id="PK-SLAB-01",
        storey_id="F3",
        plans=[{"id": "VIEW-F3", "label": "三层结构平面布置图"}],
        region_sets=[{"id": "HATCH-GRP-1", "pattern_name": "ANSI31", "area_m2": 51.3}],
        base_levels=[{"id": "LVL-F3", "role": "STRUCTURAL_TOP", "value_mm": 7100.0}],
        offset_rules=[{"id": "NOTE-DROP-100", "value_mm": 100.0, "text": "Hs-0.10"}],
        thickness_rules=[{"id": "NOTE-THK-120", "value_mm": 120.0, "text": "120mm"}],
    )
    ok_res = validate_slab_scope_response(
        pkt,
        {
            "packet_id": "PK-SLAB-01",
            "decision": "link",
            "bindings": {
                "plan": "VIEW-F3",
                "region_set": "HATCH-GRP-1",
                "surface_role": "STRUCTURAL_TOP",
                "base_level": "LVL-F3",
                "offset_rule": "NOTE-DROP-100",
                "thickness_rule": "NOTE-THK-120",
            },
        },
    )
    assert ok_res["ok"] is True
    assert ok_res["status"] == "verified_link"
    assert ok_res["resolved_z"]["z_top_mm"] == 7000.0
    assert ok_res["resolved_z"]["z_bottom_mm"] == 6880.0

    # Reject invented ID & forbidden geometry key
    bad_id = validate_slab_scope_response(
        pkt,
        {
            "packet_id": "PK-SLAB-01",
            "decision": "link",
            "bindings": {
                "plan": "VIEW-F3",
                "region_set": "INVENTED-GRP",
                "surface_role": "STRUCTURAL_TOP",
            },
        },
    )
    assert bad_id["ok"] is False
    assert bad_id["status"] == "reject_unwhitelisted_id"

    bad_geo = validate_slab_scope_response(
        pkt,
        {
            "packet_id": "PK-SLAB-01",
            "decision": "link",
            "bindings": {"plan": "VIEW-F3", "profile_mm": [[0, 0], [1, 0], [1, 1]]},
        },
    )
    assert bad_geo["ok"] is False
    assert bad_geo["status"] == "reject_forbidden_geometry"

    bad_key = validate_slab_scope_response(
        pkt,
        {
            "packet_id": "PK-SLAB-01",
            "decision": "link",
            "bindings": {"plan": "VIEW-F3", "z_top_mm": 7000.0},
        },
    )
    assert bad_key["ok"] is False
    assert bad_key["status"] == "reject_binding_keys"


def test_legend_swatch_relaxed_scale_hatch_extraction():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # Small legend swatch inside quoted note (scale=20, layer=0S-S-RF)
    h_leg = msp.add_hatch(dxfattribs={"layer": "0S-S-RF"})
    h_leg.set_pattern_fill("ANSI31", scale=20.0, angle=0.0)
    h_leg.paths.add_polyline_path([(1800, 1000), (2500, 1000), (2500, 1300), (1800, 1300)], is_closed=True)
    # In-plan drop slab hatch (scale=40, DIFFERENT layer=0S-S-HATCH!)
    h_plan = msp.add_hatch(dxfattribs={"layer": "0S-S-HATCH"})
    h_plan.set_pattern_fill("ANSI31", scale=40.0, angle=0.0)
    h_plan.paths.add_polyline_path([(2000, 4000), (8000, 4000), (8000, 9000), (2000, 9000)], is_closed=True)

    specs = parse_slab_thickness_specs([
        ("图中用“        ”标出的楼板，板顶标高为Hs-0.10；", 500.0, 1100.0, "NOTE1"),
    ])
    slab_plan = {
        "view_id": "ST-F3",
        "bbox_mm": [0.0, 0.0, 20000.0, 20000.0],
        "frame": {"transform_2d": np.eye(3).tolist()},
        "slab_thickness_specs": specs,
    }
    host_geom = box(0.0, 3000.0, 15000.0, 15000.0)
    zones = _extract_legend_and_shaded_slab_zones(
        doc,
        [slab_plan],
        host_geom,
        storey_id="F3",
        base_z_top_mm=7100.0,
        base_role=SurfaceRole.STRUCTURAL_TOP,
        slab_thk_mm=120.0,
    )
    assert len(zones) == 1
    assert zones[0]["z_top_mm"] == 7000.0
    assert zones[0]["thickness_mm"] == 120.0
    assert zones[0]["source_type"] == "struct_legend_drop_slab"
    assert abs(zones[0]["polygon"].area - 30_000_000.0) < 10.0


def test_independent_beam_grid_cap_roof_no_blind_lower_copy():
    # Lower storey M1: 40m x 20m = 800 m2
    # Upper cap RF: dedicated 4 beams framing only a 10m x 8m = 80 m2 penthouse!
    def _rect(x0, y0, x1, y1):
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    walls_by_storey = {
        "M1": [
            {"element_id": "W1", "profile_mm": _rect(0, 0, 40000, 200), "z_bottom_mm": 28450, "z_top_mm": 31950, "provenance": {"handles": ["W1"]}},
            {"element_id": "W2", "profile_mm": _rect(0, 19800, 40000, 20000), "z_bottom_mm": 28450, "z_top_mm": 31950, "provenance": {"handles": ["W2"]}},
            {"element_id": "W3", "profile_mm": _rect(0, 0, 200, 20000), "z_bottom_mm": 28450, "z_top_mm": 31950, "provenance": {"handles": ["W3"]}},
            {"element_id": "W4", "profile_mm": _rect(39800, 0, 40000, 20000), "z_bottom_mm": 28450, "z_top_mm": 31950, "provenance": {"handles": ["W4"]}},
        ],
    }
    beams_by_storey = {
        "RF": [
            {"element_id": "B1", "category": "beam", "storey_id": "RF", "profile_mm": _rect(10000, 0, 20000, 250), "z_bottom_mm": 31350, "z_top_mm": 31950, "provenance": {"handles": ["B1"]}},
            {"element_id": "B2", "category": "beam", "storey_id": "RF", "profile_mm": _rect(10000, 7750, 20000, 8000), "z_bottom_mm": 31350, "z_top_mm": 31950, "provenance": {"handles": ["B2"]}},
            {"element_id": "B3", "category": "beam", "storey_id": "RF", "profile_mm": _rect(10000, 0, 10250, 8000), "z_bottom_mm": 31350, "z_top_mm": 31950, "provenance": {"handles": ["B3"]}},
            {"element_id": "B4", "category": "beam", "storey_id": "RF", "profile_mm": _rect(19750, 0, 20000, 8000), "z_bottom_mm": 31350, "z_top_mm": 31950, "provenance": {"handles": ["B4"]}},
        ]
    }
    storey_elev_map = {
        "M1": {
            "storey_name": "机房层",
            "z_bottom_mm": 28500.0,
            "z_top_mm": 32400.0,
            "struct_top_z_mm": 28450.0,
            "struct_level_fallback": False,
            "add_top_cap_slab": True,
            "cap_storey_id": "RF",
            "cap_storey_name": "屋顶层",
            "cap_struct_top_z_mm": 31950.0,
            "cap_struct_level_fallback": False,
        }
    }
    slabs = build_approx_slabs_from_walls(
        walls_by_storey,
        storey_elev_map,
        slab_thickness_mm=120.0,
        beams_by_storey=beams_by_storey,
        polygonize_slabs=False,
    )
    cap_slabs = [s for s in slabs if s.get("predefined_type") == "ROOF"]
    assert len(cap_slabs) == 1
    cap_area_m2 = Polygon(cap_slabs[0]["profile_mm"]).area / 1e6
    # Must match the ~80 m2 RF beam grid, NOT copy the 800 m2 M1 slab!
    assert 75.0 <= cap_area_m2 <= 85.0
    assert cap_slabs[0]["provenance"]["source_type"] == "struct_beam_grid_roof_cap"


def test_full_footprint_cap_roof_preserves_cantilever_eaves():
    def _rect(x0, y0, x1, y1):
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    # Lower storey F3: 20m x 10m = 200 m2 (includes 2m cantilever overhang on right)
    walls_by_storey = {
        "F3": [
            {"element_id": "W1", "profile_mm": _rect(0, 0, 20000, 200), "z_bottom_mm": 7100, "z_top_mm": 10500, "provenance": {"handles": ["W1"]}},
            {"element_id": "W2", "profile_mm": _rect(0, 9800, 20000, 10000), "z_bottom_mm": 7100, "z_top_mm": 10500, "provenance": {"handles": ["W2"]}},
            {"element_id": "W3", "profile_mm": _rect(0, 0, 200, 10000), "z_bottom_mm": 7100, "z_top_mm": 10500, "provenance": {"handles": ["W3"]}},
            {"element_id": "W4", "profile_mm": _rect(19800, 0, 20000, 10000), "z_bottom_mm": 7100, "z_top_mm": 10500, "provenance": {"handles": ["W4"]}},
        ],
    }
    # Attic beams cover 17m x 10m = 170 m2 (85% >= 65% of F3), leaving 3m cantilever eave without perimeter beam
    beams_by_storey = {
        "ATTIC": [
            {"element_id": "B1", "category": "beam", "storey_id": "ATTIC", "profile_mm": _rect(0, 0, 17000, 250), "z_bottom_mm": 10000, "z_top_mm": 10500, "provenance": {"handles": ["B1"]}},
            {"element_id": "B2", "category": "beam", "storey_id": "ATTIC", "profile_mm": _rect(0, 9750, 17000, 10000), "z_bottom_mm": 10000, "z_top_mm": 10500, "provenance": {"handles": ["B2"]}},
            {"element_id": "B3", "category": "beam", "storey_id": "ATTIC", "profile_mm": _rect(0, 0, 250, 10000), "z_bottom_mm": 10000, "z_top_mm": 10500, "provenance": {"handles": ["B3"]}},
            {"element_id": "B4", "category": "beam", "storey_id": "ATTIC", "profile_mm": _rect(16750, 0, 17000, 10000), "z_bottom_mm": 10000, "z_top_mm": 10500, "provenance": {"handles": ["B4"]}},
        ]
    }
    storey_elev_map = {
        "F3": {
            "storey_name": "三层",
            "z_bottom_mm": 7200.0,
            "z_top_mm": 10500.0,
            "struct_top_z_mm": 7100.0,
            "struct_level_fallback": False,
            "add_top_cap_slab": True,
            "cap_storey_id": "ATTIC",
            "cap_storey_name": "闷顶层",
            "cap_struct_top_z_mm": 10500.0,
            "cap_struct_level_fallback": False,
        }
    }
    slabs = build_approx_slabs_from_walls(
        walls_by_storey,
        storey_elev_map,
        slab_thickness_mm=120.0,
        beams_by_storey=beams_by_storey,
        polygonize_slabs=False,
    )
    cap_slabs = [s for s in slabs if s.get("predefined_type") == "ROOF"]
    assert len(cap_slabs) == 1
    cap_area_m2 = Polygon(cap_slabs[0]["profile_mm"]).area / 1e6
    # Must preserve full ~200 m2 including cantilevered eaves
    assert 195.0 <= cap_area_m2 <= 205.0
    assert cap_slabs[0]["provenance"]["source_type"] == "struct_beam_grid_roof_cap_with_eaves"


def test_stratified_roof_coverage_section_z_and_40mm_local_step_audit():
    def _rect(x0, y0, x1, y1):
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    storeys = [
        {"storey_id": "F3", "elevation_mm": 9000.0},
        {"storey_id": "F7", "elevation_mm": 24600.0},
        {"storey_id": "M1", "elevation_mm": 28500.0},
        {"storey_id": "RF", "elevation_mm": 32400.0},
    ]
    elements = [
        # F3 main slab with 40 mm drop cutout
        {
            "element_id": "S-F3-FLOOR",
            "category": "slab",
            "ifc_class": "IfcSlab",
            "predefined_type": "FLOOR",
            "storey_id": "F3",
            "profile_mm": _rect(0, 0, 20000, 10000),
            "holes_mm": [_rect(2000, 2000, 6000, 6000)],
            "z_bottom_mm": 8850.0,
            "z_top_mm": 8950.0,
            "provenance": {"source_type": "beam_col_polygonize_slab"},
        },
        {
            "element_id": "S-F3-SHADED-DROP-1",
            "category": "slab",
            "ifc_class": "IfcSlab",
            "predefined_type": "FLOOR",
            "storey_id": "F3",
            "profile_mm": _rect(2000, 2000, 6000, 6000),
            "z_bottom_mm": 8810.0,
            "z_top_mm": 8910.0,
            "provenance": {"source_type": "struct_shaded_drop_slab", "effective_drop_mm": 40.0},
        },
        # F7 floor + M1 full roof cover @ 28450 + small RF penthouse @ 31950 + low podium @ 13550
        {
            "element_id": "S-F7-FLOOR",
            "category": "slab",
            "ifc_class": "IfcSlab",
            "predefined_type": "FLOOR",
            "storey_id": "F7",
            "profile_mm": _rect(0, 0, 20000, 10000),
            "z_bottom_mm": 24450.0,
            "z_top_mm": 24550.0,
            "provenance": {"source_type": "beam_col_polygonize_slab"},
        },
        {
            "element_id": "S-M1-FLOOR",
            "category": "slab",
            "ifc_class": "IfcSlab",
            "predefined_type": "FLOOR",
            "storey_id": "M1",
            "profile_mm": _rect(0, 0, 20000, 10000),
            "z_bottom_mm": 28350.0,
            "z_top_mm": 28450.0,
            "provenance": {"source_type": "beam_col_polygonize_slab"},
        },
        {
            "element_id": "S-M1-CAP",
            "category": "slab",
            "ifc_class": "IfcSlab",
            "predefined_type": "ROOF",
            "storey_id": "RF",
            "profile_mm": _rect(5000, 0, 12000, 6000),
            "z_bottom_mm": 31830.0,
            "z_top_mm": 31950.0,
            "provenance": {"source_type": "struct_beam_grid_roof_cap"},
        },
        {
            "element_id": "S-F2-SETBACK",
            "category": "slab",
            "ifc_class": "IfcSlab",
            "predefined_type": "ROOF",
            "storey_id": "F4",
            "profile_mm": _rect(0, 10000, 20000, 25000),
            "z_bottom_mm": 13450.0,
            "z_top_mm": 13550.0,
            "provenance": {"source_type": "setback_podium_roof"},
        },
    ]

    cov = audit_roof_partition_coverage(elements, storeys)
    assert cov["status"] == "ok"
    assert cov["coverage_ratio"] == 1.0
    assert cov["excess_ratio"] == 0.0  # low podium at 13550 must not pollute top-tower excess!
    assert len(cov["elevation_tiers"]) == 3  # 13550, 28450, 31950

    step_rep = audit_slab_z_and_local_steps_from_ifc(elements, step_tol_mm=5.0)
    assert step_rep["drop_zone_count"] == 1
    assert step_rep["drop_zone_passed_count"] == 1
    assert step_rep["local_step_recovery_rate"] == 1.0
    assert step_rep["verified_drop_area_m2"] == 16.0

    sec_rep = audit_bim_vs_cad_section_z(
        elements,
        {
            "F3": {"struct_top_z_mm": 8950.0, "struct_level_fallback": False},
            "F7": {"struct_top_z_mm": 24550.0, "struct_level_fallback": False},
            "M1": {"struct_top_z_mm": 28450.0, "struct_level_fallback": False},
        },
    )
    assert sec_rep["passed"] is True
    assert sec_rep["anomaly_count"] == 0


# ---------------------------------------------------------------------------
# Stage V0 Task A: review_slab_scope_packet contract & MultiProviderClient tests
# ---------------------------------------------------------------------------

def _make_sample_slab_packet() -> dict:
    return build_slab_scope_packet(
        packet_id="PK-SLAB-V0",
        storey_id="F3",
        plans=[{"id": "VIEW-F3", "label": "三层结构平面布置图"}],
        region_sets=[{"id": "HATCH-GRP-1", "pattern_name": "ANSI31", "area_m2": 51.3}],
        base_levels=[{"id": "LVL-F3", "role": "STRUCTURAL_TOP", "value_mm": 7100.0}],
        offset_rules=[{"id": "NOTE-DROP-100", "value_mm": 100.0, "text": "Hs-0.10"}],
        thickness_rules=[{"id": "NOTE-THK-120", "value_mm": 120.0, "text": "120mm"}],
    )


def _fake_png(tag: bytes = b"A") -> bytes:
    return b"\x89PNG\r\n\x1a\n" + b"\x00" * 32 + tag


def test_review_slab_scope_packet_exact_multiprovider_signature_and_all_guards():
    import inspect
    import json
    from typing import Any

    from cad2bim.agent.disambiguator import MultiProviderClient, ProviderConfig
    from cad2bim.agent.slab_elevation_resolver import (
        SLAB_SCOPE_SYSTEM_PROMPT,
        review_slab_scope_packet,
    )

    class _ExactFakeMultiProviderClient:
        """Fake client matching MultiProviderClient.complete_json signature & envelope verbatim."""

        def __init__(self, mode: str = "openai_compatible", handler=None) -> None:
            self.mode = mode
            self.call_history: list[dict[str, Any]] = []
            self.last_meta: dict[str, Any] = {}
            self.seen_calls: list[dict[str, Any]] = []
            self._handler = handler

        def complete_json(
            self,
            system_prompt: str,
            user_prompt: str,
            *,
            images: list[str | bytes] | None = None,
            role: str = "default",
            timeout_s: float = 30.0,
            allow_image_fallback: bool | None = None,
        ) -> dict[str, Any]:
            self.seen_calls.append({
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "images": images,
                "role": role,
                "timeout_s": timeout_s,
                "allow_image_fallback": allow_image_fallback,
            })
            return self._handler(self, system_prompt, user_prompt, images, role, timeout_s)

    # Verify EXACT parameter names, kinds, and defaults against MultiProviderClient.complete_json
    real_sig = inspect.signature(MultiProviderClient.complete_json)
    fake_sig = inspect.signature(_ExactFakeMultiProviderClient.complete_json)
    assert [(p.name, p.kind, p.default) for p in fake_sig.parameters.values()] == [
        (p.name, p.kind, p.default) for p in real_sig.parameters.values()
    ]

    pkt = _make_sample_slab_packet()
    pkt_dirty = {**pkt, "answer": "leak", "expected_ids": {"plan": "VIEW-F3"}}
    p_png, l_png, s_png = _fake_png(b"PLAN"), _fake_png(b"LEGEND"), _fake_png(b"SECTION")
    sample_usage = {"prompt_tokens": 110, "completion_tokens": 35, "total_tokens": 145}

    def _ok_handler(data_payload: Any, *, has_images: bool = True, img_count_override: int | None = None, role_override: str | None = None, ok_flag: bool = True, reason: str = "ok"):
        def _fn(self, system_prompt, user_prompt, images, role, timeout_s):
            img_n = len(images) if images else 0
            ev = {
                "role": role_override if role_override is not None else role,
                "provider_used": "mock_vlm" if ok_flag else None,
                "model_used": "mock-vl-72b" if ok_flag else None,
                "latency_ms": 42.5,
                "fallback_used": False,
                "has_images": has_images,
                "image_count": img_count_override if img_count_override is not None else img_n,
                "ok": ok_flag,
                "usage": sample_usage if ok_flag else None,
            }
            self.call_history.append(ev)
            meta = {
                "ok": ok_flag,
                "abstained": not ok_flag,
                "reason": reason,
                "data": data_payload,
                "provider_used": ev["provider_used"],
                "model_used": ev["model_used"],
                "latency_ms": 42.5,
                "fallback_used": False,
                "attempts": [],
                "usage": ev["usage"],
            }
            self.last_meta = {k: v for k, v in meta.items() if k != "data"}
            return meta
        return _fn

    # 1. Valid `link` (2 images) + verify prompt order, forbidden key scrubbing, unwrapped data, metadata
    valid_link_data = {
        "packet_id": "PK-SLAB-V0",
        "decision": "link",
        "bindings": {
            "plan": "VIEW-F3",
            "region_set": "HATCH-GRP-1",
            "surface_role": "STRUCTURAL_TOP",
            "base_level": "LVL-F3",
            "offset_rule": "NOTE-DROP-100",
            "thickness_rule": "NOTE-THK-120",
        },
    }
    c_link = _ExactFakeMultiProviderClient(handler=_ok_handler(valid_link_data))
    res_link = review_slab_scope_packet(c_link, pkt_dirty, plan_png=p_png, legend_png=l_png)
    assert res_link["status"] == "verified_link"
    assert res_link["decision"] == "link"
    assert res_link["committed"] is False
    assert res_link["resolved_z"]["z_top_mm"] == 7000.0
    assert res_link["resolved_z"]["z_bottom_mm"] == 6880.0
    assert res_link["model_used"] == "mock-vl-72b"
    assert res_link["provider_used"] == "mock_vlm"
    assert res_link["latency_ms"] == 42.5
    assert res_link["tokens"] == sample_usage
    assert len(res_link["images_sha256"]) == 2
    assert c_link.seen_calls[0]["system_prompt"] == SLAB_SCOPE_SYSTEM_PROMPT
    assert c_link.seen_calls[0]["role"] == "vision"
    assert c_link.seen_calls[0]["images"] == [p_png, l_png]
    parsed_user = json.loads(c_link.seen_calls[0]["user_prompt"])
    assert "answer" not in parsed_user and "expected_ids" not in parsed_user

    # 1b. Valid `link` with optional 3rd section PNG
    c_link3 = _ExactFakeMultiProviderClient(handler=_ok_handler(valid_link_data))
    res_link3 = review_slab_scope_packet(c_link3, pkt, plan_png=p_png, legend_png=l_png, section_png=s_png)
    assert res_link3["status"] == "verified_link"
    assert len(res_link3["images_sha256"]) == 3
    assert len(c_link3.seen_calls[0]["images"]) == 3

    # 2. Valid `requery`
    c_req = _ExactFakeMultiProviderClient(handler=_ok_handler({"packet_id": "PK-SLAB-V0", "decision": "requery", "bindings": {}}))
    res_req = review_slab_scope_packet(c_req, pkt, plan_png=p_png, legend_png=l_png)
    assert res_req["status"] == "requery"
    assert res_req["decision"] == "requery"
    assert res_req["bindings"] == {}
    assert res_req["model_used"] == "mock-vl-72b"

    # 3. Valid `abstain`
    c_abs = _ExactFakeMultiProviderClient(handler=_ok_handler({"packet_id": "PK-SLAB-V0", "decision": "abstain", "bindings": {}}))
    res_abs = review_slab_scope_packet(c_abs, pkt, plan_png=p_png, legend_png=l_png)
    assert res_abs["status"] == "abstain"
    assert res_abs["decision"] == "abstain"
    assert res_abs["bindings"] == {}

    # 4. Empty `{}` and `None` data
    c_none = _ExactFakeMultiProviderClient(handler=_ok_handler(None))
    res_none = review_slab_scope_packet(c_none, pkt, plan_png=p_png, legend_png=l_png)
    assert res_none["status"] == "reject_format"
    assert res_none["decision"] == "abstain"
    assert res_none["bindings"] == {}

    c_empty = _ExactFakeMultiProviderClient(handler=_ok_handler({}))
    res_empty = review_slab_scope_packet(c_empty, pkt, plan_png=p_png, legend_png=l_png)
    assert res_empty["status"] == "reject_keys"
    assert res_empty["decision"] == "abstain"

    # 5. Extra top-level keys
    c_extra = _ExactFakeMultiProviderClient(handler=_ok_handler({**valid_link_data, "extra_num": 7000}))
    res_extra = review_slab_scope_packet(c_extra, pkt, plan_png=p_png, legend_png=l_png)
    assert res_extra["status"] == "reject_keys"
    assert res_extra["bindings"] == {}

    # 6. Forged / unwhitelisted ID
    bad_id_data = {
        "packet_id": "PK-SLAB-V0",
        "decision": "link",
        "bindings": {"plan": "VIEW-F3", "region_set": "FORGED-REGION-999", "surface_role": "STRUCTURAL_TOP"},
    }
    res_forged = review_slab_scope_packet(
        _ExactFakeMultiProviderClient(handler=_ok_handler(bad_id_data)),
        pkt,
        plan_png=p_png,
        legend_png=l_png,
    )
    assert res_forged["status"] == "reject_unwhitelisted_id"
    assert res_forged["bindings"] == {}

    # 7. Forbidden geometry key & forbidden code snippet
    geo_data = {
        "packet_id": "PK-SLAB-V0",
        "decision": "link",
        "bindings": {"plan": "VIEW-F3", "profile_mm": [[0, 0], [1, 0], [1, 1]]},
    }
    res_geo = review_slab_scope_packet(
        _ExactFakeMultiProviderClient(handler=_ok_handler(geo_data)),
        pkt,
        plan_png=p_png,
        legend_png=l_png,
    )
    assert res_geo["status"] == "reject_forbidden_geometry"

    code_data = {
        "packet_id": "PK-SLAB-V0",
        "decision": "link",
        "bindings": {"plan": "import ifcopenshell"},
    }
    res_code = review_slab_scope_packet(
        _ExactFakeMultiProviderClient(handler=_ok_handler(code_data)),
        pkt,
        plan_png=p_png,
        legend_png=l_png,
    )
    assert res_code["status"] == "reject_forbidden_code"

    # 8. Invalid PNG bytes (plan, legend, or section)
    assert review_slab_scope_packet(c_link, pkt, plan_png=b"not-a-png", legend_png=l_png)["status"] == "invalid_png"
    assert review_slab_scope_packet(c_link, pkt, plan_png=p_png, legend_png=b"bad")["status"] == "invalid_png"
    assert review_slab_scope_packet(c_link, pkt, plan_png=p_png, legend_png=l_png, section_png=b"")["status"] == "invalid_png"

    # 9. `ok=False` envelope and direct transport timeout exception
    c_fail_env = _ExactFakeMultiProviderClient(
        handler=_ok_handler(None, ok_flag=False, reason="vision_provider_failed_no_cross_provider_fallback")
    )
    res_fail_env = review_slab_scope_packet(c_fail_env, pkt, plan_png=p_png, legend_png=l_png)
    assert res_fail_env["status"] == "vision_channel_unverified"
    assert res_fail_env["decision"] == "abstain"
    assert res_fail_env["committed"] is False
    assert "vision_provider_failed" in (res_fail_env["reason"] or "")

    def _raise_timeout(*_args, **_kwargs):
        raise TimeoutError("simulated socket timeout")

    c_timeout = _ExactFakeMultiProviderClient(handler=_raise_timeout)
    res_timeout = review_slab_scope_packet(c_timeout, pkt, plan_png=p_png, legend_png=l_png)
    assert res_timeout["status"] == "transport_exception"
    assert res_timeout["decision"] == "abstain"
    assert res_timeout["reason"] == "transport_exception:TimeoutError"
    assert res_timeout["committed"] is False

    # 10. Visual channel guard: missing `has_images=True`, wrong `image_count`, wrong `role`
    for bad_kw in (
        {"has_images": False},
        {"img_count_override": 1},
        {"role_override": "text"},
    ):
        c_spoof = _ExactFakeMultiProviderClient(handler=_ok_handler(valid_link_data, **bad_kw))
        r_spoof = review_slab_scope_packet(c_spoof, pkt, plan_png=p_png, legend_png=l_png)
        assert r_spoof["status"] == "vision_channel_unverified"
        assert r_spoof["decision"] == "abstain"
        assert r_spoof["bindings"] == {}

    # 11. Offline mode (`mode="offline_deterministic"` and `client=None`)
    c_offline = _ExactFakeMultiProviderClient(mode="offline_deterministic", handler=_raise_timeout)
    r_off1 = review_slab_scope_packet(c_offline, pkt, plan_png=p_png, legend_png=l_png)
    r_off2 = review_slab_scope_packet(None, pkt, plan_png=p_png, legend_png=l_png)
    assert r_off1["status"] == "offline_skipped" and r_off1["decision"] == "abstain"
    assert r_off2["status"] == "offline_skipped" and r_off2["decision"] == "abstain"
    assert c_offline.seen_calls == []

    # 12. Real MultiProviderClient roundtrip with mocked HTTP transport (end-to-end wire check!)
    def _mock_tx(req, _timeout_s):
        body = json.loads(req.data.decode("utf-8"))
        assert body["messages"][0]["content"] == SLAB_SCOPE_SYSTEM_PROMPT
        content_blocks = body["messages"][1]["content"]
        assert isinstance(content_blocks, list)
        img_blocks = [b for b in content_blocks if b.get("type") == "image_url"]
        assert len(img_blocks) == 2
        return (
            200,
            json.dumps({
                "choices": [{"message": {"content": json.dumps(valid_link_data, ensure_ascii=False)}}],
                "usage": sample_usage,
            }),
        )

    real_client = MultiProviderClient(
        providers=[ProviderConfig(name="local", base_url="https://mock.invalid/v1", model="real-mock-vl")],
        transport=_mock_tx,
        env={},
    )
    r_real = review_slab_scope_packet(real_client, pkt, plan_png=p_png, legend_png=l_png)
    assert r_real["status"] == "verified_link"
    assert r_real["decision"] == "link"
    assert r_real["resolved_z"]["z_top_mm"] == 7000.0
    assert r_real["model_used"] == "real-mock-vl"
    assert r_real["provider_used"] == "local"
    assert r_real["tokens"] == sample_usage
    assert real_client.telemetry_counters()["vision_calls"] == 1
    assert real_client.telemetry_counters()["http_attempts"] == 1


# ---------------------------------------------------------------------------
# Stage V0 Task B: transaction_id, unified telemetry reconciliation, & blind weak-only skip
# ---------------------------------------------------------------------------

def test_unified_ai_telemetry_reconciliation_and_deduplication():
    from cad2bim.agent import make_transaction_id, summarize_unified_ai_telemetry

    assert make_transaction_id("ISS-1") == "TX-ISS-1"
    assert make_transaction_id("TX-ISS-1") == "TX-ISS-1"
    assert make_transaction_id("") == "TX-UNKNOWN"

    ledger_report = {
        "ai_stats": {
            "real_requests": 2,
            "cache_hits": 1,
            "valid_replies": 2,
            "accepted_commits": 2,
            "rollbacks": 1,
        },
        "decisions_log": [
            {
                "transaction_id": "TX-OPEN-1",
                "issue_id": "OPEN-1",
                "decision": "choose",
                "choice_id": "cand_section",
                "commit_status": "committed",
                "validation_passed": True,
                "valid_reply": True,
                "ifc_verified": True,
            },
            {
                # Overlapping packet/tx with vision_reviews -> must deduplicate!
                "transaction_id": "TX-REV-F4",
                "issue_id": "REV-F4",
                "decision": "commit_revision_trial",
                "choice_id": None,
                "commit_status": "committed",
                "validation_passed": True,
                "valid_reply": False,
            },
            {
                "transaction_id": "TX-OPEN-2",
                "issue_id": "OPEN-2",
                "decision": "choose",
                "choice_id": "cand_clash",
                "commit_status": "rolled_back",
                "validation_passed": False,
                "valid_reply": True,
            },
        ],
    }
    vision_reviews = [
        {
            # Same tx as TX-REV-F4 above -> deduplicated!
            "packet_id": "REV-F4",
            "status": "shadow_match",
            "committed": True,
            "commit_info": {"trial_executed": True, "ifc_verified": True},
        },
        {
            # Distinct vision-only commit -> adds +1 commit!
            "packet_id": "REV-F3",
            "status": "shadow_match",
            "committed": True,
            "commit_info": {"trial_executed": True},
        },
        {
            # Vision rollback -> adds +1 rollback & +1 trial!
            "packet_id": "REV-F2",
            "status": "shadow_match",
            "committed": False,
            "commit_rollback_reason": "beam_window_clash",
        },
        {
            # Valid abstain -> counts as valid reply, not suggestion/trial/commit
            "packet_id": "REV-F5",
            "status": "abstain",
            "committed": False,
        },
    ]
    telemetry_counters = {
        "relation_calls": 2,
        "table_calls": 1,
        "vision_calls": 4,
        "http_attempts": 8,
    }

    unified = summarize_unified_ai_telemetry(ledger_report, vision_reviews, telemetry_counters)
    assert set(unified.keys()) == {
        "text_relation_calls",
        "table_calls",
        "real_vision_calls",
        "http_attempts",
        "cache_hits",
        "valid_replies",
        "shadow_suggestions",
        "trial_runs",
        "accepted_commits",
        "ifc_verified",
        "rollbacks",
    }
    assert unified["text_relation_calls"] == 2
    assert unified["table_calls"] == 1
    assert unified["real_vision_calls"] == 4
    assert unified["http_attempts"] == 8
    assert unified["cache_hits"] == 1
    assert unified["valid_replies"] == 6  # 2 ledger + 4 vision (3 shadow_match + 1 abstain)
    assert unified["shadow_suggestions"] == 5  # OPEN-1, REV-F4 (dedup), OPEN-2, REV-F3, REV-F2
    assert unified["trial_runs"] == 5  # OPEN-1, REV-F4 (dedup), OPEN-2, REV-F3, REV-F2
    assert unified["accepted_commits"] == 3  # OPEN-1, REV-F4 (dedup), REV-F3
    assert unified["ifc_verified"] == 2  # OPEN-1, REV-F4
    assert unified["rollbacks"] == 2  # OPEN-2, REV-F2


def test_skip_blind_weak_only_llm_flag_and_transaction_id():
    from cad2bim.agent import make_transaction_id, run_relation_ledger_loop

    def _rect(cx: float, cy: float, w: float, d: float):
        hw, hd = 0.5 * w, 0.5 * d
        return [[cx - hw, cy - hd], [cx + hw, cy - hd], [cx + hw, cy + hd], [cx - hw, cy + hd], [cx - hw, cy - hd]]

    storeys = [{"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0, "z_top_mm": 3600.0}]
    elements = [
        {
            "element_id": "W-F1-S",
            "category": "wall",
            "ifc_class": "IfcWall",
            "storey_id": "F1",
            "thickness_mm": 200.0,
            "profile_mm": _rect(5000.0, 0.0, 10000.0, 200.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
        },
        {
            "element_id": "D-F1-001",
            "category": "door",
            "ifc_class": "IfcDoor",
            "storey_id": "F1",
            "width_mm": 900.0,
            "height_mm": 2200.0,
            "sill_mm": 0.0,
            "profile_mm": _rect(2000.0, 0.0, 900.0, 60.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 2200.0,
        },
        {
            "element_id": "WN-F1-001",
            "category": "window",
            "ifc_class": "IfcWindow",
            "storey_id": "F1",
            "center_mm": [5000.0, 0.0],
            "width_mm": 1500.0,
            "height_mm": 1500.0,
            "sill_mm": 900.0,
            "host_id": "W-F1-S",
            "profile_mm": _rect(5000.0, 0.0, 1500.0, 60.0),
            "void_profile_mm": _rect(5000.0, 0.0, 1500.0, 200.0),
            "z_bottom_mm": 900.0,
            "z_top_mm": 2400.0,
            "fallback_reasons": ["opening_sill_default_900"],
            "provenance": {
                "code": "C1515",
                "handles": ["HWN01"],
                "field_evidence": {
                    "sill_height_mm": {"value": 900.0, "source": "default_900", "tier": "T3", "status": "unknown_default"}
                },
            },
        },
    ]

    called = {"n": 0}

    def _spy_llm(_task, _payload, _choices):
        called["n"] += 1
        return {
            "issue_id": _choices["issue_id"],
            "decision": "keep",
            "choice_id": "cand_keep_baseline",
            "evidence_ids": ["WN-F1-001"],
        }

    # With skip_blind_weak_only_llm=True, images=None, requery_fn=None -> ZERO LLM calls!
    _, rep_skip, _ = run_relation_ledger_loop(
        {},
        elements,
        storeys,
        mode="openai_compatible",
        llm_client=_spy_llm,
        ai_commit_policy="shadow",
        skip_blind_weak_only_llm=True,
    )
    assert called["n"] == 0
    assert rep_skip["ai_stats"]["real_requests"] == 0
    assert len(rep_skip["decisions_log"]) == 1
    dec0 = rep_skip["decisions_log"][0]
    assert dec0["reason"] == "skipped_blind_weak_only"
    assert dec0["real_requests"] == 0
    assert dec0["decision"] == "keep"
    assert dec0["transaction_id"] == make_transaction_id(dec0["issue_id"])

    # With skip_blind_weak_only_llm=False (default) -> backward-compatible LLM call happens
    _, rep_default, _ = run_relation_ledger_loop(
        {},
        elements,
        storeys,
        mode="openai_compatible",
        llm_client=_spy_llm,
        ai_commit_policy="shadow",
    )
    assert called["n"] == 1
    assert rep_default["ai_stats"]["real_requests"] == 1

    # With skip_blind_weak_only_llm=True AND direct section note -> strong candidate exists -> LLM IS called
    called["n"] = 0
    ctx_direct = {
        "section_or_elev_notes": [{"storey_id": "F1", "mark": "C1515", "text": "窗台高=1200mm", "handle": "HS1"}]
    }
    _, rep_direct, _ = run_relation_ledger_loop(
        ctx_direct,
        elements,
        storeys,
        mode="openai_compatible",
        llm_client=_spy_llm,
        ai_commit_policy="shadow",
        skip_blind_weak_only_llm=True,
    )
    assert called["n"] == 1
    assert rep_direct["ai_stats"]["real_requests"] == 1

    # With skip_blind_weak_only_llm=True AND requery_fn provided -> LLM IS called (can requery!)
    called["n"] = 0
    _, rep_rq, _ = run_relation_ledger_loop(
        {},
        elements,
        storeys,
        mode="openai_compatible",
        llm_client=_spy_llm,
        ai_commit_policy="shadow",
        requery_fn=lambda _iss, _rk: {"candidates": [], "evidence": []},
        skip_blind_weak_only_llm=True,
    )
    assert called["n"] == 1
    assert rep_rq["ai_stats"]["real_requests"] == 1

    # With skip_blind_weak_only_llm=True AND images provided -> VLM IS called (not blind!)
    vis_called = {"n": 0}

    class _VisSpyClient:
        def complete_decision(self, task, payload, allowed_choices, *, images=None):
            vis_called["n"] += 1
            assert images == [_fake_png(b"V")]
            return {
                "issue_id": allowed_choices["issue_id"],
                "decision": "keep",
                "choice_id": "cand_keep_baseline",
                "evidence_ids": ["WN-F1-001"],
            }

    _, rep_img, _ = run_relation_ledger_loop(
        {"images": [_fake_png(b"V")]},
        elements,
        storeys,
        mode="openai_compatible",
        llm_client=_VisSpyClient(),
        ai_commit_policy="shadow",
        skip_blind_weak_only_llm=True,
    )
    assert vis_called["n"] == 1
    assert rep_img["ai_stats"]["real_requests"] == 1


