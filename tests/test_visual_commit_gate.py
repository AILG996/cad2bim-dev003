# -*- coding: utf-8 -*-
"""
Unit tests for `cad2bim.agent.visual_commit_gate` (V1–V4 projection renderer,
Gate-1 G1–G5 offline deterministic hard gate, Gate-2 `top_visual_gate_v1` blind VLM protocol)
and `vector_cropper` additive `min_text_px` / `som_tags` / `exclude_text_layers` upgrades.
100% pure synthetic geometry — zero reference.ifc, zero network calls.
"""

from __future__ import annotations

import inspect
from typing import Any

from cad2bim.agent.disambiguator import MultiProviderClient
from cad2bim.agent.vector_cropper import _render_single_view_png
from cad2bim.agent.visual_commit_gate import (
    evaluate_gate1_visual_gate,
    render_local_subset_overlay,
    review_top_visual_gate_v1,
    validate_top_visual_gate_response,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]


def _build_clean_building() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    storeys = [
        {"storey_id": "F1", "elevation_mm": 0.0},
        {"storey_id": "F2", "elevation_mm": 4000.0},
        {"storey_id": "RF", "elevation_mm": 8000.0},
    ]
    # 20m x 10m footprint, F2 walls stop at RF slab bottom (7880), RF parapet 8000->9200
    elements: list[dict[str, Any]] = [
        # F2 perimeter walls (clipped to RF slab bottom 7880)
        {"element_id": "W-F2-S", "category": "wall", "storey_id": "F2", "profile_mm": _rect(0, 0, 20000, 200), "z_bottom_mm": 4000, "z_top_mm": 7880},
        {"element_id": "W-F2-N", "category": "wall", "storey_id": "F2", "profile_mm": _rect(0, 9800, 20000, 10000), "z_bottom_mm": 4000, "z_top_mm": 7880},
        {"element_id": "W-F2-W", "category": "wall", "storey_id": "F2", "profile_mm": _rect(0, 0, 200, 10000), "z_bottom_mm": 4000, "z_top_mm": 7880},
        {"element_id": "W-F2-E", "category": "wall", "storey_id": "F2", "profile_mm": _rect(19800, 0, 20000, 10000), "z_bottom_mm": 4000, "z_top_mm": 7880},
        # F2 columns
        {"element_id": "C-F2-1", "category": "column", "storey_id": "F2", "profile_mm": _rect(0, 0, 400, 400), "z_bottom_mm": 4000, "z_top_mm": 8000},
        {"element_id": "C-F2-2", "category": "column", "storey_id": "F2", "profile_mm": _rect(19600, 0, 20000, 400), "z_bottom_mm": 4000, "z_top_mm": 8000},
        {"element_id": "C-F2-3", "category": "column", "storey_id": "F2", "profile_mm": _rect(0, 9600, 400, 10000), "z_bottom_mm": 4000, "z_top_mm": 8000},
        {"element_id": "C-F2-4", "category": "column", "storey_id": "F2", "profile_mm": _rect(19600, 9600, 20000, 10000), "z_bottom_mm": 4000, "z_top_mm": 8000},
        # RF slab
        {"element_id": "S-RF-MAIN", "category": "slab", "ifc_class": "IfcSlab", "storey_id": "RF", "profile_mm": _rect(0, 0, 20000, 10000), "z_bottom_mm": 7880, "z_top_mm": 8000},
        # RF perimeter parapets (8000 -> 9200)
        {"element_id": "W-RF-PP-1", "category": "wall", "storey_id": "RF", "profile_mm": _rect(0, 0, 20000, 200), "z_bottom_mm": 8000, "z_top_mm": 9200, "provenance": {"rf_wall_role": "parapet"}},
        {"element_id": "W-RF-PP-2", "category": "wall", "storey_id": "RF", "profile_mm": _rect(0, 9800, 20000, 10000), "z_bottom_mm": 8000, "z_top_mm": 9200, "provenance": {"rf_wall_role": "parapet"}},
        {"element_id": "W-RF-PP-3", "category": "wall", "storey_id": "RF", "profile_mm": _rect(0, 0, 200, 10000), "z_bottom_mm": 8000, "z_top_mm": 9200, "provenance": {"rf_wall_role": "parapet"}},
        {"element_id": "W-RF-PP-4", "category": "wall", "storey_id": "RF", "profile_mm": _rect(19800, 0, 20000, 10000), "z_bottom_mm": 8000, "z_top_mm": 9200, "provenance": {"rf_wall_role": "parapet"}},
    ]
    verified_cols = [
        {"x_mm": 0.0, "y0_mm": 0.0, "values": [{"elevation_mm": 0.0}, {"elevation_mm": 4000.0}, {"elevation_mm": 8000.0}, {"elevation_mm": 9200.0}]},
        {"x_mm": 1000.0, "y0_mm": 0.0, "values": [{"elevation_mm": 0.0}, {"elevation_mm": 4000.0}, {"elevation_mm": 8000.0}, {"elevation_mm": 9200.0}]},
        {"x_mm": 2000.0, "y0_mm": 0.0, "values": [{"elevation_mm": 0.0}, {"elevation_mm": 4000.0}, {"elevation_mm": 8000.0}, {"elevation_mm": 9200.0}]},
    ]
    return elements, storeys, verified_cols


def test_gate1_clean_building_passes_and_renders_v1_to_v4(tmp_path):
    elements, storeys, vcols = _build_clean_building()
    rep = evaluate_gate1_visual_gate(
        elements,
        storeys,
        verified_elev_columns=vcols,
        roof_parapet_elevs_mm=[9200.0],
        out_dir=tmp_path,
        render_views=True,
    )
    assert rep["verdict"] == "PASS"
    assert rep["passed"] is True
    assert rep["defects"] == []
    assert set(rep["views_rendered"].keys()) == {"V1_PLAN", "V2_FRONT_ELEV", "V3_SIDE_ELEV", "V4_SECTION"}
    for vk in ("V1_PLAN", "V2_FRONT_ELEV", "V3_SIDE_ELEV", "V4_SECTION"):
        assert rep["_view_pngs"][vk].startswith(PNG_MAGIC)
        assert len(rep["_view_pngs"][vk]) > 2000

    sub = render_local_subset_overlay(elements[:4], target_ids={"W-F2-S"}, reference_z_lines_mm=[4000.0, 8000.0])
    assert sub["rendered"] is True
    assert sub["png_bytes"].startswith(PNG_MAGIC)


def test_gate1_catches_crushed_skyline_and_missing_parapet():
    elements, storeys, vcols = _build_clean_building()
    # Remove all RF parapets + add verified high-span roof @ 11500 & parapet @ 13000 while BIM high roof sits at 10000
    no_pp = [e for e in elements if "-PP-" not in e["element_id"]]
    no_pp.append({
        "element_id": "S-RF-HIGH",
        "category": "slab",
        "ifc_class": "IfcSlab",
        "storey_id": "RF",
        "profile_mm": _rect(4000, 0, 16000, 10000),
        "z_bottom_mm": 9880,
        "z_top_mm": 10000,
    })
    vcols_high = [
        {"values": [{"elevation_mm": 0.0}, {"elevation_mm": 4000.0}, {"elevation_mm": 8000.0}, {"elevation_mm": 9200.0}, {"elevation_mm": 11500.0}, {"elevation_mm": 13000.0}]}
        for _ in range(4)
    ]
    rep = evaluate_gate1_visual_gate(
        no_pp,
        storeys,
        verified_elev_columns=vcols_high,
        roof_plan_elevs_mm=[8000.0, 11500.0],
        roof_parapet_elevs_mm=[9200.0],
        render_views=False,
    )
    codes = {d["defect_code"] for d in rep["defects"]}
    assert rep["verdict"] == "REJECT"
    assert "ELEVATION_MISMATCH" in codes
    assert "MISSING_MAIN_PARAPET" in codes


def test_gate1_catches_penthouse_xy_shift():
    elements, storeys, vcols = _build_clean_building()
    # Arch penthouse room & doors on North (Y=[5500..10000]), but struct penthouse slab/beams/cols shifted to South (Y=[0..4000])!
    elements.extend([
        {"element_id": "DW-RF-PH-1", "category": "door", "storey_id": "RF", "center_mm": [10000.0, 5600.0], "z_bottom_mm": 8000, "z_top_mm": 10100},
        {"element_id": "W-RF-PH-1", "category": "wall", "storey_id": "RF", "profile_mm": _rect(6000, 5500, 14000, 5700), "z_bottom_mm": 8000, "z_top_mm": 11500},
        {"element_id": "S-RF-PH-BAD", "category": "slab", "ifc_class": "IfcSlab", "storey_id": "RF", "profile_mm": _rect(2000, 0, 10000, 4000), "z_bottom_mm": 11380, "z_top_mm": 11500},
        {"element_id": "C-RF-PH-1", "category": "column", "storey_id": "RF", "profile_mm": _rect(4000, 2000, 4400, 2400), "z_bottom_mm": 8000, "z_top_mm": 11500},
        {"element_id": "C-RF-PH-2", "category": "column", "storey_id": "RF", "profile_mm": _rect(6000, 2000, 6400, 2400), "z_bottom_mm": 8000, "z_top_mm": 11500},
        {"element_id": "C-RF-PH-3", "category": "column", "storey_id": "RF", "profile_mm": _rect(8000, 2000, 8400, 2400), "z_bottom_mm": 8000, "z_top_mm": 11500},
    ])
    rep = evaluate_gate1_visual_gate(elements, storeys, verified_elev_columns=vcols, render_views=False)
    codes = {d["defect_code"] for d in rep["defects"]}
    assert rep["verdict"] == "REJECT"
    assert "PENTHOUSE_XY_SHIFT" in codes


def test_gate1_catches_overhang_excess_and_wall_slab_penetration():
    elements, storeys, vcols = _build_clean_building()
    # Expand RF flat slab 3m past left exterior wall (30m2 overhang) & let all 4 F2 walls pierce RF slab top
    for e in elements:
        if e["element_id"] == "S-RF-MAIN":
            e["profile_mm"] = _rect(-3000, 0, 20000, 10000)
        if e["storey_id"] == "F2" and e["category"] == "wall":
            e["z_top_mm"] = 8250.0  # pierces strictly above 8000 slab top by 250 mm!
    rep = evaluate_gate1_visual_gate(elements, storeys, verified_elev_columns=vcols, render_views=False)
    codes = {d["defect_code"] for d in rep["defects"]}
    assert rep["verdict"] == "REJECT"
    assert "OVERHANG_EXCESS" in codes
    assert "WALL_SLAB_PENETRATION" in codes


def test_gate2_vlm_protocol_contract_blind_isolation_and_gate1_veto():
    # Ensure exact MultiProviderClient.complete_json signature parity
    real_params = list(inspect.signature(MultiProviderClient.complete_json).parameters.keys())[1:]

    class _ExactFakeVLM:
        mode = "openai_compatible"

        def __init__(self, reply_data: Any, *, ok: bool = True, has_images: bool = True):
            self.reply_data = reply_data
            self.ok = ok
            self.has_images = has_images
            self.call_history: list[dict[str, Any]] = []
            self.last_meta: dict[str, Any] = {}
            self.captured_user_prompt: str = ""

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
            self.captured_user_prompt = user_prompt
            self.call_history.append({
                "role": role,
                "has_images": self.has_images and bool(images),
                "image_count": len(images or []),
                "ok": self.ok,
                "usage": {"total_tokens": 120},
            })
            return {
                "ok": self.ok,
                "data": self.reply_data,
                "model_used": "mock-vlm",
                "provider_used": "mock",
                "latency_ms": 42.0,
                "usage": {"total_tokens": 120},
            }

    assert list(inspect.signature(_ExactFakeVLM.complete_json).parameters.keys())[1:] == real_params

    png = PNG_MAGIC + b"\x00" * 64
    pkt = {
        "packet_id": "TOP-001",
        "allowed_cad_label_ids": ["L1", "L2"],
        "prior_rationale": "MUST_BE_STRIPPED",
        "candidate_score": 999.0,
        "current_default": 900.0,
    }

    # 1. Valid PASS when Gate-1 passed + blind-review fields stripped
    c_pass = _ExactFakeVLM({"packet_id": "TOP-001", "verdict": "PASS", "defects": []})
    res_pass = review_top_visual_gate_v1(c_pass, pkt, view_pngs=[png], gate1_report={"passed": True})
    assert res_pass["status"] == "verified"
    assert res_pass["final_verdict"] == "PASS"
    assert "MUST_BE_STRIPPED" not in c_pass.captured_user_prompt
    assert "candidate_score" not in c_pass.captured_user_prompt

    # 2. Gate-1 REJECT can NEVER be overridden by VLM PASS!
    res_veto = review_top_visual_gate_v1(c_pass, pkt, view_pngs=[png], gate1_report={"passed": False})
    assert res_veto["vlm_verdict"] == "PASS"
    assert res_veto["final_verdict"] == "REJECT"

    # 3. Valid REJECT with whitelisted defect code
    c_rej = _ExactFakeVLM({
        "packet_id": "TOP-001",
        "verdict": "REJECT",
        "defects": [{"defect_code": "MISSING_MAIN_PARAPET", "view_ref": "V1_PLAN", "region_grid_span": "1-7", "observed_cad_label_id": "L1"}],
    })
    res_rej = review_top_visual_gate_v1(c_rej, pkt, view_pngs=[png], gate1_report={"passed": True})
    assert res_rej["status"] == "verified"
    assert res_rej["final_verdict"] == "REJECT"
    assert len(res_rej["defects"]) == 1

    # 4. Reject unknown defect code, forbidden coordinates, and code snippets
    assert validate_top_visual_gate_response(pkt, {"packet_id": "TOP-001", "verdict": "REJECT", "defects": [{"defect_code": "MADE_UP", "view_ref": "V1_PLAN"}]})["status"] == "reject_defect_code"
    assert validate_top_visual_gate_response(pkt, {"packet_id": "TOP-001", "verdict": "PASS", "defects": [], "profile_mm": [[0, 0]]})["status"] == "reject_forbidden_geometry"
    assert validate_top_visual_gate_response(pkt, {"packet_id": "TOP-001", "verdict": "REJECT", "defects": [{"defect_code": "ROOF_GAP", "view_ref": "V1_PLAN", "region_grid_span": "import os"}]})["status"] == "reject_forbidden_code"

    # 5. Offline mode skips cleanly
    res_off = review_top_visual_gate_v1(None, pkt, view_pngs=[png], gate1_report={"passed": True})
    assert res_off["status"] == "offline_skipped"
    assert res_off["final_verdict"] == "PASS"


def test_vector_cropper_min_text_px_and_som_tags():
    prims = [
        {"type": "LINE", "layer": "WALL", "p0": (0.0, 0.0), "p1": (5000.0, 0.0)},
        {"type": "LINE", "layer": "DIM", "p0": (0.0, -500.0), "p1": (5000.0, -500.0)},
    ]
    tokens = [{"xy_mm": (2000.0, 200.0), "text": "C1521"}]
    png_som = _render_single_view_png(
        (0.0, -1000.0, 5000.0, 3000.0),
        prims,
        tokens,
        dpi=160,
        min_text_px=18.0,
        som_tags=[{"tag": "M1", "xy_mm": (2500.0, 0.0), "edge": "top"}],
    )
    png_contour = _render_single_view_png(
        (0.0, -1000.0, 5000.0, 3000.0),
        prims,
        tokens,
        dpi=160,
        exclude_text_layers=True,
    )
    assert png_som.startswith(PNG_MAGIC) and len(png_som) > 3000
    assert png_contour.startswith(PNG_MAGIC) and len(png_contour) > 2000
    assert png_som != png_contour
