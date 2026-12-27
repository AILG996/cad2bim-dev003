# -*- coding: utf-8 -*-
"""
Unit & integration tests for the Three.js r180 3D Inspector spatial click-to-review
feedback system (offline HTML compliance, esbuild bundle integrity, portal aggregation,
and `triage.py` CAD provenance + held.json root-cause lookup).
"""

from __future__ import annotations

import json
from pathlib import Path
import re

from cad2bim.eval.three_inspector.extract import build_batch_inspector
from cad2bim.eval.three_inspector.triage import render_triage_markdown, triage_feedback_payload
from cad2bim.ifc_engine.builder import export_elements_to_ifc


def _rect_profile(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _assert_offline_html(html_text: str, label: str) -> None:
    assert not re.search(r"<script[^>]+src\s*=\s*['\"]https?://", html_text, flags=re.IGNORECASE), label
    assert not re.search(r"<link[^>]+href\s*=\s*['\"]https?://", html_text, flags=re.IGNORECASE), label
    assert "fetch(" not in html_text, f"{label} must remain 100% offline with zero fetch() calls"


def test_three_inspector_bundles_review_ui_offline_and_portal_sync(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run_20261227_185000"
    cdir = run_dir / "001"
    cdir.mkdir(parents=True)
    storeys = [{"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0}]
    elems = [
        {
            "element_id": "W-F1-001",
            "ifc_class": "IfcWall",
            "storey_id": "F1",
            "profile_mm": _rect_profile(0.0, 0.0, 5000.0, 200.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 3000.0,
        }
    ]
    ifc_p = cdir / "001.ifc"
    export_elements_to_ifc(elems, storeys, ifc_p)
    (cdir / "pipeline_summary.json").write_text(
        json.dumps({"case_id": "001", "run_id": "20261227_185000", "generated_at": "2026-12-27T18:50:00+08:00"}),
        encoding="utf-8",
    )
    (run_dir / "batch_v01_summary.json").write_text(
        json.dumps({
            "run_id": "20261227_185000",
            "generated_at": "2026-12-27T18:50:00+08:00",
            "cases": [{"case_id": "001", "status": "ok"}],
        }),
        encoding="utf-8",
    )

    manifest = build_batch_inspector(out_root=tmp_path / "runs", latest_only=True)
    case_html = Path(manifest["cases"][0]["html_path"]).read_text(encoding="utf-8")
    portal_html = Path(manifest["index_html"]).read_text(encoding="utf-8")

    _assert_offline_html(case_html, "case three_inspector.html")
    _assert_offline_html(portal_html, "portal three_inspector_index.html")

    for marker in (
        "btn-review-mode",
        "review-popover",
        "review-pins-layer",
        "btn-review-copy",
        "btn-review-export",
        "btn-review-selected",
        "CAD2BIM_REVIEW_UPDATE",
        "local_count",
    ):
        assert marker in case_html, f"missing review hook {marker} in case HTML"

    for marker in (
        "portalReviewBar",
        "btnPortalCopyAll",
        "btnPortalExportAll",
        "CAD2BIM_REVIEW_UPDATE",
    ):
        assert marker in portal_html, f"missing portal review hook {marker} in portal HTML"


def test_triage_maps_click_coordinates_to_parts_provenance_and_held_records(tmp_path: Path) -> None:
    case_dir = tmp_path / "run_20261227_185000" / "003"
    case_dir.mkdir(parents=True)
    ifc_p = case_dir / "003.ifc"
    ifc_p.write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")

    parts = {
        "elements": [
            {
                "element_id": "W-RF-PP-001",
                "category": "wall",
                "ifc_class": "IfcWall",
                "storey_id": "RF",
                "thickness_mm": 250.0,
                "profile_mm": _rect_profile(40050.0, 16300.0, 40300.0, 34700.0),
                "z_bottom_mm": 19500.0,
                "z_top_mm": 21300.0,
                "provenance": {
                    "file": "architecture.dxf",
                    "view_id": "RF",
                    "source_type": "computed_double_line",
                    "source_detail": "rf_perimeter_parapet_recovery",
                    "layers": ["W-屋顶"],
                    "handles": ["H_RF_1", "H_RF_2"],
                },
            }
        ]
    }
    held = [
        {
            "element_id": "DW-RF-009",
            "category": "door",
            "storey_id": "RF",
            "reason_code": "rf_opening_host_unresolved",
            "profile_mm": _rect_profile(10000.0, 5000.0, 11000.0, 5200.0),
            "z_bottom_mm": 19500.0,
            "z_top_mm": 21600.0,
            "evidence_summary": {"handles": ["H_DOOR_9"]},
        }
    ]
    (case_dir / "parts_v01.json").write_text(json.dumps(parts, ensure_ascii=False), encoding="utf-8")
    (case_dir / "held.json").write_text(json.dumps(held, ensure_ascii=False), encoding="utf-8")

    feedback = {
        "schema_version": 1,
        "run_id": "20261227_185000",
        "cases": [
            {
                "case_id": "003",
                "ifc_path": str(ifc_p),
                "notes": [
                    {
                        "id": "FB-003-1",
                        "storey": "RF",
                        "point_mm": [40180, 22000, 20800],
                        "issue_type": "尺寸/厚度错",
                        "severity": "medium",
                        "comment": "这里女儿墙厚度偏厚，应该是200不是250",
                        "hit_element": {"name": "W-RF-PP-001", "cat": "wall"},
                    },
                    {
                        "id": "FB-003-2",
                        "storey": "RF",
                        "point_mm": [10500, 5100, 20200],
                        "issue_type": "漏建/缺失",
                        "severity": "high",
                        "comment": "这里缺了一扇屋面机房门",
                        "hit_element": None,
                    },
                ],
            }
        ],
    }

    report = triage_feedback_payload(feedback, out_root=tmp_path)
    assert len(report["cases"]) == 1
    notes_out = report["cases"][0]["notes"]
    assert len(notes_out) == 2

    # Note 1: direct hit wall provenance & handles recovered
    n1 = notes_out[0]
    assert n1["matched_parts"][0]["element_id"] == "W-RF-PP-001"
    assert n1["matched_parts"][0]["handles"] == ["H_RF_1", "H_RF_2"]
    assert n1["matched_parts"][0]["layers"] == ["W-屋顶"]
    assert any("wall_detector.py" in s for s in n1["suggestions"])

    # Note 2: empty-space click automatically discovers held.json rejected door within 2m!
    n2 = notes_out[1]
    assert len(n2["nearby_held"]) == 1
    assert n2["nearby_held"][0]["element_id"] == "DW-RF-009"
    assert n2["nearby_held"][0]["reason_code"] == "rf_opening_host_unresolved"
    assert any("rf_opening_host_unresolved" in s for s in n2["suggestions"])

    md = render_triage_markdown(report)
    assert "W-RF-PP-001" in md
    assert "rf_opening_host_unresolved" in md
    assert "这里缺了一扇屋面机房门" in md


def test_triage_surfaces_storey_held_items_without_geometry_and_skips_view_exclusions(tmp_path: Path) -> None:
    case_dir = tmp_path / "run_20261227_185000" / "002"
    case_dir.mkdir(parents=True)
    ifc_p = case_dir / "002.ifc"
    ifc_p.write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")

    (case_dir / "parts_v01.json").write_text(json.dumps({"elements": []}), encoding="utf-8")
    (case_dir / "held.json").write_text(
        json.dumps({
            "case_id": "002",
            "held_count": 3,
            "items": [
                {
                    "element_id": None,
                    "category": "view",
                    "storey_id": "EXCLUDED",
                    "reason_code": "excluded_by_spec",
                    "evidence_summary": {"title": "生化池大样图"},
                },
                {
                    "element_id": None,
                    "category": "slab",
                    "storey_id": "F1",
                    "reason_code": "foundation_geometry_incomplete",
                    "evidence_summary": {"extracted_footing_count": 2},
                },
                {
                    "element_id": "W-F2-131",
                    "category": "wall",
                    "storey_id": "F2",
                    "reason_code": "outside_main_building_restriction",
                    "evidence_summary": {"handles": ["3932D"]},
                },
            ],
        }, ensure_ascii=False),
        encoding="utf-8",
    )

    feedback = {
        "schema_version": 1,
        "run_id": "20261227_185000",
        "cases": [{
            "case_id": "002",
            "ifc_path": str(ifc_p),
            "notes": [{
                "id": "FB-002-1",
                "storey": "F1",
                "point_mm": [5000, 4000, -500],
                "issue_type": "漏建/缺失",
                "severity": "high",
                "comment": "首层底部缺少独立基础/底板",
                "hit_element": None,
            }],
        }],
    }
    report = triage_feedback_payload(feedback, out_root=tmp_path)
    n1 = report["cases"][0]["notes"][0]
    assert len(n1["nearby_held"]) == 1
    assert n1["nearby_held"][0]["reason_code"] == "foundation_geometry_incomplete"
    assert any("foundation_geometry_incomplete" in s for s in n1["suggestions"])
    md = render_triage_markdown(report)
    assert "Nonemm" not in md
    assert "同楼层记录" in md
