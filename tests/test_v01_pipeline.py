# -*- coding: utf-8 -*-
"""v0.1 最小竖直转化闭环核心单元测试（合成自验 + 物理隔离测试）。"""

import shutil
from pathlib import Path

import pytest

from cad2bim.elements.wall_detector import pair_wall_edges
from cad2bim.exceptions import InvalidGeometryError
from cad2bim.ifc_engine.builder import export_elements_to_ifc, validate_canonical_element
from cad2bim.ifc_engine.verifier import verify_ifc_independent
from cad2bim.pipeline_v01 import run_pipeline_v01

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_001 = ROOT / "data" / "sample" / "001"


def test_pair_wall_edges_invariant_to_endpoint_swap():
    """合成验证：对调 seg_b 起终点，墙厚、重叠长与中线应完全不变。"""
    seg_a = ((0.0, 0.0), (3000.0, 0.0))
    seg_b = ((500.0, 200.0), (2500.0, 200.0))
    seg_b_rev = (seg_b[1], seg_b[0])

    r1 = pair_wall_edges(seg_a, seg_b)
    r2 = pair_wall_edges(seg_a, seg_b_rev)
    assert r1 is not None and r2 is not None
    assert r1["thickness_mm"] == 200.0
    assert r2["thickness_mm"] == 200.0
    assert r1["overlap_length_mm"] == 2000.0
    assert r1["centerline_mm"] == [[500.0, 100.0], [2500.0, 100.0]]
    assert r2["centerline_mm"] == r1["centerline_mm"]


def test_pair_wall_edges_non_overlapping_returns_none():
    """错开不重叠的两条平行线绝不能配对成墙。"""
    seg_a = ((0.0, 0.0), (1000.0, 0.0))
    seg_b = ((2000.0, 200.0), (3000.0, 200.0))
    assert pair_wall_edges(seg_a, seg_b) is None


def test_ifc_synthetic_column_volume_and_readback(tmp_path: Path):
    """手算核验：400×400×3900 mm 合成柱导出后独立回读体积 = 0.624 m³，误差 ≤ 1 mm。"""
    col = {
        "element_id": "C-SYN-01",
        "category": "column",
        "ifc_class": "IfcColumn",
        "storey_id": "F1",
        "profile_mm": [[0, 0], [400, 0], [400, 400], [0, 400]],
        "z_bottom_mm": 0.0,
        "z_top_mm": 3900.0,
        "provenance": {"source_type": "synthetic", "view_id": "SYN", "handles": []},
    }
    ifc_file = tmp_path / "syn_col.ifc"
    export_elements_to_ifc([col], [{"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0}], ifc_file)

    rep = verify_ifc_independent(ifc_file, expected_count=1)
    assert rep["valid_element_count"] == 1
    assert rep["failed_element_count"] == 0
    assert rep["count_matches_expected"] is True
    assert abs(rep["total_watertight_volume_m3"] - 0.624) < 1e-4
    s0 = rep["sample_elements"][0]
    assert s0["bbox_min_mm"] == [0.0, 0.0, 0.0]
    assert s0["bbox_max_mm"] == [400.0, 400.0, 3900.0]


def test_validate_canonical_rejects_bad_elevation():
    """缺少标高或负高度必须被拦截。"""
    bad = {
        "element_id": "C-BAD",
        "ifc_class": "IfcColumn",
        "profile_mm": [[0, 0], [400, 0], [400, 400], [0, 400]],
        "z_bottom_mm": 3000.0,
        "z_top_mm": 1000.0,
    }
    with pytest.raises(InvalidGeometryError):
        validate_canonical_element(bad)


def test_pipeline_v01_runs_without_reference_ifc(tmp_path: Path):
    """物理隔离测试：在彻底不含 reference.ifc 的副本目录上照常跑通生成 001.ifc。"""
    if not SAMPLE_001.is_dir():
        pytest.skip("公开样题包未解压到 data/sample")
    src = SAMPLE_001
    isolated = tmp_path / "001"
    (isolated / "input").mkdir(parents=True)
    shutil.copy2(src / "input" / "architecture.dxf", isolated / "input" / "architecture.dxf")
    shutil.copy2(src / "input" / "structure.dxf", isolated / "input" / "structure.dxf")
    shutil.copy2(src / "instruction.md", isolated / "instruction.md")
    assert not (isolated / "reference.ifc").exists()

    out_dir = tmp_path / "out"
    summary = run_pipeline_v01(isolated, out_dir)
    assert Path(summary["ifc_path"]).exists()
    assert summary["verify_readback"]["failed_element_count"] == 0
    assert summary["verify_readback"]["valid_element_count"] > 10
    assert summary["verify_readback"]["count_matches_expected"] is True
