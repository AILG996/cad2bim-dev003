"""P25 多层结构补齐与错例校验测试。"""

from copy import deepcopy
from pathlib import Path

import pytest

from cad2bim.geo.p25_structure import (
    is_test_record,
    to_component,
    validate_structure,
    verify_delta,
)
from cad2bim.p02 import load


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]


def _sample_components():
    return [
        dict(
            component_id="S-column-F1-KZ1-1-A-H1",
            element_id="F1-KZ1-1-A-H1",
            category="column",
            ifc_class="IfcColumn",
            storey_id="F1",
            geometry_type="vertical_extrusion",
            profile_mm=_rect(0, 0, 400, 400),
            holes_mm=[],
            z0_mm=-800.0,
            z1_mm=3800.0,
            parent_id=None,
            provenance=dict(file="structure.dxf", sheet="GS-08"),
        ),
        dict(
            component_id="S-column-F2-KZ1-1-A-H2",
            element_id="F2-KZ1-1-A-H2",
            category="column",
            ifc_class="IfcColumn",
            storey_id="F2",
            geometry_type="vertical_extrusion",
            profile_mm=_rect(0, 0, 350, 350),
            holes_mm=[],
            z0_mm=3800.0,
            z1_mm=7100.0,
            parent_id=None,
            provenance=dict(file="structure.dxf", sheet="GS-09"),
        ),
        dict(
            component_id="S-slab-F3-S-01",
            element_id="F3-S-01",
            category="slab",
            ifc_class="IfcSlab",
            storey_id="F3",
            geometry_type="vertical_extrusion",
            profile_mm=_rect(0, 0, 2000, 2000),
            holes_mm=[],
            z0_mm=6880.0,
            z1_mm=7000.0,
            parent_id=None,
            provenance=dict(file="structure.dxf", sheet="GS-12", drop_mm=100.0),
        ),
        dict(
            component_id="S-beam-F3-KL1-1",
            element_id="F3-KL1-1",
            category="beam",
            ifc_class="IfcBeam",
            storey_id="F3",
            geometry_type="vertical_extrusion",
            profile_mm=_rect(2000, 0, 2240, 2000),
            holes_mm=[],
            z0_mm=6600.0,
            z1_mm=7100.0,
            parent_id=None,
            provenance=dict(file="structure.dxf", sheet="GS-20"),
        ),
    ]


def _floors_meta():
    return [
        dict(storey_id="F1", arch_finish_z_mm=0.0, struct_top_z_mm=None),
        dict(storey_id="F2", arch_finish_z_mm=3900.0, struct_top_z_mm=3800.0),
        dict(storey_id="F3", arch_finish_z_mm=7200.0, struct_top_z_mm=7100.0),
        dict(storey_id="ATTIC", arch_finish_z_mm=10500.0, struct_top_z_mm=10500.0),
    ]


def test_validate_structure_passes_clean_data():
    summary = validate_structure(_sample_components(), _floors_meta(), dict(ready_3d=False))
    assert summary["total"] == 4
    assert summary["beam_slab_overlaps"] == 0
    assert summary["column_ranges"]["F1"] == [[-800.0, 3800.0]]
    assert summary["column_ranges"]["F2"] == [[3800.0, 7100.0]]


def test_rejects_test_steps_and_gable():
    for raw in (
        dict(element_id="B1", category="footing", storey_id="TEST", ifc_class="IfcFooting", z_bottom_mm=-1600, z_top_mm=-1200, profile_mm=_rect(0, 0, 1000, 1000)),
        dict(element_id="GABLE-1", category="slab", predefined_type="ROOF", storey_id="TEST", ifc_class="IfcSlab", z_bottom_mm=2850, z_top_mm=4200, profile_mm=_rect(0, 0, 1000, 1000)),
        dict(element_id="DEMO-X", category="beam", storey_id="F2", ifc_class="IfcBeam", z_bottom_mm=3000, z_top_mm=3800, profile_mm=_rect(0, 0, 1000, 240), provenance=dict(file="demo.json")),
    ):
        assert is_test_record(raw)
        with pytest.raises(ValueError, match="TEST"):
            to_component(raw, "dummy.json")


def test_rejects_f1_fake_struct_top_zero():
    bad_floors = _floors_meta()
    bad_floors[0]["struct_top_z_mm"] = 0.0
    with pytest.raises(ValueError, match="F1"):
        validate_structure(_sample_components(), bad_floors, dict(ready_3d=False))


def test_rejects_rf_whole_floor_release():
    with pytest.raises(ValueError, match="RF"):
        validate_structure(_sample_components(), _floors_meta(), dict(ready_3d=True))


def test_rejects_real_beam_slab_overlap():
    comps = _sample_components()
    # 移动梁 100 mm 侵入板区，必须被检出
    comps[3]["profile_mm"] = _rect(1900, 0, 2140, 2000)
    with pytest.raises(ValueError, match="重叠"):
        validate_structure(comps, _floors_meta(), dict(ready_3d=False))


def test_allows_sub_001mm_micro_sliver_seam():
    comps = _sample_components()
    # 模拟 GS-12 与 GS-20 双图 0.0014 mm 浮点接缝漂移（须放行但透明记录）
    comps[3]["profile_mm"] = _rect(1999.9986, 0, 2239.9986, 2000)
    summary = validate_structure(comps, _floors_meta(), dict(ready_3d=False))
    assert summary["beam_slab_overlaps"] == 0
    assert len(summary["sliver_seams"]) == 1
    assert summary["sliver_seams"][0]["depth_mm"] < 0.01


def test_rejects_column_vertical_gap():
    comps = _sample_components()
    comps[1]["z0_mm"] = 3900.0
    with pytest.raises(ValueError, match="不连续"):
        validate_structure(comps, _floors_meta(), dict(ready_3d=False))


def test_delta_detects_shift_drop_swap_and_test():
    base = _sample_components()
    shifted = deepcopy(base)
    shifted[0]["z0_mm"] += 100.0
    shifted[0]["z1_mm"] += 100.0
    assert not verify_delta(base, shifted)["ok"]
    assert verify_delta(base, shifted)["shifted"][0]["dz_mm"] == 100.0

    dropped = base[1:]
    assert verify_delta(base, dropped)["missing"] == [base[0]["component_id"]]

    swapped = deepcopy(base)
    swapped[0]["component_id"] = "S-column-FAKE"
    res = verify_delta(base, swapped)
    assert not res["ok"] and res["missing"] and res["extra"]

    with_test = deepcopy(base)
    with_test.append(dict(base[0], component_id="S-slab-GABLE-1", storey_id="TEST"))
    assert verify_delta(base, with_test)["tests"] == ["S-slab-GABLE-1"]


def test_is_test_record_strips_s_prefix():
    assert is_test_record(dict(component_id="S-slab-GABLE-1", storey_id="RF"))
    assert is_test_record(dict(component_id="S-footing-STEP-2", storey_id="BASE"))
    assert not is_test_record(dict(component_id="S-slab-F2-S-01", storey_id="F2"))


def test_delta_detects_hole_removal_and_mesh_vertex_shift():
    slab_with_hole = dict(
        component_id="S-slab-F2-S-11",
        element_id="F2-S-11",
        category="slab",
        storey_id="F2",
        geometry_type="vertical_extrusion",
        profile_mm=_rect(0, 0, 4000, 4000),
        holes_mm=[_rect(1000, 1000, 1300, 1300)],
        z0_mm=3680.0,
        z1_mm=3800.0,
    )
    slab_no_hole = deepcopy(slab_with_hole)
    slab_no_hole["holes_mm"] = []
    res_hole = verify_delta([slab_with_hole], [slab_no_hole])
    assert not res_hole["ok"]
    assert res_hole["shifted"][0]["hole_changed"] is True

    roof_mesh = dict(
        component_id="S-roof-ROOF-1",
        element_id="ROOF-1",
        category="roof",
        storey_id="RF",
        geometry_type="triangulated_mesh",
        profile_mm=_rect(0, 0, 4000, 4000),
        holes_mm=[],
        vertices_mm=[[0, 0, 10500], [4000, 0, 10500], [2000, 2000, 11500], [0, 4000, 10500]],
        faces=[[0, 1, 2], [0, 2, 3], [1, 3, 2], [0, 3, 1]],
        z0_mm=10500.0,
        z1_mm=11500.0,
    )
    roof_shifted = deepcopy(roof_mesh)
    roof_shifted["vertices_mm"][2][2] += 100.0
    res_mesh = verify_delta([roof_mesh], [roof_shifted])
    assert not res_mesh["ok"]
    assert res_mesh["shifted"][0]["mesh_shift_mm"] == 100.0


def test_latest_p25_batch_if_present():
    p25_root = Path(__file__).resolve().parents[1] / "artifacts/p25/sample"
    runs = sorted(
        (d for d in p25_root.iterdir() if (d / "report.json").is_file() and load(d / "report.json").get("ok")),
        key=lambda d: d.name,
    ) if p25_root.is_dir() else []
    if not runs:
        pytest.skip("尚无已完成的 P25 批次")
    run = runs[-1]
    report = load(run / "report.json")
    assert report["version"] == "P25.1"
    assert report["reference_read"] is False
    assert report["rf_status"]["ready_3d"] is False
    assert report["summary"]["by_category"]["column"] == 42  # 15 + 15 + 12
    assert report["summary"]["by_category"]["foundation"] == 1
    assert report["summary"]["by_category"]["roof"] == 6
    assert report["excluded_p13_groups"] == ["steps", "gable"]
    # 核实 F3 露台降板为 7000 mm（而非 7100 mm）
    elems = load(run / "structure_full.json")["elements"]
    drop_slabs = [e for e in elems if e["storey_id"] == "F3" and e["category"] == "slab" and e["z1_mm"] == 7000.0]
    assert len(drop_slabs) == 2
