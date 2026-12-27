"""P19 墙跑合并、补洞、去重与父级关系。"""

import pytest

from cad2bim.geo.merge import (
    build,
    demos,
    duplicate_geometry,
    infill_parts,
    overlap_conflicts,
    rectangle,
    wall_runs,
)


from artifact_gate import needs_artifacts

# 本机历史批次产物（artifacts/ 不随仓库分发，缺失时由 artifact_gate 诚实 skip）
CODEX_BASE = "artifacts/codex_acceptance/20261222-180839-993344"
P18_DIR = CODEX_BASE + "/p18/sample/20261222-180859-406003"
P11_DIR = CODEX_BASE + "/p11/001/20261222-180841-371634"
P12_DIR = "artifacts/p12/sample/20261221-185042-507947"
P13_DIR = "artifacts/p13/sample/20261222-123818-687302"
def wall(key, x0, x1, run="R1", thickness=240):
    return dict(
        id=key,
        run_id=run,
        thickness_mm=thickness,
        length_mm=x1 - x0,
        profile_mm=[[x0, -thickness / 2], [x1, -thickness / 2], [x1, thickness / 2], [x0, thickness / 2], [x0, -thickness / 2]],
    )


def opening(key, gap, category, x0, x1, z0, z1, sill=0):
    return dict(
        opening_id=key,
        gap_id=gap,
        category=category,
        host_wall_id="W1",
        host_run_id="R1",
        start_mm=[x0, 0],
        end_mm=[x1, 0],
        width_mm=x1 - x0,
        height_mm=z1 - z0,
        sill_mm=sill,
        z_bottom_mm=z0,
        z_top_mm=z1,
        wall_thickness_mm=240,
        void_profile_mm=[[x0, -120], [x1, -120], [x1, 120], [x0, 120], [x0, -120]],
    )


def band(key="CW01", gaps=("G1",), z0=3900, z1=6600):
    return dict(
        band_id=key,
        gap_ids=list(gaps),
        wall_ids=["W1"],
        facade="南",
        plane_mm=0,
        vertical=False,
        u0_mm=1000,
        u1_mm=4000,
        z0_mm=z0,
        z1_mm=z1,
        thickness_mm=240,
        length_mm=3000,
        panel_count=1,
        glass_area_m2=2.7,
        panels=[dict(panel_id=key + "-P001", parent_id=key, u0_mm=1000, u1_mm=4000, z0_mm=z0, z1_mm=z1, width_mm=3000, height_mm=z1 - z0, area_m2=8.1, role="door_glass", opening_ids=[])],
    )


def decisions(absorbed="O2", door="O1"):
    return [
        dict(opening_id="O1", decision="door_in_curtain_wall", band_id="CW01", absorbed=False, note="门保留"),
        dict(opening_id="O2", decision="curtain_wall", band_id="CW01", absorbed=True, note="窗并入"),
        dict(opening_id="O3", decision="unresolved", band_id=None, absorbed=False, note="未决"),
        dict(opening_id="O4", decision="keep", band_id=None, absorbed=False, note="保留"),
    ]


def fixture():
    walls = [wall("W1", 0, 1000), wall("W2", 2000, 3000), wall("W3", 5000, 6000)]
    openings = [
        opening("O1", "G1", "door", 1000, 2000, 3900, 6600),
        opening("O2", "G2", "window", 3000, 4000, 3900, 6600),
        opening("O3", "G3", "unresolved", 6000, 6600, 3900, 6600),
        opening("O4", "G4", "window", 4000, 5000, 4800, 6300, sill=900),
    ]
    return walls, openings, [band(gaps=("G1", "G2"))]


def test_rectangle():
    profile = rectangle([0, 0], [1000, 0], 120)
    assert profile[0] == [0.0, -120.0] and profile[2] == [1000.0, 120.0]
    with pytest.raises(ValueError, match="长度"):
        rectangle([0, 0], [0, 0], 100)


def test_wall_runs_group():
    runs = wall_runs([wall("W1", 0, 1000), wall("W2", 2000, 3000)])
    assert len(runs) == 1
    assert runs[0]["run_id"] == "R1" and runs[0]["length_mm"] == 2000
    assert runs[0]["segment_ids"] == ["W1", "W2"]


def test_infill_lintel_sill_and_band():
    walls, openings, bands = fixture()
    runs = wall_runs(walls)
    parts, rows = infill_parts(openings, bands, runs)
    kinds = [(part["part_id"], part["kind"], part["z0_mm"], part["z1_mm"]) for part in parts]
    assert ("WL-O1", "lintel", 6600, 7200) in kinds
    assert ("WL-O2", "lintel", 6600, 7200) in kinds
    assert ("WL-O4", "lintel", 6300, 7200) in kinds
    assert ("WS-O4", "sill", 3900, 4800) in kinds
    assert not any(part["part_id"] == "WL-CW01" for part in parts)


def test_band_without_opening_gets_lintel_and_sill():
    walls = [wall("W1", 0, 1000)]
    parts, _ = infill_parts([], [band(gaps=("G9",), z0=4200)], wall_runs(walls))
    ids = {part["part_id"] for part in parts}
    assert "WL-CW01" in ids and "WS-CW01" in ids
    assert [part["height_mm"] for part in parts if part["part_id"] == "WS-CW01"] == [300]


def test_overlap_conflicts():
    walls, openings, bands = fixture()
    runs = wall_runs(walls)
    parts, _ = infill_parts(openings, bands, runs)
    assert overlap_conflicts(walls, parts) == []
    bad = dict(parts[0], part_id="BAD", profile_mm=[[0, -120], [500, -120], [500, 120], [0, 120], [0, -120]])
    assert overlap_conflicts(walls, [bad])


def test_duplicate_geometry():
    base = dict(category="door", z0_mm=3900, z1_mm=6300, profile_mm=[[0, 0], [10, 0], [10, 10], [0, 10]])
    found = duplicate_geometry([dict(base, component_id="A"), dict(base, component_id="B")])
    assert found == [dict(kept="A", removed="B")]


def test_build_merge_counts():
    walls, openings, bands = fixture()
    runs, components, rows, summary = build(walls, openings, bands, decisions(), [], [], {"F1": 0, "F2": 3900, "F3": 7200})
    assert summary["wall_runs"] == 1 and summary["wall_segments"] == 3
    assert summary["lintels"] == 3 and summary["sills"] == 1
    assert summary["doors"] == 1 and summary["windows"] == 1
    assert summary["curtain_walls"] == 1 and summary["curtain_panels"] == 1
    assert summary["absorbed_windows"] == ["O2"]
    assert summary["doors_in_curtain_wall"] == ["O1"]
    assert summary["unresolved"] == ["O3"]
    assert summary["duplicates"] == 0 and summary["conflicts"] == 0
    ids = {item["component_id"] for item in components}
    assert "WIN-O2" not in ids and "WIN-O4" in ids
    assert "D-O1" in ids and "CW01" in ids and "CW01-P001" in ids


def test_build_parents_and_areas():
    walls, openings, bands = fixture()
    runs, components, _, summary = build(walls, openings, bands, decisions(), [], [], {"F1": 0, "F2": 3900, "F3": 7200})
    run = runs[0]
    assert run["opening_ids"] == ["O1", "O2", "O4"]
    assert len(run["infill_ids"]) == 4
    assert run["net_area_mm2"] > run["segment_area_mm2"]
    assert run["volume_m3"] > 0 and run["opening_volume_m3"] > 0
    assert summary["wall_volume_m3"] == pytest.approx(sum(item["volume_m3"] for item in components if item["category"].startswith("wall_")), abs=1e-6)


def test_storey_assignment():
    walls, openings, bands = fixture()
    _, components, _, _ = build(walls, openings, bands, decisions(), [], [], {"F1": 0, "F2": 3900, "F3": 7200})
    assert all(item["storey_id"] == "F2" for item in components)


def test_demos():
    assert len(demos()) == 3
    assert demos()[0]["expect"]["absorbed"] == "O002"
    assert demos()[2]["expect"]["lintels"] == 17


def test_decisions_cover_openings():
    walls, openings, bands = fixture()
    _, _, rows, _ = build(walls, openings, bands, decisions(), [], [], {"F1": 0, "F2": 3900, "F3": 7200})
    kinds = [row["kind"] for row in rows]
    assert kinds.count("opening_in_curtain_wall") == 2
    assert kinds.count("window_absorbed") == 1
    assert kinds.count("unresolved_gap") == 1
    assert kinds.count("opening_kept") == 1
    assert {row["opening_id"] for row in rows} == {"O1", "O2", "O3", "O4"}


def test_curtain_panel_parent():
    walls, openings, bands = fixture()
    _, components, _, _ = build(walls, openings, bands, decisions(), [], [], {"F1": 0, "F2": 3900, "F3": 7200})
    panel = next(item for item in components if item["category"] == "curtain_panel")
    assert panel["parent_id"] == "CW01"
    assert panel["area_m2"] == 8.1


def test_unresolved_not_emitted():
    walls, openings, bands = fixture()
    _, components, _, _ = build(walls, openings, bands, decisions(), [], [], {"F1": 0, "F2": 3900, "F3": 7200})
    ids = {item["component_id"] for item in components}
    assert not any("O3" in key for key in ids)


def test_p23_p19_process_no_hardcoded_sample_counts(tmp_path):
    """P23 错例/泛化：P19 生产校验不应写死 001 的 154/80/66/2/8 等样例常数。"""
    import json
    from cad2bim import p19

    walls, openings, bands = fixture()
    p15_dir = tmp_path / "p15" / "R15"
    p16_dir = tmp_path / "p16" / "R16"
    p17_dir = tmp_path / "p17" / "R17"
    p18_dir = tmp_path / "p18" / "R18"
    for folder in (p15_dir, p16_dir, p17_dir, p18_dir):
        folder.mkdir(parents=True)
    (p15_dir / "report.json").write_text(
        json.dumps(dict(version="P15.1", ok=True, run_id="R15", case_key="sample:999", runs=1, segments=3)),
        "utf8",
    )
    (p16_dir / "report.json").write_text(
        json.dumps(dict(version="P16.1", ok=True, run_id="R16", case_key="sample:999", p15=str(p15_dir), doors=1, windows=2)),
        "utf8",
    )
    (p16_dir / "drawing.json").write_text(json.dumps(dict(walls=walls)), "utf8")
    (p16_dir / "openings.json").write_text(json.dumps(dict(openings=openings)), "utf8")
    (p17_dir / "report.json").write_text(
        json.dumps(dict(version="P17.1", ok=True, run_id="R17", case_key="sample:999", p16=str(p16_dir), bands=1, panels=1, absorbed_windows=["O2"])),
        "utf8",
    )
    (p17_dir / "curtain_walls.json").write_text(json.dumps(dict(bands=bands)), "utf8")
    (p17_dir / "dedupe.json").write_text(json.dumps(dict(rows=decisions())), "utf8")
    (p18_dir / "report.json").write_text(
        json.dumps(
            dict(
                version="P18.1",
                ok=True,
                run_id="R18",
                case_key="sample:999",
                storey_id="F2",
                p17=str(p17_dir),
                p16=str(p16_dir),
                stairs=0,
                flights=0,
                landings=0,
                stair_rails=0,
                terrace_rails=0,
                storeys=[
                    dict(storey_id="F1", z_mm=0),
                    dict(storey_id="F2", z_mm=3900),
                    dict(storey_id="F3", z_mm=7200),
                ],
            )
        ),
        "utf8",
    )
    (p18_dir / "stairs.json").write_text(json.dumps(dict(stairs=[])), "utf8")
    (p18_dir / "railings.json").write_text(json.dumps(dict(rails=[])), "utf8")
    run, report = p19.process(p18_dir, root=tmp_path / "out")
    assert report["ok"] and report["case_key"] == "sample:999"
    assert report["components"] == 11
    assert (run / "model.json").is_file()


def test_p23_p19_rejects_cross_case_chain(tmp_path):
    """P23 错例：P19 必须拦截上游异题串批。"""
    import json
    from cad2bim import p19

    walls, openings, bands = fixture()
    p15_dir = tmp_path / "p15" / "R15"
    p16_dir = tmp_path / "p16" / "R16"
    p17_dir = tmp_path / "p17" / "R17"
    p18_dir = tmp_path / "p18" / "R18"
    for folder in (p15_dir, p16_dir, p17_dir, p18_dir):
        folder.mkdir(parents=True)
    (p15_dir / "report.json").write_text(
        json.dumps(dict(version="P15.1", ok=True, run_id="R15", case_key="sample:002", runs=1, segments=3)),
        "utf8",
    )
    (p16_dir / "report.json").write_text(
        json.dumps(dict(version="P16.1", ok=True, run_id="R16", case_key="sample:001", p15=str(p15_dir), doors=1, windows=2)),
        "utf8",
    )
    (p16_dir / "drawing.json").write_text(json.dumps(dict(walls=walls)), "utf8")
    (p16_dir / "openings.json").write_text(json.dumps(dict(openings=openings)), "utf8")
    (p17_dir / "report.json").write_text(
        json.dumps(dict(version="P17.1", ok=True, run_id="R17", case_key="sample:001", p16=str(p16_dir), bands=1, panels=1, absorbed_windows=["O2"])),
        "utf8",
    )
    (p17_dir / "curtain_walls.json").write_text(json.dumps(dict(bands=bands)), "utf8")
    (p17_dir / "dedupe.json").write_text(json.dumps(dict(rows=decisions())), "utf8")
    (p18_dir / "report.json").write_text(
        json.dumps(
            dict(
                version="P18.1",
                ok=True,
                run_id="R18",
                case_key="sample:001",
                storey_id="F2",
                p17=str(p17_dir),
                p16=str(p16_dir),
                stairs=0,
                flights=0,
                landings=0,
                stair_rails=0,
                terrace_rails=0,
                storeys=[dict(storey_id="F1", z_mm=0), dict(storey_id="F2", z_mm=3900), dict(storey_id="F3", z_mm=7200)],
            )
        ),
        "utf8",
    )
    (p18_dir / "stairs.json").write_text(json.dumps(dict(stairs=[])), "utf8")
    (p18_dir / "railings.json").write_text(json.dumps(dict(rails=[])), "utf8")
    with pytest.raises(ValueError, match="题号|异题"):
        p19.process(p18_dir, root=tmp_path / "out")


def test_p24_merge_accepts_structure_with_holes_eccentricity_and_roof_mesh():
    """P24 错例/验证：geo/merge.build 须支持接入柱(偏心)、梁、带洞板、筏板与三角网坡屋面。"""
    walls, openings, bands = fixture()
    structure_items = [
        dict(
            element_id="F2-KZ-1",
            category="column",
            storey_id="F2",
            ifc_class="IfcColumn",
            predefined_type="COLUMN",
            geometry_type="vertical_extrusion",
            z_bottom_mm=3800.0,
            z_top_mm=7100.0,
            module="P11",
            run_id="R11",
            group="columns",
            source_path="parts_columns.json",
            source_sha256="a" * 64,
            element=dict(
                element_id="F2-KZ-1",
                category="column",
                ifc_class="IfcColumn",
                predefined_type="COLUMN",
                storey_id="F2",
                geometry_type="vertical_extrusion",
                profile_mm=[[10000, 10000], [10400, 10000], [10400, 10400], [10000, 10400], [10000, 10000]],
                holes_mm=[],
                z_bottom_mm=3800.0,
                z_top_mm=7100.0,
                offset_mm=[55.0, -80.0],
                provenance=dict(file="structure.dxf", view_id="sample:001/S/1"),
            ),
        ),
        dict(
            element_id="F2-S-HOLE",
            category="slab",
            storey_id="F2",
            ifc_class="IfcSlab",
            predefined_type="FLOOR",
            geometry_type="vertical_extrusion",
            z_bottom_mm=3680.0,
            z_top_mm=3800.0,
            module="P12",
            run_id="R12",
            group="frame",
            source_path="canonical_elements.json",
            source_sha256="b" * 64,
            element=dict(
                element_id="F2-S-HOLE",
                category="slab",
                ifc_class="IfcSlab",
                predefined_type="FLOOR",
                storey_id="F2",
                geometry_type="vertical_extrusion",
                profile_mm=[[20000, 20000], [24000, 20000], [24000, 23000], [20000, 23000], [20000, 20000]],
                holes_mm=[[[21000, 21000], [22000, 21000], [22000, 22000], [21000, 22000], [21000, 21000]]],
                z_bottom_mm=3680.0,
                z_top_mm=3800.0,
                provenance=dict(file="structure.dxf", view_id="sample:001/S/2"),
            ),
        ),
        dict(
            element_id="ROOF-MESH-1",
            category="roof",
            storey_id="RF",
            ifc_class="IfcSlab",
            predefined_type="ROOF",
            geometry_type="triangulated_mesh",
            z_bottom_mm=10360.0,
            z_top_mm=11000.0,
            module="P13",
            run_id="R13",
            group="roof",
            source_path="roof/parts.json",
            source_sha256="c" * 64,
            element=dict(
                element_id="ROOF-MESH-1",
                category="slab",
                ifc_class="IfcSlab",
                predefined_type="ROOF",
                storey_id="RF",
                geometry_type="triangulated_mesh",
                profile_mm=[[30000, 30000], [32000, 30000], [32000, 32000], [30000, 32000], [30000, 30000]],
                holes_mm=[],
                vertices_mm=[
                    [30000.0, 30000.0, 10360.0],
                    [32000.0, 30000.0, 10360.0],
                    [32000.0, 32000.0, 10860.0],
                    [30000.0, 32000.0, 10860.0],
                    [30000.0, 30000.0, 10500.0],
                    [32000.0, 30000.0, 10500.0],
                    [32000.0, 32000.0, 11000.0],
                    [30000.0, 32000.0, 11000.0],
                ],
                faces=[
                    [0, 2, 1], [0, 3, 2],
                    [4, 5, 6], [4, 6, 7],
                    [0, 1, 5], [0, 5, 4],
                    [1, 2, 6], [1, 6, 5],
                    [2, 3, 7], [2, 7, 6],
                    [3, 0, 4], [3, 4, 7],
                ],
                z_bottom_mm=10360.0,
                z_top_mm=11000.0,
                thickness_mm=140.0,
                provenance=dict(file="structure.dxf", view_id="sample:001/S/3"),
            ),
        ),
    ]
    _, components, _, summary = build(
        walls,
        openings,
        bands,
        decisions(),
        [],
        [],
        {"F1": 0, "F2": 3900, "F3": 7200},
        structure_items=structure_items,
    )
    by_id = {c["component_id"]: c for c in components}
    assert summary["structure_components"] == 3
    assert by_id["F2-KZ-1"]["offset_mm"] == [55.0, -80.0]
    assert len(by_id["F2-S-HOLE"]["holes_mm"]) == 1
    assert by_id["F2-S-HOLE"]["volume_m3"] == pytest.approx(1.32, abs=1e-6)
    assert by_id["ROOF-MESH-1"]["category"] == "roof"
    assert by_id["ROOF-MESH-1"]["geometry_type"] == "triangulated_mesh"
    assert len(by_id["ROOF-MESH-1"]["vertices_mm"]) == 8
    assert by_id["ROOF-MESH-1"]["volume_m3"] == pytest.approx(0.56, abs=1e-6)


def test_p24_merge_rejects_overlapping_structure_elements():
    """P24 错例：同标高空间相交的结构件必须检出并拦截。"""
    walls, openings, bands = fixture()
    box_el = dict(
        element_id="B1",
        category="beam",
        ifc_class="IfcBeam",
        predefined_type="BEAM",
        storey_id="F2",
        geometry_type="vertical_extrusion",
        profile_mm=[[10000, 10000], [12000, 10000], [12000, 10240], [10000, 10240], [10000, 10000]],
        holes_mm=[],
        z_bottom_mm=3000.0,
        z_top_mm=3800.0,
        provenance=dict(file="structure.dxf", view_id="sample:001/S/1"),
    )
    box_el2 = dict(
        box_el,
        element_id="B2",
        profile_mm=[[11000, 10000], [13000, 10000], [13000, 10240], [11000, 10240], [11000, 10000]],
    )
    items = [
        dict(element_id="B1", category="beam", storey_id="F2", element=box_el),
        dict(element_id="B2", category="beam", storey_id="F2", element=box_el2),
    ]
    with pytest.raises(ValueError, match="冲突|重叠|相交"):
        build(
            walls,
            openings,
            bands,
            decisions(),
            [],
            [],
            {"F1": 0, "F2": 3900, "F3": 7200},
            structure_items=items,
        )


@needs_artifacts(CODEX_BASE + "/p19/sample/20261222-180859-588111/model.json", P18_DIR, P11_DIR, P12_DIR, P13_DIR)
def test_p24_p19_and_acceptance_geometry_with_41_structures(tmp_path):
    """P24 实测回归：P19 接入 41 个结构件后共 195 条，原 154 条不变，P20 漏建归零，验收几何与错例检出通过。"""
    import hashlib
    import json
    from pathlib import Path
    from cad2bim import p19, p20
    from cad2bim.eval.codex_acceptance.geometry import codex_model

    base_root = Path("artifacts/codex_acceptance/20261222-180839-993344")
    p18_dir = base_root / "p18/sample/20261222-180859-406003"
    p11_dir = base_root / "p11/001/20261222-180841-371634"
    p12_dir = Path("artifacts/p12/sample/20261221-185042-507947")
    p13_dir = Path("artifacts/p13/sample/20261222-123818-687302")
    baseline_model = json.loads((base_root / "p19/sample/20261222-180859-588111/model.json").read_text("utf8"))

    run_p19, rep_p19 = p19.process(p18_dir, root=tmp_path, p11=p11_dir, p12=p12_dir, p13=p13_dir)
    assert rep_p19["version"] == "P19.2" and rep_p19["components"] == 195
    merged_model = json.loads((run_p19 / "model.json").read_text("utf8"))
    # 原 154 条逐项核对完全保留
    assert merged_model["components"][:154] == baseline_model["components"]

    # P20 核对漏建归零
    run_p20, rep_p20 = p20.process(run_p19, root=tmp_path)
    assert rep_p20["missing_structure"] == 0 and rep_p20["missing_total"] == 0 and rep_p20["overbuilt_total"] == 0

    # 验收几何适配独立回读（不读标准答案）
    frozen = dict(
        chain=dict(P19=str(run_p19)),
        sha256=hashlib.sha256((run_p19 / "model.json").read_bytes()).hexdigest(),
        case_key="sample:001",
        components=195,
    )
    (tmp_path / "frozen.json").write_text(json.dumps(frozen), "utf8")
    geom_items, excluded, _ = codex_model(tmp_path)
    assert len(geom_items) == 176  # 135 围护楼梯 + 41 结构
    assert len(excluded) == 19
    by_cat = {}
    for g in geom_items:
        by_cat[g["cat"]] = by_cat.get(g["cat"], 0) + 1
    assert by_cat["column"] == 12 and by_cat["beam"] == 11 and by_cat["slab"] == 18  # 11板 + 1筏板 + 6屋面

    # 100 mm 临时偏移错例、删件错例、同数量编号替换错例均须检出
    from cad2bim.geo.compare import actual_inventory, build as compare_build, collect_structure_expected
    struct_pack = collect_structure_expected(p11_dir, p12_dir, p13_dir, "sample:001")
    comps_shift = json.loads((run_p19 / "model.json").read_text("utf8"))["components"]
    for c in comps_shift:
        if c["component_id"] == "F2-KZ6-3-A-A6C":
            c["profile_mm"] = [[pt[0] + 100.0, pt[1]] for pt in c["profile_mm"]]
    _, _, _, sum_shift = compare_build(
        dict(column=12, beam=11, slab=11, foundation=1, roof=6),
        actual_inventory(comps_shift),
        comps_shift,
        merged_model["wall_runs"],
        [], [], [], [], [],
        {},
        structure_items=struct_pack["items"],
        case_key="sample:001",
    )
    assert sum_shift["shifts"] == 1

    comps_del = [c for c in merged_model["components"] if c["component_id"] != "BASE-1"]
    _, _, _, sum_del = compare_build(
        dict(column=12, beam=11, slab=11, foundation=1, roof=6),
        actual_inventory(comps_del),
        comps_del,
        merged_model["wall_runs"],
        [], [], [], [], [],
        {},
        structure_items=struct_pack["items"],
        case_key="sample:001",
    )
    assert sum_del["missing_structure"] == 1

    comps_sub = json.loads((run_p19 / "model.json").read_text("utf8"))["components"]
    for c in comps_sub:
        if c["component_id"] == "F2-KL2-1":
            c["component_id"] = "F2-KL2-FAKE"
    _, _, _, sum_sub = compare_build(
        dict(column=12, beam=11, slab=11, foundation=1, roof=6),
        actual_inventory(comps_sub),
        comps_sub,
        merged_model["wall_runs"],
        [], [], [], [], [],
        {},
        structure_items=struct_pack["items"],
        case_key="sample:001",
    )
    assert sum_sub["missing_structure"] == 1 and sum_sub["overbuilt_total"] >= 1
