"""Codex 通用化改造（方案 B）与统一 CLI 回归及泛化测试。"""

from pathlib import Path
import zipfile

import pytest

from cad2bim.codex_cli import package_ifc_zip
from cad2bim.geo.curtains import build as build_curtains, derive_facade_bounds, halves, storey_window
from cad2bim.geo.openings import category as opening_category, opening as build_opening, parse_schedule
from cad2bim.geo.p25_structure import validate_structure
from cad2bim.geo.p26_enclosure import build_stairs_components
from cad2bim.geo.p27_export import export_full_model_to_ifc
from cad2bim.geo.stairs import storey_flights, terrace_rails
from cad2bim.io.requirements import read_spec


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]


def test_preliminary_instructions_all_parse_in_memory(tmp_path):
    zp = Path(r"D:\AI4E-2026-preliminary-cad2bim.zip")
    if not zp.is_file():
        pytest.skip("初赛压缩包不存在")
    with zipfile.ZipFile(zp) as zf:
        for i in range(1, 11):
            cid = f"{i:03d}"
            md = tmp_path / f"{cid}.md"
            md.write_bytes(zf.read(f"{cid}/instruction.md"))
            spec = read_spec(md, cid)
            assert spec["output_file"] == f"{cid}.ifc"
            assert spec["unit"] == "mm"
            assert spec["datum_mm"] == 0.0
            assert spec["competition_pack"] is True
            if cid == "003":
                assert spec["origin_axes"] == ["A", "4"]
                assert spec["pos_y_axes"] == ["4", "3"]
            if cid == "005":
                assert spec["origin_axes"] == ["D-1", "D-A"]
                assert spec["ref_storey_offset"]["offset_xy_mm"] == [0.0, 10000.0]
            if cid == "006":
                assert spec["origin_axes"] == ["2-1", "2-A"]
            if cid == "008":
                assert spec["origin_axes"] == ["1/01", "1/0A"]


def test_curtains_dynamic_bounds_and_single_or_empty_elevations():
    # 平移至 (+50000, -30000) 后的动态立面边界
    gaps = [
        dict(id="G1", line=[1, 0, -30000], start=[50500, -30000], end=[53500, -30000], thickness_mm=240, before="W1"),
        dict(id="G2", line=[1, 0, -14000], start=[50500, -14000], end=[53500, -14000], thickness_mm=240, before="W2"),
    ]
    b = derive_facade_bounds(gaps)
    assert b["south"] == pytest.approx(-28500.0)
    assert b["north"] == pytest.approx(-15500.0)

    # 任意 5 层建筑（支持 F5，不再限于 F1-F3）
    floors = [dict(storey_id=f"F{k}", arch_finish_z_mm=(k - 1) * 3500.0) for k in range(1, 7)]
    assert storey_window(floors, "F5") == (14000.0, 3500.0)

    # 单幅立面网格（不再要求 len == 2）
    rows = [
        dict(id=f"H{k}", handle=f"H{k}", type="LINE", layer="GRID-MAIN", bbox_mm=[0, y, 15000, y], closed=False)
        for k, y in enumerate((0, 3500, 7000))
    ]
    gs = halves(rows, [-1000, -1000, 16000, 9000])
    assert len(gs) == 1

    # 无立面且 allow_empty=True 时安全返回 0 条幕墙带
    bands, dedupe, summary, facades = build_curtains([], gaps, [], floors, storey_id="F5", allow_empty=True)
    assert bands == [] and summary["bands"] == 0 and facades == []


def test_stairs_translated_clustering_and_custom_layers():
    dx, dy = 25000.0, 18000.0
    rows = []
    # 自定义图层 STRS-PLAN，平移后识别双跑踏步
    for k in range(10):
        x = dx + k * 280.0
        rows.append(dict(id=f"S{k}", handle=f"S{k}", type="LINE", layer="STRS-PLAN", bbox_mm=[x, dy, x, dy + 1200.0], paths_mm=[[[x, dy], [x, dy + 1200.0]]]))
        rows.append(dict(id=f"N{k}", handle=f"N{k}", type="LINE", layer="STRS-PLAN", bbox_mm=[x, dy + 2100.0, x, dy + 3300.0], paths_mm=[[[x, dy + 2100.0], [x, dy + 3300.0]]]))
    # 平台东边线
    rows.append(dict(id="E1", handle="E1", type="LINE", layer="STRS-PLAN", bbox_mm=[dx + 3720.0, dy + 1200.0, dx + 3720.0, dy + 2100.0], paths_mm=[[[dx + 3720.0, dy + 1200.0], [dx + 3720.0, dy + 2100.0]]]))
    got = storey_flights(rows)
    assert got["south"]["x0_mm"] == pytest.approx(dx)
    assert got["north"]["y0_mm"] == pytest.approx(dy + 2100.0)
    assert got["landing_edge_mm"] == pytest.approx(dx + 3720.0)

    # 自定义栏杆图层并保留真实 storey_id
    rails = terrace_rails(
        [dict(layer="RAIL-GUARD", paths_mm=[[[100, 100], [100, 1500], [2500, 1500]]])],
        base=7000.0,
        storey_id="F4",
    )
    assert len(rails) == 1 and rails[0]["storey_id"] == "F4"

    # P26 聚合保留真实 storey_id（不再将非 ST02 一律写死为 F2）
    comps = build_stairs_components(
        [dict(stair_id="ST03", lower_storey="F3", upper_storey="F4", z_bottom_mm=7000.0, z_top_mm=10500.0, landing_level_mm=8750.0, risers=20, volume_m3=1.2, flights=[], landing=dict(landing_id="ST03-L1", z_bottom_mm=8630.0, z_top_mm=8750.0, x0_mm=0, x1_mm=1000, y0_mm=0, y1_mm=1000, width_mm=1000, depth_mm=1000, volume_m3=0.12))],
        rails + [dict(rail_id="ST03-R1", kind="stair_handrail", storey_id="F4", path=[[0, 0, 7900], [1000, 0, 9650]], height_mm=900, z_top_mm=9650, length_mm=2000, posts=3)],
    )
    by_id = {c["component_id"]: c for c in comps}
    assert by_id["ST03-R1"]["storey_id"] == "F4"
    assert by_id["TR01"]["storey_id"] == "F4"


def test_openings_schedule_fallback_and_extended_prefixes():
    assert opening_category("FM0921") == "door"
    assert opening_category("LC1518") == "window"
    rows = [
        dict(id="C1", type="TEXT", layer="TABLE-DW", text="FM0921", anchor_mm=[100.0, 200.0]),
        dict(id="S1", type="TEXT", layer="TABLE-DW", text="900x2100", anchor_mm=[600.0, 200.0]),
        dict(id="C2", type="TEXT", layer="TABLE-DW", text="LC1518", anchor_mm=[100.0, 500.0]),
        dict(id="S2", type="TEXT", layer="TABLE-DW", text="1500x1800", anchor_mm=[600.0, 500.0]),
    ]
    sch = parse_schedule(rows)
    assert set(sch["by_code"].keys()) == {"FM0921", "LC1518"}
    assert sch["by_code"]["FM0921"]["category"] == "door"
    assert sch["by_code"]["LC1518"]["category"] == "window"


def test_p25_validate_structure_checks_all_adjacent_storeys():
    def col(cid, sid, z0, z1):
        return dict(
            component_id=f"S-column-{cid}",
            element_id=cid,
            category="column",
            ifc_class="IfcColumn",
            storey_id=sid,
            geometry_type="vertical_extrusion",
            profile_mm=_rect(0, 0, 400, 400),
            holes_mm=[],
            z0_mm=z0,
            z1_mm=z1,
            parent_id=None,
            provenance=dict(file="structure.dxf"),
        )

    floors = [dict(storey_id=f"F{k}", arch_finish_z_mm=(k - 1) * 3500.0, struct_top_z_mm=(k - 1) * 3500.0) for k in range(1, 5)]
    # 地面层有真实结构板顶时，显式传入 no_struct_slab_storeys=() 正常放行
    ok_cols = [col("C1", "F1", 0, 3400), col("C2", "F2", 3400, 6900), col("C3", "F3", 6900, 10400), col("C4", "F4", 10400, 13900)]
    summary = validate_structure(ok_cols, floors, dict(ready_3d=False), no_struct_slab_storeys=())
    assert summary["total"] == 4

    # F3->F4 断开 100 mm 必须被检出（此前仅查 F1->F2 和 F2->F3）
    bad_cols = [col("C1", "F1", 0, 3400), col("C2", "F2", 3400, 6900), col("C3", "F3", 6900, 10400), col("C4", "F4", 10500, 13900)]
    with pytest.raises(ValueError, match="F3"):
        validate_structure(bad_cols, floors, dict(ready_3d=False), no_struct_slab_storeys=())


def test_p27_export_rejects_missing_case_key(tmp_path):
    doc = dict(
        unit="mm",
        storeys=[dict(storey_id="F1", z_mm=0.0)],
        components=[
            dict(
                component_id="C1",
                category="column",
                storey_id="F1",
                parent_id=None,
                profile_mm=_rect(0, 0, 400, 400),
                z0_mm=0.0,
                z1_mm=3000.0,
            )
        ],
    )
    with pytest.raises(ValueError, match="case_key"):
        export_full_model_to_ifc(doc, tmp_path / "x.ifc")


def test_package_ifc_zip_root_layout(tmp_path):
    for cid in ("001", "002"):
        d = tmp_path / "out" / cid
        d.mkdir(parents=True)
        (d / f"{cid}.ifc").write_text("ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n" * 4, "utf8")
    zp = tmp_path / "submit.zip"
    info = package_ifc_zip(tmp_path / "out", zp, ["001", "002"])
    assert info["names"] == ["001.ifc", "002.ifc"]
    with zipfile.ZipFile(zp) as zf:
        assert zf.namelist() == ["001.ifc", "002.ifc"]
    with pytest.raises(ValueError, match="缺少导出"):
        package_ifc_zip(tmp_path / "out", tmp_path / "bad.zip", ["001", "003"])


def test_opening_clipped_center_stays_inside_gap():
    gap = dict(
        id="G013",
        type="door",
        before="W1",
        after="W2",
        start=[0.0, 0.0],
        end=[900.0, 0.0],
        length_mm=900.0,
        thickness_mm=120.0,
    )
    found = dict(
        block=dict(
            id="B1",
            handle="B1",
            name="D09",
            layer="DOOR",
            insert_path=[],
            attribs={},
            bbox_mm=[-30.0, -60.0, 902.1, 60.0],
        ),
        entry=dict(
            code="M0924",
            raw_code="M0924",
            width_mm=900,
            height_mm=2400,
            category="door",
            sill_mm=0,
            code_id="T1",
            size_id="T2",
        ),
        span_mm=932.1,
        depth_mm=120.0,
        center_mm=-16.035142,
        normal_mm=0.0,
    )
    op = build_opening(gap, found, 0.0)
    assert op["start_mm"][0] >= -1e-6
    assert op["end_mm"][0] <= 900.0 + 1e-6
    assert op["center_mm"][0] == pytest.approx(0.5 * (op["start_mm"][0] + op["end_mm"][0]), abs=1e-4)
