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
