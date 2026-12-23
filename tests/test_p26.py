"""P26 多层围护合拢、防复制、未决洞口与跨层交接核查测试。"""

from copy import deepcopy
from pathlib import Path

import pytest

from cad2bim.geo.p26_enclosure import audit_interfaces
from cad2bim.p02 import load


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]


def _clean_scene():
    bounds = {"F1": (0.0, 3900.0), "F2": (3900.0, 7200.0)}
    runs = [
        dict(run_id="F1-R1", storey_id="F1"),
        dict(run_id="F2-R1", storey_id="F2"),
    ]
    components = [
        dict(component_id="S-column-F1-C1", category="column", storey_id="F1", parent_id=None, profile_mm=_rect(0, 0, 400, 400), z0_mm=-800.0, z1_mm=3800.0),
        dict(component_id="F1-W1", category="wall_segment", storey_id="F1", parent_id="F1-R1", profile_mm=_rect(400, 0, 3000, 240), z0_mm=0.0, z1_mm=3900.0),
        dict(component_id="F2-W1", category="wall_segment", storey_id="F2", parent_id="F2-R1", profile_mm=_rect(600, 0, 3400, 240), z0_mm=3900.0, z1_mm=7200.0),
        dict(component_id="S-slab-F2-S1", category="slab", storey_id="F2", parent_id=None, profile_mm=_rect(0, 5000, 4000, 8000), holes_mm=[], z0_mm=3680.0, z1_mm=3800.0),
        dict(component_id="ST01", category="stair", storey_id="F2", parent_id=None, z0_mm=0.0, z1_mm=3900.0),
        dict(component_id="ST01-F1", category="stair_flight", storey_id="F2", parent_id="ST01", start_mm=[8000, 6700], end_mm=[11000, 6700], y0_mm=6700, y1_mm=7900, z0_mm=0.0, z1_mm=2340.0),
    ]
    decisions = [
        dict(storey_id="F1", kind="unresolved_gap", opening_id="F1-O009"),
        dict(storey_id="F2", kind="window_absorbed", opening_id="F2-O001", band_id="F2-CW01"),
    ]
    return components, runs, decisions, bounds


def test_clean_interface_audit_passes():
    result = audit_interfaces(*_clean_scene())
    assert result["ok"] is True
    assert result["issue_count"] == 0
    assert result["column_wall_overlaps"] == 0
    assert result["column_wall_contacts"] >= 1


def test_detects_copied_storey_walls():
    comps, runs, decs, bounds = _clean_scene()
    # 复制二层墙到一层
    comps[1]["profile_mm"] = deepcopy(comps[2]["profile_mm"])
    res = audit_interfaces(comps, runs, decs, bounds)
    assert not res["ok"]
    assert any(i["kind"] == "copied_storey_walls" for i in res["issues"])


def test_detects_unresolved_gap_filled():
    comps, runs, decs, bounds = _clean_scene()
    comps.append(dict(component_id="F1-D-O009", category="door", storey_id="F1", parent_id="F1-R1", opening_id="F1-O009", profile_mm=_rect(3000, 0, 3900, 240), z0_mm=0.0, z1_mm=2400.0))
    res = audit_interfaces(comps, runs, decs, bounds)
    assert not res["ok"]
    assert any(i["kind"] == "unresolved_filled" for i in res["issues"])


def test_detects_duplicate_absorbed_window():
    comps, runs, decs, bounds = _clean_scene()
    comps.append(dict(component_id="F2-WIN-O001", category="window", storey_id="F2", parent_id="F2-R1", opening_id="F2-O001", profile_mm=_rect(1000, 0, 3400, 240), z0_mm=3900.0, z1_mm=6600.0))
    res = audit_interfaces(comps, runs, decs, bounds)
    assert not res["ok"]
    assert any(i["kind"] == "duplicate_absorbed_window" for i in res["issues"])


def test_detects_column_wall_overlap():
    comps, runs, decs, bounds = _clean_scene()
    comps[1]["profile_mm"] = _rect(200, 0, 3000, 240)
    res = audit_interfaces(comps, runs, decs, bounds)
    assert not res["ok"]
    assert any(i["kind"] == "column_wall_overlap" for i in res["issues"])


def test_detects_stair_blocked_by_slab():
    comps, runs, decs, bounds = _clean_scene()
    comps.append(dict(component_id="S-slab-BLOCK", category="slab", storey_id="F2", parent_id=None, profile_mm=_rect(8500, 6500, 10500, 8000), holes_mm=[], z0_mm=1800.0, z1_mm=1920.0))
    res = audit_interfaces(comps, runs, decs, bounds)
    assert not res["ok"]
    assert any(i["kind"] == "stair_blocked_by_slab" for i in res["issues"])


def test_detects_elevation_out_of_storey():
    comps, runs, decs, bounds = _clean_scene()
    comps.append(dict(component_id="F2-D-BAD", category="door", storey_id="F2", parent_id="F2-R1", opening_id="F2-O099", profile_mm=_rect(3000, 0, 3900, 240), z0_mm=0.0, z1_mm=2400.0))
    res = audit_interfaces(comps, runs, decs, bounds)
    assert not res["ok"]
    assert any(i["kind"] == "elevation_out_of_storey" for i in res["issues"])


def test_detects_copied_storey_walls_even_reversed():
    comps, runs, decs, bounds = _clean_scene()
    # 复制二层墙到一层并逆转顶点顺序，仍须检出
    comps[1]["profile_mm"] = list(reversed(deepcopy(comps[2]["profile_mm"])))
    res = audit_interfaces(comps, runs, decs, bounds)
    assert not res["ok"]
    assert any(i["kind"] == "copied_storey_walls" for i in res["issues"])


def test_detects_sill_curtain_wall_3d_overlap():
    comps, runs, decs, bounds = _clean_scene()
    comps.append(
        dict(
            component_id="F2-CW01",
            category="curtain_wall",
            storey_id="F2",
            parent_id=None,
            vertical=False,
            plane_mm=120.0,
            u0_mm=4000.0,
            u1_mm=6500.0,
            thickness_mm=240.0,
            z0_mm=3900.0,
            z1_mm=6600.0,
        )
    )
    comps.append(
        dict(
            component_id="F2-WS-O014",
            category="wall_sill",
            storey_id="F2",
            parent_id="F2-R1",
            profile_mm=_rect(4000, 0, 6500, 240),
            z0_mm=3900.0,
            z1_mm=4200.0,
        )
    )
    res = audit_interfaces(comps, runs, decs, bounds)
    assert not res["ok"]
    assert any(i["kind"] == "infill_curtain_wall_overlap" for i in res["issues"])


def test_detects_stair_flight_low_headroom():
    comps, runs, decs, bounds = _clean_scene()
    # 楼板底标高仅比梯段顶高 500 mm（< 2000 mm），必须检出
    comps.append(dict(component_id="S-slab-LOW", category="slab", storey_id="F2", parent_id=None, profile_mm=_rect(8500, 6500, 10500, 8000), holes_mm=[], z0_mm=2840.0, z1_mm=2960.0))
    res = audit_interfaces(comps, runs, decs, bounds)
    assert not res["ok"]
    assert any(i["kind"] == "stair_blocked_by_slab" for i in res["issues"])


def test_p14_does_not_bypass_allow_xy_only_false():
    from cad2bim import p14

    p25_root = Path(__file__).resolve().parents[1] / "artifacts/p25/sample"
    runs = sorted(
        (d for d in p25_root.iterdir() if (d / "report.json").is_file() and load(d / "report.json").get("ok")),
        key=lambda d: d.name,
    ) if p25_root.is_dir() else []
    if not runs:
        pytest.skip("尚无已完成的 P25 批次")
    f1_p11 = Path(load(runs[-1] / "report.json")["p11_runs"]["F1"])
    with pytest.raises(ValueError, match="标高未就绪"):
        p14.process(f1_p11, allow_xy_only=False)


def test_enclosure_uses_dedupe_band_id_for_sill_trim():
    from cad2bim.geo.p26_enclosure import build_storey_enclosure

    walls = [
        dict(id="W1", run_id="R1", thickness_mm=240.0, length_mm=2000.0, profile_mm=_rect(0, 0, 2000, 240)),
    ]
    openings = [
        dict(
            opening_id="O014",
            gap_id="G999",
            category="window",
            host_run_id="R1",
            host_wall_id="W1",
            start_mm=[2000.0, 120.0],
            end_mm=[4500.0, 120.0],
            wall_thickness_mm=240.0,
            width_mm=2500.0,
            height_mm=2400.0,
            sill_mm=300.0,
            z_bottom_mm=7500.0,
            z_top_mm=9900.0,
            void_profile_mm=_rect(2000, 0, 4500, 240),
        )
    ]
    bands = [
        dict(
            band_id="CW04",
            facade="北",
            vertical=False,
            plane_mm=120.0,
            u0_mm=2000.0,
            u1_mm=4500.0,
            z0_mm=7200.0,
            z1_mm=9900.0,
            thickness_mm=240.0,
            panel_count=1,
            glass_area_m2=6.75,
            gap_ids=["G_OTHER"],
            wall_ids=["W1"],
            panels=[dict(panel_id="CW04-P001", u0_mm=2000.0, u1_mm=4500.0, z0_mm=7300.0, z1_mm=9800.0, role="window_glass", opening_ids=["O014"], area_m2=6.25)],
        )
    ]
    dedupe_rows = [dict(opening_id="O014", decision="curtain_wall", band_id="CW04", absorbed=True)]
    _, comps, decs, _ = build_storey_enclosure("F3", 7200.0, 10500.0, walls, openings, bands, dedupe_rows)
    # 窗下墙被按 CW04 底标高 7200 裁剪（不再生成 7200..7500），过梁保留且 provenance.band = F3-CW04
    assert not any(c["category"] == "wall_sill" for c in comps)
    lintel = next(c for c in comps if c["category"] == "wall_lintel")
    assert lintel["provenance"]["band"] == "F3-CW04"
    assert any(d["kind"] == "sill_trimmed_by_curtain_wall" and d["band_id"] == "F3-CW04" for d in decs)


def test_latest_p26_batch_if_present():
    p26_root = Path(__file__).resolve().parents[1] / "artifacts/p26/sample"
    runs = sorted(
        (d for d in p26_root.iterdir() if (d / "report.json").is_file()),
        key=lambda d: d.name,
    ) if p26_root.is_dir() else []
    if not runs:
        pytest.skip("尚无已完成的 P26 批次")
    report = load(runs[-1] / "report.json")
    assert report["version"] == "P26.1"
    assert report["reference_read"] is False
    assert report["filled_mm"] == 0 and report["walls_added_mm"] == 0
    assert report["interface_audit"]["ok"] is True
    assert report["interface_audit"]["column_wall_overlaps"] == 0
    assert report["interface_audit"]["infill_curtain_wall_overlaps"] == 0
    # 核实三层独立运行且墙段数互不相同（防复制二层）
    per = report["per_storey_summary"]
    assert set(per) == {"F1", "F2", "F3"}
    assert len({per[s]["wall_segments"] for s in ("F1", "F2", "F3")}) == 3
