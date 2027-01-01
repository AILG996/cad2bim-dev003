# -*- coding: utf-8 -*-
"""
Unit & synthetic integration tests for Phase 2B-1:
- Building Contract Compiler + Post-Build Check wired end-to-end inside `run_pipeline_v01`
- `--ai-mode` flag on `pipeline_v01` and `batch_v01` with zero network calls in offline mode
  and `MultiProviderClient` instantiation strictly in `openai_compatible` mode
- Secret scrubbing for `DEEPSEEK_API_KEY` across persisted artifacts
- `_apply_envelope_and_rebind` basement-wall envelope exemption, adjacent-storey column
  continuity rescue, physical connection rescue, and strict `has_main_building_only=True` gating

All tests are 100% synthetic and offline (ZERO paid external API calls).
"""

from __future__ import annotations

import json
from pathlib import Path
import urllib.request

import ezdxf
import pytest
from shapely.geometry import box

from cad2bim import batch_v01, pipeline_v01
from cad2bim.pipeline_v01 import (
    _apply_envelope_and_rebind,
    _rescue_connected_outside_elements,
    _scrub_artifact_secrets,
    run_pipeline_v01,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rect_poly(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _make_elem(
    eid: str,
    cat: str,
    sid: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    zb: float = 0.0,
    zt: float = 3600.0,
    handles: list[str] | None = None,
) -> dict:
    return {
        "element_id": eid,
        "category": cat,
        "storey_id": sid,
        "storey_name": sid,
        "profile_mm": _rect_poly(x0, y0, x1, y1),
        "z_bottom_mm": zb,
        "z_top_mm": zt,
        "provenance": {
            "source_type": "synthetic",
            "handles": list(handles if handles is not None else [f"H_{eid}"]),
        },
    }


def _build_minimal_synthetic_case(case_dir: Path) -> Path:
    """Create a minimal valid synthetic case directory (NO reference.ifc)."""
    input_dir = case_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    instruction_text = (
        "图纸单位为毫米。允许提交 IFC2X3 或 IFC4。\n"
        "以首层建筑平面 1 轴与 A 轴的交点为平面原点。\n"
        "正 X 由 1 轴指向 2 轴，两轴间距 6.000 米。\n"
        "正 Y 由 A 轴指向 B 轴，两轴间距 4.800 米。\n"
        "首层、二层、屋顶层完成面标高依次为 0、3.6、7.2 米。\n"
        "本工程参考《钢筋混凝土筏板基础设计图集》16G101。\n"
        "本工程基础采用预应力管桩及桩承台，承台顶标高-1.500m。\n"
        "未注明的楼板厚度均为120mm；屋面板厚150mm。\n"
        "屋面女儿墙高度为1200mm。\n"
    )
    (case_dir / "instruction.md").write_text(instruction_text, encoding="utf-8")

    # Architecture DXF with F1, F2, RF floor plans (each has grid axes + bubbles + perimeter walls)
    doc_arch = ezdxf.new("R2010")
    doc_arch.header["$INSUNITS"] = 4  # mm
    msp_a = doc_arch.modelspace()

    for idx_v, (title, ox) in enumerate([("首层平面图", 0.0), ("二层平面图", 20000.0), ("屋顶平面图", 40000.0)]):
        # Outer walls along perimeter (200 mm thick)
        msp_a.add_line((ox, 0.0), (ox + 6000.0, 0.0), dxfattribs={"layer": "WALL"})
        msp_a.add_line((ox, 200.0), (ox + 6000.0, 200.0), dxfattribs={"layer": "WALL"})
        msp_a.add_line((ox, 4800.0), (ox + 6000.0, 4800.0), dxfattribs={"layer": "WALL"})
        msp_a.add_line((ox, 4600.0), (ox + 6000.0, 4600.0), dxfattribs={"layer": "WALL"})
        msp_a.add_line((ox, 0.0), (ox, 4800.0), dxfattribs={"layer": "WALL"})
        msp_a.add_line((ox + 200.0, 0.0), (ox + 200.0, 4800.0), dxfattribs={"layer": "WALL"})
        msp_a.add_line((ox + 6000.0, 0.0), (ox + 6000.0, 4800.0), dxfattribs={"layer": "WALL"})
        msp_a.add_line((ox + 5800.0, 0.0), (ox + 5800.0, 4800.0), dxfattribs={"layer": "WALL"})

        # Grid lines
        for label, gx in [("1", ox), ("2", ox + 6000.0)]:
            msp_a.add_line((gx, -1500.0), (gx, 6300.0), dxfattribs={"layer": "AXIS"})
            msp_a.add_circle((gx, -2000.0), 400.0, dxfattribs={"layer": "AXIS_CIRCLE"})
            msp_a.add_text(label, dxfattribs={"layer": "AXIS_TEXT", "height": 300.0}).set_placement((gx - 80.0, -2120.0))
        for label, gy in [("A", 0.0), ("B", 4800.0)]:
            msp_a.add_line((ox - 1500.0, gy), (ox + 7500.0, gy), dxfattribs={"layer": "AXIS"})
            msp_a.add_circle((ox - 2000.0, gy), 400.0, dxfattribs={"layer": "AXIS_CIRCLE"})
            msp_a.add_text(label, dxfattribs={"layer": "AXIS_TEXT", "height": 300.0}).set_placement((ox - 2100.0, gy - 120.0))

        # View title
        msp_a.add_text(title, dxfattribs={"layer": "TEXT", "height": 400.0}).set_placement((ox + 1500.0, -3200.0))
        if idx_v == 0:
            # 4 corner columns on arch layer for minimal frame geometry
            for cx, cy in [(ox, 0.0), (ox + 6000.0, 0.0), (ox, 4800.0), (ox + 6000.0, 4800.0)]:
                msp_a.add_lwpolyline(
                    [(cx - 200.0, cy - 200.0), (cx + 200.0, cy - 200.0), (cx + 200.0, cy + 200.0), (cx - 200.0, cy + 200.0)],
                    close=True,
                    dxfattribs={"layer": "COLUMN"},
                )

    doc_arch.saveas(str(input_dir / "architecture.dxf"))

    # Structure DXF with matching grid and 4 columns + note
    doc_struct = ezdxf.new("R2010")
    doc_struct.header["$INSUNITS"] = 4  # mm
    msp_s = doc_struct.modelspace()
    for label, gx in [("1", 0.0), ("2", 6000.0)]:
        msp_s.add_line((gx, -1500.0), (gx, 6300.0), dxfattribs={"layer": "AXIS"})
        msp_s.add_circle((gx, -2000.0), 400.0, dxfattribs={"layer": "AXIS_CIRCLE"})
        msp_s.add_text(label, dxfattribs={"layer": "AXIS_TEXT", "height": 300.0}).set_placement((gx - 80.0, -2120.0))
    for label, gy in [("A", 0.0), ("B", 4800.0)]:
        msp_s.add_line((-1500.0, gy), (7500.0, gy), dxfattribs={"layer": "AXIS"})
        msp_s.add_circle((-2000.0, gy), 400.0, dxfattribs={"layer": "AXIS_CIRCLE"})
        msp_s.add_text(label, dxfattribs={"layer": "AXIS_TEXT", "height": 300.0}).set_placement((-2100.0, gy - 120.0))
    for cx, cy in [(0.0, 0.0), (6000.0, 0.0), (0.0, 4800.0), (6000.0, 4800.0)]:
        msp_s.add_lwpolyline(
            [(cx - 200.0, cy - 200.0), (cx + 200.0, cy - 200.0), (cx + 200.0, cy + 200.0), (cx - 200.0, cy + 200.0)],
            close=True,
            dxfattribs={"layer": "COL"},
        )
    msp_s.add_text("二层柱平面布置图", dxfattribs={"layer": "TEXT", "height": 400.0}).set_placement((1500.0, -3200.0))
    doc_struct.saveas(str(input_dir / "structure.dxf"))

    return case_dir


# ---------------------------------------------------------------------------
# 1. End-to-end Contract Compiler & Offline Zero-Network Guarantee
# ---------------------------------------------------------------------------

def test_pipeline_writes_building_contract_and_check_offline(tmp_path: Path, monkeypatch):
    def _forbid_network(*args, **kwargs):
        raise AssertionError("Network call strictly forbidden in offline_deterministic mode!")

    fake_ds_secret = "sk-deepseek-synthetic-secret-999111"
    monkeypatch.setenv("DEEPSEEK_API_KEY", fake_ds_secret)
    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    case_dir = _build_minimal_synthetic_case(tmp_path / "SYN01")
    out_dir = tmp_path / "out_syn01"
    summary = run_pipeline_v01(
        case_dir,
        out_dir,
        ai_mode="offline_deterministic",
        ai_commit_policy="off",
    )

    bc_path = out_dir / "building_contract.json"
    cc_path = out_dir / "contract_check.json"
    ps_path = out_dir / "pipeline_summary.json"
    assert bc_path.is_file()
    assert cc_path.is_file()
    assert ps_path.is_file()

    bc = json.loads(bc_path.read_text(encoding="utf-8"))
    assert bc["schema_version"] == 1
    assert bc["mode"] == "offline_deterministic"
    assert bc["run_id"] == summary["run_id"]
    assert bc["generated_at"] == summary["generated_at"]
    assert bc["foundation_contract"]["foundation_kind"] == "pile_cap"
    assert bc["foundation_contract"]["foundation_top_z_mm"] == -1500.0
    assert bc["slab_contract"]["default_thickness_mm"] == 120.0
    assert bc["slab_contract"]["roof_thickness_mm"] == 150.0
    assert bc["enclosure_contract"]["parapet_height_mm"] == 1200.0
    assert bc["ai_table_assist"]["used"] is False
    assert any("rejected_incidental_raft" in a for a in bc["foundation_contract"]["assumptions"])

    cc = json.loads(cc_path.read_text(encoding="utf-8"))
    assert cc["run_id"] == summary["run_id"]
    assert cc["generated_at"] == summary["generated_at"]
    assert isinstance(cc["passed"], bool)
    assert isinstance(cc["violations"], list)

    ps = json.loads(ps_path.read_text(encoding="utf-8"))
    assert ps["ai_mode"] == "offline_deterministic"
    assert ps["ai_commit_policy"] == "off"
    assert ps["contract_passed"] == cc["passed"]
    assert ps["contract_violation_count"] == len(cc["violations"])
    assert "envelope_rescued_count" in ps
    assert isinstance(ps["envelope_rescued_count"], int)

    # Zero secret leakage across written artifacts
    for name in ("building_contract.json", "contract_check.json", "relation_ledger.json", "pipeline_summary.json"):
        text = (out_dir / name).read_text(encoding="utf-8")
        assert fake_ds_secret not in text

    assert fake_ds_secret not in json.dumps(
        _scrub_artifact_secrets({"api_key": fake_ds_secret, "note": f"leaked {fake_ds_secret}"})
    )


# ---------------------------------------------------------------------------
# 2. `--ai-mode` Wiring & MultiProviderClient Lifecycle
# ---------------------------------------------------------------------------

def test_pipeline_ai_mode_cli_and_multiprovider_wiring(tmp_path: Path, monkeypatch):
    case_dir = _build_minimal_synthetic_case(tmp_path / "SYN02")
    out_dir = tmp_path / "out_syn02"

    created_clients: list[object] = []
    seen_contract_args: list[dict] = []
    seen_ledger_args: list[dict] = []

    class _SpyClient:
        def __init__(self, *, mode: str = "openai_compatible", **kwargs):
            self.mode = mode
            created_clients.append(self)

        def complete_json(self, system_prompt, user_prompt, *, role="default", **kwargs):
            return {"ok": False, "abstained": True, "reason": "spy_no_network", "data": None}

    orig_compile = pipeline_v01.compile_building_contract
    orig_ledger = pipeline_v01.run_relation_ledger_loop

    def _spy_compile(*args, **kwargs):
        seen_contract_args.append({"mode": kwargs.get("mode"), "client": kwargs.get("client")})
        return orig_compile(*args, **kwargs)

    def _spy_ledger(*args, **kwargs):
        seen_ledger_args.append({
            "mode": kwargs.get("mode"),
            "llm_client": kwargs.get("llm_client"),
            "ai_commit_policy": kwargs.get("ai_commit_policy"),
        })
        return orig_ledger(*args, **kwargs)

    monkeypatch.setattr(pipeline_v01, "MultiProviderClient", _SpyClient)
    monkeypatch.setattr(pipeline_v01, "compile_building_contract", _spy_compile)
    monkeypatch.setattr(pipeline_v01, "run_relation_ledger_loop", _spy_ledger)

    # 1) Offline CLI run: ZERO MultiProviderClient instantiated, client=None everywhere
    monkeypatch.setattr(
        "sys.argv",
        [
            "pipeline_v01",
            "--case-dir", str(case_dir),
            "--out-dir", str(out_dir / "offline"),
            "--ai-mode", "offline_deterministic",
            "--ai-commit-policy", "off",
        ],
    )
    pipeline_v01.main()
    assert created_clients == []
    assert seen_contract_args[-1] == {"mode": "offline_deterministic", "client": None}
    assert seen_ledger_args[-1] == {
        "mode": "offline_deterministic",
        "llm_client": None,
        "ai_commit_policy": "off",
    }

    # 2) Online CLI run (shadow): MultiProviderClient created once and forwarded to both hooks
    monkeypatch.setattr(
        "sys.argv",
        [
            "pipeline_v01",
            "--case-dir", str(case_dir),
            "--out-dir", str(out_dir / "shadow"),
            "--ai-mode", "openai_compatible",
            "--ai-commit-policy", "shadow",
        ],
    )
    pipeline_v01.main()
    assert len(created_clients) == 1
    assert seen_contract_args[-1]["mode"] == "openai_compatible"
    assert seen_contract_args[-1]["client"] is created_clients[0]
    assert seen_ledger_args[-1]["mode"] == "openai_compatible"
    assert seen_ledger_args[-1]["llm_client"] is created_clients[0]
    assert seen_ledger_args[-1]["ai_commit_policy"] == "shadow"

    # 3) Batch CLI passthrough (flat, offline) preserves existing keys and adds contract/ai fields
    pack_dir = tmp_path / "pack"
    case_in_pack = _build_minimal_synthetic_case(pack_dir / "001")
    assert case_in_pack.is_dir()
    batch_out = tmp_path / "batch_out"
    rc = batch_v01.main([
        "--pack-dir", str(pack_dir),
        "--out-root", str(batch_out),
        "--flat",
        "--ai-mode", "offline_deterministic",
        "--ai-commit-policy", "off",
    ])
    assert rc == 0
    bsum = json.loads((batch_out / "batch_v01_summary.json").read_text(encoding="utf-8"))
    assert bsum["ai_mode"] == "offline_deterministic"
    assert bsum["ai_commit_policy"] == "off"
    assert bsum["ok_cases"] == 1
    row0 = bsum["cases"][0]
    assert row0["ai_mode"] == "offline_deterministic"
    assert row0["ai_commit_policy"] == "off"
    assert isinstance(row0["contract_passed"], bool)
    assert isinstance(row0["contract_violation_count"], int)
    assert isinstance(row0["envelope_rescued_count"], int)

    with pytest.raises(ValueError, match="不支持的 AI 模式"):
        run_pipeline_v01(case_dir, out_dir / "bad", ai_mode="bogus_mode")


# ---------------------------------------------------------------------------
# 3. Envelope Exemption & Structural Continuity Rescue Tests
# ---------------------------------------------------------------------------

def _make_base_arch_data(walls_by_storey: dict[str, list[dict]], openings: list[dict] | None = None) -> dict:
    all_walls = [w for lst in walls_by_storey.values() for w in lst]
    return {
        "walls_by_storey": walls_by_storey,
        "all_walls": all_walls,
        "all_openings": list(openings or []),
        "all_curtains": [],
        "all_stairs": [],
        "all_railings": [],
        "roof_parapet_walls": [],
        "roof_raw_walls": [],
        "roof_openings": [],
        "roof_curtains": [],
        "stairwells_by_storey": {},
    }


def test_envelope_basement_exemption_and_continuity_rescue():
    # F1 main frame covers x in [0, 10000], y in [0, 8000] -> main_env = [-3000, 13000] x [-3000, 11000]
    f1_frame = {
        "global_x_axes_mm": {"1": 0.0, "2": 10000.0},
        "global_y_axes_mm": {"A": 0.0, "B": 8000.0},
    }
    storey_elev_map = {
        "B1": {"z_bottom_mm": -4500.0, "z_top_mm": 0.0},
        "F1": {"z_bottom_mm": 0.0, "z_top_mm": 3600.0},
        "F2": {"z_bottom_mm": 3600.0, "z_top_mm": 7200.0},
        "F3": {"z_bottom_mm": 7200.0, "z_top_mm": 10800.0},
    }

    # F1 core walls: notice right-most wall reaches x=12800 (just inside main_env x=13000)
    f1_wall = _make_elem("W-F1-EAST", "wall", "F1", 12600.0, 0.0, 12800.0, 8000.0, zb=0.0, zt=3600.0)
    f1_wall_w = _make_elem("W-F1-WEST", "wall", "F1", 0.0, 0.0, 200.0, 8000.0, zb=0.0, zt=3600.0)

    # B1 underground garage extends west to x=-12000 (far outside F1 main_env west=-3000!)
    # Form closed perimeter ring connecting to main_env so interior garage column is inside b_env.
    b1_walls = [
        _make_elem("W-B1-WEST", "wall", "B1", -12000.0, 0.0, -11800.0, 8000.0, zb=-4500.0, zt=0.0),
        _make_elem("W-B1-SOUTH", "wall", "B1", -12000.0, 0.0, 5000.0, 200.0, zb=-4500.0, zt=0.0),
        _make_elem("W-B1-NORTH", "wall", "B1", -12000.0, 7800.0, 5000.0, 8000.0, zb=-4500.0, zt=0.0),
        _make_elem("W-B1-EAST", "wall", "B1", 4800.0, 0.0, 5000.0, 8000.0, zb=-4500.0, zt=0.0),
        # Detached far-away B1 shed (must NOT be absorbed into b_env!)
        _make_elem("W-B1-DETACHED", "wall", "B1", -35000.0, 0.0, -30000.0, 5000.0, zb=-4500.0, zt=0.0),
    ]
    # B1 door hosted in extended west wall
    b1_door = _make_elem("DW-B1-001", "door", "B1", -12050.0, 3000.0, -11750.0, 4200.0, zb=-4500.0, zt=-2400.0)
    b1_door["host_id"] = "W-B1-WEST"

    # Wait: keep main_env unaffected by B1 walls by constructing a minimal test where
    # F1 frame + walls define main_env; note `_build_main_building_envelope` ALSO unions wall polygons >= 15 m².
    # Use a single wall strip for B1? No, check the actual main_env area:
    # A closed B1 ring IS inside `_build_main_building_envelope` when B1 walls are >= 15 m².
    # To test pure `b_env` vs `main_env` directly, monkeypatch `_build_main_building_envelope`
    # to return ONLY F1's frame envelope (simulating cases where F1 frame dominates or B1 walls are thin/new).
    walls_by_storey = {"B1": b1_walls, "F1": [f1_wall_w, f1_wall]}
    arch_data = _make_base_arch_data(walls_by_storey, openings=[b1_door])

    cols_by_storey = {
        "B1": [
            # Interior garage column well outside F1 main_env (x=-7000) but inside B1 closed wall ring!
            _make_elem("C-B1-GARAGE", "column", "B1", -7200.0, 3800.0, -6800.0, 4200.0, zb=-4500.0, zt=0.0),
            # Totally detached B1 column at x=-32000
            _make_elem("C-B1-DETACHED", "column", "B1", -32200.0, 2000.0, -31800.0, 2400.0, zb=-4500.0, zt=0.0),
        ],
        "F1": [
            # Kept F1 column inside main_env near east edge (centroid 12950, 4000)
            _make_elem("C-F1-KEEP", "column", "F1", 12750.0, 3800.0, 13150.0, 4200.0, zb=0.0, zt=3600.0),
            # Outside F1 porch column connected to W-F1-EAST (distance = 120 mm <= 200 mm, centroid 13120 > 13000)
            _make_elem("C-F1-PORCH", "column", "F1", 12920.0, 1800.0, 13320.0, 2200.0, zb=0.0, zt=3600.0),
            # Outside F1 isolated column (distance = 500 mm > 200 mm from W-F1-EAST)
            _make_elem("C-F1-ISO", "column", "F1", 13300.0, 6000.0, 13700.0, 6400.0, zb=0.0, zt=3600.0),
        ],
        "F2": [
            # Dropped F2 column outside main_env (centroid 13030 > 13000), offset 80 mm <= 100 mm from C-F1-KEEP
            _make_elem("C-F2-CONT", "column", "F2", 12830.0, 3800.0, 13230.0, 4200.0, zb=3600.0, zt=7200.0),
            # Dropped F2 column outside main_env (centroid 13180 > 13000), offset 230 mm from F1 and 150 mm from F3
            _make_elem("C-F2-OFF", "column", "F2", 12980.0, 3800.0, 13380.0, 4200.0, zb=3600.0, zt=7200.0),
        ],
        "F3": [
            # Chained F3 column outside main_env (centroid 13030 > 13000), directly over rescued C-F2-CONT
            _make_elem("C-F3-CHAIN", "column", "F3", 12830.0, 3800.0, 13230.0, 4200.0, zb=7200.0, zt=10800.0),
        ],
    }

    beams = [
        # Outside F1 canopy beam physically touching W-F1-EAST (distance = 80 mm <= 200 mm)
        _make_elem("B-F1-CANOPY", "beam", "F1", 12880.0, 5000.0, 15500.0, 5300.0, zb=3000.0, zt=3600.0),
        # Outside F1 isolated beam (distance = 400 mm > 200 mm from W-F1-EAST)
        _make_elem("B-F1-ISO", "beam", "F1", 13200.0, 7000.0, 16000.0, 7300.0, zb=3000.0, zt=3600.0),
    ]

    # Case A: normal mode (has_main_building_only=False), force main_env = F1 frame box ONLY
    orig_env_fn = pipeline_v01._build_main_building_envelope
    try:
        pipeline_v01._build_main_building_envelope = lambda *_a, **_kw: box(-3000.0, -3000.0, 13000.0, 11000.0)
        held_normal: list[dict] = []
        import copy
        u_arch, u_beams, _u_bbs, u_cbs, _rh, _rrh = _apply_envelope_and_rebind(
            f1_frame,
            copy.deepcopy(arch_data),
            copy.deepcopy(beams),
            copy.deepcopy(cols_by_storey),
            has_main_building_only=False,
            held_items=held_normal,
            storey_elev_map=storey_elev_map,
        )
    finally:
        pipeline_v01._build_main_building_envelope = orig_env_fn

    kept_walls_by_id = {w["element_id"]: w for w in u_arch["all_walls"]}
    kept_cols_by_id = {c["element_id"]: c for lst in u_cbs.values() for c in lst}
    kept_beams_by_id = {b["element_id"]: b for b in u_beams}
    kept_ops_by_id = {o["element_id"]: o for o in u_arch["all_openings"]}
    held_ids = {h["element_id"] for h in held_normal}

    # B1 extended garage walls, column, and door rescued via b_env
    assert "W-B1-WEST" in kept_walls_by_id
    assert kept_walls_by_id["W-B1-WEST"]["provenance"]["envelope_rescued_reason"] == "basement_wall_envelope"
    assert "C-B1-GARAGE" in kept_cols_by_id
    assert kept_cols_by_id["C-B1-GARAGE"]["provenance"]["envelope_rescued_reason"] == "basement_wall_envelope"
    assert "DW-B1-001" in kept_ops_by_id
    assert kept_ops_by_id["DW-B1-001"]["provenance"]["envelope_rescued_reason"] == "basement_wall_envelope"

    # Detached B1 shed & column remain held
    assert "W-B1-DETACHED" not in kept_walls_by_id
    assert "C-B1-DETACHED" not in kept_cols_by_id
    assert {"W-B1-DETACHED", "C-B1-DETACHED"}.issubset(held_ids)

    # Adjacent-storey column continuity (F2 & chained F3) rescued; 150 mm offset stays held
    assert "C-F2-CONT" in kept_cols_by_id
    assert kept_cols_by_id["C-F2-CONT"]["provenance"]["envelope_rescued_reason"] == "adjacent_storey_column_continuity"
    assert "C-F3-CHAIN" in kept_cols_by_id
    assert kept_cols_by_id["C-F3-CHAIN"]["provenance"]["envelope_rescued_reason"] == "adjacent_storey_column_continuity"
    assert "C-F2-OFF" not in kept_cols_by_id
    assert "C-F2-OFF" in held_ids

    # Connected F1 canopy beam & porch column rescued; isolated beam & column stay held
    assert "B-F1-CANOPY" in kept_beams_by_id
    assert kept_beams_by_id["B-F1-CANOPY"]["provenance"]["envelope_rescued_reason"] == "connected_to_kept_structure"
    assert "C-F1-PORCH" in kept_cols_by_id
    assert kept_cols_by_id["C-F1-PORCH"]["provenance"]["envelope_rescued_reason"] == "connected_to_kept_structure"
    assert "B-F1-ISO" not in kept_beams_by_id
    assert "C-F1-ISO" not in kept_cols_by_id
    assert {"B-F1-ISO", "C-F1-ISO"}.issubset(held_ids)

    # Total rescued count matches rescued elements tagged with envelope_rescued_reason
    tagged_count = sum(
        1
        for el in (u_arch["all_walls"] + u_arch["all_openings"] + u_beams + list(kept_cols_by_id.values()))
        if (el.get("provenance") or {}).get("envelope_rescued_reason")
    )
    assert u_arch["envelope_rescued_count"] == tagged_count
    assert u_arch["envelope_rescued_count"] > 0

    # Case B: strict `has_main_building_only=True` blocks ALL exemptions & rescues
    try:
        pipeline_v01._build_main_building_envelope = lambda *_a, **_kw: box(-3000.0, -3000.0, 13000.0, 11000.0)
        held_strict: list[dict] = []
        import copy
        s_arch, s_beams, _s_bbs, s_cbs, _srh, _srrh = _apply_envelope_and_rebind(
            f1_frame,
            copy.deepcopy(arch_data),
            copy.deepcopy(beams),
            copy.deepcopy(cols_by_storey),
            has_main_building_only=True,
            held_items=held_strict,
            storey_elev_map=storey_elev_map,
        )
    finally:
        pipeline_v01._build_main_building_envelope = orig_env_fn

    assert s_arch["envelope_rescued_count"] == 0
    strict_col_ids = {c["element_id"] for lst in s_cbs.values() for c in lst}
    strict_beam_ids = {b["element_id"] for b in s_beams}
    assert "C-B1-GARAGE" not in strict_col_ids
    assert "C-F1-PORCH" not in strict_col_ids
    assert "C-F2-CONT" not in strict_col_ids
    assert "C-F3-CHAIN" not in strict_col_ids
    assert "B-F1-CANOPY" not in strict_beam_ids
    assert all(h["reason_code"] == "outside_main_building_restriction" for h in held_strict)


def test_rescue_connected_outside_elements_edge_cases():
    # Invalid / empty polygon safely skipped without raising
    bad_col = {"element_id": "C-BAD", "category": "column", "storey_id": "F2", "profile_mm": []}
    kc, dc, kb, db, cnt = _rescue_connected_outside_elements(
        {},
        {"F1": [_make_elem("C-1", "column", "F1", 0, 0, 400, 400)]},
        {"F2": [bad_col]},
        [],
        [{"element_id": "B-BAD", "category": "beam", "storey_id": "F1", "profile_mm": [[0, 0], [1, 1]]}],
        has_main_building_only=False,
    )
    assert cnt == 0
    assert len(dc["F2"]) == 1
    assert len(db) == 1
    assert len(kc["F1"]) == 1
    assert kb == []
