# -*- coding: utf-8 -*-
"""
自动化测试：带时间戳的转换批次自动解析、全检验入口锁定最新批次、
以及旗舰 Three.js r180 单题检视器与五题统一离线门户。
"""

from __future__ import annotations

import json
from pathlib import Path
import re

from cad2bim.batch_v01 import run_batch_v01
from cad2bim.eval.compare_v01 import compare_v01
from cad2bim.eval.render_3d_viewer import render_3d_viewers
from cad2bim.eval.render_review_html import render_review_html
from cad2bim.eval.three_inspector.extract import build_batch_inspector
from cad2bim.ifc_engine.builder import export_elements_to_ifc
from cad2bim.pipeline.run_registry import (
    list_run_dirs,
    resolve_latest_case_ifc,
    resolve_latest_run_dir,
    write_latest_pointer,
)


def _rect_profile(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _write_minimal_ifc(path: Path, *, shift_x: float = 0.0) -> Path:
    storeys = [{"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0}]
    elems = [
        {
            "element_id": "W-F1-001",
            "ifc_class": "IfcWall",
            "storey_id": "F1",
            "profile_mm": _rect_profile(0.0 + shift_x, 0.0, 4000.0 + shift_x, 200.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 3000.0,
        },
        {
            "element_id": "C-F1-001",
            "ifc_class": "IfcColumn",
            "storey_id": "F1",
            "profile_mm": _rect_profile(0.0 + shift_x, 0.0, 400.0 + shift_x, 400.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 3000.0,
        },
        {
            "element_id": "WIN-F1-001",
            "ifc_class": "IfcWindow",
            "storey_id": "F1",
            "profile_mm": _rect_profile(1500.0 + shift_x, 40.0, 2700.0 + shift_x, 160.0),
            "z_bottom_mm": 900.0,
            "z_top_mm": 2400.0,
        },
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    export_elements_to_ifc(elems, storeys, path)
    return path


def _assert_offline_html(html_text: str, *, label: str) -> None:
    assert not re.search(r"<script[^>]+src\s*=\s*['\"]https?://", html_text, flags=re.IGNORECASE), (
        f"{label} 不应包含外网 <script src=http...>"
    )
    assert not re.search(r"<link[^>]+href\s*=\s*['\"]https?://", html_text, flags=re.IGNORECASE), (
        f"{label} 不应包含外网 <link href=http...>"
    )
    assert "fetch(" not in html_text, f"{label} 不应包含 fetch() 网络请求"


def test_run_registry_resolves_newest_across_multiple_runs(tmp_path: Path) -> None:
    """验证多批次（含过期 LATEST.json）下永远选出最新时间批次，且不误判平铺单题目录 001/。"""
    base = tmp_path / "sample_runs"
    old_run = base / "run_20261225_100000"
    new_run = base / "run_20261225_120000"

    (old_run / "001").mkdir(parents=True)
    (old_run / "001" / "001.ifc").write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")
    (old_run / "batch_v01_summary.json").write_text(
        json.dumps({"run_id": "20261225_100000", "generated_at": "2026-12-25T10:00:00+08:00", "cases": [{"case_id": "001"}]}),
        encoding="utf-8",
    )

    (new_run / "001").mkdir(parents=True)
    (new_run / "001" / "001.ifc").write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")
    (new_run / "batch_v01_summary.json").write_text(
        json.dumps({"run_id": "20261225_120000", "generated_at": "2026-12-25T12:00:00+08:00", "cases": [{"case_id": "001"}]}),
        encoding="utf-8",
    )

    # 故意写入指向旧批次的过期 LATEST.json，验证显式时间仍优先胜出
    write_latest_pointer(
        base,
        old_run,
        run_id="20261225_100000",
        generated_at="2026-12-25T10:00:00+08:00",
        kind="batch",
    )

    assert resolve_latest_run_dir(base) == new_run.resolve()
    ranked = list_run_dirs(base)
    assert len(ranked) == 2
    assert ranked[0]["run_id"] == "20261225_120000"
    assert resolve_latest_case_ifc(base, case_id="001") == (new_run / "001" / "001.ifc").resolve()

    # 平铺历史批次目录（含 001/ 单题目录）：严禁误把 001/ 当成子批次
    flat_run = tmp_path / "wave5_flat"
    (flat_run / "001").mkdir(parents=True)
    (flat_run / "001" / "001.ifc").write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")
    (flat_run / "001" / "pipeline_summary.json").write_text(
        json.dumps({"case_id": "001", "generated_at": "2026-12-25T13:05:00+08:00"}),
        encoding="utf-8",
    )
    (flat_run / "batch_v01_summary.json").write_text(
        json.dumps({"run_id": "flat_run", "generated_at": "2026-12-25T13:00:00+08:00", "cases": [{"case_id": "001"}]}),
        encoding="utf-8",
    )
    assert resolve_latest_run_dir(flat_run) == flat_run.resolve()


def test_batch_v01_creates_timestamped_run_dir_and_latest_pointer(tmp_path: Path, monkeypatch) -> None:
    """验证 run_batch_v01(..., timestamped=True) 连续两次运行生成独立时间戳目录并更新 LATEST.json。"""
    pack_dir = tmp_path / "pack"
    (pack_dir / "001").mkdir(parents=True)
    out_root = tmp_path / "out_runs"

    call_idx = {"n": 0}

    def fake_run_pipeline(case_dir, out_dir, evidence_policy="balanced", **kwargs):
        call_idx["n"] += 1
        odir = Path(out_dir)
        odir.mkdir(parents=True, exist_ok=True)
        cid = Path(case_dir).name
        ifc_path = odir / f"{cid}.ifc"
        ifc_path.write_text(f"ISO-10303-21;\n/* run {call_idx['n']} */\nEND-ISO-10303-21;\n", encoding="utf-8")
        gen_at = kwargs.get("generated_at") or f"2026-12-25T14:00:0{call_idx['n']}+08:00"
        run_id = kwargs.get("run_id") or f"20261225_14000{call_idx['n']}"
        summary = {
            "case_id": cid,
            "run_id": run_id,
            "generated_at": gen_at,
            "elapsed_seconds": 0.12,
            "views_detected": ["F1"],
            "storeys": [{"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0}],
            "elevation_source": "instruction_spec",
            "alignment_summary": {},
            "f1_spacing_checks": [],
            "anti_hallucination": {},
            "held_count": 0,
            "category_counts": {"wall": 1},
            "verify_readback": {
                "valid_element_count": 1,
                "failed_element_count": 0,
                "total_watertight_volume_m3": 1.0,
            },
            "ifc_path": str(ifc_path),
        }
        (odir / "pipeline_summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
        return summary

    monkeypatch.setattr("cad2bim.batch_v01.run_pipeline_v01", fake_run_pipeline)

    sum1 = run_batch_v01(pack_dir, out_root, do_eval=False, workers=1, timestamped=True)
    sum2 = run_batch_v01(pack_dir, out_root, do_eval=False, workers=1, timestamped=True)

    run_dir_1 = Path(sum1["out_root"]).resolve()
    run_dir_2 = Path(sum2["out_root"]).resolve()
    assert run_dir_1 != run_dir_2
    assert run_dir_1.parent == out_root.resolve()
    assert run_dir_2.parent == out_root.resolve()
    assert re.match(r"^run_\d{8}_\d{6}(?:_\d+)?$", run_dir_1.name)
    assert re.match(r"^run_\d{8}_\d{6}(?:_\d+)?$", run_dir_2.name)

    for sdoc, rdir in ((sum1, run_dir_1), (sum2, run_dir_2)):
        assert sdoc.get("generated_at")
        assert sdoc.get("run_id")
        saved = json.loads((rdir / "batch_v01_summary.json").read_text(encoding="utf-8"))
        assert saved.get("generated_at")
        assert saved.get("run_id")

    latest_ptr = out_root / "LATEST.json"
    assert latest_ptr.is_file()
    ptr_doc = json.loads(latest_ptr.read_text(encoding="utf-8"))
    assert Path(ptr_doc["run_dir"]).resolve() == run_dir_2
    assert resolve_latest_run_dir(out_root) == run_dir_2


def test_compare_v01_and_three_inspector_always_use_latest_and_embed_timestamp(tmp_path: Path) -> None:
    """验证 compare_v01、旗舰 Three.js r180 批量门户与其他 eval 入口始终锁定最新批次并内嵌时间戳。"""
    pack_dir = tmp_path / "pack"
    ref_001 = _write_minimal_ifc(pack_dir / "001" / "reference.ifc")
    _write_minimal_ifc(pack_dir / "002" / "reference.ifc")

    base_dir = tmp_path / "runs"
    old_run_id = "20261225_090000"
    old_ts = "2026-12-25T09:00:00+08:00"
    new_run_id = "20261225_153045"
    new_ts = "2026-12-25T15:30:45+08:00"

    old_run = base_dir / f"run_{old_run_id}"
    new_run = base_dir / f"run_{new_run_id}"

    # 构造旧批次（有意偏移 400mm 便于区分）
    _write_minimal_ifc(old_run / "001" / "001.ifc", shift_x=400.0)
    (old_run / "001" / "pipeline_summary.json").write_text(
        json.dumps({"case_id": "001", "run_id": old_run_id, "generated_at": old_ts, "elapsed_seconds": 5.0}),
        encoding="utf-8",
    )
    (old_run / "batch_v01_summary.json").write_text(
        json.dumps({
            "pack_dir": str(pack_dir),
            "out_root": str(old_run),
            "run_id": old_run_id,
            "generated_at": old_ts,
            "ok_cases": 1,
            "total_cases": 1,
            "failed_cases": 0,
            "cases": [{"case_id": "001", "status": "ok"}],
        }),
        encoding="utf-8",
    )

    # 构造新批次（两题 001 + 002）
    for cid in ("001", "002"):
        cdir = new_run / cid
        ifc_p = _write_minimal_ifc(cdir / f"{cid}.ifc", shift_x=0.0)
        (cdir / "pipeline_summary.json").write_text(
            json.dumps({
                "case_id": cid,
                "run_id": new_run_id,
                "generated_at": new_ts,
                "evidence_policy": "balanced",
                "elapsed_seconds": 1.25,
                "storeys": [{"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0}],
                "elevation_source": "instruction_spec",
                "alignment_summary": {},
                "verify_readback": {
                    "valid_element_count": 3,
                    "failed_element_count": 0,
                    "total_watertight_volume_m3": 3.5,
                },
                "anti_hallucination": {"total": 3, "t1_ratio": 1.0, "t2_ratio": 0.0, "t3_ratio": 0.0, "held_count": 0},
                "ifc_path": str(ifc_p),
            }, ensure_ascii=False),
            encoding="utf-8",
        )
        (cdir / "cross_discipline_audit.json").write_text(
            json.dumps({
                "status": "PASS",
                "summary": {"total_elements_checked": 3, "high_count": 0, "medium_count": 0, "low_count": 0},
            }),
            encoding="utf-8",
        )
    (new_run / "batch_v01_summary.json").write_text(
        json.dumps({
            "pack_dir": str(pack_dir),
            "out_root": str(new_run),
            "run_id": new_run_id,
            "generated_at": new_ts,
            "ok_cases": 2,
            "total_cases": 2,
            "failed_cases": 0,
            "avg_approx_score_100": 99.0,
            "avg_wall_f1": 1.0,
            "cases": [{"case_id": "001", "status": "ok"}, {"case_id": "002", "status": "ok"}],
        }, ensure_ascii=False),
        encoding="utf-8",
    )

    # 故意放置过期指针指向旧批次，验证自动按最新时间戳胜出
    write_latest_pointer(base_dir, old_run, run_id=old_run_id, generated_at=old_ts, kind="batch")

    # 1. compare_v01 传父目录 base_dir -> 自动选中最新批次 IFC 并写入时间戳字段
    ev_report = compare_v01(base_dir, ref_001, new_run / "001", case_id="001")
    assert Path(ev_report["pred_ifc"]).resolve() == (new_run / "001" / "001.ifc").resolve()
    assert ev_report["pred_run_id"] == new_run_id
    assert ev_report["pred_generated_at"] == new_ts
    assert ev_report["eval_generated_at"]
    assert ev_report["pred_ifc_mtime"]
    persisted_ev = json.loads((new_run / "001" / "eval_v01_report.json").read_text(encoding="utf-8"))
    assert persisted_ev["pred_run_id"] == new_run_id
    assert persisted_ev["pred_generated_at"] == new_ts
    assert persisted_ev["eval_generated_at"] == ev_report["eval_generated_at"]

    # 2. build_batch_inspector 传父目录 base_dir -> 自动锁定新批次，生成单题+门户+固定入口+清单
    manifest = build_batch_inspector(out_root=base_dir, pack_dir=pack_dir)
    assert Path(manifest["resolved_out_root"]).resolve() == new_run.resolve()
    assert manifest["run_id"] == new_run_id
    assert manifest["conversion_generated_at"] == new_ts
    assert manifest["inspector_generated_at"]
    assert manifest["history_run_count"] == 2

    html_001 = new_run / "001" / "three_inspector.html"
    html_002 = new_run / "002" / "three_inspector.html"
    index_html = new_run / "three_inspector_index.html"
    manifest_json = new_run / "three_inspector_manifest.json"
    latest_entry = base_dir / "LATEST_3D_INSPECTOR.html"

    for fp in (html_001, html_002, index_html, manifest_json, latest_entry):
        assert fp.is_file(), f"缺少预期输出文件：{fp}"

    t_001 = html_001.read_text(encoding="utf-8")
    t_index = index_html.read_text(encoding="utf-8")
    t_latest = latest_entry.read_text(encoding="utf-8")

    # 断言单题 Three.js r180 离线检视页内容与溯源
    assert "Three.js r180" in t_001
    assert "WebGLRenderer" in t_001
    assert new_run_id in t_001
    assert new_ts in t_001
    assert old_run_id not in t_001
    _assert_offline_html(t_001, label="001/three_inspector.html")

    # 断言五题统一离线门户内容与溯源
    assert new_run_id in t_index
    assert new_ts in t_index
    assert "001/three_inspector.html" in t_index
    assert "002/three_inspector.html" in t_index
    assert old_run_id not in t_index
    _assert_offline_html(t_index, label="three_inspector_index.html")

    # 断言父目录固定入口 LATEST_3D_INSPECTOR.html
    assert new_run_id in t_latest
    assert new_ts in t_latest
    assert f"run_{new_run_id}/three_inspector_index.html" in t_latest
    assert old_run_id not in t_latest
    _assert_offline_html(t_latest, label="LATEST_3D_INSPECTOR.html")

    # 3. 验证 render_3d_viewers 与 render_review_html 同样自动锁定最新批次并优先指向 three_inspector.html
    v3d_outs = render_3d_viewers(base_dir, pack_dir, case_ids=["001"])
    assert len(v3d_outs) == 1
    assert v3d_outs[0].resolve() == (new_run / "001" / "3d_viewer.html").resolve()
    v3d_text = v3d_outs[0].read_text(encoding="utf-8")
    assert new_run_id in v3d_text
    assert new_ts in v3d_text

    # 为 002 也补一次 compare_v01（使两题都有 eval_v01_report.json 与 visuals）+ 01_f1_plan_overlay.png 占位图以测试 render_review_html
    compare_v01(base_dir, pack_dir / "002" / "reference.ifc", new_run / "002", case_id="002")
    for cid in ("001", "002"):
        p_plan = new_run / cid / "visuals" / "01_f1_plan_overlay.png"
        if not p_plan.exists():
            p_plan.write_bytes(b"\x89PNG\r\n\x1a\n")
    review_html = render_review_html(base_dir, open_browser=False)
    assert review_html.resolve() == (new_run / "v09_验收报告.html").resolve()
    review_text = review_html.read_text(encoding="utf-8")
    assert review_text
    assert new_run_id in review_text
    assert new_ts in review_text
    assert "001/three_inspector.html" in review_text
    assert "three_inspector_index.html" in review_text


def test_failed_and_empty_batches_never_hijack_latest_run_resolution(tmp_path: Path, monkeypatch) -> None:
    """回归 C-1 & I-2：全失败批次与 0 题空批次绝不破坏 LATEST.json，也不被 resolve_latest_run_dir 误选；老平铺父目录不窃取子批次时间。"""
    pack_dir = tmp_path / "pack"
    (pack_dir / "001").mkdir(parents=True)
    out_root = tmp_path / "runs_guarded"

    def ok_pipeline(case_dir, out_dir, evidence_policy="balanced", **kwargs):
        odir = Path(out_dir)
        odir.mkdir(parents=True, exist_ok=True)
        cid = Path(case_dir).name
        ifc_path = odir / f"{cid}.ifc"
        ifc_path.write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")
        summary = {
            "case_id": cid,
            "run_id": kwargs.get("run_id") or "20261225_140001",
            "generated_at": "2026-12-25T14:00:01+08:00",
            "elapsed_seconds": 0.1,
            "views_detected": ["F1"],
            "storeys": [{"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0}],
            "elevation_source": "instruction_spec",
            "alignment_summary": {},
            "f1_spacing_checks": [],
            "anti_hallucination": {},
            "held_count": 0,
            "category_counts": {"wall": 1},
            "verify_readback": {
                "valid_element_count": 1,
                "failed_element_count": 0,
                "total_watertight_volume_m3": 1.0,
            },
            "ifc_path": str(ifc_path),
        }
        (odir / "pipeline_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        return summary

    def fail_pipeline(case_dir, out_dir, evidence_policy="balanced", **kwargs):
        raise RuntimeError("simulated conversion crash")

    monkeypatch.setattr("cad2bim.batch_v01.run_pipeline_v01", ok_pipeline)
    sum_ok = run_batch_v01(pack_dir, out_root, do_eval=False, workers=1, timestamped=True)
    good_run_dir = Path(sum_ok["out_root"]).resolve()

    # 1. 全失败批次（0 个有效 IFC）
    monkeypatch.setattr("cad2bim.batch_v01.run_pipeline_v01", fail_pipeline)
    sum_fail = run_batch_v01(pack_dir, out_root, do_eval=False, workers=1, timestamped=True)
    assert sum_fail["ok_cases"] == 0
    assert Path(sum_fail["out_root"]).resolve() != good_run_dir

    # 2. 0 题空批次（--cases 不匹配任何题号）
    monkeypatch.setattr("cad2bim.batch_v01.run_pipeline_v01", ok_pipeline)
    sum_empty = run_batch_v01(pack_dir, out_root, do_eval=False, cases_filter=["999"], workers=1, timestamped=True)
    assert sum_empty["total_cases"] == 0

    # 验证 LATEST.json 与 resolve_latest_run_dir 依然锁定第一批有效产物
    ptr_doc = json.loads((out_root / "LATEST.json").read_text(encoding="utf-8"))
    assert Path(ptr_doc["run_dir"]).resolve() == good_run_dir
    assert resolve_latest_run_dir(out_root) == good_run_dir
    assert resolve_latest_case_ifc(out_root, case_id="001") == (good_run_dir / "001" / "001.ifc").resolve()

    # 3. 回归 I-2：老平铺父目录（无顶层摘要，仅有 001/001.ifc）下新增 timestamped 子目录时，老父目录绝不窃取子批次时间戳
    legacy_flat = tmp_path / "legacy_mixed"
    (legacy_flat / "001").mkdir(parents=True)
    (legacy_flat / "001" / "001.ifc").write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")
    (legacy_flat / "001" / "pipeline_summary.json").write_text(
        json.dumps({"case_id": "001", "generated_at": "2026-12-25T08:00:00+08:00"}),
        encoding="utf-8",
    )
    nested_new = legacy_flat / "run_20261225_180000"
    (nested_new / "001").mkdir(parents=True)
    (nested_new / "001" / "001.ifc").write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")
    (nested_new / "run_meta.json").write_text(
        json.dumps({"kind": "batch", "run_id": "20261225_180000", "generated_at": "2026-12-25T18:00:00+08:00", "ok_cases": 1}),
        encoding="utf-8",
    )
    assert resolve_latest_run_dir(legacy_flat) == nested_new.resolve()
