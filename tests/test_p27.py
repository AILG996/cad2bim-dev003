"""P27 整楼 IFC4 导出、独立回读、错例对抗、隔离钩子与打包合规测试。"""

from pathlib import Path
import json

import pytest

from cad2bim.eval.codex_acceptance.geometry import codex_model, resolve_frozen_model, sha
from cad2bim.geo.p27_export import (
    digest,
    readback_full_ifc,
    run_adversarial_checks,
)
from cad2bim.geo.packaging import verify as verify_package
from cad2bim.p27 import guard

P27_RUN = Path("artifacts/codex_acceptance/20261222-192622-812765")
P22_RUN = Path("artifacts/antigravity_handoff_p23/p27_run/p22/sample/20261222-193048-147774")


from artifact_gate import needs_artifacts
def test_p27_guard_blocks_forbidden_paths():
    for path in (
        "data/sample/001/reference.ifc",
        "artifacts/codex_acceptance/20261222-180839-993344/evaluation/index.html",
        "src/cad2bim/pipeline_v01.py",
        "src/cad2bim/pipeline/context.py",
        "src/cad2bim/batch_v01.py",
        "src/cad2bim/adapters/codex_bridge.py",
        "artifacts/showcase/model.json",
        "<repo>\\反重力工作成品区\\a.ifc",
    ):
        with pytest.raises(PermissionError):
            guard("open", (path,))
    # 合法 Codex 产物不阻断
    guard("open", ("artifacts/p26/sample/20261222-191624-660175/model_full.json",))


@needs_artifacts(P27_RUN / 'frozen.json')
def test_p27_frozen_hashes_and_eval_geometry_compat():
    frozen, model_path, ifc_path = resolve_frozen_model(P27_RUN)
    assert frozen["status"] == "frozen"
    assert frozen["version"] == "P27.1"
    assert frozen["components"] == 491
    assert frozen["geometric_elements"] == 477
    assert frozen["closed_elements"] == 477
    assert frozen["internal_missing"] == 0
    assert ifc_path is not None and ifc_path.is_file()
    assert sha(model_path) == frozen["sha256"]
    assert sha(ifc_path) == frozen["ifc_sha256"]
    for item in frozen["files"]:
        fpath = P27_RUN / item["name"]
        assert fpath.is_file()
        assert fpath.stat().st_size == item["bytes"]
        assert digest(fpath) == item["sha256"]

    output, excluded, _ = codex_model(P27_RUN)
    assert len(output) + len(excluded) == 491
    cats = {r["cat"] for r in output}
    assert cats == {"wall", "slab", "column", "beam", "door", "window", "stair", "rail"}
    assert all("storey" in r for r in output)


@needs_artifacts(P27_RUN / 'frozen.json')
def test_p27_independent_readback_passes():
    expected = json.loads((P27_RUN / "expected.json").read_text("utf8"))
    mapping = json.loads((P27_RUN / "mapping.json").read_text("utf8"))
    res = readback_full_ifc(P27_RUN / "model.ifc", expected, mapping)
    assert res["ok"] is True
    assert res["schema"] == "IFC4"
    assert res["unit"] == "mm"
    assert res["total_elements"] == 491
    assert res["aggregate_parents"] == 14
    assert res["geometric_elements"] == 477
    assert res["closed_elements"] == 477
    assert res["max_coord_error_mm"] == 0.0
    assert res["max_volume_error_m3"] == 0.0
    assert not res["empty_geometries"]
    assert not res["non_closed"]
    assert not res["duplicate_names"]
    assert not res["duplicate_guids"]
    assert not res["duplicate_geometries"]
    assert not res["missing_ids"]
    assert not res["extra_ids"]
    assert not res["test_leaks"]
    assert not res["parent_errors"]
    assert not res["storey_errors"]
    assert not res["shift_errors"]


@needs_artifacts(P27_RUN / 'frozen.json')
def test_p27_adversarial_faults_detected_without_mutating_source(tmp_path):
    ifc_path = P27_RUN / "model.ifc"
    before = digest(ifc_path)
    model_doc = json.loads((P27_RUN / "model_full.json").read_text("utf8"))
    expected = json.loads((P27_RUN / "expected.json").read_text("utf8"))
    mapping = json.loads((P27_RUN / "mapping.json").read_text("utf8"))

    adv = run_adversarial_checks(ifc_path, model_doc, expected, mapping, tmp_path / "adv")
    assert adv["ok"] is True
    assert adv["original_unchanged"] is True
    assert adv["detected_count"] == 4
    assert adv["total_checks"] == 4
    assert all(row["detected"] for row in adv["checks"].values())
    assert digest(ifc_path) == before


@needs_artifacts(P27_RUN / 'evaluation/report.json')
def test_p27_eval_report_distinguishes_gates_and_not_official():
    report = json.loads((P27_RUN / "evaluation/report.json").read_text("utf8"))
    frozen = json.loads((P27_RUN / "frozen.json").read_text("utf8"))
    assert report["model_sha256"] == frozen["sha256"]
    assert report["ifc_sha256"] == frozen["ifc_sha256"]
    assert report["gates"]["structure_inventory_zero"] is True
    assert report["gates"]["ifc_geometry_readback_ok"] is True
    assert report["gates"]["human_acceptance"] == "待人工验收"
    assert report["gates"]["official_score"] is None
    assert "不是官方" in report["note"]
    assert (P27_RUN / "evaluation/index.html").is_file()
    assert (P27_RUN / "evaluation/audit.txt").is_file()


@needs_artifacts(P27_RUN / 'frozen.json')
def test_p27_package_allows_export_ifc_and_blocks_reference(tmp_path):
    pkg = P22_RUN / "package"
    ver = verify_package(pkg, allow_export_ifc=True)
    assert ver["ok"] is True
    assert not ver["forbidden"]
    assert (pkg / "ifc/model.ifc").is_file()
    assert not any("reference.ifc" in p.name.lower() for p in pkg.rglob("*"))

    # 未开启 allow_export_ifc 时仍应拦截 .ifc
    ver_strict = verify_package(pkg, allow_export_ifc=False)
    assert any(p.endswith(".ifc") for p in ver_strict["forbidden"])
    # 模拟混入 reference.ifc 必须被拦截
    fake = tmp_path / "pkg"
    fake.mkdir()
    (fake / "reference.ifc").write_text("x", "utf8")
    (fake / "manifest.json").write_text(
        json.dumps({"files": [{"path": "reference.ifc", "bytes": 1, "sha256": digest(fake / "reference.ifc")}]}),
        "utf8",
    )
    (fake / "checksums.sha256").write_text("", "utf8")
    ver_ref = verify_package(fake, allow_export_ifc=True)
    assert not ver_ref["ok"]
    assert "reference.ifc" in ver_ref["forbidden"]
