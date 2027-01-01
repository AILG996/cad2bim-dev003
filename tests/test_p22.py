"""P22 清单、哈希、合规扫描与压缩包。"""

import pytest

from cad2bim.geo.packaging import (
    checklist,
    collect,
    copy_tree,
    demos,
    source_files,
    verify,
    write_manifest,
    zip_package,
)


from artifact_gate import needs_artifacts

# 本机历史批次产物（artifacts/ 不随仓库分发，缺失时由 artifact_gate 诚实 skip）
BASELINE_P19 = "artifacts/codex_acceptance/20261222-180839-993344/p19/sample/20261222-180859-588111"
P12_SRC = "artifacts/p12/sample/20261221-185042-507947"
P13_SRC = "artifacts/p13/sample/20261222-123818-687302"
STALE_P23 = "artifacts/p23/sample/20261222-182445-804089"
def make_package(tmp_path):
    package = tmp_path / "package"
    (package / "data").mkdir(parents=True)
    (package / "data/a.json").write_text('{"a":1}', "utf8")
    (package / "b.md").write_text("hello", "utf8")
    rows = collect(
        [
            (package / "data/a.json", "data/a.json", "data"),
            (package / "b.md", "b.md", "doc"),
        ]
    )
    return package, rows


def test_collect_and_manifest(tmp_path):
    package, rows = make_package(tmp_path)
    assert rows[0]["package_path"] == "data/a.json"
    assert rows[0]["bytes"] == 7 and len(rows[0]["sha256"]) == 64
    payload = write_manifest(package, rows, dict(version="P22.1"))
    assert payload["count"] == 2 and payload["total_bytes"] == 12
    assert (package / "checksums.sha256").read_text("utf8").count("\n") == 2


def test_copy_tree(tmp_path):
    source = tmp_path / "src.txt"
    source.write_text("x", "utf8")
    rows = collect([(source, "docs/src.txt", "doc")])
    package = tmp_path / "pkg"
    copy_tree(rows, package)
    assert (package / "docs/src.txt").read_text("utf8") == "x"


def test_verify_good(tmp_path):
    package, rows = make_package(tmp_path)
    write_manifest(package, rows, {})
    result = verify(package)
    assert result["ok"] and result["count"] == 2 and not result["forbidden"]


def test_verify_tamper(tmp_path):
    package, rows = make_package(tmp_path)
    write_manifest(package, rows, {})
    (package / "b.md").write_text("changed", "utf8")
    result = verify(package)
    assert not result["ok"]
    assert any(row["reason"] == "字节数不符" for row in result["rows"])


def test_verify_forbidden(tmp_path):
    package, rows = make_package(tmp_path)
    write_manifest(package, rows, {})
    (package / "evil.ifc").write_text("x", "utf8")
    result = verify(package)
    assert not result["ok"] and "evil.ifc" in result["forbidden"]


def test_zip_package(tmp_path):
    package, rows = make_package(tmp_path)
    write_manifest(package, rows, {})
    target = zip_package(package, tmp_path / "sub.zip")
    import zipfile

    with zipfile.ZipFile(target) as archive:
        names = archive.namelist()
    assert "data/a.json" in names and "b.md" in names and "manifest.json" in names


def test_checklist_pass():
    files = [dict(category="source" if index % 2 else "test") for index in range(120)]
    verification = dict(ok=True, count=201, rows=[dict(ok=True)], forbidden=[])
    checks = checklist(
        dict(components=154),
        dict(missing_structure=45, overbuilt_total=0),
        dict(cases=5, full_chain=1, input_files=15, input_errors=0),
        "452 passed",
        verification,
        files,
        dict(components=199, missing=0, overbuilt=0),
    )
    assert len(checks) == 8 and all(row["ok"] for row in checks)


def test_checklist_fail():
    verification = dict(ok=True, count=201, rows=[dict(ok=True)], forbidden=[])
    checks = checklist(
        dict(components=153, duplicates=1),
        dict(actual_total=154, missing_structure=41, overbuilt_total=1),
        dict(cases=5, full_chain=0, input_files=14, input_errors=1),
        "未记录",
        verification,
        [],
    )
    assert not all(row["ok"] for row in checks)
    assert {row["key"] for row in checks if not row["ok"]} == {"C1", "C2", "C3", "C4", "C7", "C8"}


def test_source_files_excludes_pycache():
    files = source_files(".")
    names = [str(path).replace("\\", "/") for path, _, _ in files]
    assert not any("__pycache__" in name for name in names)
    assert any(name.endswith("p22.py") for name in names)
    assert any(path.name == "P19_使用与验收.md" for path, _, _ in files)
    assert not any("/cad2bim/pipeline/" in name for name in names)
    assert not any("pipeline_v01" in name or "batch_v01" in name or "codex_bridge" in name for name in names)
    assert not any("test_v01_pipeline" in name or "test_batch_001_005" in name for name in names)


def test_collect_missing_file(tmp_path):
    with pytest.raises(ValueError, match="文件不存在"):
        collect([(tmp_path / "none.txt", "none.txt", "doc")])


def test_verify_missing(tmp_path):
    package, rows = make_package(tmp_path)
    write_manifest(package, rows, {})
    (package / "b.md").unlink()
    result = verify(package)
    assert not result["ok"]
    assert any(row["reason"] == "文件缺失" for row in result["rows"])


def test_demos():
    assert len(demos()) == 3
    assert demos()[0]["expect"]["manifest"] is True


def test_checksums_format(tmp_path):
    package, rows = make_package(tmp_path)
    write_manifest(package, rows, {})
    lines = (package / "checksums.sha256").read_text("utf8").strip().splitlines()
    assert len(lines) == 2
    assert lines[0].split("  ")[1] == "data/a.json"
    assert len(lines[0].split("  ")[0]) == 64


def test_p23_checklist_no_hardcoded_199_or_5_cases():
    """P23 错例：P22 打包清单检查不应写死 199 构件或 5 题 15 份输入。"""
    files = [dict(category="source" if index % 2 else "test") for index in range(120)]
    verification = dict(ok=True, count=201, rows=[dict(ok=True)], forbidden=[])
    checks = checklist(
        dict(components=195, duplicates=0, conflicts=0),
        dict(actual_total=195, missing_structure=0, overbuilt_total=0, parent_errors=0, duplicates=0, shifts=0, test_leaks=0),
        dict(cases=2, full_chain=1, input_files=6, input_errors=0),
        "500 passed",
        verification,
        files,
    )
    assert len(checks) == 8 and all(row["ok"] for row in checks), [c for c in checks if not c["ok"]]


@needs_artifacts(BASELINE_P19, P12_SRC, P13_SRC, STALE_P23)
def test_p23_p22_rejects_mismatched_p23_batch(tmp_path):
    """P23 错例：P22 显式传入串批 P23 时必须拦截。"""
    from pathlib import Path
    from cad2bim import p20, p21, p22

    baseline_p19 = Path("artifacts/codex_acceptance/20261222-180839-993344/p19/sample/20261222-180859-588111")
    p12_src = Path("artifacts/p12/sample/20261221-185042-507947")
    p13_src = Path("artifacts/p13/sample/20261222-123818-687302")
    p20_run, _ = p20.process(baseline_p19, root=tmp_path, p12=p12_src, p13=p13_src)
    p21_run, p21_rep = p21.process(root=tmp_path, p20=p20_run)
    assert p21_rep["ok"] and p21_rep["p20_missing"] == 41
    p22_run, p22_rep = p22.process(p21_run, root=tmp_path)
    assert p22_rep["ok"] and p22_rep["missing_structure"] == 41 and p22_rep["forbidden"] == 0
    stale_p23 = Path("artifacts/p23/sample/20261222-182445-804089")
    if stale_p23.is_dir():
        with pytest.raises(ValueError, match="串批"):
            p22.process(p21_run, root=tmp_path, p23=stale_p23)
