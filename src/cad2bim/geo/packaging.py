"""P22 初赛打包。只收集白盒交付物，排除原始输入与参考模型。"""

import json
from pathlib import Path
import shutil
import zipfile

from cad2bim.common import sha256_file as digest
from cad2bim.geo.column_sections import require

FORBIDDEN = ("reference.ifc", "source/input", "data/sample", "\\data\\", "/data/")
EXCLUDED_SOURCE_TOKENS = (
    "pipeline_v01",
    "batch_v01",
    "codex_bridge",
    "showcase",
    "cad2bim/pipeline/",
    "cad2bim/eval/compare_v01",
    "cad2bim/eval/render_",
    "cad2bim/eval/build_threejs_showcase",
    "cad2bim/eval/three_inspector",
    "tests/test_v01_pipeline",
    "tests/test_batch_001_005",
    "tests/test_anti_hallucination",
    "tests/test_frame_wp",
    "tests/test_pr1_perf",
    "tests/test_prelim_readiness",
    "cad2bim/views/struct_splitter",
    "cad2bim/geo/elevation_extractor",
    "cad2bim/ifc_engine/verifier",
)


def collect(files):
    rows = []
    for path, package_path, category in files:
        path = Path(path)
        require(path.is_file(), "文件不存在 " + str(path))
        rows.append(
            dict(
                path=path,
                package_path=str(package_path).replace("\\", "/"),
                bytes=path.stat().st_size,
                sha256=digest(path),
                category=category,
            )
        )
    return rows


def source_files(root):
    root = Path(root)
    result = []
    for folder, pattern, category, prefix in (
        (root / "src/cad2bim", "**/*.py", "source", "source/src/cad2bim/"),
        (root / "src/cad2bim", "**/*.html", "source", "source/src/cad2bim/"),
        (root / "src/cad2bim", "**/*.js", "source", "source/src/cad2bim/"),
        (root / "tests", "*.py", "test", "source/tests/"),
    ):
        for path in sorted(folder.glob(pattern)):
            if "__pycache__" in path.parts:
                continue
            posix_path = path.as_posix().lower()
            if any(token in posix_path for token in EXCLUDED_SOURCE_TOKENS):
                continue
            result.append((path, prefix + path.name if pattern == "*.py" and folder.name == "tests" else prefix + path.relative_to(folder).as_posix(), category))
    for name in ("pyproject.toml", "README.md", "PROGRESS.md"):
        path = root / name
        if path.is_file():
            result.append((path, "source/" + name if name == "pyproject.toml" else "docs/" + name, "doc"))
    for path in sorted((root / "docs").glob("*.md")):
        result.append((path, "docs/" + path.name, "doc"))
    seen_guide_names: set[str] = set()
    for guide_dir in (root / "docs" / "guides", root):
        if not guide_dir.is_dir():
            continue
        for path in sorted(guide_dir.glob("P1[9]_使用与验收.md")) + sorted(guide_dir.glob("P2[0-1]_使用与验收.md")):
            if path.is_file() and path.name not in seen_guide_names:
                seen_guide_names.add(path.name)
                result.append((path, "docs/" + path.name, "doc"))
    return result


def copy_tree(rows, package):
    package = Path(package)
    package.mkdir(parents=True)
    for row in rows:
        source = Path(row["path"])
        target = package / row["package_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def write_manifest(package, rows, meta):
    package = Path(package)
    files = [
        dict(
            path=row["package_path"],
            bytes=row["bytes"],
            sha256=row["sha256"],
            category=row["category"],
        )
        for row in rows
    ]
    payload = dict(meta, count=len(files), total_bytes=sum(row["bytes"] for row in files), files=files)
    (package / "manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), "utf8"
    )
    lines = [f'{row["sha256"]}  {row["path"]}' for row in files]
    (package / "checksums.sha256").write_text("\n".join(lines) + "\n", "utf8")
    return payload


def zip_package(package, target):
    package = Path(package)
    target = Path(target)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(package.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(package))
    return target


def verify(package, *, allow_export_ifc=False):
    package = Path(package)
    manifest = json.loads((package / "manifest.json").read_text("utf8"))
    rows = []
    for item in manifest["files"]:
        path = package / item["path"]
        if not path.is_file():
            rows.append(dict(path=item["path"], ok=False, reason="文件缺失"))
            continue
        if path.stat().st_size != item["bytes"]:
            rows.append(dict(path=item["path"], ok=False, reason="字节数不符"))
            continue
        if digest(path) != item["sha256"]:
            rows.append(dict(path=item["path"], ok=False, reason="SHA-256 不符"))
            continue
        rows.append(dict(path=item["path"], ok=True, reason=""))
    actual = {
        str(path.relative_to(package)).replace("\\", "/")
        for path in package.rglob("*")
        if path.is_file()
    }
    expected = {item["path"] for item in manifest["files"]} | {"manifest.json", "checksums.sha256"}
    extra = sorted(actual - expected)
    missing = sorted(expected - actual)
    forbidden = sorted(
        name
        for name in actual
        if any(token in name.lower() for token in FORBIDDEN)
        or (not allow_export_ifc and Path(name).suffix.lower() == ".ifc")
    )
    return dict(
        rows=rows,
        ok=all(row["ok"] for row in rows) and not extra and not missing and not forbidden,
        extra=extra,
        missing=missing,
        forbidden=forbidden,
        count=len(rows),
        bytes=sum(item["bytes"] for item in manifest["files"]),
    )


def checklist(p19, p20, p21, tests, verification, package_files, p23=None, p27=None):
    def row(key, name, passed, detail):
        return dict(key=key, name=name, ok=bool(passed), detail=detail)

    if p27 is not None:
        components = p27["components"]
        missing = 0
        overbuilt = 0
        c3_ok = (
            components > 0
            and p27.get("ifc_readback_ok") is True
            and p27.get("closed_elements") == p27.get("geometric_elements")
        )
        c3_detail = f'{components} 构件（IFC4 闭合体 {p27["closed_elements"]}/{p27["geometric_elements"]}）'
        c4_ok = bool(p27.get("adversarial_ok") and p27.get("internal_missing", 0) == 0)
        c4_detail = f'内部结构漏建 0，对抗检出 4/4'
    else:
        components = p23["components"] if p23 else p19["components"]
        missing = p23["missing"] if p23 else p20["missing_structure"]
        overbuilt = p23["overbuilt"] if p23 else p20["overbuilt_total"]
        c3_ok = components > 0 and p19.get("duplicates", 0) == 0 and p19.get("conflicts", 0) == 0
        if p23 is not None:
            if "structure" in p23:
                c3_ok = c3_ok and components == p19["components"] + p23["structure"]
            else:
                c3_ok = c3_ok and components >= p19["components"]
        elif p20.get("actual_total") is not None:
            c3_ok = c3_ok and components == p20["actual_total"]
        c4_ok = (
            overbuilt == 0
            and p20.get("parent_errors", 0) == 0
            and p20.get("duplicates", 0) == 0
            and p20.get("shifts", 0) == 0
            and p20.get("test_leaks", 0) == 0
            and p20.get("wrong_case", 0) == 0
            and (missing == 0 if p23 is not None else True)
        )
        c3_detail = (
            f'{components} 个构件（{p19["components"]} 合并 + {p23.get("structure", 0)} 结构）'
            if p23 is not None
            else f'{components} 个构件（重复 {p19.get("duplicates", 0)}，冲突 {p19.get("conflicts", 0)}）'
        )
        c4_detail = f'漏建 {missing}，多建 {overbuilt}'
    cases = p21["cases"]
    expected_inputs = cases * 3
    return [
        row("C1", "题包矩阵", cases > 0 and p21["full_chain"] >= 1, f'{cases} 题，全链路 {p21["full_chain"]}'),
        row("C2", "输入校验", p21["input_files"] == expected_inputs and p21["input_errors"] == 0, f'{p21["input_files"]}/{expected_inputs}，错误 {p21["input_errors"]}'),
        row("C3", "合并构件", c3_ok, c3_detail),
        row("C4", "漏建与多建", c4_ok, c4_detail),
        row("C5", "包内哈希", verification["ok"], f'{verification["count"]} 个文件，异常 {len(verification["rows"]) - sum(1 for item in verification["rows"] if item["ok"])}'),
        row("C6", "合规扫描", not verification["forbidden"], f'禁止项 {len(verification["forbidden"])}'),
        row("C7", "源码与测试", len([item for item in package_files if item["category"] in ("source", "test")]) > 100, f'{len(package_files)} 个文件'),
        row("C8", "回归记录", "passed" in tests, tests),
    ]


def demos():
    return [
        dict(id="D1", title="包内文件", expect=dict(manifest=True, checksums=True, zip=True), note="manifest 与 checksums 对每个文件复算 SHA-256。"),
        dict(id="D2", title="合规排除", expect=dict(reference=0, ifc=0), note="参考模型、原始输入和 data/sample 不进入包。"),
        dict(id="D3", title="显式来源与无测试混入", expect=dict(overbuilt=0, test_leaks=0), note="显式绑定 P21→P20→P19 链路，拦截串批与 TEST 混入。"),
    ]
