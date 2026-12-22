"""独立复核 P22 包内文件、哈希、合规与压缩包。"""

from hashlib import sha256
import json
from pathlib import Path
import sys
import zipfile

from cad2bim.p02 import load


def digest(path):
    value = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def audit(run):
    report = load(run / "report.json")
    files = load(run / "files.json")
    package = run / "package"
    manifest = json.loads((package / "manifest.json").read_text("utf8"))
    assert report["version"] == "P22.1" and report["ok"]
    assert report["package_files"] == manifest["count"] >= 200
    assert report["package_bytes"] == manifest["total_bytes"]
    assert report["checks"] == 8 and report["checks_passed"] == 8
    assert report["forbidden"] == 0 and report["hashes_ok"]
    assert report["missing_structure"] == 0 and report["p19_missing_structure"] == 45
    assert report["structure"] == 45 and report["p23_components"] == 199
    assert report["cases"] == 5 and report["inputs"] == 15
    assert report["ifc_generated"] is False and report["reference_read"] is False
    assert (package / "提交说明.md").is_file()
    assert (package / "3d/index.html").is_file()
    assert "reference.ifc" in (package / "提交说明.md").read_text("utf8")
    manifest_paths = {item["path"] for item in manifest["files"]}
    for item in manifest["files"]:
        path = package / item["path"]
        assert path.is_file()
        assert path.stat().st_size == item["bytes"]
        assert digest(path) == item["sha256"]
        assert "reference" not in item["path"].lower()
        assert not item["path"].lower().endswith(".ifc")
        assert "/data/" not in item["path"] or item["path"].startswith("data/")
    actual = {
        str(path.relative_to(package)).replace("\\", "/")
        for path in package.rglob("*")
        if path.is_file()
    }
    assert actual == manifest_paths | {"manifest.json", "checksums.sha256"}
    lines = (package / "checksums.sha256").read_text("utf8").strip().splitlines()
    assert len(lines) == manifest["count"]
    for line in lines:
        value, name = line.split("  ", 1)
        assert value == digest(package / name)
    archive = run / "submission.zip"
    assert archive.is_file() and archive.stat().st_size == report["zip_bytes"]
    assert digest(archive) == report["zip_sha256"]
    with zipfile.ZipFile(archive) as zipped:
        names = set(zipped.namelist())
        assert names == actual
        assert not any(name.lower().endswith(".ifc") or "reference" in name.lower() for name in names)
    checks = files["checks"]
    assert len(checks) == 8 and all(row["ok"] for row in checks)
    gaps = files["gaps"]
    assert len(gaps) == 6 and gaps[0]["count"] == 45
    print(
        "已复核",
        report["package_files"],
        "个文件，",
        round(report["package_bytes"] / 1048576, 3),
        "MB；压缩",
        round(report["zip_bytes"] / 1048576, 3),
        "MB；检查",
        report["checks_passed"],
        "/",
        report["checks"],
        "，禁止项",
        report["forbidden"],
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
