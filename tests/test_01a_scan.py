# -*- coding: utf-8 -*-
"""步骤 01-A 独立单元测试：验证目录扫描、防覆盖编号与忽略项透明记录。"""

from pathlib import Path

import pytest

from cad2bim.io.manifest import make_case_key, scan_case_dirs

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample"


def test_make_case_key_prevents_collision():
    """公开包与初赛包的同名 001 必须生成不同的唯一编号。"""
    assert make_case_key("sample", "001") == "sample:001"
    assert make_case_key("preliminary", "001") == "preliminary:001"
    assert make_case_key("sample", "001") != make_case_key("preliminary", "001")


def test_make_case_key_rejects_blank():
    """空的 pack_id 或 case_id 必须报错拦截。"""
    with pytest.raises(ValueError):
        make_case_key("", "001")
    with pytest.raises(ValueError):
        make_case_key("sample", "   ")


def test_scan_case_dirs_synthetic_filters_and_explains(tmp_path: Path):
    """合成用例：识别合法三位目录，非目录与不合规则目录须透明记录在 ignored_entries。"""
    (tmp_path / "001").mkdir()
    (tmp_path / "002").mkdir()
    (tmp_path / "tmp").mkdir()
    (tmp_path / "说明.md").write_text("测试", encoding="utf-8")
    (tmp_path / "003").write_text("同名文件不是文件夹", encoding="utf-8")

    result = scan_case_dirs(tmp_path, pack_id="demo")

    assert [c["case_key"] for c in result["cases"]] == ["demo:001", "demo:002"]
    ignored_names = {item["name"] for item in result["ignored_entries"]}
    assert ignored_names == {"tmp", "说明.md", "003"}


def test_scan_case_dirs_missing_root_raises(tmp_path: Path):
    """不存在的目录必须抛出 FileNotFoundError。"""
    with pytest.raises(FileNotFoundError):
        scan_case_dirs(tmp_path / "not_exists", pack_id="demo")


def test_scan_real_sample_pack():
    """真实公开样题包对照：恰好扫出 sample:001–005，且说明.md 被透明记录。"""
    if not SAMPLE.is_dir():
        pytest.skip("公开样题包未解压到 data/sample")
    result = scan_case_dirs(SAMPLE, pack_id="sample")

    assert [c["case_key"] for c in result["cases"]] == [
        "sample:001",
        "sample:002",
        "sample:003",
        "sample:004",
        "sample:005",
    ]
    ignored_names = [item["name"] for item in result["ignored_entries"]]
    assert ignored_names == ["说明.md"]
