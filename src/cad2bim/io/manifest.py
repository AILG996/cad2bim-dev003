"""P01 目录扫描、输入隔离及逐文件指纹。"""

from __future__ import annotations

import hashlib
import re
import stat
from pathlib import Path

from cad2bim.defaults import CASE_DIR_REGEX, REQUIRED_INPUT_FILES, IGNORED_REFERENCE_FILENAME


def make_case_key(pack_id: str, case_id: str) -> str:
    """
    生成全局唯一的题目编号，格式为 `pack_id:case_id`。

    为什么需要这样做：
    公开样题包与初赛测试包内部都从 `001` 开始编号；
    如果只用 `001` 保存中间结果或日志，后跑的包会直接覆盖先跑的结果。

    参数：
        pack_id: 题包标识，如 "sample"（公开样题）或 "preliminary"（初赛）。
        case_id: 三位题号字符串，如 "001"。

    返回：
        形如 "sample:001" 的唯一主键字符串。

    异常：
        ValueError: 当 pack_id 或 case_id 去除空白后为空时抛出。
    """
    clean_pack = pack_id.strip()
    clean_case = case_id.strip()
    if not clean_pack or not clean_case:
        raise ValueError("pack_id 和 case_id 都不能为空，否则无法生成唯一题目编号。")
    return f"{clean_pack}:{clean_case}"


def scan_case_dirs(root_dir: str | Path, pack_id: str) -> dict:
    """
    仅扫描题包根目录第一层，识别合法的三位数字题号文件夹。

    安全与透明原则：
    1. 只检查文件夹名称，不读取任何 DXF 或 reference.ifc 内容；
    2. 不符合规则的文件/文件夹（如 `说明.md`）不会悄悄丢弃，而是记录在 ignored_entries 中，
       方便人工审查“是不是有题号目录命名异常导致被漏扫”。

    参数：
        root_dir: 题包解压后的根目录路径。
        pack_id: 题包标识（如 "sample"）。

    返回：
        包含 pack_id、root_dir、cases（合法题号目录列表）和 ignored_entries（被跳过项及原因）的字典。

    异常：
        FileNotFoundError: 当 root_dir 不存在时抛出。
        NotADirectoryError: 当 root_dir 不是目录时抛出。
    """
    root_path = Path(root_dir).resolve()
    if not root_path.exists():
        raise FileNotFoundError(f"题包目录不存在：{root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"路径不是目录：{root_path}")

    pattern = re.compile(CASE_DIR_REGEX)
    cases: list[dict[str, str]] = []
    ignored_entries: list[dict[str, str]] = []

    for entry in sorted(root_path.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            ignored_entries.append(
                {
                    "name": entry.name,
                    "reason": "不是文件夹（如说明文档或压缩包）",
                }
            )
            continue

        if not entry.name.isascii() or not pattern.fullmatch(entry.name):
            ignored_entries.append(
                {
                    "name": entry.name,
                    "reason": f"文件夹名不符合三位题号规则（{CASE_DIR_REGEX}）",
                }
            )
            continue

        cases.append(
            {
                "case_key": make_case_key(pack_id, entry.name),
                "pack_id": pack_id.strip(),
                "case_id": entry.name,
                "case_dir": str(entry),
            }
        )

    return {
        "pack_id": pack_id.strip(),
        "root_dir": str(root_path),
        "cases": cases,
        "ignored_entries": ignored_entries,
    }


def check_triplet(case_dir: Path, isolated: Path) -> tuple[dict, list[str]]:
    """只复制三项输入。拒绝链接、重解析点和空文件，参考文件只看名称。"""
    errors = []
    record: dict = {"sha256": {}, "bytes": {}, "reference_present": False}
    if not case_dir.is_dir():
        return record, [f"缺少题号目录 {case_dir.name}"]
    if case_dir.resolve() != case_dir or case_dir.is_symlink():
        return record, ["题号目录是链接，已拦截"]
    record["reference_present"] = any(p.name == IGNORED_REFERENCE_FILENAME for p in case_dir.iterdir())
    for key, rel in REQUIRED_INPUT_FILES.items():
        path = case_dir / rel
        target = isolated / rel
        try:
            for part in (path.parent, path):
                info = part.lstat()
                if (
                    stat.S_ISLNK(info.st_mode)
                    or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                ):
                    raise ValueError("禁止通过链接读取")
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("只允许独立普通文件")
            if not info.st_size:
                raise ValueError("空文件")
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            size = 0
            with path.open("rb") as src, target.open("xb") as dst:
                while chunk := src.read(1024 * 1024):
                    size += dst.write(chunk)
                    digest.update(chunk)
            if size != info.st_size:
                raise ValueError("读取期间长度变化，请重跑")
            record[key] = str(target)
            record["sha256"][key] = digest.hexdigest()
            record["bytes"][key] = size
        except FileNotFoundError:
            errors.append(f"{rel} 缺失")
        except (OSError, ValueError) as exc:
            errors.append(f"{rel} {exc}")
    return record, errors
