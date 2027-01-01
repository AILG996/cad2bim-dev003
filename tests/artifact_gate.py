# -*- coding: utf-8 -*-
"""历史批次产物守卫。

背景：`P19`–`P27` 的一部分回归直接读本机 `artifacts/` 下已冻结的批次目录
（如 `artifacts/codex_acceptance/20261222-180839-993344/...`）。`artifacts/` 是
运行产物，`.gitignore` 已整目录排除，因此这些目录**不随仓库分发**——新克隆出来
直接 `FileNotFoundError`，测试报告上是一堆红字，而不是"这台机器还没跑过该批次"。

本模块把这种前置条件写成显式契约：

- 产物缺失 → `pytest.skip`，reason 里给出缺失路径与补齐方式（可审计，不静默）；
- 设 `CAD2BIM_REQUIRE_ARTIFACTS=1` → 同一条件改为 **assert 失败**，用于本机验收，
  防止有人把"本该真跑的回归"长期静默成 skip 而无人发现。

不用于：与产物无关的纯逻辑测试（那些必须在任何机器上真跑）。
"""

from __future__ import annotations

import os
from functools import wraps
from pathlib import Path

import pytest

#: 仓库根（本文件位于 <repo>/tests/）
ROOT = Path(__file__).resolve().parents[1]

#: 置 1 时产物缺失不再 skip 而是失败，供本机/CI 已备好 artifacts 时强制真跑。
STRICT = os.environ.get("CAD2BIM_REQUIRE_ARTIFACTS", "").strip() == "1"


def _abs(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def missing_artifacts(paths) -> list[Path]:
    """返回不存在的路径列表（相对路径按仓库根解析）。"""
    return [p for p in (_abs(x) for x in paths) if not p.exists()]


def _describe(paths) -> str:
    return ", ".join(str(p.relative_to(ROOT).as_posix()) if _abs(p).is_relative_to(ROOT) else str(p) for p in paths)


def needs_artifacts(*paths):
    """装饰依赖 `artifacts/` 历史批次的测试：缺产物即 skip，STRICT 模式即失败。

    用法::

        @needs_artifacts(P11, P12, P13)
        def test_load_structure_counts():
            ...

    产物存在时装饰器为空操作，测试照常真跑，覆盖面不缩水。
    """
    gone = missing_artifacts(paths)
    if not gone:
        return lambda func: func

    listed = ", ".join(p.relative_to(ROOT).as_posix() for p in gone)
    if STRICT:
        def strict_deco(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                raise AssertionError(
                    "CAD2BIM_REQUIRE_ARTIFACTS=1 要求产物在位，但缺失：" + listed
                )

            return wrapper

        return strict_deco

    return pytest.mark.skip(
        reason=(
            "需要本机历史批次产物（未随仓库分发，.gitignore 排除 artifacts/）：" + listed
            + "。按 docs/guides/初赛复现_RUNBOOK.md 跑出对应批次后即可真跑；"
            "已备好产物请设 CAD2BIM_REQUIRE_ARTIFACTS=1 强制校验。"
        )
    )


def describe(paths) -> str:
    """给断言消息用的可读路径串（相对仓库根）。"""
    return _describe(paths)
