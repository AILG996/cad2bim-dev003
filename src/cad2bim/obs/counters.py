# -*- coding: utf-8 -*-
"""可观测性：把「刻意静默」变成可计数的信号。

设计约束（与本仓库解析链路一致）：ezdxf 遇到损坏图元抛出的异常种类不可枚举，
在图元级 raise 会让整题失败，所以这里的 `except Exception` 是**刻意为之的防御**，
不回改成 raise。但完全无声也不行——一旦某张图真的大面积解析失败，
现象只是"构件数变少"，排查时看不见。

于是只加一层：`note_swallow(site)` 记数，`snapshot()` 读。零依赖、零异常外溢、
线程安全；不改变任何控制流。
"""

from __future__ import annotations

import threading

_LOCK = threading.Lock()
_COUNTS: dict[str, int] = {}


def note_swallow(site: str) -> None:
    """记录一次被静默吞掉的异常。site 用 `模块.位置` 形式，便于定位。"""
    with _LOCK:
        _COUNTS[site] = _COUNTS.get(site, 0) + 1


def snapshot() -> dict[str, object]:
    """返回 {"total": int, "by_site": {...}} 的只读快照。"""
    with _LOCK:
        return {"total": sum(_COUNTS.values()), "by_site": dict(_COUNTS)}


def total() -> int:
    with _LOCK:
        return sum(_COUNTS.values())


def reset() -> None:
    """清零计数，供基准脚本与测试各自独立计量。"""
    with _LOCK:
        _COUNTS.clear()


def sites() -> tuple[str, ...]:
    with _LOCK:
        return tuple(sorted(_COUNTS))
