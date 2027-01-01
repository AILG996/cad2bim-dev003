# -*- coding: utf-8 -*-
"""批次目录与题号/层号的显式解析。

为什么需要它：`p25.process()` 原先把某一次本机跑批的时间戳目录写死成默认参数
（`artifacts/p07/sample/20261221-131153-721764/report.json`）。`artifacts/` 不随仓库
分发，于是队友克隆后按 README 跑 `python -m cad2bim.p25` 得到的是 `FileNotFoundError`
指向一个**根本不存在的目录**；更糟的是 `cid="001"` 的默认值会让人以为跑通了 001，
实际在拿 001 的题号去配别的批次。

本模块把两件事变成规则：
- 批次：默认取该模块该 pack 下**最新的合法时间戳批次**（与 `p11.main` 已有做法统一）；
- 题号/层号：显式传入优先并校验；未传时只有在**唯一候选**下才自动推断，
  多解一律报错并列出候选——绝不静默挑一个。
"""

from __future__ import annotations

import re
from pathlib import Path

from cad2bim.geo.column_sections import require

#: 批次目录名口径：YYYYMMDD-HHMMSS-ffffff（与各模块 datetime.now().strftime 一致）
RUN_ID_RE = re.compile(r"\d{8}-\d{6}-\d{6}")


def case_ids_from_report_meta(meta: dict) -> list[str]:
    """从 P07 `report.json` 的内容取完整题号（`complete_cases` 去掉 pack 前缀）。"""
    pack = meta.get("pack_id")
    keys = meta.get("complete_cases") or []
    out: list[str] = []
    for k in keys:
        if not isinstance(k, str) or ":" not in k:
            continue
        p, cid = k.split(":", 1)
        if pack and p != pack:
            continue
        out.append(cid)
    return out


def storey_ids_from_elevations(meta: dict) -> list[str]:
    """从 P07 `<case>/elevations.json` 的 floors 取层号，按出现顺序去重。"""
    out: list[str] = []
    for f in meta.get("floors") or []:
        sid = f.get("storey_id") if isinstance(f, dict) else None
        if isinstance(sid, str) and re.fullmatch(r"F[1-9]", sid) and sid not in out:
            out.append(sid)
    return out


def pick(value, candidates, what: str, hint: str) -> str:
    """显式值先校验再返回；未给值时唯一候选自动取，歧义则报错列出候选。"""
    if value is not None:
        require(str(value) in candidates, f"{what}={value!r} 不在可用集合 {candidates} 中（{hint}）")
        return str(value)
    require(candidates, f"推断不出 {what}：候选为空（{hint}）")
    if len(set(candidates)) > 1:
        raise ValueError(f"{what} 有 {len(set(candidates))} 个候选 {sorted(set(candidates))}，请显式指定（{hint}）")
    return candidates[0]


def latest_run_dir(module: str, pack: str = "sample", root=Path("artifacts")) -> Path | None:
    """返回 `<root>/<module>/<pack>/` 下最新且含 report.json 的批次目录。"""
    base = Path(root) / module / pack
    if not base.is_dir():
        return None
    cands = [
        d
        for d in base.iterdir()
        if d.is_dir() and RUN_ID_RE.fullmatch(d.name) and (d / "report.json").is_file()
    ]
    return max(cands, key=lambda d: d.name) if cands else None


def latest_report(module: str, pack: str = "sample", root=Path("artifacts")) -> Path:
    """同 `latest_run_dir`，但拿不到就报可操作的错误（而非抛 IndexError）。"""
    d = latest_run_dir(module, pack, root)
    require(d is not None, f"未找到 {module} 的 {pack} 批次产物（{base_hint(module, pack, root)}），请先跑完上游或用命令行显式指定")
    return d / "report.json"


def base_hint(module: str, pack: str, root) -> str:
    return (Path(root) / module / pack).as_posix()
