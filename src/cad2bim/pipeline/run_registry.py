# -*- coding: utf-8 -*-
"""
转换产物时间戳与最新批次自动解析注册表。

职责：
1. 为单题/批量转换提供统一的本地带时区 ISO8601 时间戳 (`generated_at`) 与可排序批次号 (`run_id`, `YYYYMMDD_HHMMSS`)；
2. 原子写入 `<out_root>/LATEST.json` 与 `<run_dir>/run_meta.json`，避免中断或并发读取导致指针损坏；
3. 为所有验收、对比、渲染工具提供 `resolve_latest_run_dir()` 与 `read_conversion_metadata()`，
   每次检验传入根目录时自动锁定时间最新的有效转换批次，杜绝误检旧缓存产物。

合规边界：本模块属于通用产物管理，零接触任何评测参考模型。
"""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

LATEST_POINTER_FILENAME = "LATEST.json"
RUN_META_FILENAME = "run_meta.json"
BATCH_SUMMARY_FILENAME = "batch_v01_summary.json"
PIPELINE_SUMMARY_FILENAME = "pipeline_summary.json"

_TIMESTAMP_DIR_RE = re.compile(r"(?:^|[_-])(\d{8}_\d{6}(?:_\d+)?)$")


def now_local_dt() -> datetime:
    """返回带本地时区信息的当前 datetime。"""
    return datetime.now().astimezone()


def now_local_iso(dt: datetime | None = None) -> str:
    """返回本地时区 ISO8601 字符串（精确到秒，例如 2026-12-25T22:35:12+08:00）。"""
    cur = dt if dt is not None else now_local_dt()
    if cur.tzinfo is None:
        cur = cur.astimezone()
    return cur.isoformat(timespec="seconds")


def format_epoch_local_iso(epoch: float) -> str:
    """将 POSIX 时间戳格式化为本地时区 ISO8601 字符串。"""
    return datetime.fromtimestamp(float(epoch)).astimezone().isoformat(timespec="seconds")


def parse_iso_to_epoch(value: Any) -> float | None:
    """将 ISO8601 字符串安全解析为 POSIX 秒；不可解析时返回 None。"""
    if not value or not isinstance(value, str):
        return None
    s = value.strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.astimezone()
        return dt.timestamp()
    except Exception:
        return None


def make_run_timestamp(dt: datetime | None = None) -> dict[str, Any]:
    """生成一次转换的统一时间戳结构：`run_id`、`generated_at`、`generated_at_epoch`。"""
    cur = dt if dt is not None else now_local_dt()
    if cur.tzinfo is None:
        cur = cur.astimezone()
    return {
        "run_id": cur.strftime("%Y%m%d_%H%M%S"),
        "generated_at": cur.isoformat(timespec="seconds"),
        "generated_at_epoch": round(cur.timestamp(), 3),
    }


def write_json_atomic(path: str | Path, payload: Any) -> Path:
    """通过同目录临时文件 + os.replace 原子写入 UTF-8 JSON。"""
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(str(tmp_path), str(target))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise
    return target


def prepare_timestamped_run_dir(
    base_dir: str | Path,
    *,
    prefix: str = "run",
    run_id: str | None = None,
) -> tuple[Path, str]:
    """在 `base_dir` 下创建唯一的带时间戳批次目录（同秒冲突自动追加 `_01`/`_02` 后缀）。"""
    base = Path(base_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)
    base_run_id = run_id or make_run_timestamp()["run_id"]
    clean_prefix = prefix.strip("_- ") if prefix else "run"

    candidate_run_id = base_run_id
    candidate = base / f"{clean_prefix}_{candidate_run_id}"
    seq = 1
    while candidate.exists():
        candidate_run_id = f"{base_run_id}_{seq:02d}"
        candidate = base / f"{clean_prefix}_{candidate_run_id}"
        seq += 1
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate, candidate_run_id


def write_latest_pointer(
    base_dir: str | Path,
    run_dir: str | Path,
    *,
    run_id: str,
    generated_at: str,
    kind: str = "batch",
    extra: dict[str, Any] | None = None,
) -> Path:
    """在 `base_dir/LATEST.json` 原子写入指向最新转换目录的指针。"""
    base = Path(base_dir).resolve()
    target = Path(run_dir).resolve()
    try:
        rel = target.relative_to(base).as_posix()
    except ValueError:
        rel = target.name
    epoch = parse_iso_to_epoch(generated_at)
    if epoch is None:
        epoch = now_local_dt().timestamp()
    doc: dict[str, Any] = {
        "schema_version": 1,
        "kind": kind,
        "run_id": str(run_id),
        "generated_at": str(generated_at),
        "generated_at_epoch": round(float(epoch), 3),
        "run_dir": str(target),
        "run_dir_rel": rel,
        "updated_at": now_local_iso(),
    }
    if extra:
        doc.update(extra)
    return write_json_atomic(base / LATEST_POINTER_FILENAME, doc)


def _safe_read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _dir_has_case_ifcs(d: Path) -> list[Path]:
    """返回目录内直接存在或一层 `<cid>/<cid>.ifc` 存在的转换 IFC 列表。"""
    if not d.is_dir():
        return []
    found: list[Path] = []
    for p in d.iterdir():
        if p.is_file() and p.suffix.lower() == ".ifc":
            found.append(p)
        elif p.is_dir():
            cand = p / f"{p.name}.ifc"
            if cand.is_file():
                found.append(cand)
    return found


def _is_valid_run_dir(d: Path) -> bool:
    """判断目录是否为一次有效的单题或批量转换输出目录（必须含实际 IFC 且非全失败批次）。"""
    if not d.is_dir():
        return False
    if not _dir_has_case_ifcs(d):
        return False
    batch_doc = _safe_read_json(d / BATCH_SUMMARY_FILENAME)
    if batch_doc is not None and isinstance(batch_doc.get("ok_cases"), int) and batch_doc["ok_cases"] <= 0:
        return False
    meta_doc = _safe_read_json(d / RUN_META_FILENAME)
    if (
        meta_doc is not None
        and str(meta_doc.get("kind") or "").lower() == "batch"
        and isinstance(meta_doc.get("ok_cases"), int)
        and meta_doc["ok_cases"] <= 0
    ):
        return False
    return True


def _extract_dir_generated_epoch(d: Path) -> tuple[float, str]:
    """提取目录中显式记录的最新转换时间戳（epoch 秒）与 run_id。"""
    epochs: list[float] = []
    run_id = ""

    for fname in (BATCH_SUMMARY_FILENAME, RUN_META_FILENAME, PIPELINE_SUMMARY_FILENAME):
        doc = _safe_read_json(d / fname)
        if not doc:
            continue
        if not run_id and doc.get("run_id"):
            run_id = str(doc["run_id"])
        ep = parse_iso_to_epoch(doc.get("generated_at"))
        if ep is not None:
            epochs.append(ep)
        ep_num = doc.get("generated_at_epoch")
        if isinstance(ep_num, (int, float)):
            epochs.append(float(ep_num))
        # 兼容 batch_v01_summary.json 中各题自己的 generated_at
        for row in doc.get("cases") or []:
            if isinstance(row, dict):
                cep = parse_iso_to_epoch(row.get("generated_at"))
                if cep is not None:
                    epochs.append(cep)

    # 若顶层无显式时间戳，则仅检查真实单题子目录（跳过时间戳批次目录与 batch 子目录，避免老平铺父目录窃取新子批次时间）
    if not epochs and d.is_dir():
        for sub in d.iterdir():
            if not sub.is_dir():
                continue
            if _TIMESTAMP_DIR_RE.search(sub.name) or (sub / BATCH_SUMMARY_FILENAME).is_file():
                continue
            for fname in (PIPELINE_SUMMARY_FILENAME, RUN_META_FILENAME):
                sdoc = _safe_read_json(sub / fname)
                if not sdoc:
                    continue
                if str(sdoc.get("kind") or "").lower() == "batch":
                    continue
                if not run_id and sdoc.get("run_id"):
                    run_id = str(sdoc["run_id"])
                ep = parse_iso_to_epoch(sdoc.get("generated_at"))
                if ep is not None:
                    epochs.append(ep)

    if not run_id:
        m = _TIMESTAMP_DIR_RE.search(d.name)
        if m:
            run_id = m.group(1)

    return (max(epochs) if epochs else 0.0), run_id


def _run_freshness_key(d: Path, pointer_bonus: int = 0) -> tuple[float, float, float, str, int, str]:
    """构造可全序比较的新鲜度键：显式 generated_at > IFC mtime > 摘要 mtime > run_id > 指针加权。"""
    explicit_epoch, run_id = _extract_dir_generated_epoch(d)
    ifcs = _dir_has_case_ifcs(d)
    max_ifc_mtime = max((p.stat().st_mtime for p in ifcs), default=0.0)
    summary_mtimes = [
        (d / fn).stat().st_mtime
        for fn in (BATCH_SUMMARY_FILENAME, RUN_META_FILENAME, PIPELINE_SUMMARY_FILENAME)
        if (d / fn).is_file()
    ]
    max_summary_mtime = max(summary_mtimes, default=0.0)
    # 主排序键：优先显式 generated_at；若无显式时间则回退到 IFC/摘要 mtime
    primary_time = explicit_epoch if explicit_epoch > 0.0 else max(max_ifc_mtime, max_summary_mtime)
    return (
        round(primary_time, 3),
        round(max_ifc_mtime, 3),
        round(max_summary_mtime, 3),
        run_id,
        pointer_bonus,
        d.name,
    )


def list_run_dirs(base_dir: str | Path) -> list[dict[str, Any]]:
    """列出 `base_dir` 下所有有效转换批次目录（按最新优先降序）。"""
    base = Path(base_dir).resolve()
    if not base.exists():
        return []

    pointer_target: Path | None = None
    latest_doc = _safe_read_json(base / LATEST_POINTER_FILENAME)
    if latest_doc:
        rel = latest_doc.get("run_dir_rel")
        raw = latest_doc.get("run_dir")
        for cand in (
            (base / str(rel)).resolve() if rel else None,
            Path(str(raw)).resolve() if raw else None,
        ):
            if cand is not None and _is_valid_run_dir(cand):
                pointer_target = cand
                break

    candidates: dict[Path, int] = {}
    if pointer_target is not None:
        candidates[pointer_target] = 1

    # 扫描直接子目录中的有效批次目录：
    # 仅将带时间戳命名目录、含 batch_v01_summary.json / kind=batch 的目录、或含多层 <cid>/<cid>.ifc 的目录视为批次目录，
    # 严禁将平铺批次下的单题子目录（如 001/）误判为子批次！
    if base.is_dir():
        for child in base.iterdir():
            if not child.is_dir():
                continue
            is_ts_named = bool(_TIMESTAMP_DIR_RE.search(child.name))
            has_batch_summary = (child / BATCH_SUMMARY_FILENAME).is_file()
            child_meta = _safe_read_json(child / RUN_META_FILENAME) or {}
            is_batch_meta = str(child_meta.get("kind") or "").lower() == "batch"
            child_has_nested_cases = any(
                sub.is_dir() and (sub / f"{sub.name}.ifc").is_file()
                for sub in child.iterdir()
                if sub.is_dir()
            )
            if is_ts_named or has_batch_summary or is_batch_meta or child_has_nested_cases:
                if _is_valid_run_dir(child):
                    resolved_child = child.resolve()
                    candidates[resolved_child] = max(candidates.get(resolved_child, 0), 0)

    # 若 base 本身包含直接产物（平铺历史目录），也纳入比较；当存在更新的 timestamped 子目录时会被自然淘汰
    if _is_valid_run_dir(base):
        candidates[base] = max(candidates.get(base, 0), 0)

    ranked: list[tuple[tuple, Path]] = []
    for d, bonus in candidates.items():
        ranked.append((_run_freshness_key(d, pointer_bonus=bonus), d))
    ranked.sort(key=lambda item: item[0], reverse=True)

    out: list[dict[str, Any]] = []
    for key, d in ranked:
        explicit_epoch, run_id = _extract_dir_generated_epoch(d)
        generated_at = format_epoch_local_iso(key[0]) if key[0] > 0 else ""
        # 保留原始字符串格式（若 JSON 中有）
        for fn in (BATCH_SUMMARY_FILENAME, RUN_META_FILENAME, PIPELINE_SUMMARY_FILENAME):
            doc = _safe_read_json(d / fn)
            if doc and isinstance(doc.get("generated_at"), str) and doc["generated_at"].strip():
                generated_at = doc["generated_at"].strip()
                break
        out.append({
            "run_dir": str(d),
            "run_id": run_id or d.name,
            "generated_at": generated_at,
            "generated_at_epoch": key[0],
            "is_latest_pointer": d == pointer_target,
            "has_explicit_timestamp": explicit_epoch > 0.0,
        })
    return out


def resolve_latest_run_dir(path: str | Path) -> Path:
    """
    自动解析最新的有效转换批次目录：
    - 若传入的是包含 `LATEST.json` 或多个 `run_YYYYMMDD_HHMMSS` 子目录的根目录，返回最新那一次转换的目录；
    - 若传入的本身就是某一次具体批次目录（如 `.../run_20261225_223512` 或平铺 `.../wave5_sample_eval`），直接返回该目录。
    """
    base = Path(path).resolve()
    if not base.exists():
        return base
    ranked = list_run_dirs(base)
    if ranked:
        return Path(ranked[0]["run_dir"]).resolve()
    return base


def resolve_latest_case_ifc(path: str | Path, case_id: str | None = None) -> Path:
    """从单文件、单题根目录或批量根目录中自动定位最新一次转换生成的 IFC 文件路径。"""
    p = Path(path).resolve()
    if p.is_file():
        return p
    resolved_root = resolve_latest_run_dir(p)
    if case_id:
        cand = resolved_root / case_id / f"{case_id}.ifc"
        if cand.is_file():
            return cand
        direct = resolved_root / f"{case_id}.ifc"
        if direct.is_file():
            return direct
        raise FileNotFoundError(f"在最新批次 {resolved_root} 中未找到题 {case_id} 的 IFC 文件")
    # 单题目录直接取唯一或最新 .ifc
    direct_ifcs = sorted(
        (x for x in resolved_root.iterdir() if x.is_file() and x.suffix.lower() == ".ifc"),
        key=lambda x: x.stat().st_mtime,
        reverse=True,
    )
    if direct_ifcs:
        return direct_ifcs[0]
    raise FileNotFoundError(f"在目录 {resolved_root} 中未找到 IFC 文件")


def read_conversion_metadata(
    case_or_run_dir: str | Path,
    *,
    ifc_path: str | Path | None = None,
) -> dict[str, Any]:
    """读取单题或批次的转换时间戳元数据，缺失显式字段时自动回退至 IFC 文件修改时间。"""
    target_dir = Path(case_or_run_dir).resolve()
    ifc = Path(ifc_path).resolve() if ifc_path else None
    if ifc is None and target_dir.is_dir():
        guess = target_dir / f"{target_dir.name}.ifc"
        if guess.is_file():
            ifc = guess

    pipe = _safe_read_json(target_dir / PIPELINE_SUMMARY_FILENAME) or {}
    meta = _safe_read_json(target_dir / RUN_META_FILENAME) or {}
    parent_batch = _safe_read_json(target_dir.parent / BATCH_SUMMARY_FILENAME) or {}
    self_batch = _safe_read_json(target_dir / BATCH_SUMMARY_FILENAME) or {}
    batch = self_batch or parent_batch

    generated_at = ""
    generated_at_source = "unknown"
    for src_name, doc in (
        ("pipeline_summary", pipe),
        ("run_meta", meta),
        ("batch_summary", batch),
    ):
        val = doc.get("generated_at")
        if isinstance(val, str) and val.strip():
            generated_at = val.strip()
            generated_at_source = src_name
            break

    ifc_mtime = ""
    if ifc is not None and ifc.is_file():
        ifc_mtime = format_epoch_local_iso(ifc.stat().st_mtime)
        if not generated_at:
            generated_at = ifc_mtime
            generated_at_source = "ifc_mtime"

    run_id = (
        str(pipe.get("run_id") or "")
        or str(meta.get("run_id") or "")
        or str(batch.get("run_id") or "")
    )
    if not run_id:
        for d in (target_dir, target_dir.parent):
            m = _TIMESTAMP_DIR_RE.search(d.name)
            if m:
                run_id = m.group(1)
                break
    if not run_id and generated_at:
        ep = parse_iso_to_epoch(generated_at)
        if ep is not None:
            run_id = datetime.fromtimestamp(ep).astimezone().strftime("%Y%m%d_%H%M%S")

    return {
        "case_id": str(pipe.get("case_id") or meta.get("case_id") or (ifc.stem if ifc else target_dir.name)),
        "run_id": run_id or target_dir.name,
        "generated_at": generated_at,
        "generated_at_source": generated_at_source,
        "ifc_mtime": ifc_mtime,
        "ifc_path": str(ifc) if ifc is not None else str(pipe.get("ifc_path") or ""),
        "run_dir": str(target_dir.parent if parent_batch else target_dir),
    }
