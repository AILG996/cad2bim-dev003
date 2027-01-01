"""通用楼层与题号辅助函数（避免各阶段硬编码单题楼层名、图名或标高）。"""

from __future__ import annotations

import re

_CN_DIGITS = ("零", "一", "二", "三", "四", "五", "六", "七", "八", "九")


def case_id_from_key(case_key: str) -> str:
    """从 `pack_id:case_id` 唯一键提取题号。"""
    text = str(case_key or "").strip()
    if ":" in text:
        _, cid = text.rsplit(":", 1)
        if cid.strip():
            return cid.strip()
    return text


def int_to_cn_floor(number: int) -> str:
    """将正整数楼层号转为中文数字（1 -> 一，12 -> 十二，23 -> 二十三）。"""
    n = int(number)
    if n <= 0:
        raise ValueError(f"楼层号必须为正整数: {number}")
    if n < 10:
        return _CN_DIGITS[n]
    if n == 10:
        return "十"
    if n < 20:
        return "十" + _CN_DIGITS[n % 10]
    tens, ones = divmod(n, 10)
    return _CN_DIGITS[tens] + "十" + (_CN_DIGITS[ones] if ones else "")


def storey_cn_name(storey_id: str) -> str:
    """将标准楼层编号转为中文图名常用前缀（如 F2 -> 二层、B1 -> 地下一层）。"""
    sid = str(storey_id or "").strip().upper()
    if sid.startswith("F") and sid[1:].isdigit():
        return f"{int_to_cn_floor(int(sid[1:]))}层"
    if sid.startswith("B") and sid[1:].isdigit():
        return f"地下{int_to_cn_floor(int(sid[1:]))}层"
    if sid == "ATTIC":
        return "闷顶层"
    if sid == "RF":
        return "屋面层"
    if sid == "BASE":
        return "基础层"
    return sid


def ordered_arch_storeys(floors: list[dict]) -> list[str]:
    """按建筑完成面标高升序返回具备有效标高的楼层编号。"""
    valid = [row for row in floors if row.get("arch_finish_z_mm") is not None]
    valid.sort(key=lambda row: (float(row["arch_finish_z_mm"]), str(row["storey_id"])))
    return [str(row["storey_id"]) for row in valid]


def plan_storeys(view: dict, floors: list[dict]) -> list[str]:
    """用明确的楼层范围补足共图标题。柱图区段为半开区间，沿用 P05 的判定。"""
    ids = list(view.get("storey_ids") or [])
    if view.get("exclusion") or view.get("kind") not in ("结构平面", "建筑平面"):
        return ids
    title = re.sub(r"\s+", "", view.get("title") or "").upper()
    if "标高" in title or re.search(r"\d\.\d", title):
        return ids
    numbers = {int(s[1:]): s for s in ordered_arch_storeys(floors) if re.fullmatch(r"F[1-9]\d?", s)}
    tokens = {int_to_cn_floor(n): n for n in numbers}
    tokens.update({str(n): n for n in numbers})
    # 必须有层号单位或明确的 F 前缀，不能把图号、楼号或标高误当作区间。
    num = r"[一二三四五六七八九十\d]+"
    pattern = rf"(?<![地下\d])F?({num})(?:层|F)?([~～至到—–\-、,，])F?({num})(?=层|F|[~～至到—–\-、,，]|[)）])"
    for match in re.finditer(rf"(?=({pattern}))", title):
        span, start, sep, end = match.groups()
        if "地下" in title or ("层" not in title and "F" not in span):
            continue
        lo, hi = tokens.get(start), tokens.get(end)
        if lo is None or hi is None or lo > hi:
            continue
        targets = (lo, hi) if sep in "、,，" else range(lo, hi + 1)
        ids.extend(numbers[n] for n in targets if n in numbers)
    return list(dict.fromkeys(ids))


def registered_pairs(frames: dict) -> dict[str, dict]:
    """每层只取已通过平面配准的图对，优先使用 P07 选定项。"""
    selected = {r["storey_id"]: r.get("selected") for r in frames.get("floors", [])}
    result = {}
    for pair in frames.get("pairs", []):
        sid = pair["storey_id"]
        if pair.get("xy_status") == "通过" and (sid not in result or pair.get("pair_id") == selected.get(sid)):
            result[sid] = pair
    return result


def build_storey_bounds(
    floors_by_id: dict[str, dict],
    storey_ids: list[str],
) -> dict[str, tuple[float, float]]:
    """根据 `elevations.json` 实际标高为各围护楼层计算 `[z_bottom, z_top)` 区间。"""
    ordered_all = ordered_arch_storeys(list(floors_by_id.values()))
    pos = {sid: idx for idx, sid in enumerate(ordered_all)}
    bounds: dict[str, tuple[float, float]] = {}
    for sid in storey_ids:
        row = floors_by_id.get(sid)
        if not row or row.get("arch_finish_z_mm") is None:
            raise ValueError(f"缺少楼层建筑完成面标高: {sid}")
        z0 = float(row["arch_finish_z_mm"])
        idx = pos[sid]
        if idx + 1 < len(ordered_all):
            z1 = float(floors_by_id[ordered_all[idx + 1]]["arch_finish_z_mm"])
        elif idx > 0:
            prev_z = float(floors_by_id[ordered_all[idx - 1]]["arch_finish_z_mm"])
            z1 = z0 + (z0 - prev_z)
        else:
            raise ValueError(f"楼层 {sid} 缺少上层标高，无法推导层高")
        if z1 <= z0:
            raise ValueError(f"楼层 {sid} 区间无效: [{z0}, {z1}]")
        bounds[sid] = (z0, z1)
    return bounds


def build_wall_head_notes(
    storey_ids: list[str],
    storey_bounds: dict[str, tuple[float, float]],
    floors_by_id: dict[str, dict],
) -> list[dict]:
    """动态生成各围护层墙顶与上层结构板顶的高差说明（零写死标高）。"""
    ordered_all = ordered_arch_storeys(list(floors_by_id.values()))
    pos = {sid: idx for idx, sid in enumerate(ordered_all)}
    notes: list[dict] = []
    for sid in storey_ids:
        z0, z1 = storey_bounds[sid]
        idx = pos.get(sid)
        nxt_sid = ordered_all[idx + 1] if (idx is not None and idx + 1 < len(ordered_all)) else None
        upper_top = floors_by_id.get(nxt_sid, {}).get("struct_top_z_mm") if nxt_sid else None
        if upper_top is None:
            note = f"墙顶 {z1:g} mm，上层 {nxt_sid or '未定义'} 缺结构板顶记录"
        else:
            gap = round(z1 - float(upper_top), 3)
            if abs(gap) < 1e-6:
                note = f"墙顶 {z1:g} mm 与上层 {nxt_sid} 结构板顶 {float(upper_top):g} mm 齐平"
            else:
                note = (
                    f"墙顶 {z1:g} mm 与上层 {nxt_sid} 结构板顶 {float(upper_top):g} mm "
                    f"相差 {gap:g} mm（建筑面层高差），沿用层高口径"
                )
        notes.append(
            dict(
                storey_id=sid,
                wall_z_mm=[z0, z1],
                upper_storey_id=nxt_sid,
                upper_struct_top_mm=(float(upper_top) if upper_top is not None else None),
                note=note,
            )
        )
    return notes


def build_storey_groups(
    all_components: list[dict],
    floors_by_id: dict[str, dict],
    rf_storey_id: str = "RF",
) -> list[dict]:
    """从实际楼层标高表与构件集合汇总有序楼层清单，不硬编码标高。"""
    ids = []
    seen = set()
    for comp in all_components:
        sid = comp.get("storey_id")
        if sid and sid not in seen:
            seen.add(sid)
            ids.append(str(sid))
    for sid in floors_by_id:
        if sid not in seen:
            seen.add(sid)
            ids.append(str(sid))

    def _storey_z(sid: str) -> float:
        row = floors_by_id.get(sid) or {}
        if row.get("arch_finish_z_mm") is not None:
            return float(row["arch_finish_z_mm"])
        if row.get("struct_top_z_mm") is not None:
            return float(row["struct_top_z_mm"])
        if sid == rf_storey_id:
            non_rf_zs = [
                float(r[k])
                for s, r in floors_by_id.items()
                if s != rf_storey_id
                for k in ("arch_finish_z_mm", "struct_top_z_mm")
                if r.get(k) is not None
            ]
            if non_rf_zs:
                return max(non_rf_zs)
        comp_z0s = [
            float(c["z0_mm"])
            for c in all_components
            if c.get("storey_id") == sid and c.get("z0_mm") is not None
        ]
        comp_z1s = [
            float(c["z1_mm"])
            for c in all_components
            if c.get("storey_id") == sid and c.get("z1_mm") is not None
        ]
        # 地下/基础层（如 BASE）以顶面标高为基准，避免取到基础底标高
        if comp_z1s and max(comp_z1s) <= 0.0:
            return max(comp_z1s)
        if comp_z0s:
            return min(comp_z0s)
        if comp_z1s:
            return max(comp_z1s)
        return 0.0

    # 基础层优先按构件顶标高或已有记录排在最前；同标高时 RF 排在非 RF 之后
    rows = []
    for sid in ids:
        z_mm = _storey_z(sid)
        fl = floors_by_id.get(sid) or {}
        comp_ids = [c["component_id"] for c in all_components if c.get("storey_id") == sid]
        is_rf = sid == rf_storey_id
        has_struct_top = fl.get("struct_top_z_mm") is not None
        ready_3d = (not is_rf) and has_struct_top if sid in floors_by_id else (not is_rf)
        # 无建筑标高的独立基础层（如 BASE）沿用非待核态
        if sid not in floors_by_id and z_mm < 0:
            ready_3d = True
        rows.append((z_mm, 1 if is_rf else 0, sid, dict(storey_id=sid, z_mm=z_mm, ready_3d=ready_3d, component_ids=comp_ids)))

    rows.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in rows]
