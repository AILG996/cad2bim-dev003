# -*- coding: utf-8 -*-
"""输入校验、单位兼容检查、排除词提取与双轨楼层标高解析。"""

from __future__ import annotations

import json
import re
from pathlib import Path

from cad2bim.defaults import REQUIRED_INPUT_FILES, SPEC_UNIT_TO_MM_MAP
from cad2bim.exceptions import MissingInputError, UnitConflictError

_CN_STOREY_MAP = {
    "首": 1, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def check_required_inputs(case_dir: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for key, rel in REQUIRED_INPUT_FILES.items():
        p = case_dir / rel
        if not p.exists() or p.stat().st_size == 0:
            raise MissingInputError(f"缺少必需输入文件或文件为空：{p}")
        paths[key] = p
    return paths


def check_dxf_unit_compat(doc, spec_unit: str, label: str) -> dict:
    insunits = doc.header.get("$INSUNITS", 0)
    expected_factor = SPEC_UNIT_TO_MM_MAP[spec_unit]
    if insunits == 0:
        return {
            "file": label,
            "insunits": 0,
            "spec_unit": spec_unit,
            "factor_to_mm": expected_factor,
            "status": "warning_insunits_zero",
            "message": "DXF 文件头 $INSUNITS=0（未指定），按题规声明采用毫米，由轴距自检复核。",
        }
    ins_map = {1: 25.4, 2: 304.8, 4: 1.0, 5: 10.0, 6: 1000.0}
    actual_factor = ins_map.get(insunits)
    if actual_factor is not None and abs(actual_factor - expected_factor) > 1e-6:
        raise UnitConflictError(f"{label} 文件头 $INSUNITS={insunits} 与题规单位 {spec_unit} 冲突！")
    return {
        "file": label,
        "insunits": int(insunits),
        "spec_unit": spec_unit,
        "factor_to_mm": expected_factor,
        "status": "confirmed",
        "message": "文件头与题规单位一致。",
    }


def extract_sheet_exclusion_keywords(exclusions: list[str]) -> list[str]:
    """从题面 exclusions 提取用于整幅图框过滤的关键词（跳过钢筋/家具等通用构件排除词）。"""
    generic_parts = {"钢筋", "家具", "设备", "图签文字", "装饰线脚", "标注", "文字"}
    kws: list[str] = []
    seen: set[str] = set()
    for raw in exclusions or []:
        term = str(raw).strip()
        if not term or term in generic_parts:
            continue
        if term.startswith("独立") or term.endswith(("工艺详图", "池", "构筑物")):
            kw = term.removeprefix("独立").strip()
            if kw and kw not in seen:
                seen.add(kw)
                kws.append(kw)
    return kws


def parse_storeys_from_decision_text(text: str) -> list[str]:
    """从题面条款对象描述中通用解析楼层编号（如 '一至四层'、'五层'、'负一层'）。"""
    if not text:
        return []
    m_rng = re.search(r"([首一二三四五六七八九十\d]+)\s*[至~～\-—到]\s*([一二三四五六七八九十\d]+)\s*层", text)
    if m_rng:
        a_tok, b_tok = m_rng.group(1), m_rng.group(2)
        n1 = _CN_STOREY_MAP.get(a_tok, int(a_tok) if a_tok.isdigit() else None)
        n2 = _CN_STOREY_MAP.get(b_tok, int(b_tok) if b_tok.isdigit() else None)
        if n1 is not None and n2 is not None and 1 <= n1 <= n2 <= 20:
            return [f"F{k}" for k in range(n1, n2 + 1)]
    m_b = re.search(r"(?:负|地下)\s*([一二三\d]+)\s*层", text)
    if m_b:
        tok = m_b.group(1)
        nb = _CN_STOREY_MAP.get(tok, int(tok) if tok.isdigit() else None)
        if nb is not None:
            return [f"B{nb}"]
    m_s = re.search(r"([首一二三四五六七八九十\d]+)\s*层", text)
    if m_s:
        tok = m_s.group(1)
        ns = _CN_STOREY_MAP.get(tok, int(tok) if tok.isdigit() else None)
        if ns is not None:
            return [f"F{ns}"]
    return []


def resolve_storey_elevations(
    views: list[dict],
    elevations: list[dict],
    dual_levels: dict[str, dict] | None = None,
    *,
    struct_fill_to_arch: bool = False,
) -> tuple[list[dict], dict[str, dict]]:
    """
    根据完整完成面标高表与 Codex 双轨标高建立 `arch_finish_z_mm` / `struct_top_z_mm` 双轨映射。
    - 缺值层显式标记 `struct_level_fallback=True` / `arch_level_fallback=True`，严禁静默混用；
    - 当结构总说明显式声明“结构标高与建筑不符”（轻质填料填至建筑标高）且 Codex 给出低于完成面的结构标高时，
      仍保留 `raw_struct_top_z_mm` 供审计，并将有效 `struct_top_z_mm` 抬平至 `arch_finish_z_mm`。
    """
    dual = dual_levels or {}
    finish_elevs = [e for e in elevations if e.get("kind", "arch_finish") == "arch_finish"]
    finish_elevs.sort(key=lambda e: e["elevation_mm"])
    elev_by_id = {e["storey_id"]: e for e in finish_elevs}

    storeys = [
        {"storey_id": e["storey_id"], "storey_name": e["storey_name"], "elevation_mm": e["elevation_mm"]}
        for e in finish_elevs
    ]

    def _resolve_one(sid: str, fallback_arch_z: float) -> tuple[float, float, float | None, bool, bool, bool, str]:
        d_row = dual.get(sid) or {}
        d_arch = d_row.get("arch_finish_z_mm")
        d_struct = d_row.get("struct_top_z_mm")
        raw_struct_z = float(d_struct) if d_struct is not None else None
        if d_arch is not None:
            arch_z = float(d_arch)
            arch_fb = False
        else:
            arch_z = float(fallback_arch_z)
            arch_fb = sid in dual
        fill_applied = False
        if raw_struct_z is not None:
            if struct_fill_to_arch and raw_struct_z < arch_z:
                struct_z = arch_z
                fill_applied = True
            else:
                struct_z = raw_struct_z
            struct_fb = False
        else:
            struct_z = arch_z
            struct_fb = True
        status = str(d_row.get("status") or ("缺双轨记录" if not dual else "缺值回退"))
        return arch_z, struct_z, raw_struct_z, arch_fb, struct_fb, fill_applied, status

    storey_elev_map: dict[str, dict] = {}
    for i, e in enumerate(finish_elevs):
        sid = e["storey_id"]
        zb_arch, zb_struct, raw_zb_struct, arch_fb, struct_fb, fill_applied, d_status = _resolve_one(
            sid, float(e["elevation_mm"])
        )
        if i + 1 < len(finish_elevs):
            nxt = finish_elevs[i + 1]
            zt_arch, zt_struct, _, _, nxt_struct_fb, _, _ = _resolve_one(
                nxt["storey_id"], float(nxt["elevation_mm"])
            )
            storey_elev_map[sid] = {
                "storey_name": e["storey_name"],
                "z_bottom_mm": zb_arch,
                "z_top_mm": zt_arch,
                "arch_finish_z_mm": zb_arch,
                "struct_top_z_mm": zb_struct,
                "raw_struct_top_z_mm": raw_zb_struct,
                "struct_fill_to_arch_applied": fill_applied,
                "struct_next_top_z_mm": zt_struct,
                "arch_level_fallback": arch_fb,
                "struct_level_fallback": struct_fb,
                "struct_next_level_fallback": nxt_struct_fb,
                "level_drop_mm": round(zb_arch - zb_struct, 2),
                "dual_level_status": d_status,
                "add_top_cap_slab": (i + 1 == len(finish_elevs) - 1),
                "cap_storey_id": nxt["storey_id"],
                "cap_storey_name": nxt["storey_name"],
                "cap_struct_top_z_mm": zt_struct,
                "cap_struct_level_fallback": nxt_struct_fb,
            }
        else:
            storey_elev_map[sid] = {
                "storey_name": e["storey_name"],
                "z_bottom_mm": zb_arch,
                "z_top_mm": zb_arch + 1500.0,
                "arch_finish_z_mm": zb_arch,
                "struct_top_z_mm": zb_struct,
                "raw_struct_top_z_mm": raw_zb_struct,
                "struct_fill_to_arch_applied": fill_applied,
                "struct_next_top_z_mm": zb_struct + 1500.0,
                "arch_level_fallback": arch_fb,
                "struct_level_fallback": struct_fb,
                "struct_next_level_fallback": True,
                "level_drop_mm": round(zb_arch - zb_struct, 2),
                "dual_level_status": d_status,
                "add_top_cap_slab": False,
            }

    for v in views:
        vid = v["view_id"]
        if vid not in elev_by_id and v.get("is_roof") and finish_elevs:
            top_e = finish_elevs[-1]
            top_map = storey_elev_map.get(top_e["storey_id"], {})
            zb_arch = float(top_map.get("arch_finish_z_mm", top_e["elevation_mm"]))
            zb_struct = float(top_map.get("struct_top_z_mm", zb_arch))
            storey_elev_map[vid] = {
                "storey_name": top_e["storey_name"],
                "z_bottom_mm": zb_arch,
                "z_top_mm": zb_arch + 1500.0,
                "arch_finish_z_mm": zb_arch,
                "struct_top_z_mm": zb_struct,
                "raw_struct_top_z_mm": top_map.get("raw_struct_top_z_mm"),
                "struct_fill_to_arch_applied": bool(top_map.get("struct_fill_to_arch_applied", False)),
                "struct_next_top_z_mm": zb_struct + 1500.0,
                "arch_level_fallback": bool(top_map.get("arch_level_fallback", False)),
                "struct_level_fallback": bool(top_map.get("struct_level_fallback", True)),
                "struct_next_level_fallback": True,
                "level_drop_mm": round(zb_arch - zb_struct, 2),
                "dual_level_status": str(top_map.get("dual_level_status", "缺值回退")),
                "add_top_cap_slab": False,
            }
    return storeys, storey_elev_map


def backfill_struct_elevs_from_plans(
    storey_elev_map: dict[str, dict],
    struct_plan_elevs_mm: dict[str, float],
    *,
    struct_fill_to_arch: bool = False,
) -> list[str]:
    """仅对缺值层且梁/板图标题给出一致显式标高时补齐 `struct_top_z_mm`，不覆盖已有实测值。"""
    if not storey_elev_map or not struct_plan_elevs_mm:
        return []
    updated: list[str] = []
    for sid, z_val in struct_plan_elevs_mm.items():
        em = storey_elev_map.get(sid)
        if not em or not em.get("struct_level_fallback"):
            continue
        raw_z = float(z_val)
        arch_z = float(em.get("arch_finish_z_mm", em.get("z_bottom_mm", 0.0)))
        fill_applied = False
        if struct_fill_to_arch and raw_z < arch_z:
            eff_z = arch_z
            fill_applied = True
        else:
            eff_z = raw_z
        em["raw_struct_top_z_mm"] = raw_z
        em["struct_top_z_mm"] = eff_z
        em["struct_fill_to_arch_applied"] = fill_applied
        em["struct_level_fallback"] = False
        em["struct_level_source"] = "struct_plan_title"
        em["level_drop_mm"] = round(arch_z - eff_z, 2)
        em["dual_level_status"] = "结构图标题补齐"
        updated.append(sid)

    if updated:
        updated_set = set(updated)
        ordered = sorted(
            [s for s in storey_elev_map if s != "RF"],
            key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]),
        )
        for i in range(len(ordered) - 1):
            cur_sid, nxt_sid = ordered[i], ordered[i + 1]
            if nxt_sid in updated_set:
                nxt_em = storey_elev_map[nxt_sid]
                cur_em = storey_elev_map[cur_sid]
                cur_em["struct_next_top_z_mm"] = float(nxt_em["struct_top_z_mm"])
                cur_em["struct_next_level_fallback"] = False
                if cur_em.get("cap_storey_id") == nxt_sid:
                    cur_em["cap_struct_top_z_mm"] = float(nxt_em["struct_top_z_mm"])
                    cur_em["cap_struct_level_fallback"] = False
    return updated
