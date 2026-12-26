# -*- coding: utf-8 -*-
"""通用结构梁板适配器：多句式默认板厚解析、结构视图分类与多图层角色映射。

兼容 001 标准图层、002（砼梁/砼柱/HOLE）、003（BEAM/BEAM_CON/BEAM_HOR_TEXT_JZ）、
004（Pkpm_S_*）及 005（S_BEAM*/S_BEAMDIMMASS*），零题号与坐标硬编码。
"""

from __future__ import annotations

import re

_DEFAULT_SLAB_PATTERNS = (
    re.compile(r"未注明板厚均为\s*(?:h\s*=\s*)?(\d{2,3})\s*(?:mm)?", re.I),
    re.compile(r"未特殊注明的结构(?:板)?均为\s*(?:h\s*=\s*)?(\d{2,3})\s*(?:mm)?厚?", re.I),
    re.compile(r"现浇板厚除标注外均为\s*(?:h\s*=\s*)?(\d{2,3})\s*(?:mm)?", re.I),
)

_BEAM_LAYER_RE = re.compile(
    r"^(?:BEAM|BEAM_CON|BEAM-DASH|砼梁|砼梁虚线|Pkpm_S_Beam|Pkpm_S_BeamDash|S_BEAM|S_BEAMDASH)$",
    re.I,
)
_COL_LAYER_RE = re.compile(
    r"^(?:COLU|砼柱|Pkpm_S_Cl)$",
    re.I,
)
_HOLE_LAYER_RE = re.compile(
    r"^(?:S-HOLE|HOLE|板洞边线|Pkpm_S_Hole)$",
    re.I,
)
_MASS_TEXT_LAYER_RE = re.compile(
    r"^(?:BEAM_HOR_TEXT_JZ|BEAM_VER_TEXT_JZ|Pkpm_S_BeamDimMass.*|S_BEAMDIMMASS.*)$",
    re.I,
)


def parse_default_slab_thickness_mm(rows: list[dict]) -> tuple[int, dict] | None:
    """解析多句式默认板厚说明；无说明返回 None，数值冲突抛 ValueError。"""
    hits: list[tuple[int, dict]] = []
    for row in rows:
        if row.get("type") not in ("TEXT", "MTEXT", "ATTRIB"):
            continue
        text = str(row.get("text") or "").strip()
        if not text:
            continue
        # 跳过“管道井...未注明的板厚100mm”等局部管井封板条款
        if "管道井" in text or "管井" in text or "垫层" in text:
            continue
        for pat in _DEFAULT_SLAB_PATTERNS:
            m = pat.search(text)
            if m:
                mm = int(m.group(1))
                if 50 <= mm <= 500:
                    hits.append((mm, row))
                break
    if not hits:
        return None
    unique = sorted({mm for mm, _ in hits})
    if len(unique) > 1:
        raise ValueError(f"默认板厚说明存在冲突: {unique}")
    return hits[0]


def discover_framing_views(
    struct_views: list[dict],
    sid: str,
) -> tuple[dict | None, dict | None]:
    """按语义为指定楼层匹配 `(slab_view, beam_view)`（跳过 excluded 视图）。"""
    cands = [
        v
        for v in struct_views
        if not v.get("exclusion")
        and sid in (v.get("storey_ids") or [])
        and v.get("kind") == "结构平面"
    ]
    if not cands:
        return None, None

    def _is_beam_view(v: dict) -> bool:
        t = str(v.get("title") or "")
        return ("梁配筋" in t) or ("梁结构平面" in t) or ("梁布置" in t) or ("梁平面" in t)

    def _is_slab_view(v: dict) -> bool:
        t = str(v.get("title") or "")
        if _is_beam_view(v) and "板" not in t:
            return False
        return (
            ("板配筋" in t)
            or ("楼板" in t)
            or ("屋面板" in t)
            or ("空心板" in t)
            or ("结构平面" in t)
        )

    def _slab_prio(v: dict) -> tuple[int, int, str]:
        t = str(v.get("title") or "")
        if "结构平面及板配筋" in t or "楼板结构平面" in t or "屋面板结构平面" in t:
            p = 0
        elif "结构平面" in t and "板" not in t and "梁" not in t:
            p = 1
        elif "空心板结构" in t:
            p = 2
        elif "板配筋" in t:
            p = 3
        else:
            p = 4
        # 优先当前层专属图，其次共图（storey_ids 较少者）
        return (p, len(v.get("storey_ids") or []), str(v.get("sheet_number") or ""))

    def _beam_prio(v: dict) -> tuple[int, int, str]:
        t = str(v.get("title") or "")
        if "梁配筋" in t:
            p = 0
        elif "梁结构平面" in t:
            p = 1
        else:
            p = 2
        return (p, len(v.get("storey_ids") or []), str(v.get("sheet_number") or ""))

    slab_cands = sorted([v for v in cands if _is_slab_view(v)], key=_slab_prio)
    beam_cands = sorted([v for v in cands if _is_beam_view(v)], key=_beam_prio)
    slab_view = slab_cands[0] if slab_cands else None
    beam_view = beam_cands[0] if beam_cands else None
    return slab_view, beam_view


def normalize_framing_roles(rows: list[dict], columns: list[dict]) -> list[dict]:
    """将多源图纸图层映射为标准 `role`（BEAM/COLU/S-HOLE）与集中标注 `label_role`。"""
    out: list[dict] = []
    for r in rows:
        layer = str(r.get("layer") or "")
        current_role = r.get("role", layer)
        updates: dict = {}
        if _MASS_TEXT_LAYER_RE.match(layer):
            updates["label_role"] = "BEAM_DIM_MASS"
        if _BEAM_LAYER_RE.match(layer):
            updates["role"] = "BEAM"
        elif _COL_LAYER_RE.match(layer):
            updates["role"] = "COLU"
        elif _HOLE_LAYER_RE.match(layer):
            updates["role"] = "S-HOLE"
        elif "role" not in r:
            updates["role"] = current_role
        out.append(dict(r, **updates) if updates else r)
    return out
