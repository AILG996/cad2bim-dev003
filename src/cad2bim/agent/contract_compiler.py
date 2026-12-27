# -*- coding: utf-8 -*-
"""
Building Contract Compiler & Deterministic Post-Build Verifier for `cad2bim.agent`.

Architectural grounding:
- `alvin528/CAD2BIM`: Explicit evidence vs. assumption contract (`building_contract.json`),
  zero silent guessing.
- `Ishigaki-IDS` / `Text2BIM-Self-Verification`: Compile `instruction.md` and drawing general
  notes into machine-checkable invariants prior to geometry synthesis, then deterministically
  verify built elements against those invariants.

Compliance:
- 100% offline-first (`mode="offline_deterministic"` makes ZERO network calls).
- Zero case-ID hardcoding and zero single-case coordinate/elevation constants.
- Optional `mode="openai_compatible"` table assist uses `client.complete_json(..., role="table")`
  strictly for enum/numeric field extraction with verbatim quote checks and zero coordinate injection.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import re
from typing import Any

from cad2bim.agent.disambiguator import _find_forbidden_code_snippet, _find_forbidden_geometry_key
from cad2bim.views.dxf_utils import decode_dxf_escapes, get_text_content

CONTRACT_SCHEMA_VERSION = 1

VALID_FOUNDATION_KINDS: frozenset[str] = frozenset({
    "raft",
    "pile_cap",
    "pad_footing",
    "strip_footing",
    "mixed",
    "unknown",
})

VALID_CONTRACT_MODES: frozenset[str] = frozenset({
    "offline_deterministic",
    "openai_compatible",
})

VALID_CLAUSE_KINDS: frozenset[str] = frozenset({
    "explicit_assign",
    "lower_bound",
    "upper_bound",
    "condition",
    "example",
    "reference",
    "replace",
    "retain",
    "void",
})

_CLAUSE_VOID_RE = re.compile(r"(?:作废|取消原图|废止|已废|停止使用)")
_CLAUSE_CONDITION_RE = re.compile(
    r"(?:(?<![应适当])当[^。；;\n]{1,35}时|若|如果|以上时|以下时|(?<!不)(?<!不应)大于|(?<!不)(?<!不应)超过|回填|降板|局部[^。；;\n]{0,12}(?:\d|降板))"
)
_CLAUSE_REPLACE_RE = re.compile(r"(?:替代|替换|改按|变更为)")
_CLAUSE_RETAIN_RE = re.compile(r"(?:保留原图|按原图处理|维持不变|保持不变|仍按原图)")
_CLAUSE_EXAMPLE_RE = re.compile(r"(?:例如|如[:：]|示意|举例)")
_CLAUSE_REFERENCE_RE = re.compile(
    r"(?:参见|详见|详[^。；;\n]{0,16}(?:图|大样|节点|表|层|同位置|处|说明))"
)
_CLAUSE_LOWER_BOUND_RE = re.compile(r"(?:不应低于|不小于|至少|≥|>=)")
_CLAUSE_UPPER_BOUND_RE = re.compile(r"(?:不应大于|不大于|不超过|最多|≤|<=)")
_GLOBAL_CONSTANT_REJECTED_CLAUSE_KINDS: frozenset[str] = frozenset({
    "condition",
    "example",
    "reference",
    "replace",
    "retain",
    "void",
})
_LOWER_BOUND_ALLOWED_FIELDS: frozenset[str] = frozenset({
    "parapet_height_mm",
    "railing_height_mm",
})
_COMMA_SCOPE_SPLIT_RE = re.compile(
    r"[，,]+\s*(?=[^，,。；;\r\n]{0,20}(?:替代|替换|改按|变更为|保留原图|按原图处理|维持不变|保持不变|仍按原图|保留|除外|不适用))"
)


def classify_clause_kind(text: str) -> str:
    """
    Classify a drawing/spec clause into one of:
    `explicit_assign | lower_bound | upper_bound | condition | example | reference | replace | retain | void`.
    """
    cleaned = _strip_book_titles(decode_dxf_escapes(str(text or ""))).strip()
    if not cleaned:
        return "explicit_assign"
    if _CLAUSE_VOID_RE.search(cleaned):
        return "void"
    if _CLAUSE_CONDITION_RE.search(cleaned):
        return "condition"
    if _CLAUSE_REPLACE_RE.search(cleaned):
        return "replace"
    if _CLAUSE_RETAIN_RE.search(cleaned):
        return "retain"
    if _CLAUSE_EXAMPLE_RE.search(cleaned):
        return "example"
    if _CLAUSE_REFERENCE_RE.search(cleaned):
        return "reference"
    if _CLAUSE_LOWER_BOUND_RE.search(cleaned):
        return "lower_bound"
    if _CLAUSE_UPPER_BOUND_RE.search(cleaned):
        return "upper_bound"
    return "explicit_assign"

# ---------------------------------------------------------------------------
# Generalized Chinese CAD / Structural Spec Regexes (zero case-specific logic)
# ---------------------------------------------------------------------------

_BOOK_TITLE_RE = re.compile(r"《[^》]{0,80}》")
_NEGATED_RAFT_RE = re.compile(
    r"(?:不采用|未采用|非|无|取消|不含|不用|排除)\s*(?:任何|现浇)?(?:筏板|筏基|筏形基础|满堂基础)",
)
_INCIDENTAL_LIST_CONTEXT_RE = re.compile(
    r"(?:图集|规范|规程|手册|参考|详见[^。；;\n]{0,20}图集|目录|示例|通用说明|"
    r"适用(?:于|范围)|保护层|抗渗|混凝土等级|钢筋|锚固|搭接|垫层|后浇带|"
    r"独立基础[、,/和与及]\s*条形基础|独立基础[、,/和与及]\s*筏板|"
    r"承台[、,/和与及]\s*筏板|筏板[、,/和与及]\s*承台|"
    r"独基[、,/和与及]\s*筏板|筏板[、,/和与及]\s*独基|"
    r"条基[、,/和与及]\s*筏板|桩基[、,/和与及]\s*筏板)",
)

_STRONG_RAFT_RE = re.compile(
    r"(?:"
    r"本工程[^，,。；;\n]{0,16}?采用\s*(?:平板式|梁板式)?\s*(?:筏板|筏[形型]|满堂)基础"
    r"|基础(?:形式|类型|方案)(?:为|采用)[:：]?\s*(?:平板式|梁板式)?\s*(?:筏板|筏[形型]|满堂)基础"
    r"|(?:平板式|梁板式)筏[基形型]基础"
    r"|(?:筏板|筏[形型])基础(?:平面|布置|配筋|详图|图)"
    r"|满堂(?:筏板)?基础"
    r"|(?:筏板|筏基)(?:板厚|厚(?:度)?)\s*(?:均为|为|取|[=＝:：])?\s*(\d{3,4})\s*(?:mm|MM)?"
    r"|(?:筏板|筏基)\s*[hH]\s*[=＝]\s*(\d{3,4})\s*(?:mm|MM)?"
    r"|(?:筏板|筏基)(?:顶面|板面|顶|面|底面|底)标高"
    r")",
    re.IGNORECASE,
)

_RAFT_THICKNESS_RE = re.compile(
    r"(?:筏板|筏基)(?:(?:板厚|厚(?:度)?)\s*(?:均为|为|取|[=＝:：])?|\s*[hH]\s*[=＝])\s*(\d{3,4})\s*(?:mm|MM)?",
    re.IGNORECASE,
)

_PILE_CAP_RE = re.compile(
    r"(?:"
    r"桩(?:基|承台|位平面|顶标高|基承台)"
    r"|钻孔灌注桩|预应力(?:混凝土)?管桩|静压桩|管桩|CFG桩|人工挖孔桩|抗拔桩"
    r"|承台(?:平面|布置|尺寸|配筋|详图|表|顶标高|底标高|厚(?:度)?|[hH]\s*[=＝])"
    r"|本工程(?:基础)?采用\s*(?:桩基|桩承台)"
    r"|(?<![A-Za-z0-9])(?:CT|ZJ|JC)-?\d+[A-Za-z]?(?:\s*[,，\s]\s*[hH]?\s*=?\s*\d{3,4})?(?![A-Za-z0-9])"
    r")",
    re.IGNORECASE,
)

_PAD_FOOTING_RE = re.compile(
    r"(?:"
    r"(?:柱下|阶形|锥形)?独立基础"
    r"|独基(?:平面|布置|顶标高|底标高|厚(?:度)?|表|详图|[hH]\s*[=＝])"
    r"|本工程(?:基础)?采用\s*(?:独立基础|独基)"
    r"|(?<![A-Za-z0-9])DJ-?\d+[A-Za-z]?(?![A-Za-z0-9])"
    r")",
    re.IGNORECASE,
)

_STRIP_FOOTING_RE = re.compile(
    r"(?:"
    r"(?:墙下|混凝土)?条形基础"
    r"|条基(?:平面|布置|顶标高|底标高|厚(?:度)?|表|详图)"
    r"|本工程(?:基础)?采用\s*(?:条形基础|条基)"
    r"|(?<![A-Za-z0-9])TJ-?\d+[A-Za-z]?(?![A-Za-z0-9])"
    r")",
    re.IGNORECASE,
)

_EXPLICIT_PROJECT_ADOPT_RE = re.compile(
    r"本工程[^。；;\n]{0,30}采用[^。；;\n]{0,30}"
    r"(?:(?:平板式|梁板式)?(?:筏板|筏形|满堂)基础|桩基础|桩基|桩承台|预应力(?:混凝土)?管桩|钻孔灌注桩|静压桩|独立基础|独基|条形基础|条基)"
)

_FOUNDATION_TOP_ELEV_RE = re.compile(
    r"(?:基础顶|承台顶|筏板顶|筏板板面|筏板面|基础底板顶|基础底板面|独基顶|条基顶|基底)(?:面)?标高\s*(?:均为|为|取|[=＝:：])?\s*"
    r"(?:%%[pP]|±|\+)?(-?\d+(?:\.\d{1,3})?)\s*(mm|MM|毫米|m|M|米)?",
)

_SLAB_DEFAULT_THK_RE = re.compile(
    r"未注(?:明)?(?:的)?(?:现浇)?(?:钢筋混凝土)?(?:楼|屋)?板厚(?:度)?\s*(?:均为|为|取|[=＝:：])?\s*(\d{2,3})\s*(?:mm|MM)?",
)
_SLAB_ROOF_THK_RE = re.compile(
    r"(?:屋面|屋顶)(?:现浇)?(?:楼)?板厚(?:度)?\s*(?:均为|为|取|[=＝:：])?\s*(\d{2,3})\s*(?:mm|MM)?",
)
_HOLLOW_DEFAULT_THK_RE = re.compile(
    r"未注(?:明)?(?:的)?(?:现浇)?空心(?:楼)?板厚(?:度)?\s*(?:均为|为|取|[=＝:：])?\s*(\d{3})\s*(?:mm|MM)?",
)
_HOLLOW_SHADED_THK_RE = re.compile(
    r"(?:阴影|涂黑|填充|斜线)(?:处|区|范围|部分)?(?:的)?(?:现浇)?(?:空心)?(?:楼)?板厚(?:度)?\s*(?:均为|为|取|[=＝:：])?\s*(\d{3})\s*(?:mm|MM)?",
)

_FINISH_DIFF_MM_RES: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:建筑|完成面)(?:标高|面层|楼面)?(?:较|比)(?:结构)(?:标高|板面|楼面)?(?:高出?|高)\s*(\d{2,3})\s*(?:mm|MM)?"
    ),
    re.compile(
        r"结构(?:标高|板面|楼面)(?:较|比)(?:建筑|完成面)(?:标高|面层|楼面)?(?:低|下降?|降)\s*(\d{2,3})\s*(?:mm|MM)?"
    ),
    re.compile(
        r"(?:建筑面层|楼地面做法)(?:总)?厚(?:度)?\s*(?:均为|为|按|取|[=＝:：])?\s*(\d{2,3})\s*(?:mm|MM)"
    ),
    re.compile(
        r"(?:建筑|结构)(?:标高)?(?:高差|面层差)\s*(?:均为|为|取|[=＝:：])?\s*(\d{2,3})\s*(?:mm|MM)?"
    ),
)
_FINISH_DIFF_M_RE = re.compile(
    r"结构(?:标高|板面)\s*[=＝]\s*建筑(?:标高|完成面)\s*[-－]\s*(0\.\d{2,3})\s*(?:m|M|米)?(?!\s*(?:mm|MM|毫米))"
)

_PARAPET_MM_RE = re.compile(
    r"女儿墙(?:高度?|顶高)?\s*(?:均为|为|取|不小于|不应低于|≥|[=＝:：]|\s*[hH]\s*[=＝])?\s*(\d{3,4}(?:\.\d+)?)\s*(?:mm|MM)\b"
    r"|女儿墙(?:高(?:度)?(?:为|不小于|≥)?|[hH]\s*[=＝])\s*(\d{3,4}(?:\.\d+)?)(?!\s*(?:m|M|米)\b)"
)
_PARAPET_M_RE = re.compile(
    r"女儿墙(?:高度?|顶高)?\s*(?:均为|为|取|不小于|不应低于|≥|[=＝:：]|\s*[hH]\s*[=＝])?\s*(\d\.\d{1,3})\s*(?:m|M|米)?(?!\s*(?:mm|MM|毫米))"
)
_RAILING_MM_RE = re.compile(
    r"(?:临空|阳台|外廊|屋面|楼梯)?(?:栏杆|护栏|扶手)(?:高度?|顶高)?\s*"
    r"(?:均为|为|取|不小于|不应低于|≥|[=＝:：]|\s*[hH]\s*[=＝])?\s*(\d{3,4}(?:\.\d+)?)\s*(?:mm|MM)\b"
    r"|(?:临空|阳台|外廊|屋面|楼梯)?(?:栏杆|护栏|扶手)(?:高(?:度)?(?:为|不小于|≥|不应低于)?|[hH]\s*[=＝])\s*(\d{3,4}(?:\.\d+)?)(?!\s*(?:m|M|米)\b)"
)
_RAILING_M_RE = re.compile(
    r"(?:临空|阳台|外廊|屋面|楼梯)?(?:栏杆|护栏|扶手)(?:高度?|顶高)?\s*"
    r"(?:均为|为|取|不小于|不应低于|≥|[=＝:：]|\s*[hH]\s*[=＝])?\s*(\d\.\d{1,3})\s*(?:m|M|米)?(?!\s*(?:mm|MM|毫米))"
)

_PENTHOUSE_MENTION_RE = re.compile(r"(机房层|出屋面楼梯间|闷顶层?|阁楼层?|屋顶机房)")
_BEAM_MARK_RE = re.compile(r"(?<![A-Za-z0-9])(?:W?KL|L|JZL|KZL|XL|LL|DL)\d+\(\d+[AB]?\)", re.IGNORECASE)
_CODE_TITLE_CHECK_RE = re.compile(r"(?:GB\s*\d{4,5}|JGJ\s*\d{2,4}|图集\s*[0-9A-Za-z\-]+)", re.IGNORECASE)

_ALLOWED_TABLE_ASSIST_FIELDS: frozenset[str] = frozenset({
    "foundation_kind",
    "foundation_top_z_mm",
    "raft_thickness_mm",
    "default_thickness_mm",
    "roof_thickness_mm",
    "arch_struct_finish_diff_mm",
    "parapet_height_mm",
    "railing_height_mm",
    "evidence_quotes",
})


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _snippet(text: str, max_len: int = 120) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    return s if len(s) <= max_len else (s[: max_len - 3] + "...")


def _add_quote(quotes: list[dict[str, Any]], source: str, text: str, kind: str) -> None:
    q = _snippet(text)
    if not q:
        return
    if any(existing["quote"] == q and existing["kind"] == kind for existing in quotes):
        return
    quotes.append({"source": source, "quote": q, "kind": kind})


def _split_note_clauses(raw: str) -> list[str]:
    """Split general notes into independent clauses so book-title/list rejection is clause-scoped."""
    cleaned = decode_dxf_escapes(str(raw or ""))
    out: list[str] = []
    for part in re.split(r"[\r\n]+|[。；;]+", cleaned):
        for sub in _COMMA_SCOPE_SPLIT_RE.split(part):
            s = sub.strip()
            if s:
                out.append(s)
    return out


def _collect_doc_texts(doc, source_label: str, *, max_texts: int = 2500) -> list[dict[str, str]]:
    """Safely extract unique decoded TEXT/MTEXT snippets from a DXF document (bounded & fast)."""
    if doc is None:
        return []
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    try:
        msp = doc.modelspace()
    except Exception:
        return []

    def _visit(entities, depth: int) -> None:
        if len(out) >= max_texts:
            return
        for ent in entities:
            if len(out) >= max_texts:
                return
            try:
                et = ent.dxftype()
            except Exception:
                continue
            if et in ("TEXT", "MTEXT"):
                txt = get_text_content(ent)
                if not txt or len(txt) < 2:
                    continue
                if txt in seen:
                    continue
                # Skip pure numeric tick labels
                if re.fullmatch(r"[\d.\-+,/()（）\s]+", txt):
                    continue
                seen.add(txt)
                out.append({"source": source_label, "text": txt})
            elif et == "INSERT" and depth < 1:
                blk_name = str(ent.dxf.get("name", "") or "")
                # Expand only title/note/sheet blocks shallowly to keep runtime tight
                if any(k in blk_name.upper() for k in ("NOTE", "TEXT", "SM", "说明", "SHEET", "PLAN", "FRAME")):
                    try:
                        _visit(ent.virtual_entities(), depth + 1)
                    except Exception:
                        continue

    _visit(msp, 0)
    return out


def _collect_all_note_records(
    spec: dict[str, Any] | None,
    doc_arch,
    doc_struct,
    struct_info: dict[str, Any] | None,
) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _push(source: str, raw: Any) -> None:
        if isinstance(raw, str):
            for cl in _split_note_clauses(raw):
                key = (source, cl)
                if len(cl) >= 2 and key not in seen:
                    seen.add(key)
                    records.append({"source": source, "text": cl})
        elif isinstance(raw, (list, tuple)):
            for item in raw:
                if isinstance(item, dict):
                    _push(source, item.get("text") or item.get("note") or "")
                else:
                    _push(source, item)

    if isinstance(spec, dict):
        for k in (
            "raw_text",
            "instruction_text",
            "general_notes",
            "drawing_notes",
            "notes",
            "summary",
            "scope_notes",
            "foundation_notes",
            "slab_notes",
            "enclosure_notes",
        ):
            if k in spec and spec[k] is not None:
                _push("instruction", spec[k])

    if isinstance(struct_info, dict):
        for k in ("general_notes", "notes", "slab_spec_texts", "warnings"):
            if k in struct_info and struct_info[k] is not None:
                _push("struct_info", struct_info[k])

    for rec in _collect_doc_texts(doc_arch, "architecture.dxf"):
        for cl in _split_note_clauses(rec["text"]):
            key = ("architecture.dxf", cl)
            if len(cl) >= 2 and key not in seen:
                seen.add(key)
                records.append({"source": "architecture.dxf", "text": cl})

    for rec in _collect_doc_texts(doc_struct, "structure.dxf"):
        for cl in _split_note_clauses(rec["text"]):
            key = ("structure.dxf", cl)
            if len(cl) >= 2 and key not in seen:
                seen.add(key)
                records.append({"source": "structure.dxf", "text": cl})

    return records


# ---------------------------------------------------------------------------
# Sub-compilers
# ---------------------------------------------------------------------------

def _is_roof_or_attic_storey(storey_id: str, name: str = "") -> bool:
    sid = str(storey_id or "").upper().strip()
    if sid in {"RF", "M1", "PH", "ROOF", "ATTIC"} or sid.startswith(("RF", "PH")):
        return True
    return any(k in str(name or "") for k in ("屋面", "屋顶", "机房", "闷顶", "阁楼", "出屋面"))


def _is_underground_storey(storey_id: str, elev_mm: float | None, name: str = "") -> bool:
    sid = str(storey_id or "").upper().strip()
    if sid.startswith("B") and sid[1:].isdigit():
        return True
    if any(k in str(name or "") for k in ("地下", "负")):
        return True
    if elev_mm is not None and elev_mm < -50.0:
        return True
    return False


def _compile_expected_storeys(
    spec: dict[str, Any],
    storeys: list[dict[str, Any]] | None,
    views: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}

    def _upsert(sid_raw: Any, elev_raw: Any, src: str, tier: str, name: str = "") -> None:
        sid = str(sid_raw or "").strip().upper()
        if not sid:
            return
        elev = _safe_float(elev_raw)
        existing = merged.get(sid)
        if existing is None:
            merged[sid] = {
                "storey_id": sid,
                "elevation_mm": round(elev, 2) if elev is not None else None,
                "source_type": src,
                "evidence_tier": tier,
                "is_underground": _is_underground_storey(sid, elev, name),
                "is_roof_or_attic": _is_roof_or_attic_storey(sid, name),
            }
        else:
            if existing["elevation_mm"] is None and elev is not None:
                existing["elevation_mm"] = round(elev, 2)
                existing["source_type"] = src
                existing["evidence_tier"] = tier
                existing["is_underground"] = _is_underground_storey(sid, elev, name)
            if _is_roof_or_attic_storey(sid, name):
                existing["is_roof_or_attic"] = True

    if isinstance(spec, dict):
        for s in spec.get("storeys") or []:
            if isinstance(s, dict):
                _upsert(
                    s.get("storey_id") or s.get("id"),
                    s.get("elevation_mm") if s.get("elevation_mm") is not None else s.get("elev_mm"),
                    "spec",
                    "T1",
                    str(s.get("storey_name") or s.get("name") or ""),
                )
        for key in ("storey_elevs_mm", "elevations_mm", "levels_mm"):
            raw_map = spec.get(key)
            if isinstance(raw_map, dict):
                for sid, elev in raw_map.items():
                    _upsert(sid, elev, "spec", "T1")

    for s in storeys or []:
        if isinstance(s, dict):
            _upsert(
                s.get("storey_id") or s.get("id"),
                s.get("elevation_mm") if s.get("elevation_mm") is not None else s.get("elev_mm"),
                "storeys_arg",
                "T1" if s.get("elevation_mm") is not None else "T2",
                str(s.get("storey_name") or s.get("name") or ""),
            )

    for v in views or []:
        if not isinstance(v, dict):
            continue
        v_elev = v.get("elevation_mm")
        for sid in v.get("storey_ids") or []:
            _upsert(sid, v_elev if len(v.get("storey_ids") or []) == 1 else None, "views", "T2")

    def _sort_key(item: dict[str, Any]) -> tuple[int, float, str]:
        e = item["elevation_mm"]
        if e is not None:
            return (0, float(e), item["storey_id"])
        return (1, 0.0, item["storey_id"])

    return sorted(merged.values(), key=_sort_key)


def _strip_book_titles(text: str) -> str:
    return _BOOK_TITLE_RE.sub("", text)


def _clause_adopts_raft(text: str) -> bool:
    """Return True only if a clause affirmatively adopts a raft foundation (not book title, list, or negation)."""
    no_books = _strip_book_titles(str(text or ""))
    if not no_books or ("筏" not in no_books and "满堂" not in no_books):
        return False
    if _NEGATED_RAFT_RE.search(no_books):
        return False
    explicit_adopt = bool(_EXPLICIT_PROJECT_ADOPT_RE.search(no_books))
    if not explicit_adopt and (
        _INCIDENTAL_LIST_CONTEXT_RE.search(no_books) or _CODE_TITLE_CHECK_RE.search(no_books)
    ):
        return False
    return bool(_STRONG_RAFT_RE.search(no_books))


def _compile_foundation_contract(
    note_records: list[dict[str, str]],
    struct_info: dict[str, Any] | None,
    has_doc_struct: bool,
) -> dict[str, Any]:
    quotes: list[dict[str, Any]] = []
    assumptions: list[str] = []
    raft_hits = 0
    pile_hits = 0
    pad_hits = 0
    strip_hits = 0
    raft_thickness_mm: float | None = None
    foundation_top_z_mm: float | None = None
    ignored_incidental_raft = False

    for rec in note_records:
        src = rec["source"]
        raw = rec["text"]
        if classify_clause_kind(raw) in {"void", "example"}:
            continue
        if not any(k in raw for k in ("筏", "桩", "承台", "独基", "独立基础", "条基", "条形基础", "满堂", "基础", "CT", "DJ", "JC", "TJ", "ZJ")):
            continue

        # Strip book titles 《...》 BEFORE matching any foundation keyword!
        no_books = _strip_book_titles(raw)
        had_raft_in_book = ("筏" in raw) and ("筏" not in no_books)
        if had_raft_in_book:
            ignored_incidental_raft = True

        # Reject negated raft statements outright
        if _NEGATED_RAFT_RE.search(no_books):
            ignored_incidental_raft = True
            continue

        explicit_project_adopt = bool(_EXPLICIT_PROJECT_ADOPT_RE.search(no_books))
        is_incidental_context = (not explicit_project_adopt) and bool(
            _INCIDENTAL_LIST_CONTEXT_RE.search(no_books)
            or _CODE_TITLE_CHECK_RE.search(no_books)
        )

        # 1. Strong raft evidence check
        if "筏" in no_books or "满堂" in no_books:
            if _clause_adopts_raft(raw):
                raft_hits += 1
                _add_quote(quotes, src, raw, "raft")
                if raft_thickness_mm is None:
                    tm = _RAFT_THICKNESS_RE.search(no_books)
                    if tm:
                        th = _safe_float(tm.group(1))
                        if th is not None and 250.0 <= th <= 4000.0:
                            raft_thickness_mm = round(th, 2)
            else:
                ignored_incidental_raft = True

        # 2. Pile / pile cap evidence (skip pure book/code/cover lists)
        if not is_incidental_context and _PILE_CAP_RE.search(no_books):
            pile_hits += 1
            _add_quote(quotes, src, raw, "pile_cap")

        # 3. Pad / isolated footing evidence
        if not is_incidental_context and _PAD_FOOTING_RE.search(no_books):
            pad_hits += 1
            _add_quote(quotes, src, raw, "pad_footing")

        # 4. Strip footing evidence
        if not is_incidental_context and _STRIP_FOOTING_RE.search(no_books):
            strip_hits += 1
            _add_quote(quotes, src, raw, "strip_footing")

        # 5. Foundation top elevation
        if foundation_top_z_mm is None:
            em = _FOUNDATION_TOP_ELEV_RE.search(no_books)
            if em:
                val = _safe_float(em.group(1))
                unit = (em.group(2) or "").lower()
                if val is not None:
                    if unit in {"m", "米"} or (not unit and "." in em.group(1) and abs(val) < 100.0):
                        val *= 1000.0
                    if -40000.0 <= val <= 5000.0:
                        foundation_top_z_mm = round(val, 2)
                        _add_quote(quotes, src, raw, "foundation_top_z_mm")

    # Supplement from struct_info only when verified / non-contradictory
    si_is_raft = False
    if isinstance(struct_info, dict):
        if foundation_top_z_mm is None:
            si_top = _safe_float(struct_info.get("foundation_top_z_mm"))
            if si_top is not None:
                foundation_top_z_mm = round(si_top, 2)
                _add_quote(quotes, "struct_info", f"foundation_top_z_mm={foundation_top_z_mm}", "foundation_top_z_mm")
        si_is_raft = bool(struct_info.get("is_raft_foundation"))
        si_raft_thk = _safe_float(struct_info.get("raft_thickness_mm"))
    else:
        si_raft_thk = None

    active_kinds: list[str] = []
    if raft_hits > 0:
        active_kinds.append("raft")
    if pile_hits > 0:
        active_kinds.append("pile_cap")
    if pad_hits > 0:
        active_kinds.append("pad_footing")
    if strip_hits > 0:
        active_kinds.append("strip_footing")

    evidence_tier = "T1"
    if len(active_kinds) >= 2:
        # Mixed only if raft co-exists with another, or multiple distinct types explicitly evidenced
        foundation_kind = "mixed"
        if "raft" in active_kinds and raft_thickness_mm is None and si_raft_thk is not None:
            raft_thickness_mm = round(si_raft_thk, 2)
    elif len(active_kinds) == 1:
        foundation_kind = active_kinds[0]
        if foundation_kind == "raft" and raft_thickness_mm is None and si_raft_thk is not None:
            raft_thickness_mm = round(si_raft_thk, 2)
        if foundation_kind != "raft" and si_is_raft:
            assumptions.append(
                f"ignored_struct_info_is_raft_flag_due_to_{foundation_kind}_evidence"
            )
    elif si_is_raft and not ignored_incidental_raft:
        foundation_kind = "raft"
        evidence_tier = "T2" if not has_doc_struct else "T2"
        if raft_thickness_mm is None and si_raft_thk is not None and 250.0 <= si_raft_thk <= 4000.0:
            raft_thickness_mm = round(si_raft_thk, 2)
        assumptions.append("foundation_kind_from_struct_info_flag")
    else:
        foundation_kind = "unknown"
        evidence_tier = "T3"
        assumptions.append("foundation_kind_unresolved_no_explicit_evidence")

    if ignored_incidental_raft and foundation_kind != "raft":
        assumptions.append("rejected_incidental_raft_mention_in_book_title_or_list")

    if foundation_kind not in ("raft", "mixed"):
        raft_thickness_mm = None

    return {
        "foundation_kind": foundation_kind,
        "foundation_top_z_mm": foundation_top_z_mm,
        "raft_thickness_mm": raft_thickness_mm,
        "evidence_quotes": quotes,
        "evidence_tier": evidence_tier,
        "assumptions": assumptions,
    }


_PIPE_SHAFT_CLAUSE_RE = re.compile(r"(?:管井|风井|封板|封堵|井道)")


def _compile_slab_contract(
    note_records: list[dict[str, str]],
    struct_info: dict[str, Any] | None,
    *,
    allow_scoped_replace: bool = False,
) -> dict[str, Any]:
    quotes: list[dict[str, Any]] = []
    default_thk: float | None = None
    roof_thk: float | None = None
    hollow_default: float | None = None
    hollow_shaded: float | None = None
    finish_diff: float | None = None
    rejected_kinds = (
        _GLOBAL_CONSTANT_REJECTED_CLAUSE_KINDS - {"replace"}
        if allow_scoped_replace
        else _GLOBAL_CONSTANT_REJECTED_CLAUSE_KINDS
    )

    for rec in note_records:
        src = rec["source"]
        raw = rec["text"]
        ck = classify_clause_kind(raw)
        if ck in rejected_kinds:
            continue

        if default_thk is None and ck != "lower_bound" and ck != "upper_bound" and "空心" not in raw and not _PIPE_SHAFT_CLAUSE_RE.search(raw):
            m = _SLAB_DEFAULT_THK_RE.search(raw)
            if m:
                v = _safe_float(m.group(1))
                if v is not None and 60.0 <= v <= 400.0:
                    default_thk = round(v, 2)
                    _add_quote(quotes, src, raw, "default_thickness_mm")

        if roof_thk is None and ck != "lower_bound" and ck != "upper_bound":
            m = _SLAB_ROOF_THK_RE.search(raw)
            if m:
                v = _safe_float(m.group(1))
                if v is not None and 80.0 <= v <= 500.0:
                    roof_thk = round(v, 2)
                    _add_quote(quotes, src, raw, "roof_thickness_mm")

        if hollow_default is None and ck != "lower_bound" and ck != "upper_bound":
            m = _HOLLOW_DEFAULT_THK_RE.search(raw)
            if m:
                v = _safe_float(m.group(1))
                if v is not None and 150.0 <= v <= 600.0:
                    hollow_default = round(v, 2)
                    _add_quote(quotes, src, raw, "hollow_default_mm")

        if hollow_shaded is None and ck != "lower_bound" and ck != "upper_bound":
            m = _HOLLOW_SHADED_THK_RE.search(raw)
            if m:
                v = _safe_float(m.group(1))
                if v is not None and 150.0 <= v <= 600.0:
                    hollow_shaded = round(v, 2)
                    _add_quote(quotes, src, raw, "hollow_shaded_mm")

        if finish_diff is None and ck != "lower_bound" and ck != "upper_bound":
            for pat in _FINISH_DIFF_MM_RES:
                m = pat.search(raw)
                if m:
                    v = _safe_float(m.group(1))
                    if v is not None and 10.0 <= v <= 300.0:
                        finish_diff = round(v, 2)
                        _add_quote(quotes, src, raw, "arch_struct_finish_diff_mm")
                        break
        if finish_diff is None and ck != "lower_bound" and ck != "upper_bound":
            m = _FINISH_DIFF_M_RE.search(raw)
            if m:
                v = _safe_float(m.group(1))
                if v is not None and 0.01 <= v <= 0.3:
                    finish_diff = round(v * 1000.0, 2)
                    _add_quote(quotes, src, raw, "arch_struct_finish_diff_mm")

    evidence_tier = "T1" if quotes else "T3"
    if isinstance(struct_info, dict):
        if default_thk is None:
            si_thk = _safe_float(struct_info.get("default_slab_thickness_mm"))
            if si_thk is not None and 60.0 <= si_thk <= 400.0:
                default_thk = round(si_thk, 2)
                _add_quote(quotes, "struct_info", f"default_slab_thickness_mm={default_thk}", "default_thickness_mm")
                if evidence_tier == "T3":
                    evidence_tier = "T2"
        if finish_diff is None:
            si_drop = _safe_float(struct_info.get("beam_struct_drop_mm"))
            if si_drop is not None and 10.0 <= abs(si_drop) <= 300.0:
                finish_diff = round(abs(si_drop), 2)
                _add_quote(quotes, "struct_info", f"beam_struct_drop_mm={si_drop}", "arch_struct_finish_diff_mm")
                if evidence_tier == "T3":
                    evidence_tier = "T2"

    return {
        "default_thickness_mm": default_thk,
        "roof_thickness_mm": roof_thk,
        "hollow_default_mm": hollow_default,
        "hollow_shaded_mm": hollow_shaded,
        "arch_struct_finish_diff_mm": finish_diff,
        "evidence_quotes": quotes,
        "evidence_tier": evidence_tier,
    }


def _extract_height_mm(text: str, mm_re: re.Pattern[str], m_re: re.Pattern[str], lo_mm: float, hi_mm: float) -> float | None:
    mm_hit = mm_re.search(text)
    if mm_hit:
        raw_val = next((g for g in mm_hit.groups() if g is not None), None)
        v = _safe_float(raw_val)
        if v is not None and lo_mm <= v <= hi_mm:
            return round(v, 2)
    m_hit = m_re.search(text)
    if m_hit:
        v = _safe_float(m_hit.group(1))
        if v is not None:
            mm_val = v * 1000.0
            if lo_mm <= mm_val <= hi_mm:
                return round(mm_val, 2)
    return None


def _compile_enclosure_contract(
    note_records: list[dict[str, str]],
    *,
    allow_scoped_replace: bool = False,
) -> dict[str, Any]:
    quotes: list[dict[str, Any]] = []
    assumptions: list[str] = []
    parapet_h: float | None = None
    railing_h: float | None = None
    rejected_kinds = (
        _GLOBAL_CONSTANT_REJECTED_CLAUSE_KINDS - {"replace"}
        if allow_scoped_replace
        else _GLOBAL_CONSTANT_REJECTED_CLAUSE_KINDS
    )

    for rec in note_records:
        src = rec["source"]
        raw = rec["text"]
        ck = classify_clause_kind(raw)
        if ck in rejected_kinds or ck == "upper_bound":
            continue
        if parapet_h is None and "女儿墙" in raw:
            val = _extract_height_mm(raw, _PARAPET_MM_RE, _PARAPET_M_RE, 300.0, 3000.0)
            if val is not None:
                parapet_h = val
                _add_quote(quotes, src, raw, "parapet_height_mm")
        if railing_h is None and any(k in raw for k in ("栏杆", "护栏", "扶手")):
            val = _extract_height_mm(raw, _RAILING_MM_RE, _RAILING_M_RE, 700.0, 2000.0)
            if val is not None:
                railing_h = val
                _add_quote(quotes, src, raw, "railing_height_mm")

    if parapet_h is None:
        assumptions.append("parapet_height_mm_not_specified_in_notes")
    if railing_h is None:
        assumptions.append("railing_height_mm_not_specified_in_notes")

    return {
        "parapet_height_mm": parapet_h,
        "railing_height_mm": railing_h,
        "evidence_quotes": quotes,
        "assumptions": assumptions,
    }


_QUOTE_NUM_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])(-?\d+(?:\.\d{1,4})?)\s*(mm|MM|毫米|m|M|米)?(?![A-Za-z0-9])"
)

_FIELD_QUOTE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "foundation_top_z_mm": ("基础", "承台", "筏板", "独基", "条基", "基底"),
    "raft_thickness_mm": ("筏板", "筏基", "满堂"),
    "default_thickness_mm": ("板厚", "楼板", "现浇板"),
    "roof_thickness_mm": ("屋面", "屋顶"),
    "arch_struct_finish_diff_mm": ("高差", "面层", "建筑标高", "结构标高", "完成面", "楼地面"),
    "parapet_height_mm": ("女儿墙",),
    "railing_height_mm": ("栏杆", "护栏", "扶手"),
}

_FOUNDATION_KIND_KEYWORDS: dict[str, tuple[str, ...]] = {
    "raft": ("筏板", "筏基", "筏形基础", "满堂"),
    "pile_cap": ("桩", "承台"),
    "pad_footing": ("独基", "独立基础"),
    "strip_footing": ("条基", "条形基础"),
}


def _quote_contains_numeric_mm(
    quote: str,
    value_mm: float,
    *,
    allow_meters: bool = False,
    allow_abs: bool = False,
) -> bool:
    for m in _QUOTE_NUM_TOKEN_RE.finditer(quote):
        num_s = m.group(1)
        unit = (m.group(2) or "").lower()
        n = _safe_float(num_s)
        if n is None:
            continue
        candidates: list[float] = []
        if unit in {"mm", "毫米"}:
            candidates.append(n)
        elif unit in {"m", "米"}:
            if allow_meters:
                candidates.append(n * 1000.0)
        else:
            candidates.append(n)
            if allow_meters and "." in num_s and abs(n) < 100.0:
                candidates.append(n * 1000.0)
        for cand in candidates:
            cmp_val = abs(cand) if allow_abs else cand
            if abs(cmp_val - value_mm) <= 0.5:
                return True
    return False


def _quote_supports_foundation_kind(quote: str, kind: str) -> bool:
    no_books = _strip_book_titles(quote)
    if kind == "raft":
        return _clause_adopts_raft(quote)
    if kind == "mixed":
        if "基础" not in no_books:
            return False
        hits = sum(1 for kws in _FOUNDATION_KIND_KEYWORDS.values() if any(k in no_books for k in kws))
        return hits >= 2
    kws = _FOUNDATION_KIND_KEYWORDS.get(kind, ())
    if not kws or not any(k in no_books for k in kws):
        return False
    if kind == "pile_cap":
        return bool(_PILE_CAP_RE.search(no_books))
    if kind == "pad_footing":
        return bool(_PAD_FOOTING_RE.search(no_books))
    if kind == "strip_footing":
        return bool(_STRIP_FOOTING_RE.search(no_books))
    return False


def _find_matching_quote_for_field(
    verified_quotes: list[str],
    field: str,
    value: Any,
    *,
    allow_meters: bool = False,
    allow_abs: bool = False,
    allow_scoped_replace: bool = False,
) -> str | None:
    rejected_kinds = (
        _GLOBAL_CONSTANT_REJECTED_CLAUSE_KINDS - {"replace"}
        if allow_scoped_replace
        else _GLOBAL_CONSTANT_REJECTED_CLAUSE_KINDS
    )
    if field == "foundation_kind":
        kind = str(value or "")
        for qt in verified_quotes:
            if classify_clause_kind(qt) in rejected_kinds:
                continue
            if _quote_supports_foundation_kind(qt, kind):
                return qt
        return None
    keywords = _FIELD_QUOTE_KEYWORDS.get(field, ())
    num_val = _safe_float(value)
    if not keywords or num_val is None:
        return None
    for qt in verified_quotes:
        ck = classify_clause_kind(qt)
        if ck in rejected_kinds:
            continue
        if ck == "upper_bound":
            continue
        if ck == "lower_bound" and field not in _LOWER_BOUND_ALLOWED_FIELDS:
            continue
        no_books = _strip_book_titles(qt)
        if not any(k in no_books for k in keywords):
            continue
        if field == "arch_struct_finish_diff_mm" and any(
            cond in no_books for cond in ("以上", "大于", "超过", "回填", "降板", "局部")
        ):
            continue
        if _quote_contains_numeric_mm(no_books, num_val, allow_meters=allow_meters, allow_abs=allow_abs):
            return qt
    return None


def _apply_optional_table_assist(
    contract: dict[str, Any],
    note_records: list[dict[str, str]],
    *,
    mode: str,
    client: Any,
) -> dict[str, Any]:
    """Optional LLM/VLM table assist (`mode='openai_compatible'` only). Strictly validates quotes, keywords & values."""
    if mode != "openai_compatible" or client is None:
        return {"used": False, "reason": "offline_or_no_client"}
    if not hasattr(client, "complete_json") or not callable(client.complete_json):
        return {"used": False, "reason": "client_missing_complete_json"}

    # Select note snippets relevant to foundation / slab / enclosure within bounded prompt budget
    relevant = [
        r for r in note_records
        if any(k in r["text"] for k in ("基础", "筏", "桩", "承台", "独基", "条基", "板厚", "高差", "面层", "女儿墙", "栏杆", "护栏"))
    ][:80]
    if not relevant:
        return {"used": False, "reason": "no_relevant_notes"}

    corpus_text = "\n".join(r["text"] for r in relevant)
    system_prompt = (
        "You are a structural CAD building-contract extractor. "
        "Parse ONLY explicit values supported verbatim by the provided note clauses. "
        "Return ONLY JSON with keys from: "
        "foundation_kind (raft|pile_cap|pad_footing|strip_footing|mixed|unknown), "
        "foundation_top_z_mm, raft_thickness_mm, default_thickness_mm, roof_thickness_mm, "
        "arch_struct_finish_diff_mm, parapet_height_mm, railing_height_mm, evidence_quotes. "
        "NEVER emit coordinates, profiles, vertices, or code."
    )
    user_prompt = json.dumps({"notes": relevant}, ensure_ascii=False)

    try:
        resp = client.complete_json(system_prompt, user_prompt, role="table")
    except Exception as exc:
        return {"used": False, "reason": f"client_error:{type(exc).__name__}"}

    if not isinstance(resp, dict):
        return {"used": False, "reason": "non_dict_response"}
    if "ok" in resp:
        if resp.get("ok") is not True or not isinstance(resp.get("data"), dict):
            return {"used": False, "reason": str(resp.get("reason") or "invalid_provider_response")}
        payload = resp["data"]
    else:
        payload = resp

    if _find_forbidden_geometry_key(payload) is not None:
        return {"used": False, "reason": "rejected_forbidden_geometry_field"}
    if _find_forbidden_code_snippet(payload) is not None:
        return {"used": False, "reason": "rejected_forbidden_code_snippet"}

    extra_keys = set(payload.keys()) - _ALLOWED_TABLE_ASSIST_FIELDS
    if extra_keys:
        payload = {k: v for k, v in payload.items() if k in _ALLOWED_TABLE_ASSIST_FIELDS}

    raw_quotes = payload.get("evidence_quotes") or []
    verified_quotes: list[str] = []
    if isinstance(raw_quotes, list):
        for q in raw_quotes:
            qt = str(q.get("quote") if isinstance(q, dict) else q or "").strip()
            if len(qt) >= 4 and qt in corpus_text:
                verified_quotes.append(qt)

    applied_fields: list[str] = []
    if verified_quotes:
        fc = contract["foundation_contract"]
        fk = payload.get("foundation_kind")
        rejected_incidental_raft = any(
            "rejected_incidental_raft" in str(a) for a in (fc.get("assumptions") or [])
        )
        if fc["foundation_kind"] == "unknown" and isinstance(fk, str) and fk in VALID_FOUNDATION_KINDS and fk != "unknown":
            fk_quote = _find_matching_quote_for_field(verified_quotes, "foundation_kind", fk)
            if fk_quote is not None:
                if fk != "raft" or (not rejected_incidental_raft) or _clause_adopts_raft(fk_quote):
                    fc["foundation_kind"] = fk
                    fc["evidence_tier"] = "T2"
                    fc["evidence_quotes"].append({"source": "ai_table_assist", "quote": fk_quote, "kind": fk})
                    applied_fields.append("foundation_kind")

        range_checks = [
            (fc, "foundation_top_z_mm", -40000.0, 5000.0, True, False),
            (fc, "raft_thickness_mm", 250.0, 4000.0, False, False),
            (contract["slab_contract"], "default_thickness_mm", 60.0, 400.0, False, False),
            (contract["slab_contract"], "roof_thickness_mm", 80.0, 500.0, False, False),
            (contract["slab_contract"], "arch_struct_finish_diff_mm", 10.0, 300.0, True, True),
            (contract["enclosure_contract"], "parapet_height_mm", 300.0, 3000.0, True, False),
            (contract["enclosure_contract"], "railing_height_mm", 700.0, 2000.0, True, False),
        ]
        for section, field, lo, hi, allow_meters, allow_abs in range_checks:
            if section.get(field) is not None:
                continue
            if field == "raft_thickness_mm" and fc["foundation_kind"] not in ("raft", "mixed"):
                continue
            v = _safe_float(payload.get(field))
            if v is not None and lo <= v <= hi:
                matched_q = _find_matching_quote_for_field(
                    verified_quotes,
                    field,
                    v,
                    allow_meters=allow_meters,
                    allow_abs=allow_abs,
                )
                if matched_q is not None:
                    section[field] = round(v, 2)
                    section["evidence_quotes"].append({"source": "ai_table_assist", "quote": matched_q, "kind": field})
                    applied_fields.append(field)

    return {
        "used": True,
        "provider_used": resp.get("provider_used"),
        "model_used": resp.get("model_used"),
        "fallback_used": bool(resp.get("fallback_used", False)),
        "applied_fields": applied_fields,
    }


def _build_missing_evidence_agenda(
    expected_storeys: list[dict[str, Any]],
    foundation_contract: dict[str, Any],
    slab_contract: dict[str, Any],
    enclosure_contract: dict[str, Any],
    note_records: list[dict[str, str]],
    struct_info: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    agenda: list[dict[str, Any]] = []
    idx = 1

    def _add(kind: str, severity: str, message: str, target_role: str) -> None:
        nonlocal idx
        agenda.append({
            "item_id": f"GAP-{idx:03d}",
            "kind": kind,
            "severity": severity,
            "message": message,
            "target_role": target_role,
        })
        idx += 1

    f_plans = list((struct_info or {}).get("foundation_plans") or []) if isinstance(struct_info, dict) else []
    if foundation_contract["foundation_kind"] == "unknown" or (
        foundation_contract["foundation_top_z_mm"] is None and not f_plans
    ):
        _add(
            "missing_foundation_geometry",
            "HIGH",
            "Foundation type or top elevation is missing/unresolved in specs and drawings.",
            "vision",
        )

    has_penthouse_storey = any(
        s["storey_id"] in {"M1", "PH", "PH1"} or s["is_roof_or_attic"] and s["storey_id"] != "RF"
        for s in expected_storeys
    )
    if not has_penthouse_storey:
        for rec in note_records:
            m = _PENTHOUSE_MENTION_RE.search(rec["text"])
            if m:
                _add(
                    "missing_penthouse_elevation",
                    "MEDIUM",
                    f"Notes mention '{m.group(1)}' but no matching penthouse/attic elevation is in expected_storeys.",
                    "vision",
                )
                break

    if slab_contract["default_thickness_mm"] is None:
        _add(
            "unknown_slab_thickness",
            "MEDIUM",
            "Default slab thickness was not explicitly stated in general notes or struct_info.",
            "table",
        )

    if enclosure_contract["parapet_height_mm"] is None:
        _add(
            "unknown_parapet_height",
            "LOW",
            "Parapet height was not explicitly stated in general notes.",
            "text",
        )

    if enclosure_contract["railing_height_mm"] is None:
        _add(
            "unknown_railing_height",
            "LOW",
            "Railing height was not explicitly stated in general notes.",
            "text",
        )

    has_beam_marks = any(_BEAM_MARK_RE.search(rec["text"]) for rec in note_records)
    has_beam_sched = bool(
        isinstance(struct_info, dict)
        and (struct_info.get("beam_schedule") or struct_info.get("beam_plans"))
    )
    si_warnings = [str(w) for w in ((struct_info or {}).get("warnings") or [])] if isinstance(struct_info, dict) else []
    sched_warn = any(("梁表" in w or "schedule" in w.lower() or "未匹配" in w) for w in si_warnings)
    if (has_beam_marks and not has_beam_sched) or sched_warn:
        _add(
            "unresolved_beam_schedule",
            "MEDIUM",
            "Beam marks or warnings indicate unresolved beam schedule bindings.",
            "table",
        )

    return agenda


def _build_invariants(
    expected_storeys: list[dict[str, Any]],
    foundation_contract: dict[str, Any],
) -> list[dict[str, Any]]:
    invariants: list[dict[str, Any]] = []
    if expected_storeys:
        sids = [s["storey_id"] for s in expected_storeys]
        invariants.append({
            "id": "INV-STOREYS-PRESENT",
            "kind": "required_storeys_present",
            "severity": "ERROR",
            "params": {"storey_ids": sids},
            "message": f"All expected storeys must exist in model: {sids}.",
        })
        lowest = expected_storeys[0]["storey_id"]
        highest = expected_storeys[-1]["storey_id"]
        roof_ids = [s["storey_id"] for s in expected_storeys if s["is_roof_or_attic"]]
        if highest not in roof_ids:
            roof_ids.append(highest)
        invariants.append({
            "id": "INV-FOUNDATION-SUPPORT",
            "kind": "lowest_storey_foundation_support",
            "severity": "ERROR" if foundation_contract["foundation_kind"] != "unknown" else "WARNING",
            "params": {
                "lowest_storey_id": lowest,
                "lowest_storey_elevation_mm": expected_storeys[0]["elevation_mm"],
                "foundation_kind": foundation_contract["foundation_kind"],
            },
            "message": f"Lowest storey '{lowest}' must have foundation support matching '{foundation_contract['foundation_kind']}'.",
        })
        invariants.append({
            "id": "INV-ROOF-CAP",
            "kind": "top_storey_roof_cap",
            "severity": "ERROR",
            "params": {
                "top_storey_id": highest,
                "roof_storey_ids": roof_ids,
            },
            "message": f"Top storey '{highest}' (or roof storeys {roof_ids}) must carry a roof/top slab cap.",
        })
    else:
        invariants.append({
            "id": "INV-FOUNDATION-SUPPORT",
            "kind": "lowest_storey_foundation_support",
            "severity": "WARNING",
            "params": {
                "lowest_storey_id": None,
                "foundation_kind": foundation_contract["foundation_kind"],
            },
            "message": "Model should contain foundation support matching the building contract.",
        })

    fk = foundation_contract["foundation_kind"]
    if fk not in ("raft", "mixed"):
        invariants.append({
            "id": "INV-NO-BOGUS-RAFT",
            "kind": "forbid_bogus_raft",
            "severity": "ERROR" if fk in ("pile_cap", "pad_footing", "strip_footing") else "WARNING",
            "params": {"allowed": False, "foundation_kind": fk},
            "message": f"Raft slabs/footings are forbidden when foundation_kind='{fk}'.",
        })

    invariants.append({
        "id": "INV-NO-SILENT-T3",
        "kind": "no_silent_t3_defaults",
        "severity": "WARNING",
        "params": {"require_assumption_tag": True},
        "message": "Every T3/unknown_default element must carry an explicit assumption or fallback_reason tag.",
    })
    return invariants


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _summarize_sheet_index(sheet_index: dict | None) -> dict[str, Any]:
    if not isinstance(sheet_index, dict):
        return {
            "present": False,
            "views_count": 0,
            "revisions_count": 0,
            "unassigned_count": 0,
            "dedup_groups_count": 0,
            "outside_known_frames_count": 0,
            "revisions": [],
        }
    revs_out: list[dict[str, Any]] = []
    for r in (sheet_index.get("revisions") or []):
        if not isinstance(r, dict):
            continue
        revs_out.append({
            "view_id": r.get("view_id"),
            "revision_id": r.get("revision_id"),
            "date": r.get("date"),
            "title": r.get("title"),
            "scope_floors": list(r.get("scope_floors") or []),
            "axis_span": dict(r.get("axis_span") or {}),
            "replaces_scope": dict(r.get("replaces_scope") or {}),
            "retains_floors": list((r.get("retains_scope") or {}).get("floors") or []),
            "units_declared": dict(r.get("units_declared") or {}),
            "sources": list(r.get("sources") or []),
            "outside_known_frames": bool(r.get("outside_known_frames", False)),
        })
    cov = sheet_index.get("coverage_summary") if isinstance(sheet_index.get("coverage_summary"), dict) else {}
    return {
        "present": True,
        "views_count": len(sheet_index.get("views") or []),
        "revisions_count": len(sheet_index.get("revisions") or []),
        "unassigned_count": len(sheet_index.get("unassigned_regions") or []),
        "dedup_groups_count": len(sheet_index.get("dedup_groups") or []),
        "outside_known_frames_count": int(cov.get("outside_known_frames_count") or sum(1 for r in revs_out if r["outside_known_frames"])),
        "revisions": revs_out,
    }


def _build_classified_clauses(
    note_records: list[dict[str, str]],
    sheet_index: dict | None,
) -> list[dict[str, str]]:
    clauses: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(source: str, raw_text: str) -> None:
        for cl in _split_note_clauses(raw_text):
            if len(cl) < 2:
                continue
            key = (source, cl)
            if key in seen:
                continue
            seen.add(key)
            clauses.append({
                "source": source,
                "text": cl,
                "clause_kind": classify_clause_kind(cl),
            })

    for rec in note_records:
        _add(rec["source"], rec["text"])

    if isinstance(sheet_index, dict):
        for rev in (sheet_index.get("revisions") or []):
            if not isinstance(rev, dict):
                continue
            src = f"sheet_index:{rev.get('revision_id') or rev.get('view_id') or 'revision'}"
            for txt in (rev.get("texts_sample") or []):
                # Split on commas too so "替代...，五层保留原图" records separate replace/retain clauses
                for part in re.split(r"[，,]+", str(txt or "")):
                    _add(src, part)

    return clauses


def compile_building_contract(
    case_id: str,
    spec: dict,
    *,
    doc_arch=None,
    doc_struct=None,
    views: list[dict] | None = None,
    storeys: list[dict] | None = None,
    struct_info: dict | None = None,
    sheet_index: dict | None = None,
    mode: str = "offline_deterministic",
    client=None,
) -> dict:
    """
    Compile `instruction.md` spec dicts, DXF general notes, views, and storeys into a
    schema-validated `building_contract` dict with machine-checkable invariants.
    Default `mode="offline_deterministic"` makes ZERO network calls.
    """
    if mode not in VALID_CONTRACT_MODES:
        raise ValueError(f"Unsupported contract compiler mode {mode!r}; expected one of {sorted(VALID_CONTRACT_MODES)}")

    eff_spec = spec if isinstance(spec, dict) else {}
    note_records = _collect_all_note_records(eff_spec, doc_arch, doc_struct, struct_info)

    expected_storeys = _compile_expected_storeys(eff_spec, storeys, views)
    foundation_contract = _compile_foundation_contract(note_records, struct_info, has_doc_struct=doc_struct is not None)
    slab_contract = _compile_slab_contract(note_records, struct_info)
    enclosure_contract = _compile_enclosure_contract(note_records)

    contract: dict[str, Any] = {
        "schema_version": CONTRACT_SCHEMA_VERSION,
        "case_id": str(case_id or ""),
        "mode": mode,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "expected_storeys": expected_storeys,
        "foundation_contract": foundation_contract,
        "slab_contract": slab_contract,
        "enclosure_contract": enclosure_contract,
        "missing_evidence_agenda": [],
        "invariants": [],
        "ai_table_assist": {"used": False, "reason": "offline_deterministic_mode"},
        "sheet_index_summary": _summarize_sheet_index(sheet_index),
        "clauses": _build_classified_clauses(note_records, sheet_index),
    }

    if mode == "openai_compatible":
        contract["ai_table_assist"] = _apply_optional_table_assist(
            contract, note_records, mode=mode, client=client
        )

    contract["missing_evidence_agenda"] = _build_missing_evidence_agenda(
        expected_storeys,
        contract["foundation_contract"],
        contract["slab_contract"],
        contract["enclosure_contract"],
        note_records,
        struct_info,
    )
    contract["invariants"] = _build_invariants(expected_storeys, contract["foundation_contract"])
    return contract


def _is_foundation_element(el: dict[str, Any]) -> bool:
    ifc_cls = str(el.get("ifc_class") or "")
    cat = str(el.get("category") or "").lower()
    ptype = str(el.get("predefined_type") or "").upper()
    eid = str(el.get("element_id") or "").upper()
    if ifc_cls == "IfcFooting":
        return True
    if cat in {"foundation", "footing", "pile_cap", "pad_footing", "strip_footing", "raft"}:
        return True
    if ptype in {"PAD_FOOTING", "PILE_CAP", "STRIP_FOOTING", "FOOTING_BEAM", "MAT_FOUNDATION", "BASESLAB", "RAFT"}:
        return True
    if eid.startswith(("FT-", "FD-")):
        return True
    return False


def _is_raft_element(el: dict[str, Any]) -> bool:
    eid = str(el.get("element_id") or "").upper()
    cat = str(el.get("category") or "").lower()
    ifc_cls = str(el.get("ifc_class") or "")
    fkind = str(el.get("foundation_kind") or "").lower()
    subtype = str(el.get("subtype") or "").lower()
    ptype = str(el.get("predefined_type") or "").upper()
    name = str(el.get("name") or "")
    desc = str(el.get("description") or "")
    if (
        "RAFT" in eid
        or fkind == "raft"
        or subtype == "raft"
        or ptype in {"MAT_FOUNDATION", "RAFT"}
        or "筏板" in name
        or "筏板" in desc
    ):
        return True
    if ptype == "BASESLAB" and (
        eid.startswith(("FT-", "FD-"))
        or "RAFT" in eid
        or cat in {"foundation", "footing", "raft"}
        or ifc_cls == "IfcFooting"
    ):
        return True
    return False


def _foundation_sits_on_or_below_lowest(
    el: dict[str, Any],
    *,
    lowest_sid: str | None,
    lowest_elev_mm: float | None,
    storey_elev_by_id: dict[str, float],
    storey_order_by_id: dict[str, int],
) -> bool:
    """Verify a foundation element sits on or below the lowest storey (not on an upper floor)."""
    if lowest_sid is None and lowest_elev_mm is None:
        return True
    # Explicit element elevation takes precedence when available.
    for z_key in ("bottom_z_mm", "base_elevation_mm", "z_mm", "elevation_mm", "top_z_mm"):
        el_z = _safe_float(el.get(z_key))
        if el_z is not None and lowest_elev_mm is not None:
            return el_z <= lowest_elev_mm + 100.0
    el_sid = str(el.get("storey_id") or "").strip().upper()
    if not el_sid:
        return lowest_sid is None
    if lowest_sid is not None and el_sid == lowest_sid:
        return True
    if el_sid in {"FDN", "FOUNDATION", "SUB", "BASE"}:
        return True
    if el_sid in storey_elev_by_id and lowest_elev_mm is not None:
        return storey_elev_by_id[el_sid] <= lowest_elev_mm + 100.0
    if lowest_sid is not None and el_sid in storey_order_by_id and lowest_sid in storey_order_by_id:
        return storey_order_by_id[el_sid] <= storey_order_by_id[lowest_sid]
    if el_sid.startswith("B") and el_sid[1:].isdigit():
        if lowest_sid and lowest_sid.startswith("B") and lowest_sid[1:].isdigit():
            return int(el_sid[1:]) >= int(lowest_sid[1:])
        return True
    return False


def _has_roof_storey_representation(
    elems: list[dict[str, Any]],
    storey_ids_present: set[str],
    storey_elev_by_id: dict[str, float],
    storey_order_by_id: dict[str, int],
) -> bool:
    """Treat required storey 'RF' as satisfied by explicit RF storey, or an elevated IfcRoof/ROOF slab."""
    if "RF" in storey_ids_present:
        return True
    rf_elev_mm = storey_elev_by_id.get("RF")
    if rf_elev_mm is None:
        rf_elev_mm = storey_elev_by_id.get("ROOF")
    non_roof_elevs = [ev for sid, ev in storey_elev_by_id.items() if sid not in {"RF", "ROOF"}]
    top_elev_mm = max(non_roof_elevs) if non_roof_elevs else None
    non_roof_orders = [idx for sid, idx in storey_order_by_id.items() if sid not in {"RF", "ROOF"}]
    top_order = max(non_roof_orders) if non_roof_orders else None

    for el in elems:
        el_sid = str(el.get("storey_id") or "").strip().upper()
        if el_sid == "RF":
            return True
        is_roof_cls = str(el.get("ifc_class") or "") == "IfcRoof"
        is_roof_type = str(el.get("predefined_type") or "").upper() == "ROOF"
        if not (is_roof_cls or is_roof_type):
            continue
        el_z = _safe_float(el.get("z_top_mm"))
        if el_z is None:
            el_z = _safe_float(el.get("z_bottom_mm"))
        if el_z is None:
            el_z = _safe_float(el.get("elevation_mm"))
        if rf_elev_mm is not None:
            # Explicit RF elevation: reject low canopies and intermediate setback/terrace ROOF slabs.
            if el_z is not None:
                if el_z >= rf_elev_mm - 50.0:
                    return True
                continue
            if el_sid in storey_order_by_id and top_order is not None and storey_order_by_id[el_sid] > top_order:
                return True
            continue
        if el_z is not None and top_elev_mm is not None:
            if is_roof_cls and el_z >= top_elev_mm - 50.0:
                return True
            if el_z > top_elev_mm + 50.0:
                return True
            if el_sid == "ATTIC" and el_z >= top_elev_mm - 50.0:
                return True
            continue
        if el_sid == "ATTIC":
            return True
        if top_elev_mm is None and top_order is not None and el_sid in storey_order_by_id and storey_order_by_id[el_sid] >= top_order:
            return True
    return False


def _is_roof_cap_element(el: dict[str, Any], roof_ids: set[str]) -> bool:
    ifc_cls = str(el.get("ifc_class") or "")
    cat = str(el.get("category") or "").lower()
    ptype = str(el.get("predefined_type") or "").upper()
    sid = str(el.get("storey_id") or "").upper()
    if ifc_cls == "IfcRoof" or cat == "roof" or ptype == "ROOF":
        return True
    if (ifc_cls == "IfcSlab" or cat == "slab") and sid in roof_ids:
        return True
    return False


def _has_assumption_tag(el: dict[str, Any]) -> bool:
    if el.get("assumption") or el.get("assumptions") or el.get("fallback_reason") or el.get("fallback_reasons"):
        return True
    prov = el.get("provenance") if isinstance(el.get("provenance"), dict) else {}
    if prov.get("assumption") or prov.get("assumptions") or prov.get("fallback_reason") or prov.get("fallback_reasons"):
        return True
    return False


def _is_t3_or_default(el: dict[str, Any]) -> bool:
    prov = el.get("provenance") if isinstance(el.get("provenance"), dict) else {}
    if str(el.get("evidence_tier") or "").upper() == "T3":
        return True
    if str(prov.get("evidence_tier") or "").upper() == "T3":
        return True
    fe = prov.get("field_evidence") if isinstance(prov.get("field_evidence"), dict) else {}
    for info in fe.values():
        if isinstance(info, dict) and str(info.get("status") or "") == "unknown_default":
            return True
    return False


def _elem_polygon_2d(el: dict[str, Any], *, use_void: bool = False):
    from shapely.geometry import Polygon

    pts = (el.get("void_profile_mm") if use_void else None) or el.get("profile_mm")
    if not isinstance(pts, (list, tuple)) or len(pts) < 3:
        return None
    holes = None
    if not use_void and isinstance(el.get("holes_mm"), (list, tuple)):
        holes = [h for h in el["holes_mm"] if isinstance(h, (list, tuple)) and len(h) >= 3]
    try:
        pg = Polygon(pts, holes or None)
        if not pg.is_valid:
            pg = pg.buffer(0)
        if pg.is_empty or pg.area <= 1.0:
            return None
        return pg
    except Exception:
        return None


def audit_roof_partition_coverage(
    elements: list[dict[str, Any]],
    storeys: list[dict[str, Any]],
    *,
    roof_storey_ids: set[str] | None = None,
    min_coverage_ratio: float = 0.70,
    max_excess_ratio: float = 0.35,
) -> dict[str, Any]:
    """
    Compute 2D roof partition spatial coverage in world coordinates:
    - Expected coverage `E`: union of top occupied storey floor slabs (with holes preserved),
      falling back to top occupied storey wall bounding hull only when slabs are absent.
    - Actual roof coverage `R`: union of all `IfcRoof` / `ROOF` slabs and slabs on `roof_storey_ids`.
    Reports `E \\ R` (missing_area_m2), `R \\ E` (excess_area_m2), `coverage_ratio`, and elevation check.
    """
    from shapely.ops import unary_union

    elems = [el for el in (elements or []) if isinstance(el, dict)]
    r_ids = {str(s).strip().upper() for s in (roof_storey_ids or set()) if s}
    r_ids.update({"RF", "ROOF"})

    # Determine highest occupied non-roof storey
    non_roof_storeys: list[tuple[float, str]] = []
    for s in (storeys or []):
        if not isinstance(s, dict):
            continue
        sid = str(s.get("storey_id") or s.get("id") or "").strip().upper()
        if not sid or sid in r_ids or sid in {"M1", "M2", "PENTHOUSE", "ATTIC"}:
            continue
        ev = _safe_float(s.get("elevation_mm") if s.get("elevation_mm") is not None else s.get("elev_mm"))
        if ev is not None:
            non_roof_storeys.append((ev, sid))
    non_roof_storeys.sort(key=lambda t: t[0])
    top_occ_z, top_occ_sid = non_roof_storeys[-1] if non_roof_storeys else (None, None)

    expected_polys = []
    if top_occ_sid is not None:
        for el in elems:
            sid = str(el.get("storey_id") or "").strip().upper()
            if sid != top_occ_sid:
                continue
            cat = str(el.get("category") or "").lower()
            ptype = str(el.get("predefined_type") or "").upper()
            if cat == "slab" and ptype not in {"BASESLAB", "FOOTING", "ROOF"}:
                pg = _elem_polygon_2d(el)
                if pg is not None:
                    expected_polys.append(pg)

    roof_polys = []
    roof_top_zs: list[float] = []
    roof_el_ids: list[str] = []
    all_roof_tier_items: list[tuple[float, Any, str]] = []
    for el in elems:
        is_roof_el = _is_roof_cap_element(el, r_ids)
        cat = str(el.get("category") or "").lower()
        ptype = str(el.get("predefined_type") or "").upper()
        zt = _safe_float(el.get("z_top_mm"))
        # A top-level roof/penthouse storey slab (e.g. M1 @ 28.45m above F7 @ 24.55m) acts as
        # the primary roof cover for `top_occ_sid` even when tagged `predefined_type=FLOOR`.
        is_above_top_occ_slab = (
            top_occ_z is not None
            and zt is not None
            and zt >= top_occ_z + 1500.0
            and cat == "slab"
            and ptype not in {"BASESLAB", "FOOTING", "LANDING"}
        )
        if not (is_roof_el or is_above_top_occ_slab):
            continue
        pg = _elem_polygon_2d(el)
        if pg is None:
            continue
        eid = str(el.get("element_id") or "")
        if zt is not None:
            all_roof_tier_items.append((zt, pg, eid))
        # Only count roof elements at or above top_occ_z + 1000 mm toward top-storey coverage
        # so low podium setback roofs do not distort top-tower `excess_area_m2`.
        if top_occ_z is None or zt is None or zt >= top_occ_z + 1000.0:
            roof_polys.append(pg)
            roof_el_ids.append(eid)
            if zt is not None:
                roof_top_zs.append(zt)

    # Stratified elevation tiers (300 mm clustering) for multi-level podium + main + penthouse roofs
    elevation_tiers: list[dict[str, Any]] = []
    if all_roof_tier_items:
        all_roof_tier_items.sort(key=lambda t: t[0])
        tier_groups: list[list[tuple[float, Any, str]]] = [[all_roof_tier_items[0]]]
        for item in all_roof_tier_items[1:]:
            if abs(item[0] - tier_groups[-1][0][0]) <= 300.0:
                tier_groups[-1].append(item)
            else:
                tier_groups.append([item])
        for grp in tier_groups:
            t_u = unary_union([it[1] for it in grp])
            t_zs = [it[0] for it in grp]
            elevation_tiers.append({
                "z_top_min_mm": round(min(t_zs), 1),
                "z_top_max_mm": round(max(t_zs), 1),
                "element_count": len(grp),
                "area_m2": round(t_u.area / 1e6, 3),
                "element_ids": [it[2] for it in grp[:12]],
            })

    if not expected_polys:
        return {
            "status": "indeterminate",
            "reason": "no_reliable_expected_envelope",
            "top_occupied_storey": top_occ_sid,
            "roof_element_count": len(roof_polys),
            "expected_area_m2": 0.0,
            "actual_area_m2": round((unary_union(roof_polys).area / 1e6) if roof_polys else 0.0, 3),
            "missing_area_m2": None,
            "excess_area_m2": None,
            "coverage_ratio": None,
            "excess_ratio": None,
            "elevation_ok": None,
        }

    e_geom = unary_union(expected_polys)
    e_area_m2 = e_geom.area / 1e6
    if e_area_m2 < 1.0:
        return {
            "status": "indeterminate",
            "reason": "expected_area_too_small",
            "top_occupied_storey": top_occ_sid,
            "roof_element_count": len(roof_polys),
            "expected_area_m2": round(e_area_m2, 3),
            "actual_area_m2": 0.0,
            "missing_area_m2": None,
            "excess_area_m2": None,
            "coverage_ratio": None,
            "excess_ratio": None,
            "elevation_ok": None,
        }

    if not roof_polys:
        if all_roof_tier_items:
            # Roof elements exist, but ALL sit below `top_occ_z + 1000 mm` -> elevation error!
            r_geom_low = unary_union([it[1] for it in all_roof_tier_items])
            r_area_low = r_geom_low.area / 1e6
            inter_low = e_geom.intersection(r_geom_low).area / 1e6
            return {
                "status": "elevation_error",
                "top_occupied_storey": top_occ_sid,
                "roof_element_count": len(all_roof_tier_items),
                "roof_element_ids": [it[2] for it in all_roof_tier_items[:32]],
                "expected_area_m2": round(e_area_m2, 3),
                "actual_area_m2": round(r_area_low, 3),
                "missing_area_m2": round(e_geom.difference(r_geom_low).area / 1e6, 3),
                "excess_area_m2": round(r_geom_low.difference(e_geom).area / 1e6, 3),
                "coverage_ratio": round(inter_low / e_area_m2, 4),
                "excess_ratio": round((r_geom_low.difference(e_geom).area / 1e6) / e_area_m2, 4),
                "elevation_ok": False,
                "elevation_tiers": elevation_tiers,
            }
        return {
            "status": "missing_roof",
            "top_occupied_storey": top_occ_sid,
            "roof_element_count": 0,
            "expected_area_m2": round(e_area_m2, 3),
            "actual_area_m2": 0.0,
            "missing_area_m2": round(e_area_m2, 3),
            "excess_area_m2": 0.0,
            "coverage_ratio": 0.0,
            "excess_ratio": 0.0,
            "elevation_ok": False,
            "elevation_tiers": elevation_tiers,
        }

    r_geom = unary_union(roof_polys)
    r_area_m2 = r_geom.area / 1e6
    inter_m2 = e_geom.intersection(r_geom).area / 1e6
    missing_m2 = e_geom.difference(r_geom).area / 1e6
    excess_m2 = r_geom.difference(e_geom).area / 1e6
    cov_ratio = inter_m2 / e_area_m2
    exc_ratio = excess_m2 / e_area_m2

    elev_ok = True
    if top_occ_z is not None and roof_top_zs:
        elev_ok = max(roof_top_zs) >= (top_occ_z + 1000.0)

    if not elev_ok:
        status = "elevation_error"
    elif cov_ratio < min_coverage_ratio:
        status = "under_covered"
    elif exc_ratio > max_excess_ratio:
        status = "over_covered"
    else:
        status = "ok"

    return {
        "status": status,
        "top_occupied_storey": top_occ_sid,
        "roof_element_count": len(roof_polys),
        "roof_element_ids": roof_el_ids[:32],
        "expected_area_m2": round(e_area_m2, 3),
        "actual_area_m2": round(r_area_m2, 3),
        "missing_area_m2": round(missing_m2, 3),
        "excess_area_m2": round(excess_m2, 3),
        "coverage_ratio": round(cov_ratio, 4),
        "excess_ratio": round(exc_ratio, 4),
        "elevation_ok": elev_ok,
        "elevation_tiers": elevation_tiers,
    }


def audit_door_column_3d_clearance(
    elements: list[dict[str, Any]],
    *,
    min_xy_area_mm2: float = 1000.0,
    min_z_overlap_mm: float = 50.0,
) -> dict[str, Any]:
    """
    Separate 2D-only door/column projection overlap from true 3D solid intrusion.
    Never modifies columns or doors; strictly reports verifiable 3D clearance conflicts.
    """
    from shapely.strtree import STRtree

    elems = [el for el in (elements or []) if isinstance(el, dict)]
    cols: list[tuple[dict[str, Any], Any, float, float]] = []
    for el in elems:
        if str(el.get("category") or "").lower() != "column":
            continue
        pg = _elem_polygon_2d(el)
        zb = _safe_float(el.get("z_bottom_mm"))
        zt = _safe_float(el.get("z_top_mm"))
        if pg is not None and zb is not None and zt is not None and zt > zb:
            cols.append((el, pg, zb, zt))

    if not cols:
        return {
            "checked_doors": 0,
            "true_3d_clash_count": 0,
            "projection_only_count": 0,
            "true_3d_clashes": [],
            "projection_only_overlaps": [],
        }

    col_polys = [c[1] for c in cols]
    col_tree = STRtree(col_polys)
    checked_doors = 0
    clashes_3d: list[dict[str, Any]] = []
    proj_only: list[dict[str, Any]] = []

    for el in elems:
        if str(el.get("category") or "").lower() != "door":
            continue
        pg = _elem_polygon_2d(el, use_void=True)
        zb = _safe_float(el.get("z_bottom_mm"))
        zt = _safe_float(el.get("z_top_mm"))
        if pg is None or zb is None or zt is None or zt <= zb:
            continue
        checked_doors += 1
        for idx in col_tree.query(pg):
            c_el, c_pg, c_zb, c_zt = cols[int(idx)]
            inter_area = pg.intersection(c_pg).area
            if inter_area < min_xy_area_mm2:
                continue
            z_ov = min(zt, c_zt) - max(zb, c_zb)
            rec = {
                "door_id": str(el.get("element_id") or ""),
                "column_id": str(c_el.get("element_id") or ""),
                "storey_id": str(el.get("storey_id") or ""),
                "xy_overlap_mm2": round(inter_area, 1),
                "z_overlap_mm": round(max(0.0, z_ov), 1),
            }
            if z_ov >= min_z_overlap_mm:
                rec["overlap_volume_m3"] = round((inter_area * z_ov) / 1e9, 6)
                clashes_3d.append(rec)
            else:
                proj_only.append(rec)

    return {
        "checked_doors": checked_doors,
        "true_3d_clash_count": len(clashes_3d),
        "projection_only_count": len(proj_only),
        "true_3d_clashes": clashes_3d,
        "projection_only_overlaps": proj_only,
    }


def check_model_against_contract(
    contract: dict,
    elements: list[dict],
    storeys: list[dict],
) -> dict:
    """
    Deterministically verify built BIM `elements` and `storeys` against `contract["invariants"]`.
    Returns `{passed: bool, violations: list[dict], warnings: list[dict], checked_count: int}`.
    """
    invariants = list((contract or {}).get("invariants") or [])
    elems = [el for el in (elements or []) if isinstance(el, dict)]
    storey_ids_present = {
        str(s.get("storey_id") or s.get("id") or "").strip().upper()
        for s in (storeys or [])
        if isinstance(s, dict) and (s.get("storey_id") or s.get("id"))
    }
    storey_elev_by_id: dict[str, float] = {}
    storey_order_by_id: dict[str, int] = {}
    for idx, s in enumerate((contract or {}).get("expected_storeys") or []):
        if isinstance(s, dict) and s.get("storey_id"):
            sid = str(s["storey_id"]).strip().upper()
            storey_order_by_id[sid] = idx
            ev = _safe_float(s.get("elevation_mm"))
            if ev is not None:
                storey_elev_by_id[sid] = ev
    for idx, s in enumerate(storeys or []):
        if isinstance(s, dict) and (s.get("storey_id") or s.get("id")):
            sid = str(s.get("storey_id") or s.get("id")).strip().upper()
            storey_order_by_id.setdefault(sid, idx)
            ev = _safe_float(s.get("elevation_mm") if s.get("elevation_mm") is not None else s.get("elev_mm"))
            if ev is not None:
                storey_elev_by_id[sid] = ev

    violations: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    def _emit(inv: dict[str, Any], message: str, element_ids: list[str] | None = None) -> None:
        rec = {
            "invariant_id": str(inv.get("id") or ""),
            "kind": str(inv.get("kind") or ""),
            "severity": str(inv.get("severity") or "ERROR").upper(),
            "message": message,
            "element_ids": list(element_ids or []),
        }
        if rec["severity"] == "ERROR":
            violations.append(rec)
        else:
            warnings.append(rec)

    checked_count = 0
    for inv in invariants:
        if not isinstance(inv, dict):
            continue
        checked_count += 1
        kind = str(inv.get("kind") or "")
        params = inv.get("params") if isinstance(inv.get("params"), dict) else {}

        if kind == "required_storeys_present":
            req_sids = [str(s).strip().upper() for s in (params.get("storey_ids") or []) if s]
            rf_satisfied = _has_roof_storey_representation(
                elems, storey_ids_present, storey_elev_by_id, storey_order_by_id,
            )
            missing = [
                s for s in req_sids
                if s not in storey_ids_present and not (s == "RF" and rf_satisfied)
            ]
            if missing:
                _emit(inv, f"Missing required storey(s): {missing}")

        elif kind == "lowest_storey_foundation_support":
            lowest_raw = params.get("lowest_storey_id")
            lowest_sid = str(lowest_raw).strip().upper() if lowest_raw else None
            lowest_elev = _safe_float(params.get("lowest_storey_elevation_mm"))
            if lowest_elev is None and lowest_sid in storey_elev_by_id:
                lowest_elev = storey_elev_by_id[lowest_sid]
            foundations = [
                el for el in elems
                if _is_foundation_element(el)
                and _foundation_sits_on_or_below_lowest(
                    el,
                    lowest_sid=lowest_sid,
                    lowest_elev_mm=lowest_elev,
                    storey_elev_by_id=storey_elev_by_id,
                    storey_order_by_id=storey_order_by_id,
                )
            ]
            if not foundations:
                _emit(
                    inv,
                    f"No foundation element found supporting lowest storey '{lowest_raw}'.",
                )

        elif kind == "top_storey_roof_cap":
            roof_ids = {str(s).strip().upper() for s in (params.get("roof_storey_ids") or []) if s}
            if params.get("top_storey_id"):
                roof_ids.add(str(params["top_storey_id"]).strip().upper())
            has_cap = any(_is_roof_cap_element(el, roof_ids) for el in elems)
            if not has_cap:
                _emit(
                    inv,
                    f"No roof or top slab cap found for roof storey(s) {sorted(roof_ids)}.",
                )
            else:
                rcov = audit_roof_partition_coverage(elems, storeys, roof_storey_ids=roof_ids)
                if rcov.get("status") == "under_covered" and (rcov.get("coverage_ratio") or 0.0) < 0.50:
                    cov_inv = dict(inv, severity="ERROR" if params.get("strict_coverage") else "WARNING")
                    _emit(
                        cov_inv,
                        f"Top storey roof cap severely under-covered: ratio={rcov['coverage_ratio']:.2f}, "
                        f"missing={rcov['missing_area_m2']:.2f} m² (expected={rcov['expected_area_m2']:.2f} m²).",
                        element_ids=rcov.get("roof_element_ids") or [],
                    )
                elif rcov.get("status") == "elevation_error":
                    cov_inv = dict(inv, severity="ERROR" if params.get("strict_coverage") else "WARNING")
                    _emit(
                        cov_inv,
                        f"Top storey roof cap elevation below expected top occupied storey.",
                        element_ids=rcov.get("roof_element_ids") or [],
                    )

        elif kind == "forbid_bogus_raft":
            if not bool(params.get("allowed", False)):
                bogus = [
                    str(el.get("element_id") or "")
                    for el in elems
                    if _is_raft_element(el)
                ]
                if bogus:
                    _emit(
                        inv,
                        f"Bogus raft element(s) violate foundation_kind='{params.get('foundation_kind')}': {bogus}",
                        element_ids=bogus,
                    )

        elif kind == "no_silent_t3_defaults":
            silent = [
                str(el.get("element_id") or "")
                for el in elems
                if _is_t3_or_default(el) and not _has_assumption_tag(el)
            ]
            if silent:
                _emit(
                    inv,
                    f"Element(s) rely on T3/unknown_default without assumption tag: {silent}",
                    element_ids=silent,
                )

    roof_coverage_audit = audit_roof_partition_coverage(elems, storeys)
    door_column_3d_audit = audit_door_column_3d_clearance(elems)

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "warnings": warnings,
        "checked_count": checked_count,
        "roof_coverage_audit": roof_coverage_audit,
        "door_column_3d_audit": door_column_3d_audit,
    }
