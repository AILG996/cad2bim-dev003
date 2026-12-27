# -*- coding: utf-8 -*-
"""
DXF 通用实体读取与轴网块安全展开工具。

职责：
1. 统一提取 TEXT / MTEXT 内容与候选锚点坐标；
2. 统一轴线图层、轴号气泡图层判定口径；
3. 按需展开包含轴网图元的 INSERT 图块（带缓存），避免误展开家具/植物等无关图块。
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterator

try:
    from ezdxf.lldxf.encoding import decode_mif_to_unicode as _ezdxf_decode_mif
except Exception:
    _ezdxf_decode_mif = None

_MIF_ENCODING_MAP = {
    "1": "cp932",
    "2": "cp950",
    "3": "cp949",
    "4": "cp1361",
    "5": "gb18030",
}
_MIF_ESCAPE_RE = re.compile(r"\\M\+([1-5])([0-9A-Fa-f]{4})")
_UNICODE_ESCAPE_RE = re.compile(r"\\U\+([0-9A-Fa-f]{4})")
_LONE_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def decode_dxf_escapes(text: str) -> str:
    """将 AutoCAD MIF 多字节转义（如 `\\M+5xxxx`）与 Unicode 转义（`\\U+xxxx`）还原为可读字符，并剔除孤立代理项防 UTF-8 编码崩溃。"""
    if not text:
        return ""
    if "\\M+" in text:
        if _ezdxf_decode_mif is not None:
            try:
                text = _ezdxf_decode_mif(text)
            except Exception:
                pass
        if "\\M+" in text:
            def _mif_sub(m: re.Match[str]) -> str:
                enc = _MIF_ENCODING_MAP.get(m.group(1), "gb18030")
                try:
                    return bytes.fromhex(m.group(2)).decode(enc, errors="ignore")
                except Exception:
                    return ""
            text = _MIF_ESCAPE_RE.sub(_mif_sub, text)
    if "\\U+" in text:
        def _uni_sub(m: re.Match[str]) -> str:
            try:
                cp = int(m.group(1), 16)
                if 0xD800 <= cp <= 0xDFFF:
                    return ""
                return chr(cp)
            except Exception:
                return ""
        text = _UNICODE_ESCAPE_RE.sub(_uni_sub, text)
    if _LONE_SURROGATE_RE.search(text):
        text = _LONE_SURROGATE_RE.sub("", text)
    return text


@lru_cache(maxsize=4096)
def decode_layer_name(layer_name: str) -> str:
    """带 LRU 缓存解码 DXF 图层名/块名中的 AutoCAD MIF（`\\M+5xxxx`）与 Unicode 转义。"""
    if not layer_name:
        return ""
    return decode_dxf_escapes(str(layer_name))


def get_text_content(ent) -> str:
    """统一读取 TEXT 或 MTEXT 的纯文本内容（自动解码 MIF/Unicode 转义，换行转空格并去首尾空白）。"""
    et = ent.dxftype()
    if et == "TEXT":
        raw = ent.dxf.text or ""
    elif et == "MTEXT":
        raw = ent.plain_text() or ""
    else:
        return ""
    raw = decode_dxf_escapes(raw)
    return raw.replace("\r", " ").replace("\n", " ").strip()


def get_text_candidate_points(ent) -> list[tuple[float, float]]:
    """返回 TEXT / MTEXT 的候选二维锚点（insert，以及启用对齐时的 align_point）。"""
    pts: list[tuple[float, float]] = []
    if ent.dxf.hasattr("insert"):
        ins = ent.dxf.insert
        pts.append((float(ins.x), float(ins.y)))
    if ent.dxftype() == "TEXT":
        halign = int(ent.dxf.get("halign", 0) or 0)
        valign = int(ent.dxf.get("valign", 0) or 0)
        if (halign != 0 or valign != 0) and ent.dxf.hasattr("align_point"):
            ap = ent.dxf.align_point
            ap_xy = (float(ap.x), float(ap.y))
            if not pts or (abs(ap_xy[0] - pts[0][0]) > 1e-6 or abs(ap_xy[1] - pts[0][1]) > 1e-6):
                pts.append(ap_xy)
    return pts


def get_text_anchor_xy(ent) -> tuple[float, float]:
    """返回文字主锚点（居中/对齐 TEXT 优先 align_point，其余取 insert）。"""
    pts = get_text_candidate_points(ent)
    if not pts:
        return (0.0, 0.0)
    if len(pts) >= 2:
        return pts[1]
    return pts[0]


def is_grid_line_layer(layer_name: str) -> bool:
    """判定是否为轴线几何图层（自动解码 MIF 转义，排除文字/标注/轴标/尺寸图层）。"""
    dec = decode_layer_name(layer_name)
    u = dec.upper()
    has_grid = any(k in u for k in ("GRID", "AXIS", "DOTE")) or ("轴网" in dec) or ("轴线" in dec)
    if not has_grid:
        return False
    return (
        not any(skip in u for skip in ("NOTE", "TEXT", "DIM", "IDEN"))
        and ("轴标" not in dec)
        and ("尺寸" not in dec)
        and ("标注" not in dec)
    )


def is_grid_bubble_layer(layer_name: str) -> bool:
    """判定是否为轴号气泡（圆圈/文字/属性块）相关图层（自动解码 MIF 转义）。"""
    dec = decode_layer_name(layer_name)
    u = dec.upper()
    return (
        any(k in u for k in ("GRID", "AXIS", "DOTE", "IDEN"))
        or u == "DIMEN"
        or u.endswith(("_DIMEN", "-DIMEN"))
        or ("轴" in dec)
    )


def block_contains_grid(doc, block_name: str, cache: dict[str, bool], _depth: int = 0, _max_depth: int = 3) -> bool:
    """带缓存递归检查指定块定义是否包含轴网图元（块名含关键词、含 ≥3 个轴网图层图元，或子块含轴网）。"""
    if block_name in cache:
        return cache[block_name]
    dec_name = decode_layer_name(block_name)
    upper_name = dec_name.upper()
    if any(k in upper_name for k in ("AXIS", "GRID")) or ("轴" in dec_name):
        cache[block_name] = True
        return True
    try:
        blk = doc.blocks.get(block_name)
    except Exception:
        cache[block_name] = False
        return False
    if blk is None:
        cache[block_name] = False
        return False
    grid_lines = 0
    grid_count = 0
    child_blocks: list[str] = []
    for ent in blk:
        et = ent.dxftype()
        ly = ent.dxf.layer
        if is_grid_line_layer(ly):
            grid_lines += 1
            grid_count += 1
        elif is_grid_bubble_layer(ly):
            grid_count += 1
        elif et == "INSERT" and _depth < _max_depth:
            sub_name = str(ent.dxf.get("name", "") or "")
            if sub_name and sub_name != block_name:
                child_blocks.append(sub_name)
        if grid_lines >= 1 and grid_count >= 3:
            cache[block_name] = True
            return True
    if _depth < _max_depth:
        # 防止互递归环：先占位 False
        cache[block_name] = False
        for sub_name in child_blocks:
            if block_contains_grid(doc, sub_name, cache, _depth + 1, _max_depth):
                cache[block_name] = True
                return True
    cache[block_name] = False
    return False


def iter_grid_entities(doc, max_depth: int = 3) -> Iterator:
    """
    安全遍历模型空间及轴网块内部的虚拟实体。

    约定：
    - 遇到含轴网图元的 INSERT 时，先产出 INSERT 本身（兼容带 attribs 的属性轴号块），
      再在深度允许范围内递归产出其 virtual_entities()；
    - 异常或无效图块自动跳过，绝不中断主流程；
    - 同一文档对象上按 (max_depth) 缓存展开结果：轴网提取会对同一张结构图按视图
      重复调用，重复展开嵌套块是主要耗时来源。缓存挂在文档对象上，文档释放即回收。
    """
    cache_attr = "_cad2bim_grid_entity_cache"
    cached = getattr(doc, cache_attr, None)
    if cached is not None and cached[0] == max_depth:
        return iter(cached[1])

    block_cache: dict[str, bool] = {}

    def _relevant(ent) -> bool:
        et = ent.dxftype()
        ly = ent.dxf.layer
        if et in ("LINE", "LWPOLYLINE"):
            return is_grid_line_layer(ly)
        if et == "CIRCLE":
            return is_grid_bubble_layer(ly)
        # 文字/多行文字用于轴号；INSERT 用于属性轴号块与图框；其余 DIMENSION/HATCH/ARC 等
        # 对轴网提取无用，展开后直接丢弃（004 结构图可少遍历约 3/4 图元）。
        return et in ("TEXT", "MTEXT", "INSERT")

    def _walk(entities, depth: int) -> Iterator:
        for ent in entities:
            if not _relevant(ent):
                continue
            if ent.dxftype() == "INSERT":
                yield ent
                if depth < max_depth:
                    blk_name = ent.dxf.get("name", "")
                    if blk_name and block_contains_grid(doc, blk_name, block_cache):
                        try:
                            children = list(ent.virtual_entities())
                        except Exception:
                            continue
                        yield from _walk(children, depth + 1)
            else:
                yield ent

    flattened = list(_walk(doc.modelspace(), 0))
    try:
        setattr(doc, cache_attr, (max_depth, flattened))
    except Exception:
        pass
    return iter(flattened)


def _clean_handle_token(val) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in {"none", "null"}:
        return None
    return s


def _resolve_virtual_handle(ent, insert_path: tuple[str, ...] = ()) -> str | None:
    """从虚拟图元自身、源块图元（source_of_copy）、父级块引用或 insert_path 解析真实 DXF 句柄。"""
    cached_h = _clean_handle_token(getattr(ent, "_cad2bim_resolved_handle", None))
    if cached_h is not None:
        return cached_h
    dxf_obj = getattr(ent, "dxf", None)
    if dxf_obj is not None:
        raw_h = _clean_handle_token(dxf_obj.get("handle", None))
        if raw_h is not None:
            return raw_h
    cur = getattr(ent, "source_of_copy", None)
    for _ in range(8):
        if cur is None:
            break
        ch = _clean_handle_token(getattr(cur, "_cad2bim_resolved_handle", None))
        if ch is not None:
            return ch
        cdxf = getattr(cur, "dxf", None)
        if cdxf is not None:
            sh = _clean_handle_token(cdxf.get("handle", None))
            if sh is not None:
                return sh
        cur = getattr(cur, "source_of_copy", None)
    blk_ref = getattr(ent, "source_block_reference", None)
    if blk_ref is not None:
        bh = _clean_handle_token(getattr(blk_ref, "_cad2bim_resolved_handle", None))
        if bh is not None:
            return bh
        bdxf = getattr(blk_ref, "dxf", None)
        if bdxf is not None:
            bh = _clean_handle_token(bdxf.get("handle", None))
            if bh is not None:
                return bh
        bsrc = getattr(blk_ref, "source_of_copy", None)
        if bsrc is not None:
            bsdxf = getattr(bsrc, "dxf", None)
            if bsdxf is not None:
                bh = _clean_handle_token(bsdxf.get("handle", None))
                if bh is not None:
                    return bh
    for ph in reversed(getattr(ent, "_cad2bim_insert_path", None) or ()):
        tok = _clean_handle_token(ph)
        if tok is not None:
            return tok
    for ph in reversed(insert_path or ()):
        tok = _clean_handle_token(ph)
        if tok is not None:
            return tok
    return None


def resolve_entity_handle_and_path(
    ent,
    insert_path: tuple[str, ...] = (),
) -> tuple[str | None, list[str]]:
    """
    统一解析普通图元或嵌套块虚拟图元的有效 DXF 句柄与父级 INSERT 路径。

    查找优先级：
    `_cad2bim_resolved_handle` -> `ent.dxf.get("handle")` -> `_resolve_virtual_handle(ent, eff_path)`。
    """
    stored = [
        tok
        for tok in (_clean_handle_token(p) for p in (getattr(ent, "_cad2bim_insert_path", None) or ()))
        if tok is not None
    ]
    passed = [tok for tok in (_clean_handle_token(p) for p in (insert_path or ())) if tok is not None]
    if passed and stored:
        if stored[: len(passed)] == passed:
            eff_path = list(stored)
        elif passed[: len(stored)] == stored:
            eff_path = list(passed)
        else:
            eff_path = list(passed) + [p for p in stored if p not in passed]
    else:
        eff_path = list(passed or stored)

    if not eff_path:
        blk_ref = getattr(ent, "source_block_reference", None)
        if blk_ref is not None:
            bh = _clean_handle_token(getattr(blk_ref, "_cad2bim_resolved_handle", None))
            if bh is None:
                bdxf = getattr(blk_ref, "dxf", None)
                if bdxf is not None:
                    bh = _clean_handle_token(bdxf.get("handle", None))
            if bh is not None:
                eff_path = [bh]

    resolved_h = _clean_handle_token(getattr(ent, "_cad2bim_resolved_handle", None))
    if resolved_h is None:
        dxf_obj = getattr(ent, "dxf", None)
        if dxf_obj is not None:
            resolved_h = _clean_handle_token(dxf_obj.get("handle", None))
    if resolved_h is None:
        resolved_h = _resolve_virtual_handle(ent, tuple(eff_path))
    return resolved_h, eff_path


def get_effective_handle(
    ent,
    fallback_handles: tuple[str, ...] | list[str] = (),
) -> str | None:
    """
    获取图元有效句柄；若图元本身与虚拟块溯源链均无有效句柄，则回退取 `fallback_handles` 中首个非空句柄。
    """
    resolved_h, _ = resolve_entity_handle_and_path(ent)
    if resolved_h is not None:
        return resolved_h
    for fh in fallback_handles or ():
        tok = _clean_handle_token(fh)
        if tok is not None:
            return tok
    return None


def iter_filtered_entities(
    doc,
    layer_pred,
    max_depth: int = 2,
    min_hits: int = 2,
) -> Iterator:
    """
    安全遍历模型空间，仅展开确实包含目标图层几何图元的 INSERT 块（带缓存）。
    支持块内 `layer == "0"` 子图元继承父级 `INSERT` 图层（借鉴 P04 展开规则）。
    绝不展开无关家具/植物块，避免大图性能退化。
    """
    cache: dict[tuple[str, bool], bool] = {}

    def _block_matches(block_name: str, depth: int, inherited_match: bool = False) -> bool:
        key = (block_name, inherited_match)
        if key in cache:
            return cache[key]
        try:
            blk = doc.blocks.get(block_name)
        except Exception:
            cache[key] = False
            return False
        if blk is None:
            cache[key] = False
            return False
        hits = 0
        for ent in blk:
            et = ent.dxftype()
            if et in ("LINE", "LWPOLYLINE", "SOLID", "HATCH"):
                ent_ly = ent.dxf.layer
                if layer_pred(ent_ly) or (ent_ly == "0" and inherited_match):
                    hits += 1
                    if hits >= min_hits:
                        cache[key] = True
                        return True
            elif et == "INSERT" and depth < max_depth:
                sub_name = ent.dxf.get("name", "")
                sub_ly = ent.dxf.layer
                sub_inh = layer_pred(sub_ly) or (sub_ly == "0" and inherited_match)
                if sub_name and sub_name != block_name and _block_matches(sub_name, depth + 1, sub_inh):
                    cache[key] = True
                    return True
        cache[key] = False
        return False

    def _attach_virtual_provenance(ent, insert_path: tuple[str, ...]) -> str | None:
        resolved_h, eff_path = resolve_entity_handle_and_path(ent, insert_path)
        if resolved_h is not None:
            try:
                setattr(ent, "_cad2bim_resolved_handle", resolved_h)
            except Exception:
                pass
            if ent.dxf.get("handle", None) is None:
                try:
                    ent.dxf.handle = resolved_h
                except Exception:
                    pass
        if eff_path:
            try:
                setattr(ent, "_cad2bim_insert_path", eff_path)
            except Exception:
                pass
        return resolved_h

    def _walk(entities, depth: int, inherited_layer: str | None = None, insert_path: tuple[str, ...] = ()) -> Iterator:
        for ent in entities:
            et = ent.dxftype()
            ent_ly = ent.dxf.layer
            eff_ly = inherited_layer if (inherited_layer and ent_ly == "0") else ent_ly
            if et == "INSERT":
                if depth > 0:
                    ins_tok = _attach_virtual_provenance(ent, insert_path)
                else:
                    ins_tok = _clean_handle_token(ent.dxf.get("handle", None))
                if layer_pred(eff_ly):
                    yield ent
                if depth < max_depth:
                    blk_name = ent.dxf.get("name", "")
                    if blk_name and _block_matches(blk_name, depth + 1, bool(layer_pred(eff_ly))):
                        try:
                            children = list(ent.virtual_entities())
                        except Exception:
                            continue
                        next_path = (
                            (*insert_path, ins_tok)
                            if (ins_tok and (not insert_path or insert_path[-1] != ins_tok))
                            else insert_path
                        )
                        yield from _walk(children, depth + 1, eff_ly, next_path)
            else:
                if layer_pred(eff_ly):
                    if depth > 0:
                        if ent_ly == "0" and inherited_layer and ent_ly != eff_ly:
                            try:
                                ent.dxf.layer = eff_ly
                            except Exception:
                                pass
                        _attach_virtual_provenance(ent, insert_path)
                    yield ent

    yield from _walk(doc.modelspace(), 0, None, ())

