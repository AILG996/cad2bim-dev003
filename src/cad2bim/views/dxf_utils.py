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


def decode_dxf_escapes(text: str) -> str:
    """将 AutoCAD MIF 多字节转义（如 `\\M+5xxxx`）与 Unicode 转义（`\\U+xxxx`）还原为可读字符。"""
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
                return chr(int(m.group(1), 16))
            except Exception:
                return ""
        text = _UNICODE_ESCAPE_RE.sub(_uni_sub, text)
    return text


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
    """判定是否为轴线几何图层（排除文字/标注/轴标/尺寸图层）。"""
    u = layer_name.upper()
    has_grid = any(k in u for k in ("GRID", "AXIS", "DOTE")) or ("轴网" in layer_name) or ("轴线" in layer_name)
    if not has_grid:
        return False
    return not any(
        skip in u for skip in ("NOTE", "TEXT", "DIM", "IDEN")
    ) and ("轴标" not in layer_name) and ("尺寸" not in layer_name)


def is_grid_bubble_layer(layer_name: str) -> bool:
    """判定是否为轴号气泡（圆圈/文字/属性块）相关图层。"""
    u = layer_name.upper()
    return any(k in u for k in ("GRID", "AXIS", "DOTE", "IDEN")) or ("轴" in layer_name)


def block_contains_grid(doc, block_name: str, cache: dict[str, bool]) -> bool:
    """带缓存检查指定块定义是否包含轴网图元（块名含关键词或含 ≥3 个轴网图层图元）。"""
    if block_name in cache:
        return cache[block_name]
    upper_name = block_name.upper()
    if any(k in upper_name for k in ("AXIS", "GRID")) or ("轴" in block_name):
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
    for ent in blk:
        ly = ent.dxf.layer
        if is_grid_line_layer(ly):
            grid_lines += 1
            grid_count += 1
        elif is_grid_bubble_layer(ly):
            grid_count += 1
        if grid_lines >= 1 and grid_count >= 3:
            cache[block_name] = True
            return True
    cache[block_name] = False
    return False


def iter_grid_entities(doc, max_depth: int = 2) -> Iterator:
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

    def _resolve_virtual_handle(ent, insert_path: tuple[str, ...]) -> str | None:
        raw_h = ent.dxf.get("handle", None)
        if raw_h is not None and str(raw_h).strip():
            return str(raw_h).strip()
        src = getattr(ent, "source_of_copy", None)
        if src is not None:
            sh = src.dxf.get("handle", None)
            if sh is not None and str(sh).strip():
                return str(sh).strip()
        blk_ref = getattr(ent, "source_block_reference", None)
        if blk_ref is not None:
            bh = blk_ref.dxf.get("handle", None)
            if bh is not None and str(bh).strip():
                return str(bh).strip()
        for ph in reversed(insert_path):
            if ph:
                return ph
        return None

    def _walk(entities, depth: int, inherited_layer: str | None = None, insert_path: tuple[str, ...] = ()) -> Iterator:
        for ent in entities:
            et = ent.dxftype()
            ent_ly = ent.dxf.layer
            eff_ly = inherited_layer if (inherited_layer and ent_ly == "0") else ent_ly
            if et == "INSERT":
                if layer_pred(eff_ly):
                    yield ent
                if depth < max_depth:
                    blk_name = ent.dxf.get("name", "")
                    if blk_name and _block_matches(blk_name, depth + 1, bool(layer_pred(eff_ly))):
                        try:
                            children = list(ent.virtual_entities())
                        except Exception:
                            continue
                        ins_h = ent.dxf.get("handle", None)
                        ins_tok = str(ins_h).strip() if ins_h is not None and str(ins_h).strip() else ""
                        next_path = (*insert_path, ins_tok) if ins_tok else insert_path
                        yield from _walk(children, depth + 1, eff_ly, next_path)
            else:
                if layer_pred(eff_ly):
                    if depth > 0:
                        if ent_ly == "0" and inherited_layer and ent_ly != eff_ly:
                            try:
                                ent.dxf.layer = eff_ly
                            except Exception:
                                pass
                        resolved_h = _resolve_virtual_handle(ent, insert_path)
                        if resolved_h is not None and ent.dxf.get("handle", None) is None:
                            try:
                                ent.dxf.handle = resolved_h
                            except Exception:
                                pass
                        if insert_path:
                            try:
                                setattr(ent, "_cad2bim_insert_path", [h for h in insert_path if h])
                            except Exception:
                                pass
                    yield ent

    yield from _walk(doc.modelspace(), 0, None, ())

