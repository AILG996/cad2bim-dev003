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
from cad2bim.obs import counters as _counters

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
                pass  # 刻意静默：图元级异常不可枚举，raise 会让整题失败
                _counters.note_swallow("dxf_utils.decode_dxf_escapes")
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
                    return ""  # 孤立代理项（如 \\U+D83D）直接剔除，防 UTF-8 编码崩溃
                return chr(cp)
            except Exception:
                return ""
        text = _UNICODE_ESCAPE_RE.sub(_uni_sub, text)
    if any(0xD800 <= ord(ch) <= 0xDFFF for ch in text):
        text = "".join(ch for ch in text if not (0xD800 <= ord(ch) <= 0xDFFF))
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


# 轴号标签写法，与 geo/grid_aligner.VALID_AXIS_LABEL_RE 同口径。此处独立定义是
# 为了避免 dxf_utils → geo.grid_aligner 的反向依赖（grid_aligner 已 import 本模块）。
_AXIS_LABEL_RE = re.compile(
    r"^(?:[0-9]{1,2}|[A-Za-z]|[0-9]{1,2}/[0-9A-Za-z]+"
    r"|[A-Za-z]/[0-9A-Za-z]+|[0-9A-Za-z]['\-][0-9A-Za-z]?)$"
)

# 轴号气泡圆半径带（mm）。实测初赛：004 建筑 AXIS 层 r=500（47 个）、
# 004 结构 DIMEN 层 r=400（641 个）、样题轴号圆同量级。
_AXIS_BUBBLE_R_MIN = 150.0
_AXIS_BUBBLE_R_MAX = 600.0


# ---------------------------------------------------------------------------
# 块判定缓存（文档级）
#
# 为什么挂在 doc 上：`grid_aligner._extract_axes_in_view` 每次调用都新建一个局部
# `_axis_block_cache`，而一张结构图会被 9~15 个视图反复取轴 —— 同一个天正轴号块
# （005 `ST_SHEET_xx`、010 `GGH4FG` 这类）被逐图元重扫十几遍。块定义的判定结果
# 只取决于 doc + block_name，与视图无关，因此天然可跨视图复用。
# 生命周期与 `iter_grid_entities` 已有的 `_cad2bim_grid_entity_cache` 一致：
# 挂在文档对象上，文档释放即回收，不会跨图纸串味。
# ---------------------------------------------------------------------------
_BLOCK_CACHE_ATTR = "_cad2bim_block_decision_cache"

# 基准开关：置 False 时退化为「仅调用方局部缓存」的旧行为，用于 A/B 计时。
DOC_BLOCK_CACHE_ENABLED = True

# 可观测性：证明跨视图复用真的发生了（而不是"看起来该快"）。

# 展开结果缓存（iter_filtered_entities）：同一谓词对同一张图只展开一次。
_FILTERED_CACHE_ATTR = "_cad2bim_filtered_entities_cache"
FILTERED_CACHE_ENABLED = True
_FILTERED_STATS = {"hits": 0, "stored": 0}


def filtered_cache_stats() -> dict[str, int]:
    """返回展开结果缓存计数（hits=命中复用次数，stored=实际展开并入库的次数）。"""
    return dict(_FILTERED_STATS)


def reset_filtered_cache_stats() -> None:
    for k in _FILTERED_STATS:
        _FILTERED_STATS[k] = 0
_BLOCK_CACHE_STATS = {"doc_hits": 0, "local_hits": 0, "scans": 0}


def block_cache_stats() -> dict[str, int]:
    """返回块判定缓存计数快照（doc_hits=跨视图命中，scans=真扫过块定义的次数）。"""
    return dict(_BLOCK_CACHE_STATS)


def reset_block_cache_stats() -> None:
    """清零计数，供基准脚本与测试各自独立计量。"""
    for k in _BLOCK_CACHE_STATS:
        _BLOCK_CACHE_STATS[k] = 0


def _doc_block_cache(doc) -> dict[str, bool] | None:
    """取（或首次挂载）文档级块判定缓存；开关关闭或无法挂载时返回 None（无缓存）。"""
    if not DOC_BLOCK_CACHE_ENABLED:
        return None
    cache = getattr(doc, _BLOCK_CACHE_ATTR, None)
    if cache is None:
        cache = {}
        try:
            setattr(doc, _BLOCK_CACHE_ATTR, cache)
        except Exception:  # 极少数 doc 包装对象不允许 setattr：退化为无缓存，不影响正确性
            _note_swallow("dxf_utils.doc_block_cache_attach")
            return None
    return cache


def _cache_result(doc_cache: dict[str, bool] | None, caller_cache, key: str, value: bool) -> bool:
    """把判定结果同时写回文档级缓存与调用方缓存（两者可能是同一个对象）。"""
    if doc_cache is not None:
        doc_cache[key] = value
    if caller_cache is not None and caller_cache is not doc_cache:
        caller_cache[key] = value
    return value


def _lookup(key: str, doc_cache: dict[str, bool] | None, caller_cache) -> bool | None:
    """先查文档级（跨视图复用），再查调用方局部表；命中即返回，未命中返回 None。"""
    if doc_cache is not None and key in doc_cache:
        _BLOCK_CACHE_STATS["doc_hits"] += 1
        return doc_cache[key]
    if caller_cache is not None and caller_cache is not doc_cache and key in caller_cache:
        _BLOCK_CACHE_STATS["local_hits"] += 1
        return caller_cache[key]
    _BLOCK_CACHE_STATS["scans"] += 1
    return None


def _note_swallow(site: str) -> None:
    """静默吞掉异常的可观测计数（见 cad2bim.obs.counters）。"""
    _counters.note_swallow(site)


def block_has_axis_bubble_geometry(doc, block_name: str, cache: dict[str, bool] | None = None) -> bool:
    """几何结构判据：块内同时含「轴号气泡圆」与「≥2 个合法轴号文字」即视为轴号块。

    为什么需要它：`block_contains_grid` 只认块名关键词与轴网图层，而初赛实测把轴号
    装在天正生成块里——010 建筑 `GGH4FG`/`HT5`/`HHFFD`/`3GH4`，005 的 `$0$A$C1121567A`、
    `ST_SHEET_xx`（**005 顶层轴网类图层线段数为 0，轴网 100% 在块内**）。这些块名不含
    AXIS/GRID/轴，判 False 后整块不展开，直接造成 005 `横轴=[]`、010 `竖轴=[]`。

    只放宽「从哪儿取输入」：展开出的实体仍要过 `_relevant` 与调用方的轴号正则、
    气泡圆配对、P07 间距门禁，对齐红线一字未动。

    `cache` 现为可选：不传即完全走文档级缓存；传了也仍会读写文档级缓存，
    调用方的局部表继续有效（向后兼容，行为只增不减）。
    """
    key = f"axisgeom:{block_name}"
    doc_cache = _doc_block_cache(doc)
    hit = _lookup(key, doc_cache, cache)
    if hit is not None:
        return hit
    try:
        blk = doc.blocks.get(block_name)
    except Exception:
        _note_swallow("dxf_utils.axis_bubble_get_block")
        return _cache_result(doc_cache, cache, key, False)
    if blk is None:
        return _cache_result(doc_cache, cache, key, False)
    n_bubble = 0
    n_label = 0
    scanned = 0
    for ent in blk:
        scanned += 1
        if scanned > 2000:
            break
        et = ent.dxftype()
        if et == "CIRCLE":
            try:
                r = float(ent.dxf.radius)
            except Exception:
                _note_swallow("dxf_utils.axis_bubble_radius")
                continue
            if _AXIS_BUBBLE_R_MIN <= r <= _AXIS_BUBBLE_R_MAX:
                n_bubble += 1
        elif et in ("TEXT", "MTEXT", "ATTDEF", "ATTRIB"):
            try:
                raw = ent.dxf.get("text", "") if et != "MTEXT" else ent.text
            except Exception:
                _note_swallow("dxf_utils.axis_bubble_text")
                continue
            if raw and _AXIS_LABEL_RE.match(str(raw).strip()):
                n_label += 1
        if n_bubble >= 1 and n_label >= 2:
            return _cache_result(doc_cache, cache, key, True)
    return _cache_result(doc_cache, cache, key, False)


def block_contains_grid(doc, block_name: str, cache: dict[str, bool] | None = None) -> bool:
    """带缓存检查指定块定义是否包含轴网图元（块名含关键词或含 ≥3 个轴网图层图元）。

    `cache` 可选：省略即只用文档级缓存（推荐，跨视图复用）。传入时调用方表仍被写入，
    旧调用点行为不变。
    """
    doc_cache = _doc_block_cache(doc)
    hit = _lookup(block_name, doc_cache, cache)
    if hit is not None:
        return hit
    dec_name = decode_layer_name(block_name)
    upper_name = dec_name.upper()
    if any(k in upper_name for k in ("AXIS", "GRID")) or ("轴" in dec_name):
        return _cache_result(doc_cache, cache, block_name, True)
    try:
        blk = doc.blocks.get(block_name)
    except Exception:
        _note_swallow("dxf_utils.grid_block_get_block")
        return _cache_result(doc_cache, cache, block_name, False)
    if blk is None:
        return _cache_result(doc_cache, cache, block_name, False)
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
            return _cache_result(doc_cache, cache, block_name, True)
    if block_has_axis_bubble_geometry(doc, block_name, cache if cache is not None else doc_cache):
        return _cache_result(doc_cache, cache, block_name, True)
    return _cache_result(doc_cache, cache, block_name, False)


def iter_grid_entities(doc, max_depth: int = 5) -> Iterator:
    """
    安全遍历模型空间及轴网块内部的虚拟实体。

    约定：
    - 遇到含轴网图元的 INSERT 时，先产出 INSERT 本身（兼容带 attribs 的属性轴号块），
      再在深度允许范围内递归产出其 virtual_entities()；
    - 异常或无效图块自动跳过，绝不中断主流程；
    - 同一文档对象上按 (max_depth) 缓存展开结果：轴网提取会对同一张结构图按视图
      重复调用，重复展开嵌套块是主要耗时来源。缓存挂在文档对象上，文档释放即回收。
    - 块内 `layer == "0"`（BYBLOCK）子图元继承父级 INSERT 图层，与
      `iter_filtered_entities` 保持同一口径（本函数此前缺这一条，导致块内轴号圆
      读到图层 "0" 而被 `is_grid_bubble_layer` 判 False 丢弃）。
    - 默认深度 2 → 5：010 建筑实测轴号块嵌套深度约 5 层。
    """
    cache_attr = "_cad2bim_grid_entity_cache"
    cached = getattr(doc, cache_attr, None)
    if cached is not None and cached[0] == max_depth:
        return iter(cached[1])

    block_cache: dict[str, bool] = {}

    def _relevant(ent, eff_ly: str) -> bool:
        et = ent.dxftype()
        if et in ("LINE", "LWPOLYLINE"):
            return is_grid_line_layer(eff_ly)
        if et == "CIRCLE":
            return is_grid_bubble_layer(eff_ly)
        # 文字/多行文字用于轴号；INSERT 用于属性轴号块与图框；其余 DIMENSION/HATCH/ARC 等
        # 对轴网提取无用，展开后直接丢弃（004 结构图可少遍历约 3/4 图元）。
        # ATTDEF/ATTRIB：004 结构图的 AxisMark 块是 LINE×4 + CIRCLE×1 + ATTDEF×1，
        # 轴号写在属性定义里而非 TEXT，此前该通道完全取不到值。
        return et in ("TEXT", "MTEXT", "INSERT", "ATTDEF", "ATTRIB")

    def _walk(entities, depth: int, inherited_layer: str | None = None) -> Iterator:
        for ent in entities:
            ent_ly = ent.dxf.layer
            eff_ly = inherited_layer if (inherited_layer and ent_ly == "0") else ent_ly
            if not _relevant(ent, eff_ly):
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
                        yield from _walk(children, depth + 1, eff_ly)
            else:
                # 把继承到的具名图层真正写回虚拟实体，使下游按 ent.dxf.layer 判定
                # 的调用方（grid_aligner / struct_splitter 等）无需改动即可受益。
                if depth > 0 and ent_ly == "0" and eff_ly != ent_ly:
                    try:
                        ent.dxf.layer = eff_ly
                    except Exception:
                        pass  # 刻意静默：图元级异常不可枚举，raise 会让整题失败
                        _counters.note_swallow("dxf_utils.iter_grid_entities.walk")
                yield ent

    flattened = list(_walk(doc.modelspace(), 0, None))
    try:
        setattr(doc, cache_attr, (max_depth, flattened))
    except Exception:
        pass  # 刻意静默：图元级异常不可枚举，raise 会让整题失败
        _counters.note_swallow("dxf_utils.iter_grid_entities.walk#2")
    return iter(flattened)


def iter_filtered_entities(
    doc,
    layer_pred,
    max_depth: int = 2,
    min_hits: int = 2,
    *,
    cache_key: str | None = None,
) -> Iterator:
    """
    安全遍历模型空间，仅展开确实包含目标图层几何图元的 INSERT 块（带缓存）。
    支持块内 `layer == "0"` 子图元继承父级 `INSERT` 图层（借鉴 P04 展开规则）。
    绝不展开无关家具/植物块，避免大图性能退化。

    `cache_key`：该 `layer_pred` 的**稳定语义标识**。传了就把整份展开结果按
    `(cache_key, max_depth, min_hits)` 挂到文档对象上复用——同一条 predicate 对同一张图
    只展开一次（001 端到端 profile 显示 `virtual_entities()` 被调 1.19M 次、占 72% 时间，
    其中梁图层在 `struct_splitter` 与 `beam_detector` 各完整展开一遍，两处谓词逐字相同）。

    **纪律：同一个 `cache_key` 必须对应完全相同的图层判定语义。**两处调用只要判定结果对任意
    图层名有一次不同，就绝不能共用 key（例如 `struct_splitter._is_found_layer` 比
    `slab_detector._is_foundation_layer` 多认 `PILE`，就必须分开）。给错 key 会让下游拿到
    别的谓词的展开集，属于静默错判，比慢严重得多。返回的是缓存列表的浅拷贝：实体对象本身
    共享，因此调用方不得就地修改返回实体（本仓库各 detector 只读几何，已核对）。
    """
    ck: tuple[str, int, int] | None = (cache_key, max_depth, min_hits) if cache_key else None
    table: dict | None = None
    if ck is not None and FILTERED_CACHE_ENABLED:
        table = getattr(doc, _FILTERED_CACHE_ATTR, None)
        if table is None:
            table = {}
            try:
                setattr(doc, _FILTERED_CACHE_ATTR, table)
            except Exception:  # doc 包装对象不允许 setattr：退化为无缓存
                _note_swallow("dxf_utils.filtered_cache_attach")
                table = None
        if table is not None:
            hit = table.get(ck)
            if hit is not None:
                _FILTERED_STATS["hits"] += 1
                return iter(list(hit))

    def _impl() -> Iterator:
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
                                    pass  # 刻意静默：图元级异常不可枚举，raise 会让整题失败
                                    _counters.note_swallow("dxf_utils.iter_filtered_entities.walk#3")
                            resolved_h = _resolve_virtual_handle(ent, insert_path)
                            if resolved_h is not None:
                                try:
                                    setattr(ent, "_cad2bim_resolved_handle", resolved_h)
                                except Exception:
                                    pass
                            if resolved_h is not None and ent.dxf.get("handle", None) is None:
                                try:
                                    ent.dxf.handle = resolved_h
                                except Exception:
                                    pass  # 刻意静默：图元级异常不可枚举，raise 会让整题失败
                                    _counters.note_swallow("dxf_utils.iter_filtered_entities.walk#4")
                            if insert_path:
                                try:
                                    setattr(ent, "_cad2bim_insert_path", [h for h in insert_path if h])
                                except Exception:
                                    pass  # 刻意静默：图元级异常不可枚举，raise 会让整题失败
                                    _counters.note_swallow("dxf_utils.iter_filtered_entities.walk#5")
                        yield ent

        yield from _walk(doc.modelspace(), 0, None, ())

    items = list(_impl())
    if ck is not None and FILTERED_CACHE_ENABLED and table is not None:
        table[ck] = items
        _FILTERED_STATS["stored"] += 1
    return iter(items)


# --- 自 dev003-local-full 合并的句柄/图层名助手（原分支专有 API，多个模块 import） ---

def decode_layer_name(layer_name: str) -> str:
    """带 LRU 缓存解码 DXF 图层名/块名中的 AutoCAD MIF（`\\M+5xxxx`）与 Unicode 转义。"""
    if not layer_name:
        return ""
    return decode_dxf_escapes(str(layer_name))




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

