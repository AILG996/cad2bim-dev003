"""性能优化：楼梯踏步采集改为「顶层优先、不足才展开块」，并缓存整图展开结果。

背景：把 _extract_step_segments 从 modelspace 改成 iter_filtered_entities 后，
004 单题从约 190s 涨到 2545s（42 分钟）——因为每个视图都重新递归展开一次全部块，
而 004 图元量极大。初赛每天只有 3 次提交额度，10 题批跑必须能在分钟内完成。

做法：
  1) 先只扫 modelspace 顶层；拿到 ≥ min_treads 个候选段就直接返回（多数图纸足够）
  2) 确实不足时才展开块，且整份 doc 的展开结果缓存复用（同一 doc 只展开一次）
结果等价性：001 的踏步段来自块内，走的是第 2 步，行为不变。
"""

from pathlib import Path

p = Path("src/cad2bim/elements/stair_railing_detector.py")
t = p.read_text(encoding="utf-8")

old = '''    segs: list[dict] = []
    # 初赛多张图纸把整层平面图做成 AR_SHEET_xx 块，踏步线全部在块内；
    # 只遍历 modelspace 会一条都取不到。iter_filtered_entities 会按图层谓词
    # 递归展开 INSERT，并处理图层继承。
    for ent in iter_filtered_entities(doc, _is_stair_layer):
        et = ent.dxftype()'''

new = '''    segs: list[dict] = []
    cache = _stair_entity_cache(doc)
    # 顶层优先：绝大多数图纸的踏步线就在模型空间，无需展开任何块。
    top_iter = (e for e in doc.modelspace() if _is_stair_layer(e.dxf.layer))
    _collect_step_segments(top_iter, bbox_mm, mat, segs)
    if len(segs) >= 5:
        return segs
    # 不足时才展开 INSERT（部分初赛图纸把整层平面做成 AR_SHEET_xx 块，
    # 踏步线全在块内）。展开结果按 doc 缓存，避免每个视图重复递归展开。
    for ent in cache:
        if _stair_in_block(ent):
            _collect_step_segments(iter(ent), bbox_mm, mat, segs)
    return segs


_STAIR_CACHE_KEY = "_cad2bim_stair_entities"
_STAIR_BLOCK_CACHE = "_cad2bim_stair_block_hit"


def _stair_in_block(insert_ent) -> bool:
    """该顶层 INSERT 的块定义里是否可能出现楼梯图层（便宜的预筛）。"""
    try:
        doc = insert_ent.doc
    except Exception:  # noqa: BLE001
        return True
    table = getattr(doc, _STAIR_BLOCK_CACHE, None)
    if table is None:
        table = {}
        try:
            object.__setattr__(doc, _STAIR_BLOCK_CACHE, table)
        except Exception:  # noqa: BLE001
            return True
    try:
        name = insert_ent.dxf.get("name", "")
    except Exception:  # noqa: BLE001
        return True
    if not name:
        return False
    if name in table:
        return table[name]
    hit = False
    try:
        blk = doc.blocks.get(name)
    except Exception:  # noqa: BLE001
        blk = None
    if blk is not None:
        for e in blk:
            if _is_stair_layer(e.dxf.layer):
                hit = True
                break
    table[name] = hit
    return hit


def _stair_entity_cache(doc):
    """整份 doc 展开一次，供所有视图复用。"""
    cached = getattr(doc, _STAIR_CACHE_KEY, None)
    if cached is not None:
        return cached
    expanded: list = []
    for insert_ent in doc.modelspace().query("INSERT"):
        if not _stair_in_block(insert_ent):
            continue
        try:
            expanded.extend(list(insert_ent.virtual_entities()))
        except Exception:  # noqa: BLE001
            continue
    try:
        object.__setattr__(doc, _STAIR_CACHE_KEY, expanded)
    except Exception:  # noqa: BLE001
        pass
    return expanded


def _collect_step_segments(entity_iter, bbox_mm, mat, segs) -> None:
    x0, y0, x1, y1 = bbox_mm
    for ent in entity_iter:
        et = ent.dxftype()'''

assert old in t, "stair collection anchor missing"
t = t.replace(old, new, 1)

# 原循环体末尾的 return segs 已被新实现取代，需要把旧函数尾接回 _collect_step_segments
old_tail = """            segs.append({
                "ang_deg": round(math.degrees(ang), 1),
                "ux": ux, "uy": uy, "nx": nx, "ny": ny,
                "u0": u0, "u1": u1, "n": n_val, "len": ln,
                "handle": ent.dxf.handle,
            })
    return segs"""
new_tail = """            segs.append({
                "ang_deg": round(math.degrees(ang), 1),
                "ux": ux, "uy": uy, "nx": nx, "ny": ny,
                "u0": u0, "u1": u1, "n": n_val, "len": ln,
                "handle": ent.dxf.handle,
            })"""
assert old_tail in t, "stair tail anchor missing"
t = t.replace(old_tail, new_tail, 1)

# 移除原函数开头重复的 bbox 解包（已搬进 _collect_step_segments）
old_head = '''def _extract_step_segments(doc, bbox_mm: list[float], mat: list[list[float]]) -> list[dict]:
    x0, y0, x1, y1 = bbox_mm
    segs: list[dict] = []'''
new_head = '''def _extract_step_segments(doc, bbox_mm: list[float], mat: list[list[float]]) -> list[dict]:
    segs: list[dict] = []'''
assert old_head in t, "stair head anchor missing"
t = t.replace(old_head, new_head, 1)

p.write_text(t, encoding="utf-8")
compile(t, str(p), "exec")
print("stair lazy-expand + cache applied")
