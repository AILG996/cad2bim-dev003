# -*- coding: utf-8 -*-
"""`iter_filtered_entities` 展开结果缓存的合成契约。

为什么这批测试重要：它锁的不只是"快"，更是**复用边界**——
`cache_key` 是按语义人工分配的，给错 key 会让调用方静默拿到别的谓词的展开集。
所以除了正例，这里还专门写了一条**误用同一 key 就会串味**的反例，把这个陷阱钉成可执行文档。
"""

from __future__ import annotations

import ezdxf
import pytest

from cad2bim.views import dxf_utils as du


def _doc() -> "ezdxf.document.Drawing":
    """模型空间一条 BEAM 线 + 一个引用块的 INSERT；块内 layer 0 有两条梁线、一条别的层。"""
    doc = ezdxf.new("R2010", setup=True)
    ms = doc.modelspace()
    ms.add_line((0, 0), (1000, 0), dxfattribs={"layer": "BEAM_MAIN"})
    ms.add_line((0, 0), (500, 0), dxfattribs={"layer": "COLUMN_MAIN"})
    blk = doc.blocks.new("BEAMBLOCK")
    blk.add_line((0, 0), (200, 0), dxfattribs={"layer": "0"})
    blk.add_line((0, 10), (220, 10), dxfattribs={"layer": "0"})
    blk.add_line((0, 20), (220, 20), dxfattribs={"layer": "TEXT_LY"})
    ms.add_blockref("BEAMBLOCK", (0, 0), dxfattribs={"layer": "BEAM_MAIN"})
    return doc


def _beam(layer: str) -> bool:
    u = layer.upper()
    return "BEAM" in u or "梁" in layer


def _col(layer: str) -> bool:
    return "COLUMN" in layer.upper() or "柱" in layer


def setup_function():
    du.reset_filtered_cache_stats()
    du.FILTERED_CACHE_ENABLED = True


def teardown_function():
    du.FILTERED_CACHE_ENABLED = True


def test_cache_key_reuses_expansion():
    doc = _doc()
    first = list(du.iter_filtered_entities(doc, _beam, cache_key="beam"))
    st_after_first = du.filtered_cache_stats()
    second = list(du.iter_filtered_entities(doc, _beam, cache_key="beam"))
    st_after_second = du.filtered_cache_stats()

    assert first and len(first) == len(second)
    assert [e.dxftype() for e in first] == [e.dxftype() for e in second]
    assert st_after_first == {"hits": 0, "stored": 1}
    assert st_after_second["hits"] == 1 and st_after_second["stored"] == 1


def test_distinct_keys_do_not_pollute_each_other():
    doc = _doc()
    beams = list(du.iter_filtered_entities(doc, _beam, cache_key="beam"))
    cols = list(du.iter_filtered_entities(doc, _col, cache_key="col"))
    assert {e.dxf.layer for e in beams} != {e.dxf.layer for e in cols}
    assert any("BEAM" in e.dxf.layer for e in beams)
    assert any("COLUMN" in e.dxf.layer for e in cols)
    assert du.filtered_cache_stats()["stored"] == 2


def test_wrong_shared_key_would_leak_other_predicate():
    """反例（可执行警示）：两条语义不同的谓词共用一个 key，第二次就会拿到第一次的展开集。

    这就是 `cache_key` 必须按语义分配的证明——不是理论风险，是必然发生。
    """
    doc = _doc()
    beams = list(du.iter_filtered_entities(doc, _beam, cache_key="MISUSED"))
    leaked = list(du.iter_filtered_entities(doc, _col, cache_key="MISUSED"))
    assert [e.dxf.layer for e in leaked] == [e.dxf.layer for e in beams]
    assert not any("COLUMN" in e.dxf.layer for e in leaked), "反例本身失效：缓存没起作用"


def test_without_cache_key_nothing_is_stored():
    doc = _doc()
    a = list(du.iter_filtered_entities(doc, _beam))
    b = list(du.iter_filtered_entities(doc, _beam))
    st = du.filtered_cache_stats()
    assert [e.dxftype() for e in a] == [e.dxftype() for e in b]
    assert st == {"hits": 0, "stored": 0}
    assert getattr(doc, "_cad2bim_filtered_entities_cache", None) in (None, {})


def test_kill_switch_keeps_results_and_disables_reuse():
    doc = _doc()
    on = list(du.iter_filtered_entities(doc, _beam, cache_key="beam"))
    du.FILTERED_CACHE_ENABLED = False
    du.reset_filtered_cache_stats()
    off = list(du.iter_filtered_entities(doc, _beam, cache_key="beam"))
    du.FILTERED_CACHE_ENABLED = True
    assert [e.dxftype() for e in on] == [e.dxftype() for e in off]
    assert du.filtered_cache_stats() == {"hits": 0, "stored": 0}


def test_depth_and_min_hits_are_part_of_the_cache_identity():
    """同 key 但 max_depth/min_hits 不同必须分开缓存，否则拿到的是另一种展开深度的结果。"""
    doc = _doc()
    shallow = list(du.iter_filtered_entities(doc, _beam, max_depth=1, cache_key="beam"))
    deep = list(du.iter_filtered_entities(doc, _beam, max_depth=3, cache_key="beam"))
    assert du.filtered_cache_stats()["stored"] == 2
    assert len(shallow) <= len(deep)


def test_returned_iterator_is_a_fresh_shallow_copy():
    """调用方 list() 出去不会把缓存列表本身交出去（防止外部 append 污染缓存）。"""
    doc = _doc()
    a = list(du.iter_filtered_entities(doc, _beam, cache_key="beam"))
    n = len(a)
    a.append("POLLUTION")
    b = list(du.iter_filtered_entities(doc, _beam, cache_key="beam"))
    assert len(b) == n and "POLLUTION" not in b
