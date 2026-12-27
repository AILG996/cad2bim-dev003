# -*- coding: utf-8 -*-
"""本轮质量整改的可执行契约（全部为合成数据，任何机器都可真跑，不读 artifacts/）。

锁住四件事：
1. 批次与题号/层号解析：显式优先、唯一才自动、歧义必报错——防止「忘传参数就静默跑 001/F2」；
2. 轴号块判据的文档级缓存：开与关的判定结果必须逐位相同（只加速，不改判据），且确实发生跨视图复用；
3. 静默异常计数器：可观测但绝不改变控制流；
4. 依赖历史批次产物的测试走 artifact_gate 诚实 skip，而不是 FileNotFoundError。
"""

from __future__ import annotations

import inspect
from pathlib import Path

import ezdxf
import pytest

from cad2bim import p11, p25
from cad2bim.io import runs
from cad2bim.obs import counters
from cad2bim.views import dxf_utils as du


# ---------------------------------------------------------------- 1. 批次/题号解析


def test_latest_run_dir_picks_newest_valid_batch(tmp_path):
    for name in ("20261220-101010-000001", "20261222-090909-000002", "not-a-run"):
        d = tmp_path / "p07" / "sample" / name
        d.mkdir(parents=True)
        (d / "report.json").write_text("{}", "utf-8")
    # 时间戳合法但没有 report.json 的目录不得被选中
    empty = tmp_path / "p07" / "sample" / "20261231-235959-999999"
    empty.mkdir(parents=True)
    got = runs.latest_run_dir("p07", "sample", root=tmp_path)
    assert got is not None and got.name == "20261222-090909-000002"


def test_latest_report_without_batch_raises_actionable(tmp_path):
    with pytest.raises(ValueError, match="未找到"):
        runs.latest_report("p07", "sample", root=tmp_path)


def test_pick_rejects_unknown_and_ambiguous():
    assert runs.pick("003", ["001", "003"], "题号 cid", "test") == "003"
    with pytest.raises(ValueError, match="不在可用集合"):
        runs.pick("009", ["001", "003"], "题号 cid", "test")
    with pytest.raises(ValueError, match="请显式指定"):
        runs.pick(None, ["001", "003"], "题号 cid", "test")
    # 唯一候选才允许自动推断
    assert runs.pick(None, ["002"], "题号 cid", "test") == "002"
    with pytest.raises(ValueError, match="候选为空"):
        runs.pick(None, [], "层号 sid", "test")


def test_case_and_storey_id_extraction_ignore_junk():
    meta = {
        "pack_id": "sample",
        "complete_cases": ["sample:001", "sample:002", "other:003", "novalue", 7],
    }
    assert runs.case_ids_from_report_meta(meta) == ["001", "002"]
    elev = {"floors": [{"storey_id": "F1"}, {"storey_id": "F2"}, {"storey_id": "F2"}, {"storey_id": "XX"}, {}]}
    assert runs.storey_ids_from_elevations(elev) == ["F1", "F2"]


@pytest.mark.parametrize("module", [p11, p25])
def test_no_silent_default_case_id(module):
    """默认参数不得再写死某题某层：省略即走解析，且解析不出来会报错。"""
    sig = inspect.signature(module.process)
    assert sig.parameters["cid"].default is None, f"{module.__name__} 仍有静默 cid 默认值"
    if "sid" in sig.parameters:
        assert sig.parameters["sid"].default is None, f"{module.__name__} 仍有静默 sid 默认值"


def test_p11_resolve_ids_reports_ambiguity(tmp_path):
    rep = tmp_path / "run" / "report.json"
    rep.parent.mkdir(parents=True)
    rep.write_text('{"pack_id":"sample","complete_cases":["sample:001","sample:002"]}', "utf-8")
    with pytest.raises(ValueError, match="题号 cid 有 2 个候选"):
        p11._resolve_ids(rep, None, None)


# ---------------------------------------------------------------- 2. 文档级块缓存


def _make_doc():
    """造一张含天正风格轴号块的图：块名无 AXIS/GRID 关键词，只能靠结构判据认出。"""
    doc = ezdxf.new("R2010", setup=True)
    blk = doc.blocks.new("QJ9K2")
    blk.add_circle(center=(0, 0), radius=400)
    for i, lbl in enumerate(("1", "2", "A")):
        blk.add_text(lbl, dxfattribs={"insert": (i * 100, 0), "height": 350})
    blk2 = doc.blocks.new("FURN_DESK")
    blk2.add_line((0, 0), (100, 100))
    ms = doc.modelspace()
    ms.add_blockref("QJ9K2", (0, 0))
    ms.add_blockref("FURN_DESK", (500, 0))
    return doc


def test_doc_block_cache_identical_and_reused():
    doc = _make_doc()
    names = ["QJ9K2", "FURN_DESK"] * 6  # 模拟同一张图上 6 个视图重复判定

    du.DOC_BLOCK_CACHE_ENABLED = False
    du.reset_block_cache_stats()
    cold = [du.block_has_axis_bubble_geometry(doc, n, {}) for n in names]

    # 换新 doc 对象，避免上一轮的文档级缓存影响基线
    doc2 = _make_doc()
    du.DOC_BLOCK_CACHE_ENABLED = True
    du.reset_block_cache_stats()
    warm = [du.block_has_axis_bubble_geometry(doc2, n) for n in names]
    stats = du.block_cache_stats()
    du.DOC_BLOCK_CACHE_ENABLED = True

    assert cold == warm, "文档级缓存改变了判据结果"
    assert warm[0] is True and warm[1] is False, "轴号块/家具块的结构判据本身不对"
    assert stats["scans"] == 2, f"不同块名应只真扫一次，实际 scans={stats['scans']}"
    assert stats["doc_hits"] == len(names) - 2, f"跨视图复用未生效：{stats}"


def test_doc_block_cache_can_be_disabled_for_emergency():
    """关掉开关必须回到「只按调用方局部表」的旧行为，作为应急回退通道。"""
    doc = _make_doc()
    du.DOC_BLOCK_CACHE_ENABLED = True
    assert du.block_has_axis_bubble_geometry(doc, "QJ9K2") is True
    du.DOC_BLOCK_CACHE_ENABLED = False
    du.reset_block_cache_stats()
    assert du.block_has_axis_bubble_geometry(doc, "QJ9K2") is True
    assert du.block_cache_stats()["scans"] == 1
    du.DOC_BLOCK_CACHE_ENABLED = True


def test_caller_cache_still_populated():
    """旧调用点传局部 dict 的写法必须继续可用（向后兼容）。"""
    doc = _make_doc()
    local: dict[str, bool] = {}
    assert du.block_has_axis_bubble_geometry(doc, "QJ9K2", local) is True
    assert local.get("axisgeom:QJ9K2") is True


# ---------------------------------------------------------------- 3. 静默异常计数


def test_swallow_counter_is_observable_and_non_intrusive():
    counters.reset()
    counters.note_swallow("unit.a")
    counters.note_swallow("unit.a")
    counters.note_swallow("unit.b")
    snap = counters.snapshot()
    assert snap["total"] == 3 and snap["by_site"] == {"unit.a": 2, "unit.b": 1}
    snap["by_site"]["unit.a"] = 999  # 快照必须是副本，外部改不动内部状态
    assert counters.total() == 3
    assert counters.sites() == ("unit.a", "unit.b")
    counters.reset()
    assert counters.total() == 0


def test_dxf_utils_swallow_sites_are_prefixed():
    """站点命名纪律：`模块.函数`，否则排查时看不出是谁吞的。"""
    src = Path(du.__file__).read_text("utf-8")
    for site in ("dxf_utils.iter_grid_entities.walk", "dxf_utils.iter_filtered_entities.walk#3"):
        assert site in src, f"缺少可观测站点 {site}"


# ---------------------------------------------------------------- 4. 产物守卫


def test_artifact_gate_marks_missing_batch_as_skip():
    from artifact_gate import missing_artifacts

    gone = missing_artifacts(["artifacts/__definitely_not_a_batch__/report.json"])
    assert len(gone) == 1
    assert missing_artifacts([Path(__file__).resolve()]) == []
