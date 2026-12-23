"""锁定本轮两处修复的行为契约（防退化）。

对应 RUNBOOK 8.4 / 8.5：
1. 地下室缺 1:1 负标高证据 → **剔除该层并留审计说明**，不再让整题 `return None` 归零；
   但有证据时必须照常建出来（证明这不是简单删功能）。
2. grid cluster fallback 的目录判据必须与图框主路径同口径：**轴网密度优先**，
   轴网密集的"多平面共框"不得整簇丢弃，真目录页仍须丢弃。
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cad2bim.geo import elevation_extractor as ee  # noqa: E402
from cad2bim.views import plan_splitter as ps  # noqa: E402


# ---------------------------------------------------------------- 标高：地下室降级
def _cols(values):
    """构造 verified_cols（与 _extract_verified_columns 输出同形）。"""
    return [{"values": [{"elevation_mm": v, "is_core": True, "tags": []} for v in values]}]


def test_basement_without_evidence_degrades_instead_of_failing(monkeypatch):
    """无负标高证据时：返回可用结果（不是 None），B1 被剔除并给出审计说明。"""
    monkeypatch.setattr(
        ee, "_select_above_ground_sequence",
        lambda cands, target: [c for c in cands if c["elevation_mm"] in (0.0, 3600.0, 7200.0)],
    )
    res, note = ee._build_result_from_columns(
        _cols([0.0, 3600.0, 7200.0]),          # 只有地上证据，没有任何 ≤ -2000 的候选
        ["F1", "F2", "F3"],
        ["B1"],                                 # 却识别出了地下室视图
        source_type="unit_test",
    )
    assert res is not None, "缺地下室证据不得让整题失败（这是 010 归零的直接原因）"
    ids = {e["storey_id"] for e in res}
    assert "B1" not in ids, "无证据的地下室层必须被剔除，不能按猜测标高硬建"
    assert ids >= {"F1", "F2"}, f"地上层要照常输出，实际={ids}"
    assert note and "B1" in note, f"必须留下可审计的剔除说明，实际={note!r}"


def test_basement_with_evidence_is_still_built(monkeypatch):
    """有负标高证据时行为一字不变——证明降级不是把功能删掉。"""
    monkeypatch.setattr(
        ee, "_select_above_ground_sequence",
        lambda cands, target: [c for c in cands if c["elevation_mm"] in (0.0, 3600.0, 7200.0)],
    )
    res, note = ee._build_result_from_columns(
        _cols([-3000.0, 0.0, 3600.0, 7200.0]),
        ["F1", "F2", "F3"],
        ["B1"],
        source_type="unit_test",
    )
    assert res is not None and note is None, f"证据齐备时不应产生剔除说明，实际={note!r}"
    b1 = [e for e in res if e["storey_id"] == "B1"]
    assert len(b1) == 1, "有证据的地下室层必须建出来"
    assert b1[0]["elevation_mm"] == pytest.approx(-3000.0)
    assert b1[0]["source_type"] == "unit_test"


def test_audit_note_is_not_treated_as_a_storey():
    """审计条目 kind 不是 arch_finish，流水线的楼层解析必须忽略它。

    这条是 `pipeline_v01._resolve_storey_elevations` 的过滤契约：
    审计记录要能落盘可查，但绝不能变成一个真实楼层。
    """
    from cad2bim.pipeline_v01 import _resolve_storey_elevations

    elevs = [
        {"storey_id": "F1", "storey_name": "一层", "elevation_mm": 0.0, "kind": "arch_finish"},
        {"storey_id": "F2", "storey_name": "二层", "elevation_mm": 3600.0, "kind": "arch_finish"},
        {"storey_id": "HELD_NO_EVIDENCE", "storey_name": "剔除说明",
         "elevation_mm": 1_006_600.0, "kind": "audit_note"},
    ]
    storeys, m = _resolve_storey_elevations([], elevs)
    ids = [s["storey_id"] for s in storeys]
    assert "HELD_NO_EVIDENCE" not in ids, f"审计条目不得变成楼层，实际={ids}"
    assert ids == ["F1", "F2"]


# ---------------------------------------------------------------- fallback：轴网密度优先
def _mk_title(vid, x, y):
    return {
        "view_id": vid, "storey_ids": [vid], "storey_name": vid,
        "title_text": f"{vid} 平面图", "is_roof": False,
        "layer": "PUB_TEXT", "height": 300.0, "x": x, "y": y,
    }


def _dense_grid():
    """轴网证据密集：横排 5 张平面图（标题间距 12 m，满足切分器的最小间距前提）。

    注：`_split_multi_plan_frame` 要求任意两标题相距 >= 8000mm，否则按"疑似目录表"拒切；
    真目录页的图名本来就是密排的，所以测试数据必须按真实横排 layout 造。
    """
    pts = [(float(x), float(y)) for x in range(0, 54000, 6000) for y in range(-18000, 24000, 6000)]
    circles = [(float(x), 20000.0) for x in range(0, 54000, 6000)]
    return pts, circles


def test_fallback_keeps_dense_multi_plan_cluster():
    """≥4 个标题 + 轴网密集 = 多平面共框，不得整簇丢弃（010 就死在这里）。"""
    pts, circles = _dense_grid()
    titles = [_mk_title(f"F{i}", 0.0 + (i - 1) * 12000.0, -24000.0) for i in range(1, 6)]
    out = ps._detect_views_by_grid_clusters(pts, circles, titles, [], "arch", min_grid_lines=4)
    assert out, "轴网密集的共框簇被整簇丢弃 —— 8.4 的漏改判据又回来了"
    assert len(out) >= 4, f"横排 5 张图应切出多个视图，实际={sorted(out)}"


def test_fallback_still_drops_sparse_catalog_page():
    """真目录页：标题按正常间距排列但框内几乎没有轴网证据，必须仍然丢弃。

    这里刻意让标题间距 >= 12 m（通过切分器的间距前提），
    于是"能否留下"完全由**轴网密度**决定——正是本次判据要守的语义。
    """
    pts = [(0.0, 0.0), (120.0, 120.0), (240.0, 240.0), (360.0, 360.0)]  # 勉强成簇但无轴网
    titles = [_mk_title(f"F{i}", (i - 1) * 12000.0, -24000.0) for i in range(1, 6)]
    out = ps._detect_views_by_grid_clusters(pts, [], titles, [], "arch", min_grid_lines=4)
    assert not out, "目录页判据被放宽过头了：图签页会被当成平面图"
