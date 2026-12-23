"""spec 轴距外推兜底（grid_aligner._spec_extrapolate_missing）行为契约。

对应 RUNBOOK 8.7：只允许"题规相对位置 + 落点有网格层长线"双证据补轴，
无证据/撞已知轴一律不补；补全结果供 P07 终审，不放宽任何对齐红线。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cad2bim.geo.grid_aligner import _spec_extrapolate_missing  # noqa: E402

SPEC = {"axis_spacings_mm": [
    {"from_axis": "A", "to_axis": "B", "distance_mm": 8500.0},
    {"from_axis": "B", "to_axis": "C", "distance_mm": 8500.0},
]}


def test_single_line_evidence_fills_missing_axis():
    h = {"A": -58387.0}
    added = _spec_extrapolate_missing(["B"], {}, h, SPEC, [], [-58387.0, -49887.0])
    assert "B" in added, "落点有一条网格层长线即应补全（端轴常只有一条）"
    assert h["B"] == -49887.0


def test_no_evidence_refuses_to_invent_axis():
    h = {"A": -58387.0}
    added = _spec_extrapolate_missing(["B"], {}, h, SPEC, [], [-58387.0, -61951.0])
    assert not added, "候选落点没有任何长线时严禁凭空造轴（-66887/-49887 均无线）"
    assert "B" not in h


def test_candidate_colliding_known_axis_rejected():
    h = {"A": -58387.0, "E": -49600.0}  # E 距 B 候选 -49887 仅 287mm
    added = _spec_extrapolate_missing(["B"], {}, h, SPEC, [], [-49887.0, -49600.0])
    assert "B" not in h, "与已知轴 ±500mm 内的候选是重复证据，不得冒名 B"


def test_both_sides_pick_most_consistent():
    # 两侧都压着长线：-49887 侧线距 100mm（强），-66887 侧线距 1400mm（弱）
    # 采纳的是**候选位置**（题规标称值），线只作证据——所以 B 应等于 -49887 本身
    h = {"A": -58387.0}
    _spec_extrapolate_missing(["B"], {}, h, SPEC, [], [-49887.0 + 100, -66887.0 + 1400])
    assert h.get("B") == -49887.0, f"应选贴线证据更强的一侧标称位，实际={h.get('B')}"


def test_chain_two_hops():
    h = {"A": -58387.0}
    added = _spec_extrapolate_missing(["B", "C"], {}, h, SPEC, [],
                                      [-58387.0, -49887.0, -41387.0])
    assert added == {"B", "C"}, f"轴距链应能迭代补全，实际={added}"
    assert h["C"] == -41387.0
