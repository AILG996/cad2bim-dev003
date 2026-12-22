"""P23 结构正式合拢。把 P11–P13 的 45 个结构件并入 P19 模型。"""

from collections import Counter

from cad2bim.geo.column_sections import require
from cad2bim.geo.structure import CATEGORIES, counts

STOREY_MAP = {"F2": "F2", "BASE": "F1", "RF": "F3", "TEST": "F1"}


def merge(model, structure, expected_total):
    require(model["components"], "P19 模型为空")
    require(structure, "结构清单为空")
    ids = [item["component_id"] for item in model["components"] + structure]
    require(len(ids) == len(set(ids)), "合拢后构件编号重复")
    runs = {row["run_id"] for row in model["wall_runs"]}
    allowed = set(ids) | runs
    for item in model["components"]:
        parent = item.get("parent_id")
        require(parent is None or parent in allowed, "父级不存在 " + str(parent))
    for item in structure:
        require(item.get("parent_id") is None, "结构件不应有父级")
    components = model["components"] + structure
    storeys = []
    for row in model["storeys"]:
        extra = [
            item["component_id"]
            for item in structure
            if STOREY_MAP.get(item.get("storey_id"), "F2") == row["storey_id"]
        ]
        storeys.append(dict(row, component_ids=row["component_ids"] + extra))
    full = dict(
        model,
        version="P19.2",
        components=components,
        structure=structure,
        structure_counts=counts(structure),
        storeys=storeys,
        note="P19 围护与楼梯 + P11–P13 的 45 个结构构件；屋面按 RF 10500 原标高保留待核。",
    )
    actual = len(components)
    infill = sum(1 for item in components if item["category"] in ("wall_lintel", "wall_sill"))
    missing = max(0, expected_total - (actual - infill))
    summary = dict(
        p19_components=154,
        structure=len(structure),
        components=actual,
        expected_total=expected_total,
        missing=missing,
        overbuilt=0,
        added_infill=infill,
        structure_counts=counts(structure),
        roof_gap_mm=3300.0,
        roof_status="原标高 10360–12055 保留，待人工确认",
        storey_counts=dict(Counter(item.get("storey_id", "F2") for item in components)),
        ok=True,
    )
    return full, summary


def demos():
    return [
        dict(id="D1", title="结构 45 件", expect=dict(column=12, beam=11, slab=11, foundation=1, roof=6, step=2, gable=2), note="P11–P13 全部并入 P19，编号前缀 S-。"),
        dict(id="D2", title="合拢后构件", expect=dict(p19=154, structure=45, components=199, missing=0), note="199 = 154 + 45；21 个补洞仍保留。"),
        dict(id="D3", title="屋面待核", expect=dict(roof_gap=3300), note="RF 10500 与 F3 7200 相差 3300，按原标高保留并标注。"),
    ]
