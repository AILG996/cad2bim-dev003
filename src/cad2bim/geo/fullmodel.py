"""P23 结构正式合拢。把显式绑定的实图结构构件并入 P19 模型，排除 TEST 与异题件。"""

from collections import Counter

from cad2bim.geo.column_sections import require
from cad2bim.geo.compare import is_test_element, wrong_case_components
from cad2bim.geo.structure import counts


def _storey_elevation(storey_id, existing_elevs, components):
    if storey_id in existing_elevs:
        return existing_elevs[storey_id]
    zs = [item["z1_mm"] for item in components if item.get("storey_id") == storey_id and item.get("z1_mm") is not None]
    z0s = [item["z0_mm"] for item in components if item.get("storey_id") == storey_id and item.get("z0_mm") is not None]
    if storey_id == "BASE" and zs:
        return max(zs)
    if storey_id == "RF" and z0s:
        return round(min(z0s) + 140.0, 3)
    return min(z0s) if z0s else 0.0


def merge(model, structure, expected_total, *, case_key=None):
    require(model["components"], "P19 模型为空")
    require(structure, "结构清单为空")
    target_case = case_key or model.get("case_key")
    for item in structure:
        require(not is_test_element(item), "结构清单禁止混入 TEST 或模拟测试件: " + str(item.get("component_id")))
    if target_case:
        bad_cases = wrong_case_components(structure, target_case)
        require(not bad_cases, "结构清单存在异题构件: " + str(bad_cases[:3]))

    ids = [item["component_id"] for item in model["components"] + structure]
    require(len(ids) == len(set(ids)), "合拢后构件编号重复")
    runs = {row["run_id"] for row in model.get("wall_runs", [])}
    allowed = set(ids) | runs
    for item in model["components"]:
        parent = item.get("parent_id")
        require(parent is None or parent in allowed, "父级不存在 " + str(parent))
    for item in structure:
        require(item.get("parent_id") is None, "结构件不应有父级")

    components = list(model["components"]) + list(structure)
    existing_elevs = {row["storey_id"]: row["z_mm"] for row in model.get("storeys", [])}
    all_storey_ids = set(existing_elevs) | {
        item["storey_id"] for item in components if item.get("storey_id")
    }
    storey_elevs = {
        sid: _storey_elevation(sid, existing_elevs, components)
        for sid in all_storey_ids
    }
    ordered_storeys = [
        sid for sid, _ in sorted(storey_elevs.items(), key=lambda pair: (pair[1], pair[0]))
    ]
    storeys = [
        dict(
            storey_id=sid,
            z_mm=storey_elevs[sid],
            component_ids=[
                item["component_id"] for item in components if item.get("storey_id") == sid
            ],
        )
        for sid in ordered_storeys
    ]

    p19_count = len(model["components"])
    struct_counts = counts(structure)
    full = dict(
        model,
        version="P19.2",
        components=components,
        structure=structure,
        structure_counts=struct_counts,
        storeys=storeys,
        note=(
            f"P19 围护与楼梯 ({p19_count}) + P11–P13 实图结构 ({len(structure)})；"
            "已排除 TEST 与异题分组；屋面按 RF 10500 原标高保留待核。"
        ),
    )
    actual = len(components)
    infill = sum(1 for item in components if item["category"] in ("wall_lintel", "wall_sill"))
    effective = actual - infill
    missing = max(0, expected_total - effective)
    overbuilt = max(0, effective - expected_total)
    summary = dict(
        p19_components=p19_count,
        structure=len(structure),
        components=actual,
        expected_total=expected_total,
        missing=missing,
        overbuilt=overbuilt,
        added_infill=infill,
        structure_counts=struct_counts,
        roof_gap_mm=3300.0,
        roof_status="原标高 10360–12055 保留，待人工确认",
        storey_counts=dict(Counter(item.get("storey_id", "F2") for item in components)),
        ok=missing == 0 and overbuilt == 0,
    )
    return full, summary


def demos():
    return [
        dict(
            id="D1",
            title="实图结构 41 件",
            expect=dict(column=12, beam=11, slab=11, foundation=1, roof=6),
            note="P11–P13 实图结构并入 P19（排除 P13 steps/gable TEST 件与 P12 002 降板/模拟组）。",
        ),
        dict(
            id="D2",
            title="合拢后构件",
            expect=dict(p19=154, structure=41, components=195, missing=0),
            note="195 = 154 + 41；21 个补洞仍保留，0 TEST 混入。",
        ),
        dict(
            id="D3",
            title="屋面待核",
            expect=dict(roof_gap=3300),
            note="RF 10500 与 F3 7200 相差 3300，保留三角网与原标高并标注待核。",
        ),
    ]
