"""P11–P13 实图结构构件的统一显式读取。只读已放行且显式绑定的批次，排除 TEST 与异题分组，不重新识别图纸。"""

import json

from cad2bim.geo.column_sections import require
from cad2bim.geo.compare import STRUCTURE, collect_structure_expected
from cad2bim.geo.merge import build_structure_components

CATEGORIES = STRUCTURE
NAMES = {
    "column": "柱",
    "beam": "梁",
    "slab": "板",
    "foundation": "基础",
    "roof": "屋面",
}


def normalize(value):
    if value is None:
        return []
    if isinstance(value, str):
        return json.loads(value)
    return value


def load(p11=None, p12=None, p13=None, case_key="sample:001", *, p07_path=None):
    """按显式绑定的 P11/P12/P13 批次读取实图结构构件，保留洞口、柱偏心、屋面三角网与 IFC 分类。"""
    require(
        p11 is not None and p12 is not None and p13 is not None,
        "必须显式绑定 P11/P12/P13 批次，禁止按最新时间选批",
    )
    pack = collect_structure_expected(
        p11,
        p12,
        p13,
        case_key,
        p07_path=p07_path,
    )
    rows = build_structure_components(pack["items"])
    for row in rows:
        row["source_element_id"] = row["component_id"]
    p13_paths = [src["path"] for src in pack["sources"] if src["module"] == "P13"]
    p11_path = next((src["path"] for src in pack["sources"] if src["module"] == "P11"), "")
    p12_path = next((src["path"] for src in pack["sources"] if src["module"] == "P12"), "")
    meta_sources = dict(
        case_key=pack["case_key"],
        p07=pack["p07"],
        p11=p11_path,
        p12=p12_path,
        p13=p13_paths,
        p11_dir=str(p11),
        p12_dir=str(p12),
        p13_dir=str(p13),
        sources=pack["sources"],
        excluded_groups=pack["excluded_groups"],
        lineage_notes=pack["lineage_notes"],
    )
    return rows, meta_sources


def counts(rows):
    result = {key: 0 for key in CATEGORIES}
    for row in rows:
        cat = row["category"]
        if cat in result:
            result[cat] += 1
        else:
            result[cat] = result.get(cat, 0) + 1
    return result
