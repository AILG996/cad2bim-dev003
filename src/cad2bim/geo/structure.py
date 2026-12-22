"""P11–P13 结构构件的统一读取。只读已放行 JSON，不重新识别图纸。"""

from pathlib import Path
import json

from cad2bim.geo.column_sections import require

CATEGORIES = ("column", "beam", "slab", "foundation", "roof", "step", "gable")
NAMES = {
    "column": "柱",
    "beam": "梁",
    "slab": "板",
    "foundation": "基础",
    "roof": "屋面",
    "step": "踏步",
    "gable": "山墙",
}


def latest(pattern, root=Path(".")):
    files = [path for path in Path(root).glob(pattern) if path.is_file()]
    require(files, "缺少结构批次 " + pattern)
    return max(files, key=lambda path: path.parent.parent.name).resolve()


def normalize(value):
    if value is None:
        return []
    if isinstance(value, str):
        return json.loads(value)
    return value


def load(root=Path(".")):
    root = Path(root)
    p11 = latest("artifacts/p11/001/*/batch/parts_columns.json", root)
    p12 = latest("artifacts/p12/*/*/frame/parts.json", root)
    groups = [
        (latest("artifacts/p13/*/*/raft/parts.json", root), "foundation"),
        (latest("artifacts/p13/*/*/roof/parts.json", root), "roof"),
        (latest("artifacts/p13/*/*/steps/parts.json", root), "step"),
        (latest("artifacts/p13/*/*/gable/parts.json", root), "gable"),
    ]
    rows = []
    for path, override in [(p11, None), (p12, None)] + groups:
        data = json.loads(path.read_text("utf8"))
        for item in data["elements"]:
            category = override or item["category"]
            require(category in CATEGORIES, "未知结构类别 " + category)
            profile = normalize(item.get("profile_mm"))
            holes = normalize(item.get("holes_mm"))
            require(len(profile) >= 4, "结构轮廓点数不足 " + item["element_id"])
            require(item["z_top_mm"] > item["z_bottom_mm"], "结构标高不符 " + item["element_id"])
            rows.append(
                dict(
                    component_id="S-" + category + "-" + item["element_id"],
                    category=category,
                    storey_id=item.get("storey_id"),
                    profile_mm=profile,
                    holes_mm=holes,
                    z0_mm=item["z_bottom_mm"],
                    z1_mm=item["z_top_mm"],
                    provenance=dict(source=str(path), element_id=item["element_id"]),
                )
            )
    return rows, dict(p11=str(p11), p12=str(p12), p13=[str(path) for path, _ in groups])


def counts(rows):
    result = {key: 0 for key in CATEGORIES}
    for row in rows:
        result[row["category"]] += 1
    return result
