"""任务 16 的字段约定与四条单变量验收样本。校验器和查看器共用同一份说明。"""

from copy import deepcopy

CLASSES = {
    "column": ["IfcColumn"],
    "beam": ["IfcBeam"],
    "wall": ["IfcWall"],
    "slab": ["IfcSlab"],
    "footing": ["IfcFooting"],
    "roof": ["IfcRoof"],
    "door": ["IfcDoor"],
    "window": ["IfcWindow"],
    "opening": ["IfcOpeningElement"],
    "curtain_wall": ["IfcCurtainWall"],
    "stair": ["IfcStair", "IfcStairFlight", "IfcSlab"],
    "railing": ["IfcRailing"],
}
SOURCE_TYPES = ["explicit_drawing", "computed", "inferred_ai"]
TEXT = {"type": "string", "pattern": r"\S"}
OPTION = {"type": ["string", "null"], "pattern": r"\S"}
NUMBER = {"type": "number"}
POSITIVE = {"type": "number", "exclusiveMinimum": 0}
XY = {"type": "array", "items": NUMBER, "minItems": 2, "maxItems": 2}
RING = {"type": "array", "items": XY, "minItems": 3}
PROVENANCE: dict[str, dict] = {
    "file": dict(TEXT, title="来源文件"),
    "handle": dict(TEXT, title="原图对象编号"),
    "insert_path": dict(type="array", items=TEXT, title="嵌套图块路径"),
    "view_id": dict(TEXT, title="视图编号"),
    "source_type": dict(enum=SOURCE_TYPES, title="来源类型"),
}
FIELDS: dict[str, dict] = {
    "element_id": dict(TEXT, title="构件编号", description="本批唯一，错误清单和后续模型使用同一编号。"),
    "category": dict(enum=list(CLASSES), title="构件类别", description="例如 column 表示柱，wall 表示墙。"),
    "ifc_class": dict(
        enum=sorted({item for group in CLASSES.values() for item in group}),
        title="IFC 类别",
        description="与构件类别对应，柱用 IfcColumn。",
    ),
    "predefined_type": dict(OPTION, title="细分类别", description="无细分时明确写 null。"),
    "storey_id": dict(TEXT, title="所属楼层", description="楼层编号，不能用标高代替。"),
    "unit": dict(const="mm", title="长度单位", description="毫米。单件或汇总外层须明确声明。"),
    "geometry_type": dict(
        enum=["vertical_extrusion", "opening"],
        title="几何形式",
        description="垂直拉伸或开洞体。其他几何需单独定义检查规则。",
    ),
    "profile_mm": dict(
        RING,
        title="平面轮廓",
        description="全局毫米坐标，按边界顺序列出至少三个不同的二维点。末点可重复首点。",
    ),
    "z_bottom_mm": dict(NUMBER, title="底标高", description="绝对标高，允许 0 和负值，不叠加楼层标高。"),
    "z_top_mm": dict(NUMBER, title="顶标高", description="必须高于底标高，缺失时不推算。"),
    "host_id": dict(
        OPTION, title="宿主编号", description="洞口指向同层墙，门窗指向同层墙或洞口。无宿主时写 null。"
    ),
    "parent_id": dict(OPTION, title="父构件编号", description="本批可追溯的上级构件，无父件时写 null。"),
    "provenance": dict(
        type="object",
        properties=PROVENANCE,
        required=list(PROVENANCE),
        title="来源",
        description="文件、原图对象编号、图块路径、视图和来源类型。无嵌套时路径为 []。",
    ),
    "confidence": dict(
        NUMBER, minimum=0, maximum=1, title="置信度", description="0 到 1，不能代替几何检查。"
    ),
    "warnings": dict(type="array", items=TEXT, title="已有提示", description="保留上游提示，无提示时写 []。"),
}
EXTRA = {
    "holes_mm": dict(
        type="array",
        items=RING,
        title="内部孔洞",
        description="每个孔均为独立闭环，必须严格在外轮廓内，互不相交。",
    ),
    "width_mm": dict(POSITIVE, title="宽度", description="正数，单位毫米。"),
    "thickness_mm": dict(
        POSITIVE, title="厚度", description="正数，单位毫米。模拟柱使用平面截面的另一条边。"
    ),
    "length_mm": dict(POSITIVE, title="长度", description="正数，单位毫米。"),
    "height_mm": dict(POSITIVE, title="高度", description="正数，柱高应与顶底标高差一致。"),
    "host_thickness_mm": dict(POSITIVE, title="宿主厚度", description="给出时必须为正。"),
    "void_profile_mm": dict(RING, title="扣洞轮廓", description="给出时按独立轮廓检查。"),
    "pair_id": dict(TEXT, title="图纸组合编号", description="关联 P07 时可指定同层组合。"),
}
SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "规范构件记录 P08.1",
    "type": "object",
    "required": list(FIELDS),
    "properties": {**FIELDS, **EXTRA},
}
RULES = dict(
    outer_min_mm2=1.0,
    hole_min_mm2=100.0,
    dimension_tolerance_mm=1e-6,
    categories=CLASSES,
    source_types=SOURCE_TYPES,
    unit="mm",
    coordinate_system="题面全局 XY 与绝对标高",
)


def example():
    """编号标识各份副本，除编号之外每个错例只改变一个字段。"""
    column = dict(
        element_id="C-001",
        category="column",
        ifc_class="IfcColumn",
        predefined_type=None,
        storey_id="F1",
        unit="mm",
        geometry_type="vertical_extrusion",
        profile_mm=[[0, 0], [400, 0], [400, 400], [0, 400], [0, 0]],
        width_mm=400,
        thickness_mm=400,
        z_bottom_mm=0,
        z_top_mm=3900,
        host_id=None,
        parent_id=None,
        provenance=dict(
            file="模拟柱.json",
            handle="DEMO-01",
            insert_path=[],
            view_id="DEMO/F1",
            source_type="computed",
            project="P08",
        ),
        confidence=1,
        warnings=[],
    )
    elements = []
    for i in range(1, 5):
        e = deepcopy(column)
        e["element_id"] = f"C-{i:03d}"
        elements.append(e)
    del elements[1]["z_top_mm"]
    elements[2]["thickness_mm"] = -400
    elements[3]["profile_mm"] = [[0, 0], [400, 400], [400, 0], [0, 400], [0, 0]]
    return dict(
        case_id="demo",
        unit="mm",
        elements=elements,
        storeys=[
            dict(storey_id="F1", storey_name="首层", elevation_mm=0),
            dict(storey_id="F2", storey_name="二层", elevation_mm=3900),
        ],
    )
