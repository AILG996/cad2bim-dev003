"""P25 多层结构汇总与校验。严格区分实图证据与待核项，严禁 TEST 混入、严禁 F1 假标高、严禁 RF 整层放行。"""

from collections import Counter
from pathlib import Path
import json

from shapely import Polygon

from cad2bim.geo.column_sections import require

TEST_STOREYS = {"TEST", "T1", "DEMO"}
TEST_SHEETS = {"模拟", "试验"}
TEST_VIEWS = {"测试跨", "分阶手算", "双坡手算"}
OVERLAP_TOL_MM2 = 0.01

CATEGORY_MAP = {
    "column": "column",
    "beam": "beam",
    "slab": "slab",
    "footing": "foundation",
    "foundation": "foundation",
    "roof": "roof",
}


def is_test_record(item):
    sid = str(item.get("storey_id") or "").strip().upper()
    if sid in TEST_STOREYS:
        return True
    raw_id = str(item.get("element_id") or item.get("component_id") or "").strip().upper()
    candidates = [raw_id]
    parts = raw_id.split("-", 2)
    if len(parts) == 3 and parts[0] == "S":
        candidates.append(parts[2])
    if any(cid.startswith(("TEST-", "DEMO-", "GABLE-", "STEP-")) for cid in candidates):
        return True
    prov = item.get("provenance") or {}
    if isinstance(prov, dict):
        fname = str(prov.get("file") or "").strip().lower()
        if fname.endswith("demo.json") or "demo" in Path(fname).name:
            return True
        if str(prov.get("sheet") or "").strip() in TEST_SHEETS:
            return True
        if str(prov.get("view_id") or "").strip() in TEST_VIEWS:
            return True
    return False


def normalize_category(item, group_name=None):
    cat = str(item.get("category") or "").strip().lower()
    predefined = str(item.get("predefined_type") or "").strip().upper()
    ifc_class = str(item.get("ifc_class") or "").strip()
    if cat == "footing" or ifc_class == "IfcFooting" or group_name == "raft":
        return "foundation"
    if (cat == "slab" and predefined == "ROOF") or group_name == "roof":
        return "roof"
    mapped = CATEGORY_MAP.get(cat)
    require(mapped is not None, "未知结构类别 " + str(cat))
    return mapped


def to_component(item, source_path, *, group_name=None):
    """将上游 P11/P12/P13 构件转为全局毫米结构记录，保留原始几何、IFC 类型与来源。"""
    require(not is_test_record(item), f"禁止混入 TEST/模拟构件: {item.get('element_id')}")
    category = normalize_category(item, group_name=group_name)
    eid = item["element_id"]
    z0 = float(item["z_bottom_mm"])
    z1 = float(item["z_top_mm"])
    require(z1 > z0, f"结构标高不合法 {eid}: {z0}..{z1}")
    profile = item.get("profile_mm") or []
    holes = item.get("holes_mm") or []
    if isinstance(profile, str):
        profile = json.loads(profile)
    if isinstance(holes, str):
        holes = json.loads(holes)
    require(len(profile) >= 4, f"结构轮廓点数不足 {eid}")
    geom_type = item.get("geometry_type", "vertical_extrusion")
    record = dict(
        component_id=f"S-{category}-{eid}",
        element_id=eid,
        category=category,
        ifc_class=item["ifc_class"],
        predefined_type=item.get("predefined_type"),
        storey_id=item["storey_id"],
        geometry_type=geom_type,
        profile_mm=profile,
        holes_mm=holes,
        z0_mm=round(z0, 6),
        z1_mm=round(z1, 6),
        parent_id=None,
        warnings=list(item.get("warnings") or []),
        provenance=dict(
            source=str(source_path),
            group=group_name,
            element_id=eid,
            raw=item.get("provenance") or {},
        ),
    )
    if geom_type == "triangulated_mesh":
        verts = item.get("vertices_mm") or []
        faces = item.get("faces") or []
        require(len(verts) >= 4 and len(faces) >= 4, f"网格数据不完整 {eid}")
        record["vertices_mm"] = verts
        record["faces"] = faces
    for key in ("width_mm", "thickness_mm", "height_mm", "length_mm", "offset_mm", "center_mm", "axis_point_mm"):
        if key in item:
            record[key] = item[key]
    return record


def validate_structure(components, floors_meta, rf_status):
    """全面校验多层结构集合：防重号、防 TEST、防 F1 假结构板顶、防 RF 整层放行、防同层梁板重叠。"""
    require(components, "结构构件清单为空")
    ids = [c["component_id"] for c in components]
    require(len(ids) == len(set(ids)), "存在重复结构构件编号")

    for c in components:
        require(not is_test_record(c), "存在 TEST/模拟结构件 " + c["component_id"])
        require(c["z1_mm"] > c["z0_mm"], "标高范围非正 " + c["component_id"])
        require(c.get("parent_id") is None, "结构件不应挂父级 " + c["component_id"])

    # 硬红线 1：严禁用建筑完成面 0 mm 代填 F1 结构板顶
    f1 = next((f for f in floors_meta if f["storey_id"] == "F1"), None)
    require(f1 is not None and f1.get("struct_top_z_mm") is None, "违规：F1 结构板顶被代填，禁止以建筑完成面 0 mm 冒充")

    # 硬红线 2：屋面局部证据原则，不得由 6 片坡屋面推定 RF 整层放行
    require(not rf_status.get("ready_3d", False), "违规：RF 屋面不得由局部坡片推定为整层 ready_3d")

    # 同层梁板平面重叠核查（区分微米级接缝漂移 <= 0.01 mm 与真实贯入重叠 > 0.01 mm）
    overlaps = []
    slivers = []
    by_storey: dict[str, list[dict]] = {}
    for c in components:
        if c["category"] in ("beam", "slab"):
            by_storey.setdefault(c["storey_id"], []).append(c)
    for sid, group in sorted(by_storey.items()):
        shapes = [(c["component_id"], Polygon(c["profile_mm"], c.get("holes_mm") or [])) for c in group]
        for i, (id_a, poly_a) in enumerate(shapes):
            for id_b, poly_b in shapes[:i]:
                inter = poly_a.intersection(poly_b)
                if inter.area > OVERLAP_TOL_MM2:
                    depth = (2.0 * inter.area / inter.length) if inter.length > 0 else inter.area
                    entry = dict(storey_id=sid, a=id_a, b=id_b, area_mm2=round(inter.area, 4), depth_mm=round(depth, 6))
                    if depth <= 0.01:
                        slivers.append(entry)
                    else:
                        overlaps.append(entry)
    require(not overlaps, "同层梁板存在平面重叠: " + str(overlaps[:3]))

    # 柱竖向标高范围汇总与连续性核查
    col_ranges: dict[str, set[tuple[float, float]]] = {}
    for c in components:
        if c["category"] == "column":
            col_ranges.setdefault(c["storey_id"], set()).add((round(c["z0_mm"], 3), round(c["z1_mm"], 3)))
    if "F1" in col_ranges and "F2" in col_ranges:
        f1_tops = {r[1] for r in col_ranges["F1"]}
        f2_bots = {r[0] for r in col_ranges["F2"]}
        require(f1_tops == f2_bots, f"F1 柱顶 {f1_tops} 与 F2 柱底 {f2_bots} 不连续")
    if "F2" in col_ranges and "F3" in col_ranges:
        f2_tops = {r[1] for r in col_ranges["F2"]}
        f3_bots = {r[0] for r in col_ranges["F3"]}
        require(f2_tops == f3_bots, f"F2 柱顶 {f2_tops} 与 F3 柱底 {f3_bots} 不连续")

    return dict(
        total=len(components),
        by_category=dict(Counter(c["category"] for c in components)),
        by_storey=dict(Counter(c["storey_id"] for c in components)),
        column_ranges={k: [list(r) for r in sorted(v)] for k, v in sorted(col_ranges.items())},
        beam_slab_overlaps=len(overlaps),
        sliver_seams=slivers,
    )


def verify_delta(baseline, candidate, *, tol_mm=0.01):
    """错例检测工具：比较两组结构清单的编号集合与包围盒/标高差异，可检出偏移、删件、替换与 TEST 混入。"""
    base_map = {c["component_id"]: c for c in baseline}
    cand_map = {c["component_id"]: c for c in candidate}
    missing = sorted(set(base_map) - set(cand_map))
    extra = sorted(set(cand_map) - set(base_map))
    shifted = []
    tests = [c["component_id"] for c in candidate if is_test_record(c)]
    for cid in sorted(set(base_map) & set(cand_map)):
        a, b = base_map[cid], cand_map[cid]
        dz = max(abs(a["z0_mm"] - b["z0_mm"]), abs(a["z1_mm"] - b["z1_mm"]))
        pa = Polygon(a["profile_mm"]).bounds
        pb = Polygon(b["profile_mm"]).bounds
        dxy = max(abs(x - y) for x, y in zip(pa, pb))
        holes_a = a.get("holes_mm") or []
        holes_b = b.get("holes_mm") or []
        hole_area_a = sum(Polygon(h).area for h in holes_a if len(h) >= 4)
        hole_area_b = sum(Polygon(h).area for h in holes_b if len(h) >= 4)
        hole_changed = (len(holes_a) != len(holes_b)) or (abs(hole_area_a - hole_area_b) > OVERLAP_TOL_MM2)
        mesh_shift = 0.0
        mesh_changed = False
        if a.get("geometry_type") == "triangulated_mesh" or b.get("geometry_type") == "triangulated_mesh":
            va = a.get("vertices_mm") or []
            vb = b.get("vertices_mm") or []
            fa = a.get("faces") or []
            fb = b.get("faces") or []
            if len(va) != len(vb) or len(fa) != len(fb):
                mesh_changed = True
            elif va:
                mesh_shift = max(
                    max(abs(u - v) for u, v in zip(p1, p2))
                    for p1, p2 in zip(va, vb)
                )
        if max(dz, dxy, mesh_shift) > tol_mm or hole_changed or mesh_changed:
            entry = dict(component_id=cid, dxy_mm=round(dxy, 4), dz_mm=round(dz, 4))
            if hole_changed:
                entry["hole_changed"] = True
                entry["hole_area_delta_mm2"] = round(hole_area_b - hole_area_a, 4)
            if mesh_changed or mesh_shift > tol_mm:
                entry["mesh_shift_mm"] = round(mesh_shift, 4)
                entry["mesh_changed"] = mesh_changed
            shifted.append(entry)
    return dict(
        ok=not (missing or extra or shifted or tests),
        missing=missing,
        extra=extra,
        shifted=shifted,
        tests=tests,
    )
