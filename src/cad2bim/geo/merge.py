"""P19 整楼合并去重。合并墙跑、门窗、幕墙、楼梯与栏杆，并按洞口补洞。"""

from collections import Counter, defaultdict
from math import hypot

from shapely import Polygon, box as shapely_box
import trimesh

from cad2bim.geo.column_sections import require
from cad2bim.geo.compare import STRUCTURE, is_test_element, normalize_structure_category

WALL_TOP_MM = 7200.0
WALL_BOTTOM_MM = 3900.0
TOL = 1.0


def rectangle(start, end, half_depth):
    (x0, y0), (x1, y1) = start, end
    length = hypot(x1 - x0, y1 - y0)
    require(length > 0, "洞口长度为零")
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    nx, ny = -uy, ux
    return [
        [round(x0 - nx * half_depth, 6), round(y0 - ny * half_depth, 6)],
        [round(x1 - nx * half_depth, 6), round(y1 - ny * half_depth, 6)],
        [round(x1 + nx * half_depth, 6), round(y1 + ny * half_depth, 6)],
        [round(x0 + nx * half_depth, 6), round(y0 + ny * half_depth, 6)],
        [round(x0 - nx * half_depth, 6), round(y0 - ny * half_depth, 6)],
    ]


def band_patch(band):
    if band["vertical"]:
        start = [band["plane_mm"], band["u0_mm"]]
        end = [band["plane_mm"], band["u1_mm"]]
    else:
        start = [band["u0_mm"], band["plane_mm"]]
        end = [band["u1_mm"], band["plane_mm"]]
    return rectangle(start, end, band["thickness_mm"] / 2), hypot(
        end[0] - start[0], end[1] - start[1]
    )


def area(profile):
    shape = Polygon(profile)
    require(shape.is_valid and shape.area > 0, "轮廓无效")
    return shape.area


def wall_runs(walls):
    groups = defaultdict(list)
    for wall in walls:
        groups[wall["run_id"]].append(wall)
    runs = []
    for run_id, segments in sorted(groups.items()):
        thickness = max(segment["thickness_mm"] for segment in segments)
        length = sum(segment["length_mm"] for segment in segments)
        runs.append(
            dict(
                run_id=run_id,
                thickness_mm=thickness,
                length_mm=round(length, 3),
                segment_ids=[segment["id"] for segment in segments],
                profile_mm=[point for segment in segments for point in segment["profile_mm"]],
                z0_mm=WALL_BOTTOM_MM,
                z1_mm=WALL_TOP_MM,
            )
        )
    return runs


def opening_band(opening, bands):
    for band in bands:
        if opening["gap_id"] in band["gap_ids"]:
            return band
    return None


def infill_parts(openings, bands, runs):
    runs_by_id = {run["run_id"]: run for run in runs}
    parts = []
    decisions = []
    for opening in openings:
        if opening["category"] not in ("door", "window"):
            continue
        band = opening_band(opening, bands)
        run = runs_by_id.get(opening["host_run_id"])
        require(run is not None, "洞口的墙跑不存在 " + opening["opening_id"])
        assert run is not None
        half = opening["wall_thickness_mm"] / 2
        profile = rectangle(opening["start_mm"], opening["end_mm"], half)
        width = hypot(
            opening["end_mm"][0] - opening["start_mm"][0],
            opening["end_mm"][1] - opening["start_mm"][1],
        )
        bottom = band["z1_mm"] if band is not None else opening["z_top_mm"]
        if WALL_TOP_MM - bottom > TOL:
            parts.append(
                dict(
                    part_id="WL-" + opening["opening_id"],
                    kind="lintel",
                    run_id=run["run_id"],
                    host_wall_id=opening["host_wall_id"],
                    opening_id=opening["opening_id"],
                    profile_mm=profile,
                    width_mm=round(width, 3),
                    height_mm=round(WALL_TOP_MM - bottom, 3),
                    z0_mm=round(bottom, 3),
                    z1_mm=WALL_TOP_MM,
                    area_m2=round(area(profile) / 1_000_000, 6),
                    volume_m3=round(area(profile) * (WALL_TOP_MM - bottom) / 1_000_000_000, 6),
                )
            )
        if opening["category"] == "window" and opening["sill_mm"] and opening["sill_mm"] > 0:
            top = opening["z_bottom_mm"]
            if top - WALL_BOTTOM_MM > TOL:
                parts.append(
                    dict(
                        part_id="WS-" + opening["opening_id"],
                        kind="sill",
                        run_id=run["run_id"],
                        host_wall_id=opening["host_wall_id"],
                        opening_id=opening["opening_id"],
                        profile_mm=profile,
                        width_mm=round(width, 3),
                        height_mm=round(top - WALL_BOTTOM_MM, 3),
                        z0_mm=WALL_BOTTOM_MM,
                        z1_mm=round(top, 3),
                        area_m2=round(area(profile) / 1_000_000, 6),
                        volume_m3=round(area(profile) * (top - WALL_BOTTOM_MM) / 1_000_000_000, 6),
                    )
                )
        if band is not None:
            decisions.append(
                dict(
                    kind="opening_in_curtain_wall",
                    opening_id=opening["opening_id"],
                    band_id=band["band_id"],
                    note="门窗保留，幕墙分格引用洞口；不重复生成普通窗",
                )
            )
    for band in bands:
        has_opening = any(opening_band(opening, [band]) for opening in openings if opening["category"] in ("door", "window"))
        if has_opening:
            continue
        profile, width = band_patch(band)
        run = runs_by_id.get(band["wall_ids"][0]) if band["wall_ids"] else None
        if run is None:
            run = next((item for item in runs if any(seg in item["segment_ids"] for seg in band["wall_ids"])), None)
        if WALL_TOP_MM - band["z1_mm"] > TOL:
            parts.append(
                dict(
                    part_id="WL-" + band["band_id"],
                    kind="lintel",
                    run_id=run["run_id"] if run else None,
                    host_wall_id=band["wall_ids"][0] if band["wall_ids"] else None,
                    opening_id=None,
                    band_id=band["band_id"],
                    profile_mm=profile,
                    width_mm=round(width, 3),
                    height_mm=round(WALL_TOP_MM - band["z1_mm"], 3),
                    z0_mm=band["z1_mm"],
                    z1_mm=WALL_TOP_MM,
                    area_m2=round(area(profile) / 1_000_000, 6),
                    volume_m3=round(area(profile) * (WALL_TOP_MM - band["z1_mm"]) / 1_000_000_000, 6),
                )
            )
        if band["z0_mm"] - WALL_BOTTOM_MM > TOL:
            parts.append(
                dict(
                    part_id="WS-" + band["band_id"],
                    kind="sill",
                    run_id=run["run_id"] if run else None,
                    host_wall_id=band["wall_ids"][0] if band["wall_ids"] else None,
                    opening_id=None,
                    band_id=band["band_id"],
                    profile_mm=profile,
                    width_mm=round(width, 3),
                    height_mm=round(band["z0_mm"] - WALL_BOTTOM_MM, 3),
                    z0_mm=WALL_BOTTOM_MM,
                    z1_mm=band["z0_mm"],
                    area_m2=round(area(profile) / 1_000_000, 6),
                    volume_m3=round(area(profile) * (band["z0_mm"] - WALL_BOTTOM_MM) / 1_000_000_000, 6),
                )
            )
    return parts, decisions


def overlap_conflicts(walls, parts):
    conflicts = []
    wall_shapes = [(wall["id"], Polygon(wall["profile_mm"])) for wall in walls]
    for part in parts:
        shape = Polygon(part["profile_mm"])
        for wall_id, wall_shape in wall_shapes:
            shared = shape.intersection(wall_shape).area
            if shared > TOL:
                conflicts.append(
                    dict(
                        kind="infill_overlaps_wall",
                        part_id=part["part_id"],
                        wall_id=wall_id,
                        area_mm2=round(shared, 3),
                    )
                )
    return conflicts


def duplicate_geometry(components):
    seen: dict[tuple, str] = {}
    duplicates = []
    for item in components:
        if item.get("geometry_type") == "triangulated_mesh":
            verts = tuple(tuple(round(v, 1) for v in pt) for pt in (item.get("vertices_mm") or []))
            faces = tuple(tuple(int(i) for i in tri) for tri in (item.get("faces") or []))
            key = (item["category"], "mesh", verts, faces)
        else:
            profile = item.get("profile_mm") or []
            holes = tuple(
                tuple(tuple(round(value, 1) for value in point) for point in ring)
                for ring in (item.get("holes_mm") or [])
            )
            key = (
                item["category"],
                item.get("z0_mm"),
                item.get("z1_mm"),
                tuple(tuple(round(value, 1) for value in point) for point in profile),
                holes,
            )
        if key in seen:
            duplicates.append(dict(kept=seen[key], removed=item["component_id"]))
        else:
            seen[key] = item["component_id"]
    return duplicates


def _z_overlap(a0, a1, b0, b1):
    return max(0.0, min(float(a1), float(b1)) - max(float(a0), float(b0)))


def build_structure_components(structure_items):
    """将上游实图结构记录转为统一全局毫米坐标的合并构件，保留洞口、偏心与屋面三角网。"""
    result = []
    seen_ids = set()
    for item in structure_items:
        raw = item.get("element") if isinstance(item.get("element"), dict) else item
        require(not is_test_element(raw) and not is_test_element(item), "结构合并禁止混入 TEST 测试件")
        eid = str(item.get("element_id") or raw.get("element_id") or "").strip()
        require(eid, "结构构件编号为空")
        require(eid not in seen_ids, "结构构件编号重复 " + eid)
        seen_ids.add(eid)
        group_name = item.get("group")
        cat = item.get("category") or normalize_structure_category(raw, group_name=group_name)
        cat = normalize_structure_category(dict(raw, category=cat), group_name=group_name)
        require(cat in STRUCTURE, f"未知或未放行结构类别 {cat} ({eid})")
        z0 = float(raw["z_bottom_mm"])
        z1 = float(raw["z_top_mm"])
        require(z1 > z0, f"结构标高无效 {eid}: {z0} -> {z1}")
        gtype = raw.get("geometry_type") or item.get("geometry_type") or "vertical_extrusion"
        profile = raw.get("profile_mm") or []
        holes = raw.get("holes_mm") or []
        if gtype == "triangulated_mesh":
            verts = raw.get("vertices_mm") or []
            faces = raw.get("faces") or []
            require(len(verts) >= 4 and len(faces) >= 4, f"屋面三角网无效 {eid}")
            mesh = trimesh.Trimesh(verts, faces, process=False)
            require(mesh.is_watertight and abs(float(mesh.volume)) > 0, f"三角网未闭合或体积为零 {eid}")
            volume_m3 = round(abs(float(mesh.volume)) / 1_000_000_000, 6)
            plan_area_m2 = round(Polygon(profile, holes).area / 1_000_000, 6) if len(profile) >= 3 else 0.0
        else:
            poly = Polygon(profile, holes)
            require(poly.is_valid and poly.area > 0, f"结构轮廓无效 {eid}")
            plan_area_m2 = round(poly.area / 1_000_000, 6)
            volume_m3 = round(poly.area * (z1 - z0) / 1_000_000_000, 6)

        raw_prov = raw.get("provenance") if isinstance(raw.get("provenance"), dict) else {}
        prov = dict(
            source=item.get("module") or "STRUCT",
            run_id=item.get("run_id"),
            group=group_name,
            source_path=item.get("source_path"),
            source_sha256=item.get("source_sha256"),
            element_id=eid,
            file=raw_prov.get("file"),
            view_id=raw_prov.get("view_id"),
            sheet=raw_prov.get("sheet"),
            handle=raw_prov.get("handle"),
            drawing=raw_prov,
        )
        comp = dict(
            component_id=eid,
            category=cat,
            raw_category=raw.get("category"),
            ifc_class=raw.get("ifc_class") or item.get("ifc_class"),
            predefined_type=raw.get("predefined_type") or item.get("predefined_type"),
            geometry_type=gtype,
            storey_id=raw.get("storey_id") or item.get("storey_id"),
            parent_id=None,
            z0_mm=z0,
            z1_mm=z1,
            profile_mm=profile,
            holes_mm=holes,
            area_m2=plan_area_m2,
            volume_m3=volume_m3,
            provenance=prov,
        )
        if gtype == "triangulated_mesh":
            comp["vertices_mm"] = raw["vertices_mm"]
            comp["faces"] = raw["faces"]
        for opt in (
            "offset_mm",
            "center_mm",
            "axis_point_mm",
            "edge_distances_mm",
            "rotation_rad",
            "width_mm",
            "thickness_mm",
            "height_mm",
            "length_mm",
            "pair_id",
            "warnings",
            "confidence",
        ):
            if opt in raw and raw[opt] is not None:
                comp[opt] = raw[opt]
        result.append(comp)
    return result


def structure_conflicts(components):
    """检查结构件之间、柱墙之间、梁板与楼梯之间的三维相交冲突。"""
    struct = [c for c in components if c["category"] in STRUCTURE]
    walls = [c for c in components if c["category"] in ("wall_segment", "wall_lintel", "wall_sill")]
    stairs = [c for c in components if c["category"] in ("stair_flight", "stair_landing")]

    def plan_shape(c):
        if c["category"] == "stair_landing":
            return shapely_box(c["x0_mm"], c["y0_mm"], c["x1_mm"], c["y1_mm"])
        if c["category"] == "stair_flight":
            x0, x1 = sorted([c["start_mm"][0], c["end_mm"][0]])
            return shapely_box(x0, c["y0_mm"], x1, c["y1_mm"])
        return Polygon(c["profile_mm"], c.get("holes_mm") or [])

    struct_shapes = [(c, plan_shape(c)) for c in struct]
    conflicts = []
    for i, (a, pa) in enumerate(struct_shapes):
        for b, pb in struct_shapes[i + 1 :]:
            zo = _z_overlap(a["z0_mm"], a["z1_mm"], b["z0_mm"], b["z1_mm"])
            if zo <= TOL:
                continue
            shared = pa.intersection(pb).area
            if shared > TOL:
                conflicts.append(
                    dict(
                        kind="structure_overlap",
                        a=a["component_id"],
                        b=b["component_id"],
                        area_mm2=round(shared, 3),
                        z_overlap_mm=round(zo, 3),
                    )
                )
    wall_shapes = [(w, plan_shape(w)) for w in walls]
    for c, pc in struct_shapes:
        if c["category"] != "column":
            continue
        for w, pw in wall_shapes:
            zo = _z_overlap(c["z0_mm"], c["z1_mm"], w["z0_mm"], w["z1_mm"])
            if zo <= TOL:
                continue
            shared = pc.intersection(pw).area
            if shared > TOL:
                conflicts.append(
                    dict(
                        kind="column_wall_overlap",
                        a=c["component_id"],
                        b=w["component_id"],
                        area_mm2=round(shared, 3),
                        z_overlap_mm=round(zo, 3),
                    )
                )
    stair_shapes = [(st, plan_shape(st)) for st in stairs]
    for c, pc in struct_shapes:
        if c["category"] not in ("beam", "slab"):
            continue
        for st, pst in stair_shapes:
            zo = _z_overlap(c["z0_mm"], c["z1_mm"], st["z0_mm"], st["z1_mm"])
            if zo <= TOL:
                continue
            shared = pc.intersection(pst).area
            if shared > TOL:
                conflicts.append(
                    dict(
                        kind="structure_stair_overlap",
                        a=c["component_id"],
                        b=st["component_id"],
                        area_mm2=round(shared, 3),
                        z_overlap_mm=round(zo, 3),
                    )
                )
    return conflicts


def build(walls, openings, bands, dedupe_rows, stairs, rails, levels, *, structure_items=None):
    require(walls and openings and bands, "缺少墙、门窗或幕墙")
    runs = wall_runs(walls)
    parts, decisions = infill_parts(openings, bands, runs)
    decisions.extend(
        dict(
            kind="window_absorbed",
            opening_id=row["opening_id"],
            band_id=row["band_id"],
            note=row["note"],
        )
        for row in dedupe_rows
        if row["absorbed"]
    )
    decisions.extend(
        dict(
            kind="unresolved_gap",
            opening_id=row["opening_id"],
            note="未决洞口不生成门、窗或幕墙，保留墙洞",
        )
        for row in dedupe_rows
        if row["decision"] == "unresolved"
    )
    decisions.extend(
        dict(
            kind="opening_kept",
            opening_id=row["opening_id"],
            note="幕墙带外，保留普通门或窗",
        )
        for row in dedupe_rows
        if row["decision"] == "keep"
    )
    require(len(decisions) >= len(openings), "去重决定不足")
    duplicates = duplicate_geometry(
        [dict(segment, component_id=segment["id"], category="wall_segment") for segment in walls]
        + [dict(part, component_id=part["part_id"], category="wall_" + part["kind"]) for part in parts]
        + [
            dict(
                component_id="D-" + row["opening_id"],
                category="door",
                profile_mm=row["void_profile_mm"],
                z0_mm=row["z_bottom_mm"],
                z1_mm=row["z_top_mm"],
            )
            for row in openings
            if row["category"] == "door"
        ]
        + [
            dict(
                component_id="WIN-" + row["opening_id"],
                category="window",
                profile_mm=row["void_profile_mm"],
                z0_mm=row["z_bottom_mm"],
                z1_mm=row["z_top_mm"],
            )
            for row in openings
            if row["category"] == "window"
            and row["opening_id"] not in {item["opening_id"] for item in dedupe_rows if item["absorbed"]}
        ]
    )
    conflicts = overlap_conflicts(walls, parts)
    for run in runs:
        run["opening_ids"] = [
            row["opening_id"]
            for row in openings
            if row["host_run_id"] == run["run_id"] and row["category"] in ("door", "window")
        ]
        run["infill_ids"] = [part["part_id"] for part in parts if part["run_id"] == run["run_id"]]
        run["segment_area_mm2"] = round(
            sum(area(wall["profile_mm"]) for wall in walls if wall["run_id"] == run["run_id"]), 6
        )
        run["net_area_mm2"] = round(
            run["segment_area_mm2"] + sum(part["area_m2"] * 1_000_000 for part in parts if part["run_id"] == run["run_id"]),
            6,
        )
        run["opening_area_mm2"] = round(
            sum(
                row["width_mm"] * (row["z_top_mm"] - row["z_bottom_mm"])
                for row in openings
                if row["host_run_id"] == run["run_id"] and row["category"] in ("door", "window")
            ),
            6,
        )
        run["volume_m3"] = round(
            sum(
                area(wall["profile_mm"]) * (WALL_TOP_MM - WALL_BOTTOM_MM) / 1_000_000_000
                for wall in walls
                if wall["run_id"] == run["run_id"]
            )
            + sum(part["volume_m3"] for part in parts if part["run_id"] == run["run_id"]),
            6,
        )
        run["opening_volume_m3"] = round(
            sum(
                row["width_mm"] * (row["z_top_mm"] - row["z_bottom_mm"]) * row["wall_thickness_mm"]
                for row in openings
                if row["host_run_id"] == run["run_id"] and row["category"] in ("door", "window")
            )
            / 1_000_000_000,
            6,
        )
    components = []
    for wall in walls:
        components.append(
            dict(
                component_id=wall["id"],
                category="wall_segment",
                storey_id="F2",
                parent_id=wall["run_id"],
                z0_mm=WALL_BOTTOM_MM,
                z1_mm=WALL_TOP_MM,
                profile_mm=wall["profile_mm"],
                thickness_mm=wall["thickness_mm"],
                area_m2=round(area(wall["profile_mm"]) / 1_000_000, 6),
                volume_m3=round(
                    area(wall["profile_mm"]) * (WALL_TOP_MM - WALL_BOTTOM_MM) / 1_000_000_000,
                    6,
                ),
                provenance=dict(source="P15", wall_id=wall["id"], run=wall["run_id"]),
            )
        )
    for part in parts:
        components.append(
            dict(
                component_id=part["part_id"],
                category="wall_" + part["kind"],
                storey_id="F2",
                parent_id=part["run_id"],
                z0_mm=part["z0_mm"],
                z1_mm=part["z1_mm"],
                profile_mm=part["profile_mm"],
                width_mm=part["width_mm"],
                height_mm=part["height_mm"],
                area_m2=part["area_m2"],
                volume_m3=part["volume_m3"],
                provenance=dict(source="P19", opening=part["opening_id"], band=part.get("band_id")),
            )
        )
    for row in openings:
        if row["category"] == "door":
            components.append(
                dict(
                    component_id="D-" + row["opening_id"],
                    category="door",
                    storey_id="F2",
                    parent_id=row["host_run_id"],
                    opening_id=row["opening_id"],
                    code=row.get("code"),
                    profile_mm=row["void_profile_mm"],
                    width_mm=row["width_mm"],
                    height_mm=row["height_mm"],
                    z0_mm=row["z_bottom_mm"],
                    z1_mm=row["z_top_mm"],
                    area_m2=round(row["width_mm"] * row["height_mm"] / 1_000_000, 6),
                    provenance=dict(source="P16", host=row["host_wall_id"]),
                )
            )
    absorbed = {row["opening_id"] for row in dedupe_rows if row["absorbed"]}
    for row in openings:
        if row["category"] == "window" and row["opening_id"] not in absorbed:
            components.append(
                dict(
                    component_id="WIN-" + row["opening_id"],
                    category="window",
                    storey_id="F2",
                    parent_id=row["host_run_id"],
                    opening_id=row["opening_id"],
                    code=row.get("code"),
                    profile_mm=row["void_profile_mm"],
                    width_mm=row["width_mm"],
                    height_mm=row["height_mm"],
                    z0_mm=row["z_bottom_mm"],
                    z1_mm=row["z_top_mm"],
                    area_m2=round(row["width_mm"] * row["height_mm"] / 1_000_000, 6),
                    provenance=dict(source="P16", host=row["host_wall_id"]),
                )
            )
    for band in bands:
        components.append(
            dict(
                component_id=band["band_id"],
                category="curtain_wall",
                storey_id="F2",
                parent_id=None,
                facade=band["facade"],
                plane_mm=band["plane_mm"],
                vertical=band["vertical"],
                u0_mm=band["u0_mm"],
                u1_mm=band["u1_mm"],
                z0_mm=band["z0_mm"],
                z1_mm=band["z1_mm"],
                thickness_mm=band["thickness_mm"],
                panel_count=band["panel_count"],
                glass_area_m2=band["glass_area_m2"],
                gap_ids=band["gap_ids"],
                provenance=dict(source="P17", gap_ids=band["gap_ids"]),
            )
        )
        for panel in band["panels"]:
            components.append(
                dict(
                    component_id=panel["panel_id"],
                    category="curtain_panel",
                    storey_id="F2",
                    parent_id=band["band_id"],
                    u0_mm=panel["u0_mm"],
                    u1_mm=panel["u1_mm"],
                    z0_mm=panel["z0_mm"],
                    z1_mm=panel["z1_mm"],
                    role=panel["role"],
                    opening_ids=panel["opening_ids"],
                    area_m2=panel["area_m2"],
                    provenance=dict(source="P17", band=band["band_id"]),
                )
            )
    for stair in stairs:
        components.append(
            dict(
                component_id=stair["stair_id"],
                category="stair",
                storey_id=stair["upper_storey"],
                parent_id=None,
                lower_storey=stair["lower_storey"],
                upper_storey=stair["upper_storey"],
                z0_mm=stair["z_bottom_mm"],
                z1_mm=stair["z_top_mm"],
                risers=stair["risers"],
                volume_m3=stair["volume_m3"],
                provenance=dict(source="P18"),
            )
        )
        for flight in stair["flights"]:
            components.append(
                dict(
                    component_id=flight["flight_id"],
                    category="stair_flight",
                    storey_id=stair["upper_storey"],
                    parent_id=stair["stair_id"],
                    z0_mm=flight["z_start_mm"],
                    z1_mm=flight["z_end_mm"],
                    section_profile_mm=flight["profile_mm"],
                    start_mm=flight["start_mm"],
                    end_mm=flight["end_mm"],
                    y0_mm=flight["y0_mm"],
                    y1_mm=flight["y1_mm"],
                    run_mm=flight["run_mm"],
                    width_mm=flight["width_mm"],
                    risers=flight["risers"],
                    volume_m3=flight["volume_m3"],
                    provenance=dict(source="P18", side=flight["side"]),
                )
            )
        landing = stair["landing"]
        components.append(
            dict(
                component_id=landing["landing_id"],
                category="stair_landing",
                storey_id=stair["upper_storey"],
                parent_id=stair["stair_id"],
                z0_mm=landing["z_bottom_mm"],
                z1_mm=landing["z_top_mm"],
                x0_mm=landing["x0_mm"],
                x1_mm=landing["x1_mm"],
                y0_mm=landing["y0_mm"],
                y1_mm=landing["y1_mm"],
                width_mm=landing["width_mm"],
                depth_mm=landing["depth_mm"],
                volume_m3=landing["volume_m3"],
                provenance=dict(source="P18"),
            )
        )
    stair_storey_by_id = {s["stair_id"]: s["upper_storey"] for s in stairs}
    for rail in rails:
        rid = rail["rail_id"]
        parent_sid = rid.split("-")[0] if rid.startswith("ST") else None
        r_storey = (
            rail.get("storey_id")
            or (stair_storey_by_id.get(parent_sid) if parent_sid else None)
            or ("F3" if rid.startswith("ST02") else "F2")
        )
        components.append(
            dict(
                component_id=rid,
                category="railing",
                storey_id=r_storey,
                parent_id=parent_sid,
                kind=rail["kind"],
                path=rail["path"],
                height_mm=rail["height_mm"],
                z_top_mm=rail["z_top_mm"],
                length_mm=rail["length_mm"],
                posts=rail["posts"],
                provenance=dict(source="P18"),
            )
        )
    struct_comps = build_structure_components(structure_items) if structure_items else []
    if struct_comps:
        existing_ids = {item["component_id"] for item in components}
        for sc in struct_comps:
            require(sc["component_id"] not in existing_ids, "结构编号与现有构件冲突 " + sc["component_id"])
        components.extend(struct_comps)
        struct_dups = duplicate_geometry(struct_comps)
        duplicates.extend(struct_dups)
        struct_conf = structure_conflicts(components)
    else:
        struct_conf = []

    require(not duplicates, "存在重复构件 " + str(duplicates[:3]))
    require(not conflicts, "补洞与墙段重叠 " + str(conflicts[:3]))
    require(not struct_conf, "结构几何存在相交冲突 " + str(struct_conf[:3]))
    struct_counts = Counter(item["category"] for item in struct_comps)
    storey_set = set(levels) | {item["storey_id"] for item in components if item.get("storey_id")}
    summary = dict(
        storeys=len(storey_set),
        wall_runs=len(runs),
        wall_segments=len(walls),
        lintels=sum(1 for part in parts if part["kind"] == "lintel"),
        sills=sum(1 for part in parts if part["kind"] == "sill"),
        doors=sum(1 for row in openings if row["category"] == "door"),
        windows=sum(1 for row in openings if row["category"] == "window" and row["opening_id"] not in absorbed),
        curtain_walls=len(bands),
        curtain_panels=sum(band["panel_count"] for band in bands),
        stairs=len(stairs),
        flights=sum(len(stair["flights"]) for stair in stairs),
        landings=len(stairs),
        railings=len(rails),
        columns=struct_counts.get("column", 0),
        beams=struct_counts.get("beam", 0),
        slabs=struct_counts.get("slab", 0),
        foundations=struct_counts.get("foundation", 0),
        roofs=struct_counts.get("roof", 0),
        structure_components=len(struct_comps),
        structure_volume_m3=round(sum(item["volume_m3"] for item in struct_comps), 6),
        structure_conflicts=len(struct_conf),
        components=len(components),
        absorbed_windows=sorted(absorbed),
        doors_in_curtain_wall=[
            row["opening_id"]
            for row in dedupe_rows
            if row["decision"] == "door_in_curtain_wall"
        ],
        unresolved=[row["opening_id"] for row in dedupe_rows if row["decision"] == "unresolved"],
        decisions=len(decisions),
        duplicates=len(duplicates),
        conflicts=len(conflicts),
        wall_net_area_m2=round(sum(run["net_area_mm2"] for run in runs) / 1_000_000, 6),
        wall_opening_area_m2=round(sum(run["opening_area_mm2"] for run in runs) / 1_000_000, 6),
        wall_volume_m3=round(sum(run["volume_m3"] for run in runs), 6),
        opening_volume_m3=round(sum(run["opening_volume_m3"] for run in runs), 6),
        stair_volume_m3=round(sum(stair["volume_m3"] for stair in stairs), 6),
        glass_area_m2=round(sum(band["glass_area_m2"] for band in bands), 6),
        rail_length_mm=round(sum(rail["length_mm"] for rail in rails), 3),
    )
    return runs, components, decisions, summary


def demos():
    return [
        dict(
            id="D1",
            title="C2427 窗并入幕墙",
            expect=dict(absorbed="O002", band="CW01", windows=3),
            note="同一区域只保留幕墙分格，不再生成普通窗。",
        ),
        dict(
            id="D2",
            title="门保留并补过梁",
            expect=dict(doors=12, door_in_band=5, lintel_mm=600),
            note="门仍在幕墙带内保留，上方 6600→7200 补 600 mm 过梁。",
        ),
        dict(
            id="D3",
            title="墙洞与墙跑",
            expect=dict(runs=66, segments=80, lintels=17, sills=4),
            note="门窗洞由墙段、过梁、窗下墙围合，未决洞口不补。",
        ),
    ]


def counts_by_category(components):
    return dict(Counter(item["category"] for item in components))
