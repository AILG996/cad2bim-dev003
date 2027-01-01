"""P26 多层围护合拢与跨层交接核查。按 F1/F2/F3 各自真实标高独立合并，禁止复制二层、禁止填平未决洞口。"""

from collections import Counter, defaultdict
from math import hypot

from shapely import Polygon, box, normalize as shapely_normalize

from cad2bim.geo.column_sections import require, transform, verify_transform
from cad2bim.geo.openings import block_record, build as build_openings, parse_schedule
from cad2bim.geo.p25_structure import is_test_record
from cad2bim.geo.wall_adapters import extract_wall_layer_lines, filter_parallel_wall_pairs, parse_wall_thickness_rules
from cad2bim.geo.wall_topology import analyze

TOL = 1.0
AREA_TOL = 0.01


def independent_plan(flat, instances, bbox, matrix, z0_mm):
    """无柱层只走建筑图实测双线、墙段拓扑、门窗表和同框图块，不借邻层柱或墙。"""
    verify_transform(matrix)
    x0, y0, x1, y1 = bbox
    rows = []
    notes = []
    for item in flat:
        if item.get("text"):
            notes.append(dict(item, at=item.get("anchor_mm", item["bbox_mm"])[:2]))
        x, y, u, v = item["bbox_mm"]
        if x0 <= x <= u <= x1 and y0 <= y <= v <= y1 and item["type"] in ("LINE", "LWPOLYLINE"):
            paths = [[transform(matrix, p) for p in path] for path in item["paths_mm"]]
            rows.append(dict(item, paths=paths))
    settings = parse_wall_thickness_rules(notes)
    edges = extract_wall_layer_lines(rows)
    pairs = filter_parallel_wall_pairs(edges, [], allowed_widths_mm=settings["widths_mm"])
    require(pairs, "建筑图缺少可独立复量的双线墙")
    topo = analyze(pairs, {edge["id"]: edge for edge in edges})
    require(topo["report"]["filled_mm"] == 0, "建筑图墙段违规补洞")
    walls = topo["segments"]
    gaps = topo["gaps"]
    issues = []
    try:
        schedule = parse_schedule(flat, allow_short_codes=True)
        blocks = [b for item in instances if (b := block_record(item, matrix, bbox, schedule))]
        openings, summary = build_openings(gaps, blocks, schedule, z0_mm, {w["id"]: w for w in walls})
    except ValueError as exc:
        # 门窗表缺失或证据冲突不影响已通过拓扑检查的双线墙。保留缺口，不填墙。
        issues.append(f"门窗暂缓：{exc}")
        openings, summary = build_openings(gaps, [], {"by_code": {}}, z0_mm, {w["id"]: w for w in walls})
    require(summary["wall_added_mm"] == summary["filled_mm"] == 0, "建筑图门窗违规补墙")
    return dict(walls=walls, openings=openings, gaps=gaps, pairs=pairs, settings=settings, issues=issues)


def plain_opening_decisions(openings):
    """无立面去重证据时仅保留已核普通门窗，未决洞口继续留空。"""
    return [
        dict(opening_id=op["opening_id"], gap_id=op["gap_id"], absorbed=False,
             decision="unresolved" if op["category"] == "unresolved" else "keep")
        for op in openings
    ]


def _rect(start, end, half_depth):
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


def _band_patch(band):
    if band["vertical"]:
        start = [band["plane_mm"], band["u0_mm"]]
        end = [band["plane_mm"], band["u1_mm"]]
    else:
        start = [band["u0_mm"], band["plane_mm"]]
        end = [band["u1_mm"], band["plane_mm"]]
    return _rect(start, end, band["thickness_mm"] / 2), hypot(end[0] - start[0], end[1] - start[1])


def _area(profile):
    shape = Polygon(profile)
    require(shape.is_valid and shape.area > 0, "轮廓无效")
    return shape.area


def _opening_band(opening, bands):
    for band in bands:
        if opening["gap_id"] in band["gap_ids"]:
            return band
    return None


def build_storey_enclosure(storey_id, z_bottom, z_top, walls, openings, bands, dedupe_rows):
    """按单层真实标高 [z_bottom, z_top] 构建带楼层前缀的围护构件（墙跑、墙段、过梁、窗下墙、门窗、幕墙）。"""
    require(z_top > z_bottom, f"{storey_id} 墙高非正: {z_bottom}..{z_top}")
    require(walls, f"{storey_id} 缺少墙段")
    prefix = storey_id + "-"

    # 墙跑分组（带楼层前缀）
    groups = defaultdict(list)
    for w in walls:
        groups[w["run_id"]].append(w)
    runs = []
    for raw_run_id, segs in sorted(groups.items()):
        runs.append(
            dict(
                run_id=prefix + raw_run_id,
                storey_id=storey_id,
                thickness_mm=max(s["thickness_mm"] for s in segs),
                length_mm=round(sum(s["length_mm"] for s in segs), 3),
                segment_ids=[prefix + s["id"] for s in segs],
                z0_mm=float(z_bottom),
                z1_mm=float(z_top),
            )
        )
    runs_by_id = {r["run_id"]: r for r in runs}

    # 过梁与窗下墙（补洞）
    parts = []
    decisions = []
    absorbed_raw = {r["opening_id"] for r in dedupe_rows if r.get("absorbed")}
    unresolved_raw = {r["opening_id"] for r in dedupe_rows if r.get("decision") == "unresolved"}

    bands_by_id = {b["band_id"]: b for b in bands}
    dedupe_band_map = {
        r["opening_id"]: bands_by_id[r["band_id"]]
        for r in dedupe_rows
        if r.get("band_id") and r["band_id"] in bands_by_id
    }

    for op in openings:
        if op["category"] not in ("door", "window"):
            continue
        require(op["opening_id"] not in unresolved_raw, f"{storey_id} 未决洞口被违规归类为门窗: {op['opening_id']}")
        band = dedupe_band_map.get(op["opening_id"]) or _opening_band(op, bands)
        run_id = prefix + op["host_run_id"]
        require(run_id in runs_by_id, f"{storey_id} 洞口宿主墙跑不存在 {op['opening_id']}")
        profile = _rect(op["start_mm"], op["end_mm"], op["wall_thickness_mm"] / 2)
        width = hypot(op["end_mm"][0] - op["start_mm"][0], op["end_mm"][1] - op["start_mm"][1])
        lintel_bottom = band["z1_mm"] if band is not None else op["z_top_mm"]
        band_ref = (prefix + band["band_id"]) if band is not None else None
        if lintel_bottom is not None and z_top - lintel_bottom > TOL:
            parts.append(
                dict(
                    part_id=f"{prefix}WL-{op['opening_id']}",
                    kind="lintel",
                    run_id=run_id,
                    host_wall_id=prefix + op["host_wall_id"],
                    opening_id=prefix + op["opening_id"],
                    band_id=band_ref,
                    profile_mm=profile,
                    width_mm=round(width, 3),
                    height_mm=round(z_top - lintel_bottom, 3),
                    z0_mm=round(lintel_bottom, 3),
                    z1_mm=float(z_top),
                    area_m2=round(_area(profile) / 1e6, 6),
                    volume_m3=round(_area(profile) * (z_top - lintel_bottom) / 1e9, 6),
                )
            )
        if op["category"] == "window" and op.get("sill_mm") and op["sill_mm"] > 0 and op.get("z_bottom_mm") is not None:
            sill_top = min(op["z_bottom_mm"], band["z0_mm"]) if band is not None else op["z_bottom_mm"]
            if band is not None and op["z_bottom_mm"] - band["z0_mm"] > TOL:
                decisions.append(
                    dict(
                        storey_id=storey_id,
                        kind="sill_trimmed_by_curtain_wall",
                        opening_id=prefix + op["opening_id"],
                        band_id=band_ref,
                        plane_sill_z_mm=op["z_bottom_mm"],
                        curtain_z0_mm=band["z0_mm"],
                        note="平面窗台高于幕墙底标高，窗下墙已按幕墙底标高裁剪避免碰撞，待人工复核差异",
                    )
                )
            if sill_top - z_bottom > TOL:
                parts.append(
                    dict(
                        part_id=f"{prefix}WS-{op['opening_id']}",
                        kind="sill",
                        run_id=run_id,
                        host_wall_id=prefix + op["host_wall_id"],
                        opening_id=prefix + op["opening_id"],
                        band_id=band_ref,
                        profile_mm=profile,
                        width_mm=round(width, 3),
                        height_mm=round(sill_top - z_bottom, 3),
                        z0_mm=float(z_bottom),
                        z1_mm=round(sill_top, 3),
                        area_m2=round(_area(profile) / 1e6, 6),
                        volume_m3=round(_area(profile) * (sill_top - z_bottom) / 1e9, 6),
                    )
                )
        if band is not None:
            decisions.append(
                dict(
                    storey_id=storey_id,
                    kind="opening_in_curtain_wall",
                    opening_id=prefix + op["opening_id"],
                    band_id=prefix + band["band_id"],
                )
            )

    for band in bands:
        has_op = any(
            (dedupe_band_map.get(op["opening_id"]) or _opening_band(op, [band])) is band
            for op in openings
            if op["category"] in ("door", "window")
        )
        if has_op:
            continue
        profile, width = _band_patch(band)
        run = None
        if band.get("wall_ids"):
            run = runs_by_id.get(prefix + band["wall_ids"][0]) or next(
                (r for r in runs if any(prefix + s in r["segment_ids"] for s in band["wall_ids"])), None
            )
        if z_top - band["z1_mm"] > TOL:
            parts.append(
                dict(
                    part_id=f"{prefix}WL-{band['band_id']}",
                    kind="lintel",
                    run_id=run["run_id"] if run else None,
                    host_wall_id=(prefix + band["wall_ids"][0]) if band.get("wall_ids") else None,
                    opening_id=None,
                    band_id=prefix + band["band_id"],
                    profile_mm=profile,
                    width_mm=round(width, 3),
                    height_mm=round(z_top - band["z1_mm"], 3),
                    z0_mm=float(band["z1_mm"]),
                    z1_mm=float(z_top),
                    area_m2=round(_area(profile) / 1e6, 6),
                    volume_m3=round(_area(profile) * (z_top - band["z1_mm"]) / 1e9, 6),
                )
            )
        if band["z0_mm"] - z_bottom > TOL:
            parts.append(
                dict(
                    part_id=f"{prefix}WS-{band['band_id']}",
                    kind="sill",
                    run_id=run["run_id"] if run else None,
                    host_wall_id=(prefix + band["wall_ids"][0]) if band.get("wall_ids") else None,
                    opening_id=None,
                    band_id=prefix + band["band_id"],
                    profile_mm=profile,
                    width_mm=round(width, 3),
                    height_mm=round(band["z0_mm"] - z_bottom, 3),
                    z0_mm=float(z_bottom),
                    z1_mm=float(band["z0_mm"]),
                    area_m2=round(_area(profile) / 1e6, 6),
                    volume_m3=round(_area(profile) * (band["z0_mm"] - z_bottom) / 1e9, 6),
                )
            )

    for row in dedupe_rows:
        if row.get("absorbed"):
            decisions.append(
                dict(
                    storey_id=storey_id,
                    kind="window_absorbed",
                    opening_id=prefix + row["opening_id"],
                    band_id=prefix + row["band_id"],
                    note=row.get("note", ""),
                )
            )
        elif row.get("decision") == "unresolved":
            decisions.append(
                dict(
                    storey_id=storey_id,
                    kind="unresolved_gap",
                    opening_id=prefix + row["opening_id"],
                    gap_id=row.get("gap_id"),
                    note="未决洞口不生成门、窗或幕墙，保留墙洞",
                )
            )
        elif row.get("decision") == "keep":
            decisions.append(
                dict(
                    storey_id=storey_id,
                    kind="opening_kept",
                    opening_id=prefix + row["opening_id"],
                    note="幕墙带外，保留普通门或窗",
                )
            )

    # 汇总构件列表
    components = []
    for w in walls:
        components.append(
            dict(
                component_id=prefix + w["id"],
                category="wall_segment",
                storey_id=storey_id,
                parent_id=prefix + w["run_id"],
                z0_mm=float(z_bottom),
                z1_mm=float(z_top),
                profile_mm=w["profile_mm"],
                thickness_mm=w["thickness_mm"],
                area_m2=round(_area(w["profile_mm"]) / 1e6, 6),
                volume_m3=round(_area(w["profile_mm"]) * (z_top - z_bottom) / 1e9, 6),
                provenance=dict(source="P15", wall_id=w["id"], run=w["run_id"], storey_id=storey_id),
            )
        )
    for part in parts:
        components.append(
            dict(
                component_id=part["part_id"],
                category="wall_" + part["kind"],
                storey_id=storey_id,
                parent_id=part["run_id"],
                z0_mm=part["z0_mm"],
                z1_mm=part["z1_mm"],
                profile_mm=part["profile_mm"],
                width_mm=part["width_mm"],
                height_mm=part["height_mm"],
                area_m2=part["area_m2"],
                volume_m3=part["volume_m3"],
                provenance=dict(source="P26", opening=part["opening_id"], band=part.get("band_id"), storey_id=storey_id),
            )
        )
    for op in openings:
        if op["category"] in ("door", "window") and (
            op.get("z_bottom_mm") is None or op.get("z_top_mm") is None
        ):
            decisions.append(
                dict(
                    storey_id=storey_id,
                    kind="unresolved_elevation",
                    opening_id=prefix + op["opening_id"],
                    gap_id=op.get("gap_id"),
                    code=op.get("code"),
                    note="缺窗台高/顶标高，暂留墙洞待核（禁止捏造窗台高）",
                )
            )
            continue
        if op["category"] == "door":
            components.append(
                dict(
                    component_id=f"{prefix}D-{op['opening_id']}",
                    category="door",
                    storey_id=storey_id,
                    parent_id=prefix + op["host_run_id"],
                    opening_id=prefix + op["opening_id"],
                    gap_id=op["gap_id"],
                    code=op.get("code"),
                    profile_mm=op["void_profile_mm"],
                    width_mm=op["width_mm"],
                    height_mm=op["height_mm"],
                    z0_mm=op["z_bottom_mm"],
                    z1_mm=op["z_top_mm"],
                    area_m2=round(op["width_mm"] * op["height_mm"] / 1e6, 6),
                    provenance=dict(source="P16", host=op["host_wall_id"], storey_id=storey_id),
                )
            )
        elif op["category"] == "window" and op["opening_id"] not in absorbed_raw:
            components.append(
                dict(
                    component_id=f"{prefix}WIN-{op['opening_id']}",
                    category="window",
                    storey_id=storey_id,
                    parent_id=prefix + op["host_run_id"],
                    opening_id=prefix + op["opening_id"],
                    gap_id=op["gap_id"],
                    code=op.get("code"),
                    profile_mm=op["void_profile_mm"],
                    width_mm=op["width_mm"],
                    height_mm=op["height_mm"],
                    z0_mm=op["z_bottom_mm"],
                    z1_mm=op["z_top_mm"],
                    area_m2=round(op["width_mm"] * op["height_mm"] / 1e6, 6),
                    provenance=dict(source="P16", host=op["host_wall_id"], storey_id=storey_id),
                )
            )
    for band in bands:
        band_cid = prefix + band["band_id"]
        components.append(
            dict(
                component_id=band_cid,
                category="curtain_wall",
                storey_id=storey_id,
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
                warnings=list(band.get("warnings") or []),
                provenance=dict(source="P17", gap_ids=band["gap_ids"], storey_id=storey_id),
            )
        )
        for panel in band["panels"]:
            components.append(
                dict(
                    component_id=prefix + panel["panel_id"],
                    category="curtain_panel",
                    storey_id=storey_id,
                    parent_id=band_cid,
                    u0_mm=panel["u0_mm"],
                    u1_mm=panel["u1_mm"],
                    z0_mm=panel["z0_mm"],
                    z1_mm=panel["z1_mm"],
                    role=panel["role"],
                    opening_ids=[prefix + oid for oid in panel.get("opening_ids", [])],
                    area_m2=panel["area_m2"],
                    provenance=dict(source="P17", band=band_cid, storey_id=storey_id),
                )
            )

    summary = dict(
        storey_id=storey_id,
        z0_mm=float(z_bottom),
        z1_mm=float(z_top),
        wall_runs=len(runs),
        wall_segments=len(walls),
        lintels=sum(1 for p in parts if p["kind"] == "lintel"),
        sills=sum(1 for p in parts if p["kind"] == "sill"),
        doors=sum(1 for o in openings if o["category"] == "door"),
        windows=sum(1 for o in openings if o["category"] == "window" and o["opening_id"] not in absorbed_raw),
        curtain_walls=len(bands),
        curtain_panels=sum(b["panel_count"] for b in bands),
        absorbed_windows=[prefix + oid for oid in sorted(absorbed_raw)],
        unresolved=[prefix + oid for oid in sorted(unresolved_raw)],
        unresolved_gap_ids=[o["gap_id"] for o in openings if o["category"] == "unresolved"],
        components=len(components),
    )
    return runs, components, decisions, summary


def build_stairs_components(stairs, rails):
    """沿用 P18 楼梯与栏杆记录，保持绝对标高与父子关系不变。"""
    components = []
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
    return components


def wall_signature(components, storey_id):
    """生成某层墙段规范化几何签名（消除顶点逆序/起点轮换），用于拦截复制二层填首层或三层。"""
    segs = []
    for c in components:
        if c["storey_id"] == storey_id and c["category"] == "wall_segment":
            norm = shapely_normalize(Polygon(c["profile_mm"]))
            coords = tuple(tuple(round(v, 1) for v in pt) for pt in norm.exterior.coords)
            segs.append(coords)
    return tuple(sorted(segs))


def audit_interfaces(
    components,
    runs,
    decisions,
    storey_bounds,
    *,
    stairs_min_headroom_mm=2000.0,
    allow_shared_wall_pairs: set[tuple[str, str]] = frozenset(),
):
    """跨层围护与结构交接全面复核。返回结构化问题与统计。"""
    issues = []

    # 0. 防 TEST 混入与重号检查
    ids = [c["component_id"] for c in components]
    dup_ids = [k for k, v in Counter(ids).items() if v > 1]
    for d in dup_ids:
        issues.append(dict(kind="duplicate_id", component_id=d, severity="高"))
    for c in components:
        if is_test_record(c):
            issues.append(dict(kind="test_record", component_id=c["component_id"], severity="高"))

    # 1. 父子关系完整性
    allowed_parents = set(ids) | {r["run_id"] for r in runs}
    for c in components:
        p = c.get("parent_id")
        if p is not None and p not in allowed_parents:
            issues.append(dict(kind="missing_parent", component_id=c["component_id"], parent_id=p, severity="高"))

    # 2. 防复制二层填首层/三层（标准层共享同一建筑平面图时由调用方显式豁免）
    sigs = {sid: wall_signature(components, sid) for sid in storey_bounds}
    for s_a in storey_bounds:
        for s_b in storey_bounds:
            if s_a < s_b and sigs[s_a] and sigs[s_a] == sigs[s_b]:
                pair_key = (min(s_a, s_b), max(s_a, s_b))
                if pair_key in allow_shared_wall_pairs:
                    continue
                issues.append(dict(kind="copied_storey_walls", storeys=[s_a, s_b], severity="高"))

    # 3. 柱墙交界（平面重叠须 <= 0.01 mm²）
    col_wall_overlaps = []
    col_wall_contacts = 0
    for sid in storey_bounds:
        cols = [(c["component_id"], Polygon(c["profile_mm"])) for c in components if c["storey_id"] == sid and c["category"] == "column"]
        walls = [(c["component_id"], Polygon(c["profile_mm"])) for c in components if c["storey_id"] == sid and c["category"] == "wall_segment"]
        for wid, wp in walls:
            for cid, cp in cols:
                inter = wp.intersection(cp).area
                if inter > AREA_TOL:
                    col_wall_overlaps.append(dict(storey_id=sid, wall_id=wid, column_id=cid, area_mm2=round(inter, 4)))
                elif wp.distance(cp) <= TOL:
                    col_wall_contacts += 1
    for ov in col_wall_overlaps:
        issues.append(dict(kind="column_wall_overlap", severity="高", **ov))

    # 4. 补洞（过梁/窗下墙）与墙段、柱及幕墙的三维重叠核查
    infill_overlaps = []
    infill_cw_overlaps = []
    infill_col_overlaps = []
    for sid in storey_bounds:
        walls = [(c["component_id"], Polygon(c["profile_mm"])) for c in components if c["storey_id"] == sid and c["category"] == "wall_segment"]
        cols = [(c["component_id"], Polygon(c["profile_mm"]), c["z0_mm"], c["z1_mm"]) for c in components if c["storey_id"] == sid and c["category"] == "column"]
        cws = []
        for c in components:
            if c["storey_id"] == sid and c["category"] == "curtain_wall":
                prof, _ = _band_patch(c)
                cws.append((c["component_id"], Polygon(prof), c["z0_mm"], c["z1_mm"]))
        infills = [(c["component_id"], Polygon(c["profile_mm"]), c["z0_mm"], c["z1_mm"]) for c in components if c["storey_id"] == sid and c["category"] in ("wall_lintel", "wall_sill")]
        for iid, ip, iz0, iz1 in infills:
            for wid, wp in walls:
                inter = ip.intersection(wp).area
                if inter > AREA_TOL:
                    infill_overlaps.append(dict(storey_id=sid, infill_id=iid, wall_id=wid, area_mm2=round(inter, 4)))
            for cwid, cwp, cz0, cz1 in cws:
                dz = min(iz1, cz1) - max(iz0, cz0)
                if dz > TOL:
                    inter = ip.intersection(cwp).area
                    if inter > AREA_TOL:
                        infill_cw_overlaps.append(dict(storey_id=sid, infill_id=iid, curtain_wall_id=cwid, area_mm2=round(inter, 4), dz_mm=round(dz, 3)))
            for cid, cp, cz0, cz1 in cols:
                dz = min(iz1, cz1) - max(iz0, cz0)
                if dz > TOL:
                    inter = ip.intersection(cp).area
                    if inter > AREA_TOL:
                        infill_col_overlaps.append(dict(storey_id=sid, infill_id=iid, column_id=cid, area_mm2=round(inter, 4), dz_mm=round(dz, 3)))
    for ov in infill_overlaps:
        issues.append(dict(kind="infill_wall_overlap", severity="高", **ov))
    for ov in infill_cw_overlaps:
        issues.append(dict(kind="infill_curtain_wall_overlap", severity="高", **ov))
    for ov in infill_col_overlaps:
        issues.append(dict(kind="infill_column_overlap", severity="高", **ov))

    # 5. 未决洞口违规填平检查 + 被吸收窗重复生成检查
    unresolved_ids = {d["opening_id"] for d in decisions if d["kind"] == "unresolved_gap"}
    absorbed_ids = {d["opening_id"] for d in decisions if d["kind"] == "window_absorbed"}
    for c in components:
        if c["category"] in ("door", "window") and c.get("opening_id") in unresolved_ids:
            issues.append(dict(kind="unresolved_filled", component_id=c["component_id"], opening_id=c["opening_id"], severity="高"))
        if c["category"] == "window" and c.get("opening_id") in absorbed_ids:
            issues.append(dict(kind="duplicate_absorbed_window", component_id=c["component_id"], opening_id=c["opening_id"], severity="高"))

    # 6. 围护绝对标高越层检查
    for sid, (z0, z1) in storey_bounds.items():
        for c in components:
            if c["storey_id"] != sid:
                continue
            if c["category"] in ("wall_segment", "wall_lintel", "wall_sill", "door", "window", "curtain_wall", "curtain_panel"):
                if c["z0_mm"] < z0 - TOL or c["z1_mm"] > z1 + TOL:
                    issues.append(
                        dict(
                            kind="elevation_out_of_storey",
                            component_id=c["component_id"],
                            storey_id=sid,
                            z_mm=[c["z0_mm"], c["z1_mm"]],
                            expected_mm=[z0, z1],
                            severity="高",
                        )
                    )

    # 7. 楼梯与上层楼板净空核查（平面投影内若有楼板则检查竖向净空 >= stairs_min_headroom_mm）
    stair_checks = []
    slabs = [(c["component_id"], c["storey_id"], c["z0_mm"], c["z1_mm"], Polygon(c["profile_mm"], c.get("holes_mm") or [])) for c in components if c["category"] == "slab"]
    for c in components:
        if c["category"] == "stair_flight":
            s_x, s_y = c["start_mm"]
            e_x, e_y = c["end_mm"]
            fbox = box(min(s_x, e_x), min(c["y0_mm"], c["y1_mm"], s_y, e_y), max(s_x, e_x), max(c["y0_mm"], c["y1_mm"], s_y, e_y))
            fz0, fz1 = c["z0_mm"], c["z1_mm"]
            for slid, sl_sid, slz0, slz1, slpoly in slabs:
                inter = fbox.intersection(slpoly).area
                if inter > 100.0 and slz1 > fz0 and (slz0 - fz1) < stairs_min_headroom_mm:
                    stair_checks.append(dict(flight_id=c["component_id"], slab_id=slid, slab_storey=sl_sid, overlap_mm2=round(inter, 2), clearance_mm=round(slz0 - fz1, 2)))
                    issues.append(dict(kind="stair_blocked_by_slab", flight_id=c["component_id"], slab_id=slid, overlap_mm2=round(inter, 2), clearance_mm=round(slz0 - fz1, 2), severity="高"))
        elif c["category"] == "stair_landing":
            lbox = box(c["x0_mm"], c["y0_mm"], c["x1_mm"], c["y1_mm"])
            lz1 = c["z1_mm"]
            for slid, sl_sid, slz0, slz1, slpoly in slabs:
                inter = lbox.intersection(slpoly).area
                if inter > 100.0 and slz1 > c["z0_mm"] and (slz0 - lz1) < stairs_min_headroom_mm:
                    stair_checks.append(dict(landing_id=c["component_id"], slab_id=slid, slab_storey=sl_sid, overlap_mm2=round(inter, 2), clearance_mm=round(slz0 - lz1, 2)))
                    issues.append(dict(kind="stair_landing_low_headroom", landing_id=c["component_id"], slab_id=slid, clearance_mm=round(slz0 - lz1, 2), severity="高"))

    return dict(
        ok=not issues,
        issue_count=len(issues),
        issues=issues,
        column_wall_overlaps=len(col_wall_overlaps),
        column_wall_contacts=col_wall_contacts,
        infill_wall_overlaps=len(infill_overlaps),
        infill_curtain_wall_overlaps=len(infill_cw_overlaps),
        infill_column_overlaps=len(infill_col_overlaps),
        stair_headroom_hits=len(stair_checks),
        stair_checks=stair_checks,
        unresolved_kept=len(unresolved_ids),
        absorbed_windows=len(absorbed_ids),
    )
