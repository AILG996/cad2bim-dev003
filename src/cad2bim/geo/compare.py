"""P20 多建、漏建与版本对比。只对照已放行批次，不读取参考模型。"""

from collections import Counter

from shapely import Polygon, hausdorff_distance

from cad2bim.geo.column_sections import require

TOL = 0.01
STRUCTURE = ("column", "beam", "slab", "foundation", "roof", "step", "gable")
ADDED = ("wall_run", "wall_lintel", "wall_sill")
ENVELOPE = ("wall_segment", "door", "window", "curtain_wall", "curtain_panel")
VERTICAL = ("stair", "stair_flight", "stair_landing", "railing")


def expected_inventory(p11, p12, p13, p15, p16, p17, p18):
    frame = p12["groups"]["frame"]
    raft = p13["groups"]["raft"]
    roof = p13["groups"]["roof"]
    steps = p13["groups"]["steps"]
    gable = p13["groups"]["gable"]
    require(p11.get("ok") and p12.get("ok") and p13.get("ok"), "结构上游未放行")
    require(p15.get("ok") and p16.get("ok") and p17.get("ok") and p18.get("ok"), "围护上游未放行")
    absorbed = len(p17.get("absorbed_windows") or [])
    return dict(
        wall_segment=p15["segments"],
        door=p16["doors"],
        window=p16["windows"] - absorbed,
        curtain_wall=p17["bands"],
        curtain_panel=p17["panels"],
        stair=p18["stairs"],
        stair_flight=p18["flights"],
        stair_landing=p18["landings"],
        railing=p18["stair_rails"] + p18["terrace_rails"],
        column=p11["accepted"],
        beam=frame["beams"],
        slab=frame["slabs"],
        foundation=raft["count"],
        roof=roof["count"],
        step=steps["count"],
        gable=gable["count"],
    )


def actual_inventory(components):
    counts = Counter(item["category"] for item in components)
    return dict(counts)


def inventory_rows(expected, actual):
    rows = []
    for category in sorted(set(expected) | set(actual)):
        want = expected.get(category, 0)
        got = actual.get(category, 0)
        rows.append(
            dict(
                category=category,
                expected=want,
                actual=got,
                missing=max(0, want - got),
                extra=max(0, got - want),
                added=category in ADDED,
            )
        )
    return rows


def parent_errors(components, runs):
    ids = {item["component_id"] for item in components}
    allowed = ids | {run["run_id"] for run in runs}
    errors = []
    for item in components:
        parent = item.get("parent_id")
        if parent is not None and parent not in allowed:
            errors.append(dict(component_id=item["component_id"], parent_id=parent))
        seen = set()
        cursor = parent
        while cursor is not None and cursor in ids:
            if cursor in seen:
                errors.append(dict(component_id=item["component_id"], parent_id=parent, cycle=True))
                break
            seen.add(cursor)
            cursor = next(
                (item2.get("parent_id") for item2 in components if item2["component_id"] == cursor),
                None,
            )
    return errors


def duplicate_ids(components):
    counts = Counter(item["component_id"] for item in components)
    return [key for key, value in counts.items() if value > 1]


def shape_shift(first, second):
    if len(first) != len(second):
        return hausdorff_distance(Polygon(first), Polygon(second))
    return max(
        ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
        for a, b in zip(first, second)
    )


def geometry_shifts(components, walls, openings, bands, stairs, rails):
    wall_map = {row["id"]: row for row in walls}
    opening_map = {row["opening_id"]: row for row in openings}
    band_map = {row["band_id"]: row for row in bands}
    panel_map = {panel["panel_id"]: panel for band in bands for panel in band["panels"]}
    stair_map = {row["stair_id"]: row for row in stairs}
    flight_map = {flight["flight_id"]: flight for stair in stairs for flight in stair["flights"]}
    landing_map = {stair["landing"]["landing_id"]: stair["landing"] for stair in stairs}
    rail_map = {row["rail_id"]: row for row in rails}
    rows = []
    for item in components:
        shift = None
        if item["category"] == "wall_segment":
            source = wall_map.get(item["component_id"])
            if source:
                shift = shape_shift(item["profile_mm"], source["profile_mm"])
        elif item["category"] in ("door", "window"):
            source = opening_map.get(item.get("opening_id"))
            if source:
                shift = shape_shift(item["profile_mm"], source["void_profile_mm"])
        elif item["category"] == "curtain_wall":
            source = band_map.get(item["component_id"])
            if source:
                shift = max(
                    abs(item["u0_mm"] - source["u0_mm"]),
                    abs(item["u1_mm"] - source["u1_mm"]),
                    abs(item["z0_mm"] - source["z0_mm"]),
                    abs(item["z1_mm"] - source["z1_mm"]),
                )
        elif item["category"] == "curtain_panel":
            source = panel_map.get(item["component_id"])
            if source:
                shift = max(
                    abs(item["u0_mm"] - source["u0_mm"]),
                    abs(item["u1_mm"] - source["u1_mm"]),
                    abs(item["z0_mm"] - source["z0_mm"]),
                    abs(item["z1_mm"] - source["z1_mm"]),
                )
        elif item["category"] == "stair":
            source = stair_map.get(item["component_id"])
            if source:
                shift = max(
                    abs(item["z0_mm"] - source["z_bottom_mm"]),
                    abs(item["z1_mm"] - source["z_top_mm"]),
                )
        elif item["category"] == "stair_flight":
            source = flight_map.get(item["component_id"])
            if source:
                shift = max(
                    abs(item["run_mm"] - source["run_mm"]),
                    abs(item["width_mm"] - source["width_mm"]),
                )
        elif item["category"] == "stair_landing":
            source = landing_map.get(item["component_id"])
            if source:
                shift = max(
                    abs(item["x0_mm"] - source["x0_mm"]),
                    abs(item["y0_mm"] - source["y0_mm"]),
                    abs(item["z1_mm"] - source["z_top_mm"]),
                )
        elif item["category"] == "railing":
            source = rail_map.get(item["component_id"])
            if source:
                shift = max(
                    abs(item["length_mm"] - source["length_mm"]),
                    abs(item["z_top_mm"] - source["z_top_mm"]),
                )
        if shift is not None and shift > TOL:
            rows.append(dict(component_id=item["component_id"], shift_mm=round(shift, 6)))
    return rows


def version_rows(before, after):
    rows = []
    for category in sorted(set(before) | set(after)):
        old = before.get(category, 0)
        new = after.get(category, 0)
        if new > old:
            status = "新增"
        elif new < old:
            status = "移除"
        else:
            status = "不变"
        rows.append(dict(category=category, before=old, after=new, delta=new - old, status=status))
    return rows


def build(expected, actual, components, runs, walls, openings, bands, stairs, rails, before):
    rows = inventory_rows(expected, actual)
    missing = [row for row in rows if row["missing"] > 0]
    extra = [row for row in rows if row["extra"] > 0 and not row["added"]]
    parents = parent_errors(components, runs)
    duplicates = duplicate_ids(components)
    shifts = geometry_shifts(components, walls, openings, bands, stairs, rails)
    versions = version_rows(before, actual)
    issues = []
    for row in missing:
        severity = "高" if row["category"] in STRUCTURE else "中"
        issues.append(
            dict(
                issue_id="M-" + row["category"],
                kind="missing",
                category=row["category"],
                expected=row["expected"],
                actual=row["actual"],
                severity=severity,
                note="上游已放行，P19 模型未包含",
            )
        )
    for row in extra:
        issues.append(
            dict(
                issue_id="E-" + row["category"],
                kind="overbuilt",
                category=row["category"],
                expected=row["expected"],
                actual=row["actual"],
                severity="中",
                note="数量超过上游清单且不属于 P19 新增补洞",
            )
        )
    for row in parents:
        issues.append(
            dict(
                issue_id="P-" + row["component_id"],
                kind="parent",
                category="parent",
                expected=0,
                actual=1,
                severity="高",
                note="父级不存在或成环 " + str(row),
            )
        )
    for row in duplicates:
        issues.append(
            dict(
                issue_id="D-" + row,
                kind="duplicate",
                category="duplicate",
                expected=1,
                actual=2,
                severity="高",
                note="构件编号重复",
            )
        )
    for row in shifts:
        issues.append(
            dict(
                issue_id="S-" + row["component_id"],
                kind="shift",
                category="shift",
                expected=0,
                actual=row["shift_mm"],
                severity="中",
                note="与上游几何偏差超过 0.01 mm",
            )
        )
    summary = dict(
        expected_total=sum(expected.values()),
        actual_total=len(components),
        missing_total=sum(row["missing"] for row in rows),
        missing_structure=sum(row["missing"] for row in rows if row["category"] in STRUCTURE),
        overbuilt_total=sum(row["extra"] for row in rows if not row["added"]),
        parent_errors=len(parents),
        duplicates=len(duplicates),
        shifts=len(shifts),
        issues=len(issues),
        high=sum(1 for row in issues if row["severity"] == "高"),
        added_components=sum(row["extra"] for row in rows if row["added"]),
        version_added=[row for row in versions if row["status"] == "新增"],
        version_removed=[row for row in versions if row["status"] == "移除"],
        ok=True,
    )
    return rows, issues, versions, summary


def demos():
    return [
        dict(
            id="D1",
            title="12 根柱漏建",
            expect=dict(category="column", expected=12, actual=0, missing=12),
            note="P11 已放行 12 根柱，P19 合并模型只含围护与楼梯。",
        ),
        dict(
            id="D2",
            title="梁板漏建",
            expect=dict(beam=11, slab=11, missing=22),
            note="P12 二层 11 梁段、11 板区未进入 P19。",
        ),
        dict(
            id="D3",
            title="C2427 并入幕墙",
            expect=dict(before=4, after=3, removed=1),
            note="O002 并入 CW01，版本对比应只少这一扇窗。",
        ),
    ]
