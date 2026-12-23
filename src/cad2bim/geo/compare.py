"""P20 多建、漏建与版本对比。只对照已放行批次，不读取参考模型。"""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from shapely import Polygon, hausdorff_distance

from cad2bim.geo.column_sections import require

TOL = 0.01
STRUCTURE = ("column", "beam", "slab", "foundation", "roof")
ADDED = ("wall_run", "wall_lintel", "wall_sill")
ENVELOPE = ("wall_segment", "door", "window", "curtain_wall", "curtain_panel")
VERTICAL = ("stair", "stair_flight", "stair_landing", "railing")

EXCLUDED_P12_GROUPS = {
    "drop": "异题 002 降板样例，不属当前题实图",
    "before": "模拟测试组（T1/demo.json），非实图构件",
    "demo": "模拟测试组（T1/demo.json），非实图构件",
}
EXCLUDED_P13_GROUPS = {
    "steps": "TEST 手算分阶测试件（demo.json），非实图台阶",
    "gable": "TEST 手算双坡测试件（demo.json），非实图山墙",
}
TEST_STOREYS = {"TEST", "T1", "DEMO"}
TEST_SHEETS = {"模拟", "试验"}
TEST_VIEWS = {"测试跨", "分阶手算", "双坡手算"}


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_test_element(item):
    """识别 TEST / 模拟手算测试件。"""
    storey = str(item.get("storey_id") or "").strip().upper()
    if storey in TEST_STOREYS:
        return True
    element_id = str(item.get("element_id") or item.get("component_id") or "").strip().upper()
    if element_id.startswith(("TEST-", "DEMO-")):
        return True
    prov = item.get("provenance")
    if isinstance(prov, dict):
        file_name = str(prov.get("file") or "").strip().lower()
        if file_name.endswith("demo.json") or "demo" in Path(file_name).name:
            return True
        if str(prov.get("sheet") or "").strip() in TEST_SHEETS:
            return True
        if str(prov.get("view_id") or "").strip() in TEST_VIEWS:
            return True
    return False


def extract_case_key(item, fallback_case_key=None):
    """从构件或来源元数据中提取题号 case_key。"""
    direct = item.get("case_key")
    if direct:
        return str(direct)
    prov = item.get("provenance")
    if isinstance(prov, dict):
        view_id = str(prov.get("view_id") or "")
        if "/" in view_id and ":" in view_id.split("/", 1)[0]:
            return view_id.split("/", 1)[0]
        group = str(prov.get("group") or "")
        parts = group.split(":")
        if len(parts) >= 2 and parts[0] and parts[1]:
            return f"{parts[0]}:{parts[1]}"
    return fallback_case_key


def normalize_structure_category(item, group_name=None):
    """将上游结构元素映射到统一结构类别，单独区分 footing 与 slab/ROOF。"""
    category = str(item.get("category") or "").strip().lower()
    predefined = str(item.get("predefined_type") or "").strip().upper()
    ifc_class = str(item.get("ifc_class") or "").strip()
    if category == "footing" or ifc_class == "IfcFooting" or group_name == "raft":
        return "foundation"
    if (category == "slab" and predefined == "ROOF") or group_name == "roof":
        return "roof"
    return category


def load_elements_file(path):
    """读取 canonical_elements.json（列表）或 parts*.json（含 elements 的对象）。"""
    path = Path(path)
    require(path.is_file(), "结构构件文件不存在 " + str(path))
    data = json.loads(path.read_text("utf8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("elements"), list):
        return data["elements"]
    raise ValueError("无法解析结构构件文件 " + str(path))


def _resolve_p07_path(report):
    value = report.get("p07_report") or report.get("p07")
    if not value:
        return None
    return str(Path(value).resolve())


def _report_case_key(report, pack_hint=None):
    if report.get("case_key"):
        return str(report["case_key"])
    if report.get("case_id"):
        pack = pack_hint or "sample"
        return f"{pack}:{report['case_id']}"
    return None


def _check_p11_lineage(module_name, cited_p11, active_p11, active_p11_report, active_columns_sha):
    cited = Path(cited_p11).resolve()
    active = Path(active_p11).resolve()
    if cited == active:
        return None
    require(cited.is_dir(), f"串批: {module_name} 引用的 P11 目录不存在 {cited}")
    cited_report_path = cited / "report.json"
    cited_cols_path = cited / "batch" / "parts_columns.json"
    require(cited_report_path.is_file() and cited_cols_path.is_file(), f"串批: {module_name} 引用的 P11 文件不全 {cited}")
    cited_report = json.loads(cited_report_path.read_text("utf8"))
    require(
        _resolve_p07_path(cited_report) == _resolve_p07_path(active_p11_report),
        f"串批: {module_name} 引用的 P11 与当前 P11 的 P07 不一致",
    )
    require(
        cited_report.get("sha256") == active_p11_report.get("sha256"),
        f"串批: {module_name} 引用的 P11 与当前 P11 的 structure.dxf 指纹不一致",
    )
    cited_cols_sha = _file_sha256(cited_cols_path)
    require(
        cited_cols_sha == active_columns_sha,
        f"串批: {module_name} 引用的 P11 柱清单哈希与当前 P11 不一致",
    )
    return dict(
        module=module_name,
        cited_p11=str(cited),
        active_p11=str(active),
        p11_equivalent=True,
        columns_sha256=cited_cols_sha,
        note=f"{module_name} 引用较早 P11（{cited.name}），已核对 P07、structure.dxf 与柱清单 SHA-256 与当前 P11（{active.name}）完全一致",
    )


def _group_elements_path(base_dir, group_info, group_name):
    p08 = group_info.get("p08")
    if p08:
        candidate = Path(p08) / "canonical_elements.json"
        if candidate.is_file():
            return candidate.resolve()
    fallback = Path(base_dir) / group_name / "parts.json"
    if fallback.is_file():
        return fallback.resolve()
    raise ValueError(f"缺少结构分组构件文件 {group_name} ({base_dir})")


def collect_structure_expected(
    p11_dir,
    p12_dir,
    p13_dir,
    case_key,
    *,
    p07_path=None,
    p12_groups=("frame",),
    p13_groups=("raft", "roof"),
):
    """按显式绑定的 P11/P12/P13 批次读取实图结构预期清单，校验串批、异题、TEST 与重号。"""
    p11_dir = Path(p11_dir).resolve()
    p12_dir = Path(p12_dir).resolve()
    p13_dir = Path(p13_dir).resolve()
    p11_report = json.loads((p11_dir / "report.json").read_text("utf8"))
    p12_report = json.loads((p12_dir / "report.json").read_text("utf8"))
    p13_report = json.loads((p13_dir / "report.json").read_text("utf8"))

    require(p11_report.get("ok") and p11_report.get("run_id") == p11_dir.name, "P11 批次未放行或目录不符")
    require(p12_report.get("ok") and p12_report.get("run_id") == p12_dir.name, "P12 批次未放行或目录不符")
    require(p13_report.get("ok") and p13_report.get("run_id") == p13_dir.name, "P13 批次未放行或目录不符")

    pack = case_key.split(":", 1)[0]
    p11_case = _report_case_key(p11_report, pack)
    p13_case = _report_case_key(p13_report, pack)
    require(p11_case == case_key, f"异题: P11 属于 {p11_case}，当前为 {case_key}")
    require(p13_case == case_key, f"异题: P13 属于 {p13_case}，当前为 {case_key}")

    p07_p11 = _resolve_p07_path(p11_report)
    p07_p12 = _resolve_p07_path(p12_report)
    p07_p13 = _resolve_p07_path(p13_report)
    expected_p07 = str(Path(p07_path).resolve()) if p07_path else p07_p11
    require(expected_p07 and p07_p11 == expected_p07, f"串批: P11 的 P07 不一致 ({p07_p11})")
    require(p07_p12 == expected_p07, f"串批: P12 的 P07 不一致 ({p07_p12} != {expected_p07})")
    require(p07_p13 == expected_p07, f"串批: P13 的 P07 不一致 ({p07_p13} != {expected_p07})")

    p11_cols_path = (p11_dir / "batch" / "parts_columns.json").resolve()
    p11_cols_sha = _file_sha256(p11_cols_path)
    lineage_notes = []
    for mod_name, rep in (("P12", p12_report), ("P13", p13_report)):
        if rep.get("p11"):
            note = _check_p11_lineage(mod_name, rep["p11"], p11_dir, p11_report, p11_cols_sha)
            if note:
                lineage_notes.append(note)

    items = []
    sources = []
    excluded_groups = []
    seen_ids = set()

    def ingest(module_name, run_id, group_name, file_path):
        file_sha = _file_sha256(file_path)
        elements = load_elements_file(file_path)
        sources.append(
            dict(
                module=module_name,
                run_id=run_id,
                group=group_name,
                path=str(file_path),
                sha256=file_sha,
                count=len(elements),
            )
        )
        for element in elements:
            eid = str(element.get("element_id") or "").strip()
            require(eid, f"{module_name}/{group_name} 存在空构件编号")
            require(not is_test_element(element), f"TEST 混入: {module_name}/{group_name} 包含测试件 {eid}")
            elem_case = extract_case_key(element, fallback_case_key=case_key)
            require(elem_case == case_key, f"异题混入: {module_name}/{group_name} 的 {eid} 属于 {elem_case}，非 {case_key}")
            require(eid not in seen_ids, f"重复编号: 上游结构存在重复 element_id {eid}")
            seen_ids.add(eid)
            cat = normalize_structure_category(element, group_name=group_name)
            require(cat in STRUCTURE, f"非放行结构类别: {cat} ({eid})")
            items.append(
                dict(
                    element_id=eid,
                    category=cat,
                    storey_id=element.get("storey_id"),
                    ifc_class=element.get("ifc_class"),
                    predefined_type=element.get("predefined_type"),
                    geometry_type=element.get("geometry_type"),
                    z_bottom_mm=element.get("z_bottom_mm"),
                    z_top_mm=element.get("z_top_mm"),
                    module=module_name,
                    run_id=run_id,
                    group=group_name,
                    source_path=str(file_path),
                    source_sha256=file_sha,
                    element=element,
                )
            )

    ingest("P11", p11_report["run_id"], "columns", p11_cols_path)
    require(len(items) == p11_report["accepted"], "P11 柱清单数量与 report.accepted 不符")

    p12_all_groups = p12_report.get("groups") or {}
    for gname in p12_groups:
        require(gname in p12_all_groups, f"P12 缺少放行分组 {gname}")
        ingest("P12", p12_report["run_id"], gname, _group_elements_path(p12_dir, p12_all_groups[gname], gname))
    for gname, ginfo in p12_all_groups.items():
        if gname not in p12_groups:
            excluded_groups.append(
                dict(
                    module="P12",
                    group=gname,
                    count=ginfo.get("count", 0),
                    reason=EXCLUDED_P12_GROUPS.get(gname, "未列入实图放行分组"),
                )
            )

    p13_all_groups = p13_report.get("groups") or {}
    for gname in p13_groups:
        require(gname in p13_all_groups, f"P13 缺少放行分组 {gname}")
        ingest("P13", p13_report["run_id"], gname, _group_elements_path(p13_dir, p13_all_groups[gname], gname))
    for gname, ginfo in p13_all_groups.items():
        if gname not in p13_groups:
            excluded_groups.append(
                dict(
                    module="P13",
                    group=gname,
                    count=ginfo.get("count", 0),
                    reason=EXCLUDED_P13_GROUPS.get(gname, "未列入实图放行分组"),
                )
            )

    counts = {cat: 0 for cat in STRUCTURE}
    expected_ids = defaultdict(list)
    for row in items:
        counts[row["category"]] += 1
        expected_ids[row["category"]].append(row["element_id"])

    return dict(
        case_key=case_key,
        p07=expected_p07,
        items=items,
        counts=counts,
        expected_ids=dict(expected_ids),
        sources=sources,
        excluded_groups=excluded_groups,
        lineage_notes=lineage_notes,
    )


def expected_inventory(p11, p12, p13, p15, p16, p17, p18, case_key=None):
    """按上游已放行报告汇总实图应有构件数，排除 P13 的 TEST steps/gable 与 P12 非实图分组。"""
    frame = p12["groups"]["frame"]
    raft = p13["groups"]["raft"]
    roof = p13["groups"]["roof"]
    require(p11.get("ok") and p12.get("ok") and p13.get("ok"), "结构上游未放行")
    require(p15.get("ok") and p16.get("ok") and p17.get("ok") and p18.get("ok"), "围护上游未放行")

    ref_case = case_key
    for rep in (p18, p17, p16, p15, p13):
        if rep.get("case_key"):
            if ref_case is None:
                ref_case = str(rep["case_key"])
            else:
                require(str(rep["case_key"]) == ref_case, f"异题: 上游报告属于 {rep['case_key']}，预期 {ref_case}")
    if ref_case and p11.get("case_id"):
        pack = ref_case.split(":", 1)[0]
        p11_case = _report_case_key(p11, pack)
        require(p11_case == ref_case, f"异题: P11 属于 {p11_case}，预期 {ref_case}")

    p07s = {val for val in (_resolve_p07_path(p11), _resolve_p07_path(p12), _resolve_p07_path(p13)) if val}
    require(len(p07s) <= 1, f"串批: P11/P12/P13 引用了不同 P07 批次 {sorted(p07s)}")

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
    )


def derive_expected_ids(walls, openings, bands, stairs, rails, absorbed_windows=None, structure_items=None):
    """由上游构件列表生成按类别分组的预期 component_id 列表，供集合差核对。"""
    absorbed = set(absorbed_windows or [])
    by_cat = {}
    if walls:
        by_cat["wall_segment"] = [row["id"] for row in walls]
    if openings:
        doors = ["D-" + row["opening_id"] for row in openings if row.get("category") == "door"]
        windows = [
            "WIN-" + row["opening_id"]
            for row in openings
            if row.get("category") == "window" and row["opening_id"] not in absorbed
        ]
        if doors or any(row.get("category") == "door" for row in openings):
            by_cat["door"] = doors
        if windows or any(row.get("category") == "window" for row in openings):
            by_cat["window"] = windows
    if bands:
        by_cat["curtain_wall"] = [row["band_id"] for row in bands]
        by_cat["curtain_panel"] = [panel["panel_id"] for row in bands for panel in row.get("panels", [])]
    if stairs:
        by_cat["stair"] = [row["stair_id"] for row in stairs]
        by_cat["stair_flight"] = [flight["flight_id"] for row in stairs for flight in row.get("flights", [])]
        by_cat["stair_landing"] = [row["landing"]["landing_id"] for row in stairs if row.get("landing")]
    if rails:
        by_cat["railing"] = [row["rail_id"] for row in rails]
    if structure_items:
        grouped = defaultdict(list)
        for item in structure_items:
            cat = item.get("category") or normalize_structure_category(item)
            eid = item.get("element_id") or item.get("component_id")
            grouped[cat].append(eid)
        for cat, ids in grouped.items():
            by_cat[cat] = ids
    return by_cat


def actual_inventory(components):
    counts = Counter(item["category"] for item in components)
    return dict(counts)


def inventory_rows(expected, actual, expected_ids=None, components=None):
    rows = []
    actual_by_cat = defaultdict(list)
    if components is not None:
        for item in components:
            actual_by_cat[item["category"]].append(item["component_id"])
    categories = sorted(set(expected) | set(actual) | set(expected_ids or {}))
    for category in categories:
        want = expected.get(category, len(expected_ids[category]) if expected_ids and category in expected_ids else 0)
        got = actual.get(category, 0)
        missing_ids = []
        extra_ids = []
        if expected_ids is not None and category in expected_ids and components is not None:
            want_set = set(expected_ids[category])
            got_set = set(actual_by_cat.get(category, []))
            missing_ids = sorted(want_set - got_set)
            extra_ids = sorted(got_set - want_set)
            missing = len(missing_ids)
            extra = len(extra_ids)
        else:
            missing = max(0, want - got)
            extra = max(0, got - want)
        row = dict(
            category=category,
            expected=want,
            actual=got,
            missing=missing,
            extra=extra,
            added=category in ADDED,
        )
        if missing_ids:
            row["missing_ids"] = missing_ids
        if extra_ids:
            row["extra_ids"] = extra_ids
        rows.append(row)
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


def test_leak_components(components):
    return [item["component_id"] for item in components if is_test_element(item)]


def wrong_case_components(components, case_key):
    if not case_key:
        return []
    bad = []
    for item in components:
        found = extract_case_key(item, fallback_case_key=None)
        if found is not None and found != case_key:
            bad.append(dict(component_id=item["component_id"], found=found, expected=case_key))
    return bad


def shape_shift(first, second):
    if len(first) != len(second):
        return hausdorff_distance(Polygon(first), Polygon(second))
    return max(
        ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
        for a, b in zip(first, second)
    )


def geometry_shifts(components, walls, openings, bands, stairs, rails, structure_items=None):
    wall_map = {row["id"]: row for row in walls}
    opening_map = {row["opening_id"]: row for row in openings}
    band_map = {row["band_id"]: row for row in bands}
    panel_map = {panel["panel_id"]: panel for band in bands for panel in band["panels"]}
    stair_map = {row["stair_id"]: row for row in stairs}
    flight_map = {flight["flight_id"]: flight for stair in stairs for flight in stair["flights"]}
    landing_map = {stair["landing"]["landing_id"]: stair["landing"] for stair in stairs}
    rail_map = {row["rail_id"]: row for row in rails}
    struct_map = {}
    for row in structure_items or []:
        raw = row.get("element") if isinstance(row.get("element"), dict) else row
        eid = row.get("element_id") or raw.get("element_id")
        if eid:
            struct_map[eid] = raw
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
        elif item["category"] in STRUCTURE:
            source = struct_map.get(item["component_id"])
            if source:
                deltas = []
                if item.get("profile_mm") or source.get("profile_mm"):
                    if not item.get("profile_mm") or not source.get("profile_mm"):
                        deltas.append(float("inf"))
                    else:
                        deltas.append(shape_shift(item["profile_mm"], source["profile_mm"]))
                if item.get("z0_mm") is not None or source.get("z_bottom_mm") is not None:
                    if item.get("z0_mm") is None or source.get("z_bottom_mm") is None:
                        deltas.append(float("inf"))
                    else:
                        deltas.append(abs(item["z0_mm"] - source["z_bottom_mm"]))
                if item.get("z1_mm") is not None or source.get("z_top_mm") is not None:
                    if item.get("z1_mm") is None or source.get("z_top_mm") is None:
                        deltas.append(float("inf"))
                    else:
                        deltas.append(abs(item["z1_mm"] - source["z_top_mm"]))
                item_verts = item.get("vertices_mm")
                src_verts = source.get("vertices_mm")
                if item_verts is not None or src_verts is not None:
                    if item_verts is None or src_verts is None or len(item_verts) != len(src_verts):
                        deltas.append(float("inf"))
                    elif item_verts:
                        deltas.append(
                            max(
                                ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5
                                for a, b in zip(item_verts, src_verts)
                            )
                        )
                item_faces = item.get("faces")
                src_faces = source.get("faces")
                if item_faces is not None or src_faces is not None:
                    norm_i = sorted(tuple(int(idx) for idx in face) for face in (item_faces or []))
                    norm_s = sorted(tuple(int(idx) for idx in face) for face in (src_faces or []))
                    if item_faces is None or src_faces is None or norm_i != norm_s:
                        deltas.append(float("inf"))
                item_holes = item.get("holes_mm") or []
                src_holes = source.get("holes_mm") or []
                if item_holes or src_holes:
                    if len(item_holes) != len(src_holes):
                        deltas.append(float("inf"))
                    else:
                        for ih, sh in zip(item_holes, src_holes):
                            deltas.append(shape_shift(ih, sh))
                if deltas:
                    shift = max(deltas)
        if shift is not None and shift > TOL:
            rows.append(
                dict(
                    component_id=item["component_id"],
                    shift_mm="mismatch" if shift == float("inf") else round(shift, 6),
                )
            )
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


def build(
    expected,
    actual,
    components,
    runs,
    walls,
    openings,
    bands,
    stairs,
    rails,
    before,
    *,
    expected_ids=None,
    absorbed_windows=None,
    case_key=None,
    structure_items=None,
):
    derived = derive_expected_ids(
        walls,
        openings,
        bands,
        stairs,
        rails,
        absorbed_windows=absorbed_windows,
        structure_items=structure_items,
    )
    merged_expected_ids = dict(derived)
    if expected_ids:
        merged_expected_ids.update(expected_ids)

    rows = inventory_rows(
        expected,
        actual,
        expected_ids=merged_expected_ids if merged_expected_ids else None,
        components=components,
    )
    missing = [row for row in rows if row["missing"] > 0]
    extra = [row for row in rows if row["extra"] > 0 and not row["added"]]
    parents = parent_errors(components, runs)
    duplicates = duplicate_ids(components)
    leaks = test_leak_components(components)
    wrong_cases = wrong_case_components(components, case_key)
    shifts = geometry_shifts(components, walls, openings, bands, stairs, rails, structure_items=structure_items)
    versions = version_rows(before, actual)
    issues = []
    for row in missing:
        severity = "高" if row["category"] in STRUCTURE else "中"
        issue = dict(
            issue_id="M-" + row["category"],
            kind="missing",
            category=row["category"],
            expected=row["expected"],
            actual=row["actual"],
            missing=row["missing"],
            severity=severity,
            note="上游已放行，P19 模型未包含",
        )
        if row.get("missing_ids"):
            issue["missing_ids"] = row["missing_ids"]
            if row["expected"] == row["actual"]:
                issue["note"] = "同数量但编号不匹配，缺少 " + ", ".join(row["missing_ids"][:5])
        issues.append(issue)
    for row in extra:
        issue = dict(
            issue_id="E-" + row["category"],
            kind="overbuilt",
            category=row["category"],
            expected=row["expected"],
            actual=row["actual"],
            extra=row["extra"],
            severity="中",
            note="数量或编号超出上游清单且不属于 P19 新增补洞",
        )
        if row.get("extra_ids"):
            issue["extra_ids"] = row["extra_ids"]
            if row["expected"] == row["actual"]:
                issue["note"] = "同数量但编号被替换，多出 " + ", ".join(row["extra_ids"][:5])
        issues.append(issue)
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
    for cid in leaks:
        issues.append(
            dict(
                issue_id="T-" + cid,
                kind="test_leak",
                category="test_leak",
                expected=0,
                actual=1,
                severity="高",
                note="混入 TEST 或模拟手算测试件 " + cid,
            )
        )
    for row in wrong_cases:
        issues.append(
            dict(
                issue_id="C-" + row["component_id"],
                kind="wrong_case",
                category="wrong_case",
                expected=0,
                actual=1,
                severity="高",
                note=f"异题混入：{row['component_id']} 属于 {row['found']}，非 {row['expected']}",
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
    missing_by_category = {row["category"]: row["missing"] for row in missing}
    id_mismatches = sum(
        1
        for row in rows
        if row["expected"] == row["actual"] and (row["missing"] > 0 or row["extra"] > 0)
    )
    summary = dict(
        expected_total=sum(expected.values()),
        actual_total=len(components),
        missing_total=sum(row["missing"] for row in rows),
        missing_structure=sum(row["missing"] for row in rows if row["category"] in STRUCTURE),
        missing_by_category=missing_by_category,
        overbuilt_total=sum(row["extra"] for row in rows if not row["added"]),
        parent_errors=len(parents),
        duplicates=len(duplicates),
        test_leaks=len(leaks),
        wrong_case=len(wrong_cases),
        id_mismatches=id_mismatches,
        shifts=len(shifts),
        issues=len(issues),
        high=sum(1 for row in issues if row["severity"] == "高"),
        added_components=sum(row["extra"] for row in rows if row["added"]),
        version_added=[row for row in versions if row["status"] == "新增"],
        version_removed=[row for row in versions if row["status"] == "移除"],
        ok=not parents and not duplicates and not leaks and not wrong_cases,
    )
    return rows, issues, versions, summary


def demos():
    return [
        dict(
            id="D1",
            title="12 根柱漏建",
            expect=dict(category="column", expected=12, actual=0, missing=12),
            note="P11 已放行 12 根柱，旧 P19 基线只含围护与楼梯。",
        ),
        dict(
            id="D2",
            title="梁板漏建",
            expect=dict(beam=11, slab=11, missing=22),
            note="P12 二层 11 梁段、11 板区（排除 002 降板和模拟组）未进入旧 P19 基线。",
        ),
        dict(
            id="D3",
            title="排除 TEST 与 C2427 并入幕墙",
            expect=dict(before=4, after=3, removed=1, excluded_test=4),
            note="排除 P13 steps/gable 共 4 个 TEST 手算件；O002 并入 CW01，版本对比只少这一扇窗。",
        ),
    ]
