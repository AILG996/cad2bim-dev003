"""P16 门窗定位与开洞。只消费 P15 的门洞、洞口候选，回查建筑图门窗表与图块。"""

from collections import Counter
from math import hypot
import re

from cad2bim.geo.column_sections import require, transform

CODE_RE = re.compile(r"^([A-Z]+[0-9]+(?:\.[0-9]{2})?)'?$")
SHORT_CODE_RE = re.compile(r"^([A-Z]{1,4}[0-9]{1,5}(?:\.[0-9]{2})?)'?$")
SIZE_RE = re.compile(r"^(\d+)[xX×](\d+)$")
ROW_TOL_MM = 10.0
MATCH_TOL_MM = 20.0
MIN_WIDTH_MM = 300.0
MAX_OVERHANG_MM = 400.0
OVERLAP_RATIO = 0.6
NORMAL_TOL_MM = 500.0
VOID_PAD_MM = 20.0
DOOR_PREFIX = {"M", "FM", "DTM", "TLM", "ZDM", "MLC", "TM", "MC", "JZM", "GM", "D"}
WINDOW_PREFIX = {"C", "BYC", "LC", "GC", "TC", "PC", "BC", "XC", "FDC"}
OPENING_PREFIX = {"DK", "KD"}


def normalize(text):
    return str(text).strip().strip("'\"").replace(" ", "")


def prefix(code):
    match = re.match(r"[A-Z]+", normalize(code))
    return match.group(0) if match else ""


def category(code):
    head = prefix(code)
    if head in DOOR_PREFIX:
        return "door"
    if head in WINDOW_PREFIX:
        return "window"
    if head in OPENING_PREFIX:
        return "opening"
    return None


def sill(code, kind):
    """编号尾数表示窗台高；门与洞口按 0 计。"""
    match = re.search(r"\.(\d{2})'?$", normalize(code))
    if match:
        return int(match.group(1)) * 100
    return 0 if kind in ("door", "opening") else None


def parse_schedule(rows, *, allow_any_layer=True, allow_short_codes=False):
    """优先从 0A-A-TAB 层读门窗表；缺失时自动按编号+同行尺寸启发式探测表格层。"""
    def _collect(only_tab: bool):
        codes = []
        sizes = []
        note = None
        for row in rows:
            if row.get("type") not in ("TEXT", "MTEXT", "ATTRIB"):
                continue
            text = row.get("text", "").strip()
            if "门窗编号表示" in text:
                note = dict(id=row["id"], text=text, layer=row.get("layer"))
            layer = str(row.get("layer") or "")
            if only_tab and layer != "0A-A-TAB":
                continue
            if not only_tab and not any(k in layer.upper() for k in ("TAB", "SCHE", "TABLE", "表", "D&W", "DOOR", "WIN")):
                continue
            if CODE_RE.fullmatch(text):
                if (not allow_short_codes) or category(normalize(text)) is not None:
                    codes.append(row)
            elif allow_short_codes and SHORT_CODE_RE.fullmatch(text) and category(normalize(text)) is not None:
                codes.append(row)
            elif SIZE_RE.fullmatch(text):
                sizes.append(row)
        return codes, sizes, note

    codes, sizes, note = _collect(only_tab=True)
    if (not codes or not sizes) and allow_any_layer:
        codes, sizes, note2 = _collect(only_tab=False)
        note = note or note2
    entries = []
    by_code: dict[str, dict] = {}
    issues = []
    for row in codes:
        x, y = row["anchor_mm"][:2]
        near = [
            size
            for size in sizes
            if abs(size["anchor_mm"][1] - y) <= ROW_TOL_MM
            and 100 < size["anchor_mm"][0] - x < 3000
        ]
        if not near:
            issues.append(
                dict(code=row["text"].strip(), reason="门窗表缺少同行尺寸", id=row["id"])
            )
            continue
        size = min(near, key=lambda item: item["anchor_mm"][0] - x)
        match = SIZE_RE.fullmatch(size["text"].strip())
        require(match is not None, "门窗表尺寸格式不对")
        assert match is not None
        width, height = (int(value) for value in match.groups())
        raw_code = row["text"].strip()
        code = normalize(raw_code)
        item = dict(
            raw_code=raw_code,
            code=code,
            width_mm=width,
            height_mm=height,
            code_id=row["id"],
            size_id=size["id"],
            at=[round(x, 6), round(y, 6)],
        )
        entries.append(item)
        if code in by_code and (
            by_code[code]["width_mm"] != width or by_code[code]["height_mm"] != height
        ):
            issues.append(dict(code=code, reason="同名编号尺寸冲突", id=row["id"]))
        by_code.setdefault(code, item)
    require(entries and by_code, "门窗表为空")
    for item in entries:
        item["category"] = category(item["code"])
        item["sill_mm"] = sill(item["code"], item["category"])
    for item in by_code.values():
        item["category"] = category(item["code"])
        item["sill_mm"] = sill(item["code"], item["category"])
    return dict(entries=entries, by_code=by_code, note=note, issues=issues)


def block_code(instance, schedule):
    """图块属性 A 上的编号优先；只接受门窗表里存在的编号。"""
    for value in instance.get("attribs", {}).values():
        code = normalize(value)
        if code in schedule["by_code"]:
            return code
    return None


def inside(bbox, view, pad=1000.0):
    x, y, u, v = bbox
    a, b, c, d = view
    return not (u < a - pad or x > c + pad or v < b - pad or y > d + pad)


def block_record(instance, matrix, view_bbox, schedule):
    code = block_code(instance, schedule)
    if code is None:
        return None
    raw = instance["bbox_mm"]
    if not inside(raw, view_bbox):
        return None
    corners = [
        transform(matrix, [raw[0], raw[1]]),
        transform(matrix, [raw[2], raw[1]]),
        transform(matrix, [raw[2], raw[3]]),
        transform(matrix, [raw[0], raw[3]]),
    ]
    xs = [point[0] for point in corners]
    ys = [point[1] for point in corners]
    return dict(
        id=instance["id"],
        handle=instance.get("handle"),
        name=instance["name"],
        layer=instance.get("layer"),
        insert_path=instance.get("insert_path", []),
        attribs=instance.get("attribs", {}),
        code=code,
        bbox_mm=[round(min(xs), 6), round(min(ys), 6), round(max(xs), 6), round(max(ys), 6)],
    )


def gap_axis(gap):
    (x0, y0), (x1, y1) = gap["start"], gap["end"]
    length = hypot(x1 - x0, y1 - y0)
    require(length > 0.01, "缺口长度必须大于零")
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    return dict(
        cx=(x0 + x1) / 2,
        cy=(y0 + y1) / 2,
        ux=ux,
        uy=uy,
        length=length,
    )


def project(block, axis):
    x0, y0, x1, y1 = block["bbox_mm"]
    corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    ts = [(x - axis["cx"]) * axis["ux"] + (y - axis["cy"]) * axis["uy"] for x, y in corners]
    ns = [-(x - axis["cx"]) * axis["uy"] + (y - axis["cy"]) * axis["ux"] for x, y in corners]
    return dict(
        span_mm=max(ts) - min(ts),
        depth_mm=max(ns) - min(ns),
        start_mm=min(ts),
        end_mm=max(ts),
        center_mm=(min(ts) + max(ts)) / 2,
        normal_mm=(min(ns) + max(ns)) / 2,
    )


def match(gap, blocks, schedule):
    """同宽图块才算匹配。门扇的开启弧只影响外接框深度，不参与宽度判定。"""
    axis = gap_axis(gap)
    best = None
    for block in blocks:
        entry = schedule["by_code"].get(block["code"])
        if entry is None or entry["category"] is None:
            continue
        item = project(block, axis)
        span_diff = item["span_mm"] - entry["width_mm"]
        gap_exact = (
            abs(axis["length"] - entry["width_mm"]) <= MATCH_TOL_MM
            and 0.0 <= span_diff <= 120.0
            and abs(item["center_mm"]) <= 50.0
        )
        if abs(span_diff) > MATCH_TOL_MM and not gap_exact:
            continue
        if item["span_mm"] < MIN_WIDTH_MM:
            continue
        if item["span_mm"] > axis["length"] + MAX_OVERHANG_MM:
            continue
        low, high = -axis["length"] / 2, axis["length"] / 2
        overlap = max(0.0, min(high, item["end_mm"]) - max(low, item["start_mm"]))
        if overlap < OVERLAP_RATIO * min(axis["length"], item["span_mm"]):
            continue
        if abs(item["normal_mm"]) > gap["thickness_mm"] / 2 + NORMAL_TOL_MM:
            continue
        score = (
            abs(item["span_mm"] - entry["width_mm"]),
            abs(item["center_mm"]),
            abs(item["normal_mm"]),
            block["id"],
        )
        if best is None or score < best["score"]:
            best = dict(block=block, entry=entry, score=score, **item)
    return best


def candidates(gap, blocks, schedule, limit=3):
    axis = gap_axis(gap)
    rows = []
    for block in blocks:
        entry = schedule["by_code"].get(block["code"])
        if entry is None:
            continue
        item = project(block, axis)
        rows.append(
            dict(
                id=block["id"],
                code=block["code"],
                name=block["name"],
                span_mm=round(item["span_mm"], 6),
                width_mm=entry["width_mm"],
                center_mm=round(item["center_mm"], 6),
                normal_mm=round(item["normal_mm"], 6),
                distance_mm=round(
                    hypot(item["center_mm"], item["normal_mm"]), 6
                ),
            )
        )
    return sorted(rows, key=lambda row: row["distance_mm"])[:limit]


def rect(center, axis, half_length, half_depth):
    ux, uy = axis
    nx, ny = -uy, ux
    points = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        points.append(
            [
                round(center[0] + sx * half_length * ux + sy * half_depth * nx, 6),
                round(center[1] + sx * half_length * uy + sy * half_depth * ny, 6),
            ]
        )
    points.append(points[0])
    return points


def opening(gap, found, storey_z):
    axis = gap_axis(gap)
    entry = found["entry"]
    block = found["block"]
    kind = entry["category"]
    width = entry["width_mm"]
    height = entry["height_mm"]
    sill_mm = entry["sill_mm"]
    low, high = -axis["length"] / 2, axis["length"] / 2
    clear_low = max(low, found["center_mm"] - width / 2)
    clear_high = min(high, found["center_mm"] + width / 2)
    clipped = (clear_high - clear_low) - width
    clear_center = (clear_low + clear_high) / 2
    center = [
        round(axis["cx"] + clear_center * axis["ux"], 6),
        round(axis["cy"] + clear_center * axis["uy"], 6),
    ]
    half = (clear_high - clear_low) / 2
    void = (
        rect(center, (axis["ux"], axis["uy"]), half, gap["thickness_mm"] / 2 + VOID_PAD_MM)
        if sill_mm is not None
        else None
    )
    z_bottom = storey_z + sill_mm if sill_mm is not None else None
    z_top = z_bottom + height if z_bottom is not None else None
    area = round((clear_high - clear_low) * (gap["thickness_mm"] + 2 * VOID_PAD_MM), 6)
    volume = (
        round(area * (z_top - z_bottom) / 1_000_000_000, 6)
        if z_bottom is not None and z_top is not None
        else None
    )
    warnings = []
    if clipped < -0.01:
        warnings.append(f"门窗块超出口洞 {round(-clipped, 3)} mm，开洞按洞口裁剪")
    if entry["sill_mm"] is None:
        warnings.append("窗台高度未编码，不能推定")
    if abs(found["span_mm"] - width) > 1:
        warnings.append("图块投影宽度与门窗表相差超过 1 mm")
    if gap["type"] == "door" and kind != "door":
        warnings.append(
            "P15 按疑似门洞提交，门窗表与图块判为" + {"window": "窗", "opening": "洞口"}.get(kind, kind)
        )
    return dict(
        opening_id=None,
        gap_id=gap["id"],
        gap_type=gap["type"],
        category=kind,
        code=entry["code"],
        raw_code=entry["raw_code"],
        width_mm=width,
        height_mm=height,
        sill_mm=sill_mm,
        top_mm=(sill_mm + height) if sill_mm is not None else None,
        z_bottom_mm=z_bottom,
        z_top_mm=z_top,
        storey_base_z_mm=storey_z,
        host_wall_id=gap["before"],
        adjacent_walls=[gap["before"], gap["after"]],
        wall_thickness_mm=gap["thickness_mm"],
        gap_length_mm=gap["length_mm"],
        jamb_mm=[
            round(clear_low - low, 6),
            round(high - clear_high, 6),
        ],
        clipped_mm=round(max(0.0, -clipped), 6),
        center_mm=center,
        start_mm=[
            round(center[0] - half * axis["ux"], 6),
            round(center[1] - half * axis["uy"], 6),
        ],
        end_mm=[
            round(center[0] + half * axis["ux"], 6),
            round(center[1] + half * axis["uy"], 6),
        ],
        axis=[round(axis["ux"], 6), round(axis["uy"], 6)],
        void_depth_mm=(
            round(gap["thickness_mm"] + 2 * VOID_PAD_MM, 6) if sill_mm is not None else None
        ),
        void_profile_mm=void,
        void_area_mm2=area if void is not None else None,
        void_volume_m3=volume,
        block=dict(
            id=block["id"],
            handle=block.get("handle"),
            name=block["name"],
            layer=block["layer"],
            insert_path=block["insert_path"],
            attribs=block["attribs"],
            bbox_mm=block["bbox_mm"],
            span_mm=round(found["span_mm"], 6),
            depth_mm=round(found["depth_mm"], 6),
            center_mm=round(found["center_mm"], 6),
            normal_mm=round(found["normal_mm"], 6),
        ),
        schedule=dict(
            code=entry["code"],
            raw_code=entry["raw_code"],
            width_mm=entry["width_mm"],
            height_mm=entry["height_mm"],
            code_id=entry["code_id"],
            size_id=entry["size_id"],
        ),
        confidence="high" if not warnings and abs(clipped) <= 0.01 else "medium",
        warnings=warnings,
        reason=None,
        candidates=[],
        provenance=dict(
            source_type="explicit_drawing",
            gap=gap["id"],
            block=block["id"],
            block_name=block["name"],
            attribs=block["attribs"],
            schedule=[entry["code_id"], entry["size_id"]],
        ),
    )


def unresolved(gap, blocks, schedule):
    return dict(
        opening_id=None,
        gap_id=gap["id"],
        gap_type=gap["type"],
        category="unresolved",
        code=None,
        raw_code=None,
        width_mm=None,
        height_mm=None,
        sill_mm=None,
        top_mm=None,
        z_bottom_mm=None,
        z_top_mm=None,
        host_wall_id=gap["before"],
        adjacent_walls=[gap["before"], gap["after"]],
        wall_thickness_mm=gap["thickness_mm"],
        gap_length_mm=gap["length_mm"],
        jamb_mm=[0.0, 0.0],
        clipped_mm=0.0,
        center_mm=[
            round((gap["start"][0] + gap["end"][0]) / 2, 6),
            round((gap["start"][1] + gap["end"][1]) / 2, 6),
        ],
        start_mm=gap["start"],
        end_mm=gap["end"],
        axis=[
            round(gap_axis(gap)["ux"], 6),
            round(gap_axis(gap)["uy"], 6),
        ],
        void_depth_mm=None,
        void_profile_mm=None,
        void_area_mm2=None,
        void_volume_m3=None,
        block=None,
        schedule=None,
        confidence="none",
        warnings=["附近没有与洞口同宽的门窗块"],
        reason="缺少同宽门窗块或门窗表编号",
        candidates=candidates(gap, blocks, schedule),
        provenance=dict(source_type="explicit_drawing", gap=gap["id"]),
    )


def build(gaps, blocks, schedule, storey_z, walls):
    eligible = [row for row in gaps if row["type"] in ("door", "opening")]
    excluded = Counter(row["type"] for row in gaps if row["type"] not in ("door", "opening"))
    result = []
    for gap in eligible:
        require(gap["before"] in walls and gap["after"] in walls, "墙段编号缺失")
        host = walls[gap["before"]]
        require(
            abs(host["thickness_mm"] - gap["thickness_mm"]) <= 0.01,
            "缺口厚度与宿主墙不符",
        )
        center = [
            (gap["start"][0] + gap["end"][0]) / 2,
            (gap["start"][1] + gap["end"][1]) / 2,
        ]
        (x0, y0), (x1, y1) = host["centerline_mm"]
        length = hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        distance = abs((center[0] - x0) * (-uy) + (center[1] - y0) * ux)
        require(distance <= 0.01, "缺口不在宿主墙中线上")
        found = match(gap, blocks, schedule)
        if found is None:
            row = unresolved(gap, blocks, schedule)
        else:
            row = opening(gap, found, storey_z)
        row["host_run_id"] = walls[gap["before"]].get("run_id")
        row["host_wall"] = dict(
            id=walls[gap["before"]]["id"],
            thickness_mm=walls[gap["before"]]["thickness_mm"],
            centerline_mm=walls[gap["before"]]["centerline_mm"],
            run_id=walls[gap["before"]].get("run_id"),
        )
        result.append(row)
    result.sort(key=lambda row: row["gap_id"])
    for number, row in enumerate(result, 1):
        row["opening_id"] = f"O{number:03d}"
    summary = dict(
        gaps_total=len(gaps),
        eligible=len(eligible),
        excluded=dict(excluded),
        resolved=sum(row["category"] in ("door", "window", "opening") for row in result),
        doors=sum(row["category"] == "door" for row in result),
        windows=sum(row["category"] == "window" for row in result),
        openings=sum(row["category"] == "opening" for row in result),
        unresolved=sum(row["category"] == "unresolved" for row in result),
        door_width_mm=sum(
            row["width_mm"] for row in result if row["category"] == "door"
        ),
        window_width_mm=sum(
            row["width_mm"] for row in result if row["category"] == "window"
        ),
        voids=sum(row["void_profile_mm"] is not None for row in result),
        void_volume_m3=round(
            sum(
                row["void_volume_m3"]
                for row in result
                if row["void_volume_m3"] is not None
            ),
            6,
        ),
        filled_mm=0,
        wall_added_mm=0,
        ok=True,
    )
    return result, summary


def demos():
    schedule = dict(
        by_code={
            "M0924": dict(
                code="M0924",
                raw_code="M0924",
                width_mm=900,
                height_mm=2400,
                category="door",
                sill_mm=0,
                code_id="T-M",
                size_id="T-MS",
            ),
            "C0815.09": dict(
                code="C0815.09",
                raw_code="C0815.09",
                width_mm=800,
                height_mm=1500,
                category="window",
                sill_mm=900,
                code_id="T-C",
                size_id="T-CS",
            ),
            "TLM2727": dict(
                code="TLM2727",
                raw_code="TLM2727",
                width_mm=2700,
                height_mm=2700,
                category="door",
                sill_mm=0,
                code_id="T-T",
                size_id="T-TS",
            ),
            "C2424.03": dict(
                code="C2424.03",
                raw_code="C2424.03",
                width_mm=2400,
                height_mm=2400,
                category="window",
                sill_mm=300,
                code_id="T-W",
                size_id="T-WS",
            ),
        }
    )

    def block(key, code, bbox):
        return dict(
            id=key,
            handle=key,
            name="$DorLib2D$TEST",
            layer="0A-B-D&W",
            insert_path=[key],
            attribs={"A": code},
            code=code,
            bbox_mm=bbox,
        )

    def gap(key, length, kind="opening", thickness=240):
        return dict(
            id=key,
            type=kind,
            length_mm=length,
            thickness_mm=thickness,
            start=[0, -length / 2],
            end=[0, length / 2],
            before="W1",
            after="W2",
        )

    walls = {
        "W1": dict(id="W1", thickness_mm=240, length_mm=2000, centerline_mm=[[0, 0], [0, 1]], run_id="R1"),
        "W2": dict(id="W2", thickness_mm=240, length_mm=2000, centerline_mm=[[0, 0], [0, 1]], run_id="R1"),
    }
    cases = []
    rows, _ = build(
        [gap("G1", 900, "door")],
        [block("B1", "M0924", [-180, -450, 180, 450])],
        schedule,
        3900,
        walls,
    )
    cases.append(("门编号与洞口同宽", rows[0], dict(category="door", width=900, sill=0)))
    rows, _ = build(
        [gap("G2", 920, "door")],
        [block("B2", "C0815.09", [-120, -460, 120, 340])],
        schedule,
        3900,
        walls,
    )
    cases.append(
        ("窗编号 800 宽对 920 洞口", rows[0], dict(category="window", width=800, jamb=[0, 120]))
    )
    rows, _ = build(
        [gap("G3", 2820)],
        [block("B3", "TLM2727", [-120, -1290, 120, 1410])],
        schedule,
        3900,
        walls,
    )
    cases.append(
        ("推拉门 2700 对 2820 洞口", rows[0], dict(category="door", width=2700, jamb=[120, 0]))
    )
    rows, _ = build(
        [gap("G4", 640)],
        [block("B4", "C2424.03", [-180, -120, 180, 320])],
        schedule,
        3900,
        walls,
    )
    cases.append(("窄洞旁的横窗不拼接", rows[0], dict(category="unresolved", width=None)))
    rows, _ = build(
        [gap("G5", 1140)],
        [block("B5", "TLM2727", [-180, -1350, 180, 1350])],
        schedule,
        3900,
        walls,
    )
    cases.append(("超宽门块不硬塞", rows[0], dict(category="unresolved", width=None)))
    rows, _ = build(
        [gap("G6", 1000)],
        [block("B6", "UNKNOWN", [-120, -500, 120, 500])],
        schedule,
        3900,
        walls,
    )
    cases.append(("门窗表缺号不猜", rows[0], dict(category="unresolved", width=None)))
    check = []
    for title, row, expected in cases:
        for key, want in expected.items():
            if key == "width":
                got = row["width_mm"]
            elif key == "sill":
                got = row["sill_mm"]
            elif key == "jamb":
                got = row["jamb_mm"]
            else:
                got = row["category"]
            require(got == want, title + " " + key + " 不符")
        check.append(dict(title=title, expect=expected, opening=row))
    return check
