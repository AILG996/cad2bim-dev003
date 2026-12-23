"""给 _collect_elev_candidate_points 加"顶层不足则展开顶层 INSERT 补采"。

P005 整张图纸装在 11 个 AR_SHEET_xx 块里（顶层仅 22 个实体），标高文字全在块内。
不展开就永远拿不到候选，任何 1:1 自验与链判定都无从谈起。
"""

p = "src/cad2bim/geo/elevation_extractor.py"
t = open(p, encoding="utf-8").read()

old_head = '''def _collect_elev_candidate_points(doc) -> list[tuple[float, float, float, str, str]]:
    """候选标高文字点 (px, py, val_m, tag, txt)。口径与 _extract_verified_columns 一致。"""
    circles = _collect_axis_circles(doc)
    bucket_size = 2000.0
    circles_by_bucket: dict[tuple[int, int], list[tuple[float, float, float]]] = defaultdict(list)
    for cx, cy, r in circles:
        circles_by_bucket[(int(cx // bucket_size), int(cy // bucket_size))].append((cx, cy, r))

    elev_pts: list[tuple[float, float, float, str, str]] = []
    for ent in doc.modelspace().query("TEXT MTEXT"):
        txt = get_text_content(ent)
        m = ELEV_TEXT_RE.match(txt)
        if not m:
            continue
        num_str = m.group(1)
        tag = (m.group(2) or "").strip()
        val_m = float(num_str)
        if not (-20.0 <= val_m <= 120.0):
            continue
        ly = ent.dxf.layer
        ly_u = ly.upper()
        if "." not in num_str:
            if not (("ELEV" in ly_u) or ("LEVL" in ly_u) or ("标高" in ly) or bool(tag)):
                continue
        cand_pts = get_text_candidate_points(ent)
        if not cand_pts:
            continue
        if _is_inside_any_circle(cand_pts, circles_by_bucket, bucket_size=bucket_size):
            continue
        px, py = get_text_anchor_xy(ent)
        elev_pts.append((px, py, val_m, tag, txt))
    return elev_pts'''

new_head = '''_ELEV_BLOCK_SCAN_MIN_TOP = 40
_ELEV_BLOCK_SCAN_MAX_INSERTS = 80
_ELEV_BLOCK_SCAN_MAX_SUBS = 25000


def _iter_elev_text_owners(doc):
    """产出 (entity, is_from_block)：顶层 TEXT/MTEXT，必要时补顶层 INSERT 展开。

    部分初赛图纸把整张图（含全部标注文字）放进若干 AR_SHEET_xx 块，模型空间只剩
    图名与插入点。此时必须展开块才能拿到标高文字；为避免大图性能退化，仅在顶层
    候选确实稀少时才展开，并限制展开规模。
    """
    top = list(doc.modelspace().query("TEXT MTEXT"))
    yield from ((ent, False) for ent in top)

    top_elev_like = 0
    for ent in top:
        txt = get_text_content(ent)
        m = ELEV_TEXT_RE.match(txt) if txt else None
        if m:
            try:
                v = float(m.group(1))
            except ValueError:
                continue
            if -20.0 <= v <= 120.0:
                top_elev_like += 1
    if top_elev_like >= _ELEV_BLOCK_SCAN_MIN_TOP:
        return

    inserts = [e for e in doc.modelspace().query("INSERT")][:_ELEV_BLOCK_SCAN_MAX_INSERTS]
    for ent in inserts:
        try:
            subs = list(ent.virtual_entities())
        except Exception:  # noqa: BLE001
            continue
        if not subs or len(subs) > _ELEV_BLOCK_SCAN_MAX_SUBS:
            continue
        for sub in subs:
            if sub.dxftype() in ("TEXT", "MTEXT"):
                yield (sub, True)


def _collect_elev_candidate_points(doc) -> list[tuple[float, float, float, str, str]]:
    """候选标高文字点 (px, py, val_m, tag, txt)。口径与 1:1 列提取一致，含块内补采。"""
    circles = _collect_axis_circles(doc)
    bucket_size = 2000.0
    circles_by_bucket: dict[tuple[int, int], list[tuple[float, float, float]]] = defaultdict(list)
    for cx, cy, r in circles:
        circles_by_bucket[(int(cx // bucket_size), int(cy // bucket_size))].append((cx, cy, r))

    elev_pts: list[tuple[float, float, float, str, str]] = []
    seen: set[tuple[float, float, float]] = set()
    for ent, _from_block in _iter_elev_text_owners(doc):
        txt = get_text_content(ent)
        m = ELEV_TEXT_RE.match(txt)
        if not m:
            continue
        num_str = m.group(1)
        tag = (m.group(2) or "").strip()
        val_m = float(num_str)
        if not (-20.0 <= val_m <= 120.0):
            continue
        ly = ent.dxf.layer
        ly_u = ly.upper()
        if "." not in num_str:
            if not (("ELEV" in ly_u) or ("LEVL" in ly_u) or ("标高" in ly) or bool(tag)):
                continue
        cand_pts = get_text_candidate_points(ent)
        if not cand_pts:
            continue
        if _is_inside_any_circle(cand_pts, circles_by_bucket, bucket_size=bucket_size):
            continue
        px, py = get_text_anchor_xy(ent)
        key = (round(px), round(py), round(val_m * 1000))
        if key in seen:
            continue
        seen.add(key)
        elev_pts.append((px, py, val_m, tag, txt))
    return elev_pts'''

assert old_head in t, "candidate collector anchor missing"
t = t.replace(old_head, new_head, 1)
open(p, "w", encoding="utf-8").write(t)
compile(t, p, "exec")
print("block-expansion added")
