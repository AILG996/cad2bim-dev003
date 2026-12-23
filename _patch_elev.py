# -*- coding: utf-8 -*-
"""给 elevation_extractor.py 加"初赛标高 fallback"（标高链 + 工程概况表层高）。"""
from pathlib import Path

p = Path("src/cad2bim/geo/elevation_extractor.py")
s = p.read_text(encoding="utf-8")

anchor = "def extract_storey_elevations("
assert anchor in s

new_funcs = '''def _collect_elev_candidate_points(doc) -> list[tuple[float, float, float, str, str]]:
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
    return elev_pts


def _extract_elevation_chain_columns(doc) -> list[dict]:
    """按同 X 竖列找"标高链"：相邻高差 2200–6500 mm 视为一层。

    初赛图纸的立面标高文字不是 1:1 绘制（1:1 物理自验全灭），但同一竖列上
    的标高文字仍按楼层顺序排列、层高落在合理范围。返回结构与
    _extract_verified_columns 相同，供上层投票共识复用。
    """
    pts = _collect_elev_candidate_points(doc)
    if not pts:
        return []
    buckets: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for px, py, val_m, _tag, _txt in pts:
        buckets[int(px // 3000.0)].append((py, round(val_m * 1000.0, 1)))
    runs: list[list[tuple[float, float]]] = []
    for items in buckets.values():
        items.sort(key=lambda it: it[0])
        run = [items[0]]
        for it in items[1:]:
            dv = it[1] - run[-1][1]
            if 2200.0 <= dv <= 6500.0:
                run.append(it)
            else:
                if len(run) >= 4:
                    runs.append(run)
                run = [it]
        if len(run) >= 4:
            runs.append(run)
    if not runs:
        return []
    return [
        {
            "x_mm": 0.0,
            "y0_mm": 0.0,
            "values": [{"elevation_mm": v, "tags": [], "is_core": True} for _y, v in run],
        }
        for run in runs
    ]


def _storey_table_columns(doc, n_target: int) -> list[dict]:
    """读『工程概况表』的"各层层高 + 地上层数"，构造等层高候选带。"""
    texts: list[tuple[str, float, float]] = []
    for ent in doc.modelspace().query("TEXT MTEXT"):
        t = get_text_content(ent).strip()
        if t:
            x, y = get_text_anchor_xy(ent)
            texts.append((t, x, y))

    label = next(((t, x, y) for t, x, y in texts if "各层层高" in t), None)
    if label is None:
        return []
    _lt, _lx, ly = label

    h_mm = None
    for t, _x, y in texts:
        if abs(y - ly) <= 2000.0 and re.fullmatch(r"\\d+(?:\\.\\d+)?\\s*[mM]", t):
            v = float(re.sub(r"[^0-9.]", "", t))
            if 2000.0 <= v * 1000.0 <= 7000.0:
                h_mm = round(v * 1000.0, 1)
                break
    if h_mm is None:
        return []

    n = None
    for t, _x, y in texts:
        if t == "地上":
            for t2, _x2, y2 in texts:
                if abs(y2 - y) <= 2000.0 and re.fullmatch(r"\\d+\\s*/\\s*\\d+", t2):
                    n = int(t2.split("/")[0])
                    break
            break
    if n is None:
        n = max(1, n_target - 1)
    n = min(n, max(1, n_target - 1))
    if n <= 0:
        return []

    vals = [round(h_mm * i, 1) for i in range(n + 1)]
    return [
        {
            "x_mm": 0.0,
            "y0_mm": 0.0,
            "values": [{"elevation_mm": v, "tags": [], "is_core": True} for v in vals],
        }
    ]


'''

s = s.replace(anchor, new_funcs + anchor, 1)

old = '''    # 优先级 2：立面/剖面图垂直标高列 + 1:1 物理比例自验 + 多列投票共识
    verified_cols = _extract_verified_columns(doc_arch)
    if not verified_cols:
        raise InvalidGeometryError("未能从题规或立剖面图中提取到通过 1:1 比例自验的标高列。")
'''
new = '''    # 优先级 2：立面/剖面图垂直标高列 + 1:1 物理比例自验 + 多列投票共识
    verified_cols = _extract_verified_columns(doc_arch)
    if not verified_cols:
        # 优先级 2b：初赛图纸标高文字非 1:1 绘制（1:1 自验全灭）→ 同 X 竖列"标高链"
        verified_cols = _extract_elevation_chain_columns(doc_arch)
    if not verified_cols:
        # 优先级 2c：工程概况表「各层层高 + 地上层数」→ 等层高候选带
        target_n = len([s for s in physical_storeys if not s.startswith("B")]) + 1
        verified_cols = _storey_table_columns(doc_arch, target_n)
    if not verified_cols:
        raise InvalidGeometryError("未能从题规或立剖面图中提取到通过 1:1 比例自验的标高列。")
'''
assert old in s
s = s.replace(old, new, 1)

p.write_text(s, encoding="utf-8")
compile(s, str(p), "exec")
print("patched, lines:", s.count("\n"))
