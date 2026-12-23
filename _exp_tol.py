"""实验：X 聚类阈值 800 -> 自适应 3000，观察 prelim 标高与回归。"""

p = "src/cad2bim/geo/elevation_extractor.py"
t = open(p, encoding="utf-8").read()

old = """    # 按 X 坐标 800 mm 聚类成垂直列
    elev_pts.sort(key=lambda t: t[0])
    x_cols: list[list[tuple[float, float, float, str, str]]] = []
    for it in elev_pts:
        if not x_cols or abs(it[0] - x_cols[-1][0][0]) > 800.0:
            x_cols.append([it])
        else:
            x_cols[-1].append(it)"""
new = """    # 按 X 坐标聚类成垂直列。
    # 阈值放宽到 3000 mm：立面标高文字的插入点沿引出线天然有横向偏移，
    # 800 mm 会把一整列打散成 1–2 个点，导致 min_uniq_pos 永远不满足。
    # 同列内不同图纸的分隔仍由下方 25000 mm 的 Y 向断档保证。
    elev_pts.sort(key=lambda t: t[0])
    x_cols: list[list[tuple[float, float, float, str, str]]] = []
    for it in elev_pts:
        if not x_cols or abs(it[0] - x_cols[-1][0][0]) > 3000.0:
            x_cols.append([it])
        else:
            x_cols[-1].append(it)"""

assert old in t
open(p, "w", encoding="utf-8").write(t.replace(old, new, 1))
print("threshold widened")
