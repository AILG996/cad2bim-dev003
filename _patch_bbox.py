"""修正 inferred bbox 回退：视图边界应锚定在标题附近的轴网簇，而不是整段切线区间。

实测缺陷（004）：F5 自建框 (713,47)-(814,388) = 101×341m，而同题其他视图都是
20×30m 的正常图幅。341m 的高度把纵向排列的多张图全部圈进一个视图，导致
14422 个墙碎片（墙长中位数仅 256mm，正常题 450–1400mm）。001 的 F1 同样偏大
（66×141m）→ 圈进别图轴号 → 报「缺少基准轴 B」→ F1 整层无墙无门窗。

改法：在主轴与副轴方向都先对轴网点做间隙聚类，取**包含离标题最近的那个簇**，
再按图幅余量收紧。纯几何规则，不含任何题号或答案信息。
"""

from pathlib import Path

p = Path("src/cad2bim/views/plan_splitter.py")
t = p.read_text(encoding="utf-8")

old = '            _, sx0, sy0, sx1, sy1, g_lines, g_circles = best'

# 替换第 5 步整段窗口选择逻辑，直到 result 汇总之前
start = t.index("        for idx, t in enumerate(ordered):")
end = t.index('    result = sorted(\n        best_by_view.values(),', start)

new_block = '''        CLUSTER_GAP = 9000.0  # 相邻轴网簇之间的典型空白（mm）

        def _anchored_cluster(coords, anchor):
            """把一维坐标按间隙切簇，返回包含离 anchor 最近点的那一簇范围。"""
            if not coords:
                return None
            vals = sorted(coords)
            groups = [[vals[0]]]
            for v in vals[1:]:
                if v - groups[-1][-1] <= CLUSTER_GAP:
                    groups[-1].append(v)
                else:
                    groups.append([v])
            best_g = min(groups, key=lambda g: min(abs(c - anchor) for c in g))
            return best_g[0], best_g[-1]

        for idx, t in enumerate(ordered):
            ck = "y" if along_y else "x"
            cc = "x" if along_y else "y"
            c_t, c_o = float(t[ck]), float(t[cc])

            # 主方向切线：相邻图名的中点；无邻居一侧退回轴网总范围
            lo = (ordered[idx - 1][ck] + c_t) / 2.0 if idx > 0 else (gy_lo if along_y else gx_lo)
            hi = (c_t + ordered[idx + 1][ck]) / 2.0 if idx + 1 < len(ordered) else (
                gy_hi if along_y else gx_hi
            )

            main_of = (lambda a, b: b) if along_y else (lambda a, b: a)
            cross_of = (lambda a, b: a) if along_y else (lambda a, b: b)

            half = 60000.0
            near = [
                (main_of(a, b), cross_of(a, b))
                for a, b in grid_pts
                if abs(cross_of(a, b) - c_o) <= half
            ]
            if len(near) < min_grid_lines:
                continue

            # 图样在标题哪一舷：比较两侧轴网证据量
            n_lo = sum(1 for m, _ in near if lo <= m <= c_t)
            n_hi = sum(1 for m, _ in near if c_t <= m <= hi)
            if n_hi >= n_lo:
                m_lo, m_hi = c_t, hi
            else:
                m_lo, m_hi = lo, c_t

            band = [m for m, _ in near if m_lo <= m <= m_hi]
            if len(band) < min_grid_lines:
                continue
            got = _anchored_cluster(band, c_t)
            if got is None:
                continue
            m0, m1 = got

            band_c = [
                cr for m, cr in near if m0 - MARGIN <= m <= m1 + MARGIN
            ]
            if len(band_c) < min_grid_lines:
                continue
            got_c = _anchored_cluster(band_c, c_o)
            if got_c is None:
                continue
            c0, c1 = got_c

            if along_y:
                sy0, sy1 = m0 - MARGIN, m1 + MARGIN
                sx0, sx1 = c0 - MARGIN, c1 + MARGIN
            else:
                sx0, sx1 = m0 - MARGIN, m1 + MARGIN
                sy0, sy1 = c0 - MARGIN, c1 + MARGIN

            # 图幅合理性：单张平面图不会超过 200m 见方，超限说明簇跨了图
            if (sx1 - sx0) > 200000.0 or (sy1 - sy0) > 200000.0:
                continue
            sx0, sx1 = max(gx_lo, sx0), min(gx_hi, sx1)
            sy0, sy1 = max(gy_lo, sy0), min(gy_hi, sy1)
            if sx1 <= sx0 or sy1 <= sy0:
                continue

            g_lines = sum(1 for a, b in grid_midpoints if sx0 <= a <= sx1 and sy0 <= b <= sy1)
            g_circles = sum(1 for a, b in grid_circles if sx0 <= a <= sx1 and sy0 <= b <= sy1)
            g_total = g_lines + g_circles
            if g_total < min_grid_lines:
                continue

            cand = {
                "view_id": t["view_id"],
                "storey_ids": list(t["storey_ids"]),
                "storey_name": t["storey_name"],
                "discipline": discipline,
                "title_text": t["title_text"],
                "is_roof": bool(t["is_roof"]),
                "frame_layer": "inferred#no-frame",
                "bbox_mm": [round(sx0, 3), round(sy0, 3), round(sx1, 3), round(sy1, 3)],
                "width_mm": round(sx1 - sx0, 1),
                "height_mm": round(sy1 - sy0, 1),
                "grid_line_count": g_lines,
                "grid_circle_count": g_circles,
                "_g_total": g_total,
                "_area": (sx1 - sx0) * (sy1 - sy0),
                "_split": 1,
            }
            prev = best_by_view.get(t["view_id"])
            if prev is None or cand["_g_total"] > prev["_g_total"]:
                best_by_view[t["view_id"]] = cand
'''

t = t[:start] + new_block + t[end:]
p.write_text(t, encoding="utf-8")
compile(t, str(p), "exec")
print("inferred bbox clustering rewrite applied")
