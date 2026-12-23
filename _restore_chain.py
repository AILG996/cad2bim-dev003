"""恢复 2b/2c 兜底，并给标高链加 ΔY/Δz≈1.0 硬校验（尊重团队 1:1 红线）。"""

p = "src/cad2bim/geo/elevation_extractor.py"
t = open(p, encoding="utf-8").read()

block = open("_disabled_block.txt", encoding="utf-8").read()
anchor = "    # 优先级 3：结构图回退"
assert anchor in t and "优先级 2b" not in t
t = t.replace(anchor, block + anchor, 1)

# 链方法加比例校验：真实立面列 ΔY/Δz ≈ 1.0；缩放图（如 1:3）必须拒绝
old_core = """    runs: list[list[tuple[float, float]]] = []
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
            runs.append(run)"""
new_core = '''    runs: list[list[tuple[float, float]]] = []
    for items in buckets.values():
        items.sort(key=lambda it: it[0])
        run = [items[0]]
        for it in items[1:]:
            dv = it[1] - run[-1][1]
            dy = it[0] - run[-1][0]
            # 层高落在合理区间，且几何高差与标注值同步（1:1 立面），才计入同一条链
            if 2200.0 <= dv <= 6500.0 and abs(dy - dv) <= 400.0:
                run.append(it)
            else:
                if len(run) >= 4:
                    runs.append(run)
                run = [it]
        if len(run) >= 4:
            runs.append(run)'''
assert old_core in t, "chain core anchor missing"
t = t.replace(old_core, new_core, 1)

open(p, "w", encoding="utf-8").write(t)
compile(t, p, "exec")
print("restored + ratio-guard added")
