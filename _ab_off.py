"""对照：暂时停用 2b/2c，单测「放宽 X 阈值」的独立贡献。"""

p = "src/cad2bim/geo/elevation_extractor.py"
t = open(p, encoding="utf-8").read()

marker_on = "    # 优先级 2b：初赛立面非 1:1 绘制"
assert marker_on in t
start = t.index(marker_on)
end = t.index("    # 优先级 3：结构图回退", start)
block = t[start:end]
open("_disabled_block.txt", "w", encoding="utf-8").write(block)
t2 = t[:start] + t[end:]
open(p, "w", encoding="utf-8").write(t2)
print("2b/2c disabled, block lines:", block.count("\n"))
compile(t2, p, "exec")
