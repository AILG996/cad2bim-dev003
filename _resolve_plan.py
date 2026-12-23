"""解决 plan_splitter.py 的冲突：保留新基线函数头，把图号前缀剥离搬到新入口。"""
from pathlib import Path

p = Path("src/cad2bim/views/plan_splitter.py")
lines = p.read_text(encoding="utf-8").split("\n")

# 定位冲突块
i_start = next(i for i, l in enumerate(lines) if l.startswith("<<<<<<< Updated upstream"))
i_mid = next(i for i, l in enumerate(lines) if l == "=======" and i > i_start)
i_end = next(i for i, l in enumerate(lines) if l.startswith(">>>>>>> Stashed changes"))

upstream = lines[i_start + 1 : i_mid]  # 新基线侧
mine = lines[i_mid + 1 : i_end]  # 我的旧函数头侧

# 新基线侧只有一行函数签名，直接采用
new_block = upstream

# 我的侧里提取"图号前缀剥离"的三行（注释2行 + re.sub 1行）
strip_lines = []
for j, l in enumerate(mine):
    if "re.sub(r\"^\\d{1,3}" in l or "去掉图号前缀" in l or "初赛部分图纸把图序号" in l:
        strip_lines.append(l)
print("captured strip lines:", len(strip_lines))

out = lines[:i_start] + new_block + lines[i_end + 1 :]
text = "\n".join(out)

# 插入到新基线 parse_floor_plan_title 的比例剥离之后
anchor = (
    '    s = re.sub(r"[\\s:：]*[\\(（]?\\s*1\\s*[:：]\\s*\\d+\\s*[\\)）]?\\s*$", "", s).strip()\n'
    "    if not s or len(s) > 36:"
)
assert anchor in text, "new base normalize anchor missing"
ins = "\n".join([l for l in strip_lines if l.strip()])
text = text.replace(
    anchor,
    '    s = re.sub(r"[\\s:：]*[\\(（]?\\s*1\\s*[:：]\\s*\\d+\\s*[\\)）]?\\s*$", "", s).strip()\n'
    + ins
    + "\n    if not s or len(s) > 36:",
    1,
)

assert "<<<<<<<" not in text and ">>>>>>>" not in text
p.write_text(text, encoding="utf-8")
compile(text, str(p), "exec")
print("resolved OK")
