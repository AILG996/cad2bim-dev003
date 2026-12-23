import re

p = "src/cad2bim/views/plan_splitter.py"
t = open(p, encoding="utf-8").read()

# 1) 撤掉无条件剥离
bad = (
    '    # 去掉图号前缀（如 "01 地下室平面图"、"05 三层-五层平面图"）：\n'
    "    # 初赛部分图纸把图序号与图名写在同一段文字里，前缀会破坏 fullmatch。\n"
    '    s = re.sub(r"^\\d{1,3}\\s*(?=[\\u4e00-\\u9fff])", "", s).strip()\n'
)
assert bad in t, "strip block not found"
t = t.replace(bad, "", 1)

# 2) 作为追加候选注入 candidates 构建处
anchor = """    for base in list(candidates):
        stripped = _BUILDING_PREFIX_RE.sub("", base, count=1).strip()
        if stripped and stripped != base and stripped not in candidates:
            candidates.append(stripped)"""
assert anchor in t, "candidates anchor missing"

new = """    for base in list(candidates):
        stripped = _BUILDING_PREFIX_RE.sub("", base, count=1).strip()
        if stripped and stripped != base and stripped not in candidates:
            candidates.append(stripped)

    # 图号前缀（"01 地下室平面图"、"05 三层-五层平面图"）作为追加候选处理：
    # 必须先试原串，否则 "12层平面图" 的 "12" 会被误当图号剥成 "层平面图"。
    for base in list(candidates):
        unprefixed = re.sub(r"^\\d{1,3}\\s*(?=[\\u4e00-\\u9fff])", "", base, count=1).strip()
        if unprefixed and unprefixed != base and unprefixed not in candidates:
            candidates.append(unprefixed)"""
t = t.replace(anchor, new, 1)

open(p, "w", encoding="utf-8").write(t)
compile(t, p, "exec")
print("plan_splitter fixed")
