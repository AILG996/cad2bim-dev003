"""为初赛真实图名补两条识别形式（不改动团队既有正则，避免破坏其测试）：

1. `三层-五层平面图`（层字出现在分隔符两侧）→ F3-F5
2. `三、四层平面图`（顿号连接的相邻层）→ F3-F4
3. `地下室平面图` / `负一层防护平面图`（数字缺位或中间插词）→ B1
"""

p = "src/cad2bim/views/plan_splitter.py"
t = open(p, encoding="utf-8").read()

# --- 1) 新增正则定义，紧跟在 F_SINGLE_PLAN_RE 之后 ---
anchor_def = '''F_SINGLE_PLAN_RE = re.compile(
    r"^(?:F\\s*([1-9]\\d?)|([1-9]\\d?)\\s*F)\\s*(?:建筑)?平面(?:布置)?图$",
    re.IGNORECASE,
)'''
assert anchor_def in t, "F_SINGLE_PLAN_RE anchor missing"

new_defs = anchor_def + '''

# 初赛实测图名补充形式（公开样题不出现，故为纯增量）
#   三层-五层平面图 / 三至六层平面布置图 / 三、四层平面图
LAYER_SUFFIX_RANGE_RE = re.compile(
    rf"^({_FLOOR_TOKEN_EXT})\\s*层\\s*[~～至\\-—到、]\\s*({_FLOOR_TOKEN_EXT})\\s*层\\s*(?:建筑)?平面(?:布置)?图$"
)
#   地下室平面图 / 地下车库平面图 / 负一层防护平面图 / 地下一层人防平面图
BARE_BASEMENT_PLAN_RE = re.compile(
    r"^(?:地下(?:室|车库|层)|负\\s*(?:[一二三123])?\\s*层?\\s*(?:防护|人防)?\\s*地下室?)\\s*(?:建筑)?平面(?:布置)?图$"
)'''
t = t.replace(anchor_def, new_defs, 1)

# --- 2) 在核心匹配里插入：先试 LAYER_SUFFIX_RANGE（在 m_rng 之后） ---
anchor_rng = """    m_rng = RANGE_PLAN_RE.match(s)
    if m_rng:"""
assert anchor_rng in t
insert_rng = """    m_pair = LAYER_SUFFIX_RANGE_RE.match(s)
    if m_pair:
        n1 = _parse_floor_num_ext(m_pair.group(1))
        n2 = _parse_floor_num_ext(m_pair.group(2))
        if n1 is not None and n2 is not None and n1 < n2:
            sids = [f"F{k}" for k in range(n1, n2 + 1)]
            return {
                "view_id": f"F{n1}-F{n2}",
                "storey_ids": sids,
                "storey_name": f"{m_pair.group(1)}~{m_pair.group(2)}层",
                "title_text": display_title,
                "is_roof": False,
            }

    m_rng = RANGE_PLAN_RE.match(s)
    if m_rng:"""
t = t.replace(anchor_rng, insert_rng, 1)

# --- 3) 在 BASEMENT 匹配之前插入裸地下室形式 ---
anchor_base = """    m_base = BASEMENT_PLAN_RE.match(s)
    if m_base:"""
assert anchor_base in t
insert_base = """    m_bare = BARE_BASEMENT_PLAN_RE.match(s)
    if m_bare:
        return {
            "view_id": "B1",
            "storey_ids": ["B1"],
            "storey_name": "地下室",
            "title_text": display_title,
            "is_roof": False,
        }

    m_base = BASEMENT_PLAN_RE.match(s)
    if m_base:"""
t = t.replace(anchor_base, insert_base, 1)

open(p, "w", encoding="utf-8").write(t)
compile(t, p, "exec")
print("title extensions added")
