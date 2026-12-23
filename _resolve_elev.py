"""合并 elevation_extractor.py 冲突，并把标高链/层高表两级 fallback 接入新基线主函数。"""

p = "src/cad2bim/geo/elevation_extractor.py"
text = open(p, encoding="utf-8").read()
lines = text.split("\n")

import re

idx = [i for i, l in enumerate(lines) if re.match(r"^(<<<<<<<|=======|>>>>>>>)", l)]
assert len(idx) == 6, idx
a1, m1, b1, a2, m2, b2 = idx

up1 = lines[a1 + 1 : m1]
mine1 = lines[m1 + 1 : b1]
# 块2：upstream 为空，mine 是旧版主函数残段 → 两侧都丢弃
out_lines = (
    lines[:a1]
    + up1
    + [""]
    + mine1
    + lines[b1 + 1 : a2]
    + lines[b2 + 1 :]
)
text = "\n".join(out_lines)
assert "<<<<<<<" not in text and ">>>>>>>" not in text

# 把 2b/2c 插入新基线主函数（arch_res 之后、优先级 3 之前）
anchor = """    if arch_res is not None:
        return arch_res

    # 优先级 3：结构图回退"""
assert anchor in text, "primary anchor missing"

inject = """    if arch_res is not None:
        return arch_res

    # 优先级 2b：初赛立面非 1:1 绘制 → 同 X 竖列"标高链"（相邻高差 2.2–6.5 m 记一层）
    chain_cols = _extract_elevation_chain_columns(doc_arch)
    chain_res, _ = _build_result_from_columns(
        chain_cols,
        target_above,
        basement_storeys,
        source_type="arch_elevation_chain_consensus",
    )
    if chain_res is not None:
        return chain_res

    # 优先级 2c：工程概况表「各层层高 + 地上层数」→ 等层高候选带
    table_cols = _storey_table_columns(doc_arch, len(target_above))
    table_res, _ = _build_result_from_columns(
        table_cols,
        target_above,
        basement_storeys,
        source_type="arch_storey_height_table",
    )
    if table_res is not None:
        return table_res

    # 优先级 3：结构图回退"""
text = text.replace(anchor, inject, 1)

# 若新基线没有 min_uniq_pos 之外的旧 _extract_verified_columns 调用，确保我的三个函数都在
for fn in ("_collect_elev_candidate_points", "_extract_elevation_chain_columns", "_storey_table_columns"):
    assert f"def {fn}(" in text, fn

open(p, "w", encoding="utf-8").write(text)
compile(text, p, "exec")
print("merged OK, lines:", text.count("\n"))
