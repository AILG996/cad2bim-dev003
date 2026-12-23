"""标高候选档位不足时，按中位层高等层高外推补齐，避免整题归零。

场景（005 实测）：立面标高链给出 7 档 [0, 3.6, 7.2, 10.8, 14.4, 18.0, 21.55]，
而视图展开后目标需要 8 档（B1 图未成视图）。原实现直接抛 InvalidGeometryError，
导致该题 16 个视图全部暂缓、8 类构件全 0。

外推只补"楼层完成面标高"这一维，且逐条打 `extrapolated=True` +
`source_type=..._extrapolated`，与图面明示值区分，供下游 held/复核识别。
"""

p = "src/cad2bim/geo/elevation_extractor.py"
t = open(p, encoding="utf-8").read()

anchor = "def _select_above_ground_sequence("
assert anchor in t

helper = '''def _extrapolate_above_sequence(
    candidates: list[dict],
    target_above: list[str],
    min_step_mm: float = 2200.0,
    max_step_mm: float = 6500.0,
) -> list[dict] | None:
    """候选档位少于目标层数时，按中位层高等层高向上外推补齐。

    仅当已有档位从 0 起单调、步长落在合理层高区间时才允许外推，
    否则返回 None 交由上层报错（避免凭空造楼层）。
    """
    need = len(target_above)
    have = sorted({round(float(c["elevation_mm"]), 1) for c in candidates if float(c["elevation_mm"]) >= -1.0})
    if need < 2 or len(have) < 3 or len(have) >= need:
        return None
    steps = [have[i + 1] - have[i] for i in range(len(have) - 1)]
    steps = [s for s in steps if min_step_mm <= s <= max_step_mm]
    if len(steps) < 2:
        return None
    steps_sorted = sorted(steps)
    med = steps_sorted[len(steps_sorted) // 2]
    by_val = {round(float(c["elevation_mm"]), 1): c for c in candidates}
    out: list[dict] = []
    cur = have[0]
    for i in range(need):
        if i < len(have) and have[i] is not None:
            val = have[i]
        else:
            cur = (out[-1]["elevation_mm"] if out else 0.0) + med
            val = round(cur, 1)
        base = by_val.get(val) or by_val.get(min(by_val, key=lambda k: abs(k - val)))
        entry = dict(base) if base else {"elevation_mm": val, "votes": 0, "tags": [], "is_core": False}
        entry["elevation_mm"] = val
        if val not in by_val:
            entry["extrapolated"] = True
            entry["extrapolated_step_mm"] = med
        out.append(entry)
    return out


'''

t = t.replace(anchor, helper + anchor, 1)

# 接到 chain 结果之后：在 _storey_table_columns 调用前尝试外推
old_call = """    table_cols = _storey_table_columns(doc_arch, len(target_above))"""
assert old_call in t, "2c call anchor missing"

new_call = """    if chain_res is None and chain_cols:
        # 候选档位数不足目标层数：按中位层高等层高外推补齐（逐条标记来源）
        chain_vals = [
            {"elevation_mm": round(float(i["elevation_mm"]), 1), "votes": 1, "tags": [], "is_core": True}
            for col in chain_cols
            for i in col.get("values", [])
        ]
        uniq = sorted({v["elevation_mm"] for v in chain_vals})
        if len(uniq) < len(target_above):
            ext = _extrapolate_above_sequence(chain_vals, target_above)
            if ext is not None:
                out_ext: list[dict] = []
                for sid, cand in zip(target_above, ext):
                    out_ext.append(
                        {
                            "storey_id": sid,
                            "storey_name": _storey_name_from_id(sid),
                            "elevation_mm": cand["elevation_mm"],
                            "kind": "arch_finish",
                            "source_type": "arch_elevation_chain_extrapolated",
                            "votes": cand.get("votes", 1),
                            "is_core_1to1": bool(cand.get("is_core", False)),
                            "extrapolated": bool(cand.get("extrapolated", False)),
                        }
                    )
                if out_ext:
                    return out_ext

    table_cols = _storey_table_columns(doc_arch, len(target_above))"""

t = t.replace(old_call, new_call, 1)

open(p, "w", encoding="utf-8").write(t)
compile(t, p, "exec")
print("extrapolation fallback added")
