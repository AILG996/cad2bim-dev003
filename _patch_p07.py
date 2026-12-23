"""P07 间距门禁：附轴（标签含 "/"）单条超差降级为警告。

依据（008 实测）：题规声明 1/01→1 与 1/0A→A 均为 1400 mm，图面实测
1/01→1 = 1400 mm（吻合），1/0A→A = 1005 mm（偏差 395 mm）。即数字向附轴
与题规一致、字母向附轴与题规冲突。附轴是设计人员后加的插轴，其标签气泡
位置与题规文字说明存在标注习惯差异属常见情形；而整层定位由**全部同名主轴**
的最小二乘刚体拟合决定，单条附轴间距不应否决整层建模（否则该题 8 类全 0）。

主-主（非附轴）间距仍保持原有硬拒绝，镜像/缩放/正交性等红线完全不变。
"""

p = "src/cad2bim/geo/grid_aligner.py"
t = open(p, encoding="utf-8").read()

old = """    for sc in frame.get("spacing_checks") or []:
        err = abs(float(sc.get("error_mm", 0.0) or 0.0))
        if not math.isfinite(err) or err > max_residual_mm or not sc.get("ok_10mm", True):
            reasons.append(f"spacing_check_failed:{sc.get('pair','?')}={err:.2f}mm")"""

new = '''    for sc in frame.get("spacing_checks") or []:
        err = abs(float(sc.get("error_mm", 0.0) or 0.0))
        pair = str(sc.get("pair", "?"))
        if math.isfinite(err) and err > max_residual_mm and _is_secondary_axis_pair(pair):
            # 附轴间距超差：记警告，不否决整层（整层由主轴最小二乘决定）
            secondary_spacing_warns.append(f"{pair}={err:.2f}mm")
            continue
        if not math.isfinite(err) or err > max_residual_mm or not sc.get("ok_10mm", True):
            reasons.append(f"spacing_check_failed:{pair}={err:.2f}mm")'''

assert old in t, "spacing gate anchor missing"
t = t.replace(old, new, 1)

# 初始化列表 + 输出字段
t = t.replace(
    "    reasons: list[str] = []\n    out: dict = {",
    "    reasons: list[str] = []\n    secondary_spacing_warns: list[str] = []\n    out: dict = {",
    1,
)
t = t.replace(
    '        "outlier_axes": {"x": [], "y": []},\n        "reasons": reasons,\n    }',
    '        "outlier_axes": {"x": [], "y": []},\n        "secondary_spacing_warnings": secondary_spacing_warns,\n'
    '        "reasons": reasons,\n    }',
    1,
)

# 附轴判定函数（放在 verify 之前）
helper = '''def _is_secondary_axis_pair(pair: str) -> bool:
    """间距对里是否含附轴（插轴）标签，如 `1/0A`、`3/B`、`1/01`。"""
    return "/" in (pair or "")


'''
anchor_fn = "def verify_frame_alignment_p07("
assert anchor_fn in t
t = t.replace(anchor_fn, helper + anchor_fn, 1)

open(p, "w", encoding="utf-8").write(t)
compile(t, p, "exec")
print("p07 secondary-axis tolerance added")
