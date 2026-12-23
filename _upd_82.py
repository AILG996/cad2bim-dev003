"""把 8.2 里「虚线轴线」那条待办按 8.3 的实测结论就地改写（两处：表格行 + 编号列表）。"""

import os

p = "docs/guides/初赛复现_RUNBOOK.md"
lines = open(p, encoding="utf-8").read().splitlines(keepends=True)

# --- 表格行（原 L137）---
i = next(k for k, l in enumerate(lines) if l.startswith("| P1 | **虚线轴线仍未合并"))
assert "327 条" in lines[i], lines[i][:80]
lines[i] = (
    "| P1 | **010 的真瓶颈是视图分区（bbox），不是轴线判据**：`轴0/圆22` 的成因是回退框 "
    "`GRID_CLUSTER_FALLBACK#split` 选错了区域——框内网格层长线段为 0，那些短段是墙线/标注碎线。"
    "已按建议实现「虚线共线累加」并**实测证伪后回退**（见 8.3），别再去放宽线段长度门槛 "
    "| `_dash_diag.py` / `_dash_diag2.py`：010 框内短段 `v=8/2/4`、整图合并 7 条仅 `1/7` 对齐轴号圆 |\n"
)

# --- 编号列表（原 184 起 4 行）---
j = next(k for k, l in enumerate(lines) if l.startswith("1. **虚线轴线仍未合并**"))
assert "MIN_LEN_FRAC" in "".join(lines[j:j + 4]), "list item block changed unexpectedly"
lines[j:j + 4] = [
    "1. **虚线轴线共线累加已实现并证伪，代码已回退**：详见 8.3（三条实测数据 + 下一步方向）。"
    "010 的瓶颈在视图分区，不在线段长度门槛。\n"
]

tmp = p + ".tmp"
open(tmp, "w", encoding="utf-8", newline="").write("".join(lines))
os.replace(tmp, p)
print("ok, 8.2 待办已就地更新")
