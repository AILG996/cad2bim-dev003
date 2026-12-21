"""用毫米坐标绘制等比例局部图，不依赖桌面绘图窗口。"""

from math import floor, log10
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from cad2bim.defaults import (
    PREVIEW_MIN_PADDING_MM,
    PREVIEW_LENGTH_MULTIPLIER,
    PREVIEW_DPI,
    CJK_FONT_CANDIDATES,
)


def render_handle_preview(lines, target_handle, out_png):
    target = next((line for line in lines if line["handle"] == target_handle), None)
    if not target or not target["planar_valid"]:
        raise ValueError(f"{target_handle} 不是有效平面直线")
    a, b = target["mm_start"][:2], target["mm_end"][:2]
    length = target["length_mm"]
    x, y = [(u + v) / 2 for u, v in zip(a, b)]
    radius = max(PREVIEW_MIN_PADDING_MM, PREVIEW_LENGTH_MULTIPLIER * length)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in CJK_FONT_CANDIDATES if f in fonts)
    fig = Figure(figsize=(9, 6), dpi=PREVIEW_DPI, facecolor="#f4f7fa")
    ax = fig.add_axes((0.04, 0.1, 0.92, 0.78))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(x - radius * 1.8, x + radius * 1.8)
    ax.set_ylim(y - radius, y + radius)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_edgecolor("#c5cfd9")
    background = [(r["mm_start"][:2], r["mm_end"][:2]) for r in lines if r["planar_valid"] and r != target]
    ax.add_collection(LineCollection(background, colors="#99a6b4", linewidths=0.75), autolim=False)
    red = "#cb293f"
    ax.plot([a[0], b[0]], [a[1], b[1]], color=red, lw=2.8, solid_capstyle="round")
    ax.annotate(
        "", b, a, arrowprops=dict(arrowstyle="-|>", color=red, lw=2, mutation_scale=15, shrinkA=0, shrinkB=0)
    )
    ax.scatter(a[0], a[1], facecolors="white", edgecolors=red, s=34, lw=2, zorder=4)
    sign = 1 if b[0] >= a[0] else -1
    up = 1 if b[1] >= a[1] else -1
    for pt, label, k in [(a, "A  起点", -1), (b, "B  终点", 1)]:
        ax.annotate(
            label,
            pt,
            xytext=(k * sign * 49, k * up * 34),
            textcoords="offset points",
            ha="center",
            va="center",
            fontfamily=font,
            fontsize=11,
            color=red,
            arrowprops=dict(arrowstyle="-", color=red, shrinkB=6),
            bbox=dict(fc="white", ec=red, boxstyle="round,pad=.4"),
        )
    step = 10 ** floor(log10(radius / 2))
    scale = max(n * step for n in (1, 2, 5) if n * step <= radius / 2)
    x0, y0 = x - 1.64 * radius, y - 0.83 * radius
    ax.plot([x0, x0 + scale], [y0, y0], color="#152d42", lw=2, marker="|", ms=9)
    ax.annotate(
        f"{scale:g} mm", (x0, y0), xytext=(0, 7), textcoords="offset points", bbox=dict(fc="white", ec="none")
    )
    fig.text(
        0.04,
        0.925,
        f"{target['file']}    /    {target_handle}     ·     {length:.3f} mm",
        fontfamily=font,
        color=red,
        size=16,
        weight="bold",
    )
    fig.text(
        0.04,
        0.035,
        f"平面差值     ΔX  {target['dx_mm']:.3f} mm       ΔY  {target['dy_mm']:.3f} mm                 WCS    +Y ↑",
        fontfamily=font,
        color="#213d58",
        size=11,
    )
    fig.savefig(out_png)
