"""P11 将结构图原始线段、柱表原文和重开文件的剖面送到离线核对页。"""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from cad2bim.geo.column_sections import transform, one


def overview(path, axes, cols, held, matrix):
    """用等比例全局坐标绘制 PNG，保留无法交付的轮廓。"""
    im = Image.new("RGB", (1480, 1730), "#f3f7fa")
    pen = ImageDraw.Draw(im)

    def font(size):
        return ImageFont.truetype("msyh.ttc", size)

    xs = [p[0] for e in cols for p in e["profile_mm"]]
    ys = [p[1] for e in cols for p in e["profile_mm"]]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    scale = min(1100 / (xmax - xmin), 1300 / (ymax - ymin))

    def xy(p):
        return (740 + (p[0] - (xmin + xmax) / 2) * scale, 880 - (p[1] - (ymin + ymax) / 2) * scale)

    pen.text(
        (70, 36),
        cols[0]["provenance"]["sheet"] + "   /   " + cols[0]["storey_id"] + "   结构柱平面核对",
        font=font(43),
        fill="#0f3045",
    )
    pen.text(
        (70, 110),
        "绿色为通过复量的柱，橙色为暂缓。红框标出本次单柱。   +X 向右，+Y 向上",
        font=font(24),
        fill="#436479",
    )
    for a in axes:
        label = a["label"]
        ax, ay = xy(a["a"])
        if a["vertical"]:
            pen.line((ax, 192, ax, 1570), fill="#9bb4c2", width=2)
            pos = (ax, 192)
        else:
            pen.line((128, ay, 1350, ay), fill="#9bb4c2", width=2)
            pos = (128, ay)
        if label:
            pen.circle(pos, 24, fill="white", outline="#48647a", width=2)
            pen.text(pos, label, fill="#17374a", font=font(23), anchor="mm")
    for i, e in enumerate(cols):
        ring = [xy(p) for p in e["profile_mm"]]
        pen.polygon(ring, fill="#0a8f83", outline="#005556", width=2)
        cx, cy = xy(e["center_mm"])
        if i == 0:
            pen.rectangle((cx - 27, cy - 27, cx + 27, cy + 27), outline="#c43826", width=4)
        pen.text((cx + 34, cy), e["provenance"]["table"]["mark"], font=font(23), anchor="lm", fill="#123749")
    for h in held:
        rect = h["bounds_mm"]
        a, b = xy(transform(matrix, rect[:2])), xy(transform(matrix, rect[2:]))
        pen.rectangle((a[0], b[1], b[0], a[1]), fill="#d58427")
        pen.text((a[0] + 42, a[1]), h["id"].split("/")[-1], font=font(21), fill="#90511f", anchor="lm")
    pen.text(
        (70, 1645),
        f"单柱  {cols[0]['element_id']}      通过 {len(cols)} 根     暂缓 {len(held)} 根",
        font=font(26),
        fill="#0f3045",
    )
    im.save(path)


def prepare(run, summary, rows, grid, matrix, cols, held, single, checks):
    axes = [
        dict(
            a=transform(matrix, a["a_mm"]),
            b=transform(matrix, a["b_mm"]),
            vertical=a["direction"] == "竖",
            label=a["label"],
        )
        for a in grid["axes"]
    ]
    overlay = run / "overlay"
    overlay.mkdir()
    path = overlay / ("columns_" + summary["storey_id"] + ".png")
    overview(path, axes, cols, held, matrix)
    data = []
    for e, check in zip(cols, checks, strict=True):
        prov = e["provenance"]
        x, y, u, v = prov["table"]["bounds_mm"]
        # 从 P04 原图裁出钢筋、箍筋和详图外框，不重新推算配筋。
        paths = []
        for entity in rows:
            if entity["layer"] not in ("柱纵筋", "柱箍筋", "柱截面轮廓"):
                continue
            a, b, c, d = entity["bbox_mm"]
            if x - 1 <= a and y - 1 <= b and c <= u + 1 and d <= v + 1:
                paths.extend(
                    [
                        [[round(px - x, 3), round(py - y, 3)] for px, py, *_ in line]
                        for line in entity["paths_mm"]
                    ]
                )
        if prov.get("label_id") is not None:
            label = one((r for r in rows if r["id"] == prov["label_id"]), "柱号原文")
            label_xy = transform(matrix, label["anchor_mm"])
        else:
            label_xy = e["center_mm"]
        data.append(dict(record=e, check=check, detail=paths, label_xy=label_xy))
    links = {}
    for label in ("single", "batch"):
        links[label] = {
            k: (Path(v) if k == "ifc" else Path(v) / "index.html").as_uri() for k, v in summary[label].items()
        }
    return dict(
        summary=summary,
        cols=data,
        single=single,
        axes=axes,
        links=links,
        held=[dict(**h, xy=transform(matrix, h["bounds_mm"][:2])) for h in held],
        png=path.relative_to(run).as_posix(),
    )
