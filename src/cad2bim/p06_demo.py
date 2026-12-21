"""P06 可重复的毫米算例。所有切换均从原始线、圆和文字重新识别。"""

from cad2bim.geo.axes import Drawing

MODES = {
    "base": "原图",
    "move": "横移上方圆 900 mm",
    "mask": "遮住 1 轴两端文字",
    "parallel": "加入平行轴 2",
    "conflict": "两端轴号冲突",
}


def sample(mode):
    rows = []

    def line(key, a, b, layer="GRID", via=None):
        pts = [a, b] if via is None else [a, via, b]
        rows.append(dict(id=key, type="LINE" if via is None else "LWPOLYLINE", layer=layer, paths_mm=[pts]))

    def mark(key, label, center, hit, tip, via=None):
        rows.append(
            dict(
                id="C" + key,
                type="CIRCLE",
                center_mm=center,
                layer="GRID-NOTE",
                radius_x_mm=[340, 0],
                radius_y_mm=[0, 340],
            )
        )
        if label:
            rows.append(dict(id="T" + key, type="TEXT", layer="GRID-NOTE", text=label, anchor_mm=center))
        line("L" + key, hit, tip, "GRID-NOTE", via)

    line("AX", [3000, -1700], [3000, 1300])
    line("BX", [3000, 6000], [3000, 2900])
    line("AY", [-1500, 2000], [9700, 2000])
    line("W", [3520, -1700], [3520, 6000], "WALL")
    line("N", [-1500, 2450], [9700, 2450], "DIM-NOTE")
    label = None if mode == "mask" else "1"
    mark("B", label, [3000, -3100], [3000, -2760], [3000, -1700])
    if mode == "move":
        mark("T", label, [3900, 7400], [3560, 7400], [3000, 6000], [3000, 7400])
    else:
        mark("T", "3" if mode == "conflict" else label, [3000, 7400], [3000, 7060], [3000, 6000])
    mark("L", "A", [-2900, 2000], [-2560, 2000], [-1500, 2000])
    mark("R", "A", [11100, 2000], [10760, 2000], [9700, 2000])
    if mode == "parallel":
        line("PX", [7600, -1700], [7600, 6000])
        mark("P", "2", [7600, 7400], [7600, 7060], [7600, 6000])
        mark("Q", "2", [7600, -3100], [7600, -2760], [7600, -1700])
    view = dict(
        case_key="demo",
        frame_id="D001",
        view_id=mode,
        discipline="architecture",
        sheet_number="D-01",
        title=MODES[mode],
        storey_ids=["F1"],
        bbox_mm=[-4000, -4000, 12200, 8400],
    )
    meta = dict(layers={"GRID": {"linetype": "CENTER"}}, linetypes={})
    drawing = Drawing(rows, meta, {})
    return dict(drawing.extract(view), background=drawing.background, checks=[])


def demo():
    return {mode: sample(mode) for mode in MODES}
