"""P17 立面标定、通高单元、幕墙带与去重。"""

import pytest

from cad2bim.geo.curtains import (
    attach_plane,
    build,
    calibrate,
    coverage,
    demos,
    elevation_units,
    fit_axis,
    group_bands,
    halves,
    one_floor,
    plan_axes,
    storey_height,
)
from cad2bim.geo.curtains import datum


def row(handle, layer, box, kind="LWPOLYLINE", closed=True, text=None):
    item = dict(
        id=handle,
        handle=handle,
        type=kind,
        layer=layer,
        bbox_mm=box,
        closed=closed,
    )
    if text is not None:
        item["text"] = text
    return item


def line(handle, x0, y0, x1, y1, layer="0A-A-GRID"):
    return row(handle, layer, [x0, y0, x1, y1], kind="LINE", closed=False)


def axis(handle, x, text):
    return row(handle, "AXIS_TEXT", [x, -2000, x, -2000], kind="ATTRIB", closed=False, text=text)


def frame(handle, x0, y0, x1, y1):
    return row(handle, "立面门窗", [x0, y0, x1, y1])


def south_rows():
    rows = []
    for number, y in enumerate((1000, 4900, 8200, 11500)):
        rows.append(line(f"H{number}", 0, y, 12000, y))
    for number, x in enumerate((100, 7890, 11910)):
        rows.append(line(f"V{number}", x, 1000, x, 11500))
    for number, x in enumerate((100, 7890, 11910), 1):
        rows.append(axis(f"AX{number}", x, str(number)))
    rows.append(frame("U1", 600, 4900, 3600, 7600))
    rows.append(frame("U1A", 650, 4950, 2050, 7550))
    rows.append(frame("U1B", 2050, 4950, 3550, 7550))
    rows.append(frame("U2", 4800, 4900, 7800, 7600))
    rows.append(frame("U2A", 4850, 4950, 6250, 7550))
    rows.append(frame("U2B", 6250, 4950, 7750, 7550))
    rows.append(frame("PUNCH", 9000, 5900, 9500, 7000))
    return rows


def south_cal():
    rows = south_rows()
    half = dict(y0=-1000, y1=13500, levels=[1000, 4900, 8200, 11500])
    return calibrate(rows, [0, -6000, 12500, 14000], half, {"1": 0, "2": 7790, "3": 11810, "A": 0}, 3900)


def gaps():
    return [
        dict(id="G1", line=[1, 0, 0], start=[500, 0], end=[3500, 0], thickness_mm=240, before="W1"),
        dict(id="G2", line=[1, 0, 0], start=[4700, 0], end=[7700, 0], thickness_mm=240, before="W2"),
        dict(
            id="G9",
            line=[1, 0, 16580],
            start=[500, 16580],
            end=[3500, 16580],
            thickness_mm=240,
            before="W9",
        ),
    ]


def openings():
    return [
        dict(
            opening_id="O1",
            gap_id="G1",
            category="door",
            start_mm=[500, 0],
            end_mm=[3500, 0],
            z_bottom_mm=3900,
            z_top_mm=6600,
            width_mm=3000,
            height_mm=2700,
        ),
        dict(
            opening_id="O2",
            gap_id="G2",
            category="window",
            start_mm=[4700, 0],
            end_mm=[7700, 0],
            z_bottom_mm=3900,
            z_top_mm=6600,
            width_mm=3000,
            height_mm=2700,
        ),
        dict(
            opening_id="O3",
            gap_id="G9",
            category="unresolved",
            start_mm=[500, 16580],
            end_mm=[3500, 16580],
            z_bottom_mm=None,
            z_top_mm=None,
            width_mm=None,
            height_mm=None,
        ),
        dict(
            opening_id="O4",
            gap_id="G9",
            category="window",
            start_mm=[5800, 16580],
            end_mm=[7700, 16580],
            z_bottom_mm=3900,
            z_top_mm=6600,
            width_mm=1900,
            height_mm=2700,
        ),
    ]


def floors():
    return [
        dict(storey_id="F1", arch_finish_z_mm=0.0),
        dict(storey_id="F2", arch_finish_z_mm=3900.0),
        dict(storey_id="F3", arch_finish_z_mm=7200.0),
    ]


def unit(handle, u0, u1, plane=0.0, side="南", gap="G1"):
    return dict(
        handle=handle,
        u0_mm=u0,
        u1_mm=u1,
        z0_mm=3900,
        z1_mm=6600,
        panels=[],
        vertical=False,
        side=side,
        plane_mm=plane,
        thickness_mm=240,
        gap_id=gap,
        wall_id="W1",
    )


def test_halves_split_by_wide_gap():
    rows = [line(str(i), 0, y, 12000, y) for i, y in enumerate((1000, 4900, 8200, 11500))]
    rows += [line(f"B{i}", 0, y, 12000, y) for i, y in enumerate((20000, 23900, 27200, 30500))]
    result = halves(rows, [0, 0, 12000, 31000])
    assert len(result) == 2
    assert result[0]["levels"] == [1000, 4900, 8200, 11500]
    assert result[1]["levels"][0] == 20000


def test_datum_and_storey_height():
    assert datum([1000, 4900, 8200, 11500], 3900) == 1000
    assert storey_height(floors()) == 3900
    assert one_floor(floors(), "F2") == 3900
    with pytest.raises(ValueError, match="层高"):
        datum([1000, 4800], 3900)


def test_axis_fit_and_slope():
    fitted = fit_axis(
        [dict(text="1", x=100), dict(text="2", x=7890), dict(text="3", x=11910)],
        [100, 7890, 11910],
        {"1": 0, "2": 7790, "3": 11810},
    )
    assert fitted["slope"] == 1 and fitted["intercept"] == -100
    with pytest.raises(ValueError, match="比例"):
        fit_axis(
            [dict(text="1", x=100), dict(text="2", x=4000)],
            [100, 4000],
            {"1": 0, "2": 7790},
        )


def test_calibrate_south_side_and_datum():
    cal = south_cal()
    assert cal["vertical"] is False and cal["side"] == "南"
    assert cal["datum_y"] == 1000
    assert cal["slope"] == 1 and cal["intercept"] == -100


def test_units_and_panels():
    rows = south_rows()
    units = elevation_units(rows, south_cal(), 3900, 3900)
    assert [item["handle"] for item in units] == ["U1", "U2"]
    assert units[0]["u0_mm"] == 500 and units[0]["u1_mm"] == 3500
    assert units[0]["z0_mm"] == 3900 and units[0]["z1_mm"] == 6600
    assert len(units[0]["panels"]) == 2
    assert units[0]["panels"][0]["width_mm"] == 1400
    assert all(panel["height_mm"] == 2600 for panel in units[0]["panels"])


def test_plan_axes():
    intersections = [
        dict(labels=["1", "A"], point_mm=[1000, 2000]),
        dict(labels=["2", "A"], point_mm=[8790, 2000]),
        dict(labels=["3", "A"], point_mm=[10810, 2000]),
        dict(labels=["1", "F"], point_mm=[1000, 18580]),
        dict(labels=["2", "B"], point_mm=[8790, 2900]),
        dict(labels=["3", "F"], point_mm=[10810, 18580]),
    ]
    axes = plan_axes(intersections, [1000, 2000])
    assert axes["1"] == 0 and axes["2"] == 7790 and axes["3"] == 9810
    assert axes["A"] == 0 and axes["B"] == 900 and axes["F"] == 16580


def test_attach_plane_same_side_only():
    found = attach_plane(dict(u0_mm=500, u1_mm=3500), gaps(), False, "南")
    assert found["gap_id"] == "G1" and found["plane_mm"] == 0
    missing = attach_plane(dict(u0_mm=500, u1_mm=3500), gaps(), False, "北")
    assert missing["plane_mm"] == 16580


def test_group_bands_merge_and_split():
    merged = group_bands([unit("A", 500, 3500), unit("B", 4700, 7700)], False)
    assert len(merged) == 1 and merged[0]["u0_mm"] == 500 and merged[0]["u1_mm"] == 7700
    split = group_bands([unit("A", 500, 3500), unit("B", 5200, 8200)], False)
    assert len(split) == 2


def test_build_band_panels_and_dedupe():
    rows = south_rows()
    cal = south_cal()
    elevations = [dict(sheet="A-07", half=1, rows=rows, cal=cal)]
    bands, rows_out, summary, facades = build(elevations, gaps(), openings(), floors())
    assert len(bands) == 1 and bands[0]["band_id"] == "CW01"
    assert bands[0]["length_mm"] == 7200 and bands[0]["height_mm"] == 2700
    assert bands[0]["panel_count"] == 4
    assert bands[0]["area_m2"] == 19.44
    assert bands[0]["glass_area_m2"] == 15.08
    assert summary["bands"] == 1 and summary["panels"] == 4
    assert summary["absorbed_windows"] == ["O2"]
    assert summary["ordinary_windows"] == ["O4"]
    assert summary["doors_in_curtain_wall"] == ["O1"]
    assert summary["unresolved"] == ["O3"]
    assert facades[0]["side"] == "南" and len(facades[0]["units"]) == 2
    decisions = {row["opening_id"]: row for row in rows_out}
    assert decisions["O2"]["decision"] == "curtain_wall" and decisions["O2"]["absorbed"]
    assert decisions["O1"]["decision"] == "door_in_curtain_wall" and not decisions["O1"]["absorbed"]
    assert decisions["O3"]["decision"] == "unresolved"
    assert decisions["O4"]["decision"] == "keep"


def test_panels_keep_parent_and_unique_ids():
    rows = south_rows()
    elevations = [dict(sheet="A-07", half=1, rows=rows, cal=south_cal())]
    bands, _, _, _ = build(elevations, gaps(), openings(), floors())
    panels = bands[0]["panels"]
    assert {panel["parent_id"] for panel in panels} == {"CW01"}
    assert len({panel["panel_id"] for panel in panels}) == 4
    assert [panel["role"] for panel in panels] == ["door_glass", "door_glass", "window_glass", "window_glass"]


def test_coverage_rejects_other_plane():
    band = dict(vertical=False, plane_mm=0, u0_mm=500, u1_mm=7700, z0_mm=3900, z1_mm=6600, thickness_mm=240)
    assert coverage(openings()[1], band) == 1.0
    assert coverage(openings()[3], band) == 0.0


def test_no_elevation_rejected():
    with pytest.raises(ValueError, match="立面"):
        build([], gaps(), openings(), floors())


def test_demos():
    assert len(demos()) == 3
    assert demos()[0]["expect"]["panels"] == 3
    assert demos()[1]["expect"]["panels"] == 7
    assert demos()[2]["expect"]["sill_mm"] == 300
