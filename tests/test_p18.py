"""P18 楼梯踏面、半平台、剖面轮廓与栏杆。"""

import pytest

from cad2bim.geo.stairs import (
    build,
    demos,
    flight,
    landing_rect,
    level_values,
    pick_landing,
    profile,
    rail_run,
    storey_flights,
    terrace_rails,
    transform,
    view_rows,
)


def line(handle, x0, y0, x1, y1, layer="0A-E-STRS"):
    return dict(
        id=handle,
        handle=handle,
        type="LINE",
        layer=layer,
        bbox_mm=[x0, y0, x1, y1],
        paths_mm=[[[x0, y0], [x1, y1]]],
    )


def text(handle, value, x, y):
    return dict(
        id=handle,
        handle=handle,
        type="TEXT",
        layer="0A-A-TEXT",
        bbox_mm=[x, y, x, y],
        text=value,
    )


def treads(y0=8820, y1=9960, count=10, start=7970, step=280):
    return [
        line(f"T{index}", start + index * step, y0, start + index * step, y1)
        for index in range(count)
    ]


def part(name, y0, y1):
    return dict(
        name=name,
        x0_mm=7970,
        x1_mm=10490,
        y0_mm=y0,
        y1_mm=y1,
        run_mm=2520,
        width_mm=1140,
        treads=[280] * 9,
        visible_treads=9,
    )


def storeys():
    return {
        "F1": dict(north=part("north", 8820, 9960), south=part("south", 6720, 7860)),
        "F2": dict(north=part("north", 8820, 9960), south=part("south", 6720, 7860)),
        "F3": dict(north=part("north", 8820, 9960), south=part("south", 6720, 7860)),
    }


def floors():
    return [
        dict(storey_id="F1", arch_finish_z_mm=0),
        dict(storey_id="F2", arch_finish_z_mm=3900),
        dict(storey_id="F3", arch_finish_z_mm=7200),
    ]


def section():
    return [
        dict(value_mm=1666, text="1.666", id="S1"),
        dict(value_mm=1716, text="1.716", id="S2"),
        dict(value_mm=2290, text="2.290", id="S3"),
        dict(value_mm=2340, text="2.340", id="S4"),
        dict(value_mm=5314, text="5.314", id="S5"),
        dict(value_mm=5786, text="5.786", id="S6"),
    ]


def terrace_rows():
    return [
        dict(layer="0A-E-STRS-RAIL", paths_mm=[[[0, 460], [0, -600], [7670, -600]]]),
        dict(layer="0A-E-STRS-RAIL", paths_mm=[[[-60, 460], [-60, -660], [7670, -660]]]),
        dict(
            layer="0A-E-STRS-RAIL",
            paths_mm=[[[0, 17020], [0, 18380], [11810, 18380], [11810, 16700]]],
        ),
        dict(
            layer="0A-E-STRS-RAIL",
            paths_mm=[[[-60, 17020], [-60, 18440], [11870, 18440], [11870, 16700]]],
        ),
    ]


def test_transform_and_view_rows():
    matrix = [[1, 0, -100], [0, 1, -200], [0, 0, 1]]
    assert transform(matrix, [300, 500]) == [200, 300]
    rows = [line("A", 100, 200, 100, 1300)]
    assert view_rows(rows, [0, 0, 1000, 2000], [[1, 0, 0], [0, 1, 0], [0, 0, 1]])[0]["bbox_mm"][0] == 100
    assert not view_rows(rows, [500, 500, 1000, 2000], [[1, 0, 0], [0, 1, 0], [0, 0, 1]])


def test_tread_positions_and_break_gap():
    rows = treads(count=8) + [line("E", 11690, 7920, 11690, 8760)]
    got = flight(rows, (8820, 9960), "north")
    assert got["x0_mm"] == 7970 and got["x1_mm"] == 9930
    assert got["visible_treads"] == 7
    broken = [row for row in treads(count=9) if row["handle"] not in ("T4", "T5")]
    got = flight(broken, (8820, 9960), "north")
    assert 840 in got["treads"]


def test_storey_flights():
    rows = treads(8820, 9960) + treads(6720, 7860)
    got = storey_flights(rows)
    assert got["north"]["run_mm"] == 2520 and got["south"]["width_mm"] == 1140
    assert got["north"]["y0_mm"] == 8820


def test_landing_rect():
    rect = landing_rect(dict(x1_mm=10490), dict(x1_mm=10210))
    assert rect["x0_mm"] == 10210 and rect["x1_mm"] == 11690
    assert rect["width_mm"] == 1480 and rect["depth_mm"] == 960


def test_level_values_and_pick():
    rows = [
        text("A", "1.716", 578492, 102468),
        text("B", "2.340", 578494, 103092),
        text("C", "5.786", 578530, 106538),
        text("D", "12.055", 574198, 112807),
    ]
    got = level_values(rows, [570000, 100000, 580000, 113000])
    assert [item["value_mm"] for item in got] == [1716, 2340, 5786, 12055]
    assert pick_landing(got, 0, 3900)["value_mm"] == 2340
    assert pick_landing(got, 3900, 7200)["value_mm"] == 5786


def test_profile_steps_and_area():
    got = profile(2520, 0, 2340, 15)
    assert got["risers"] == 15
    assert got["riser_mm"] == 156 and got["tread_mm"] == 168
    assert got["area_mm2"] > 2520 * 120
    assert got["points"][0] == [2520.0, 2340.0]
    assert [0.0, 0.0] in got["points"]


def test_profile_rejects_bad_levels():
    with pytest.raises(ValueError, match="梯段"):
        profile(2520, 3900, 3900, 10)
    with pytest.raises(ValueError, match="梯段"):
        profile(2520, 0, 1000, 1)


def test_rail_run_height_and_length():
    rail = rail_run(
        "R1",
        "stair_handrail",
        [[0, 0], [2520, 0]],
        [900, 3240],
        900,
        "test",
    )
    assert rail["height_mm"] == 900
    assert rail["z_bottom_mm"] == 0 and rail["z_top_mm"] == 3240
    assert rail["length_mm"] == pytest.approx((2520**2 + 2340**2) ** 0.5, abs=0.001)


def test_terrace_rails_offset_dedup():
    rails = terrace_rails(terrace_rows(), 3900)
    assert len(rails) == 2
    assert rails[0]["height_mm"] == 1200 and rails[0]["z_top_mm"] == 5100
    assert rails[0]["z_bottom_mm"] == 3900
    assert rails[0]["path"][0][0] == 0


def test_build_stairs_and_rails():
    stairs, rails, summary, terrace = build(storeys(), section(), floors(), terrace_rows())
    assert [stair["stair_id"] for stair in stairs] == ["ST01", "ST02"]
    assert [stair["landing_level_mm"] for stair in stairs] == [2340, 5786]
    assert [stair["risers"] for stair in stairs] == [25, 21]
    assert stairs[0]["flights"][0]["risers"] == 15
    assert stairs[0]["flights"][1]["risers"] == 10
    assert stairs[1]["flights"][0]["risers"] == 12
    assert stairs[1]["flights"][1]["risers"] == 9
    assert len(terrace) == 2 and len(rails) == 8
    assert summary["stairs"] == 2 and summary["flights"] == 4 and summary["landings"] == 2
    assert summary["stair_rails"] == 6 and summary["terrace_rails"] == 2
    assert summary["volume_m3"] > 2
    assert summary["rail_length_mm"] > 30000


def test_build_requires_three_storeys():
    short = storeys()
    short.pop("F3")
    with pytest.raises(ValueError, match="F1/F2/F3"):
        build(short, section(), floors(), [])


def test_demos():
    assert len(demos()) == 3
    assert demos()[0]["expect"]["risers"] == 15
    assert demos()[1]["expect"]["landing_mm"] == 5786
    assert demos()[2]["expect"]["height_mm"] == 1200


def test_landing_slab_volume():
    stairs, _, _, _ = build(storeys(), section(), floors(), terrace_rows())
    landing = stairs[0]["landing"]
    assert landing["thickness_mm"] == 120
    assert landing["area_m2"] == pytest.approx(
        landing["width_mm"] * landing["depth_mm"] / 1_000_000, abs=1e-6
    )
    assert landing["volume_m3"] == pytest.approx(
        landing["area_m2"] * 0.12, abs=1e-6
    )
    assert landing["z_bottom_mm"] == 2340 - 120
