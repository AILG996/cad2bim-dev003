"""梁跨、板洞、结构降板互斥和公开样本回归。"""

from pathlib import Path
from shutil import copyfile

import pytest
from shapely import box, Polygon

from cad2bim import p12
from cad2bim.geo.framing import section, beam_mark, span_section, pair_edges, floor_faces, cut_holes
from cad2bim.geo.framing_sources import DrawingSet, choose_drop

BASE = Path(__file__).resolve().parents[1]
P11 = BASE / "artifacts/p11/001/20261221-182435-757302"
PLAN = BASE / p12.PLAN


@pytest.mark.parametrize(
    "s", ["%%1328@100/200(2)", "4C22", "240x800@200", "240×800 4C20", "KL1(2)", "2x8", "240x800+100"]
)
def test_rebar(s):
    assert section(s) is None and beam_mark(s) is None


def test_mark():
    assert beam_mark("KL5(3A) 240×800") == ("KL5", 3, "A", (240, 800))
    with pytest.raises(ValueError):
        span_section((240, 800), [dict(text="300x500")])
    with pytest.raises(ValueError):
        span_section((240, 800), [dict(text="240x500")] * 2)


def test_break():
    edges = [(0, 0, 0, 1000, "A"), (0, 200, 0, 300, "B"), (0, 200, 500, 1000, "C")]
    with pytest.raises(ValueError):
        pair_edges(edges, 0, 100, 200, 0, 1000)
    assert pair_edges(edges + [(1, 300, 200, 1000, "D"), (1, 500, 200, 1000, "E")], 0, 100, 200, 0, 1000) == [
        "A",
        "B",
        "C",
    ]


def test_two_cells():
    pts = list(box(0, 0, 6000, 3000).exterior.coords)

    def edge(i, a, b):
        return dict(id=str(i), type="LINE", layer="BEAM", paths=[[a, b]])

    rows = [edge(i, a, b) for i, (a, b) in enumerate(zip(pts, pts[1:]))]
    rows.append(
        dict(
            id="C",
            layer="COLU",
            type="LWPOLYLINE",
            closed=True,
            paths=[list(box(-200, -200, 0, 0).exterior.coords)],
        )
    )
    assert len(floor_faces(rows + [edge(4, (3000, 0), (3000, 3000))])) == 2
    assert not floor_faces(rows + [edge(4, (3000, 0), (3000, 2900))])


def test_void():
    face = box(0, 0, 4000, 3000)
    hole = box(1000, 1000, 2000, 2000)
    assert cut_holes(face, [hole, hole]).area == 11000000
    for other in [box(1500, 1500, 2500, 2500), box(-1, 0, 50, 50)]:
        with pytest.raises(ValueError):
            cut_holes(face, [hole, other])


def test_demo():
    a, _ = p12.demo(False)
    b, ref = p12.demo(True)
    assert a[1:] == b[1:] and b[0]["height_mm"] - a[0]["height_mm"] == 150
    for e, r in zip(b, ref):
        poly = Polygon(e["profile_mm"], e["holes_mm"])
        assert poly.equals(Polygon(r["profile_mm"], r.get("holes_mm", [])))
        assert poly.area * (e["z_top_mm"] - e["z_bottom_mm"]) / 1e9 == r["volume_m3"]


@pytest.fixture(scope="module")
def report():
    if not (P11 / "report.json").is_file():
        pytest.skip("缺少冻结的 P11 样本")
    return Path(p12.load(P11 / "report.json")["p07_report"])


@pytest.fixture(scope="module")
def frame_data(report):
    return p12.sample_frame(P11, report)


def test_anonymous_layers(report, monkeypatch, frame_data):
    original = DrawingSet.view

    def masked(*args):
        rows, ctx = original(*args)
        return [dict(e, layer="未分类") for e in rows], ctx

    monkeypatch.setattr(DrawingSet, "view", masked)
    parts, _, info, _ = p12.sample_frame(P11, report)
    assert len(parts) == 22 and len(info["voids"]) == 2
    assert parts == frame_data[0]


def test_frame(frame_data):
    parts, refs, info, cid = frame_data
    by_id = {e["element_id"]: e for e in parts}
    assert cid == "001" and len(by_id) == len(refs) == 22
    assert [by_id["F2-KL9-" + i]["length_mm"] for i in "12"] == [7390, 3410]
    assert by_id["F2-KL10-1"]["provenance"]["axis_mm"] == [[8020, 0], [11480, 0]]
    assert [by_id["F2-KL5-" + i]["height_mm"] for i in "23"] == [500, 800]
    assert "F2-KL5-1" not in by_id and any(h["name"] == "KL5-1" for h in info["held"])
    assert by_id["F2-S-02"]["thickness_mm"] == 150
    assert by_id["F2-S-11"]["provenance"]["removed_mm2"] == 90000
    assert len(info["voids"]) == 2 and all(k not in by_id for k in ("F2-S-06", "F2-S-10"))


def test_drop(report):
    parts, refs, _, cid = p12.sample_drop(report, PLAN)
    assert [bool(p["warnings"]) for p in parts] == [False, True, True, False]
    assert len(parts) == len(refs) == 4 and cid == "002"
    assert [len(e["provenance"]["rooms"]) for e in parts] == [1, 0, 0, 1]
    assert all(
        (e["z_bottom_mm"], e["z_top_mm"], e["provenance"]["drop_mm"]) == (15930, 16050, 400) for e in parts
    )


@pytest.mark.parametrize("fault", ["A", "重复", "证据", "比赛", "板厚"])
def test_choice(tmp_path, report, fault):
    ds = DrawingSet(report, "002", "F5")
    data = p12.load(PLAN)
    case = next(c for c in data["cases"] if c["case_key"] == "sample:002")
    choice = next(c for c in case["choices"] if c["object"] == "五层卫生间")
    copyfile(PLAN.with_name("evidence.json"), tmp_path / "evidence.json")
    if fault == "A":
        choice["selected"] = "A"
    elif fault == "重复":
        case["choices"].append(choice)
    elif fault == "证据":
        data["batch"] = "bad"
    elif fault == "比赛":
        data["mode"] = "competition"
    else:
        choice["option"]["thickness_mm"] = 400
    p12.dump(tmp_path / "plan.json", data)
    with pytest.raises(ValueError):
        choose_drop(ds, tmp_path / "plan.json")
