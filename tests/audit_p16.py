"""独立复核 P16 的门窗表、同宽图块、开洞范围与未决清单。"""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import sys

from shapely import Polygon

from cad2bim.p02 import load

TOL = 0.01
CODE_RE = re.compile(r"^([A-Z]+[0-9]+(?:\.[0-9]{2})?)'?$")
SIZE_RE = re.compile(r"^(\d+)[xX](\d+)$")


def cat(code):
    head = re.match(r"[A-Z]+", code)
    if head is None:
        return None
    prefix = head.group(0)
    if prefix in ("M", "TLM", "ZDM", "MLC"):
        return "door"
    if prefix in ("C", "BYC"):
        return "window"
    if prefix == "DK":
        return "opening"
    return None


def sill(code, kind):
    match = re.search(r"\.(\d{2})'?$", code)
    if match:
        return int(match.group(1)) * 100
    return 0 if kind in ("door", "opening") else None


def table(flat):
    codes = [
        row
        for row in flat
        if row["type"] in ("TEXT", "MTEXT") and row["layer"] == "0A-A-TAB"
    ]
    code_rows = [row for row in codes if CODE_RE.fullmatch(row.get("text", "").strip())]
    size_rows = [row for row in codes if SIZE_RE.fullmatch(row.get("text", "").strip())]
    result: dict[str, dict] = {}
    for row in code_rows:
        x, y = row["anchor_mm"][:2]
        near = [
            size
            for size in size_rows
            if abs(size["anchor_mm"][1] - y) <= 10 and 100 < size["anchor_mm"][0] - x < 3000
        ]
        if not near:
            continue
        size = min(near, key=lambda item: item["anchor_mm"][0] - x)
        size_match = SIZE_RE.fullmatch(size["text"].strip())
        assert size_match is not None
        width, height = (int(value) for value in size_match.groups())
        code = row["text"].strip().strip("'\"").replace(" ", "")
        result.setdefault(
            code,
            dict(
                width=width,
                height=height,
                code_id=row["id"],
                size_id=size["id"],
                raw=row["text"].strip(),
            ),
        )
    return result


def projection(bbox, start, end):
    (x0, y0), (x1, y1) = start, end
    length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    corners = [[bbox[0], bbox[1]], [bbox[2], bbox[1]], [bbox[2], bbox[3]], [bbox[0], bbox[3]]]
    ts = [(x - cx) * ux + (y - cy) * uy for x, y in corners]
    ns = [-(x - cx) * uy + (y - cy) * ux for x, y in corners]
    return dict(
        span=max(ts) - min(ts),
        depth=max(ns) - min(ns),
        start=min(ts),
        end=max(ts),
        center=(min(ts) + max(ts)) / 2,
        normal=(min(ns) + max(ns)) / 2,
        length=length,
    )


def audit(run):
    report = load(run / "report.json")
    openings = load(run / "openings.json")["openings"]
    schedule = load(run / "schedule.json")
    drawing = load(run / "drawing.json")
    p15 = Path(report["p15"])
    gaps = load(p15 / "gaps.json")["gaps"]
    walls = {row["id"]: row for row in load(p15 / "wall_segments.json")["segments"]}
    p15r = load(p15 / "report.json")
    assert report["version"] == "P16.1" and report["ok"]
    assert report["case_key"] == "sample:001" and report["storey_id"] == "F2"
    assert report["p15_run_id"] == p15.name
    assert p15r["p14_run_id"] == report["p14_run_id"] == "20261222-125856-386106"
    assert p15r["p14_sha256"] == report["hashes"]["p14_pairs"]
    for name, path in (
        ("p14_pairs", Path(report["p14"]) / "wall_edge_pairs.json"),
        ("p15_gaps", p15 / "gaps.json"),
        ("p15_walls", p15 / "wall_segments.json"),
    ):
        assert report["hashes"][name] == sha256(path.read_bytes()).hexdigest()
    assert p15r["run_id"] == report["p15_run_id"]
    assert len(openings) == report["eligible"] == 22
    eligible = [row for row in gaps if row["type"] in ("door", "opening")]
    assert {row["id"] for row in eligible} == {row["gap_id"] for row in openings}
    excluded = Counter(row["type"] for row in gaps if row["type"] not in ("door", "opening"))
    assert dict(excluded) == report["excluded"] == {"seam": 14, "long": 5, "small": 5}
    assert [row["opening_id"] for row in openings] == [f"O{number:03d}" for number in range(1, 23)]
    counts = Counter(row["category"] for row in openings)
    assert counts == {"door": 12, "window": 4, "unresolved": 6}
    assert report["resolved"] == 16 and report["doors"] == 12 and report["windows"] == 4
    assert report["unresolved"] == 6 and report["voids"] == 16
    assert report["filled_mm"] == 0 and report["wall_added_mm"] == 0
    assert report["storey_base_z_mm"] == 3900
    assert report["void_volume_m3"] == round(
        sum(row["void_volume_m3"] for row in openings if row["void_volume_m3"] is not None),
        6,
    )
    # 门窗表：独立解析 P04 图纸文字。
    flat = load(Path(report["p04"]) / "architecture/flat_geometry.json")
    parsed = table(flat)
    assert len(parsed) == report["schedule_codes"] == 25
    assert len(schedule["entries"]) == report["schedule_rows"] == 26
    assert schedule["note"]["id"] == report["schedule_note"]["id"]
    assert "门窗编号表示" in schedule["note"]["text"]
    for entry in schedule["entries"]:
        code = entry["raw_code"].strip().strip("'\"").replace(" ", "")
        assert code in parsed
        assert entry["width_mm"] == parsed[code]["width"]
        assert entry["height_mm"] == parsed[code]["height"]
        assert entry["category"] == cat(code)
        assert entry["sill_mm"] == sill(code, cat(code))
    block_rows = {row["id"]: row for row in drawing["blocks"]}
    for row in openings:
        gap = next(item for item in gaps if item["id"] == row["gap_id"])
        assert row["host_wall_id"] == gap["before"] and row["adjacent_walls"] == [gap["before"], gap["after"]]
        assert row["host_wall_id"] in walls and row["host_run_id"] == walls[gap["before"]]["run_id"]
        assert row["wall_thickness_mm"] == gap["thickness_mm"]
        assert abs(row["gap_length_mm"] - gap["length_mm"]) < TOL
        if row["category"] == "unresolved":
            assert row["width_mm"] is None and row["height_mm"] is None
            assert row["void_profile_mm"] is None and row["z_bottom_mm"] is None
            assert row["reason"] and row["candidates"] is not None
            continue
        code = row["code"]
        assert code in parsed and row["schedule"]["code_id"] == parsed[code]["code_id"]
        assert row["width_mm"] == parsed[code]["width"]
        assert row["height_mm"] == parsed[code]["height"]
        assert row["sill_mm"] == sill(code, cat(code))
        assert row["top_mm"] == row["sill_mm"] + row["height_mm"]
        assert row["z_bottom_mm"] == 3900 + row["sill_mm"]
        assert row["z_top_mm"] == row["z_bottom_mm"] + row["height_mm"]
        assert abs(row["jamb_mm"][0] + row["jamb_mm"][1] + row["width_mm"] - gap["length_mm"]) < TOL
        assert min(row["jamb_mm"]) >= -TOL
        assert row["void_depth_mm"] == gap["thickness_mm"] + 40
        shape = Polygon(row["void_profile_mm"])
        assert shape.is_valid and shape.area > 0
        assert abs(shape.area - row["width_mm"] * row["void_depth_mm"]) < 1
        assert abs(row["void_area_mm2"] - row["width_mm"] * row["void_depth_mm"]) < 1
        assert (
            abs(
                row["void_volume_m3"]
                - row["void_area_mm2"] * (row["z_top_mm"] - row["z_bottom_mm"]) / 1e9
            )
            < 1e-6
        )
        proj = projection(row["block"]["bbox_mm"], gap["start"], gap["end"])
        assert abs(proj["span"] - row["width_mm"]) <= 20
        assert abs(row["block"]["center_mm"] - proj["center"]) < TOL
        assert row["block"]["id"] in block_rows
        assert block_rows[row["block"]["id"]]["code"] == code
        assert abs(proj["center"] - row["block"]["center_mm"]) < TOL
        assert row["category"] == cat(code)
        if row["gap_type"] == "door" and row["category"] != "door":
            assert row["warnings"]
    by_gap = {row["gap_id"]: row for row in openings}
    assert by_gap["G009"]["category"] == "window"
    assert by_gap["G009"]["code"] == "C0815.09" and by_gap["G009"]["sill_mm"] == 900
    assert by_gap["G009"]["gap_type"] == "door"
    assert report["door_width_mm"] == sum(
        row["width_mm"] for row in openings if row["category"] == "door"
    ) == 20000
    assert report["window_width_mm"] == sum(
        row["width_mm"] for row in openings if row["category"] == "window"
    ) == 6400
    assert report["blocks_scanned"] == 50 and report["blocks_in_view"] == 19
    assert report["blocks_matched"] == 16
    assert {row["gap"] for row in report["category_changes"]} == {
        "G002", "G003", "G004", "G008", "G009", "G015", "G019", "G030", "G031", "G042", "G044", "G046"
    }
    print(
        "已复核",
        len(openings),
        "个候选：门",
        counts["door"],
        "窗",
        counts["window"],
        "未决",
        counts["unresolved"],
        "；开洞",
        report["voids"],
        "个，门窗表",
        len(parsed),
        "种编号，最大楔缝 mm",
        max(max(row["jamb_mm"]) for row in openings if row["category"] != "unresolved"),
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
