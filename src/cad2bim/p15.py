"""P15 墙段连接与缺口检查。只消费 P14 交付墙边对，不并入待核或剔除项。"""

import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import sys
import webbrowser

from cad2bim.geo.column_sections import require
from cad2bim.geo.wall_topology import analyze
from cad2bim.p02 import dump, embedded, load


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def synthetic(key, a, b, thickness):
    """手算样例的墙边对与来源线，几何按中线两侧半厚生成。"""
    length = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    nx, ny = -uy, ux
    half = thickness / 2
    sides = [
        [
            [round(a[0] + nx * half, 6), round(a[1] + ny * half, 6)],
            [round(b[0] + nx * half, 6), round(b[1] + ny * half, 6)],
        ],
        [
            [round(a[0] - nx * half, 6), round(a[1] - ny * half, 6)],
            [round(b[0] - nx * half, 6), round(b[1] - ny * half, 6)],
        ],
    ]
    edges = [f"{key}-A", f"{key}-B"]
    pair = dict(
        id=key,
        thickness_mm=thickness,
        overlap_length_mm=round(length, 6),
        centerline_mm=[a, b],
        sides_mm=sides,
        profile_mm=sides[0] + sides[1][::-1],
        edges=edges,
        cuts=[],
        aliases=[],
    )
    sources = {
        edge: dict(
            id=edge,
            source=edge,
            kind="LINE",
            layer="TEST",
            index=0,
            xy_mm=side,
        )
        for edge, side in zip(edges, sides)
    }
    return pair, sources


def case(title, wall_pairs, expect):
    pairs, sources = [], {}
    for pair, source in wall_pairs:
        pairs.append(pair)
        sources.update(source)
    result = analyze(pairs, sources)
    return dict(
        title=title,
        expect=expect,
        report=result["report"],
        nodes=result["nodes"],
        gaps=result["gaps"],
        runs=result["runs"],
        segments=result["segments"],
    )


def demos():
    rows = []
    a, sa = synthetic("L1", [0, 120], [0, 4000], 240)
    b, sb = synthetic("L2", [120, 0], [4000, 0], 240)
    rows.append(
        case(
            "直角转角",
            [(a, sa), (b, sb)],
            dict(nodes=1, corner=1, gaps=0, runs=2),
        )
    )
    a, sa = synthetic("T1", [-2000, 0], [2000, 0], 240)
    b, sb = synthetic("T2", [0, 120], [0, 2000], 240)
    rows.append(
        case(
            "丁字单横墙",
            [(a, sa), (b, sb)],
            dict(nodes=1, tee=1, gaps=0, runs=2),
        )
    )
    a, sa = synthetic("X1", [-2000, 0], [-120, 0], 240)
    b, sb = synthetic("X2", [120, 0], [2000, 0], 240)
    c, sc = synthetic("X3", [0, -2000], [0, -120], 240)
    d, sd = synthetic("X4", [0, 120], [0, 2000], 240)
    rows.append(
        case(
            "十字四段",
            [(a, sa), (b, sb), (c, sc), (d, sd)],
            dict(nodes=1, cross=1, seam=2, runs=2),
        )
    )
    a, sa = synthetic("D1", [-2000, 0], [-100, 0], 240)
    b, sb = synthetic("D2", [800, 0], [2000, 0], 240)
    rows.append(
        case(
            "900 疑似门洞",
            [(a, sa), (b, sb)],
            dict(nodes=0, door=1, door_mm=900, runs=2, filled_mm=0),
        )
    )
    a, sa = synthetic("S1", [0, -2000], [0, -120], 240)
    b, sb = synthetic("S2", [0, 120], [0, 2000], 240)
    c, sc = synthetic("S3", [120, 0], [2000, 0], 240)
    rows.append(
        case(
            "交接缝与丁字",
            [(a, sa), (b, sb), (c, sc)],
            dict(nodes=1, tee=1, seam=1, runs=2),
        )
    )
    a, sa = synthetic("N1", [0, 0], [4000, 0], 240)
    b, sb = synthetic("N2", [0, 1000], [0, 3000], 240)
    rows.append(
        case(
            "远距离不相接",
            [(a, sa), (b, sb)],
            dict(nodes=0, gaps=0, runs=2),
        )
    )
    a, sa = synthetic("W1", [0, 0], [100, 0], 240)
    rows.append(
        case(
            "百毫米短墙",
            [(a, sa)],
            dict(nodes=0, short_walls=1, gaps=0, runs=1),
        )
    )
    for row in rows:
        report = row["report"]
        expected = row["expect"]
        require(report["nodes"] == expected["nodes"], row["title"] + " 节点数不符")
        for kind, count in expected.items():
            if kind in ("nodes", "door_mm"):
                continue
            if kind in ("corner", "tee", "cross", "skew"):
                require(
                    report["node_types"].get(kind, 0) == count,
                    row["title"] + " 节点类型不符",
                )
            elif kind == "door":
                require(report["gap_types"].get("door", 0) == count, "门洞数不符")
            elif kind == "seam":
                require(report["gap_types"].get("seam", 0) == count, "交接缝不符")
            elif kind in ("gaps", "runs", "filled_mm", "short_walls"):
                require(report[kind] == count, row["title"] + " " + kind + " 不符")
        if "door_mm" in expected:
            require(report["door_total_mm"] == expected["door_mm"], "门洞长度不符")
    return rows


def read_pairs(p14):
    """核对 P14 报告与墙边对的来源、坐标和批次，禁止混用同数量的其他批次。"""
    wall = load(p14 / "wall_edge_pairs.json")
    report = load(p14 / "report.json")
    require(wall.get("version") == "P14.1" and wall.get("unit") == "mm", "需要毫米制 P14.1 墙边对")
    require(report.get("ok") and report.get("accepted") == len(wall["pairs"]), "P14 批次未放行")
    require(wall.get("run_id") == p14.name, "P14 批次目录不符")
    for key in ("version", "unit", "run_id", "case_key", "storey_id", "p07", "p11",
                "frame", "origin_mm", "sha256", "settings"):
        require(key in wall and wall[key] == report.get(key), "P14 报告与墙边对不一致 " + key)
    return wall


def delivery(p14, wall, run_id):
    """纯计算交付内容，供写出与下游独立批次的重算比对复用。"""
    pairs = wall["pairs"]
    sources = wall["sources"]
    require(pairs, "P14 交付为空")
    result = analyze(pairs, sources)
    used = {
        edge
        for row in result["segments"]
        for edge in row["edges"] + [q for alias in row["aliases"] for q in alias["edges"]]
    }
    meta = dict(
        version="P15.1",
        unit="mm",
        case_key=wall["case_key"],
        storey_id=wall["storey_id"],
        run_id=run_id,
        p14=str(p14),
        p14_run_id=wall["run_id"],
        frame=wall["frame"],
        origin_mm=wall["origin_mm"],
        p14_sha256=sha256(p14 / "wall_edge_pairs.json"),
        source_sha256=wall.get("sha256", {}),
        settings=wall.get("settings", {}),
    )
    summary = dict(meta, **{k: v for k, v in result["report"].items() if k != "version"})
    walls = dict(meta, segments=result["segments"], sources={k: sources[k] for k in sorted(used)})
    gaps = dict(meta, gaps=result["gaps"], free_ends=result["free_ends"])
    return result, meta, summary, walls, gaps


def process(p14, root=Path("artifacts")):
    p14 = p14.resolve()
    wall = read_pairs(p14)
    run = (
        root.resolve()
        / "p15"
        / wall["case_key"].split(":")[0]
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    require(
        run.resolve() == run
        and not any(
            run.is_relative_to(path)
            for path in (p14, Path("data").resolve(), Path("src").resolve())
        ),
        "输出与输入冲突",
    )
    result, meta, summary, walls, gaps = delivery(p14, wall, run.name)
    run.mkdir(parents=True)
    dump(run / "wall_segments.json", walls)
    dump(run / "nodes.json", dict(meta, nodes=result["nodes"]))
    dump(run / "gaps.json", gaps)
    dump(run / "wall_runs.json", dict(meta, runs=result["runs"]))
    demo = demos()
    dump(run / "demo.json", demo)
    dump(run / "report.json", summary)
    web = dict(
        result,
        report=summary,
        demo=demo,
        sources=walls["sources"],
    )
    template = Path(__file__).with_suffix(".html").read_text("utf8")
    (run / "index.html").write_text(template.replace("/*DATA*/", embedded(web)), "utf8")
    return run, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p14", type=Path)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    try:
        folder = args.p14 or max(
            (
                p.parent
                for p in Path("artifacts/p14").glob("*/*/report.json")
                if load(p).get("ok")
            ),
            key=lambda p: p.name,
        )
        run, status = process(folder, args.root)
    except (ValueError, TypeError, KeyError, IndexError, RuntimeError, OSError) as exc:
        print("P15 暂缓", exc, file=sys.stderr)
        return 2
    print(
        "P15",
        status["case_key"],
        "墙段",
        status["segments"],
        "节点",
        status["nodes"],
        "缺口",
        status["gaps"],
        "疑似门洞",
        len(status["door_gaps"]),
        run / "index.html",
    )
    if args.open:
        webbrowser.open((run / "index.html").as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
