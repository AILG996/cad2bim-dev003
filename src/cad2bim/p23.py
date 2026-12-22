"""P23 结构正式合拢。把 P11–P13 的 45 个结构件并入 P19，并生成完整 3D。"""

import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import sys
import webbrowser

from cad2bim.geo.column_sections import require
from cad2bim.geo.fullmodel import demos, merge
from cad2bim.geo.structure import load as load_structure
from cad2bim.p02 import dump, embedded, load
from cad2bim.review3d import build as build_3d


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def process(p19, root=Path("artifacts")):
    p19 = p19.resolve()
    p19_report = load(p19 / "report.json")
    p20 = Path(p19_report["p20"]).resolve() if p19_report.get("p20") else None
    if p20 is None:
        p20 = max(
            (
                path.parent
                for path in Path("artifacts/p20").glob("*/*/report.json")
                if load(path).get("ok")
            ),
            key=lambda path: path.name,
        ).resolve()
    p20_report = load(p20 / "report.json")
    require(p19_report.get("version") == "P19.1" and p20_report.get("ok"), "需要 P19/P20 批次")
    model = load(p19 / "model.json")
    structure, sources = load_structure()
    full, summary = merge(model, structure, p20_report["expected_total"])
    require(summary["components"] == 199 and summary["missing"] == 0, "合拢数量不符")
    run = (
        root.resolve()
        / "p23"
        / p19_report["case_key"].split(":")[0]
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    require(
        run.resolve() == run
        and not any(run.is_relative_to(path) for path in (p19, p20, Path("src").resolve())),
        "输出与输入冲突",
    )
    run.mkdir(parents=True)
    meta = dict(
        version="P23.1",
        unit="mm",
        case_key=p19_report["case_key"],
        storey_id=p19_report["storey_id"],
        run_id=run.name,
        p19=str(p19),
        p19_run_id=p19_report["run_id"],
        p20=str(p20),
        p20_run_id=p20_report["run_id"],
        structure_sources=sources,
        hashes=dict(
            p19_model=sha256(p19 / "model.json"),
            p20_report=sha256(p20 / "report.json"),
            p11_columns=sha256(Path(sources["p11"])),
            p12_frame=sha256(Path(sources["p12"])),
        ),
        note="结构只读 P11–P13；屋面按 RF 10500 原标高保留待核；未重识别图纸。",
    )
    three = build_3d(full, [])
    three["title"] = "结构合拢 3D 验收"
    three["subtitle"] = "P23 · " + p19_report["case_key"] + " · 199 构件"
    three["note"] = "P19 围护与楼梯 154 + P11–P13 结构 45 = 199；屋面按 RF 10500 原标高保留待核。"
    template = Path(__file__).with_suffix(".html").read_text("utf8")
    (run / "index.html").write_text(template.replace("/*DATA*/", embedded(three)), "utf8")
    report = dict(meta, **summary, triangles=three["triangles"], solids=three["solids"], ifc_generated=False, reference_read=False)
    report["warnings"] = [
        "P13 屋面 RF 10500 与 F3 7200 相差 3300，按原标高保留待人工确认",
        "F1/F3 围护仍无上游批次；结构合拢不补围护",
        "45 个结构件来自 P11–P13 已放行 JSON，未重新识别图纸",
    ]
    dump(run / "model_full.json", full)
    dump(run / "structure.json", dict(meta, elements=structure, counts=summary["structure_counts"]))
    dump(run / "report.json", report)
    dump(run / "demo.json", demos())
    return run, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p19", type=Path)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    try:
        folder = args.p19 or max(
            (
                path.parent
                for path in Path("artifacts/p19").glob("*/*/report.json")
                if load(path).get("ok")
            ),
            key=lambda path: path.name,
        )
        run, status = process(folder, args.root)
    except (ValueError, TypeError, KeyError, IndexError, RuntimeError, OSError) as exc:
        print("P23 暂缓", exc, file=sys.stderr)
        return 2
    print(
        "P23",
        status["case_key"],
        "构件",
        status["components"],
        "结构",
        status["structure"],
        "漏建",
        status["missing"],
        "三角面",
        status["triangles"],
        run / "index.html",
    )
    if args.open:
        webbrowser.open((run / "index.html").resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
