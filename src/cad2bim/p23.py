"""P23 结构正式合拢。显式绑定 P19/P20/P11–P13 批次，排除 TEST 与异题件，并生成完整 3D。"""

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
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def _resolve_dir(explicit, fallback, label):
    chosen = explicit or (Path(fallback) if fallback else None)
    require(chosen is not None, f"P23 必须显式绑定 {label} 批次，禁止按最新时间选批")
    folder = Path(chosen).resolve()
    require(folder.is_dir() and (folder / "report.json").is_file(), f"{label} 批次目录或 report.json 不存在: {folder}")
    return folder


def process(
    p19,
    root=Path("artifacts"),
    *,
    p20=None,
    p11=None,
    p12=None,
    p13=None,
):
    p19 = Path(p19).resolve()
    p19_report = load(p19 / "report.json")
    require(p19_report.get("version") in ("P19.1", "P19.2") and p19_report.get("ok"), "需要已放行的 P19 批次")
    require(p19_report.get("run_id") == p19.name, "P19 批次目录不符")
    case_key = p19_report["case_key"]

    p20_dir = _resolve_dir(p20, p19_report.get("p20"), "P20")
    p20_report = load(p20_dir / "report.json")
    require(p20_report.get("ok") and p20_report.get("run_id") == p20_dir.name, "P20 批次未放行或目录不符")
    require(p20_report.get("case_key") == case_key, f"异题: P20 属于 {p20_report.get('case_key')}，与 P19 {case_key} 不符")
    require(
        Path(p20_report["p19"]).resolve() == p19,
        f"串批: P20 引用的 P19 ({p20_report.get('p19')}) 与当前 P19 ({p19}) 不一致",
    )

    p11_dir = _resolve_dir(p11, p20_report.get("p11") or p19_report.get("p11"), "P11")
    p12_dir = _resolve_dir(p12, p20_report.get("p12") or p19_report.get("p12"), "P12")
    p13_dir = _resolve_dir(p13, p20_report.get("p13") or p19_report.get("p13"), "P13")
    for label, actual_dir in (("p11", p11_dir), ("p12", p12_dir), ("p13", p13_dir)):
        bound_val = p20_report.get(label)
        if bound_val:
            require(
                Path(bound_val).resolve() == actual_dir,
                f"串批: 显式传入的 {label.upper()} ({actual_dir}) 与 P20 绑定路径 ({bound_val}) 不一致",
            )

    model = load(p19 / "model.json")
    structure, sources = load_structure(
        p11_dir,
        p12_dir,
        p13_dir,
        case_key=case_key,
        p07_path=p20_report.get("p07"),
    )
    if p19_report.get("version") == "P19.2" and p19_report.get("structure_components", 0) > 0:
        raise ValueError("输入 P19.2 已包含结构构件，拒绝重复合拢；请传入 P19.1 围护基线")

    full, summary = merge(model, structure, p20_report["expected_total"], case_key=case_key)
    require(
        summary["missing"] == 0 and summary["overbuilt"] == 0,
        f"合拢校验未清零: missing={summary['missing']}, overbuilt={summary['overbuilt']}",
    )
    require(
        len(full["components"]) == len({item["component_id"] for item in full["components"]}),
        "合拢后构件编号重复",
    )

    run = (
        Path(root).resolve()
        / "p23"
        / case_key.split(":")[0]
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    protected = (p19, p20_dir, p11_dir, p12_dir, p13_dir, Path("src").resolve(), Path("data").resolve())
    require(
        run.resolve() == run and not any(run.is_relative_to(path) for path in protected),
        "输出与输入冲突",
    )
    run.mkdir(parents=True)

    hashes = dict(
        p19_model=sha256(p19 / "model.json"),
        p20_report=sha256(p20_dir / "report.json"),
    )
    for src in sources["sources"]:
        hashes[f"{src['module'].lower()}_{src['group']}"] = src["sha256"]

    meta = dict(
        version="P23.2",
        unit="mm",
        case_key=case_key,
        storey_id=p19_report["storey_id"],
        run_id=run.name,
        p19=str(p19),
        p19_run_id=p19_report["run_id"],
        p20=str(p20_dir),
        p20_run_id=p20_report["run_id"],
        p11=str(p11_dir),
        p12=str(p12_dir),
        p13=str(p13_dir),
        p07=sources["p07"],
        structure_sources=sources,
        excluded_groups=sources["excluded_groups"],
        lineage_notes=sources["lineage_notes"],
        hashes=hashes,
        note="结构只读显式绑定的 P11–P13 实图分组；已排除 TEST 与异题件；保留屋面三角网与 RF 10500 待核标高。",
    )
    three = build_3d(full, [])
    three["title"] = "结构合拢 3D 验收"
    three["subtitle"] = f"P23 · {case_key} · {summary['components']} 构件"
    three["note"] = (
        f"P19 围护与楼梯 {summary['p19_components']} + 实图结构 {summary['structure']} = {summary['components']}；"
        "已排除 TEST 与异题分组；屋面按 RF 10500 原标高保留三角网待核。"
    )
    template = Path(__file__).with_suffix(".html").read_text("utf8")
    (run / "index.html").write_text(template.replace("/*DATA*/", embedded(three)), "utf8")
    report = dict(
        meta,
        **summary,
        triangles=three["triangles"],
        solids=three["solids"],
        ifc_generated=False,
        reference_read=False,
    )
    report["warnings"] = [
        "P13 屋面 RF 10500 与 F3 7200 相差 3300，保留三角网与 140 mm 竖厚假设待人工确认",
        "F1/F3 围护与二层 3 根暂缓柱仍无放行上游；结构合拢不补围护",
        f"{summary['structure']} 个实图结构件来自显式绑定的 P11–P13，已排除 P13 steps/gable TEST 件与 P12 drop/before/demo",
    ] + [note["note"] for note in sources["lineage_notes"]]
    dump(run / "model_full.json", full)
    dump(run / "structure.json", dict(meta, elements=structure, counts=summary["structure_counts"]))
    dump(run / "report.json", report)
    dump(run / "demo.json", demos())
    return run, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p19", type=Path, required=True)
    parser.add_argument("--p20", type=Path, required=True)
    parser.add_argument("--p11", type=Path)
    parser.add_argument("--p12", type=Path)
    parser.add_argument("--p13", type=Path)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    try:
        run, status = process(
            args.p19,
            args.root,
            p20=args.p20,
            p11=args.p11,
            p12=args.p12,
            p13=args.p13,
        )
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
