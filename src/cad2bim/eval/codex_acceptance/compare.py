"""仅在 Codex 模型封存后读取标准答案，输出分离的验收记录。"""

import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from .geometry import (
    LABELS,
    STOREY_ORDER,
    answer,
    codex_model,
    load,
    resolve_frozen_model,
    sha,
)
from .measure import direction


def encode(row):
    return {
        **row,
        "v": row["v"].round(6).ravel().tolist(),
        "f": row["f"].ravel().tolist(),
    }


def _weighted_ratio(items):
    """汇总已按面积/长度加权采样并计算过 ratio 与 samples 的构件均值。"""
    if not items:
        return None
    total_w = 0.0
    hit_w = 0.0
    for r in items:
        w = r.get("weight")
        if w is None:
            w = float(r.get("samples", 0))
        if w > 0 and r.get("ratio") is not None:
            total_w += w
            hit_w += w * float(r["ratio"])
    if total_w <= 0:
        return None
    return round(hit_w / total_w, 6)


def _geom_weight(row):
    v = row["v"]
    if not len(row["f"]):
        return float(np.linalg.norm(np.diff(v, axis=0), axis=1).sum())
    t = v[row["f"]]
    u = t[:, 1] - t[:, 0]
    w = t[:, 2] - t[:, 0]
    return float((np.linalg.norm(np.cross(u, w), axis=1) * 0.5).sum())


def _clone_rows(rows):
    return [dict(r) for r in rows]


def _compute_storey_stats(pred, ref):
    out = {}
    rng_local = np.random.default_rng(20261223)
    for sid in STOREY_ORDER:
        bucket = {}
        for cat, name in LABELS.items():
            a = [r for r in pred if r.get("storey") == sid and r["cat"] == cat]
            b = [r for r in ref if r.get("storey") == sid and r["cat"] == cat]
            a_local = _clone_rows(a)
            b_local = _clone_rows(b)
            in_p, _ = direction(a_local, b_local, rng_local)
            in_c, _ = direction(b_local, a_local, rng_local)
            bucket[cat] = dict(
                name=name,
                predicted=len(a),
                answer=len(b),
                precision=_weighted_ratio(a),
                coverage=_weighted_ratio(b),
                in_storey_precision=in_p,
                in_storey_coverage=in_c,
            )
        out[sid] = bucket
    return out


def _compute_baseline_diff(stats, baseline_dir):
    baseline_dir = Path(baseline_dir).resolve()
    base_report = load(baseline_dir / "report.json")
    base_index = baseline_dir / "index.html"
    rows = {}
    for cat, cur in stats.items():
        old = base_report["stats"].get(cat, {})
        old_p = old.get("precision")
        old_c = old.get("coverage")
        cur_p = cur.get("precision")
        cur_c = cur.get("coverage")
        rows[cat] = dict(
            name=cur["name"],
            old_predicted=old.get("predicted", 0),
            new_predicted=cur["predicted"],
            answer=cur["answer"],
            old_precision=old_p,
            new_precision=cur_p,
            delta_precision=(
                round(cur_p - old_p, 6)
                if cur_p is not None and old_p is not None
                else None
            ),
            old_coverage=old_c,
            new_coverage=cur_c,
            delta_coverage=(
                round(cur_c - old_c, 6)
                if cur_c is not None and old_c is not None
                else None
            ),
        )
    return dict(
        baseline_dir=str(baseline_dir),
        baseline_index_exists=base_index.is_file(),
        baseline_version=base_report.get("version"),
        baseline_run_id=base_report.get("run_id"),
        baseline_model_sha256=base_report.get("model_sha256"),
        baseline_records=base_report.get("records"),
        categories=rows,
    )


def compare(root, baseline=None):
    root = Path(root).resolve()
    pred, exclude, frozen = codex_model(root)
    _, model_path, ifc_path = resolve_frozen_model(root)
    for row in pred:
        row["weight"] = _geom_weight(row)
    source = Path("data/sample/001/reference.ifc")
    ref, skipped = answer(source)
    for row in ref:
        row["weight"] = _geom_weight(row)

    stats = {}
    rng = np.random.default_rng(20261222)
    for cat, name in LABELS.items():
        a = [r for r in pred if r["cat"] == cat]
        b = [r for r in ref if r["cat"] == cat]
        p, n = direction(a, b, rng)
        recall, m = direction(b, a, rng)
        stats[cat] = dict(
            name=name,
            predicted=len(a),
            answer=len(b),
            precision=p,
            coverage=recall,
            pred_samples=n,
            ref_samples=m,
        )
        print(cat, stats[cat], flush=True)

    storey_stats = _compute_storey_stats(pred, ref)
    baseline_diff = _compute_baseline_diff(stats, baseline) if baseline else None

    if "chain" in frozen and "P20" in frozen["chain"]:
        p20 = load(Path(frozen["chain"]["P20"]) / "report.json")
        internal_missing = p20["missing_total"]
    else:
        internal_missing = frozen.get("internal_missing", 0)

    gates = dict(
        structure_inventory_zero=bool(internal_missing == 0),
        whole_building_drawing_coverage=frozen.get(
            "drawing_coverage_note",
            "001 已按实图覆盖 F1–F3 结构与围护（F1 确认无结构楼板；RF 仅局部 6 片坡屋面放行）；002–005 仅到 P07",
        ),
        ifc_geometry_readback_ok=frozen.get("ifc_readback_ok"),
        human_acceptance="待人工验收",
        official_score=None,
    )

    report = dict(
        case=frozen["case_key"],
        version=frozen.get("version", "P19.1"),
        run_id=frozen.get("source_run_id", model_path.parent.name),
        freeze_dir=str(root),
        model_sha256=frozen["sha256"],
        ifc_sha256=frozen.get("ifc_sha256"),
        answer_sha256=sha(source),
        tolerance_mm=50,
        note="同类表面双向近距比例（50 mm），栏杆路径按长度加权。仅作几何排查诊断，不是官方竞赛成绩，不含官方等效规则。",
        records=frozen["components"],
        geometric_elements=len(pred),
        excluded=exclude,
        ref_ignored=dict(Counter(x[1] for x in skipped)),
        internal_missing=internal_missing,
        stats=stats,
        storey_order=list(STOREY_ORDER),
        storey_stats=storey_stats,
        baseline_diff=baseline_diff,
        gates=gates,
    )
    out = root / "evaluation"
    out.mkdir(exist_ok=True)

    def write(name, data):
        (out / name).write_text(
            json.dumps(
                data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ),
            "utf8",
        )

    write("report.json", report)
    for side, rows in (("codex", pred), ("answer", ref)):
        write(side + ".json", [encode(r) for r in rows])
        write(
            side + "_records.json",
            [{k: v for k, v in r.items() if k not in ("v", "f")} for r in rows],
        )
    if sha(model_path) != frozen["sha256"]:
        raise RuntimeError("评测期间封存模型发生变化")
    if ifc_path is not None and frozen.get("ifc_sha256") and sha(ifc_path) != frozen["ifc_sha256"]:
        raise RuntimeError("评测期间封存 IFC 发生变化")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--baseline", type=Path, default=None)
    args = parser.parse_args()
    compare(args.run_dir, baseline=args.baseline)


if __name__ == "__main__":
    main()
