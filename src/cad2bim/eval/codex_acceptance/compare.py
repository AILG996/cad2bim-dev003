"""仅在 Codex 模型封存后读取标准答案，输出分离的验收记录。"""

import json
from pathlib import Path
from collections import Counter
import sys
import numpy as np
from .geometry import answer, codex_model, sha, LABELS, load
from .measure import direction


def encode(row):
    return {
        **row,
        "v": row["v"].round(6).ravel().tolist(),
        "f": row["f"].ravel().tolist(),
    }


def compare(root):
    pred, exclude, frozen = codex_model(root)
    source = Path("data/sample/001/reference.ifc")
    ref, skipped = answer(source)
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
    p20 = load(Path(frozen["chain"]["P20"]) / "report.json")
    report = dict(
        case=frozen["case_key"],
        version="P19.1",
        run_id=Path(frozen["chain"]["P19"]).name,
        model_sha256=frozen["sha256"],
        answer_sha256=sha(source),
        tolerance_mm=50,
        note="同类表面双向近距比例，栏杆路径另看。仅作诊断，不是官方得分。",
        records=frozen["components"],
        excluded=exclude,
        ref_ignored=Counter(x[1] for x in skipped),
        internal_missing=p20["missing_total"],
        stats=stats,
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
    if sha(Path(frozen["chain"]["P19"]) / "model.json") != frozen["sha256"]:
        raise RuntimeError("评测期间封存结果发生变化")


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
