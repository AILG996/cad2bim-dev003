"""检查冻结文件、原批次一致性及同类距离的独立计算。"""

import sys
from pathlib import Path
import numpy as np
from trimesh.triangles import closest_point
from .geometry import load, sha
from .measure import TOL, close_to_surface


def verify(root):
    out = root / "evaluation"
    frozen = load(root / "frozen.json")
    source = Path(frozen["chain"]["P19"]) / "model.json"
    report = load(out / "report.json")
    assert report["model_sha256"] == frozen["sha256"] == sha(source)
    assert report["answer_sha256"] == sha(Path("data/sample/001/reference.ifc"))
    assert (
        load(source)["components"]
        == load(Path("artifacts/p19/sample/20261222-171545-050084/model.json"))[
            "components"
        ]
    )
    pred, ref = (load(out / (k + ".json")) for k in ("codex", "answer"))
    assert len(pred) + len(report["excluded"]) == frozen["components"]
    assert len({r["id"] for r in pred}) == len(pred)
    assert len({r["id"] for r in ref}) == len(ref)
    for cat, stat in report["stats"].items():
        for key, items in (("predicted", pred), ("answer", ref)):
            assert sum(r["cat"] == cat for r in items) == stat[key]
    print("封存哈希一致，P19 记录与原批次一致", len(pred), len(ref))
    rng = np.random.default_rng(417)
    checked = 0
    for rows in (pred, ref):
        for cat in report["stats"]:
            parts = [r for r in rows if r["cat"] == cat and r["f"]]
            if not parts:
                continue
            tris = np.vstack(
                [
                    np.asarray(r["v"]).reshape(-1, 3)[np.asarray(r["f"]).reshape(-1, 3)]
                    for r in parts
                ]
            )
            valid = (
                np.linalg.norm(
                    np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1
                )
                > 1e-10
            )
            tris = tris[valid]
            selected = tris[rng.choice(len(tris), 128)]
            points = selected.mean(axis=1) + rng.normal(
                scale=0.055, size=(len(selected), 3)
            )
            # 与独立的 trimesh 最近点实现比较，逐个三角面核对。
            dist = np.linalg.norm(closest_point(selected, points) - points, axis=1)
            for t, p, d in zip(selected, points, dist):
                actual = close_to_surface(
                    p[None, :],
                    t[None, :, :],
                    (t.min(0) - TOL)[None, :],
                    (t.max(0) + TOL)[None, :],
                    TOL,
                )[0]
                assert bool(actual) == bool(d <= TOL)
                checked += 1
    tris = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    pts = np.array(
        [[0.5, 0.05, 0.0], [0.5, 0.0501, 0.0], [1.03, 0.039, 0.0], [1.04, 0.04, 0.0]]
    )
    assert close_to_surface(
        pts, tris, tris.min(1) - TOL, tris.max(1) + TOL, TOL
    ).tolist() == [True, False, True, False]
    print("三角面独立抽检", checked, "项，线段及容差边界 4 项，全部通过")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
