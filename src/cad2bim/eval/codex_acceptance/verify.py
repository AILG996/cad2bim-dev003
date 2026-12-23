"""检查冻结文件、原批次一致性及同类距离的独立计算。"""

import sys
from pathlib import Path
import numpy as np
from trimesh.triangles import closest_point
from .geometry import load, resolve_frozen_model, sha
from .measure import TOL, close_to_surface


def verify(root):
    root = Path(root).resolve()
    out = root / "evaluation"
    frozen, source_model, source_ifc = resolve_frozen_model(root)
    report = load(out / "report.json")
    assert report["model_sha256"] == frozen["sha256"] == sha(source_model)
    if frozen.get("ifc_sha256"):
        assert source_ifc is not None
        assert report["ifc_sha256"] == frozen["ifc_sha256"] == sha(source_ifc)
    assert report["answer_sha256"] == sha(Path("data/sample/001/reference.ifc"))
    if frozen.get("version") is None:
        assert (
            load(source_model)["components"]
            == load(Path("artifacts/p19/sample/20261222-171545-050084/model.json"))[
                "components"
            ]
        )
    elif frozen.get("source_model_path") and frozen.get("source_model_sha256"):
        upstream_model = Path(frozen["source_model_path"]).resolve()
        assert sha(upstream_model) == frozen["source_model_sha256"] == frozen["sha256"]
    pred, ref = (load(out / (k + ".json")) for k in ("codex", "answer"))
    assert len(pred) + len(report["excluded"]) == frozen["components"]
    assert len({r["id"] for r in pred}) == len(pred)
    assert len({r["id"] for r in ref}) == len(ref)
    for cat, stat in report["stats"].items():
        for key, items in (("predicted", pred), ("answer", ref)):
            assert sum(r["cat"] == cat for r in items) == stat[key]
    if report.get("storey_stats"):
        for cat in report["stats"]:
            p_sum = sum(
                report["storey_stats"][sid][cat]["predicted"]
                for sid in report["storey_order"]
            )
            a_sum = sum(
                report["storey_stats"][sid][cat]["answer"]
                for sid in report["storey_order"]
            )
            assert p_sum == report["stats"][cat]["predicted"], f"{cat} 分层预测汇总不符"
            assert a_sum == report["stats"][cat]["answer"], f"{cat} 分层答案汇总不符"
    print("封存哈希一致（模型 + IFC + 标准答案）", len(pred), len(ref))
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
