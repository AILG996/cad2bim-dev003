"""P27 阶段 A：整楼 IFC4 导出、独立回读、副本对抗验证与候选封存。

严格隔离红线：阶段 A 挂载 audit hook，物理禁止读取 reference.ifc、
evaluation/ 与任何反重力旧模块/成品区。
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

FORBIDDEN_TOKENS = (
    "reference.ifc",
    "/evaluation/",
    "evaluation/index.html",
    "/showcase/",
    "showcase/",
    "反重力工作成品区",
    "isolated_v01",
    "pipeline_v01",
    "/cad2bim/pipeline/",
    "batch_v01",
    "codex_bridge",
    "/cad2bim/eval/",
)


def guard(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        name = str(args[0]).lower().replace("\\", "/")
        if any(token in name for token in FORBIDDEN_TOKENS):
            raise PermissionError("P27 阶段 A 生成与导出禁止访问 " + name)


def build_viewer3d(model_doc, out_html: Path, *, note: str | None = None):
    from cad2bim.p02 import embedded
    from cad2bim.review3d import build as build_3d

    three = build_3d(model_doc, [])
    three["title"] = "P27 整楼模型 3D 交互查看"
    three["subtitle"] = (
        f"P27 · {model_doc['case_key']} · {len(model_doc['components'])} 条记录 · "
        f"{three['solids']} 几何体（不含标准答案）"
    )
    three["note"] = note or (
        f"{model_doc['case_key']} · P25 多层结构 + P26 多层独立围护"
        + (" + P18 楼梯栏杆整楼合拢；" if model_doc.get("p18") else "（P18 待核）；")
        + "待人工验收。"
    )
    template = Path(__file__).with_name("p23.html").read_text("utf8")
    out_html.write_text(template.replace("/*DATA*/", embedded(three)), "utf8")
    return dict(
        path=str(out_html),
        triangles=three["triangles"],
        solids=three["solids"],
        bbox=three["bbox"],
    )


def _snapshot_file(src: Path, dst: Path, digest_fn):
    if src.is_file():
        shutil.copy2(src, dst)
        return dict(source=str(src), snapshot=dst.name, sha256=digest_fn(dst), bytes=dst.stat().st_size)
    return None


def run_stage_a(
    p26_dir: Path,
    root: Path = Path("artifacts/codex_acceptance"),
    *,
    out_ifc_name: str = "model.ifc",
):
    from cad2bim.geo.column_sections import require
    from cad2bim.geo.p27_export import (
        digest,
        export_full_model_to_ifc,
        readback_full_ifc,
        run_adversarial_checks,
    )
    from cad2bim.p02 import dump, load

    p26_dir = Path(p26_dir).resolve()
    p26_report = load(p26_dir / "report.json")
    require(p26_report.get("version") == "P26.1" and p26_report.get("ok"), "需要已放行的 P26.1 批次")
    p25_dir = Path(p26_report["p25"]).resolve()
    p25_report = load(p25_dir / "report.json")
    require(p25_report.get("version") == "P25.1" and p25_report.get("ok"), "需要已放行的 P25.1 批次")

    src_model = p26_dir / "model_full.json"
    require(src_model.is_file(), "P26 缺少 model_full.json")
    src_model_sha = digest(src_model)
    model_doc = load(src_model)

    run_dir = Path(root).resolve() / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir.mkdir(parents=True)

    # 1. 保存只读来源快照（绝不改写上游历史批次）
    snaps = {}
    snaps["model_full"] = _snapshot_file(src_model, run_dir / "model_full.json", digest)
    snaps["interface_audit"] = _snapshot_file(p26_dir / "interface_audit.json", run_dir / "interface_audit.json", digest)
    snaps["pending"] = _snapshot_file(p26_dir / "pending.json", run_dir / "pending.json", digest)
    snaps["p25_evidence"] = _snapshot_file(p25_dir / "evidence.json", run_dir / "p25_evidence.json", digest)
    snaps["p25_structure"] = _snapshot_file(p25_dir / "structure_full.json", run_dir / "p25_structure_full.json", digest)
    snaps["p26_report"] = _snapshot_file(p26_dir / "report.json", run_dir / "p26_report.json", digest)
    snaps["p25_report"] = _snapshot_file(p25_dir / "report.json", run_dir / "p25_report.json", digest)
    require(snaps["model_full"]["sha256"] == src_model_sha, "模型快照哈希不一致")

    # 2. 整楼真实 IFC4 导出
    ifc_path = run_dir / out_ifc_name
    export_summary, mapping, expected_table = export_full_model_to_ifc(model_doc, ifc_path)
    dump(run_dir / "mapping.json", mapping)
    dump(run_dir / "expected.json", expected_table)
    dump(run_dir / "export_report.json", export_summary)

    # 3. 独立回读验证
    readback = readback_full_ifc(ifc_path, expected_table, mapping)
    dump(run_dir / "readback.json", readback)
    require(readback["ok"], f"整楼 IFC 独立回读失败: {readback['issues'][:5]} / {readback['element_issues_sample'][:3]}")

    # 4. 四类副本错例对抗验证（临时目录，绝不改动原件）
    with TemporaryDirectory(prefix="p27-adv-") as tmp_dir:
        adversarial = run_adversarial_checks(ifc_path, model_doc, expected_table, mapping, Path(tmp_dir))
    dump(run_dir / "adversarial.json", adversarial)
    require(adversarial["ok"], f"错例对抗验证未全部检出: {adversarial['checks']}")

    # 5. 生成离线交互 3D 查看产物（不含标准答案，不做视频/动画）
    col_sids = p25_report.get("column_storeys") or []
    rf_info = p25_report.get("rf_status") or {}
    coverage_note = (
        f"{model_doc['case_key']} 按实图覆盖柱层 {col_sids} / 梁板层 {p25_report.get('framing_storeys') or []}"
        f" / 围护层 {sorted((p26_report.get('per_storey_runs') or {}).keys())}"
        f"（{rf_info.get('storey_id', 'RF')} 局部屋面片={rf_info.get('local_meshes', 0)}，"
        f"P18={'已合拢' if p26_report.get('p18') else '待核'}）"
    )
    viewer_info = build_viewer3d(model_doc, run_dir / "viewer3d.html", note=coverage_note + "；待人工验收。")

    # 6. 生成待审计候选清单（经审计通过后再写正式不可变 frozen.json）
    file_names = [
        "model_full.json",
        out_ifc_name,
        "mapping.json",
        "expected.json",
        "export_report.json",
        "readback.json",
        "adversarial.json",
        "viewer3d.html",
        "interface_audit.json",
        "pending.json",
        "p25_evidence.json",
        "p25_structure_full.json",
        "p26_report.json",
        "p25_report.json",
    ]
    files = []
    for name in file_names:
        fpath = run_dir / name
        require(fpath.is_file(), f"缺少产出文件 {name}")
        files.append(dict(name=name, bytes=fpath.stat().st_size, sha256=digest(fpath)))

    candidate = dict(
        version="P27.1",
        status="pending_pre_freeze_audit",
        case_key=model_doc["case_key"],
        unit="mm",
        source_run_id=model_doc["run_id"],
        source_model_path=str(src_model),
        source_model_sha256=src_model_sha,
        model_path="model_full.json",
        sha256=digest(run_dir / "model_full.json"),
        ifc_path=out_ifc_name,
        ifc_sha256=digest(ifc_path),
        components=len(model_doc["components"]),
        aggregate_parents=export_summary["aggregate_parents"],
        geometric_elements=export_summary["geometric_elements"],
        closed_elements=readback["closed_elements"],
        internal_missing=0,
        ifc_readback_ok=readback["ok"],
        adversarial_ok=adversarial["ok"],
        reference_read=False,
        viewer3d=viewer_info,
        chain=dict(
            P07=str(Path(p26_report["p07_report"]).parent),
            P18=(str(p26_report["p18"]) if p26_report.get("p18") else None),
            P25=str(p25_dir),
            P26=str(p26_dir),
            P27=str(run_dir),
        ),
        drawing_coverage_note=coverage_note,
        files=files,
    )
    dump(run_dir / "freeze_candidate.json", candidate)
    print(
        "P27-STAGE-A",
        str(run_dir),
        "components",
        candidate["components"],
        "closed",
        f"{readback['closed_elements']}/{readback['geometric_elements']}",
        "max_err_mm",
        readback["max_coord_error_mm"],
        "adv",
        f"{adversarial['detected_count']}/{adversarial['total_checks']}",
        "model_sha256",
        candidate["sha256"],
        "ifc_sha256",
        candidate["ifc_sha256"],
    )
    return run_dir, candidate


def finalize_freeze(run_dir: Path, audit_note: str):
    from cad2bim.geo.column_sections import require
    from cad2bim.geo.p27_export import digest
    from cad2bim.p02 import dump, load

    run_dir = Path(run_dir).resolve()
    frozen_path = run_dir / "frozen.json"
    require(not frozen_path.exists(), "frozen.json 已存在，禁止覆盖不可变封存清单")
    candidate = load(run_dir / "freeze_candidate.json")
    # 落盘前逐文件复算 SHA-256，确保候选与磁盘完全一致
    for item in candidate["files"]:
        fpath = run_dir / item["name"]
        require(fpath.is_file(), f"封存文件缺失: {item['name']}")
        require(digest(fpath) == item["sha256"], f"封存文件哈希变化: {item['name']}")
        require(fpath.stat().st_size == item["bytes"], f"封存文件大小变化: {item['name']}")
    frozen = dict(
        candidate,
        status="frozen",
        frozen_at=datetime.now().isoformat(timespec="seconds"),
        pre_freeze_audit=audit_note,
        human_acceptance="待人工验收",
    )
    dump(frozen_path, frozen)
    print("P27-FROZEN", str(frozen_path), "sha256", frozen["sha256"], "ifc_sha256", frozen["ifc_sha256"])
    return frozen_path, frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p26", type=Path, help="P26 批次目录")
    parser.add_argument("--root", type=Path, default=Path("artifacts/codex_acceptance"))
    parser.add_argument("--finalize-freeze", type=Path, help="经子智能体 1 审计通过后，固化指定批次的 frozen.json")
    parser.add_argument("--audit-note", type=str, default="子智能体 1 只读审计通过，已复算哈希")
    args = parser.parse_args()
    try:
        if args.finalize_freeze:
            finalize_freeze(args.finalize_freeze, args.audit_note)
        else:
            if not args.p26:
                raise ValueError("阶段 A 需要显式指定 --p26")
            run_stage_a(args.p26, args.root)
    except Exception as exc:
        print("P27 阻断:", exc, file=sys.stderr)
        return 2
    return 0


if __name__ in ("__main__", "__mp_main__"):
    sys.addaudithook(guard)
if __name__ == "__main__":
    raise SystemExit(main())
