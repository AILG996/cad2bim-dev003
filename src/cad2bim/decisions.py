"""独立方案决策入口。比赛只从题包重新生成，开发实验必须显式导入。"""

import argparse
import hashlib
import json
import math
import sys
import webbrowser
from datetime import datetime
from pathlib import Path

import ezdxf

from cad2bim.decision_evidence import TOL_MM, collect
from cad2bim.exceptions import Cad2BimError
from cad2bim.io.requirements import read_spec
from cad2bim.p01 import save
from cad2bim.p02 import checked_path, embedded, latest_sample, load, validate_manifest

VERSION = "decision-1"
MODES = ("development", "competition")


def compare(group, evidence, note):
    """只在本组合法选项内比较。每个可复核的梯段或门最多支持一个选项。"""
    options = group["options"]
    if len(options) != 2 or options[0] == options[1]:
        raise ValueError("题目没有两个可区分的合法选项")
    support = [0, 0]
    if evidence:
        for row in evidence:
            width = row["width_mm"]
            if not math.isfinite(width) or width <= 0 or not row["handles"]:
                raise ValueError("测量值或图元来源无效")
            matches = [
                i for i, o in enumerate(options) if "width_mm" in o and abs(o["width_mm"] - width) <= TOL_MM
            ]
            if len(matches) == 1:
                support[matches[0]] += 1
    pick = int(support[1] > support[0])
    fallback = support[0] == support[1]
    if fallback:
        reason = (
            "没有足够的定位或尺寸证据" if not evidence else "两项获得相同数量的支持"
        ) + "。题面允许任选，按固定规则采用先列出的 A，未判定哪项更优。"
    else:
        reason = f"建筑平面图有 {len(evidence)} 组可核对的记录，{support[0]} 组支持 A，{support[1]} 组支持 B。按支持数选择 {'AB'[pick]}。"
    return {
        **group,
        "automatic": "AB"[pick],
        "rule": "first_permitted" if fallback else "drawing_support",
        "support": support,
        "reason": reason,
        "limitations": note,
        "evidence": evidence,
    }


def analyse(manifest: Path) -> dict:
    """只接受本批 P01 清单。重读题面核对许可，防止串题、过期或手工篡改选项。"""
    manifest = manifest.resolve()
    data = validate_manifest(manifest)
    cases = []
    for case in data["cases"]:
        cid = case["case_id"]
        folder = manifest.parent / cid
        spec_path = folder / "spec.json"
        if Path(case["spec_path"]) != spec_path or spec_path.resolve() != spec_path:
            raise ValueError(f"{cid} 题规路径不一致")
        paths = {
            k: checked_path(manifest.parent, case, k) for k in ("instruction_md", "arch_dxf", "struct_dxf")
        }
        spec = read_spec(paths["instruction_md"], cid)
        stored_spec = load(spec_path)
        def _norm_spec(d):
            return {
                k: v
                for k, v in d.items()
                if not (k == "competition_pack" and v is False)
                and not (k == "ref_storey_offset" and v is None)
            }
        if _norm_spec(spec) != _norm_spec(stored_spec):
            raise ValueError(f"{cid} 题规已变化，需重新运行 P01")
        evidence = collect(paths["arch_dxf"], spec)
        groups = []
        for n, (group, (rows, note)) in enumerate(zip(spec["choices"], evidence, strict=True), 1):
            key = f"{case['case_key']}:{n}"
            groups.append({"id": key, **compare(group, rows, note)})
        cases.append(
            {
                "case_key": case["case_key"],
                "case_id": cid,
                "sha256": case["sha256"],
                "restrictions": spec["restrictions"],
                "exclusions": spec["exclusions"],
                "groups": groups,
            }
        )
    result = {
        "version": VERSION,
        "pack_id": data["pack_id"],
        "p01_run": data["run_id"],
        "tolerance_mm": TOL_MM,
        "cases": cases,
    }
    result["batch"] = hashlib.sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return result


def select(report: dict, mode: str, experiment: dict | None = None) -> dict:
    """只接收实验编号、A/B 和备注。具体尺寸永远取自源题规。"""
    if mode not in MODES or (mode == "competition" and experiment is not None):
        raise ValueError("比赛模式禁止导入人工实验")
    overrides = {}
    if experiment is not None:
        if (
            not isinstance(experiment, dict)
            or set(experiment) != {"mode", "batch", "overrides"}
            or experiment["mode"] != "development"
            or experiment["batch"] != report["batch"]
        ):
            raise ValueError("实验记录类型或题包批次不匹配")
        overrides = experiment["overrides"]
        if not isinstance(overrides, dict):
            raise ValueError("实验记录格式错误")
    known = set()
    cases = []
    for case in report["cases"]:
        choices = []
        for group in case["groups"]:
            gid = group["id"]
            known.add(gid)
            picked = group["automatic"]
            note = ""
            if gid in overrides:
                item = overrides[gid]
                if (
                    not isinstance(item, dict)
                    or set(item) != {"option", "note"}
                    or item["option"] not in ("A", "B")
                    or not isinstance(item["note"], str)
                    or len(item["note"]) > 500
                ):
                    raise ValueError(f"{gid} 只允许选择 A 或 B，并保存不超过 500 字的备注")
                picked, note = item["option"], item["note"]
            choices.append(
                {
                    "id": gid,
                    "object": group["object"],
                    "condition": group.get("condition"),
                    "source_line": group["source_line"],
                    "selected": picked,
                    "option": group["options"]["AB".index(picked)],
                    "basis": "manual" if gid in overrides else group["rule"],
                    "automatic": group["automatic"],
                    "automatic_reason": group["reason"],
                    "experiment_note": note,
                }
            )
        cases.append(
            {
                "case_key": case["case_key"],
                "choices": choices,
                "exclusions": case["exclusions"],
                "restrictions": case["restrictions"],
            }
        )
    if set(overrides) - known:
        raise ValueError("实验记录包含不属于本批的选择")
    return {
        "version": VERSION,
        "mode": mode,
        "batch": report["batch"],
        "pack_id": report["pack_id"],
        "p01_run": report["p01_run"],
        "cases": cases,
    }


def publish(report, folder, mode, experiment=None, linked=False):
    plan = select(report, mode, experiment)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / "evidence.json", report)
    save(folder / "plan.json", plan)
    template = Path(__file__).with_name("decisions.html").read_text(encoding="utf8")
    payload = {
        "report": report,
        "mode": mode,
        "linked": linked,
        "initial": experiment["overrides"] if experiment is not None else {},
    }
    page = template.replace("%%DATA%%", embedded(payload))
    (folder / "index.html").write_text(page, encoding="utf8")
    print(
        mode,
        "许可组",
        sum(len(c["groups"]) for c in report["cases"]),
        "默认顺序",
        sum(g["rule"] == "first_permitted" for c in report["cases"] for g in c["groups"]),
    )
    print(folder / "index.html")
    return plan


def run(manifest, output, mode, experiment_path=None, linked=False):
    if mode not in MODES or mode == "competition" and experiment_path is not None:
        raise ValueError("比赛模式禁止导入人工实验")
    if experiment_path is not None and Path(experiment_path).suffix.lower() != ".json":
        raise ValueError("只允许导入 JSON 实验记录")
    experiment = load(experiment_path) if experiment_path is not None else None
    if experiment_path is not None and experiment is None:
        raise ValueError("空实验记录")
    report = analyse(manifest)
    if linked:
        folder = manifest.parent / "decisions"
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        folder = output.resolve() / report["pack_id"] / mode / stamp
        if folder.is_relative_to(manifest.resolve().parent) or folder.resolve() != folder:
            raise ValueError("输出目录与输入批次重叠或重定向")
    publish(report, folder, mode, experiment, linked)
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/decisions"))
    parser.add_argument("--experiment", type=Path, help="开发实验导出的 JSON")
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args(argv)
    try:
        folder = run(args.manifest or latest_sample(), args.output, args.mode, args.experiment)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, Cad2BimError, ezdxf.DXFError) as exc:
        parser.error(str(exc))
    if args.open:
        webbrowser.open((folder / "index.html").as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
