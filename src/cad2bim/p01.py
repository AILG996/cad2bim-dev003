"""P01 本地检查入口。按题包和批次隔离，只有合格的题能交给下游。"""

import argparse
import json
import re
import sys
import webbrowser
from datetime import datetime
from pathlib import Path

from cad2bim.exceptions import Cad2BimError, SpecValidationError
from cad2bim.io.manifest import check_triplet, make_case_key, scan_case_dirs
from cad2bim.io.requirements import read_spec


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)


def explain_options(options):
    """把对照差异写成能直接拿去查原文的说明。"""
    result = []
    for option in options:
        label = option["method"]
        for key, name in [("width_mm", "宽"), ("thickness_mm", "厚"), ("struct_top_z_mm", "板顶")]:
            if key in option:
                label += f" {name} {option[key]:g} 毫米"
        result.append(label)
    return " 或 ".join(result)


def compare_review(spec, review):
    """公开练习专用的独立审题记录只做比对，不会回填解析结果。"""
    errors = []
    for name, expected in review.items():
        if name == "choices":
            actual = {item["object"]: item for item in spec["choices"]}
            for subject, fields in expected.items():
                if subject not in actual:
                    errors.append(f"缺少许可组「{subject}」")
                    continue
                for key, value in fields.items():
                    if actual[subject].get(key) != value:
                        item = actual[subject]
                        expected_text = explain_options(value) if key == "options" else str(value)
                        observed = (
                            explain_options(item["options"])
                            if key == "options"
                            else item.get(key, "未找到条件")
                        )
                        errors.append(
                            f"第 {item['source_line']} 行「{subject}」读到 {observed}。审题卡为 {expected_text}。"
                        )
            if len(actual) != len(spec["choices"]) or set(actual) - set(expected):
                errors.append("存在重复或未登记的许可组")
        elif spec.get(name) != expected:
            label = {"exclusions": "排除项"}.get(name, name)
            errors.append(f"{label}与审题卡不一致，请核对本题原文。")
    return errors


def check_pack(root, pack_id, output, expected=None, review=None, *, with_decisions=False):
    root, output = Path(root).resolve(), Path(output).resolve()
    reserved = re.fullmatch(r"(?i:con|prn|aux|nul|com[1-9]|lpt[1-9])", pack_id)
    if not re.fullmatch(r"[\w-]+", pack_id) or reserved:
        raise ValueError("包名只能使用字母、数字、汉字、下划线或短横线，不能用保留名")
    if output.is_relative_to(root):
        raise ValueError("输出目录不能放在原始题包内")
    scan = scan_case_dirs(root, pack_id)
    ids = {item["case_id"] for item in scan["cases"]}
    if expected is not None:
        if not expected or any(not re.fullmatch("[0-9]{3}", v) for v in expected):
            raise ValueError("预期题号必须为三位数字")
        ids.update(expected)
    if not ids:
        raise ValueError("没有找到三位数字的题号目录")
    if review is not None and (not isinstance(review, dict) or not set(review).issubset(ids)):
        raise ValueError("审题记录与题单不一致")
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run = output / pack_id / run_id
    if run.resolve().is_relative_to(root) or run.resolve() != run:
        raise ValueError("输出位置存在重定向，请选择独立目录")
    run.mkdir(parents=True, exist_ok=False)
    meta = {"version": "P01.1", "pack_id": pack_id, "run_id": run_id}
    manifest = {**meta, "cases": []}
    report = {**meta, "ignored_entries": scan["ignored_entries"], "blocked": [], "cases": []}
    for cid in sorted(ids):
        case_key = make_case_key(pack_id, cid)
        folder = run / cid
        spec = None
        info: dict
        errors: list[str]
        try:
            if expected is not None and cid not in expected:
                info, errors = {"bytes": {}}, ["题号不在本次题单内"]
            else:
                info, errors = check_triplet(root / cid, folder / "source")
            if "instruction_md" in info:
                try:
                    spec = read_spec(Path(info["instruction_md"]), cid)
                    errors.extend(compare_review(spec, (review or {}).get(cid, {})))
                except (UnicodeError, SpecValidationError, ValueError) as exc:
                    errors.append(f"instruction.md {exc}")
        except (OSError, RuntimeError) as exc:
            info, errors = {"bytes": {}}, [f"输入无法访问 {exc}"]
        row = {
            "case_id": cid,
            "case_key": case_key,
            "errors": errors,
            "bytes": info["bytes"],
            "reference_present": info.get("reference_present"),
        }
        if errors:
            report["blocked"].append({"case_key": case_key, "errors": errors})
        else:
            spec_file = folder / "spec.json"
            assert spec is not None
            save(spec_file, spec)
            manifest["cases"].append(
                {
                    "case_key": case_key,
                    "case_id": cid,
                    "pack_id": pack_id,
                    "case_dir": str(folder / "source"),
                    "spec_path": str(spec_file),
                    **{k: v for k, v in info.items() if k != "reference_present"},
                }
            )
        report["cases"].append({**row, "spec": spec})
    save(
        run / "missing_report.json",
        {**report, "cases": [{k: v for k, v in row.items() if k != "spec"} for row in report["cases"]]},
    )
    template = Path(__file__).with_name("p01.html").read_text(encoding="utf-8")
    data = json.dumps(report, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    # 先原子发布 P01 清单，附加模块独立验证后生成按钮。
    save(run / "manifest.tmp", manifest)
    (run / "manifest.tmp").rename(run / "manifest.json")
    if with_decisions and manifest["cases"]:
        from cad2bim.decisions import run as run_decisions

        run_decisions(run / "manifest.json", output, "development", linked=True)
        template = template.replace("const decisionsEnabled=false;", "const decisionsEnabled=true;", 1)
    (run / "index.html").write_text(template.replace("%%REPORT%%", data), encoding="utf-8")
    return run, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/sample"))
    parser.add_argument("--pack-id", default="sample")
    parser.add_argument("--output", type=Path, default=Path("artifacts/p01"))
    parser.add_argument("--expected", nargs="+", help="本轮完整题号列表")
    parser.add_argument("--review", type=Path, help="可选的独立审题记录")
    parser.add_argument("--open", action="store_true", help="打开本次核对页")
    parser.add_argument("--with-decisions", action="store_true", help="为合格题生成开发对比页面")
    args = parser.parse_args(argv)
    try:
        expected = args.expected
        if expected is None and args.pack_id == "sample":
            expected = [f"{i:03d}" for i in range(1, 6)]
        if args.pack_id == "sample" and args.review is None:
            args.review = Path("configs/p01_sample_review.json")
        review = json.loads(args.review.read_text(encoding="utf-8-sig")) if args.review else None
        run, report = check_pack(
            args.input_dir, args.pack_id, args.output, expected, review, with_decisions=args.with_decisions
        )
    except (OSError, ValueError, Cad2BimError) as exc:
        parser.error(str(exc))
    for row in report["cases"]:
        print(row["case_key"], "拦截 " + " / ".join(row["errors"]) if row["errors"] else "通过")
    print(f"检查 {len(report['cases'])} 题，拦截 {len(report['blocked'])} 题")
    print(run / "index.html")
    if args.open:
        webbrowser.open((run / "index.html").as_uri())
    return 1 if report["blocked"] else 0


if __name__ == "__main__":
    sys.exit(main())
