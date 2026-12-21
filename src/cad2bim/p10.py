"""P10 从磁盘独立量取 IFC 尺寸，和外部手算表比较。无参数时运行三步模拟试验。"""

import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import webbrowser

import ifcopenshell

from cad2bim.ifc_engine.readback import compare, digest
from cad2bim.p02 import dump, embedded, load

CONFIG = Path(__file__).resolve().parents[2] / "configs"


def shifted_copy(original, dest, dx_mm):
    if dest.exists():
        raise ValueError("禁止覆盖已有文件")
    f = ifcopenshell.open(str(original))
    columns = f.by_type("IfcColumn")
    if len(columns) != 1 or len(f.by_type("IfcElement")) != 1:
        raise ValueError("偏移试验仅用于单柱")
    location = columns[0].ObjectPlacement.RelativePlacement.Location
    x, y, z = location.Coordinates
    location.Coordinates = (x + float(dx_mm), y, z)
    f.write(str(dest))


def process(folder=None, root=Path("artifacts"), expected=None, model=None):
    if model is not None and folder is not None:
        raise ValueError("--ifc 与 --p09 不能同时使用")
    if folder is None and model is None:
        if expected is not None:
            raise ValueError("请指定 --p09 或 --ifc")
        # 等待写入进程彻底退出，再从其明确返回的目录读取文件。
        result = subprocess.run(
            [sys.executable, "-m", "cad2bim.p09", "--root", str(root)],
            capture_output=True,
            text=True,
            encoding="utf8",
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        if result.returncode:
            raise ValueError(result.stderr)
        folder = Path(result.stdout.strip().splitlines()[-1].removeprefix("P09 ")).parent
    mapping = None
    demo = False
    if folder is not None:
        folder = folder.resolve()
        summary = load(folder / "report.json")
        if (
            summary["version"] != "P09.1"
            or summary["run_id"] != folder.name
            or summary["mapping_sha256"] != digest(folder / "mapping.json")
        ):
            raise ValueError("P09 批次或编号映射不符")
        model = folder / "model.ifc"
        mapping = load(folder / "mapping.json")
        demo = summary["demo"] and expected is None
    if demo:
        expected = CONFIG / "p10_column.json"
    if expected is None or model is None:
        raise ValueError("非模拟文件须提供独立 --expected 手算表")
    model = model.resolve()
    if model.suffix.lower() != ".ifc" or model.name.lower() == "reference.ifc":
        raise ValueError("仅检查本次导出的 IFC")
    run = root.resolve() / "p10" / ("demo" if demo else "input") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if run.is_relative_to(model.parent) and folder is not None:
        raise ValueError("禁止写入 P09 批次")
    table = load(expected)
    measured = compare(model, table, mapping)
    if folder is not None and measured["sha256"] != summary["sha256"]:
        measured["issues"].append("文件指纹与 P09 交付不一致")
        measured["ok"] = False
    run.mkdir(parents=True)
    dump(run / "expected.json", table)
    dump(run / "original.json", measured)
    data = dict(
        stage=10,
        model=measured,
        original=model.as_uri(),
        p09=(folder / "index.html").as_uri() if folder else None,
    )
    ok = measured["ok"]
    if demo and folder is not None and ok:
        high = compare(
            folder / "elevated" / "model.ifc",
            load(CONFIG / "p10_elevated.json"),
            load(folder / "elevated" / "mapping.json"),
        )
        dump(run / "elevated.json", high)
        shifted = run / "shifted.ifc"
        shifted_copy(model, shifted, 100)
        fault = compare(shifted, table, mapping)
        dump(run / "shifted.json", fault)
        restored = compare(model, table, mapping)
        dump(run / "restored.json", restored)
        data.update(elevated=high, shifted=fault, restored=restored)
        row = fault["elements"][0]
        ok = bool(
            high["ok"]
            and not fault["ok"]
            and not fault["issues"]
            and len(row["issues"]) == 2
            and all("X " in s for s in row["issues"])
            and all(
                abs(x - y) < 1e-6
                for key in ("delta_min_mm", "delta_max_mm")
                for x, y in zip(row[key], (100, 0, 0))
            )
            and restored == measured
        )
    report = dict(
        version="P10.1",
        run_id=run.name,
        demo=demo,
        ok=ok,
        model=str(model),
        expected=str(expected.resolve()),
        sha256=measured["sha256"],
        count=len(measured["elements"]),
        checks={k: v["ok"] for k, v in data.items() if isinstance(v, dict)},
        issues=measured["issues"]
        + [dict(element_id=r["element_id"], issues=r["issues"]) for r in measured["elements"] if r["issues"]],
    )
    dump(run / "report.json", report)
    page = Path(__file__).with_name("model.html").read_text("utf8")
    (run / "index.html").write_text(page.replace("/*DATA*/", embedded(data)), "utf8")
    return run, report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--p09", type=Path, help="P09 批次目录")
    cli.add_argument("--ifc", type=Path, help="单独检查 IFC")
    cli.add_argument("--expected", type=Path, help="独立手算预期表")
    cli.add_argument("--root", type=Path, default=Path("artifacts"))
    cli.add_argument("--open", action="store_true")
    args = cli.parse_args()
    try:
        run, report = process(args.p09, args.root, args.expected, args.ifc)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        print("P10 失败", exc, file=sys.stderr)
        return 2
    print("P10", report["checks"], run / "index.html")
    if args.open:
        webbrowser.open((run / "index.html").as_uri())
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
