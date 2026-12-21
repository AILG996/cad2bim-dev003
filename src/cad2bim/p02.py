"""从 P01 合格清单提取顶层直线，生成可离线打开的 P02 查看器。"""

import argparse
import gc
import hashlib
import json
import re
import sys
import webbrowser
from datetime import datetime
from pathlib import Path

import ezdxf

from cad2bim.defaults import REQUIRED_INPUT_FILES
from cad2bim.io.lines import read_drawing

DRAWINGS = {"architecture": "arch_dxf", "structure": "struct_dxf"}


def dump(path, data):
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def latest_sample() -> Path:
    """最新批次不完整时必须报错，不拿旧清单顶替。"""
    folder = Path("artifacts/p01/sample")
    candidates = sorted(p for p in folder.iterdir() if re.fullmatch(r"\d{8}-\d{6}-\d{6}", p.name))
    if not candidates:
        raise ValueError("没有找到公开题清单，请先运行 P01")
    return candidates[-1] / "manifest.json"


def validate_manifest(path):
    data = load(path)
    if not isinstance(data, dict) or data.get("version") != "P01.1":
        raise ValueError("需要 P01.1 清单")
    pack = data.get("pack_id")
    if not isinstance(pack, str) or not re.fullmatch(r"[\w-]+", pack):
        raise ValueError("题包标识不合法")
    if data.get("run_id") != path.parent.name or path.parent.parent.name != pack:
        raise ValueError("P01 批次或包名与目录不一致")
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("P01 没有可读的合格题目")
    seen = set()
    for row in cases:
        cid = row.get("case_id") if isinstance(row, dict) else None
        if not isinstance(cid, str) or not re.fullmatch(r"[0-9]{3}", cid) or cid in seen:
            raise ValueError(f"重复或非法题号 {cid}")
        if row.get("case_key") != f"{pack}:{cid}" or row.get("pack_id") != pack:
            raise ValueError(f"题号 {cid} 的主键或包名不匹配")
        seen.add(cid)
    return data


def checked_path(parent: Path, case: dict, key: str) -> Path:
    """按题号和专业锁定路径，验证副本未被换图。只读 P01 隔离目录。"""
    folder = parent / case["case_id"] / "source"
    path = folder / REQUIRED_INPUT_FILES[key]
    if Path(case["case_dir"]) != folder or Path(case[key]) != path or path.resolve() != path:
        raise ValueError(f"{key} 与 P01 隔离路径不一致")
    info = path.stat()
    if not path.is_file() or info.st_nlink != 1 or info.st_size != case["bytes"][key] or not info.st_size:
        raise ValueError(f"{path.name} 文件类型或字节数与清单不一致")
    digest = hashlib.sha256()
    with path.open("rb") as src:
        while chunk := src.read(1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != case["sha256"][key]:
        raise ValueError(f"{path.name} SHA-256 与清单不一致，请重新检查输入")
    return path


def process(manifest: Path, output: Path, case_ids=None) -> tuple[Path, dict]:
    manifest, output = manifest.resolve(), output.resolve()
    data = validate_manifest(manifest)
    if output.is_relative_to(manifest.parent):
        raise ValueError("不能把产物写进 P01 批次")
    if case_ids and set(case_ids) - {c["case_id"] for c in data["cases"]}:
        raise ValueError("指定题号不在 P01 合格清单内")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run = output / data["pack_id"] / stamp
    if run.resolve() != run:
        raise ValueError("输出路径发生重定向")
    run.mkdir(parents=True, exist_ok=False)
    report: dict = {
        "version": "P02.1",
        "pack_id": data["pack_id"],
        "run_id": stamp,
        "p01_manifest": str(manifest),
        "p01_run": data["run_id"],
        "ezdxf_version": ezdxf.__version__,
        "drawings": [],
        "errors": [],
        "complete_cases": [],
    }
    for case in data["cases"]:
        cid = case["case_id"]
        if case_ids and cid not in case_ids:
            continue
        folder = run / cid
        folder.mkdir()
        complete = True
        for discipline, key in DRAWINGS.items():
            tag = {"case_key": case["case_key"], "case_id": cid, "discipline": discipline}
            try:
                path = checked_path(manifest.parent, case, key)
                meta, stats, lines = read_drawing(path)
            except (
                OSError,
                ValueError,
                RuntimeError,
                TypeError,
                KeyError,
                AttributeError,
                IndexError,
                ezdxf.DXFError,
                OverflowError,
            ) as exc:
                complete = False
                message = f"{type(exc).__name__} {exc}"
                report["errors"].append({**tag, "error": message})
                print(case["case_key"], discipline, "拦截", message, flush=True)
                continue
            meta.update(tag, source=str(path), sha256=case["sha256"][key], bytes=case["bytes"][key])
            stats.update(tag)
            dump(folder / f"raw_meta_{discipline}.json", meta)
            dump(folder / f"entity_stats_{discipline}.json", stats)
            dump(folder / f"raw_lines_{discipline}.json", lines)
            dump(folder / f"degenerate_lines_{discipline}.json", [r for r in lines if r["is_degenerate"]])
            counts = stats["line_counts"]
            report["drawings"].append(
                {
                    **tag,
                    "file": path.name,
                    "header": meta["header"],
                    "seconds": meta["read_seconds"],
                    "total": stats["total"],
                    "line_count": len(lines),
                    **counts,
                }
            )
            print(
                case["case_key"],
                discipline,
                "LINE",
                len(lines),
                "重合",
                counts["exact"],
                "近重合",
                counts["near"],
                "竖向",
                counts["vertical"],
                "耗时",
                meta["read_seconds"],
                flush=True,
            )
            del meta, stats, lines
            gc.collect()
        if complete:
            report["complete_cases"].append(case["case_key"])
    dump(run / "report.json", report)
    return run, report


def viewer_data(folder, name):
    """把屏幕用的数据单独压紧，JSON 交接文件仍然保留完整字段和精度。"""
    meta = load(folder / f"raw_meta_{name}.json")
    stats = load(folder / f"entity_stats_{name}.json")
    lines = load(folder / f"raw_lines_{name}.json")
    return {
        "meta": meta,
        "eps": stats["degenerate_eps_raw"],
        "inserts": [
            [e["handle"], e["block_name"], e["layer"], e["insert"]]
            for e in stats["entities"]
            if e["type"] == "INSERT"
        ],
        "lines": [
            [
                r["handle"],
                r["layer"],
                r["linetype"],
                r["raw_start"],
                r["raw_end"],
                r["reason"] or r["kind"],
                r["order"],
            ]
            for r in lines
        ],
    }


def embedded(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )


def build_viewer(run, report, focus=""):
    """按图嵌入原始数据，浏览器仅解析当前一张。双击打开，无需本地服务器。"""
    template = Path(__file__).with_name("p02.html").read_text(encoding="utf8")
    before, after = template.split("<!--DATA-->")
    with (run / "index.html").open("x", encoding="utf8") as stream:
        stream.write(before)
        stream.write(
            '<script id="report" type="application/json">'
            + embedded({**report, "focus": focus})
            + "</script>\n"
        )
        for item in report["drawings"]:
            cid, name = item["case_id"], item["discipline"]
            payload = viewer_data(run / cid, name)
            stream.write(f'<script type="application/json" id="d-{cid}-{name}">')
            stream.write(embedded(payload))
            stream.write("</script>\n")
            del payload
        stream.write(after)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="指定 P01 合格清单，默认使用最新公开批次")
    parser.add_argument("--output", type=Path, default=Path("artifacts/p02"))
    parser.add_argument("--cases", nargs="+", help="仅处理清单中的指定题号")
    parser.add_argument("--focus", default="", help="首次打开定位到 题号:专业:句柄")
    parser.add_argument("--open", action="store_true", help="运行后打开查看器")
    args = parser.parse_args(argv)
    try:
        run, report = process(args.manifest or latest_sample(), args.output, args.cases)
        build_viewer(run, report, args.focus)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("双图完整", len(report["complete_cases"]), "题，失败", len(report["errors"]), "张")
    print(run / "index.html")
    if args.open:
        webbrowser.open((run / "index.html").as_uri())
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
