# -*- coding: utf-8 -*-
"""轴号块判据缓存 A/B 基准（可复现证据，不是生产链路的一部分）。

测的是真实重复：一张 DXF 会被 P06/P07 按视图反复取轴（初赛实测单图 9~15 个视图），
每个视图都要对视图内每个 INSERT 判一次"这是不是轴号块"。旧实现每个视图新建一张
局部表，同名天正块被逐图元重扫 N 遍；新实现把判定结果挂到文档对象上跨视图复用。

用法：
    python scripts/bench_axis_block_cache.py                 # 默认测 prelim 001/005/010
    python scripts/bench_axis_block_cache.py --rounds 15 --case 005
只读图纸，不写任何产物。
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import ezdxf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cad2bim.views import dxf_utils as du  # noqa: E402


def insert_names(doc, limit: int = 4000) -> list[str]:
    """取轴网展开后看到的 INSERT 块名序列（复刻视图里真实遇到的判定顺序）。"""
    names: list[str] = []
    for ent in du.iter_grid_entities(doc):
        if ent.dxftype() == "INSERT":
            n = ent.dxf.get("name", "")
            if n:
                names.append(n)
                if len(names) >= limit:
                    break
    return names


def bench_pair(path: Path, rounds: int) -> dict:
    doc = ezdxf.readfile(path)
    names = insert_names(doc)
    if not names:
        return {"file": path.name, "skipped": "轴网展开后无 INSERT"}

    # A：旧行为——每"视图"一张新局部表
    du.reset_block_cache_stats()
    du.DOC_BLOCK_CACHE_ENABLED = False
    t0 = time.perf_counter()
    for _ in range(rounds):
        per_view: dict[str, bool] = {}
        for n in names:
            du.block_has_axis_bubble_geometry(doc, n, per_view)
    old = time.perf_counter() - t0

    # B：新行为——文档级缓存
    du.reset_block_cache_stats()
    du.DOC_BLOCK_CACHE_ENABLED = True
    st = du.block_cache_stats()
    t0 = time.perf_counter()
    for _ in range(rounds):
        for n in names:
            du.block_has_axis_bubble_geometry(doc, n)
    new = time.perf_counter() - t0
    stats = du.block_cache_stats()

    # 结果一致性：同一批块名的判定值必须逐位相同（只加速，不改判据）
    du.DOC_BLOCK_CACHE_ENABLED = False
    vals_old = [du.block_has_axis_bubble_geometry(doc, n, {}) for n in names]
    du.DOC_BLOCK_CACHE_ENABLED = True
    vals_new = [du.block_has_axis_bubble_geometry(doc, n) for n in names]
    du.DOC_BLOCK_CACHE_ENABLED = True

    return {
        "file": path.name,
        "distinct_blocks": len(set(names)),
        "inserts_per_view": len(names),
        "views": rounds,
        "old_s": round(old, 3),
        "new_s": round(new, 3),
        "speedup": round(old / new, 2) if new > 0 else None,
        "doc_hits": stats["doc_hits"] - st["doc_hits"],
        "scans": stats["scans"] - st["scans"],
        "identical": vals_old == vals_new,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", action="append", help="限定题号，如 --case 005 --case 010")
    ap.add_argument("--rounds", type=int, default=12, help="模拟视图数（默认 12）")
    ap.add_argument("--disc", action="append", help="限定专业 architecture/structure")
    args = ap.parse_args()

    base = ROOT / "data" / "preliminary"
    targets: list[Path] = []
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        if args.case and d.name not in args.case:
            continue
        for disc in args.disc or ("architecture", "structure"):
            f = d / "input" / f"{disc}.dxf"
            if f.is_file():
                targets.append(f)

    if not targets:
        print("未找到图纸，检查 data/preliminary/", file=sys.stderr)
        return 2

    rows = []
    for f in targets:
        print(f"基准 {f.parent.parent.name}/{f.stem} ...", flush=True)
        r = bench_pair(f, args.rounds)
        rows.append(r)
        print("   ", r, flush=True)

    ok = [r for r in rows if "old_s" in r]
    print("\n=== 汇总 ===")
    print(f"{'文件':<26}{'不同块':>7}{'每视图INSERT':>13}{'旧(s)':>9}{'新(s)':>9}{'提速':>8}{'跨视图命中':>11}{'实际扫块':>9}{'判据一致':>9}")
    for r in ok:
        print(
            f"{r['file']:<26}{r['distinct_blocks']:>7}{r['inserts_per_view']:>13}"
            f"{r['old_s']:>9}{r['new_s']:>9}{r['speedup']:>8}"
            f"{r['doc_hits']:>11}{r['scans']:>9}{str(r['identical']):>9}"
        )
    if ok:
        sp = [r["speedup"] for r in ok if r["speedup"]]
        same = all(r["identical"] for r in ok)
        print(f"\n视图数={args.rounds}  中位提速={statistics.median(sp):.2f}x  判据逐位一致={same}")
        if not same:
            print("!! 判据不一致，禁止合入", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
