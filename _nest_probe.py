"""验证三条改法的真实收益，避免凭猜动公共模块。

假设1 图层继承：块内 CIRCLE/TEXT 的 dxf.layer 是否大量为 "0"(BYBLOCK)，
      导致 is_grid_bubble_layer 直接判 False。
假设2 虚线轴线：AXIS/DOTE 图层的 LINE·LWPOLYLINE 段长分布，是否大量单段 <4000mm
      （我们现判据要求单段 >=4000 才算轴线 → 虚线轴线整条丢失）。
假设3 嵌套深度：轴号块相对 modelspace 的 INSERT 嵌套层数，现 max_depth=2 是否不够。
"""

import collections
import sys

import ezdxf

sys.argv = sys.argv[:1] + (sys.argv[1:] or ["004", "005", "010"])


def layer_of_stack(doc, name, depth=0, seen=None):
    """块内实体的「有效图层」：图层为 0 时继承父 INSERT 图层。"""
    if seen is None:
        seen = set()
    if name in seen or depth > 16:
        return
    seen.add(name)
    try:
        blk = doc.blocks.get(name)
    except Exception:
        return
    if blk is None:
        return
    for e in blk:
        try:
            ly = e.dxf.layer
        except Exception:
            ly = ""
        yield e, ly, depth
        if e.dxftype() == "INSERT":
            try:
                yield from layer_of_stack(doc, e.dxf.name, depth + 1, set(seen))
            except Exception:
                pass


for case in sys.argv[1:]:
    print("=" * 76, "CASE", case)
    for kind in ("architecture", "structure"):
        try:
            doc = ezdxf.readfile(f"data/preliminary/{case}/input/{kind}.dxf")
        except Exception as e:  # noqa: BLE001
            print("  read fail", str(e)[:60])
            continue

        # 假设1
        zero_layer = collections.Counter()
        named_layer = collections.Counter()
        maxdepth = 0
        for blk in doc.blocks:
            if blk.name.startswith("*"):
                continue
            for e in blk:
                try:
                    et, ly = e.dxftype(), e.dxf.layer
                except Exception:
                    continue
                if et in ("CIRCLE", "TEXT", "MTEXT", "ATTDEF", "INSERT"):
                    (zero_layer if ly == "0" else named_layer)[(et, ly)] += 1
            for e, ly, d in layer_of_stack(doc, blk.name):
                maxdepth = max(maxdepth, d)
        print(f"-- {kind}: 假设1 layer=='0'(BYBLOCK) 的关键实体数 = {sum(zero_layer.values())} "
              f"vs 具名图层 = {sum(named_layer.values())}")
        for k, n in zero_layer.most_common(6):
            print(f"     BYBLOCK {k[0]:<8} n={n}")
        print(f"   假设3 最大嵌套深度 ≈ {maxdepth}（现 iter_grid_entities max_depth=2）")

        # 假设2：轴线图层段长分布（顶层 + 块内）
        seglen = collections.Counter()
        buckets = collections.Counter()
        for src, tag in ((doc.modelspace(), "mspace"),):
            for e in src:
                et = e.dxftype()
                pts = []
                try:
                    ly = e.dxf.layer
                except Exception:
                    continue
                if et == "LINE":
                    pts = [tuple(e.dxf.start)[:2], tuple(e.dxf.end)[:2]]
                elif et == "LWPOLYLINE":
                    pts = [(float(p[0]), float(p[1])) for p in e.get_points()]
                else:
                    continue
                for a, b in zip(pts, pts[1:]):
                    import math
                    L = math.hypot(b[0] - a[0], b[1] - a[1])
                    seglen[(ly, L >= 4000)] += 1
                    if L >= 4000:
                        continue
                    for lo, hi in ((0, 500), (500, 1000), (1000, 2000), (2000, 4000)):
                        if lo <= L < hi:
                            buckets[(ly, f"{lo}-{hi}")] += 1
                            break
        grid_like = {k: v for k, v in seglen.items() if any(w in k[0].upper() for w in ("AXIS", "GRID", "DOTE")) or "轴" in k[0]}
        print(f"   假设2 轴网类图层段长(顶层): 达标(>=4000)={sum(v for k,v in grid_like.items() if k[1])} "
              f"不足={sum(v for k,v in grid_like.items() if not k[1])}")
        short = collections.Counter(
            {k: v for k, v in buckets.items() if any(w in k[0].upper() for w in ("AXIS", "GRID", "DOTE")) or "轴" in k[0]}
        )
        print(f"     短段分桶: {dict(short.most_common(8)) if short else '顶层无轴网类图层线段'}")
