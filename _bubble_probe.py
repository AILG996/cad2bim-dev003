"""轴号圆与天正匿名块结构普查：决定「块展开判据」怎么改。

回答两件事：
  A) 轴号气泡圆在哪些图层、半径多少、是否排在同一条水平/垂直线上（轴号沿图框边缘等距）；
  B) 010 的 GGH4FG / HT5 这类天正匿名块里到底是什么（轴号块 or 填充线 or 家具）。
"""

import collections
import sys

import ezdxf

sys.argv = sys.argv[:1] + (sys.argv[1:] or ["004", "005", "010"])

for case in sys.argv[1:]:
    print("=" * 74, "CASE", case)
    for kind in ("architecture", "structure"):
        path = f"data/preliminary/{case}/input/{kind}.dxf"
        try:
            doc = ezdxf.readfile(path)
        except Exception as e:  # noqa: BLE001
            print(" read fail", kind, str(e)[:60])
            continue
        cir = collections.Counter()
        for e in doc.modelspace():
            if e.dxftype() == "CIRCLE":
                r = float(e.dxf.radius)
                cir[(e.dxf.layer, round(r, -1))] += 1
        print(f"-- {kind} CIRCLE by (layer, radius~10mm):")
        for (ly, r), n in cir.most_common(10):
            print(f"    layer={ly!r:<34} r={r:<8} n={n}")

        # 天正匿名块抽样：块内含文字且块名不像轴网关键词
        cand = []
        for blk in doc.blocks:
            nm = blk.name
            if nm.startswith("*"):
                continue
            kinds = collections.Counter(x.dxftype() for x in blk)
            if kinds.get("INSERT", 0) + kinds.get("TEXT", 0) + kinds.get("CIRCLE", 0) == 0:
                continue
            if len(list(blk)) > 400:
                continue
            cand.append((sum(kinds.values()), nm, dict(kinds.most_common(5))))
        cand.sort(reverse=True)
        print(f"-- {kind} sample non-axis blocks with inserts/text (top 6 of {len(cand)}):")
        for cnt, nm, kinds in cand[:6]:
            print(f"    {nm!r:<18} ents={cnt:<5} {kinds}")
