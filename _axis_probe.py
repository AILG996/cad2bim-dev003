"""轴号标签到底藏在哪：对 004/005/010 全库(块定义+代理对象)普查合法轴号写法。

目的：held.json 三题都报 alignment_gate_failed「缺少基准轴」，需要数据回答三件事：
  1) 缺失的那些标签(004:1/2/A/B, 005:D-1/D-A, 010:2/B)在 DXF 里是否存在、
     以何种实体、哪个图层、哪个块名出现；
  2) 这些块会不会被现有 block_contains_grid 判为「非轴网页」而根本不展开；
  3) 天正代理对象(ACAD_PROXY_ENTITY/OBJECT)里锁了多少轴网信息。
只读诊断，不改任何源码。
"""

import re
import sys
import collections

import ezdxf

sys.path.insert(0, "src")
from cad2bim.geo.grid_aligner import VALID_AXIS_LABEL_RE  # noqa: E402
from cad2bim.views.dxf_utils import is_grid_line_layer, is_grid_bubble_layer  # noqa: E402

WANTED = {
    "004": {"1", "2", "A", "B", "C", "D", "12"},
    "005": {"D-1", "D-2", "D-A", "D-B", "1", "2", "3"},
    "010": {"2", "B", "1", "A"},
}

CASES = sys.argv[1:] or ["004", "005", "010"]

for case in CASES:
    want = WANTED.get(case, set())
    print("=" * 72)
    print("CASE", case, "watching labels:", sorted(want))
    for kind in ("architecture", "structure"):
        path = f"data/preliminary/{case}/input/{kind}.dxf"
        try:
            doc = ezdxf.readfile(path)
        except Exception as e:  # noqa: BLE002
            print(" ", kind, "READ FAIL", type(e).__name__, str(e)[:70])
            continue

        layer_hits = collections.Counter()   # (label, layer, etype, where)
        proxy = collections.Counter()
        blocks_with_labels = collections.Counter()

        def scan(entities, where, blkname=""):
            for e in entities:
                try:
                    et = e.dxftype()
                except Exception:  # noqa: BLE001
                    continue
                if et in ("ACAD_PROXY_ENTITY", "ACAD_PROXY_OBJECT"):
                    proxy[where] += 1
                ly = ""
                try:
                    ly = e.dxf.layer
                except Exception:  # noqa: BLE001
                    pass
                texts = []
                if et in ("TEXT", "MTEXT"):
                    try:
                        raw = e.dxf.text if et == "TEXT" else e.text
                        texts = [re.sub(r"\{[^}]*\}", "", str(raw)).strip()]
                    except Exception:  # noqa: BLE001
                        pass
                elif et == "INSERT":
                    try:
                        for a in e.attribs:
                            texts.append(str(a.dxf.text or "").strip())
                    except Exception:  # noqa: BLE001
                        pass
                for t in texts:
                    if not t:
                        continue
                    if VALID_AXIS_LABEL_RE.match(t) or (t in want) or ("-" in t and t.split("-")[-1] in want):
                        layer_hits[(t, ly, et, where)] += 1
                        if blkname:
                            blocks_with_labels[blkname] += 1

        scan(doc.modelspace(), "mspace")
        for blk in doc.blocks:
            try:
                scan(blk, "block", blk.name)
            except Exception:  # noqa: BLE001
                pass

        print(f"-- {kind}: labels_found={sum(layer_hits.values())} proxy={dict(proxy)} "
              f"blocks_w_labels={len(blocks_with_labels)}")
        for (lbl, ly, et, where), n in layer_hits.most_common(14):
            flag = "MISSING?" if lbl in want else ""
            print(f"   {lbl:<8} layer={ly:<28} {et:<7} @{where:<7} n={n:<5} "
                  f"gridline={int(is_grid_line_layer(ly))} bubble={int(is_grid_bubble_layer(ly))} {flag}")
        print("   top label-blocks:", dict(blocks_with_labels.most_common(6)))
