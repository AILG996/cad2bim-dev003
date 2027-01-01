# -*- coding: utf-8 -*-
"""R169 · prelim 里哪些题能吃到 R164 择优键修复? 判据只有一个:
   楼层标题是否被某个"非容器"的候选图框完整包住。

R168 普查(旧产物 artifacts/prelim_v3 的 views.json)显示 prelim 十题的视图来源:
  002 -> `0#split` x4, bbox 631x198m / 627x198m  <= 与 sample 005 的 RF 症状一模一样
  003 -> 图层 `0` x6                             <= 容器矩形被直接当图框
  004 -> `INSERT:A1#split` x4 + inferred x1
  008 -> `-ACO-PLTW#split` x4
  010 -> `GRID_CLUSTER_FALLBACK#split` x6
  005 -> `inferred#no-frame` x5                  <= 完全没有图框命中
  001/006/007/009 -> GRID_CLUSTER_FALLBACK(+inferred)
而 sample 五题来源全部干净(_TSZ_PLOT_MARK / PUB_TITLE / INSERT:A0+ / 图框), 无一题混容器。

择优键修复只对"**标题有自己的真图框, 但被容器切分子块顶掉**"的情形生效。
本脚本对指定 prelim 题逐个标题列出它命中的候选框(标注哪些是容器), 直接判定可否受益。
"""
import json
import os
import re
import sys

import ezdxf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from cad2bim.views.plan_splitter import _collect_candidate_frames, parse_floor_plan_title  # noqa: E402

pack = sys.argv[1] if len(sys.argv) > 1 else "preliminary"
cases = sys.argv[2:] or ["002", "003", "004", "005"]
FRAMEISH = re.compile(r"(图框|TITLE|BORDER|FRAME|外框|图签|PLOT|PLTW)", re.I)


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


for case in cases:
    dp = os.path.join(ROOT, "data", pack, case, "input", "architecture.dxf")
    if not os.path.exists(dp):
        print("%s 无 architecture.dxf" % case)
        continue
    doc = ezdxf.readfile(dp)
    msp = doc.modelspace()
    allf = list(_collect_candidate_frames(msp, 15000.0, 10000.0))
    # 标记容器(内含 >=2 个更小的候选框)
    def contains(o, i, tol=200.0):
        return (o[0] - tol <= i[0] and o[1] - tol <= i[1]
                and o[2] + tol >= i[2] and o[3] + tol >= i[3])
    cont = set()
    for i, f in enumerate(allf):
        n = sum(1 for j, g in enumerate(allf) if i != j and contains(f, g) and area(g) < 0.5 * area(f))
        if n >= 2:
            cont.add(i)

    titles = {}
    # R170 修正: 第一版这里直接取 ent.dxf.text / ent.text, 漏了 get_text_content 的
    # \M+ 转义解码与 MTEXT 段落码清理, 导致 prelim/004 报"标题 0 个"。
    # 复核发现该题 msp 里确有"一层平面图/二层平面图/屋顶平面图/坡顶平面图"等 38 条,
    # 经 parse_floor_plan_title 可正常识别为 F1/F2/F5/F6/RF ——
    # 也就是说 R169 里"prelim/004 无标题"是**本探针的 bug**, 不是图纸事实, 相关结论作废重测。
    from cad2bim.views.dxf_utils import get_text_content, get_text_anchor_xy
    for ent in msp.query("TEXT MTEXT"):
        try:
            txt = str(get_text_content(ent) or "").strip()
            tx, ty = get_text_anchor_xy(ent)
            t = parse_floor_plan_title(txt)
        except Exception:  # noqa: BLE001
            continue
        if t and t["view_id"] not in titles:
            titles[t["view_id"]] = (float(tx), float(ty))

    print("\n########## %s/%s  候选框 %d 个, 其中容器 %d 个, 标题 %d 个 ##########"
          % (pack, case, len(allf), len(cont), len(titles)))
    if not titles:
        print("   未识别到楼层标题")
        continue
    n_has_real = 0
    for vid, (x, y) in sorted(titles.items()):
        hits = [i for i, f in enumerate(allf)
                if f[0] <= x <= f[2] and f[1] <= y <= f[3]]
        real = [i for i in hits if i not in cont]
        if real:
            n_has_real += 1
        pick = min(real, key=lambda i: area(allf[i])) if real else None
        print("   %-5s 命中框 %d(容器 %d) -> %s%s"
              % (vid, len(hits), len([i for i in hits if i in cont]),
                 "有真图框 %s %.0fx%.0fm" % (str(allf[pick][4])[:12],
                                            (allf[pick][2]-allf[pick][0])/1000,
                                            (allf[pick][3]-allf[pick][1])/1000) if pick is not None
                 else "**无真图框, 只能靠容器切分或兜底**",
                 "  <= 可受益于择优键修复" if (pick is not None and len(hits) > len(real)) else ""))
    print("   小结: %d/%d 个视图有自己的真图框" % (n_has_real, len(titles)))
