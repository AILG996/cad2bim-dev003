# -*- coding: utf-8 -*-
"""R239 · prelim/004 的决定性一问: 候选框里到底有没有一个同时含基准轴 1/2/A/B?

已知链条:
  R189: 004 生产 views.json 来源是 `INSERT:A1#split`×4 + inferred×1, frames 只有 2/5;
        held 里 alignment_gate_failed 18 项, 拒因是"缺少基准轴 ['1','2','A','B'];
        已识别竖轴=['C','D','12']" => 图框法给出的框里**根本没有基准轴**。
  R193: 兜底函数 _detect_views_by_grid_clusters 其实能返回全部 5 个视图(每框 104~261 条线),
        但因为图框法已经命中(best_by_view 非空), L875 的 `if not best_by_view` 不触发 => 兜底没被用。

所以要不要动分幅, 取决于一件事:
  (甲) 若**存在**某个候选框同时含基准轴 1/2/A/B => 是"择优选错了框", 修择优即可(小改、方向明确);
  (乙) 若**所有**候选框都缺基准轴 => 是输入侧证据问题, 改择优也救不了, 应该转去别处。
本脚本用生产同款 `_extract_axes_in_view` 对每个候选框跑一遍, 打印框内识别到的轴号集合,
并标出 spec 要求的 origin/pos 轴是否齐备。只读判定, 不改代码。
"""
import json
import os
import sys

import ezdxf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from cad2bim.views.plan_splitter import _collect_candidate_frames  # noqa: E402
from cad2bim.geo.grid_aligner import _extract_axes_in_view  # noqa: E402

case = sys.argv[1] if len(sys.argv) > 1 else "004"
pack = "preliminary"
doc = ezdxf.readfile(os.path.join(ROOT, "data", pack, case, "input", "architecture.dxf"))
msp = doc.modelspace()
spec = json.load(open(os.path.join(ROOT, "artifacts", "prelim_v6", case, "spec.json"), encoding="utf-8"))
need = list(spec.get("origin_axes") or []) + list(spec.get("pos_x_axes") or []) + list(spec.get("pos_y_axes") or [])
need = sorted(set(need))
print("case=%s  spec.origin=%s pos_x=%s pos_y=%s => 至少需要轴号 %s"
      % (case, spec.get("origin_axes"), spec.get("pos_x_axes"), spec.get("pos_y_axes"), need))

allf = list(_collect_candidate_frames(msp, 15000.0, 10000.0))
print("候选框 %d 个\n" % len(allf))

best = []
for f in sorted(allf, key=lambda z: -((z[2] - z[0]) * (z[3] - z[1]))):
    try:
        va, ha = _extract_axes_in_view(doc, [f[0], f[1], f[2], f[3]])
    except Exception as e:  # noqa: BLE001
        print("   框 %.0fx%.0f @(%0.0f,%0.0f) 提取失败 %s"
              % ((f[2] - f[0]) / 1000, (f[3] - f[1]) / 1000, f[0], f[1], str(e)[:40]))
        continue
    lab = sorted(set(va) | set(ha))
    have = [n for n in need if n in lab]
    miss = [n for n in need if n not in lab]
    score = len(have)
    best.append((score, len(lab), f, lab, miss))
    if len(best) <= 22:
        print("   框 %5.0fx%5.0fm @(%8.0f,%8.0f) layer=%-14r 轴号 %d 个: %-34s 齐备 %d/%d 缺 %s"
              % ((f[2] - f[0]) / 1000, (f[3] - f[1]) / 1000, f[0], f[1], str(f[4])[:14],
                 len(lab), "".join(lab)[:34], score, len(need), miss))

best.sort(key=lambda z: (-z[0], -z[1]))
print("\n** 判定 **")
if best and best[0][0] == len(need):
    s, n, f, lab, miss = best[0]
    print("  (甲) 存在齐备框: %.0fx%.0f m @(%0.0f,%0.0f) layer=%r 轴号=%s"
          % ((f[2] - f[0]) / 1000, (f[3] - f[1]) / 1000, f[0], f[1], str(f[4])[:16], "".join(lab)))
    print("      => 属'择优选错框', 修择优方向明确")
else:
    print("  (乙) 没有任何候选框含全部基准轴; 最好的一个齐备 %d/%d, 缺 %s"
          % (best[0][0] if best else 0, len(need), best[0][4] if best else need))
    print("      => 改择优救不了 004, 属输入侧证据不足")
