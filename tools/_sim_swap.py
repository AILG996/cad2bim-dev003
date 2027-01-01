# -*- coding: utf-8 -*-
"""离线模拟：held 视图强制 v/h 交换后能否通过基准轴方向检查（002 RF、004 F1/F2、010 全部、005 M1 除外）。
只评估，不写任何生产文件。输出 tools/_sim_swap.out.txt"""
import sys
sys.path.insert(0, 'src')
import ezdxf
from cad2bim.io.spec_parser import parse_instruction
from cad2bim.views.plan_splitter import detect_floor_plan_views
from cad2bim.geo.grid_aligner import _extract_axes_in_view

OUT = open('tools/_sim_swap.out.txt', 'w', encoding='utf-8')
def p(*a):
    OUT.write(" ".join(str(x) for x in a) + "\n"); OUT.flush()

for cid in ('002', '004', '010'):
    try:
        spec = parse_instruction(f'data/preliminary/{cid}/instruction.md')
        doc = ezdxf.readfile(f'data/preliminary/{cid}/input/architecture.dxf')
    except Exception as e:
        p(f"[{cid}] SKIP: {e}")
        continue
    oa, ob = spec['origin_axes']
    required = set(spec['origin_axes']) | set(spec['pos_x_axes']) | set(spec['pos_y_axes'])
    views = detect_floor_plan_views(doc)
    for v in views:
        va, ha = _extract_axes_in_view(doc, v['bbox_mm'])
        def orient(lbl, vd, hd):
            if lbl in vd: return 'v'
            if lbl in hd: return 'h'
            return '?'
        cur = {l: orient(l, va, ha) for l in sorted(required)}
        swp = {l: orient(l, ha, va) for l in sorted(required)}
        def verdict(d):
            if '?' in d.values(): return 'missing'
            dirs = set(d.values())
            oa_o, ob_o = d.get(next(iter([k for k in d if k])), None), None
            o = list(required)
            return ('parallel' if cur_pair(d) else 'ok') if '?' not in d.values() else 'missing'
        def cur_pair(d):
            return d.get(oa) is not None and d.get(oa) == d.get(ob)
        p(f"[{cid}] {v['view_id']:6s} v={list(va)[:8]} h={list(ha)[:8]}")
        p(f"      当前: {cur} -> {'平行/失败' if cur_pair(cur) else ('缺轴' if '?' in cur.values() else '可交点')}")
        p(f"      交换: {swp} -> {'平行/失败' if cur_pair(swp) else ('缺轴' if '?' in swp.values() else '★交换后可建原点对')}")
OUT.close()
print("SIM_SWAP_DONE")
