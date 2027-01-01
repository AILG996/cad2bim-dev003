# -*- coding: utf-8 -*-
"""v29 vs cand_glass 逐题 total/cat/glass f1 对比。"""
import json

a = json.load(open('artifacts/png2svg_eval_v29.json', encoding='utf-8'))
b = json.load(open('artifacts/eval_glass29.json', encoding='utf-8'))
print('v29   total', a['mean_total'], 'cat', a['mean_cat_f1'])
print('glass total', b['mean_total'], 'cat', b['mean_cat_f1'])


def gf(r, c):
    v = r['classes'].get(c)
    return (v['ref'], v['cand'], v['f1']) if v else None


print('%-9s %-16s %-16s %s' % ('file', 'v29glass', 'newglass', 'wall 0.5+?'))
for ra, rb in zip(a['rows'], b['rows']):
    print('%-9s tot %.4f->%.4f (%+.4f) glass %s->%s wall %s->%s'
          % (ra['file'], ra['total'], rb['total'], rb['total'] - ra['total'],
             gf(ra, 'glass'), gf(rb, 'glass'),
             ra['classes'].get('wall', {}).get('f1'),
             rb['classes'].get('wall', {}).get('f1')))
