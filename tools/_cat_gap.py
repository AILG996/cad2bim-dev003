# -*- coding: utf-8 -*-
import json
d = json.load(open(r'artifacts/eval_union_final.json', encoding='utf-8'))
print('mean', d.get('mean_score'))
cats = ['wall', 'slab', 'beam', 'column', 'door', 'window', 'stair', 'railing']
print('q     ' + ' '.join(f'{c[:6]:>11s}' for c in cats))
for r in d['rows']:
    cells = []
    for c in cats:
        v = r['categories'].get(c)
        cells.append(f"{v['f1']:.2f}/{v['recall']:.2f}" if v else '-')
    print(r['q'], ' '.join(f'{x:>11s}' for x in cells))
# 加权：各类 ref 点数占比 × (1-recall) = 该类还能贡献的最大召回增量
print('\n按 ref 点数的未覆盖量(recall缺口×ref):')
for r in d['rows']:
    tot = sum(v['ref'] for v in r['categories'].values())
    gaps = sorted(((v['ref'] * (1 - v['recall']), c) for c, v in r['categories'].items()), reverse=True)
    print(r['q'], ' | '.join(f'{c}:{g/tot*100:.0f}%' for g, c in gaps[:4]))
