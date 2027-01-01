# -*- coding: utf-8 -*-
"""对比 v10b(基线,含OCR) 与 eval_doorfix(门修复,无OCR) 的门类别 per-case f1。"""
import json

a = json.load(open('artifacts/png2svg_eval_v10b.json', encoding='utf-8'))
b = json.load(open('artifacts/eval_doorfix.json', encoding='utf-8'))
print('mean A(v10b,ocr) =', a['mean_total'], ' cat', a['mean_cat_f1'])
print('mean B(doorfix,no-ocr) =', b['mean_total'], ' cat', b['mean_cat_f1'])
print('  注: A/B 的 text 档不同, cat 里 door 外类也受 label_beams 影响; 单看门类)')


def gf(r, c):
    v = r['classes'].get(c)
    return (v['ref'], v['cand'], v['f1']) if v else None


for ra, rb in zip(a['rows'], b['rows']):
    print(ra['file'], 'S', gf(ra, 'single_leaf_door'), '->', gf(rb, 'single_leaf_door'),
          '| D', gf(ra, 'double_leaf_door'), '->', gf(rb, 'double_leaf_door'))
