# -*- coding: utf-8 -*-
"""R284 决定性跨域实验:
用 FPCAD 训好的 cls_head_v1 给天池 v30 SVG 的图元重新分类(wall/annotation->门类),
写 cand_cls, 跑 png2svg_eval 看 cat_f1 是否从 0 抬起。
判据=真实评测净效应(不是 in-domain)。
"""
import os
import re
import math
import json
import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = r"D:\天池赛2个\分支\cad2bim"
SRC = os.path.join(ROOT, "artifacts", "png2svg_sample_v30")
DST = os.path.join(ROOT, "artifacts", "cand_cls")
os.makedirs(DST, exist_ok=True)

NUM = re.compile(r"-?\d+\.?\d*(?:e-?\d+)?", re.I)
CMD = re.compile(r"([MmLlHhVvAaCcQqZz])([^MmLlHhVvAaCcQqZz]*)")
LINE_RE = re.compile(r"<line\b[^>]*?/>")
CIRC_RE = re.compile(r"<circle\b[^>]*?/>")
PATH_RE = re.compile(r"<path\b[^>]*?/>")
CLSM = re.compile(r'data-semantic-name="([^"]+)"')


def A(b, k):
    m = re.search(r'\b%s="(-?[\d.]+)"' % k, b)
    return float(m.group(1)) if m else None


def parse_prims(svg):
    """返回 [(mid, L, ncmd, arc_r, arc_frac, kind, span)] 与元素区间列表(用于改写)。"""
    prims, spans = [], []
    for mo in LINE_RE.finditer(svg):
        b = mo.group(0)
        x1, y1, x2, y2 = A(b, "x1"), A(b, "y1"), A(b, "x2"), A(b, "y2")
        if None in (x1, y1, x2, y2):
            continue
        prims.append((((x1 + x2) / 2, (y1 + y2) / 2), math.hypot(x2 - x1, y2 - y1),
                      1, 0.0, 0.0, "line", max(abs(x2 - x1), abs(y2 - y1))))
        spans.append(mo.span())
    for mo in CIRC_RE.finditer(svg):
        b = mo.group(0)
        cx, cy, r = A(b, "cx"), A(b, "cy"), A(b, "r")
        if None in (cx, cy, r):
            continue
        prims.append(((cx, cy), 2 * math.pi * r, 1, r, 1.0, "circle", 2 * r))
        spans.append(mo.span())
    for mo in PATH_RE.finditer(svg):
        b = mo.group(0)
        dm = re.search(r'\bd="([^"]+)"', b)
        if not dm:
            continue
        nums = [float(x) for x in NUM.findall(dm.group(1))]
        cmds = CMD.findall(dm.group(1))
        pts = [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]
        if len(pts) < 2:
            continue
        L = 0.0
        arc_rs = []
        for c, seg in cmds:
            v = [float(x) for x in NUM.findall(seg)]
            if c in ("L", "l") and len(v) >= 2:
                L += math.hypot(v[0], v[1])
            elif c in ("A", "a") and len(v) >= 5:
                arc_rs.append((v[0] + v[1]) / 2)
                L += ((v[0] + v[1]) / 2) * math.pi / 2
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        nml = max(1, sum(1 for c, _ in cmds if c.upper() in "MLA"))
        prims.append(((sum(xs) / len(xs), sum(ys) / len(ys)), max(L, 1.0), len(cmds),
                      np.mean(arc_rs) if arc_rs else 0.0, len(arc_rs) / nml, "path",
                      max(max(xs) - min(xs), max(ys) - min(ys))))
        spans.append(mo.span())
    return prims, spans


def feats(prims):
    mids = np.array([p[0] for p in prims], dtype=float)
    lens = np.array([p[1] for p in prims])
    med = max(1.0, float(np.median(lens)))
    mids_all = np.array([p[0] for p in prims], dtype=float)
    xmin, ymin = mids_all[:, 0].min(), mids_all[:, 1].min()
    xr = max(1e-6, mids_all[:, 0].max() - xmin)
    yr = max(1e-6, mids_all[:, 1].max() - ymin)
    tree = cKDTree(mids)
    X = []
    for i, p in enumerate(prims):
        (mx, my), L, nc, ar, af, kind, span = p
        d, idx = tree.query(mids[i], k=min(12, len(mids)))
        d = np.atleast_1d(d)
        nb_ang = []
        for j in np.asarray(idx).ravel()[1:6]:
            v = mids[j] - mids[i]
            nb_ang.append(math.atan2(v[1], v[0]))
        ang = math.atan2(np.mean(np.sin(nb_ang)) if nb_ang else 0,
                         np.mean(np.cos(nb_ang)) if nb_ang else 1)
        nb_len = float(np.mean(lens[np.asarray(idx).ravel()[1:]])) if len(d) > 1 else 0.0
        X.append([L / med, math.log1p(L), nc, ar / med, af,
                  1.0 if kind == "circle" else 0.0, 1.0 if kind == "line" else 0.0,
                  float(d[1]) / med if len(d) > 1 else 10.0, float(np.mean(d)) / med,
                  len(d) / 12.0, nb_len / med, ang,
                  (mx - xmin) / xr, (my - ymin) / yr])
    return np.array(X, dtype=np.float32)


# 加载模型
classes = json.load(open(os.path.join(ROOT, "data", "fpcad_pairs", "cls_head_v1_classes.json")))
net = torch.nn.Sequential(torch.nn.Linear(14, 96), torch.nn.ReLU(),
                          torch.nn.Linear(96, 64), torch.nn.ReLU(),
                          torch.nn.Linear(64, len(classes)))
net.load_state_dict(torch.load(os.path.join(ROOT, "data", "fpcad_pairs", "cls_head_v1.pt")))
net.eval()

RE_LABEL = {"single_leaf_door", "double_leaf_door", "sink", "bathtub", "toilet",
            "squat_toilet", "urinal", "sofa", "bed", "table", "chair", "glass",
            "elevator", "stairs"}
# 只从 wall/annotation 重标为门类(其它规则已覆盖类不动)
SRC_LABELS = {"wall", "annotation"}
CONF_MIN = 0.5

report = {}
for q in sorted(os.listdir(SRC)):
    if not q.endswith(".svg"):
        continue
    svg = open(os.path.join(SRC, q), encoding="utf-8").read()
    prims, spans = parse_prims(svg)
    if len(prims) < 3:
        open(os.path.join(DST, q), "w", encoding="utf-8").write(svg)
        continue
    X = feats(prims)
    with torch.no_grad():
        prob = torch.softmax(net(torch.tensor(X)), 1).numpy()
    pred_i = prob.argmax(1); conf = prob.max(1)
    out, last = [], 0
    changed = {}
    elems = list(re.finditer(r"<(line|circle|path)\b[^>]*?/>", svg))
    for k, mo in enumerate(elems):
        if k >= len(prims):
            break
        b = mo.group(0)
        cm = CLSM.search(b)
        cur = cm.group(1) if cm else ""
        newc = classes[int(pred_i[k])]
        if (cur in SRC_LABELS and newc in RE_LABEL and conf[k] >= CONF_MIN
                and prims[k][6] <= 260):  # span 限制: 只标短线元(符号尺寸)
            nb = (b[:cm.start()] + 'data-semantic-name="%s"' % newc + b[cm.end():])
            out.append(svg[last:mo.start()]); out.append(nb); last = mo.end()
            changed[newc] = changed.get(newc, 0) + 1
    out.append(svg[last:])
    open(os.path.join(DST, q), "w", encoding="utf-8").write("".join(out))
    report[q] = changed
    print(q, changed, flush=True)
json.dump(report, open(os.path.join(DST, "report.json"), "w"), ensure_ascii=False)
print("WROTE", DST)
