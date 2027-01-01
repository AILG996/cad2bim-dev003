# -*- coding: utf-8 -*-
"""R283 分类头小样先证:
1) 解析 FPCAD pairs 的图元(path/line/circle)+semantic-id
2) 特征=几何局部+邻域几何(不用邻域类别, 保证跨域推理两侧一致)
3) 35→26 类映射(R280 草案), 未映射丢弃
4) HistGradientBoosting 按文件切分训练/留出, 报 per-class P/R
"""
import os
import re
import math
import json
import random
import collections

import numpy as np
from scipy.spatial import cKDTree

ROOT = r"D:\天池赛2个\分支\cad2bim"
PAIRS = os.path.join(ROOT, "data", "fpcad_pairs")

# R280 映射(35→天池26类), 丢弃=天池无对应
MAP = {1: "single_leaf_door", 2: "double_leaf_door", 3: "single_leaf_door",
       4: "double_leaf_door", 5: "double_leaf_door", 6: "opening",
       7: "glass", 8: "glass", 9: "glass", 10: "opening",
       11: "sofa", 12: "bed", 13: "chair", 14: "table",
       19: "sink", 22: "bathtub", 23: "bathtub", 24: "other_plumbing_fixture",
       25: "squat_toilet", 26: "urinal", 27: "toilet", 28: "stairs",
       29: "elevator", 33: "wall", 34: "glass"}
# 丢弃: 15,16,17,18,20,21,30,31,32,35

NUM = re.compile(r"-?\d+\.?\d*(?:e-?\d+)?", re.I)
CMD = re.compile(r"([MmLlHhVvAaCcQqZz])([^MmLlHhVvAaCcQqZz]*)")


def parse_paths(svg):
    """返回 [(mid(x,y), length, ncmd, arc_r_mean, arc_frac, kind, sem)]"""
    out = []
    for mo in re.finditer(r"<(path|line|circle)\b([^>]*)/?>", svg):
        tag, attrs = mo.group(1), mo.group(2)
        sm = re.search(r'semantic-id="(\d+)"', attrs)
        if sm is None:
            continue
        sem = int(sm.group(1))
        if sem not in MAP:
            continue
        if tag == "path":
            dm = re.search(r'\bd="([^"]+)"', attrs)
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
                if c in ("M", "m"):
                    continue
                if c in ("L", "l") and len(v) >= 2:
                    L += math.hypot(v[0], v[1])
                elif c in ("A", "a") and len(v) >= 5:
                    r = (v[0] + v[1]) / 2.0
                    arc_rs.append(r)
                    L += r * math.pi / 2  # 近似 1/4 弧长, 粗但一致
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            mid = (sum(xs) / len(xs), sum(ys) / len(ys))
            arc_frac = (len(arc_rs) / max(1, sum(1 for c, _ in cmds if c.upper() in "MLA")))
            out.append((mid, L, len(cmds), np.mean(arc_rs) if arc_rs else 0.0,
                        arc_frac, "path", sem))
        elif tag == "line":
            x1 = float(re.search(r'x1="(-?[\d.]+)"', attrs).group(1))
            y1 = float(re.search(r'y1="(-?[\d.]+)"', attrs).group(1))
            x2 = float(re.search(r'x2="(-?[\d.]+)"', attrs).group(1))
            y2 = float(re.search(r'y2="(-?[\d.]+)"', attrs).group(1))
            out.append((((x1 + x2) / 2, (y1 + y2) / 2), math.hypot(x2 - x1, y2 - y1),
                        1, 0.0, 0.0, "line", sem))
        else:
            cx = float(re.search(r'cx="(-?[\d.]+)"', attrs).group(1))
            cy = float(re.search(r'cy="(-?[\d.]+)"', attrs).group(1))
            r = float(re.search(r'r="(-?[\d.]+)"', attrs).group(1))
            out.append(((cx, cy), 2 * math.pi * r, 1, r, 1.0, "circle", sem))
    return out


def feats(prims):
    """局部几何 + 邻域几何特征矩阵 + 标签."""
    X, y = [], []
    mids = np.array([p[0] for p in prims], dtype=float)
    if len(mids) < 3:
        return None, None
    tree = cKDTree(mids)
    lens = np.array([p[1] for p in prims])
    med = max(1.0, float(np.median(lens)))
    x0 = mids[:, 0].min(); y0 = mids[:, 1].min()
    xr = max(1e-6, mids[:, 0].max() - x0); yr = max(1e-6, mids[:, 1].max() - y0)
    for i, p in enumerate(prims):
        (mx, my), L, nc, ar, af, kind, sem = p
        d, idx = tree.query(mids[i], k=min(12, len(mids)))
        if np.isscalar(d):
            d = [d]
        d = np.asarray(d)
        nb_ang = []
        for j in idx[1:6]:
            v = mids[j] - mids[i]
            nb_ang.append(math.atan2(v[1], v[0]))
        ang_mean = math.atan2(np.mean(np.sin(nb_ang)) if nb_ang else 0,
                              np.mean(np.cos(nb_ang)) if nb_ang else 1)
        nb_len = float(np.mean(lens[idx[1:]])) if len(idx) > 1 else 0.0
        feat = [L / med, math.log1p(L), nc, ar / med, af,
                1.0 if kind == "circle" else 0.0, 1.0 if kind == "line" else 0.0,
                float(d[1] if len(d) > 1 else 10) / med, float(np.mean(d)) / med,
                float(len(d)) / 12.0, nb_len / med, ang_mean,
                (mx - x0) / xr, (my - y0) / yr]
        X.append(feat)
        y.append(MAP[sem])
    return np.array(X, dtype=np.float32), np.array(y)


files = sorted({f[:-4] for f in os.listdir(PAIRS) if f.endswith(".svg")})
random.seed(7)
random.shuffle(files)
hold = set(files[:40])
Xtr, ytr, Xte, yte = [], [], [], []
for stem in files:
    p = os.path.join(PAIRS, stem + ".svg")
    try:
        svg = open(p, encoding="utf-8").read()
    except Exception:
        continue
    prims = parse_paths(svg)
    X, y = feats(prims)
    if X is None:
        continue
    if stem in hold:
        Xte.append(X); yte.append(y)
    else:
        Xtr.append(X); ytr.append(y)

Xtr = np.vstack(Xtr); ytr = np.concatenate(ytr)
Xte = np.vstack(Xte); yte = np.concatenate(yte)
print("train prims:", len(Xtr), "held:", len(Xte), "classes:", len(set(ytr)))

import torch
import torch.nn as nn

classes = sorted(set(ytr.tolist()))
c2i = {c: i for i, c in enumerate(classes)}
yt_i = np.array([c2i[c] for c in ytr])
ye_i = np.array([c2i[c] for c in yte])

torch.manual_seed(0)
net = nn.Sequential(nn.Linear(Xtr.shape[1], 96), nn.ReLU(),
                    nn.Linear(96, 64), nn.ReLU(),
                    nn.Linear(64, len(classes)))
opt = torch.optim.Adam(net.parameters(), lr=2e-3)
lossf = nn.CrossEntropyLoss()
Xt = torch.tensor(Xtr); Yt = torch.tensor(yt_i)
Xe = torch.tensor(Xte)
n = len(Xt)
for ep in range(30):
    perm = torch.randperm(n)
    tot = 0.0
    for b in range(0, n, 1024):
        idx = perm[b:b + 1024]
        opt.zero_grad()
        loss = lossf(net(Xt[idx]), Yt[idx])
        loss.backward(); opt.step(); tot += float(loss) * len(idx)
    if ep % 10 == 9:
        with torch.no_grad():
            acc_ep = float((net(Xe).argmax(1) == torch.tensor(ye_i)).float().mean())
        print("epoch", ep + 1, "loss %.4f" % (tot / n), "held acc %.3f" % acc_ep, flush=True)

with torch.no_grad():
    pred_i = net(Xe).argmax(1).numpy()
pred = np.array([classes[i] for i in pred_i])
acc = float((pred == yte).mean())
print("in-domain accuracy: %.3f" % acc)
rep = collections.Counter()
for t_, p_ in zip(yte, pred):
    rep[(t_, p_)] += 1
for c in sorted(set(yte.tolist() + pred.tolist()), key=lambda s: -int((yte == s).sum()))[:14]:
    tot = int((yte == c).sum()); hit = rep[(c, c)]
    prec = hit / max(1, int((pred == c).sum()))
    rec = hit / max(1, tot)
    print("  %-22s n=%-6d P=%.2f R=%.2f" % (c, tot, prec, rec))
np.save(os.path.join(PAIRS, "clsXte.npy"), Xte)
with open(os.path.join(PAIRS, "clsyte.json"), "w") as f:
    json.dumps([str(x) for x in yte])
torch.save(net.state_dict(), os.path.join(PAIRS, "cls_head_v1.pt"))
json.dump(classes, open(os.path.join(PAIRS, "cls_head_v1_classes.json"), "w"))
print("MODEL SAVED")
