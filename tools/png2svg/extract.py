"""PNG2SVG 向量化 v2：位图 -> 合法 SVG（line/path/circle/text）。

v2 相对 v1 的三个修正（依据 sample 参考件实测统计）：
  1. 线检测直接在二值墨迹上跑 HoughLinesP（不跑 Canny，避免笔画双线边），
     minLineLength 降到 12（参考线中位长仅 ~31px，40 会漏掉一半几何）。
  2. 圆只保留"同半径成簇"的（>=4 个且半径 std<1.5）：001 的 31 个轴号气泡
     半径全部 =17.8；Hough 的其余圆全是噪声，直接丢弃。
  3. 共线合并改为桶内合并（角度 1.5° x 偏移 2px 分桶），O(n log n)，
     并做包含去重（重合线只画一次）。

用法：
  .venv\\Scripts\\python tools\\png2svg\\extract.py <drawing.png> <out.svg>
  .venv\\Scripts\\python tools\\png2svg\\extract.py --all data/sample_png2svg artifacts/cand
"""

import argparse
import math
import os
import re
import sys

import cv2
import numpy as np

W_LINE = 1.5

_OCR = None


def get_ocr():
    """RapidOCR 单例（onnx，随包带中文模型，无 torch）。缺包时返回 None。"""
    global _OCR
    if _OCR is None:
        try:
            from rapidocr_onnxruntime import RapidOCR  # noqa: PLC0415
            _OCR = RapidOCR()
        except Exception:  # noqa: BLE001
            _OCR = False
    return _OCR or None


def detect_text(png, min_score=0.4, tile=1200, stride=1000):  # 0.25 A/B: 010 计数不变(105)，瓶颈在 det 模型，回退
    """分块 OCR -> [(x_left_baseline, y_baseline, height, text), ...]

    取证：RapidOCR 检测端默认把长边缩到 736px —— 4120px 的图缩 5.6 倍，
    小字（梁编号 KL21(4A)、轴号）全灭，只读到 19/49 条大数字。
    改为 tile=1200/stride=1000 分块（重叠 200px），坐标回映射 + 去重。
    锚点口径对齐参考件：text-anchor=start + dominant-baseline=baseline。
    """
    ocr = get_ocr()
    if ocr is None:
        return []
    img = cv2.imread(png, cv2.IMREAD_GRAYSCALE)
    H, W = img.shape
    out = []
    ys0 = 0
    while ys0 < H:
        xs0 = 0
        while xs0 < W:
            sub = img[ys0:min(ys0 + tile, H), xs0:min(xs0 + tile, W)]
            if sub.shape[0] < 20 or sub.shape[1] < 20:
                xs0 += stride
                continue
            result, _ = ocr(sub)
            for box, txt, score in (result or []):
                try:
                    if float(score) < min_score:
                        continue
                except (TypeError, ValueError):
                    continue
                bx = [p[0] + xs0 for p in box]
                by = [p[1] + ys0 for p in box]
                h = max(by) - min(by)
                # 丢弃贴边的框（被平铺切断的文字交给邻块完整捕获）
                if min(bx) <= xs0 + 2 or max(bx) >= min(xs0 + tile, W) - 2:
                    if xs0 + tile < W:
                        continue
                if min(by) <= ys0 + 2 or max(by) >= min(ys0 + tile, H) - 2:
                    if ys0 + tile < H:
                        continue
                # x = 框水平中心（输出 text-anchor=middle，对齐参考件主流锚点），
                # y = 基线（框底-降部）
                out.append(((min(bx) + max(bx)) / 2.0, max(by) - 0.15 * h, h, str(txt).strip()))
            if xs0 + tile >= W:
                break
            xs0 += stride
        if ys0 + tile >= H:
            break
        ys0 += stride
    # 去重：同文 + 中心距 <=20px
    ded = []
    for t in out:
        cx, cy = t[0] + len(t[3]) * t[2] * 0.3, t[1] - t[2] / 2
        dup = False
        for k, u in enumerate(ded):
            if u[3] != t[3]:
                continue
            ux, uy = u[0] + len(u[3]) * u[2] * 0.3, u[1] - u[2] / 2
            if abs(ux - cx) <= 20 and abs(uy - cy) <= 20:
                dup = True
                break
        if not dup:
            ded.append(t)
    return ded


def load_ink(path, thresh=160):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit("无法读取图像: %s" % path)
    ink = (img < thresh).astype(np.uint8) * 255
    return img, ink


def split_components(ink, text_density=0.10, kwin=41):
    """连通域分析：返回 (去字形后的线图像, 实心方块列表, 字形数)。

    字形判据：小（<=30px）、面积适中、非实心方块。**只抹掉落在"文字密集区"
    里的字形**（41px 窗内字形占比 >= text_density），孤立的短划（尺寸箭头、
    "+" 标记、引线端头）保留 —— 参考件 annotation 中位长仅 ~13px，全删会丢召回。
    实心方块判据：8~40px、长宽比 0.7~1.4、填充率 >=0.75 —— 结构图柱/基础。
    """
    m = (ink > 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    glyph = np.zeros_like(m)
    cols = []
    nglyph = 0
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        fill = a / max(1, w * h)
        if 8 <= w <= 40 and 8 <= h <= 40 and 0.7 <= w / max(1, h) <= 1.4 and fill >= 0.75:
            cols.append((float(x), float(y), float(w), float(h)))
            continue
        # 细长直条（尺寸线/刻度/引线）不是字形 —— 参考件 annotation 中位长仅 ~13px，
        # 之前把它们当字形删掉是 annotation 召回被腰斩的根因。
        elong = (w >= 4 * max(1, h)) or (h >= 4 * max(1, w))
        if w <= 30 and h <= 30 and 4 <= a <= 350 and not elong:
            glyph[lab == i] = 1
            nglyph += 1
    dens = cv2.boxFilter(glyph.astype(np.float32), -1, (kwin, kwin), normalize=True)
    in_text = dens >= text_density
    remove = (glyph > 0) & in_text
    line_img = np.where(remove, 0, ink)
    return line_img, cols, int(remove.sum()), int(glyph.sum())


def detect_lines(ink, min_len=12, max_gap=25, thresh=28):
    """max_gap=25 用于跨点划线（轴线 dash-dot）的间隙，把整条轴连成一根。"""
    lines = cv2.HoughLinesP(ink, 1, math.pi / 360, threshold=thresh,
                            minLineLength=min_len, maxLineGap=max_gap)
    out = []
    if lines is None:
        return out
    for l in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = (int(v) for v in l)
        if x1 == x2 and y1 == y2:
            continue
        out.append((float(x1), float(y1), float(x2), float(y2)))
    return out


def dominant_rotation(ink, max_deg=25.0, step=0.5, min_gain=0.35):
    """检测整图主旋转角（002 取证：图纸相对画布转了 ~10°，轴对齐假设全线失效）。

    HoughLinesP 采样线段，长度加权角度；扫 θ∈[-max_deg,max_deg]，
    统计"角度+θ 离 0/90 轴 <1.5°"的长度和；若最佳 θ 相对 θ=0 提升 >=min_gain 则返回。
    """
    lines = cv2.HoughLinesP(ink, 1, math.pi / 360, threshold=40,
                            minLineLength=60, maxLineGap=6)
    if lines is None:
        return 0.0
    acc = []
    for l in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = (float(v) for v in l)
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 60:
            continue
        a = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 90.0
        acc.append((a, L))
    if len(acc) < 20:
        return 0.0

    def axis_mass(th):
        s = 0.0
        for a, L in acc:
            d = (a + th) % 90.0
            d = min(d, 90.0 - d)
            if d < 1.5:
                s += L
        return s

    base = axis_mass(0.0)
    best, best_th = base, 0.0
    n = int(2 * max_deg / step)
    for k in range(n + 1):
        th = -max_deg + k * step
        m = axis_mass(th)
        if m > best:
            best, best_th = m, th
    if base > 0 and best >= base * (1.0 + min_gain):
        return best_th
    return 0.0


def _rot_pt(x, y, th, cx, cy, inverse=False):
    # OpenCV getRotationMatrix2D(α) 在 y 向下坐标系里 = [[cosα,sinα],[-sinα,cosα]]，
    # 与本函数的标准旋转矩阵符号相反：正向用 -th、逆变换用 +th 才互为逆。
    a = math.radians(th if inverse else -th)
    c, s = math.cos(a), math.sin(a)
    dx, dy = x - cx, y - cy
    return (cx + dx * c - dy * s, cy + dx * s + dy * c)


def detect_morph_lines(ink, min_len=10):  # 6 实测降分(IoU 0.695->0.647)：文字碎笔被当短线
    """形态学提取水平/垂直笔画 —— 对 CAD 栅格图远比 Hough 稳（参考件 83~86% 轴对齐）。

    水平：1×min_len 结构元腐蚀 → 得水平线掩膜 → 连通域端点；垂直同理。
    返回 [(x1,y1,x2,y2), ...] 与 (h_mask, v_mask) 供后续分类用。
    """
    m = (ink > 0).astype(np.uint8)
    kH = cv2.getStructuringElement(cv2.MORPH_RECT, (max(2, min_len), 1))
    kV = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(2, min_len)))
    hmask = cv2.dilate(cv2.erode(m, kH), kH)
    vmask = cv2.dilate(cv2.erode(m, kV), kV)
    segs = []
    for mask, horiz in ((hmask, True), (vmask, False)):
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            if a < 4:
                continue
            if horiz:
                if w < min_len:
                    continue
                yc = (y + h / 2.0)
                segs.append((float(x), yc, float(x + w), yc))
            else:
                if h < min_len:
                    continue
                xc = (x + w / 2.0)
                segs.append((xc, float(y), xc, float(y + h)))
    return segs, hmask, vmask


def detect_circles(ink):
    return _detect_circles(ink)


def _detect_circles(ink):
    """只保留同半径成簇的圆（轴号气泡/钢筋点），其余视为噪声。"""
    blur = cv2.GaussianBlur(ink, (3, 3), 0)
    raw = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1, minDist=25,
                           param1=100, param2=50, minRadius=3, maxRadius=30)
    if raw is None:
        return []
    cs = np.round(np.asarray(raw)[0]).astype(int)
    radii = cs[:, 2]
    order = np.argsort(radii)
    groups, cur = [], [order[0]]
    for k in order[1:]:
        if radii[k] - radii[cur[-1]] <= 1:
            cur.append(k)
        else:
            groups.append(cur)
            cur = [k]
    groups.append(cur)
    out = []
    for g in groups:
        if len(g) < 4:
            continue
        rr = radii[g]
        if float(np.std(rr)) > 1.5:
            continue
        r_med = float(np.median(rr))
        seen = set()
        for i in g:
            x, y = int(cs[i][0]), int(cs[i][1])
            key = (x // 6, y // 6)
            if key in seen:
                continue
            seen.add(key)
            out.append((float(x), float(y), r_med))
    return out


def detect_rectangles(line_img, min_side=8, max_side=95, min_count=10, lattice=True):
    """检测小闭合矩形（结构图柱）。返回 [(x,y,w,h), ...]；数量 < min_count 视为非结构图 → 空。

    取证：参考件 concrete_column = 4 条线围成的小矩形（009~37x32、010~10x10、006~18x60），
    出现在 8/10 题、2241 件，是 annotation/wall 之外最高价值类别。
    min_count 门：户型图(001-003)也有小矩形(家具)，但柱数量少；结构图柱成网格状大量出现。
    lattice 门（R5 取证新增）：001-004 户型图误报 52~119 个"柱"（家具），F1=0 拖垮宏平均。
    真柱阵的中心点必须呈格阵：x 向 >=3 个簇 且 y 向 >=3 个簇（15px 内算同簇）。
    """
    m = (line_img > 0).astype(np.uint8)
    # 闭运算把柱 4 条边的抗锯齿小缝连上
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    rects = []
    for c in cnts:
        x, y, w, h, a = *cv2.boundingRect(c), cv2.contourArea(c)
        if not (min_side <= w <= max_side and min_side <= h <= max_side):
            continue
        if w * h < min_side * min_side:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.03 * peri, True)
        fill = a / max(1, w * h)
        # 4 角近似矩形，或填充率高的实心块（hatched 柱）
        if (len(approx) == 4 and fill >= 0.55) or fill >= 0.85:
            rects.append((float(x), float(y), float(w), float(h)))
    if len(rects) < min_count:
        return []
    if lattice:
        cx = sorted((r[0] + r[2] / 2) for r in rects)
        cy = sorted((r[1] + r[3] / 2) for r in rects)

        def clusters(vals, tol=15.0):
            k = 1
            for i in range(1, len(vals)):
                if vals[i] - vals[i - 1] > tol:
                    k += 1
            return k

        if clusters(cx) < 3 or clusters(cy) < 3:
            return []
    return rects


def merge_segments(segs, ang_bin=1.5, off_bin=2.0, gap_tol=4.0, axis_gap_tol=8.0):
    # axis_gap_tol 试过 60（跨点划线整轴合并）实测降分（共线墙段被误并成巨线，cat 0.039->0.026），回落 8。
    """按 (角度桶, 偏移桶) 分组，组内沿方向排序合并重叠/近接段。"""
    buckets = {}
    for s in segs:
        x1, y1, x2, y2 = s
        a = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
        # 归一到 [0,180)，方向向量
        rad = math.radians(a)
        ux, uy = math.cos(rad), math.sin(rad)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        rho = mx * (-uy) + my * ux  # 中点到原点的有符号垂直距
        key = (int(round(a / ang_bin)), int(round(rho / off_bin)))
        buckets.setdefault(key, []).append((s, rho))
    out = []
    for key, entries in buckets.items():
        ss = [e[0] for e in entries]
        a = key[0] * ang_bin
        rad = math.radians(a)
        ux, uy = math.cos(rad), math.sin(rad)
        # 用组内长度加权平均 rho，减少量化误差
        wsum = sum(math.hypot(s[2] - s[0], s[3] - s[1]) for s in ss) or 1.0
        rho = sum(r * math.hypot(s[2] - s[0], s[3] - s[1]) for s, r in entries) / wsum
        # 轴对齐长线用大 gap（点划线 dash-dot 间隙可达数十 px），其余用小 gap
        near_axis = min(a % 90, 90 - (a % 90)) < 1.0
        gt = axis_gap_tol if near_axis else gap_tol
        # 投影到方向轴
        items = []
        for x1, y1, x2, y2 in ss:
            p1 = x1 * ux + y1 * uy
            p2 = x2 * ux + y2 * uy
            lo, hi = min(p1, p2), max(p1, p2)
            items.append([lo, hi])
        items.sort()
        merged = [items[0]]
        for lo, hi in items[1:]:
            if lo <= merged[-1][1] + gt:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        ox, oy = -uy * rho, ux * rho  # 桶中心线基点
        for lo, hi in merged:
            out.append((ox + lo * ux, oy + lo * uy, ox + hi * ux, oy + hi * uy))
    # 包含去重（跨桶也可能重合）：按长度降序，丢弃被更长段覆盖 >=95% 的
    def ln(s):
        return math.hypot(s[2] - s[0], s[3] - s[1])
    out.sort(key=ln, reverse=True)
    kept = []
    for s in out:
        if ln(s) < 6:  # A/B 12 无增益(002 0.2618->0.2619)，保 6
            continue
        drop = False
        x1, y1, x2, y2 = s
        for k in kept[:400]:  # 只和较长的前 400 比，控成本
            kx1, ky1, kx2, ky2 = k
            dx, dy = kx2 - kx1, ky2 - ky1
            L2 = dx * dx + dy * dy or 1.0
            t1 = ((x1 - kx1) * dx + (y1 - ky1) * dy) / L2
            t2 = ((x2 - kx1) * dx + (y2 - ky1) * dy) / L2
            lo, hi = min(t1, t2), max(t1, t2)
            lo, hi = max(lo, 0.0), min(hi, 1.0)
            if hi <= lo:
                continue
            # 垂直距离
            d = abs(dy * (x1 - kx1) - dx * (y1 - ky1)) / math.sqrt(L2)
            if d <= 3.0 and (hi - lo) * math.sqrt(L2) >= 0.95 * ln(s):
                drop = True
                break
        if not drop:
            kept.append(s)
    return kept


def classify(segs, circles, W, H):
    """v5b 分类：grid / annotation(<60px) / wall。

    实验记录：双线配对判墙 + 等距平行判楼梯（v6）实测**降分**（001 wall 0.445->0.380，
    stairs 全 0），已回退。分类增益必须走"识别构件图案"而不是"线的几何关系"。
    """
    diag = math.hypot(W, H)
    long_th = diag * 0.30

    def is_h(s):
        return abs(s[3] - s[1]) < 3 and math.hypot(s[2] - s[0], s[3] - s[1]) > long_th

    def is_v(s):
        return abs(s[2] - s[0]) < 3 and math.hypot(s[2] - s[0], s[3] - s[1]) > long_th

    def periodic(vals, min_n=4):
        vals = sorted(set(vals))
        if len(vals) < min_n:
            return set()
        gaps = np.diff(vals)
        gaps = gaps[gaps > 8]
        if len(gaps) < 3:
            return set()
        cv = float(np.std(gaps) / max(1e-9, np.mean(gaps)))
        if cv > 0.35:
            return set()
        return set(vals)

    hs = periodic([round((s[1] + s[3]) / 2) for s in segs if is_h(s)])
    vs = periodic([round((s[0] + s[2]) / 2) for s in segs if is_v(s)])
    # 存下来供 grid 裁剪用（正交方向的等间距轴集合）
    classify.h_levels = hs
    classify.v_levels = vs

    out = []
    for s in segs:
        L = math.hypot(s[2] - s[0], s[3] - s[1])
        if is_h(s) and round((s[1] + s[3]) / 2) in hs:
            out.append("grid")
        elif is_v(s) and round((s[0] + s[2]) / 2) in vs:
            out.append("grid")
        elif L < 60:
            out.append("annotation")
        else:
            out.append("wall")

    # 楼梯（v6 曾在坏采样评测器下测得 0，评测器修好后重试）：
    # >=5 条同向、等距(8~45px, CV<=0.35)、互相重叠>=60% 的 40~500px 线段
    def overlap_frac(a, b):
        if abs(a[1] - a[3]) <= abs(a[0] - a[2]):
            lo = max(min(a[0], a[2]), min(b[0], b[2]))
            hi = min(max(a[0], a[2]), max(b[0], b[2]))
            lb = max(1e-9, min(abs(a[2] - a[0]), abs(b[2] - b[0])))
        else:
            lo = max(min(a[1], a[3]), min(b[1], b[3]))
            hi = min(max(a[1], a[3]), max(b[1], b[3]))
            lb = max(1e-9, min(abs(a[3] - a[1]), abs(b[3] - b[1])))
        return max(0.0, hi - lo) / lb

    # 分组键 = 沿踏步方向的中心（横踏步堆叠方向是 y，则按 x 中心分桶），
    # 组内按堆叠坐标排序找等距连续段。
    by_dir = {}
    for i, s in enumerate(segs):
        if out[i] not in ("annotation", "wall"):
            continue
        L = math.hypot(s[2] - s[0], s[3] - s[1])
        if not (40 <= L <= 500):
            continue
        horiz = abs(s[3] - s[1]) <= abs(s[2] - s[0])  # 线段近水平
        along = (s[0] + s[2]) / 2 if horiz else (s[1] + s[3]) / 2  # 沿踏步方向中心
        stack = (s[1] + s[3]) / 2 if horiz else (s[0] + s[2]) / 2  # 堆叠方向坐标
        by_dir.setdefault((horiz, int(round(along / 25))), []).append((stack, i))
    for (_horiz, _b), items in by_dir.items():
        if len(items) < 5:
            continue
        items.sort()
        run = [items[0]]
        groups = []
        for k in range(1, len(items)):
            d = items[k][0] - items[k - 1][0]
            if 8 <= d <= 45 and overlap_frac(segs[items[k - 1][1]], segs[items[k][1]]) >= 0.6:
                run.append(items[k])
            else:
                if len(run) >= 5:
                    groups.append(run)
                run = [items[k]]
        if len(run) >= 5:
            groups.append(run)
        for g in groups:
            poss = [it[0] for it in g]
            gaps = np.diff(poss)
            if len(gaps) < 4 or float(np.std(gaps) / max(1e-9, np.mean(gaps))) > 0.35:
                continue
            for _p, i in g:
                out[i] = "stairs"
    # 圆：等半径成簇 = 轴号气泡 = grid
    cls_c = ["grid"] * len(circles)
    return out, cls_c


def detect_dash_lines(ink, min_span=0.45, min_runs=6, max_run=60):
    """直扫点划线轴：某行/列的墨迹呈"多段短 run + 均匀小间隙"且总跨度大 → 一条 grid 轴。

    背景：横/竖 grid 是 dash-dot 线，形态学按 min_len 提出来的是碎 dash，
    合并 gap 调大又会把共线墙段误并（v8 实测降分）。此检测器**只在 dash 图案上**
    成线，天然区分实线墙。返回 [(x1,y1,x2,y2), ...] 已按首末 run 截断。
    """
    m = ink > 0
    H, W = m.shape
    out = []
    # 水平
    rowsum = m.sum(axis=1)
    for y in range(1, H - 1):
        if rowsum[y] < W * min_span * 0.3:
            continue
        band = m[y - 1] | m[y] | m[y + 1]
        d = np.diff(band.astype(np.int8))
        starts = np.where(d == 1)[0] + 1
        ends = np.where(d == -1)[0] + 1
        if band[0]:
            starts = np.r_[0, starts]
        if band[-1]:
            ends = np.r_[ends, W - 1]
        if len(starts) < min_runs:
            continue
        runs = ends - starts
        if float(np.median(runs)) > max_run:
            continue
        span = ends[-1] - starts[0]
        if span < W * min_span:
            continue
        ink_frac = runs.sum() / max(1, span)
        if ink_frac < 0.25 or ink_frac > 0.85:
            continue
        out.append((float(starts[0]), float(y), float(ends[-1]), float(y)))
    # 垂直
    colsum = m.sum(axis=0)
    for x in range(1, W - 1):
        if colsum[x] < H * min_span * 0.3:
            continue
        band = m[:, x - 1] | m[:, x] | m[:, x + 1]
        d = np.diff(band.astype(np.int8))
        starts = np.where(d == 1)[0] + 1
        ends = np.where(d == -1)[0] + 1
        if band[0]:
            starts = np.r_[0, starts]
        if band[-1]:
            ends = np.r_[band.size - 1]
        if len(starts) < min_runs:
            continue
        runs = ends - starts
        if float(np.median(runs)) > max_run:
            continue
        span = ends[-1] - starts[0]
        if span < H * min_span:
            continue
        ink_frac = runs.sum() / max(1, span)
        if ink_frac < 0.25 or ink_frac > 0.85:
            continue
        out.append((float(x), float(starts[0]), float(x), float(ends[-1])))
    # 相邻行/列去重（线宽 2~3px 会命中多行）
    out.sort()
    ded = []
    for s in out:
        horiz = abs(s[3] - s[1]) < 2
        if ded:
            p = ded[-1]
            ph = abs(p[3] - p[1]) < 2
            if ph == horiz:
                if horiz and abs(s[1] - p[1]) <= 2 and abs(s[0] - p[0]) < 80:
                    continue
                if (not horiz) and abs(s[0] - p[0]) <= 2 and abs(s[1] - p[1]) < 80:
                    continue
        ded.append(s)
    return ded


def trim_grid_to_orthogonal(segs, cls, h_levels, v_levels, margin=150.0):
    """grid 线裁到"正交 grid 轴覆盖范围 ± margin"。

    取证(001)：参考 grid 竖线止于建筑主体(y 275~1518)，渲染轴线伸到气泡(y 96~1699)，
    候选自覆盖率 0.78<0.85 判 0。用**正交方向已确认的等间距轴集合**的范围来裁
    （001 横轴 y=484/765/1073/1354 → 裁到 334~1504，双向覆盖 0.94）。
    此前用 wall 包围盒/交点裁都被外围尺寸线污染，正交 grid 轴是干净锚。
    """
    if not h_levels or not v_levels:
        return segs
    hy = sorted(h_levels)
    vx = sorted(v_levels)
    out = []
    for s, c in zip(segs, cls):
        if c != "grid":
            out.append(s)
            continue
        x1, y1, x2, y2 = s
        if abs(x1 - x2) < 3:  # 竖线：按横轴 y 范围裁
            lo, hi = hy[0] - margin, hy[-1] + margin
            a, b = max(min(y1, y2), lo), max(max(y1, y2), hi)
            a, b = max(min(y1, y2), lo), min(max(y1, y2), hi)
            if b - a >= 100:
                out.append((x1, a, x2, b))
            else:
                out.append(s)
        elif abs(y1 - y2) < 3:  # 横线：按竖轴 x 范围裁
            lo, hi = vx[0] - margin, vx[-1] + margin
            a, b = max(min(x1, x2), lo), min(max(x1, x2), hi)
            if b - a >= 100:
                out.append((a, y1, b, y2))
            else:
                out.append(s)
        else:
            out.append(s)
    return out


def label_glass(segs, cls, min_gap=2.0, max_gap=13.0, min_len=25, max_len=200):
    return _label_glass(segs, cls, min_gap, max_gap, min_len, max_len)


def _propagate_grid(segs, cls, circles, tol=3.0, seed_minlen=60.0, prop_minlen=600.0):
    """气泡种子 + 共线传播：把与"贴轴号气泡的正交轴段"共线(固定轴坐标差<=tol)、
    长度>=prop_minlen 的 wall/annotation 长段改标 grid。

    取证(_grid_forensic/_grid_touch)：参考件 grid 是贯穿全图的整线，而点划线轴在
    形态学里被梁/板打断成碎段，只有首末段贴气泡。碎段因短被判 wall/annotation →
    grid 类 cand=0 拖垮该题分类。气泡是轴端点唯一正证据，作种子；长段门槛(>=600px)
    滤掉与轴共线的普通墙段(005 初版 60px 门槛把 wall 0.518 打成 0.459)。
    仅重标已有段(不新增几何)，返回改标条数。"""
    if not circles:
        return 0
    bubbles = []
    for c in circles:
        cx, cy, r = (c[0], c[1], c[2] if len(c) > 2 else 0.0)
        bubbles.append((cx, cy, r or 0.0))
    seeds = []  # ('v', x) or ('h', y)
    for i, s in enumerate(segs):
        if cls[i] not in ("wall", "annotation", "grid"):
            continue
        x1, y1, x2, y2 = s
        L = math.hypot(x2 - x1, y2 - y1)
        if L < seed_minlen:
            continue
        horiz = abs(y1 - y2) <= 2
        vert = abs(x1 - x2) <= 2
        if not (horiz or vert):
            continue
        for (cx, cy, r) in bubbles:
            dd = min(math.hypot(x1 - cx, y1 - cy), math.hypot(x2 - cx, y2 - cy))
            if dd <= max(r, 12.0) + 15:
                seeds.append(("v", (x1 + x2) / 2) if vert else ("h", (y1 + y2) / 2))
                break
    if not seeds:
        return 0
    n = 0
    for i, s in enumerate(segs):
        if cls[i] not in ("wall", "annotation"):
            continue
        x1, y1, x2, y2 = s
        L = math.hypot(x2 - x1, y2 - y1)
        horiz = abs(y1 - y2) <= 2
        vert = abs(x1 - x2) <= 2
        if not (horiz or vert) or L < prop_minlen:
            continue
        fixed = (x1 + x2) / 2 if vert else (y1 + y2) / 2
        for (o, sv) in seeds:
            if (o == "v") != vert:
                continue
            if abs(fixed - sv) <= tol:
                cls[i] = "grid"
                n += 1
                break
    return n


def propagate_grid(segs, cls, circles, tol=3.0, seed_minlen=60.0, prop_minlen=600.0):
    return _propagate_grid(segs, cls, circles, tol, seed_minlen, prop_minlen)


def _label_glass(segs, cls, min_gap=2.0, max_gap=13.0, min_len=25, max_len=200):
    """紧贴平行双线组(间距2~13px, 长25~200, 重叠>=0.7) -> glass。

    取证(001)：参考 glass 线长中位 59px，水平 glass y 层级间距 1~13px（窗线成对紧贴）。
    与 wall 的区分：墙双线间距 ~20-30px，玻璃 ~2-13px。仅重标 wall/annotation 现有线。
    """
    groups = {}
    for i, s in enumerate(segs):
        if cls[i] not in ("wall", "annotation"):
            continue
        L = math.hypot(s[2] - s[0], s[3] - s[1])
        if not (min_len <= L <= max_len):
            continue
        horiz = abs(s[3] - s[1]) <= abs(s[2] - s[0])
        pos = (s[1] + s[3]) / 2 if horiz else (s[0] + s[2]) / 2
        along = (s[0] + s[2]) / 2 if horiz else (s[1] + s[3]) / 2
        groups.setdefault((horiz, int(along // 40)), []).append((pos, i))
    n = 0
    for _k, items in groups.items():
        items.sort()
        used = set()
        for a in range(len(items)):
            if items[a][1] in used:
                continue
            for b in range(a + 1, len(items)):
                if items[b][1] in used:
                    continue
                d = abs(items[b][0] - items[a][0])
                if d > max_gap:
                    break
                if d < min_gap:
                    continue
                sa, sb = segs[items[a][1]], segs[items[b][1]]
                horiz = items[a][0] != items[b][0] and abs(sa[1] - sa[3]) <= abs(sa[0] - sa[2])
                if horiz:
                    lo = max(min(sa[0], sa[2]), min(sb[0], sb[2]))
                    hi = min(max(sa[0], sa[2]), max(sb[0], sb[2]))
                    lb = max(1e-9, min(abs(sa[2] - sa[0]), abs(sb[2] - sb[0])))
                else:
                    lo = max(min(sa[1], sa[3]), min(sb[1], sb[3]))
                    hi = min(max(sa[1], sa[3]), max(sb[1], sb[3]))
                    lb = max(1e-9, min(abs(sa[3] - sa[1]), abs(sb[3] - sb[1])))
                if (hi - lo) / lb >= 0.7:
                    cls[items[a][1]] = cls[items[b][1]] = "glass"
                    used.add(items[a][1])
                    used.add(items[b][1])
                    n += 2
    return n


def label_elevators(segs, cls, diag_segs, min_side=35, max_side=220):
    return _label_elevators(segs, cls, diag_segs, min_side, max_side)


BEAM_LABEL_RE = re.compile(r"^[A-Z]{1,5}L\s?\d+", re.I)  # 平法梁号：(前缀)+梁类型字母+L+编号（XZGL2/KL21/L3）


def beam_label_count(texts):
    """OCR 文本中平法编号条数（结构图信号，柱类启用门用）。"""
    n = 0
    for (x, y, h, s) in texts:
        if BEAM_LABEL_RE.match(re.sub(r"\s+", "", s)):
            n += 1
    return n


def label_beams(segs, cls, texts):
    """结构图梁 = 平行双线对 + 附近(或压在线上)的梁编号文字(KL21(4A) 等)。

    判据用"图内文字证据"，不是纯几何猜测：平法标注 KL/L/XL 只出现在结构图，
    户型图不会误触发。文字中心落在双线带内或端头 ±120px 内 → 该对重标 concrete_beam。
    """
    if not texts:
        return 0
    labels = []
    for (x, y, h, s) in texts:
        t = re.sub(r"\s+", "", s)
        if BEAM_LABEL_RE.match(t):
            labels.append((x, y))
    if not labels:
        return 0
    # 结构图门：整图梁号 >=10 条才启用（001 户型图偶发 "L1" 类文字不触发，
    # 否则会把墙对误标成 concrete_beam —— 参考件无该类别，宏平均直接受害）
    if len(labels) < 10:
        return 0
    hs = [i for i, s in enumerate(segs) if abs(s[3] - s[1]) < 2 and cls[i] in ("wall", "annotation")]
    vs = [i for i, s in enumerate(segs) if abs(s[2] - s[0]) < 2 and cls[i] in ("wall", "annotation")]
    n = 0
    for (lx, ly) in labels:
        best = None  # (dist, i, j)
        # 水平对
        cand_h = [i for i in hs
                  if segs[i][0] - 120 <= lx <= segs[i][2] + 120
                  and ly - 60 <= (segs[i][1] + segs[i][3]) / 2 <= ly + 60]
        for a in range(len(cand_h)):
            for b in range(a + 1, len(cand_h)):
                i, j = cand_h[a], cand_h[b]
                y1 = (segs[i][1] + segs[i][3]) / 2
                y2 = (segs[j][1] + segs[j][3]) / 2
                gap = abs(y1 - y2)
                if not (8 <= gap <= 45):
                    continue
                lo = max(min(segs[i][0], segs[i][2]), min(segs[j][0], segs[j][2]))
                hi = min(max(segs[i][0], segs[i][2]), max(segs[j][0], segs[j][2]))
                if hi - lo < 30:
                    continue
                if min(y1, y2) - 12 <= ly <= max(y1, y2) + 12:
                    d = 0.0
                    if best is None or d < best[0]:
                        best = (d, i, j)
        # 垂直对
        cand_v = [i for i in vs
                  if segs[i][1] - 120 <= ly <= segs[i][3] + 120
                  and lx - 60 <= (segs[i][0] + segs[i][2]) / 2 <= lx + 60]
        for a in range(len(cand_v)):
            for b in range(a + 1, len(cand_v)):
                i, j = cand_v[a], cand_v[b]
                x1 = (segs[i][0] + segs[i][2]) / 2
                x2 = (segs[j][0] + segs[j][2]) / 2
                gap = abs(x1 - x2)
                if not (8 <= gap <= 45):
                    continue
                lo = max(min(segs[i][1], segs[i][3]), min(segs[j][1], segs[j][3]))
                hi = min(max(segs[i][1], segs[i][3]), max(segs[j][1], segs[j][3]))
                if hi - lo < 30:
                    continue
                if min(x1, x2) - 12 <= lx <= max(x1, x2) + 12 and best is None:
                    best = (0.0, i, j)
        if best:
            cls[best[1]] = cls[best[2]] = "concrete_beam"
            n += 1
    return n


def _label_elevators(segs, cls, diag_segs, min_side=35, max_side=220):
    """电梯井 = 矩形框 + 内部两条对角线(X)。把框 4 边重标为 elevator。

    diag_segs: 斜线段（Hough 里角度离轴 >8° 的那批）。判据：斜线段中点落在框内
    且两端接近框角（±15px）。CAD 图例里带 X 的方框几乎只有电梯井，误报面小。
    """
    # 用轴对齐线围框：找 上/下/左/右 四边
    hs = [(min(s[0], s[2]), min(s[1], s[3]), max(s[0], s[2]), max(s[1], s[3]), i)
          for i, s in enumerate(segs) if abs(s[3] - s[1]) < 2]
    vs = [(min(s[0], s[2]), min(s[1], s[3]), max(s[0], s[2]), max(s[1], s[3]), i)
          for i, s in enumerate(segs) if abs(s[2] - s[0]) < 2]
    from scipy.spatial import cKDTree  # noqa: PLC0415
    if not diag_segs:
        return 0
    dmid = np.array([[(d[0] + d[2]) / 2, (d[1] + d[3]) / 2] for d in diag_segs])
    n = 0
    for x1, y1, x2, y2, i in hs:
        w, hgt = x2 - x1, 0.0
        # 找同 x 跨度、在其下方 35~220px 的另一水平线
        for X1, Y1, X2, Y2, j in hs:
            if j == i or Y1 - y2 < min_side or Y1 - y2 > max_side:
                continue
            if abs(X1 - x1) > 8 or abs(X2 - x2) > 8:
                continue
            hh = Y1 - y2
            # 左右竖边
            l = [k for (vx1, vy1, vx2, vy2, k) in vs
                 if abs(vx1 - x1) <= 6 and vy1 >= y1 - 6 and vy2 <= Y2 + 6 and vy2 - vy1 >= hh * 0.7]
            r = [k for (vx1, vy1, vx2, vy2, k) in vs
                 if abs(vx1 - x2) <= 6 and vy1 >= y1 - 6 and vy2 <= Y2 + 6 and vy2 - vy1 >= hh * 0.7]
            if not l or not r:
                continue
            # 对角线证据：>=2 条斜线**接近角到角**（007 教训：只查中点在框内会把
            # 楼梯扶手斜线/支撑斜线当电梯 X，61 个误报）。端点距角 <=20px 才算。
            def corner_span(d):
                cands = ((x1, y2), (x2, Y1))  # 左上/右下
                cands2 = ((x1, Y1), (x2, y2))  # 左下/右上
                p, q = (d[0], d[1]), (d[2], d[3])
                for c0, c1 in (cands, cands2):
                    if ((math.hypot(p[0]-c0[0], p[1]-c0[1]) <= 20 and
                         math.hypot(q[0]-c1[0], q[1]-c1[1]) <= 20) or
                        (math.hypot(q[0]-c0[0], q[1]-c0[1]) <= 20 and
                         math.hypot(p[0]-c1[0], p[1]-c1[1]) <= 20)):
                        return True
                return False
            inside = sum(1 for d in diag_segs
                         if x1 + 5 < (d[0] + d[2]) / 2 < x2 - 5
                         and y2 + 5 < (d[1] + d[3]) / 2 < Y1 - 5
                         and corner_span(d))
            if inside >= 2:
                for k in [i, j, l[0], r[0]]:
                    cls[k] = "elevator"
                n += 1
    return n


def trim_grid_to_core(segs, cls):
    # 未接入 run_one：wall 类被外围尺寸线污染（长横线），首末 40px 内总有 wall 点 → 实际不裁。留作 R&D 参考。
    """把 grid 线裁到"与主体墙有交"的范围。

    取证（001）：参考件 grid 竖线止于建筑主体 (y 275~1518)，而渲染轴线伸到
    轴号气泡 (y 96~1699) —— 不裁则候选自身覆盖率 0.78<0.85，grid F1 恒 0。
    第一版用 wall 包围盒百分位裁剪无效（外围尺寸线也是长 wall 线，包围盒=全幅），
    改为：沿线每 5px 采样，保留"距任一 wall 线 <=40px"的首末交点之间。
    """
    from scipy.spatial import cKDTree  # noqa: PLC0415

    wp = []
    for s, c in zip(segs, cls):
        if c != "wall":
            continue
        L = math.hypot(s[2] - s[0], s[3] - s[1])
        n = max(2, min(400, int(L / 10) + 1))
        t = np.linspace(0, 1, n)[:, None]
        a = np.array([s[0], s[1]])
        b = np.array([s[2], s[3]])
        wp.append(a + (b - a) * t)
    if not wp:
        return segs
    wt = cKDTree(np.vstack(wp))
    # 主体范围 = wall 线中心的 10~90 百分位（外围尺寸线在边缘，被分位数自然排除）
    wy = np.array([(s[1] + s[3]) / 2 for s, c in zip(segs, cls) if c == "wall"])
    wx = np.array([(s[0] + s[2]) / 2 for s, c in zip(segs, cls) if c == "wall"])
    if len(wy) < 20:
        return segs
    ylo, yhi = np.percentile(wy, [10, 90])
    xlo, xhi = np.percentile(wx, [10, 90])
    out = []
    for s, c in zip(segs, cls):
        if c != "grid":
            out.append(s)
            continue
        x1, y1, x2, y2 = s
        if abs(x1 - x2) < 3:  # 竖线：裁 y 到主体范围
            a, b = max(min(y1, y2), ylo), min(max(y1, y2), yhi)
            out.append((x1, a, x2, b) if b - a >= 100 else s)
        elif abs(y1 - y2) < 3:  # 横线：裁 x
            a, b = max(min(x1, x2), xlo), min(max(x1, x2), xhi)
            out.append((a, y1, b, y2) if b - a >= 100 else s)
        else:
            out.append(s)
    return out


def detect_door_arcs(gray, segs, rmin=22.0, rmax=55.0, span_min=45.0, span_max=150.0,
                     tol=2.0, erase_dilate=5, min_pts=10):
    """检出"四分之一圆弧"(门扇开启轨迹): 先抹掉直线成分, 再对剩余曲线点做域内圆拟合。

    为什么必须这个顺序(R210/R211/R212/R215 实测):
      * 门弧**不是独立连通域**——它一端接门扇直边、一端接墙线断口, 与整片墙网连成一个大域,
        整域拟圆残差巨大或退化成 r<15px 的杂件(001 实测: 83 个拟合良好域半径全部 <15px);
      * 全局 RANSAC 在 19 万墨点里赌三点共弧, 概率约 (50/192189)^3 ~ 1e-10, 原理上不可能命中;
      * HoughCircles 按整圆投票, 1/4 弧只有约 1/4 边缘支持度, 十题合计仅 3 件(R207 净负);
      * 把直线覆盖像素抹掉后, 001 的墨点 192189 -> **7664 个曲线点**, 每条弧自己成域,
        拟合出 **31 条合格弧 vs 参考件 32 个带弧门元素(召回 ~97%)**,
        半径 p50=29px(参考 31.4)、跨度 p50=69 度、残差 0.34~0.41。
    返回 [(cx, cy, r, a0, a1, sx, sy, ex, ey)], 与 label_doors / to_svg 的既有契约一致。
    """
    try:
        import cv2
        import numpy as np
    except Exception:  # noqa: BLE001
        return []
    img = gray
    if img is None:
        return []
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    # 白底黑线: 暗处才是墨; 少数黑底白线图自动反过来
    dark = int((img < 128).sum())
    ink = (img < 128 if dark <= img.size - dark else img >= 128).astype(np.uint8) * 255
    H, W = ink.shape
    if int((ink > 0).sum()) < 400:
        return []

    # 1) 抹掉直线成分(沿线密采点 + 膨胀), 只留曲线
    mask = np.zeros((H, W), np.uint8)
    for (x1, y1, x2, y2) in segs:
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 1.0:
            continue
        k = max(2, int(L))
        for t in range(k + 1):
            f = t / float(k)
            px = int(round(x1 + (x2 - x1) * f))
            py = int(round(y1 + (y2 - y1) * f))
            if 0 <= px < W and 0 <= py < H:
                mask[py, px] = 255
    if erase_dilate > 0:
        mask = cv2.dilate(mask, np.ones((erase_dilate, erase_dilate), np.uint8))
    curve = cv2.bitwise_and(ink, cv2.bitwise_not(mask))

    # 2) 曲线连通域 + 最小二乘圆拟合
    n, lab = cv2.connectedComponents((curve > 0).astype(np.uint8), connectivity=8)
    out = []
    for idx in range(1, n):
        ys, xs = np.where(lab == idx)
        if len(xs) < min_pts:
            continue
        x = xs.astype(np.float64)
        y = ys.astype(np.float64)
        A = np.column_stack([x, y, np.ones(len(x))])
        b = -(x * x + y * y)
        try:
            sol = np.linalg.lstsq(A, b, rcond=None)[0]
        except Exception:  # noqa: BLE001
            continue
        cx = -sol[0] / 2.0
        cy = -sol[1] / 2.0
        q = (cx * cx + cy * cy) - sol[2]
        if q <= 0:
            continue
        r = float(np.sqrt(q))
        if not (rmin <= r <= rmax):
            continue
        res = float(np.median(np.abs(np.hypot(x - cx, y - cy) - r)))
        if res > tol:
            continue
        a = np.sort(np.arctan2(y - cy, x - cx))
        gaps = np.diff(np.concatenate([a, [a[0] + 2.0 * math.pi]]))
        span = 2.0 * math.pi - float(gaps.max())
        sp = math.degrees(span)
        if not (span_min <= sp <= span_max):
            continue
        # 弧的起止角: 取与最大空隙相邻的两个方向
        gmax = int(np.argmax(gaps))
        a0 = float(a[(gmax + 1) % len(a)])
        a1 = float(a[gmax])
        if a1 < a0:
            a1 += 2.0 * math.pi
        sx = cx + r * math.cos(a0)
        sy = cy + r * math.sin(a0)
        ex = cx + r * math.cos(a1)
        ey = cy + r * math.sin(a1)
        if math.hypot(ex - sx, ey - sy) < 0.6 * r:
            continue
        out.append((cx, cy, r, a0, a1, sx, sy, ex, ey))
    out.sort(key=lambda z: -z[2])
    ded = []
    for a in out:
        if any(math.hypot(a[0] - b[0], a[1] - b[1]) < 8.0 for b in ded):
            continue
        ded.append(a)
    return ded


def filter_arcs_with_leaf(segs, arcs, dmax=8.0, lo=0.30, hi=2.2):
    """只保留"至少一端邻接一条长度在 [0.5r, 2.2r] 的直线段"的弧。

    R219 实测(`tools/_door_vs_corner.py`, 对每条检出弧找两端邻接直线段的最长长度):
      001 参考有门(64 件): 半径 22/29/36, 邻接边 A=32~43 / B=10~12 —— **两端都接直线, 长度 ~r**
      004 参考有门:        邻接边 17/11、10/81、12/103 —— 同样有约等于 r 的直边
      008 参考 ref=0(却检出 86 条): 半径 18/19/20, **A=0.0 B=0.0 —— 完全孤立的弧**
      007 参考 ref=0(检出 15 条): 半径 22/38/61, **A=0.0 B=0.0**
    即门弧一定连着"门扇直边"(长度约等于门宽, 也就是约等于弧半径),
    而家具圆角/装饰弧是孤立曲线段。这条判据从源头切断 R216 里 B 组(006/007/008)的误检,
    同时保留 A 组(001/004/005)的召回。
    """
    if not arcs:
        return []
    out = []
    for a in arcs:
        r = a[2]
        sx, sy, ex, ey = a[5], a[6], a[7], a[8]
        keep = False
        for (px, py) in ((sx, sy), (ex, ey)):
            for (x1, y1, x2, y2) in segs:
                d = min(math.hypot(x1 - px, y1 - py), math.hypot(x2 - px, y2 - py))
                if d > dmax:
                    continue
                L = math.hypot(x2 - x1, y2 - y1)
                if lo * r <= L <= hi * r:
                    keep = True
                    break
            if keep:
                break
        if keep:
            out.append(a)
    return out


def label_doors(arcs, segs, line_cls, pair_dist=220.0):
    """把弧分组为单开/双开门, 并把铰链侧的直边重标注为门类(不新增几何)。

    双开门判据: 两条弧的端点相距 <= pair_dist 且近似镜像(半径接近)。
    返回 (n_single, n_double)。
    """
    if not arcs:
        return 0, 0
    used = [False] * len(arcs)
    n_single = n_double = 0
    for i, a in enumerate(arcs):
        if used[i]:
            continue
        best, bd = None, 1e9
        for j in range(i + 1, len(arcs)):
            if used[j]:
                continue
            b = arcs[j]
            if abs(a[2] - b[2]) > max(6.0, 0.25 * a[2]):
                continue
            # 弧线元组 = (cx,cy,r,a0,a1,sx,sy,ex,ey)；端点对距离必须用各自的 y：
            #   a 起点(a5,a6) / a 终点(a7,a8)；b 起点(b5,b6) / b 终点(b7,b8)。
            #   旧版三处误用 a[6]/b[6] 当终点 y，把约 90° 门弧的终点 y 当成起点 y，
            #   配对距离算在错误坐标上 → 单/双开误分（001 single 29 vs ref 4）。
            d = min(math.hypot(a[5] - b[5], a[6] - b[6]),
                    math.hypot(a[5] - b[7], a[6] - b[8]),
                    math.hypot(a[7] - b[5], a[8] - b[6]),
                    math.hypot(a[7] - b[7], a[8] - b[8]))
            if d <= pair_dist and d < bd:
                best, bd = j, d
        used[i] = True
        if best is not None:
            used[best] = True
            n_double += 1
            cls = "double_leaf_door"
            anchors = [(a[5], a[6]), (a[7], a[8]), (arcs[best][5], arcs[best][6]),
                       (arcs[best][7], arcs[best][8])]
        else:
            n_single += 1
            cls = "single_leaf_door"
            anchors = [(a[5], a[6]), (a[7], a[8])]
        # 重标注最近的直边(门扇)为门类
        for (px, py) in anchors:
            kbest, kbd = None, 1e9
            for k, (x1, y1, x2, y2) in enumerate(segs):
                d = min(math.hypot(x1 - px, y1 - py), math.hypot(x2 - px, y2 - py))
                if d < kbd:
                    kbest, kbd = k, d
            if kbest is not None and kbd <= 12.0 and line_cls[kbest] in (
                    "wall", "annotation", "opening", "glass", "other", "concrete_column"):
                line_cls[kbest] = cls
    return n_single, n_double


def to_svg(W, H, lines, line_cls, circles, circle_cls, texts=(), arcs=()):
    parts = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' % (W, H, W, H),
    ]
    for (x1, y1, x2, y2), c in zip(lines, line_cls):
        parts.append('<line stroke="black" stroke-width="%g" fill="none" data-semantic-name="%s" '
                     'x1="%.2f" y1="%.2f" x2="%.2f" y2="%.2f" />' % (W_LINE, c, x1, y1, x2, y2))
    for a in (arcs or ()):
        cx, cy, r, a0, a1, sx, sy, ex, ey = a
        large = 1 if abs(a1 - a0) > math.pi else 0
        parts.append('<path stroke="black" stroke-width="%g" fill="none" '
                     'data-semantic-name="single_leaf_door" d="M %.2f %.2f A %.2f %.2f 0 %d 1 %.2f %.2f"/>'
                     % (1.5, sx, sy, r, r, large, ex, ey))
    for (cx, cy, r), c in zip(circles, circle_cls):
        parts.append('<circle stroke="black" stroke-width="%g" fill="none" data-semantic-name="%s" '
                     'cx="%.2f" cy="%.2f" r="%.2f" />' % (W_LINE, c, cx, cy, r))
    for (x, y, fs, s) in texts:
        esc = (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
        parts.append('<text x="%.2f" y="%.2f" font-size="%.2f" font-family="FangSong" '
                     'fill="rgb(0,0,0)" stroke="None" text-anchor="middle" '
                     'dominant-baseline="baseline">%s</text>' % (x, y, max(6.0, fs), esc))
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def run_one(png, out, thresh=160, ocr=True, allow_rotate=False):
    # R12：线段空间旋转（无插值）已实现且方向约定验证过；002 A/B：
    # 规范系 cat 0.043->0.052 但 Hough-only 提取召回远低于形态学，IoU 0.366->0.329，
    # 净 0.262->0.243/0.230 两轮均负 → 默认关。将来若做"形态学+旋转双通道并集"再开。
    img, ink = load_ink(png, thresh)
    H, W = ink.shape
    cx0, cy0 = W / 2.0, H / 2.0
    line_img, cols, nremoved, nglyph = split_components(ink)
    th = dominant_rotation(ink) if allow_rotate else 0.0
    if abs(th) < 2.0:
        th = 0.0
    if th == 0.0:
        mseg, hmask, vmask = detect_morph_lines(line_img)
        hseg = detect_lines(line_img)

        def _ang(s):
            return math.degrees(math.atan2(s[3] - s[1], s[2] - s[0])) % 180.0
        diag = [s for s in hseg if min(_ang(s), abs(_ang(s) - 90), abs(_ang(s) - 180)) > 8]
        segs = mseg + diag
    else:
        # 线段空间规范化的代价：Hough 在斜栅格线上会断成多段，靠 merge 重接；
        # 形态学轴对齐提取在斜图上无效，跳过。
        hseg = detect_lines(line_img, min_len=10, max_gap=12, thresh=16)
        can = []
        for s in hseg:
            x1, y1 = _rot_pt(s[0], s[1], th, cx0, cy0, inverse=True)
            x2, y2 = _rot_pt(s[2], s[3], th, cx0, cy0, inverse=True)
            can.append((x1, y1, x2, y2))

        def _angc(s):
            return math.degrees(math.atan2(s[3] - s[1], s[2] - s[0])) % 180.0
        diag = [s for s in can if min(_angc(s), abs(_angc(s) - 90), abs(_angc(s) - 180)) > 8]
        segs = can
    segs = merge_segments(segs)
    circles = detect_circles(line_img)
    line_cls, circle_cls = classify(segs, circles, W, H)
    segs = trim_grid_to_orthogonal(
        segs, line_cls, getattr(classify, "h_levels", set()), getattr(classify, "v_levels", set())
    )
    # segs = trim_grid_to_core(segs, line_cls)  # R16 A/B: 001 grid 仍 0 且 tot 0.430->0.413（气泡区引线墨迹被裁掉），停用
    # 点划线直扫（R&D 留档，实测停用）：grid 略起（010 0.28）但整行噪声把 IoU
    # 0.695->0.52、mean 0.412->0.341 —— 密集家具/文字行也会命中"多段短run"图案。
    # dash = detect_dash_lines(ink)
    dash = []
    keep = []
    for s, c in zip(segs, line_cls):
        if c == "grid":
            sh = abs(s[3] - s[1]) < 2
            for d in dash:
                dh = abs(d[3] - d[1]) < 2
                if dh == sh:
                    if sh and abs((s[1] + s[3]) / 2 - d[1]) <= 6:
                        break
                    if (not sh) and abs((s[0] + s[2]) / 2 - d[0]) <= 6:
                        break
            else:
                keep.append((s, c))
        else:
            keep.append((s, c))
    segs = [k[0] for k in keep] + dash
    line_cls = [k[1] for k in keep] + ["grid"] * len(dash)
    texts = detect_text(png) if ocr else []
    # 柱 = 小闭合矩形的 4 条边。**重标注已有线段**（不新增，避免重合线违反"只画一次"、
    # 也避免重复候选拉低 precision）。仅当检出的柱数 >= min_count 才启用（户型图不触发）。
    # lattice 门实测：杀真柱多于杀家具（005 0.213->0、008 0.457->0.171），关闭；
    # R8 再试"OCR 平法编号>=10 结构图门"：预测表显示 005/006/010 nlabels=0
    # （它们的梁号 OCR 读不出正则形态），会误杀 006 col F1 0.71 → 也关闭，保 rects>=10。
    # nlabels = beam_label_count(texts)
    # structural = (nlabels >= 10) if texts else True
    rects = detect_rectangles(line_img, lattice=False)
    # if not structural and len(rects) < 30:
    #     rects = []
    ncol = 0
    if rects and th == 0.0:
        segs_np = np.array([[ (s[0]+s[2])/2, (s[1]+s[3])/2 ] for s in segs])
        used = set()
        for (x, y, w, h) in rects:
            edges = [((x, y, x + w, y), "h"), ((x + w, y, x + w, y + h), "v"),
                     ((x + w, y + h, x, y + h), "h"), ((x, y + h, x, y), "v")]
            hits = []
            for (ex1, ey1, ex2, ey2), orient in edges:
                mx, my = (ex1 + ex2) / 2, (ey1 + ey2) / 2
                d = np.hypot(segs_np[:, 0] - mx, segs_np[:, 1] - my)
                j = int(np.argmin(d))
                if d[j] <= 3.0:
                    hits.append(j)
            # 实测：hit==4 原子版比 hit>=3 版 mean 低 0.002（丢真柱边更多），保留 >=3。
            if len(hits) >= 3:
                for j in set(hits):
                    line_cls[j] = "concrete_column"
                ncol += 1
    # glass 双线对实测：003 0.30 / 005 0.11 得分，但其余题把 wall/annotation 好线偷成
    # glass 错类，净收益 0.4115->0.4112（负）。停用，保留函数待更准判据。
    # nglass = label_glass(segs, line_cls)
    # R207: 门检测实测**净负**, 先默认关闭(函数保留, 与 label_glass 同样处置), 换方法后再开。
    #   输入修正有效: 第一版喂 line_img(二值掩膜) 十题 doors=0; 改为喂**原灰度图**后
    #   Hough 能出圆(001 探针: line_img 0 个 / 原灰度 param2=26 35 个), 十题合计 doors=3。
    #   但 A/B: mean_total 0.4889 -> 0.4888, cat_f1 0.0997 -> 0.0993 —— 检出量太小
    #   (参考件六题就有 single 504 + double 257 件), 重标注反而略伤。
    #   根因: HoughCircles 是按整圆投票, 1/4 圆弧只有 1/4 的边缘支持, 召回天然上不去。
    #   下一步改用**连通域 + 最小二乘圆拟合 + 角度跨度≈90 度**(弧本身是连续曲线, 不需要整圆假设)。
    _DOOR_ON = True   # R220: 加上"门扇直边"过滤与实测半径窗口后重开
    n_single = n_double = 0
    _arcs = []
    if _DOOR_ON:
        try:
            _arcs = filter_arcs_with_leaf(segs, detect_door_arcs(img, segs))
            n_single, n_double = label_doors(_arcs, segs, line_cls)
        except Exception:
            _arcs = []
    label_elevators(segs, line_cls, diag)
    if th == 0.0:
        # 柱矩形与梁文字都在画布系；旋转模式下 segs 还在规范系，跳过（002 本就 nlabels=0）
        label_beams(segs, line_cls, texts)
    if th != 0.0:
        # 规范系 → 画布系（方向约定见 _rot_sign.py 验证：inverse=False 回到原系）
        inv = []
        for s in segs:
            x1, y1 = _rot_pt(s[0], s[1], th, cx0, cy0, inverse=False)
            x2, y2 = _rot_pt(s[2], s[3], th, cx0, cy0, inverse=False)
            inv.append((x1, y1, x2, y2))
        segs = inv
    # R266: 气泡种子+共线传播补 grid（仅 th==0 时轴线在画布系正交才会触发，
    # th!=0 的旋转图轴线倾斜→不匹配，与后处理等价）。必须在坐标回画布之后。
    ngrid_prop = propagate_grid(segs, line_cls, circles)
    if ngrid_prop:
        _gp = os.environ.get("GRID_TRACE")
        if _gp:
            print("  grid_propagated=%d" % ngrid_prop)
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        _out_arcs = _arcs if (th == 0.0 and n_single + n_double) else []
        f.write(to_svg(W, H, segs, line_cls, circles, circle_cls, texts, _out_arcs))
    return W, H, len(segs), len(circles), ncol, nglyph, len(texts), n_single + n_double


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("png", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--all", help="题目根目录（含 001/input/drawing.png）")
    ap.add_argument("--cand", help="--all 的输出目录（写 <题号>.svg）")
    ap.add_argument("--thresh", type=int, default=160)
    ap.add_argument("--no-ocr", action="store_true", help="跳过文字 OCR（快速回归几何用）")
    args = ap.parse_args()

    if args.all:
        for q in sorted(os.listdir(args.all)):
            png = os.path.join(args.all, q, "input", "drawing.png")
            if not (os.path.isdir(os.path.join(args.all, q)) and os.path.isfile(png)):
                continue
            out = os.path.join(args.cand or "artifacts/cand", q + ".svg")
            W, H, nl, nc, ncol, nglyph, ntext, ndoor = run_one(png, out, args.thresh, ocr=not args.no_ocr)
            print("%s %dx%d lines=%d circles=%d cols=%d glyphs=%d text=%d doors=%d -> %s"
                  % (q, W, H, nl, nc, ncol, nglyph, ntext, ndoor, out))
        return
    if not args.png or not args.out:
        ap.print_help()
        sys.exit(2)
    W, H, nl, nc, ncol, nglyph, ntext, ndoor = run_one(args.png, args.out, args.thresh, ocr=not args.no_ocr)
    print("png %dx%d lines=%d circles=%d cols=%d glyphs=%d text=%d doors=%d -> %s"
          % (W, H, nl, nc, ncol, nglyph, ntext, ndoor, args.out))


if __name__ == "__main__":
    main()
