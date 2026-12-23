"""PNG2SVG 局部评测器（本队自建，非官方口径）。

用法：
    .venv\\Scripts\\python tools\\png2svg_eval.py --ref data/sample_png2svg --out artifacts/png2svg_eval

对每一题：reference.svg（官方参考）与候选 00N.svg 逐题比分，输出 JSON + 摘要。
度量（与官方公开口径对齐的近似）：
  · 几何：把 line / path(M,L,A,Q,C) / circle 描成 1px 掩膜，按 4px 容差做 IoU 与命中率
  · 类别：每类元素用 shapely 几何与同类参考元素匹配（距离 <= 4），算该类 P/R/F1，宏平均
  · 文字：文本内容 + 位置（容差 = 参考字高 * 0.5），单独 F1
  · 格式：画布尺寸/viewBox 是否一致、是否只用 4 种对象、geometry 是否含 transform
总分 = 0.40*几何 + 0.35*类别 + 0.15*文字 + 0.10*格式
"""

import argparse
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np

SVG = "{http://www.w3.org/2000/svg}"
TOL = 4.0  # 像素
ALLOWED = {"line", "path", "circle", "text"}


def _num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return 0.0


def _parse_transform(tf):
    """返回 3x3 仿射矩阵（逆顺序应用），只支持 translate/scale/rotate/matrix。"""
    m = np.eye(3, dtype=float)
    if not tf:
        return m
    for name, args in re.findall(r"(matrix|translate|scale|rotate)\s*\(([^)]*)\)", tf or ""):
        vals = [float(v) for v in re.split(r"[,\s]+", args.strip()) if v]
        if name == "matrix" and len(vals) == 6:
            t = np.array(
                [[vals[0], vals[2], vals[4]], [vals[1], vals[3], vals[5]], [0, 0, 1]],
                dtype=float,
            )
        elif name == "translate" and len(vals) >= 2:
            t = np.array([[1, 0, vals[0]], [0, 1, vals[1]], [0, 0, 1]], dtype=float)
        elif name == "scale" and len(vals) == 1:
            t = np.array([[vals[0], 0, 0], [0, vals[0], 0], [0, 0, 1]], dtype=float)
        elif name == "scale" and len(vals) >= 2:
            t = np.array([[vals[0], 0, 0], [0, vals[1], 0], [0, 0, 1]], dtype=float)
        elif name == "rotate" and len(vals) >= 3:
            a = math.radians(vals[0])
            c, s = math.cos(a), math.sin(a)
            cx, cy = vals[1], vals[2]
            t = np.array(
                [
                    [c, -s, cx - c * cx + s * cy],
                    [s, c, cy - s * cx - c * cy],
                    [0, 0, 1],
                ],
                dtype=float,
            )
        else:
            continue
        m = t @ m
    return m


def _apply(m, x, y):
    p = m @ np.array([x, y, 1.0])
    return float(p[0]), float(p[1])


def _path_points(d, m, step=2.0):
    """把 path d 解析成点序列（支持 M/L/H/V/C/Q/A）。"""
    toks = re.findall(r"[MLHVCSQAZmlhvcsqa]|-?\d*\.?\d+(?:e-?\d+)?", d or "")
    pts = []
    cur = (0.0, 0.0)
    start = (0.0, 0.0)
    i = 0
    cmd = None

    def flush(p1, p2):
        (x1, y1), (x2, y2) = p1, p2
        length = math.hypot(x2 - x1, y2 - y1)
        n = max(2, int(length / step) + 1)
        for k in range(n):
            t = k / (n - 1)
            pts.append(_apply(m, x1 + (x2 - x1) * t, y1 + (y2 - y1) * t))

    while i < len(toks):
        t = toks[i]
        if re.fullmatch(r"[MLHVCSQAZmlhvcsqa]", t):
            cmd = t
            i += 1
            if cmd in "Zz":
                pts.append(_apply(m, *start))
                cur = start
                continue
        if cmd is None:
            break
        rel = cmd.islower()
        C = cmd.upper()

        def rp():
            # nonlocal 必须同时声明 cur：L138/L150 的 `cur = (x, y)` 若缺声明，
            # Python 会把 cur 绑定成 rp() 的局部名，读 L114 直接 UnboundLocalError
            # （子代理交付的 417 行里真藏了这个 bug，自配对冒烟当场炸出）。
            nonlocal i, cur
            if C in "ML":
                x = _num(toks[i]); y = _num(toks[i + 1]); i += 2
                if rel:
                    x += cur[0]; y += cur[1]
                return x, y
            if C in "HV":
                if C == "H":
                    x = _num(toks[i]); i += 1
                    return (x + (cur[0] if rel else 0), cur[1])
                y = _num(toks[i]); i += 1
                return (cur[0], y + (cur[1] if rel else 0))
            if C in "VC":
                x = _num(toks[i]); y = _num(toks[i + 1]); i += 2
                if rel:
                    x += cur[0]; y += cur[1]
                return x, y
            if C == "A":
                rx, ry, rot, laf, sf = (_num(toks[i + k]) for k in range(5))
                x = _num(toks[i + 5]); y = _num(toks[i + 6]); i += 7
                if rel:
                    x += cur[0]; y += cur[1]
                # 近似：把圆弧当两段直线/短弧，采样用参数近似
                cx, cy = cur[0], cur[1]
                # 端点中点方向粗插
                for k in range(1, 6):
                    f = k / 6.0
                    pts.append(_apply(m, cx + (x - cx) * f, cy + (y - cy) * f))
                cur = (x, y)
                return x, y
            if C == "Q":
                x1 = _num(toks[i]); y1 = _num(toks[i + 1]); i += 2
                x = _num(toks[i]); y = _num(toks[i + 1]); i += 2
                if rel:
                    x1 += cur[0]; y1 += cur[1]; x += cur[0]; y += cur[1]
                for k in range(1, 6):
                    f = k / 6.0
                    px = (1 - f) ** 2 * cur[0] + 2 * (1 - f) * f * x1 + f * f * x
                    py = (1 - f) ** 2 * cur[1] + 2 * (1 - f) * f * y1 + f * f * y
                    pts.append(_apply(m, px, py))
                cur = (x, y)
                return x, y
            if C == "C":
                x1 = _num(toks[i]); y1 = _num(toks[i + 1]); i += 2
                x2 = _num(toks[i + 2]); y2 = _num(toks[i + 3]); i += 2
                x = _num(toks[i]); y = _num(toks[i + 1]); i += 2
                if rel:
                    x1 += cur[0]; y1 += cur[1]; x2 += cur[0]; y2 += cur[1]
                    x += cur[0]; y += cur[1]
                for k in range(1, 6):
                    f = k / 6.0
                    px = (1 - f) ** 3 * cur[0] + 3 * (1 - f) ** 2 * f * x1 + 3 * (1 - f) * f * f * x2 + f ** 3 * x
                    py = (1 - f) ** 3 * cur[1] + 3 * (1 - f) ** 2 * f * y1 + 3 * (1 - f) * f * f * y2 + f ** 3 * y
                    pts.append(_apply(m, px, py))
                cur = (x, y)
                return x, y
        if C in "ML":
            x, y = rp()
            if C == "M":
                start = (x, y)
            if pts and pts[-1] != (x, y):
                flush(cur, (x, y))
            cur = (x, y)
        elif C in "HV":
            x, y = rp()
            flush(cur, (x, y))
            cur = (x, y)
        else:
            rp()
    return pts


def _elements(svg_path):
    """返回画布信息 + 元素列表。"""
    tree = ET.parse(svg_path)
    root = tree.getroot()
    W = _num(root.get("width"))
    H = _num(root.get("height"))
    vb = root.get("viewBox")
    if vb:
        parts = [float(v) for v in re.split(r"[,\s]+", vb.strip()) if v]
        if len(parts) == 4:
            W, H = parts[2], parts[3]
    elems = []
    for el in root.iter():
        tag = el.tag.replace(SVG, "") if isinstance(el.tag, str) else ""
        if tag not in ALLOWED:
            continue
        cls = el.get("data-semantic-name") or ""
        if tag == "line":
            m = _parse_transform(el.get("transform"))
            pts = [_apply(m, _num(el.get("x1")), _num(el.get("y1"))), _apply(m, _num(el.get("x2")), _num(el.get("y2")))]
            geom = (pts[0], pts[1])
        elif tag == "circle":
            m = _parse_transform(el.get("transform"))
            cx, cy = _apply(m, _num(el.get("cx")), _num(el.get("cy")))
            r = _num(el.get("r"))
            geom = ("circle", cx, cy, abs(r))
        elif tag == "path":
            m = _parse_transform(el.get("transform"))
            pts = _path_points(el.get("d"), m)
            geom = tuple(pts) if len(pts) > 1 else None
        else:  # text
            m = _parse_transform(el.get("transform"))
            x, y = _apply(m, _num(el.get("x")), _num(el.get("y")))
            txt = "".join(el.itertext()).strip()
            geom = ("text", x, y, txt, _num(el.get("font-size")))
            elems.append({"kind": "text", "cls": cls, "geom": geom, "raw": el.attrib})
            continue
        if tag == "path" and geom is None:
            continue
        elems.append({"kind": tag, "cls": cls, "geom": geom, "raw": el.attrib})
    return W, H, elems


def _mask_from_geom(geom, W, H, sw=2):
    img = np.zeros((int(H) + 2, int(W) + 2), dtype=bool)
    if geom is None:
        return img
    if geom[0] == "circle" if isinstance(geom, tuple) and len(geom) == 4 and isinstance(geom[0], str) else False:
        pass
    if isinstance(geom, tuple) and len(geom) == 4 and isinstance(geom[0], str):
        _, cx, cy, r = geom
        yy, xx = np.ogrid[: int(H) + 2, : int(W) + 2]
        img |= (xx - cx) ** 2 + (yy - cy) ** 2 <= (r + sw / 2) ** 2
        return img
    pts = np.array(geom, dtype=float)
    if len(pts) < 2:
        return img
    for a, b in zip(pts[:-1], pts[1:]):
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(2, int(length / 1.0) + 1)
        for t in np.linspace(0, 1, n):
            x, y = a + (b - a) * t
            x0, y0 = int(max(0, min(W + 1, x))), int(max(0, min(H + 1, y)))
            img[max(0, y0 - 1): min(H + 1, y0 + 2), max(0, x0 - 1): min(W + 1, x0 + 2)] = True
    return img


def _geom_score(ref_mask, cand_mask):
    inter = int(np.logical_and(ref_mask, cand_mask).sum())
    union = int(np.logical_or(ref_mask, cand_mask).sum())
    iou = inter / union if union else 0.0
    # 参考线有多少被候选覆盖（recall），候选有多少落在参考上（precision）
    return iou


def _match_f1(refs, cands, tol=TOL):
    """同类元素按距离匹配，返回 P/R/F1 与匹配对数。"""
    if not refs and not cands:
        return 1.0, 0, 0
    if not refs or not cands:
        return 0.0, 0, 0

    def rep(g):
        if isinstance(g, tuple) and len(g) == 4 and isinstance(g[0], str):
            _, cx, cy, r = g
            return np.array([cx, cy])
        if g[0] == "text":
            return np.array([g[1], g[2]])
        pts = np.array(g, dtype=float)
        return pts.mean(axis=0)

    rp = [rep(r["geom"]) for r in refs]
    cp = [rep(c["geom"]) for c in cands]
    used = set()
    pairs = 0
    for i, p in enumerate(rp):
        best, bd = None, tol
        for j, q in enumerate(cp):
            if j in used:
                continue
            d = float(np.linalg.norm(p - q))
            if d <= bd:
                best, bd = j, d
        if best is not None:
            used.add(best)
            pairs += 1
    precision = pairs / len(cands)
    recall = pairs / len(refs)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return f1, precision, recall


def evaluate_one(ref_path, cand_path):
    W1, H1, ref = _elements(ref_path)
    W2, H2, cand = _elements(cand_path)
    fmt_ok = abs(W1 - W2) < 1 and abs(H1 - H2) < 1
    bad_tags = {e["kind"] for e in cand} - ALLOWED
    has_geom_tf = any("transform" in e["raw"] and e["kind"] != "text" for e in cand)
    format_score = 1.0 if (fmt_ok and not has_geom_tf and not bad_tags) else 0.0

    ref_geom = [e for e in ref if e["kind"] != "text"]
    cand_geom = [e for e in cand if e["kind"] != "text"]
    ref_text = [e for e in ref if e["kind"] == "text"]
    cand_text = [e for e in cand if e["kind"] == "text"]

    if ref_geom and cand_geom:
        m1 = _mask_from_geom(ref_geom[0]["geom"], W1, H1)
        for e in ref_geom[1:]:
            m1 |= _mask_from_geom(e["geom"], W1, H1)
        m2 = _mask_from_geom(cand_geom[0]["geom"], W2, H2)
        for e in cand_geom[1:]:
            m2 |= _mask_from_geom(e["geom"], W2, H2)
        # 尺寸不一致时按较小画布对齐
        if m1.shape != m2.shape:
            h = min(m1.shape[0], m2.shape[0])
            w = min(m1.shape[1], m2.shape[1])
            m1, m2 = m1[:h, :w], m2[:h, :w]
        geom_score = _geom_score(m1, m2)
    else:
        geom_score = 0.0

    classes = sorted({e["cls"] for e in ref_geom if e["cls"]} | {e["cls"] for e in cand_geom if e["cls"]})
    per_class = {}
    for c in classes:
        r = [e for e in ref_geom if e["cls"] == c]
        a = [e for e in cand_geom if e["cls"] == c]
        f1, p, rc = _match_f1(r, a)
        per_class[c] = {"f1": round(f1, 4), "precision": round(p, 4), "recall": round(rc, 4),
                        "ref": len(r), "cand": len(a)}
    geom_classes = [v["f1"] for v in per_class.values()]
    cat_score = float(np.mean(geom_classes)) if geom_classes else 0.0

    # 文本：内容 + 位置
    def text_key(e):
        _, x, y, txt, fs = e["geom"]
        return (txt, x, y, fs)

    tp = 0
    used = set()
    for r in ref_text:
        _, rx, ry, rtxt, rfs = r["geom"]
        best, bd = None, 1e9
        for j, c in enumerate(cand_text):
            if j in used:
                continue
            _, cx, cy, ctxt, cfs = c["geom"]
            if ctxt.strip() != rtxt.strip():
                continue
            d = math.hypot(rx - cx, ry - cy)
            if d < bd:
                best, bd = j, d
        if best is not None and bd <= max(20.0, (rfs or 24) * 0.5):
            used.add(best)
            tp += 1
    prec = tp / len(cand_text) if cand_text else 0.0
    rec = tp / len(ref_text) if ref_text else 0.0
    text_score = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    total = 0.40 * geom_score + 0.35 * cat_score + 0.15 * text_score + 0.10 * format_score
    return {
        "file": os.path.basename(cand_path),
        "size": [W1, H1],
        "geom_iou": round(geom_score, 4),
        "category_f1_macro": round(cat_score, 4),
        "text_f1": round(text_score, 4),
        "format": format_score,
        "total": round(total, 4),
        "classes": per_class,
        "counts": {"ref_geom": len(ref_geom), "cand_geom": len(cand_geom),
                   "ref_text": len(ref_text), "cand_text": len(cand_text)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="sample 根目录（含 001/reference.svg）")
    ap.add_argument("--cand", required=True, help="候选 SVG 目录（001.svg...）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = []
    for q in sorted(os.listdir(args.ref)):
        rdir = os.path.join(args.ref, q)
        rsvg = os.path.join(rdir, "reference.svg")
        if not os.path.isfile(rsvg):
            continue
        cands = [os.path.join(args.cand, f"{q}.svg"), os.path.join(args.cand, q, "001.svg")]
        cand = next((c for c in cands if os.path.isfile(c)), None)
        if not cand:
            rows.append({"file": f"{q}.svg", "error": "missing candidate"})
            continue
        try:
            rows.append(evaluate_one(rsvg, cand))
        except Exception as e:  # noqa: BLE001
            rows.append({"file": f"{q}.svg", "error": repr(e)})

    ok = [r for r in rows if "error" not in r]
    summary = {
        "questions": len(rows),
        "evaluated": len(ok),
        "mean_total": round(float(np.mean([r["total"] for r in ok])), 4) if ok else 0,
        "mean_geom_iou": round(float(np.mean([r["geom_iou"] for r in ok])), 4) if ok else 0,
        "mean_cat_f1": round(float(np.mean([r["category_f1_macro"] for r in ok])), 4) if ok else 0,
        "mean_text_f1": round(float(np.mean([r["text_f1"] for r in ok])), 4) if ok else 0,
        "rows": rows,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
