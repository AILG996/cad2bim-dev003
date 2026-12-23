# -*- coding: utf-8 -*-
"""
生成基于 Three.js 的 WP1-WP4 框架结构优化成果 3D 交互展示站点。

严格约束：
- 仅读取已有输出文件（parts_v01.json、eval_v01_report.json、anti_hallucination_report.json、batch_v01_summary.json）。
- 绝不读取 reference.ifc 或任何输入 DXF。
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT_DIR / "artifacts" / "threejs_showcase"
DATA_DIR = OUT_DIR / "data"

CASES = [
    ("001", "坡屋顶住宅", "Codex subroof 6 面坡屋顶求解（残差 74.91→0.074 mm）"),
    ("002", "多层办公", "Strict 梁 F1 +11.2 pp（45.9→57.1%），链传播恢复 137 跨"),
    ("003", "公共建筑", "梁回退降 61.1%（329→128），Strict 梁 F1 +19.5 pp（61.5→81.0%）"),
    ("004", "退台综合楼", "板 F1 +5.5 pp（82→10 块），结构标高回退 416→1，链传播 1003 跨"),
    ("005", "多层教学楼", "Strict 梁 F1 +14.3 pp（25.1→39.4%），标高回退 9→0"),
]

MODES = [
    ("fin_bal", "artifacts/frame_final_bal"),
    ("fin_str", "artifacts/frame_final_str"),
    ("p0_bal", "artifacts/antihallucination_p0"),
    ("p0_str", "artifacts/antihallucination_p0_strict"),
]

CAT_ORDER = ["wall", "slab", "column", "beam", "door", "window", "stair", "railing"]


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _clean_ring(ring: list, prec: int = 1) -> list[list[float]]:
    out: list[list[float]] = []
    for pt in ring or []:
        if not pt or len(pt) < 2:
            continue
        x = round(float(pt[0]), prec)
        y = round(float(pt[1]), prec)
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        if out and abs(x - out[-1][0]) < 0.5 and abs(y - out[-1][1]) < 0.5:
            continue
        out.append([x, y])
    if len(out) >= 2 and abs(out[0][0] - out[-1][0]) < 0.5 and abs(out[0][1] - out[-1][1]) < 0.5:
        out.pop()
    return out


def _tier_code(raw: str | None) -> str:
    s = str(raw or "").upper()
    if s.startswith("T1"):
        return "T1"
    if s.startswith("T2"):
        return "T2"
    if s.startswith("T3"):
        return "T3"
    return "T1"


def _highlight_tag(prov: dict, cat: str) -> str:
    if prov.get("codex_subroof"):
        return "subroof"
    ls = str(prov.get("label_source") or "")
    if ls == "chain_central_propagation":
        return "chain"
    if ls == "same_mark_lookup":
        return "samemark"
    sd = str(prov.get("source_detail") or "")
    if cat == "slab" and sd == "beam_col_polygonize_slab":
        return "poly_slab"
    return ""


def _build_case_mode_json(cid: str, mode: str, rel_root: str) -> dict | None:
    case_dir = ROOT_DIR / rel_root / cid
    parts_raw = _load_json(case_dir / "parts_v01.json")
    if not parts_raw:
        return None
    elements = parts_raw.get("elements") or []

    min_x = min_y = min_z = float("inf")
    max_x = max_y = max_z = float("-inf")
    counts: Counter[str] = Counter()
    storey_ranges: dict[str, dict] = {}
    extrusions: list[dict] = []
    meshes: list[dict] = []

    def _upd_xy(x: float, y: float) -> None:
        nonlocal min_x, min_y, max_x, max_y
        if x < min_x:
            min_x = x
        if x > max_x:
            max_x = x
        if y < min_y:
            min_y = y
        if y > max_y:
            max_y = y

    def _upd_z(zb: float, zt: float) -> None:
        nonlocal min_z, max_z
        if zb < min_z:
            min_z = zb
        if zt > max_z:
            max_z = zt

    for e in elements:
        cat = str(e.get("category") or "")
        if cat not in CAT_ORDER:
            continue
        gt = str(e.get("geometry_type") or "")
        sid = str(e.get("storey_id") or "")
        sname = str(e.get("storey_name") or sid)
        zb = float(e.get("z_bottom_mm") if e.get("z_bottom_mm") is not None else 0.0)
        zt = float(e.get("z_top_mm") if e.get("z_top_mm") is not None else zb)
        if not (math.isfinite(zb) and math.isfinite(zt)):
            continue
        prov = e.get("provenance") or {}
        handles = [str(h) for h in (prov.get("handles") or []) if h]
        tag = _highlight_tag(prov, cat)
        src = str(prov.get("source_detail") or prov.get("source_type") or "")
        lbl = str(prov.get("label") or prov.get("code") or prov.get("label_source") or "")
        tier = _tier_code(e.get("evidence_tier") or prov.get("evidence_tier"))

        if gt == "vertical_extrusion":
            if zt <= zb + 1.0:
                continue
            prof = _clean_ring(e.get("profile_mm") or [], prec=0)
            if len(prof) < 3:
                continue
            for px, py in prof:
                _upd_xy(px, py)
            _upd_z(zb, zt)
            item: dict = {
                "id": str(e.get("element_id") or ""),
                "c": cat,
                "s": sid,
                "zb": round(zb, 1),
                "zt": round(zt, 1),
                "p": prof,
                "t": tier,
                "tag": tag,
                "src": src,
                "lbl": lbl,
                "hc": len(handles),
                "hs": handles[:3],
            }
            raw_holes = e.get("holes_mm") or []
            clean_holes = []
            for hr in raw_holes:
                ch = _clean_ring(hr, prec=0)
                if len(ch) >= 3:
                    clean_holes.append(ch)
            if clean_holes:
                item["h"] = clean_holes
            extrusions.append(item)
        elif gt == "triangulated_mesh":
            verts = e.get("vertices_mm") or []
            faces = e.get("faces") or []
            if len(verts) < 3 or len(faces) < 1:
                continue
            v_flat: list[float] = []
            lz0 = float("inf")
            lz1 = float("-inf")
            for v in verts:
                if len(v) < 3:
                    continue
                vx, vy, vz = round(float(v[0]), 1), round(float(v[1]), 1), round(float(v[2]), 1)
                v_flat.extend((vx, vy, vz))
                _upd_xy(vx, vy)
                if vz < lz0:
                    lz0 = vz
                if vz > lz1:
                    lz1 = vz
            if not math.isfinite(lz0):
                continue
            _upd_z(lz0, lz1)
            f_flat: list[int] = []
            n_v = len(v_flat) // 3
            for tri in faces:
                if len(tri) == 3:
                    i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
                    if 0 <= i0 < n_v and 0 <= i1 < n_v and 0 <= i2 < n_v:
                        f_flat.extend((i0, i1, i2))
            if not f_flat:
                continue
            meshes.append({
                "id": str(e.get("element_id") or ""),
                "c": cat,
                "s": sid,
                "zb": round(lz0, 1),
                "zt": round(lz1, 1),
                "v": v_flat,
                "f": f_flat,
                "t": tier,
                "tag": tag,
                "src": src,
                "lbl": lbl,
                "hc": len(handles),
                "hs": handles[:3],
            })
        else:
            continue

        counts[cat] += 1
        sr = storey_ranges.setdefault(sid, {"id": sid, "name": sname, "z_min": zb, "z_max": zt})
        sr["z_min"] = min(sr["z_min"], zb)
        sr["z_max"] = max(sr["z_max"], zt)

    if not math.isfinite(min_x):
        min_x = min_y = min_z = 0.0
        max_x = max_y = max_z = 1000.0

    storeys = sorted(storey_ranges.values(), key=lambda x: (x["z_min"], x["id"]))
    for s in storeys:
        s["z_min"] = round(s["z_min"], 1)
        s["z_max"] = round(s["z_max"], 1)

    return {
        "case_id": cid,
        "mode": mode,
        "bbox_mm": [round(min_x, 1), round(min_y, 1), round(min_z, 1), round(max_x, 1), round(max_y, 1), round(max_z, 1)],
        "storeys": storeys,
        "counts": {k: int(counts.get(k, 0)) for k in CAT_ORDER},
        "extrusions": extrusions,
        "meshes": meshes,
    }


def _extract_kpis(cid: str, rel_root: str) -> dict:
    case_dir = ROOT_DIR / rel_root / cid
    ev = _load_json(case_dir / "eval_v01_report.json") or {}
    ah = _load_json(case_dir / "anti_hallucination_report.json") or {}
    cats_out: dict[str, dict] = {}
    for k in CAT_ORDER:
        c = (ev.get("categories") or {}).get(k) or {}
        cats_out[k] = {
            "f1": round(float(c.get("f1") or 0.0) * 100.0, 1),
            "p": round(float(c.get("precision") or 0.0) * 100.0, 1),
            "r": round(float(c.get("recall") or 0.0) * 100.0, 1),
        }
    fb = ah.get("fallback_counts") or {}
    fsa = ah.get("frame_structure_audit") or {}
    return {
        "total": round(float(ev.get("approx_total_score_100") or 0.0), 2),
        "cats": cats_out,
        "missing_handle": int(ah.get("missing_handle_count") or 0),
        "p08_rejected": int(ah.get("p08_rejected_count") or 0),
        "beam_fallback": int(fb.get("beam_height_fallback") or 0),
        "beam_chain": int(fb.get("beam_height_chain_propagation") or 0),
        "beam_samemark": int(fb.get("beam_height_same_mark_lookup") or 0),
        "level_fallback": int(fb.get("level_fallback:struct_from_arch") or 0),
        "col_gap": fsa.get("column_vertical_gap_count"),
        "beam_slab_overlap": fsa.get("beam_slab_deep_overlap_count"),
        "all_struct_handles": fsa.get("all_struct_handles_present"),
    }


HTML_CONTENT = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>CAD2BIM · WP1–WP4 框架结构优化 3D 展示 (Three.js)</title>
  <style>
    :root {
      --bg-a: #f1f5f9;
      --bg-b: #e2e8f0;
      --panel: rgba(255, 255, 255, 0.92);
      --border: #cbd5e1;
      --ink: #0f172a;
      --muted: #475569;
      --accent: #0f766e;
      --accent-soft: #ccfbf1;
      --accent-2: #0284c7;
      --good: #059669;
      --warn: #d97706;
      --bad: #dc2626;
      --shadow: 0 10px 28px rgba(15, 23, 42, 0.10);
    }
    * { box-sizing: border-box; }
    html, body {
      margin: 0; height: 100%; overflow: hidden;
      font-family: "Microsoft YaHei", "PingFang SC", system-ui, -apple-system, sans-serif;
      color: var(--ink);
      background: linear-gradient(160deg, var(--bg-a), var(--bg-b));
    }
    #viewport { position: fixed; inset: 0; width: 100%; height: 100%; display: block; cursor: grab; }
    #viewport:active { cursor: grabbing; }

    /* Top Bar */
    .topbar {
      position: fixed; top: 10px; left: 12px; right: 12px; z-index: 20;
      display: flex; align-items: center; justify-content: space-between; gap: 6px;
      background: var(--panel); backdrop-filter: blur(10px);
      border: 1px solid var(--border); border-radius: 12px;
      padding: 6px 10px; box-shadow: var(--shadow);
      flex-wrap: wrap;
    }
    .brand { display: flex; align-items: center; gap: 8px; }
    .brand-dot {
      width: 9px; height: 9px; border-radius: 50%; background: var(--accent);
      box-shadow: 0 0 0 3px var(--accent-soft);
    }
    .brand h1 { margin: 0; font-size: 13.5px; font-weight: 700; letter-spacing: 0.2px; }
    .brand small { display: block; font-size: 10px; color: var(--muted); }
    .group { display: flex; align-items: center; gap: 4px; flex-wrap: wrap; }
    .sep { width: 1px; height: 20px; background: var(--border); margin: 0 2px; }

    button {
      border: 1px solid #cbd5e1; background: #fff; color: var(--ink);
      border-radius: 7px; padding: 4px 8px; font-size: 11.5px; font-family: inherit;
      cursor: pointer; transition: all 0.14s ease; white-space: nowrap;
    }
    button:hover { border-color: var(--accent); color: var(--accent); }
    button.active {
      background: var(--accent); color: #fff; border-color: var(--accent); font-weight: 600;
    }
    button.active.alt { background: var(--accent-2); border-color: var(--accent-2); }
    button.active.base { background: #475569; border-color: #475569; }
    .case-btn small { opacity: 0.78; font-weight: 400; margin-left: 2px; }

    /* Side Panels */
    .panel {
      position: fixed; top: var(--panel-top, 70px); bottom: 14px; z-index: 15;
      background: var(--panel); backdrop-filter: blur(10px);
      border: 1px solid var(--border); border-radius: 12px;
      box-shadow: var(--shadow); padding: 12px; overflow-y: auto;
    }
    #left-panel { left: 12px; width: 256px; }
    #right-panel { right: 12px; width: 292px; }
    .panel h2 {
      margin: 12px 0 6px; font-size: 11.5px; text-transform: uppercase;
      letter-spacing: 0.5px; color: var(--muted); font-weight: 700;
      display: flex; justify-content: space-between; align-items: center;
    }
    .panel h2:first-child { margin-top: 0; }
    .presets { display: grid; grid-template-columns: 1fr; gap: 5px; }
    .presets button { text-align: left; padding: 6px 9px; }
    .views { display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; }
    .views button { padding: 4px 6px; text-align: center; }
    .layers { display: grid; gap: 3px; }
    .layer-row {
      display: flex; align-items: center; gap: 7px; font-size: 12.5px;
      padding: 3px 5px; border-radius: 6px; cursor: pointer;
    }
    .layer-row:hover { background: rgba(15, 118, 110, 0.06); }
    .layer-row input { accent-color: var(--accent); margin: 0; }
    .sw { width: 12px; height: 12px; border-radius: 3px; border: 1px solid rgba(0,0,0,0.12); flex-shrink: 0; }
    .cnt { margin-left: auto; font: 11px Consolas, monospace; color: var(--muted); }
    input[type=range] { width: 100%; accent-color: var(--accent); cursor: pointer; }
    .highlight-legend {
      margin-top: 6px; padding: 7px 8px; border-radius: 8px;
      background: #f8fafc; border: 1px solid #e2e8f0;
      font-size: 11.5px; display: grid; gap: 4px;
    }
    .hl-item { display: flex; align-items: center; gap: 6px; }

    /* KPI Cards */
    .case-banner {
      background: #f0fdfa; border: 1px solid #99f6e4; border-radius: 8px;
      padding: 8px 10px; margin-bottom: 10px;
    }
    .case-banner b { font-size: 13px; color: #115e59; }
    .case-banner div { font-size: 11.5px; color: #0f766e; margin-top: 2px; line-height: 1.4; }
    .kpi-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
    .kpi {
      background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 7px 9px;
    }
    .kpi .label { font-size: 11px; color: var(--muted); }
    .kpi .val { font: 700 17px/1.25 Consolas, monospace; color: var(--ink); margin-top: 2px; }
    .kpi .delta { font: 600 11px Consolas, monospace; margin-left: 4px; }
    .delta.up { color: var(--good); }
    .delta.down { color: var(--bad); }
    .delta.flat { color: var(--muted); }
    .kpi .sub { font-size: 10.5px; color: var(--muted); margin-top: 2px; }
    .avg-bar {
      margin-top: 8px; padding: 7px 9px; border-radius: 8px;
      background: #f1f5f9; border: 1px solid #cbd5e1;
      font-size: 11.5px; display: flex; justify-content: space-between; align-items: center;
    }
    .footnote {
      margin-top: 8px; font-size: 10.5px; color: #64748b; line-height: 1.45;
      padding-top: 6px; border-top: 1px dashed #cbd5e1;
    }

    /* Inspector */
    #inspector {
      margin-top: 6px; background: #f8fafc; border: 1px solid #e2e8f0;
      border-radius: 8px; padding: 8px 10px; font-size: 11.5px; line-height: 1.5;
    }
    #inspector .kv { display: flex; justify-content: space-between; gap: 8px; border-bottom: 1px dotted #e2e8f0; padding: 2px 0; }
    #inspector .kv:last-child { border-bottom: none; }
    #inspector .k { color: var(--muted); flex-shrink: 0; }
    #inspector .v { font-family: Consolas, monospace; text-align: right; word-break: break-all; }
    .badge {
      display: inline-block; padding: 1px 6px; border-radius: 999px; font-size: 10.5px; font-weight: 700;
    }
    .badge.T1 { background: #dcfce7; color: #166534; }
    .badge.T2 { background: #dbeafe; color: #1e40af; }
    .badge.T3 { background: #fef3c7; color: #92400e; }

    /* Loading & Status */
    #loading {
      position: fixed; inset: 0; z-index: 50; display: flex; align-items: center; justify-content: center;
      background: rgba(241, 245, 249, 0.55); backdrop-filter: blur(2px);
      pointer-events: none; opacity: 0; transition: opacity 0.18s ease;
    }
    #loading.show { opacity: 1; }
    .spinner-box {
      background: #fff; border: 1px solid var(--border); border-radius: 10px;
      padding: 12px 18px; box-shadow: var(--shadow); font-size: 13px; font-weight: 600; color: var(--accent);
    }
    #status-bar {
      position: fixed; bottom: 14px; left: 50%; transform: translateX(-50%); z-index: 12;
      background: rgba(255, 255, 255, 0.88); border: 1px solid var(--border);
      border-radius: 999px; padding: 4px 12px; font-size: 11.5px; color: var(--muted);
      box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06); white-space: nowrap;
    }
    @media (max-width: 1100px) {
      #left-panel { width: 220px; }
      #right-panel { width: 252px; }
    }
  </style>
  <script type="importmap">
  {
    "imports": {
      "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
      "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"
    }
  }
  </script>
</head>
<body>
  <canvas id="viewport"></canvas>

  <div class="topbar">
    <div class="brand">
      <div class="brand-dot"></div>
      <div>
        <h1>CAD2BIM 框架结构优化 3D 展示</h1>
        <small>WP1–WP4 · Codex 高精度结构核融合 (Three.js)</small>
      </div>
    </div>
    <div class="group" id="case-buttons"></div>
    <div class="sep"></div>
    <div class="group">
      <button id="btn-ver-fin" class="active" data-ver="fin">优化后 (frame_final)</button>
      <button id="btn-ver-p0" data-ver="p0">优化前 (p0 基线)</button>
    </div>
    <div class="sep"></div>
    <div class="group">
      <button id="btn-pol-bal" class="active alt" data-pol="bal">Balanced</button>
      <button id="btn-pol-str" data-pol="str">Strict 零启发式</button>
    </div>
  </div>

  <div class="panel" id="left-panel">
    <h2>显示模式</h2>
    <div class="presets" id="preset-buttons">
      <button data-preset="standard" class="active">标准建筑</button>
      <button data-preset="xray">框架透视（梁柱板高亮 / 墙半透）</button>
      <button data-preset="struct">仅框架结构（梁 / 柱 / 板）</button>
      <button data-preset="highlight">优化成果高亮（屋顶/链传播/板）</button>
      <button data-preset="tier">证据等级着色（T1 / T2 / T3）</button>
    </div>
    <div class="highlight-legend" id="mode-legend"></div>

    <h2>快捷视角</h2>
    <div class="views">
      <button data-view="iso">轴测</button>
      <button data-view="top">俯视</button>
      <button data-view="south">南立面</button>
      <button data-view="east">东立面</button>
      <button data-view="reset">重置</button>
      <button id="btn-edges">描边</button>
    </div>

    <h2>
      <span>Z 向剖切高度</span>
      <span id="cut-label" style="font:600 11px Consolas,monospace;color:var(--accent)">全部</span>
    </h2>
    <input id="cut-slider" type="range" min="0" max="100" step="0.5" value="100" />

    <h2>
      <span>构件图层</span>
      <span style="display:flex;gap:4px">
        <button id="btn-all-cats" style="padding:1px 6px;font-size:10.5px">全选</button>
        <button id="btn-none-cats" style="padding:1px 6px;font-size:10.5px">清空</button>
      </span>
    </h2>
    <div class="layers" id="layer-list"></div>
  </div>

  <div class="panel" id="right-panel">
    <div class="case-banner" id="case-banner">
      <b>001 · 坡屋顶住宅</b>
      <div>加载中...</div>
    </div>
    <h2><span>核心 KPI（优化前 → 优化后）</span><span id="pol-badge" style="color:var(--accent-2)">BAL</span></h2>
    <div class="kpi-grid" id="kpi-grid"></div>
    <div class="avg-bar" id="avg-bar"></div>
    <div class="footnote">
      注：分数与 F1 均为本地 50 mm 双向表面采样几何诊断指标，仅用于版本对比与定位问题，不等同于官方赛题最终评分。
    </div>

    <h2>构件拾取详情（点击 3D 模型）</h2>
    <div id="inspector">
      <div style="color:var(--muted)">左键点击任意墙、梁、柱、板、坡屋顶、楼梯、门窗或栏杆，可查看其标高、证据等级、来源与真实 DXF 句柄。</div>
    </div>
  </div>

  <div id="status-bar">拖动旋转 · 滚轮缩放 · 右键平移 · 点击拾取构件</div>
  <div id="loading" class="show"><div class="spinner-box" id="loading-text">正在加载 3D 模型...</div></div>

  <script type="module">
    import * as THREE from 'three';
    import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
    import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

    const CATS = [
      { key: 'wall',    name: '墙体 (Wall)',     color: '#cbd5e1', struct: false },
      { key: 'slab',    name: '楼板/屋顶 (Slab)', color: '#94a3b8', struct: true  },
      { key: 'column',  name: '柱 (Column)',     color: '#dc2626', struct: true  },
      { key: 'beam',    name: '梁 (Beam)',       color: '#2563eb', struct: true  },
      { key: 'door',    name: '门 (Door)',       color: '#b45309', struct: false },
      { key: 'window',  name: '窗/幕墙 (Win)',   color: '#0ea5e9', struct: false },
      { key: 'stair',   name: '楼梯 (Stair)',    color: '#7c3aed', struct: false },
      { key: 'railing', name: '栏杆 (Railing)',  color: '#0f766e', struct: false },
    ];
    const CAT_MAP = Object.fromEntries(CATS.map(c => [c.key, c]));

    const state = {
      cid: '001',
      ver: 'fin',   // 'fin' | 'p0'
      pol: 'bal',   // 'bal' | 'str'
      preset: 'standard',
      showEdges: false,
      visible: Object.fromEntries(CATS.map(c => [c.key, true])),
      cutRatio: 1.0,
    };

    let manifest = null;
    const dataCache = new Map();
    let currentData = null;
    let currentCenter = { cx: 0, cy: 0, z0: 0, zMax: 10000, size: [10, 10, 10] };

    // Three.js Setup
    const canvas = document.getElementById('viewport');
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.localClippingEnabled = true;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.06;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#eaf0f6');

    const camera = new THREE.PerspectiveCamera(42, window.innerWidth / window.innerHeight, 0.2, 2000);
    camera.position.set(28, 22, 32);

    const controls = new OrbitControls(camera, canvas);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.maxDistance = 600;
    controls.minDistance = 2;

    // Lights
    const hemi = new THREE.HemisphereLight('#ffffff', '#cbd5e1', 1.15);
    scene.add(hemi);
    const sun = new THREE.DirectionalLight('#fff8eb', 1.35);
    sun.position.set(60, 110, 75);
    scene.add(sun);
    const fill = new THREE.DirectionalLight('#dbeafe', 0.65);
    fill.position.set(-70, 50, -60);
    scene.add(fill);

    // Ground Grid
    let gridHelper = new THREE.GridHelper(120, 60, '#94a3b8', '#cbd5e1');
    gridHelper.position.y = -0.02;
    scene.add(gridHelper);

    const clipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 9999);
    const modelGroup = new THREE.Group();
    scene.add(modelGroup);
    const edgeGroup = new THREE.Group();
    scene.add(edgeGroup);
    const selectHelper = new THREE.LineSegments(
      new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ color: '#facc15', depthTest: false, transparent: true, opacity: 0.95 })
    );
    selectHelper.renderOrder = 10;
    selectHelper.visible = false;
    scene.add(selectHelper);

    // Helpers
    const setLoading = (on, text = '正在加载 3D 模型...') => {
      document.getElementById('loading-text').textContent = text;
      document.getElementById('loading').classList.toggle('show', on);
    };

    const disposeGroup = (grp) => {
      while (grp.children.length > 0) {
        const obj = grp.children.pop();
        if (obj.geometry) obj.geometry.dispose();
        if (obj.material) {
          if (Array.isArray(obj.material)) obj.material.forEach(m => m.dispose());
          else obj.material.dispose();
        }
      }
    };

    function dedupeShapePoints(pts, cx, cy) {
      const out = [];
      for (let i = 0; i < pts.length; i++) {
        const x = (pts[i][0] - cx) / 1000.0;
        const y = (pts[i][1] - cy) / 1000.0;
        if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
        if (out.length > 0) {
          const prev = out[out.length - 1];
          if (Math.hypot(x - prev.x, y - prev.y) < 0.0005) continue;
        }
        out.push(new THREE.Vector2(x, y));
      }
      if (out.length >= 2 && Math.hypot(out[0].x - out[out.length - 1].x, out[0].y - out[out.length - 1].y) < 0.0005) {
        out.pop();
      }
      return out;
    }

    function normalizeForMerge(rawGeo) {
      const g = rawGeo.index ? rawGeo.toNonIndexed() : rawGeo;
      for (const k of Object.keys(g.attributes)) {
        if (k !== 'position') g.deleteAttribute(k);
      }
      g.computeVertexNormals();
      return g;
    }

    function materialStyleFor(cat, tag, tier) {
      const p = state.preset;
      const baseHex = CAT_MAP[cat]?.color || '#94a3b8';

      if (p === 'standard') {
        if (cat === 'window') return { color: '#38bdf8', opacity: 0.45, transparent: true, rough: 0.25, metal: 0.1 };
        if (cat === 'slab' && tag === 'subroof') return { color: '#c2410c', opacity: 0.96, transparent: false, rough: 0.65, metal: 0.05 };
        if (cat === 'slab') return { color: '#cbd5e1', opacity: 0.88, transparent: true, rough: 0.85, metal: 0.0 };
        if (cat === 'wall') return { color: '#e2e8f0', opacity: 0.96, transparent: false, rough: 0.85, metal: 0.0 };
        if (cat === 'column') return { color: '#b91c1c', opacity: 1.0, transparent: false, rough: 0.55, metal: 0.08 };
        if (cat === 'beam') return { color: '#1d4ed8', opacity: 1.0, transparent: false, rough: 0.55, metal: 0.08 };
        if (cat === 'door') return { color: '#b45309', opacity: 0.95, transparent: false, rough: 0.6, metal: 0.05 };
        if (cat === 'stair') return { color: '#6d28d9', opacity: 0.95, transparent: false, rough: 0.6, metal: 0.05 };
        return { color: baseHex, opacity: 1.0, transparent: false, rough: 0.6, metal: 0.08 };
      }
      if (p === 'xray') {
        if (cat === 'column') return { color: '#ef4444', opacity: 1.0, transparent: false, rough: 0.4, metal: 0.15 };
        if (cat === 'beam') return { color: '#2563eb', opacity: 1.0, transparent: false, rough: 0.4, metal: 0.15 };
        if (cat === 'slab' && tag === 'subroof') return { color: '#ea580c', opacity: 0.92, transparent: true, rough: 0.5, metal: 0.05 };
        if (cat === 'slab') return { color: '#64748b', opacity: 0.42, transparent: true, rough: 0.7, metal: 0.0 };
        if (cat === 'wall') return { color: '#94a3b8', opacity: 0.11, transparent: true, rough: 0.9, metal: 0.0, depthWrite: false };
        if (cat === 'window') return { color: '#38bdf8', opacity: 0.14, transparent: true, rough: 0.2, metal: 0.1, depthWrite: false };
        if (cat === 'door') return { color: '#d97706', opacity: 0.16, transparent: true, rough: 0.6, metal: 0.0, depthWrite: false };
        return { color: baseHex, opacity: 0.22, transparent: true, rough: 0.6, metal: 0.0, depthWrite: false };
      }
      if (p === 'struct') {
        if (cat === 'column') return { color: '#dc2626', opacity: 1.0, transparent: false, rough: 0.45, metal: 0.12 };
        if (cat === 'beam') return { color: '#2563eb', opacity: 1.0, transparent: false, rough: 0.45, metal: 0.12 };
        if (cat === 'slab' && tag === 'subroof') return { color: '#ea580c', opacity: 0.98, transparent: false, rough: 0.55, metal: 0.08 };
        if (cat === 'slab') return { color: '#64748b', opacity: 0.62, transparent: true, rough: 0.75, metal: 0.0 };
        return { color: baseHex, opacity: 0.0, transparent: true, hiddenByPreset: true };
      }
      if (p === 'highlight') {
        if (tag === 'subroof') return { color: '#f97316', opacity: 1.0, transparent: false, rough: 0.35, metal: 0.15 };
        if (tag === 'chain') return { color: '#06b6d4', opacity: 1.0, transparent: false, rough: 0.35, metal: 0.15 };
        if (tag === 'samemark') return { color: '#eab308', opacity: 1.0, transparent: false, rough: 0.35, metal: 0.15 };
        if (tag === 'poly_slab') return { color: '#10b981', opacity: 0.78, transparent: true, rough: 0.5, metal: 0.05 };
        return { color: '#cbd5e1', opacity: 0.16, transparent: true, rough: 0.85, metal: 0.0, depthWrite: false };
      }
      // tier
      if (tier === 'T1') return { color: '#16a34a', opacity: cat === 'wall' ? 0.35 : 0.95, transparent: cat === 'wall', rough: 0.6, metal: 0.05 };
      if (tier === 'T2') return { color: '#2563eb', opacity: cat === 'slab' ? 0.68 : 0.95, transparent: cat === 'slab', rough: 0.55, metal: 0.05 };
      return { color: '#f59e0b', opacity: 0.98, transparent: false, rough: 0.5, metal: 0.05 };
    }

    function updateModeLegend() {
      const box = document.getElementById('mode-legend');
      const items = {
        standard: [
          ['#b91c1c', '结构柱'], ['#1d4ed8', '结构梁'], ['#c2410c', 'Codex 坡屋顶'],
          ['#cbd5e1', '墙体/楼板'], ['#38bdf8', '窗/幕墙'], ['#6d28d9', '楼梯'],
        ],
        xray: [
          ['#ef4444', '结构柱（实体高亮）'], ['#2563eb', '结构梁（实体高亮）'],
          ['#64748b', '楼板/屋顶（半透）'], ['#94a3b8', '围护墙/门窗（透视）'],
        ],
        struct: [
          ['#dc2626', '柱 (Column)'], ['#2563eb', '梁 (Beam)'],
          ['#ea580c', 'Codex 坡屋顶'], ['#64748b', '楼板/基础'],
        ],
        highlight: [
          ['#f97316', 'Codex subroof 坡屋顶'],
          ['#06b6d4', 'WP2 共线梁链传播'],
          ['#eab308', 'WP2 同标号查表恢复'],
          ['#10b981', 'WP3 多边形精确楼板'],
          ['#cbd5e1', '其余未变更/基础构件'],
        ],
        tier: [
          ['#16a34a', 'T1 显式图纸直接提取'],
          ['#2563eb', 'T2 约束推理（链传播/坡屋顶）'],
          ['#f59e0b', 'T3 启发式回退'],
        ],
      }[state.preset] || [];
      box.innerHTML = items.map(([c, txt]) => `<div class="hl-item"><i class="sw" style="background:${c}"></i><span>${txt}</span></div>`).join('');
    }

    function buildScene(data, fitCamera = false) {
      disposeGroup(modelGroup);
      disposeGroup(edgeGroup);
      selectHelper.visible = false;

      const [x0, y0, z0, x1, y1, z1] = data.bbox_mm;
      const cx = 0.5 * (x0 + x1);
      const cy = 0.5 * (y0 + y1);
      const sx = Math.max(4, (x1 - x0) / 1000.0);
      const sy = Math.max(4, (y1 - y0) / 1000.0);
      const sz = Math.max(3, (z1 - z0) / 1000.0);
      currentCenter = { cx, cy, z0, zMax: z1, size: [sx, sy, sz] };

      // Update grid size proportionally
      scene.remove(gridHelper);
      const gSize = Math.ceil(Math.max(sx, sy) * 1.8 / 10) * 10;
      gridHelper = new THREE.GridHelper(gSize, Math.min(80, Math.max(20, Math.round(gSize / 2))), '#94a3b8', '#cbd5e1');
      gridHelper.position.y = -0.05;
      scene.add(gridHelper);

      // Update clipping plane
      const hSpan = (z1 - z0) / 1000.0;
      clipPlane.constant = state.cutRatio >= 0.999 ? hSpan + 50 : hSpan * state.cutRatio;
      updateCutLabel();

      // Bucket geometries by (category, tag, tier)
      const buckets = new Map();
      const pushGeo = (item, rawGeo) => {
        const key = `${item.c}|${item.tag || ''}|${item.t || 'T1'}`;
        if (!buckets.has(key)) buckets.set(key, { c: item.c, tag: item.tag || '', t: item.t || 'T1', geoms: [], ranges: [], triCursor: 0 });
        const b = buckets.get(key);
        const g = normalizeForMerge(rawGeo);
        const triCount = g.attributes.position.count / 3;
        if (triCount <= 0) {
          g.dispose();
          return;
        }
        b.geoms.push(g);
        b.ranges.push({ start: b.triCursor, end: b.triCursor + triCount, item });
        b.triCursor += triCount;
        if (rawGeo !== g) rawGeo.dispose();
      };

      for (const item of data.extrusions) {
        const outerPts = dedupeShapePoints(item.p, cx, cy);
        if (outerPts.length < 3) continue;
        const depth = (item.zt - item.zb) / 1000.0;
        if (depth <= 0.001) continue;
        const makeGeo = (withHoles) => {
          const shape = new THREE.Shape(outerPts);
          if (withHoles && item.h && item.h.length) {
            for (const hr of item.h) {
              const hPts = dedupeShapePoints(hr, cx, cy);
              if (hPts.length >= 3) shape.holes.push(new THREE.Path(hPts));
            }
          }
          const eg = new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: false, curveSegments: 1 });
          eg.rotateX(-Math.PI / 2);
          eg.translate(0, (item.zb - z0) / 1000.0, 0);
          return eg;
        };
        let geo = null;
        try {
          geo = makeGeo(true);
          if (!geo.attributes.position || geo.attributes.position.count === 0) throw new Error('empty');
        } catch (_e) {
          try {
            geo = makeGeo(false);
          } catch (_e2) {
            continue;
          }
        }
        pushGeo(item, geo);
      }

      for (const item of data.meshes) {
        const vSrc = item.v;
        const fSrc = item.f;
        const pos = new Float32Array(vSrc.length);
        for (let i = 0; i < vSrc.length; i += 3) {
          pos[i]     = (vSrc[i] - cx) / 1000.0;
          pos[i + 1] = (vSrc[i + 2] - z0) / 1000.0;
          pos[i + 2] = -(vSrc[i + 1] - cy) / 1000.0;
        }
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
        g.setIndex(fSrc);
        pushGeo(item, g);
      }

      let drawCalls = 0;
      for (const b of buckets.values()) {
        if (!b.geoms.length) continue;
        const merged = mergeGeometries(b.geoms, false);
        b.geoms.forEach(g => g.dispose());
        if (!merged) continue;
        const mat = new THREE.MeshStandardMaterial({
          color: '#cbd5e1',
          roughness: 0.7,
          metalness: 0.05,
          side: THREE.DoubleSide,
          clippingPlanes: [clipPlane],
        });
        const mesh = new THREE.Mesh(merged, mat);
        mesh.userData = { c: b.c, tag: b.tag, t: b.t, faceRanges: b.ranges };
        modelGroup.add(mesh);
        drawCalls++;
      }

      applyMaterialsAndVisibility();
      updateLayerCounts(data.counts);
      if (fitCamera) setCameraView('iso');
      document.getElementById('status-bar').textContent =
        `${data.case_id} (${state.ver === 'fin' ? '优化后' : 'p0 基线'} · ${state.pol.toUpperCase()}) · 构件 ${(data.extrusions.length + data.meshes.length).toLocaleString()} · 批次 ${drawCalls} · 点击拾取构件`;
    }

    function applyMaterialsAndVisibility() {
      disposeGroup(edgeGroup);
      for (const mesh of modelGroup.children) {
        const { c, tag, t } = mesh.userData;
        const st = materialStyleFor(c, tag, t);
        const vis = !!state.visible[c] && !st.hiddenByPreset;
        mesh.visible = vis;
        if (!vis) continue;
        const m = mesh.material;
        m.color.set(st.color);
        m.opacity = st.opacity;
        m.transparent = st.transparent;
        m.roughness = st.rough;
        m.metalness = st.metal;
        m.depthWrite = st.depthWrite !== undefined ? st.depthWrite : !st.transparent;
        m.needsUpdate = true;

        if (state.showEdges && m.opacity > 0.25 && (c === 'column' || c === 'beam' || c === 'slab' || c === 'stair')) {
          const eGeo = new THREE.EdgesGeometry(mesh.geometry, 28);
          const eMat = new THREE.LineBasicMaterial({ color: '#334155', transparent: true, opacity: 0.28, clippingPlanes: [clipPlane] });
          edgeGroup.add(new THREE.LineSegments(eGeo, eMat));
        }
      }
      updateModeLegend();
    }

    function setCameraView(kind) {
      const [sx, sy, sz] = currentCenter.size;
      const maxDim = Math.max(sx, sy, sz);
      const midY = sz * 0.42;
      controls.target.set(0, midY, 0);
      if (kind === 'iso' || kind === 'reset') {
        camera.position.set(maxDim * 0.92, maxDim * 0.62 + midY * 0.3, maxDim * 1.05);
      } else if (kind === 'top') {
        camera.position.set(0.01, maxDim * 1.65, 0.01);
      } else if (kind === 'south') {
        camera.position.set(0, midY + 1.5, maxDim * 1.45);
      } else if (kind === 'east') {
        camera.position.set(maxDim * 1.45, midY + 1.5, 0);
      }
      controls.update();
    }

    function updateCutLabel() {
      const el = document.getElementById('cut-label');
      if (state.cutRatio >= 0.999) {
        el.textContent = '全部';
      } else {
        const zMm = currentCenter.z0 + (currentCenter.zMax - currentCenter.z0) * state.cutRatio;
        el.textContent = `${(zMm / 1000).toFixed(1)} m`;
      }
    }

    function updateLayerCounts(counts) {
      for (const c of CATS) {
        const el = document.getElementById(`cnt-${c.key}`);
        if (el) el.textContent = (counts[c.key] || 0).toLocaleString();
      }
    }

    function fmtDelta(a, b, unit = '', invert = false) {
      if (a === null || b === null || a === undefined || b === undefined) return '';
      const d = b - a;
      if (Math.abs(d) < 0.05) return `<span class="delta flat">±0</span>`;
      const good = invert ? d < 0 : d > 0;
      const cls = good ? 'up' : 'down';
      const sign = d > 0 ? '+' : '';
      return `<span class="delta ${cls}">${sign}${Number.isInteger(d) ? d : d.toFixed(1)}${unit}</span>`;
    }

    function updateKPIs() {
      if (!manifest) return;
      const info = manifest.cases.find(x => x.id === state.cid);
      const polKey = state.pol;
      const base = info.kpis[`p0_${polKey}`];
      const fin = info.kpis[`fin_${polKey}`];
      const cur = state.ver === 'fin' ? fin : base;

      document.getElementById('case-banner').innerHTML =
        `<b>${info.id} · ${info.title}</b><div>${info.highlight}</div>`;
      document.getElementById('pol-badge').textContent = polKey === 'str' ? 'STRICT' : 'BALANCED';

      const cards = [
        { label: '诊断总分 (approx)', val: cur.total.toFixed(2), sub: `${base.total.toFixed(2)} → ${fin.total.toFixed(2)}`, delta: fmtDelta(base.total, fin.total) },
        { label: '梁 F1 (Beam)', val: `${cur.cats.beam.f1.toFixed(1)}%`, sub: `${base.cats.beam.f1.toFixed(1)} → ${fin.cats.beam.f1.toFixed(1)}%`, delta: fmtDelta(base.cats.beam.f1, fin.cats.beam.f1, '') },
        { label: '板 F1 (Slab)', val: `${cur.cats.slab.f1.toFixed(1)}%`, sub: `${base.cats.slab.f1.toFixed(1)} → ${fin.cats.slab.f1.toFixed(1)}%`, delta: fmtDelta(base.cats.slab.f1, fin.cats.slab.f1, '') },
        { label: '柱 F1 (Column)', val: `${cur.cats.column.f1.toFixed(1)}%`, sub: `${base.cats.column.f1.toFixed(1)} → ${fin.cats.column.f1.toFixed(1)}%`, delta: fmtDelta(base.cats.column.f1, fin.cats.column.f1, '') },
        { label: '缺失 DXF 句柄', val: cur.missing_handle, sub: `${base.missing_handle} → ${fin.missing_handle}`, delta: fmtDelta(base.missing_handle, fin.missing_handle, '', true) },
        { label: 'P08 拒收数', val: cur.p08_rejected, sub: `${base.p08_rejected} → ${fin.p08_rejected}`, delta: fmtDelta(base.p08_rejected, fin.p08_rejected, '', true) },
        { label: '梁链传播 / 同标', val: `${cur.beam_chain}/${cur.beam_samemark}`, sub: `回退 ${base.beam_fallback} → ${fin.beam_fallback}`, delta: '' },
        { label: '标高回退 / 柱断层', val: `${cur.level_fallback} / ${cur.col_gap ?? '-'}`, sub: `原标高回退 ${base.level_fallback}`, delta: fmtDelta(base.level_fallback, fin.level_fallback, '', true) },
      ];
      document.getElementById('kpi-grid').innerHTML = cards.map(k => `
        <div class="kpi">
          <div class="label">${k.label}</div>
          <div class="val">${k.val}${k.delta}</div>
          <div class="sub">${k.sub}</div>
        </div>
      `).join('');

      const ab = manifest.averages[`p0_${polKey}`];
      const af = manifest.averages[`fin_${polKey}`];
      document.getElementById('avg-bar').innerHTML =
        `<span>5 案均值 (${polKey.toUpperCase()})</span><span><b>${ab.toFixed(2)} → ${af.toFixed(2)}</b> ${fmtDelta(ab, af)}</span>`;
    }

    async function loadCase(fitCamera) {
      const mode = `${state.ver}_${state.pol}`;
      const key = `${state.cid}_${mode}`;
      setLoading(true, `正在加载 ${state.cid} (${mode})...`);
      try {
        let data = dataCache.get(key);
        if (!data) {
          const resp = await fetch(`./data/${key}.json`);
          if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
          data = await resp.json();
          dataCache.set(key, data);
        }
        currentData = data;
        buildScene(data, fitCamera);
        updateKPIs();
      } catch (err) {
        document.getElementById('status-bar').textContent = `加载失败: ${err.message}`;
        console.error(err);
      } finally {
        setLoading(false);
      }
    }

    // Raycast Picking
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downPos = null;

    canvas.addEventListener('pointerdown', (e) => { downPos = { x: e.clientX, y: e.clientY }; });
    canvas.addEventListener('pointerup', (e) => {
      if (!downPos || Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y) > 5) return;
      const rect = canvas.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const targets = modelGroup.children.filter(m => m.visible);
      const hits = raycaster.intersectObjects(targets, false);
      const hit = hits.find(h => clipPlane.distanceToPoint(h.point) >= -0.001);
      if (!hit) {
        selectHelper.visible = false;
        return;
      }
      const ranges = hit.object.userData.faceRanges || [];
      const fi = hit.faceIndex;
      let lo = 0, hi = ranges.length - 1, found = null;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        const r = ranges[mid];
        if (fi < r.start) hi = mid - 1;
        else if (fi >= r.end) lo = mid + 1;
        else { found = r; break; }
      }
      if (!found) return;
      const it = found.item;

      // Highlight bounding edges
      const posAttr = hit.object.geometry.attributes.position;
      const v0 = found.start * 3, v1 = found.end * 3;
      const box = new THREE.Box3();
      const tmpV = new THREE.Vector3();
      for (let i = v0; i < v1; i++) {
        tmpV.fromBufferAttribute(posAttr, i);
        box.expandByPoint(tmpV);
      }
      const boxGeo = new THREE.BoxGeometry(
        Math.max(0.05, box.max.x - box.min.x + 0.04),
        Math.max(0.05, box.max.y - box.min.y + 0.04),
        Math.max(0.05, box.max.z - box.min.z + 0.04)
      );
      const bc = new THREE.Vector3();
      box.getCenter(bc);
      boxGeo.translate(bc.x, bc.y, bc.z);
      if (selectHelper.geometry) selectHelper.geometry.dispose();
      selectHelper.geometry = new THREE.EdgesGeometry(boxGeo);
      boxGeo.dispose();
      selectHelper.visible = true;

      const tagMap = { subroof: 'Codex subroof 坡屋顶', chain: 'WP2 共线梁链传播', samemark: 'WP2 同标号查表', poly_slab: 'WP3 多边形楼板' };
      document.getElementById('inspector').innerHTML = `
        <div class="kv"><span class="k">构件 ID</span><span class="v">${it.id}</span></div>
        <div class="kv"><span class="k">类别 / 楼层</span><span class="v">${it.c} · ${it.s}</span></div>
        <div class="kv"><span class="k">标高 (mm)</span><span class="v">${it.zb} ~ ${it.zt}</span></div>
        <div class="kv"><span class="k">证据等级</span><span class="v"><span class="badge ${it.t}">${it.t}</span></span></div>
        <div class="kv"><span class="k">标注/说明</span><span class="v">${it.lbl || '-'}</span></div>
        <div class="kv"><span class="k">来源</span><span class="v">${tagMap[it.tag] || it.src || '-'}</span></div>
        <div class="kv"><span class="k">DXF 句柄 (${it.hc})</span><span class="v">${(it.hs || []).join(', ') || '缺失'}</span></div>
      `;
    });

    // UI Binding
    function initUI() {
      const cb = document.getElementById('case-buttons');
      cb.innerHTML = manifest.cases.map(c =>
        `<button class="case-btn ${c.id === state.cid ? 'active' : ''}" data-cid="${c.id}">${c.id}<small>${c.title}</small></button>`
      ).join('');
      cb.querySelectorAll('button').forEach(btn => {
        btn.onclick = () => {
          state.cid = btn.dataset.cid;
          cb.querySelectorAll('button').forEach(b => b.classList.toggle('active', b === btn));
          loadCase(true);
        };
      });

      document.querySelectorAll('[data-ver]').forEach(btn => {
        btn.onclick = () => {
          state.ver = btn.dataset.ver;
          document.querySelectorAll('[data-ver]').forEach(b => {
            b.classList.toggle('active', b === btn);
            b.classList.toggle('base', b === btn && state.ver === 'p0');
          });
          loadCase(false);
        };
      });

      document.querySelectorAll('[data-pol]').forEach(btn => {
        btn.onclick = () => {
          state.pol = btn.dataset.pol;
          document.querySelectorAll('[data-pol]').forEach(b => {
            b.classList.toggle('active', b === btn);
            b.classList.toggle('alt', b === btn);
          });
          loadCase(false);
        };
      });

      document.querySelectorAll('[data-preset]').forEach(btn => {
        btn.onclick = () => {
          state.preset = btn.dataset.preset;
          document.querySelectorAll('[data-preset]').forEach(b => b.classList.toggle('active', b === btn));
          applyMaterialsAndVisibility();
        };
      });

      document.querySelectorAll('[data-view]').forEach(btn => {
        btn.onclick = () => setCameraView(btn.dataset.view);
      });

      const edgeBtn = document.getElementById('btn-edges');
      edgeBtn.onclick = () => {
        state.showEdges = !state.showEdges;
        edgeBtn.classList.toggle('active', state.showEdges);
        applyMaterialsAndVisibility();
      };

      const cutSlider = document.getElementById('cut-slider');
      cutSlider.oninput = () => {
        state.cutRatio = parseFloat(cutSlider.value) / 100.0;
        const hSpan = (currentCenter.zMax - currentCenter.z0) / 1000.0;
        clipPlane.constant = state.cutRatio >= 0.999 ? hSpan + 50 : hSpan * state.cutRatio;
        updateCutLabel();
      };

      const ll = document.getElementById('layer-list');
      ll.innerHTML = CATS.map(c => `
        <label class="layer-row">
          <input type="checkbox" data-cat="${c.key}" checked />
          <i class="sw" style="background:${c.color}"></i>
          <span>${c.name}</span>
          <span class="cnt" id="cnt-${c.key}">0</span>
        </label>
      `).join('');
      ll.querySelectorAll('input').forEach(inp => {
        inp.onchange = () => {
          state.visible[inp.dataset.cat] = inp.checked;
          applyMaterialsAndVisibility();
        };
      });

      document.getElementById('btn-all-cats').onclick = () => {
        CATS.forEach(c => { state.visible[c.key] = true; });
        ll.querySelectorAll('input').forEach(i => { i.checked = true; });
        applyMaterialsAndVisibility();
      };
      document.getElementById('btn-none-cats').onclick = () => {
        CATS.forEach(c => { state.visible[c.key] = false; });
        ll.querySelectorAll('input').forEach(i => { i.checked = false; });
        applyMaterialsAndVisibility();
      };
    }

    const syncPanelTop = () => {
      const tb = document.querySelector('.topbar');
      if (!tb) return;
      const topPx = Math.ceil(tb.getBoundingClientRect().bottom + 10);
      document.documentElement.style.setProperty('--panel-top', `${topPx}px`);
    };
    window.addEventListener('resize', () => {
      syncPanelTop();
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    });
    if (typeof ResizeObserver !== 'undefined') {
      new ResizeObserver(syncPanelTop).observe(document.querySelector('.topbar'));
    }

    function animate() {
      requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    }

    // Boot
    (async () => {
      try {
        const resp = await fetch('./manifest.json');
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        manifest = await resp.json();
        initUI();
        await loadCase(true);
        animate();
      } catch (err) {
        setLoading(true, `初始化失败: ${err.message}`);
        console.error(err);
      }
    })();
  </script>
</body>
</html>
"""


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    averages: dict[str, float] = {}
    for mode, rel_root in MODES:
        s = _load_json(ROOT_DIR / rel_root / "batch_v01_summary.json") or {}
        averages[mode] = round(float(s.get("avg_approx_score_100") or 0.0), 2)

    cases_meta: list[dict] = []
    written = 0
    for cid, title, highlight in CASES:
        kpis: dict[str, dict] = {}
        storeys_ref: list[dict] = []
        for mode, rel_root in MODES:
            payload = _build_case_mode_json(cid, mode, rel_root)
            if payload is None:
                print(f"[WARN] missing {rel_root}/{cid}/parts_v01.json")
                continue
            out_path = DATA_DIR / f"{cid}_{mode}.json"
            out_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            written += 1
            if mode == "fin_bal":
                storeys_ref = payload["storeys"]
            kpis[mode] = _extract_kpis(cid, rel_root)
        cases_meta.append({
            "id": cid,
            "title": title,
            "highlight": highlight,
            "storeys": storeys_ref,
            "kpis": kpis,
        })

    manifest = {
        "note": "仅基于已有输出构建，生成端未读取 reference.ifc。",
        "averages": averages,
        "cases": cases_meta,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "index.html").write_text(HTML_CONTENT, encoding="utf-8")
    print(f"OK: wrote {written} data JSON files, manifest.json, and index.html to {OUT_DIR}")


if __name__ == "__main__":
    main()
