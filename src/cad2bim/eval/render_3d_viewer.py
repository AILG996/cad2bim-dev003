# -*- coding: utf-8 -*-
"""
零外网离线交互式 WebGL2 3D IFC 对比查看器生成器（严格位于隔离评测模块 cad2bim.eval）。

说明：
- 本模块仅用于人类验收，对比我方生成的 `<out_root>/<cid>/<cid>.ifc` 与公开 `<pack_dir>/<cid>/reference.ifc`；
- 生成链路绝不导入或依赖本模块；
- 输出纯单文件 HTML（数据 base64 内嵌，无 fetch() / 无 CDN），可直接双击 `file:///` 打开。

命令行示例：
    python -m cad2bim.eval.render_3d_viewer --out-root D:\\开发003\\artifacts\\sample --pack-dir D:\\开发003\\data\\sample
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import multiprocessing
from pathlib import Path
from typing import Any

import ifcopenshell
import ifcopenshell.geom
import numpy as np

from cad2bim.eval.compare_v01 import ALL_CATS, CAT_LABELS_CN, IFC_CLASS_TO_CAT
from cad2bim.pipeline.run_registry import (
    now_local_iso,
    read_conversion_metadata,
    resolve_latest_run_dir,
)

MAX_TRIS_PER_BUCKET = 100000  # 仅限制参考侧超高面数构件；我方 pred 侧 100% 无损全量显示

CAT_COLORS_HEX = {
    "wall": "#94a3b8",
    "slab": "#cbd5e1",
    "column": "#0ea5e9",
    "beam": "#6366f1",
    "door": "#d97706",
    "window": "#06b6d4",
    "stair": "#10b981",
    "railing": "#f43f5e",
}

CAT_SHORT_CN = {
    "wall": "墙",
    "slab": "板/基/屋",
    "column": "柱",
    "beam": "梁",
    "door": "门",
    "window": "窗/幕墙",
    "stair": "楼梯",
    "railing": "栏杆",
}


def _extract_ifc_triangles(ifc_path: Path) -> tuple[dict[str, list[np.ndarray]], dict[str, int]]:
    """使用 ifcopenshell.geom.iterator 提取世界坐标系（米）下 8 类构件三角面与件数。"""
    f = ifcopenshell.open(str(ifc_path))
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)

    tris_by_cat: dict[str, list[np.ndarray]] = {c: [] for c in ALL_CATS}
    counts: dict[str, int] = {c: 0 for c in ALL_CATS}

    num_threads = max(1, min(multiprocessing.cpu_count() or 1, 8))
    it = ifcopenshell.geom.iterator(settings, f, num_threads)
    if it.initialize():
        while True:
            shape = it.get()
            ifc_type = shape.type
            cat = IFC_CLASS_TO_CAT.get(ifc_type)
            if cat is not None:
                counts[cat] += 1
                geom = shape.geometry
                verts = np.asarray(geom.verts, dtype=np.float32)
                faces = np.asarray(geom.faces, dtype=np.int32)
                if verts.size >= 9 and faces.size >= 3:
                    v3 = verts.reshape(-1, 3)
                    f3 = faces.reshape(-1, 3)
                    tris = v3[f3]  # (T, 3, 3)
                    tris_by_cat[cat].append(tris)
            if not it.next():
                break

    return tris_by_cat, counts


def _merge_and_downsample(tri_chunks: list[np.ndarray], max_tris: int | None = MAX_TRIS_PER_BUCKET) -> tuple[np.ndarray, int, int]:
    """合并三角面；当 max_tris 为 None 时 100% 无损保留，超过上限时做均匀步长抽样，返回 (tris, raw_count, kept_count)。"""
    if not tri_chunks:
        return np.empty((0, 3, 3), dtype=np.float32), 0, 0
    all_tris = np.concatenate(tri_chunks, axis=0)
    raw_n = int(all_tris.shape[0])
    if max_tris is not None and raw_n > max_tris:
        step = int(math.ceil(raw_n / max_tris))
        all_tris = all_tris[::step]
    return all_tris, raw_n, int(all_tris.shape[0])


def _quantize_to_b64(tris: np.ndarray, bmin: np.ndarray, bspan: np.ndarray) -> str:
    """将 (T, 3, 3) 浮点顶点量化为 uint16（0..65535）并编码为 base64 字符串。"""
    if tris.size == 0:
        return ""
    flat = tris.reshape(-1, 3)
    norm = (flat - bmin) / bspan
    q = np.clip(np.round(norm * 65535.0), 0, 65535).astype("<u2")
    return base64.b64encode(q.tobytes()).decode("ascii")


def _build_case_payload(case_id: str, pred_ifc: Path, ref_ifc: Path, all_case_ids: list[str]) -> dict[str, Any]:
    pred_chunks, pred_counts = _extract_ifc_triangles(pred_ifc)
    ref_chunks, ref_counts = _extract_ifc_triangles(ref_ifc)

    merged: dict[str, dict[str, np.ndarray]] = {"pred": {}, "ref": {}}
    stats: dict[str, dict[str, Any]] = {}
    mins = []
    maxs = []

    for cat in ALL_CATS:
        # 我方 pred 构件 100% 无损全量保留，杜绝隔步抽面造成破洞/缺面
        pt, praw, pkept = _merge_and_downsample(pred_chunks[cat], max_tris=None)
        rt, rraw, rkept = _merge_and_downsample(ref_chunks[cat], max_tris=MAX_TRIS_PER_BUCKET)
        merged["pred"][cat] = pt
        merged["ref"][cat] = rt
        stats[cat] = {
            "label": CAT_LABELS_CN[cat],
            "short": CAT_SHORT_CN[cat],
            "color": CAT_COLORS_HEX[cat],
            "pred_count": pred_counts[cat],
            "ref_count": ref_counts[cat],
            "pred_raw_tris": praw,
            "pred_kept_tris": pkept,
            "ref_raw_tris": rraw,
            "ref_kept_tris": rkept,
        }
        for arr in (pt, rt):
            if arr.size > 0:
                mins.append(arr.reshape(-1, 3).min(axis=0))
                maxs.append(arr.reshape(-1, 3).max(axis=0))

    if mins:
        bmin = np.min(np.vstack(mins), axis=0).astype(np.float32)
        bmax = np.max(np.vstack(maxs), axis=0).astype(np.float32)
    else:
        bmin = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        bmax = np.array([1.0, 1.0, 1.0], dtype=np.float32)

    bspan = np.maximum(bmax - bmin, 1e-3).astype(np.float32)

    buffers: dict[str, dict[str, str]] = {"pred": {}, "ref": {}}
    for side in ("pred", "ref"):
        for cat in ALL_CATS:
            buffers[side][cat] = _quantize_to_b64(merged[side][cat], bmin, bspan)

    conv_meta = read_conversion_metadata(pred_ifc.parent, ifc_path=pred_ifc)
    return {
        "case_id": case_id,
        "run_id": conv_meta["run_id"],
        "conversion_generated_at": conv_meta["generated_at"],
        "viewer_generated_at": now_local_iso(),
        "pred_ifc": str(pred_ifc),
        "all_case_ids": all_case_ids,
        "cats": ALL_CATS,
        "bbox_min": [float(x) for x in bmin],
        "bbox_max": [float(x) for x in bmax],
        "stats": stats,
        "buffers": buffers,
    }


HTML_TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>题 __CASE_ID__ · 离线 3D IFC 对比查看器</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-2: #0f172a;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --btn: #334155;
    --btn-active: #0284c7;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; height: 100%; overflow: hidden; font-family: "Microsoft YaHei", "PingFang SC", system-ui, sans-serif; background: var(--bg); color: var(--text); }
  .layout { display: flex; flex-direction: column; height: 100vh; }
  .topbar {
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 8px 14px; background: var(--panel); border-bottom: 1px solid var(--border); flex-shrink: 0;
  }
  .topbar .left, .topbar .right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .title { font-weight: 700; font-size: 14px; }
  .meta-badge {
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px;
    background: rgba(56, 189, 248, 0.14); border: 1px solid rgba(56, 189, 248, 0.35);
    color: #bae6fd; font-family: ui-monospace, Consolas, monospace;
  }
  .pill {
    display: inline-block; padding: 4px 10px; border-radius: 6px; font-size: 12px;
    color: var(--text); text-decoration: none; background: var(--btn); border: 1px solid var(--border); cursor: pointer;
  }
  .pill:hover { background: #475569; }
  .pill.active { background: var(--btn-active); border-color: var(--accent); font-weight: 600; }
  .main { display: flex; flex: 1; min-height: 0; }
  .viewport { position: relative; flex: 1; min-width: 0; background: radial-gradient(circle at 50% 45%, #1e293b 0%, #0b1120 100%); }
  canvas { display: block; width: 100%; height: 100%; cursor: grab; }
  canvas:active { cursor: grabbing; }
  .hud {
    position: absolute; left: 12px; bottom: 12px; background: rgba(15, 23, 42, 0.78);
    border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; font-size: 11px; color: var(--muted); pointer-events: none;
  }
  .legend {
    position: absolute; right: 12px; top: 12px; background: rgba(15, 23, 42, 0.82);
    border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; font-size: 12px; display: none; gap: 10px; align-items: center;
  }
  .legend.show { display: flex; }
  .swatch { display: inline-block; width: 11px; height: 11px; border-radius: 3px; vertical-align: middle; margin-right: 4px; }
  .sidebar {
    width: 300px; flex-shrink: 0; background: var(--panel); border-left: 1px solid var(--border);
    padding: 12px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px;
  }
  .section { background: rgba(15, 23, 42, 0.55); border: 1px solid var(--border); border-radius: 8px; padding: 10px; }
  .section h3 { margin: 0 0 8px; font-size: 12px; color: var(--muted); font-weight: 600; letter-spacing: 0.03em; }
  .btn-group { display: grid; grid-template-columns: 1fr; gap: 6px; }
  .btn-row { display: flex; flex-wrap: wrap; gap: 6px; }
  .btn {
    border: 1px solid var(--border); background: var(--btn); color: var(--text);
    padding: 6px 9px; border-radius: 6px; font-size: 12px; cursor: pointer; text-align: center;
  }
  .btn:hover { background: #475569; }
  .btn.active { background: var(--btn-active); border-color: var(--accent); font-weight: 600; }
  .cat-item {
    display: flex; align-items: center; justify-content: space-between; font-size: 12px;
    padding: 4px 2px; cursor: pointer; user-select: none;
  }
  .cat-item label { display: flex; align-items: center; gap: 6px; cursor: pointer; }
  .cat-counts { color: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
  .slider-row { display: flex; flex-direction: column; gap: 4px; font-size: 12px; }
  .slider-head { display: flex; justify-content: space-between; color: var(--text); font-variant-numeric: tabular-nums; }
  input[type="range"] { width: 100%; accent-color: var(--accent); }
  .fallback {
    position: absolute; inset: 0; display: none; align-items: center; justify-content: center;
    padding: 32px; text-align: center; background: #0f172a; color: #f8fafc;
  }
  .fallback.show { display: flex; }
  .note { font-size: 11px; color: var(--muted); line-height: 1.45; }
</style>
</head>
<body>
<div class="layout">
  <div class="topbar">
    <div class="left">
      <a class="pill" href="../v09_验收报告.html">← 返回 v0.9 验收报告</a>
      <span class="title" id="titleText">题 __CASE_ID__ · 离线 3D 对比</span>
      <span class="meta-badge" id="metaBadge"></span>
    </div>
    <div class="right" id="caseLinks"></div>
  </div>
  <div class="main">
    <div class="viewport">
      <canvas id="glCanvas"></canvas>
      <div class="legend" id="overlayLegend">
        <span><span class="swatch" style="background:#3b82f6;"></span>我方生成 (pred)</span>
        <span><span class="swatch" style="background:#f97316;"></span>官方参考 (ref)</span>
      </div>
      <div class="hud" id="hudText">左键拖拽：旋转 ｜ 右键 / Shift+左键：平移 ｜ 滚轮：缩放</div>
      <div class="fallback" id="webglFallback">
        <div>
          <h2>当前浏览器不支持 WebGL2</h2>
          <p>请使用新版 Edge / Chrome 打开本页面，或改用桌面软件 BIMvision 打开对应 .ifc 文件。</p>
        </div>
      </div>
    </div>
    <aside class="sidebar">
      <div class="section">
        <h3>对比模式</h3>
        <div class="btn-group">
          <button class="btn active" data-mode="pred" onclick="setMode('pred')">我方模型（按类着色）</button>
          <button class="btn" data-mode="ref" onclick="setMode('ref')">官方参考（按类着色）</button>
          <button class="btn" data-mode="overlay" onclick="setMode('overlay')">红蓝叠加对比（蓝=我方，橙=参考）</button>
        </div>
      </div>

      <div class="section">
        <h3>快捷视角</h3>
        <div class="btn-row">
          <button class="btn" onclick="setView('iso')">等轴测</button>
          <button class="btn" onclick="setView('top')">俯视</button>
          <button class="btn" onclick="setView('front')">正视</button>
          <button class="btn" onclick="setView('side')">侧视</button>
          <button class="btn" onclick="setView('reset')">重置</button>
        </div>
      </div>

      <div class="section">
        <h3>Z 标高实时剖切 &amp; 透明度</h3>
        <div class="slider-row" style="margin-bottom:8px;">
          <div class="slider-head"><span>剖切高度上限 Z</span><span id="clipVal">-</span></div>
          <input id="clipSlider" type="range" min="0" max="100" value="100" oninput="onClipChange(this.value)" />
        </div>
        <div class="slider-row">
          <div class="slider-head"><span>叠加透明度（参考层）</span><span id="alphaVal">45%</span></div>
          <input id="alphaSlider" type="range" min="10" max="100" value="45" oninput="onAlphaChange(this.value)" />
        </div>
      </div>

      <div class="section">
        <h3>8 大类显隐（我方 / 参考 件数）</h3>
        <div class="btn-row" style="margin-bottom:8px;">
          <button class="btn" onclick="filterCats('all')">全选</button>
          <button class="btn" onclick="filterCats('struct')">主体结构</button>
          <button class="btn" onclick="filterCats('arch')">门窗梯栏</button>
        </div>
        <div id="catList"></div>
      </div>

      <div class="note" id="meshStats"></div>
    </aside>
  </div>
</div>

<script>
const MODEL_DATA = __MODEL_DATA__;

function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

function decodeU16Base64(b64) {
  if (!b64) return new Float32Array(0);
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const u16 = new Uint16Array(bytes.buffer);
  const out = new Float32Array(u16.length);
  const bmin = MODEL_DATA.bbox_min;
  const span = [
    Math.max(MODEL_DATA.bbox_max[0] - bmin[0], 1e-3),
    Math.max(MODEL_DATA.bbox_max[1] - bmin[1], 1e-3),
    Math.max(MODEL_DATA.bbox_max[2] - bmin[2], 1e-3),
  ];
  for (let i = 0; i < u16.length; i += 3) {
    out[i]     = bmin[0] + (u16[i]     / 65535.0) * span[0];
    out[i + 1] = bmin[1] + (u16[i + 1] / 65535.0) * span[1];
    out[i + 2] = bmin[2] + (u16[i + 2] / 65535.0) * span[2];
  }
  return out;
}

// 矩阵工具（列主序 4x4）
function mat4Identity() {
  return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
}
function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      o[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
    }
  }
  return o;
}
function mat4Perspective(fovyRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovyRad * 0.5);
  const nf = 1.0 / (near - far);
  return new Float32Array([
    f/aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far+near)*nf, -1,
    0, 0, (2*far*near)*nf, 0
  ]);
}
function vec3Sub(a, b) { return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]; }
function vec3Cross(a, b) { return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }
function vec3Norm(a) {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0]/l, a[1]/l, a[2]/l];
}
function vec3Dot(a, b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
function mat4LookAt(eye, target, up) {
  const z = vec3Norm(vec3Sub(eye, target));
  const x = vec3Norm(vec3Cross(up, z));
  const y = vec3Cross(z, x);
  return new Float32Array([
    x[0], y[0], z[0], 0,
    x[1], y[1], z[1], 0,
    x[2], y[2], z[2], 0,
    -vec3Dot(x, eye), -vec3Dot(y, eye), -vec3Dot(z, eye), 1
  ]);
}

// 渲染 UI 导航与侧边栏
const metaBadgeEl = document.getElementById("metaBadge");
if (metaBadgeEl) {
  const rid = MODEL_DATA.run_id || "-";
  const ts = MODEL_DATA.conversion_generated_at || "-";
  metaBadgeEl.textContent = `批次 ${rid} · 转换 ${ts}`;
}
const caseLinksEl = document.getElementById("caseLinks");
MODEL_DATA.all_case_ids.forEach(cid => {
  const a = document.createElement("a");
  a.className = "pill" + (cid === MODEL_DATA.case_id ? " active" : "");
  a.href = `../${cid}/3d_viewer.html`;
  a.textContent = `题 ${cid}`;
  caseLinksEl.appendChild(a);
});

const visibleCats = {};
MODEL_DATA.cats.forEach(c => { visibleCats[c] = true; });
let viewMode = "pred";
let overlayAlpha = 0.45;
const zMin = MODEL_DATA.bbox_min[2];
const zMax = MODEL_DATA.bbox_max[2];
let clipZ = zMax + 0.5;

const catListEl = document.getElementById("catList");
let predTotalTris = 0, refTotalTris = 0;
const sampledRefCats = [];
MODEL_DATA.cats.forEach(cat => {
  const st = MODEL_DATA.stats[cat];
  predTotalTris += st.pred_kept_tris;
  refTotalTris += st.ref_kept_tris;
  if (st.ref_kept_tris < st.ref_raw_tris) {
    const pct = Math.round((st.ref_kept_tris / st.ref_raw_tris) * 100);
    sampledRefCats.push(`${st.short}(${pct}%)`);
  }
  const row = document.createElement("div");
  row.className = "cat-item";
  row.innerHTML = `
    <label>
      <input type="checkbox" id="chk_${cat}" checked onchange="toggleCat('${cat}', this.checked)" />
      <span class="swatch" style="background:${st.color};"></span>
      <span>${st.short}</span>
    </label>
    <span class="cat-counts">${st.pred_count} / ${st.ref_count}</span>
  `;
  catListEl.appendChild(row);
});

const refNote = sampledRefCats.length > 0
  ? `参考侧超高面数抽样：${sampledRefCats.join("、")}（仅参考侧抽样，我方模型未删减）。`
  : `参考侧同样 100% 全量显示。`;
document.getElementById("meshStats").textContent =
  `已载入三角面：我方 ${predTotalTris.toLocaleString()}（100% 无损全量）｜ 参考 ${refTotalTris.toLocaleString()}。${refNote} 包围盒 Z：${zMin.toFixed(2)} m ~ ${zMax.toFixed(2)} m。`;
document.getElementById("clipVal").textContent = `${zMax.toFixed(2)} m (全部)`;

function setMode(m) {
  viewMode = m;
  document.querySelectorAll("[data-mode]").forEach(b => b.classList.toggle("active", b.dataset.mode === m));
  document.getElementById("overlayLegend").classList.toggle("show", m === "overlay");
  requestRender();
}
function toggleCat(cat, checked) {
  visibleCats[cat] = checked;
  requestRender();
}
function filterCats(kind) {
  const structSet = new Set(["wall", "slab", "column", "beam"]);
  const archSet = new Set(["door", "window", "stair", "railing"]);
  MODEL_DATA.cats.forEach(c => {
    const on = kind === "all" ? true : (kind === "struct" ? structSet.has(c) : archSet.has(c));
    visibleCats[c] = on;
    const el = document.getElementById("chk_" + c);
    if (el) el.checked = on;
  });
  requestRender();
}
function onClipChange(v) {
  const t = Number(v) / 100.0;
  if (t >= 0.999) {
    clipZ = zMax + 0.5;
    document.getElementById("clipVal").textContent = `${zMax.toFixed(2)} m (全部)`;
  } else {
    clipZ = zMin + t * Math.max(zMax - zMin, 0.1);
    document.getElementById("clipVal").textContent = `${clipZ.toFixed(2)} m`;
  }
  requestRender();
}
function onAlphaChange(v) {
  overlayAlpha = Number(v) / 100.0;
  document.getElementById("alphaVal").textContent = `${v}%`;
  requestRender();
}

// 相机初始化
const bmin = MODEL_DATA.bbox_min;
const bmax = MODEL_DATA.bbox_max;
const center0 = [(bmin[0]+bmax[0])*0.5, (bmin[1]+bmax[1])*0.5, (bmin[2]+bmax[2])*0.5];
const radius0 = Math.max(
  Math.hypot(bmax[0]-bmin[0], bmax[1]-bmin[1], bmax[2]-bmin[2]) * 0.5,
  1.0
);

let cam = {
  target: [...center0],
  yaw: -Math.PI * 0.25,
  pitch: 0.52,
  dist: radius0 * 2.25,
};

function setView(preset) {
  if (preset === "iso" || preset === "reset") {
    cam.target = [...center0];
    cam.yaw = -Math.PI * 0.25;
    cam.pitch = 0.52;
    cam.dist = radius0 * 2.25;
  } else if (preset === "top") {
    cam.target = [...center0];
    cam.yaw = 0;
    cam.pitch = 1.54;
    cam.dist = radius0 * 2.15;
  } else if (preset === "front") {
    cam.target = [...center0];
    cam.yaw = -Math.PI * 0.5;
    cam.pitch = 0.04;
    cam.dist = radius0 * 2.1;
  } else if (preset === "side") {
    cam.target = [...center0];
    cam.yaw = 0;
    cam.pitch = 0.04;
    cam.dist = radius0 * 2.1;
  }
  requestRender();
}

// 初始化 WebGL2
const canvas = document.getElementById("glCanvas");
const gl = canvas.getContext("webgl2", { antialias: true, alpha: false });
if (!gl) {
  document.getElementById("webglFallback").classList.add("show");
}

let program = null;
let gpuMeshes = { pred: {}, ref: {} };
let gridVao = null, gridCount = 0;
let uLoc = {};
let renderQueued = false;

function requestRender() {
  if (!gl || renderQueued) return;
  renderQueued = true;
  requestAnimationFrame(() => {
    renderQueued = false;
    draw();
  });
}

if (gl) {
  const vsSrc = `#version 300 es
    precision highp float;
    layout(location = 0) in vec3 aPos;
    uniform mat4 uMVP;
    out vec3 vWorldPos;
    void main() {
      vWorldPos = aPos;
      gl_Position = uMVP * vec4(aPos, 1.0);
    }
  `;
  const fsSrc = `#version 300 es
    precision highp float;
    in vec3 vWorldPos;
    uniform vec3 uColor;
    uniform float uAlpha;
    uniform float uClipZ;
    uniform int uUnlit;
    out vec4 fragColor;
    void main() {
      if (uUnlit == 0 && vWorldPos.z > uClipZ) discard;
      if (uUnlit == 1) {
        fragColor = vec4(uColor, uAlpha);
        return;
      }
      vec3 dx = dFdx(vWorldPos);
      vec3 dy = dFdy(vWorldPos);
      vec3 n = normalize(cross(dx, dy));
      vec3 light1 = normalize(vec3(0.55, 0.45, 0.85));
      vec3 light2 = normalize(vec3(-0.6, -0.35, 0.4));
      float d1 = abs(dot(n, light1));
      float d2 = abs(dot(n, light2));
      float shade = 0.34 + 0.50 * d1 + 0.22 * d2;
      fragColor = vec4(uColor * shade, uAlpha);
    }
  `;

  function compile(type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      console.error(gl.getShaderInfoLog(sh));
      throw new Error("Shader compile failed");
    }
    return sh;
  }

  program = gl.createProgram();
  gl.attachShader(program, compile(gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(program));
  }
  uLoc = {
    mvp: gl.getUniformLocation(program, "uMVP"),
    color: gl.getUniformLocation(program, "uColor"),
    alpha: gl.getUniformLocation(program, "uAlpha"),
    clipZ: gl.getUniformLocation(program, "uClipZ"),
    unlit: gl.getUniformLocation(program, "uUnlit"),
  };

  // 上传 8 类网格到 GPU
  ["pred", "ref"].forEach(side => {
    MODEL_DATA.cats.forEach(cat => {
      const verts = decodeU16Base64(MODEL_DATA.buffers[side][cat]);
      if (verts.length === 0) return;
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      gpuMeshes[side][cat] = { vao, count: verts.length / 3 };
    });
  });

  // 地面参考网格 + XYZ 坐标轴
  const gridVerts = [];
  const gHalf = Math.ceil(radius0 * 1.6 / 5) * 5;
  const gStep = gHalf > 40 ? 10 : 5;
  const gz = zMin - 0.02;
  for (let i = -gHalf; i <= gHalf; i += gStep) {
    gridVerts.push(center0[0]+i, center0[1]-gHalf, gz, center0[0]+i, center0[1]+gHalf, gz);
    gridVerts.push(center0[0]-gHalf, center0[1]+i, gz, center0[0]+gHalf, center0[1]+i, gz);
  }
  gridVao = gl.createVertexArray();
  gl.bindVertexArray(gridVao);
  const gbuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, gbuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(gridVerts), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  gridCount = gridVerts.length / 3;
  gl.bindVertexArray(null);

  // 鼠标交互
  let dragging = false, panMode = false, lastX = 0, lastY = 0;
  canvas.addEventListener("contextmenu", e => e.preventDefault());
  canvas.addEventListener("mousedown", e => {
    dragging = true;
    panMode = (e.button === 2 || e.button === 1 || e.shiftKey);
    lastX = e.clientX;
    lastY = e.clientY;
  });
  window.addEventListener("mouseup", () => { dragging = false; });
  window.addEventListener("mousemove", e => {
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    if (!panMode) {
      cam.yaw -= dx * 0.007;
      cam.pitch = Math.max(-1.52, Math.min(1.55, cam.pitch + dy * 0.007));
    } else {
      const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
      const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
      const eye = [cam.target[0]+cam.dist*cp*cy, cam.target[1]+cam.dist*cp*sy, cam.target[2]+cam.dist*sp];
      const fwd = vec3Norm(vec3Sub(cam.target, eye));
      const right = vec3Norm(vec3Cross(fwd, [0, 0, 1]));
      const up = vec3Norm(vec3Cross(right, fwd));
      const scale = cam.dist * 0.0014;
      cam.target[0] += (-dx * right[0] + dy * up[0]) * scale;
      cam.target[1] += (-dx * right[1] + dy * up[1]) * scale;
      cam.target[2] += (-dx * right[2] + dy * up[2]) * scale;
    }
    requestRender();
  });
  canvas.addEventListener("wheel", e => {
    e.preventDefault();
    const factor = e.deltaY > 0 ? 1.12 : 0.89;
    cam.dist = Math.max(radius0 * 0.15, Math.min(radius0 * 12.0, cam.dist * factor));
    requestRender();
  }, { passive: false });

  window.addEventListener("resize", requestRender);
  requestRender();
}

function draw() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
  const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  gl.viewport(0, 0, w, h);
  gl.clearColor(0.055, 0.085, 0.145, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);
  gl.depthMask(true);
  gl.disable(gl.BLEND);

  const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
  const eye = [
    cam.target[0] + cam.dist * cp * cy,
    cam.target[1] + cam.dist * cp * sy,
    cam.target[2] + cam.dist * sp,
  ];
  const proj = mat4Perspective(45 * Math.PI / 180, w / h, Math.max(0.05, radius0 * 0.01), radius0 * 30.0);
  const view = mat4LookAt(eye, cam.target, [0, 0, 1]);
  const mvp = mat4Mul(proj, view);

  gl.useProgram(program);
  gl.uniformMatrix4fv(uLoc.mvp, false, mvp);
  gl.uniform1f(uLoc.clipZ, clipZ);

  // 地面网格
  gl.uniform1i(uLoc.unlit, 1);
  gl.uniform3f(uLoc.color, 0.22, 0.29, 0.40);
  gl.uniform1f(uLoc.alpha, 1.0);
  gl.bindVertexArray(gridVao);
  gl.drawArrays(gl.LINES, 0, gridCount);

  gl.uniform1i(uLoc.unlit, 0);

  if (viewMode === "pred" || viewMode === "ref") {
    gl.uniform1f(uLoc.alpha, 1.0);
    MODEL_DATA.cats.forEach(cat => {
      if (!visibleCats[cat]) return;
      const m = gpuMeshes[viewMode][cat];
      if (!m) return;
      const rgb = hexToRgb(MODEL_DATA.stats[cat].color);
      gl.uniform3f(uLoc.color, rgb[0], rgb[1], rgb[2]);
      gl.bindVertexArray(m.vao);
      gl.drawArrays(gl.TRIANGLES, 0, m.count);
    });
  } else {
    // 叠加模式：先画不透明我方模型（蓝）
    gl.uniform3f(uLoc.color, 0.23, 0.51, 0.96);
    gl.uniform1f(uLoc.alpha, 1.0);
    MODEL_DATA.cats.forEach(cat => {
      if (!visibleCats[cat]) return;
      const m = gpuMeshes.pred[cat];
      if (!m) return;
      gl.bindVertexArray(m.vao);
      gl.drawArrays(gl.TRIANGLES, 0, m.count);
    });
    // 再半透明叠加官方参考（橙）
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    gl.uniform3f(uLoc.color, 0.97, 0.45, 0.09);
    gl.uniform1f(uLoc.alpha, overlayAlpha);
    MODEL_DATA.cats.forEach(cat => {
      if (!visibleCats[cat]) return;
      const m = gpuMeshes.ref[cat];
      if (!m) return;
      gl.bindVertexArray(m.vao);
      gl.drawArrays(gl.TRIANGLES, 0, m.count);
    });
    gl.depthMask(true);
    gl.disable(gl.BLEND);
  }
  gl.bindVertexArray(null);
}
</script>
</body>
</html>
"""


def render_3d_viewers(out_root: str | Path, pack_dir: str | Path, case_ids: list[str] | None = None) -> list[Path]:
    root = resolve_latest_run_dir(out_root)
    pack = Path(pack_dir).resolve()
    run_meta = read_conversion_metadata(root)
    print(
        f"[3d_viewer] 自动锁定最新转换批次：{root} | "
        f"run_id={run_meta['run_id']} | conversion_generated_at={run_meta['generated_at'] or '-'}"
    )

    if case_ids is None:
        batch_path = root / "batch_v01_summary.json"
        if batch_path.exists():
            batch = json.loads(batch_path.read_text(encoding="utf-8"))
            case_ids = [r["case_id"] for r in batch["cases"]]
        else:
            case_ids = sorted(p.name for p in root.iterdir() if p.is_dir() and (p / f"{p.name}.ifc").exists())

    outputs: list[Path] = []
    for cid in case_ids:
        pred_ifc = root / cid / f"{cid}.ifc"
        ref_ifc = pack / cid / "reference.ifc"
        if not pred_ifc.exists():
            raise FileNotFoundError(f"缺少生成 IFC：{pred_ifc}")
        if not ref_ifc.exists():
            raise FileNotFoundError(f"缺少参考 IFC：{ref_ifc}")

        payload = _build_case_payload(cid, pred_ifc, ref_ifc, case_ids)
        data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
        html = (
            HTML_TEMPLATE
            .replace("__CASE_ID__", cid)
            .replace("__MODEL_DATA__", data_json)
        )
        out_html = root / cid / "3d_viewer.html"
        out_html.write_text(html, encoding="utf-8")
        size_mb = out_html.stat().st_size / (1024 * 1024)
        print(f"[{cid}] 已生成离线 3D 查看器：{out_html} ({size_mb:.2f} MB)")
        outputs.append(out_html)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="生成零外网离线交互式 WebGL2 3D IFC 对比查看器")
    parser.add_argument("--out-root", type=Path, default=Path(r"D:\开发003\artifacts\sample"))
    parser.add_argument("--pack-dir", type=Path, default=Path(r"D:\开发003\data\sample"))
    parser.add_argument("--cases", nargs="*", default=None, help="可选指定题号列表，如 001 002")
    args = parser.parse_args()
    render_3d_viewers(args.out_root, args.pack_dir, args.cases)


if __name__ == "__main__":
    main()
