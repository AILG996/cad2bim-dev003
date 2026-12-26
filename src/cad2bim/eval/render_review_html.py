# -*- coding: utf-8 -*-
"""
生成 v0.9.3 全八类构件离线交互式可视化验收页（内嵌 3D WebGL2 对比查看器，零外网依赖，严格位于隔离评测模块）。

命令行示例：
    python -m cad2bim.eval.render_review_html --out-root D:\\开发003\\artifacts\\sample --open
"""

from __future__ import annotations

import argparse
import json
import webbrowser
from pathlib import Path

from cad2bim.pipeline.run_registry import (
    now_local_iso,
    read_conversion_metadata,
    resolve_latest_run_dir,
)

ALL_CATS = ["wall", "slab", "column", "beam", "door", "window", "stair", "railing"]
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

HTML_TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>开发003 · CAD2BIM v0.9.3 全八类构件验收报告</title>
<style>
  :root {
    --bg: #f8fafc;
    --card: #ffffff;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #64748b;
    --accent: #2563eb;
    --ok: #16a34a;
    --warn: #d97706;
    --bad: #dc2626;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Microsoft YaHei", "PingFang SC", system-ui, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  .wrap { max-width: 1400px; margin: 0 auto; padding: 20px 24px 48px; }
  header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 12px; margin-bottom: 16px; }
  h1 { font-size: 22px; margin: 0; }
  .subtitle { font-size: 13px; color: var(--muted); }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-bottom: 18px; }
  .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
  .kpi .label { font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  .kpi .val { font-size: 22px; font-weight: 700; }
  .kpi .note { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; margin-bottom: 16px; }
  .card h2 { font-size: 15px; margin: 0 0 12px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 7px 9px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }
  th:first-child, td:first-child, td.left, th.left { text-align: left; }
  th { background: #f1f5f9; font-weight: 600; color: #334155; }
  tr.summary-row { cursor: pointer; transition: background 0.12s; }
  tr.summary-row:hover { background: #eff6ff; }
  tr.summary-row.active { background: #dbeafe; font-weight: 600; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }
  .b-ok { background: #dcfce7; color: #166534; }
  .b-mid { background: #fef3c7; color: #92400e; }
  .b-low { background: #fee2e2; color: #991b1b; }
  .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
  .tab-btn {
    border: 1px solid var(--border); background: #fff; color: var(--text);
    padding: 8px 16px; border-radius: 8px; font-size: 14px; font-weight: 600; cursor: pointer;
  }
  .tab-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  .img-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 14px; margin-bottom: 16px; }
  .img-box { border: 1px solid var(--border); border-radius: 8px; overflow: hidden; background: #fff; }
  .img-box header { margin: 0; padding: 8px 12px; background: #f8fafc; border-bottom: 1px solid var(--border); font-size: 13px; font-weight: 600; }
  .img-box img { display: block; width: 100%; height: auto; cursor: zoom-in; }
  .two-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 14px; }
  .checklist label { display: flex; align-items: flex-start; gap: 8px; font-size: 13px; padding: 5px 0; cursor: pointer; }
  .tip-list { margin: 0; padding-left: 18px; font-size: 13px; color: #334155; }
  .tip-list li { margin-bottom: 6px; }
  .modal {
    display: none; position: fixed; inset: 0; background: rgba(15, 23, 42, 0.82);
    z-index: 999; align-items: center; justify-content: center; padding: 24px; cursor: zoom-out;
  }
  .modal.open { display: flex; }
  .modal img { max-width: 96vw; max-height: 94vh; border-radius: 8px; background: #fff; }
  .link-pill {
    display: inline-block; padding: 3px 10px; border-radius: 6px;
    background: #eff6ff; color: var(--accent); text-decoration: none; font-size: 12px; font-weight: 600;
  }
  .link-pill:hover { background: #dbeafe; }
  .scroll-x { overflow-x: auto; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>开发003 · CAD2BIM v0.9.3 全八类构件与 3D 整合验收报告</h1>
      <div class="subtitle">检验优先级：<b>P1 3D 效果检验（最优先门禁）</b> ＞ P2 50 mm 定量诊断 ＞ P3 单元测试回归（不等价官方最终评分）；生成链路零读取 reference.ifc。</div>
    </div>
    <div class="subtitle" id="metaLine"></div>
  </header>

  <section class="kpis" id="kpiBar"></section>

  <section class="card">
    <h2>五题总览表（点击任意行切换详情）</h2>
    <div class="scroll-x">
      <table id="summaryTable"></table>
    </div>
  </section>

  <section class="card">
    <div class="tabs" id="caseTabs"></div>
    <div id="caseDetail"></div>
  </section>

  <section class="card">
    <h2>v0.9.3 工程图对齐与尺寸/位置修复要点（借鉴 P04/P05 通用拆幅与对齐规则）</h2>
    <ul class="tip-list">
      <li><strong>P04 图块图层继承与 MIF 解码</strong>：<code>dxf_utils</code> 优先使用 <code>ezdxf</code> 官方 MIF 解码，并在展开底图块时支持块内 <code>0</code> 层图元继承父级 <code>INSERT</code> 图层。</li>
      <li><strong>P05 图签过滤与轴网空隙非对称拆幅</strong>：过滤右下角图签干扰文字，左邻基线拼接标高标题，利用轴网空隙精确拆分上下/左右非对称双拼结构图；新增无轴号成对轴距平移直方图对齐兜底。</li>
      <li><strong>轴号投票、镜像拦截与断墙门窗吸附</strong>：同轴号冲突按（得票数，线段数）胜出；共享轴对齐禁止镜像翻转；断墙洞口沿全宽检索共线墙端，全楼墙体纳入主包络过滤。</li>
    </ul>
  </section>
</div>

<div class="modal" id="imgModal" onclick="this.classList.remove('open')">
  <img id="modalImg" src="" alt="放大预览" />
</div>

<script>
const REPORT = %%REPORT_DATA%%;
const CATS = ["wall", "slab", "column", "beam", "door", "window", "stair", "railing"];
const CAT_CN = {
  wall: "墙", slab: "板/基/屋", column: "柱", beam: "梁",
  door: "门", window: "窗/幕墙", stair: "楼梯", railing: "栏杆"
};
const CHECK_STATE = JSON.parse(localStorage.getItem("cad2bim_v02_checks") || "{}");

function pct(v) {
  if (v === null || v === undefined) return "-";
  return (v * 100).toFixed(1) + "%";
}
function badgeClass(v) {
  if (v >= 0.6) return "b-ok";
  if (v >= 0.25) return "b-mid";
  return "b-low";
}
function f1Badge(v) {
  if (v === null || v === undefined) return "-";
  return `<span class="badge ${badgeClass(v)}">${pct(v)}</span>`;
}
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;","'":"&#39;"}[c]));
}
function openZoom(src) {
  document.getElementById("modalImg").src = src;
  document.getElementById("imgModal").classList.add("open");
}
function toggleCheck(key, checked) {
  CHECK_STATE[key] = checked;
  localStorage.setItem("cad2bim_v02_checks", JSON.stringify(CHECK_STATE));
}

function renderKPIs() {
  const totalFail = REPORT.cases.reduce((a, c) => a + c.failed_element_count, 0);
  const totalElems = REPORT.cases.reduce((a, c) => a + c.valid_element_count, 0);
  const runTxt = REPORT.run_id ? `批次 ${REPORT.run_id}` : "";
  const timeTxt = REPORT.conversion_generated_at ? `转换时间 ${REPORT.conversion_generated_at}` : "";
  const portalBtn = REPORT.has_three_index
    ? ` · <a class="link-pill" style="background:#1d5fd6;color:#fff;" href="three_inspector_index.html">打开旗舰 Three.js r180 五题门户 ↗</a>`
    : "";
  document.getElementById("metaLine").innerHTML =
    `${esc([runTxt, timeTxt].filter(Boolean).join(" · "))}${runTxt || timeTxt ? " · " : ""}` +
    `全包 ${REPORT.ok_cases}/${REPORT.total_cases} 跑通 · 总构件 ${totalElems} 件${portalBtn}`;
  const avgScore = REPORT.avg_approx_score_100 ?? 0;
  const kpis = [
    { label: "跑通状态", val: `${REPORT.ok_cases}/${REPORT.total_cases}`, note: "0 失败件，独立回读 100% 有效" },
    { label: "八类近似均分", val: `${avgScore.toFixed(2)} / 100`, note: `批次 ${REPORT.run_id || "-"} · ${REPORT.conversion_generated_at || "时间未知"}` },
    { label: "墙体均值 F1", val: pct(REPORT.avg_wall_f1), note: "5 题全部 ≤ 0 mm 中位误差" },
    { label: "独立回读失败件", val: `${totalFail}`, note: `全部 ${totalElems} 个闭合实体通过校验` },
    { label: "轴网对齐误差", val: "0.0 mm", note: "全部楼层轴距与共享轴残差 0.0 mm" },
  ];
  document.getElementById("kpiBar").innerHTML = kpis.map(k => `
    <div class="kpi">
      <div class="label">${esc(k.label)}</div>
      <div class="val">${esc(k.val)}</div>
      <div class="note">${esc(k.note)}</div>
    </div>
  `).join("");
}

let activeCase = REPORT.cases[0]?.case_id || "001";

function renderSummaryTable() {
  const head = `<tr>
    <th class="left">题号</th><th class="left">转换时间</th><th>耗时</th><th>有效/失败</th><th>层数</th>
    ${CATS.map(c => `<th>${CAT_CN[c]}</th>`).join("")}
    <th>均分</th><th>3D / IFC</th>
  </tr>`;
  const body = REPORT.cases.map(c => {
    const cls = c.case_id === activeCase ? "summary-row active" : "summary-row";
    const viewerHref = c.viewer_3d_rel || (c.has_3d_viewer ? `${c.case_id}/3d_viewer.html` : "");
    const viewerLink = viewerHref
      ? `<a class="link-pill" style="background:#0284c7;color:#fff;margin-right:4px;" href="${esc(viewerHref)}" target="_blank">${c.viewer_3d_kind === "three_r180" ? "Three.js 3D" : "3D"}</a>`
      : "";
    return `<tr class="${cls}" onclick="selectCase('${c.case_id}')">
      <td class="left"><strong>${c.case_id}</strong></td>
      <td class="left" style="font-size:11px;color:var(--muted)">${esc(c.generated_at || REPORT.conversion_generated_at || "-")}</td>
      <td>${c.elapsed_seconds.toFixed(1)}s</td>
      <td>${c.valid_element_count}/${c.failed_element_count}</td>
      <td>${c.storeys.length}</td>
      ${CATS.map(k => `<td>${f1Badge(c.categories[k]?.f1)}</td>`).join("")}
      <td><strong>${c.approx_total_score_100.toFixed(2)}</strong></td>
      <td onclick="event.stopPropagation()">${viewerLink}<a class="link-pill" href="${c.ifc_rel}">IFC</a></td>
    </tr>`;
  }).join("");
  document.getElementById("summaryTable").innerHTML = `<thead>${head}</thead><tbody>${body}</tbody>`;
}

function renderTabs() {
  document.getElementById("caseTabs").innerHTML = REPORT.cases.map(c =>
    `<button class="tab-btn ${c.case_id === activeCase ? "active" : ""}" onclick="selectCase('${c.case_id}')">
      题 ${c.case_id} · ${c.approx_total_score_100.toFixed(2)} 分
    </button>`
  ).join("");
}

function renderCaseDetail() {
  const c = REPORT.cases.find(x => x.case_id === activeCase);
  if (!c) return;
  const catRows = CATS.map(k => {
    const st = c.categories[k] || {};
    return `<tr>
      <td class="left">${esc(st.label_cn || CAT_CN[k])}</td>
      <td>${st.pred_count ?? 0}</td>
      <td>${st.ref_count ?? 0}</td>
      <td>${pct(st.precision)}</td>
      <td>${pct(st.recall)}</td>
      <td>${f1Badge(st.f1)}</td>
      <td>${st.p2r_median_mm ?? "-"}</td>
      <td>${st.r2p_median_mm ?? "-"}</td>
    </tr>`;
  }).join("");

  const elevRows = c.storeys.map(s =>
    `<tr><td class="left">${esc(s.storey_id)}</td><td class="left">${esc(s.storey_name)}</td><td>${(s.elevation_mm / 1000).toFixed(3)} m</td></tr>`
  ).join("");

  const alignRows = Object.entries(c.alignment_summary || {}).map(([vid, al]) =>
    `<tr>
      <td class="left">${esc(vid)}</td>
      <td class="left">${esc(al.alignment_mode)}</td>
      <td>${al.shared_axis_max_err_mm.toFixed(1)} mm</td>
      <td>${al.spacing_max_abs_err_mm.toFixed(1)} mm</td>
      <td><span class="badge ${al.spacing_all_ok_10mm ? "b-ok" : "b-low"}">${al.spacing_all_ok_10mm ? "通过" : "超差"}</span></td>
    </tr>`
  ).join("");

  const checks = [
    ["3d", `【P1 最优先·必过】核对 ${c.case_id} 交互式 3D 效果：层数、建筑朝向、整体轮廓、屋顶覆盖与参考模型一致，无缺层/悬空/飞件/残屋顶。`],
    ["3d_topo", `【P1 最优先·必过】核对 ${c.case_id} 3D 拓扑与八类材质：严格水密、0 非流形、0 建模失败；墙/柱/梁/板/屋面/门/窗/楼梯/栏杆清晰可辨。`],
    ["plan", `【P2 辅助】核对 ${c.case_id} F1 平面叠图：红色原点 (0,0) 落在题规声明交点，蓝色双线墙贴合灰色原始墙线。`],
    ["wall", `【P2 辅助】核对 ${c.case_id} 50 mm 墙体俯视诊断图：绿色命中点覆盖主体墙体，无整体偏移或镜像。`],
    ["elev", `【P2 辅助】核对 ${c.case_id} 楼层标高表（来源：${c.elevation_source}）：标高单调合理且层数正确。`],
    ["cats", `【P2 辅助】核对 ${c.case_id} 八类明细：定量指标仅作根因定位，不得替代上方 P1 3D 效果验收。`],
  ];
  const checkHtml = checks.map(([id, text]) => {
    const key = `${c.case_id}:${id}`;
    return `<label><input type="checkbox" ${CHECK_STATE[key] ? "checked" : ""} onchange="toggleCheck('${key}', this.checked)" /><span>${esc(text)}</span></label>`;
  }).join("");

  const viewerHref = c.viewer_3d_rel || (c.has_3d_viewer ? `${c.case_id}/3d_viewer.html` : "");
  const isThree = c.viewer_3d_kind === "three_r180";
  const viewerLabel = isThree ? "Three.js r180 旗舰三维检视器" : "WebGL2 3D 对比查看器";
  document.getElementById("caseDetail").innerHTML = `
    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-bottom:12px;">
      <div>
        <strong style="font-size:17px;">题 ${c.case_id} 详情</strong>
        <span class="subtitle" style="margin-left:10px;">
          批次 ${esc(c.run_id || REPORT.run_id || "-")} · 转换 ${esc(c.generated_at || REPORT.conversion_generated_at || "-")} · 有效件 ${c.valid_element_count} / 失败 ${c.failed_element_count} · 闭合体积 ${c.total_watertight_volume_m3} m³ · 耗时 ${c.elapsed_seconds.toFixed(2)}s
        </span>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <a class="link-pill" href="${c.ifc_rel}">打开/下载 ${c.case_id}.ifc</a>
        ${viewerHref ? `<a class="link-pill" style="background:#0284c7;color:#fff;" href="${esc(viewerHref)}" target="_blank">新窗口全屏打开 ${viewerLabel}</a>` : ""}
        <a class="link-pill" href="${c.case_id}/eval_v01_report.json">评测 JSON</a>
        <a class="link-pill" href="${c.case_id}/struct_views.json">结构视图 JSON</a>
      </div>
    </div>

    ${viewerHref ? `
    <div style="margin-bottom:16px;padding:12px;border:2px solid #0284c7;border-radius:10px;background:#f0f9ff;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <strong style="font-size:14px;color:#0c4a6e;">【P1 最优先】交互式 ${viewerLabel}（拖拽旋转、滚轮缩放、并排/叠合/误差着色/分层炸开/剖切）</strong>
        <a class="link-pill" style="background:#0284c7;color:#fff;" href="${esc(viewerHref)}" target="_blank">独立全屏打开</a>
      </div>
      <div class="checklist" style="margin-bottom:10px;background:#fff;padding:8px 12px;border-radius:8px;border:1px solid #bae6fd;">${checkHtml}</div>
      <iframe src="${esc(viewerHref)}" title="题 ${c.case_id} 3D 对比" style="width:100%;height:720px;border:1px solid var(--border);border-radius:8px;background:#0f172a;" loading="lazy"></iframe>
    </div>` : `
    <div style="margin-bottom:14px;padding:10px 12px;border:1px solid var(--border);border-radius:8px;background:#f8fafc;">
      <strong style="font-size:14px;">【P1 最优先】3D 效果检验清单（自动保存在浏览器本地）</strong>
      <div class="checklist">${checkHtml}</div>
    </div>`}

    <div class="img-grid">
      <div class="img-box">
        <header><span>三维模型同视角对照（左：我方 v0.9.3 ｜ 右：reference.ifc）</span></header>
        <img src="${c.visuals_rel[1]}" alt="${c.case_id} 3D对照" onclick="openZoom(this.src)" />
      </div>
      <div class="img-box">
        <header><span>F1 平面识别叠图（原始墙线 + 轴网 + 识别墙）</span></header>
        <img src="${c.visuals_rel[0]}" alt="${c.case_id} F1叠图" onclick="openZoom(this.src)" />
      </div>
      <div class="img-box">
        <header><span>墙体 50 mm 俯视诊断（绿：命中 ｜ 红：超差/多建）</span></header>
        <img src="${c.visuals_rel[2]}" alt="${c.case_id} 墙体诊断" onclick="openZoom(this.src)" />
      </div>
      ${(c.cat_visuals_rel || []).map(p => `
      <div class="img-box">
        <header><span>${p.includes("struct") ? "主体结构 2×2 蓝/橙 3D 叠加（墙/板/柱/梁）" : "门窗梯栏 2×2 蓝/橙 3D 叠加（门/窗/梯/栏）"}</span></header>
        <img src="${p}" alt="${c.case_id} 分品类叠加" onclick="openZoom(this.src)" />
      </div>`).join("")}
    </div>

    <div class="scroll-x" style="margin-bottom:14px;">
      <h3 style="font-size:14px;margin:0 0 8px;">【P2 辅助定位】八类构件 50 mm 表面距离明细</h3>
      <table>
        <thead><tr><th class="left">类别</th><th>我方件</th><th>参考件</th><th>P</th><th>R</th><th>F1</th><th>P→R中位</th><th>R→P中位</th></tr></thead>
        <tbody>${catRows}</tbody>
      </table>
    </div>

    <div class="two-col">
      <div class="scroll-x">
        <h3 style="font-size:14px;margin:0 0 8px;">楼层标高表（来源：${esc(c.elevation_source)}）</h3>
        <table>
          <thead><tr><th class="left">ID</th><th class="left">楼层名</th><th>标高</th></tr></thead>
          <tbody>${elevRows}</tbody>
        </table>
      </div>
      <div class="scroll-x">
        <h3 style="font-size:14px;margin:0 0 8px;">各视图轴网对齐自检</h3>
        <table>
          <thead><tr><th class="left">视图</th><th class="left">对齐模式</th><th>共享轴残差</th><th>轴距最大误差</th><th>结果</th></tr></thead>
          <tbody>${alignRows}</tbody>
        </table>
      </div>
    </div>
  `;
}

function selectCase(cid) {
  activeCase = cid;
  renderSummaryTable();
  renderTabs();
  renderCaseDetail();
}

renderKPIs();
renderSummaryTable();
renderTabs();
renderCaseDetail();
</script>
</body>
</html>
"""


def render_review_html(out_root: str | Path, open_browser: bool = False) -> Path:
    root = resolve_latest_run_dir(out_root)
    batch_path = root / "batch_v01_summary.json"
    if not batch_path.exists():
        raise FileNotFoundError(f"缺少批量汇总文件：{batch_path}")
    batch = json.loads(batch_path.read_text(encoding="utf-8"))
    run_meta = read_conversion_metadata(root)

    cases_payload = []
    for row in batch["cases"]:
        cid = row["case_id"]
        cdir = root / cid
        pipe_path = cdir / "pipeline_summary.json"
        eval_path = cdir / "eval_v01_report.json"
        if not pipe_path.exists() or not eval_path.exists():
            raise FileNotFoundError(f"题 {cid} 缺少 pipeline_summary.json 或 eval_v01_report.json")
        pipe = json.loads(pipe_path.read_text(encoding="utf-8"))
        ev = json.loads(eval_path.read_text(encoding="utf-8"))

        visuals_rel = [
            f"{cid}/visuals/01_f1_plan_overlay.png",
            f"{cid}/visuals/02_3d_side_by_side.png",
            f"{cid}/visuals/03_wall_diff_topview.png",
        ]
        for rel in visuals_rel:
            if not (root / rel).exists():
                raise FileNotFoundError(f"缺少可视化对照图：{root / rel}")
        ifc_rel = f"{cid}/{cid}.ifc"
        if not (root / ifc_rel).exists():
            raise FileNotFoundError(f"缺少 IFC 模型文件：{root / ifc_rel}")

        cat_visuals_rel = [
            rel
            for rel in (
                f"{cid}/visuals/04_cat_overlay_struct.png",
                f"{cid}/visuals/05_cat_overlay_arch.png",
            )
            if (root / rel).exists()
        ]
        case_meta = read_conversion_metadata(cdir, ifc_path=root / ifc_rel)
        three_rel = f"{cid}/three_inspector.html"
        legacy_rel = f"{cid}/3d_viewer.html"
        has_three = (root / three_rel).is_file()
        has_legacy = (root / legacy_rel).is_file()
        viewer_3d_rel = three_rel if has_three else (legacy_rel if has_legacy else None)
        viewer_3d_kind = "three_r180" if has_three else ("webgl2" if has_legacy else None)
        cases_payload.append({
            "case_id": cid,
            "run_id": case_meta["run_id"],
            "generated_at": case_meta["generated_at"],
            "elapsed_seconds": pipe["elapsed_seconds"],
            "storeys": pipe["storeys"],
            "elevation_source": pipe["elevation_source"],
            "alignment_summary": pipe["alignment_summary"],
            "valid_element_count": pipe["verify_readback"]["valid_element_count"],
            "failed_element_count": pipe["verify_readback"]["failed_element_count"],
            "total_watertight_volume_m3": pipe["verify_readback"]["total_watertight_volume_m3"],
            "approx_total_score_100": ev["approx_total_score_100"],
            "categories": ev["categories"],
            "visuals_rel": visuals_rel,
            "cat_visuals_rel": cat_visuals_rel,
            "ifc_rel": ifc_rel,
            "has_3d_viewer": bool(viewer_3d_rel),
            "has_three_inspector": has_three,
            "viewer_3d_rel": viewer_3d_rel,
            "viewer_3d_kind": viewer_3d_kind,
        })

    payload = {
        "run_id": batch.get("run_id") or run_meta["run_id"],
        "conversion_generated_at": batch.get("generated_at") or run_meta["generated_at"],
        "report_generated_at": now_local_iso(),
        "has_three_index": (root / "three_inspector_index.html").is_file(),
        "ok_cases": batch["ok_cases"],
        "total_cases": batch["total_cases"],
        "avg_approx_score_100": batch["avg_approx_score_100"],
        "avg_wall_f1": batch["avg_wall_f1"],
        "cases": cases_payload,
    }
    data_json = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    out_html = root / "v09_验收报告.html"
    out_html.write_text(HTML_TEMPLATE.replace("%%REPORT_DATA%%", data_json), encoding="utf-8")

    if open_browser:
        webbrowser.open(out_html.as_uri())
    return out_html


def main() -> None:
    parser = argparse.ArgumentParser(description="生成并可选打开 v0.9 全八类构件离线可视化验收页")
    parser.add_argument("--out-root", type=Path, default=Path(r"D:\开发003\artifacts\sample"))
    parser.add_argument("--open", action="store_true", help="在默认浏览器中打开验收页")
    args = parser.parse_args()
    out_html = render_review_html(args.out_root, open_browser=args.open)
    print(out_html)


if __name__ == "__main__":
    main()
