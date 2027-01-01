# 反重力线（Antigravity 端到端自动建模主链路）目录总览

> 本文件仅做逻辑分区导航，**未改动 `src/cad2bim/`、`tests/`、`showcase/` 或 `反重力工作成品区/` 原始路径**，以保证 Python 导入、离线相对路径 HTML 与测试套件完整可用。

## 1. 定位与当前状态

- **职责**：面向 2D CAD（建筑 + 结构 DXF）的端到端全自动 IFC4 闭合实体建模主链路、多题批跑与本地隔离评测展示。
- **稳定基线**：`v0.9.3`（公开五题 `001`–`005` 跑通 `5/5`，21,253 有效 / 0 失败；本地 50 mm 双向近似 F1 均分 `65.64`，**不等价于官方最终评分**）。
- **最新进展**：2026-12-23 已将 `pipeline_v01.py` 的部分公共逻辑拆出到 `src/cad2bim/pipeline/` 子包（工作区未提交重构）。

## 2. 源码归属（`src/cad2bim/`）

| 类别 | 路径 |
| :--- | :--- |
| 端到端入口 | `pipeline_v01.py`、`batch_v01.py` |
| 主链路子包（2026-12-23 拆分） | `pipeline/`（`__init__.py`、`context.py`、`decisions_apply.py`、`geometry_utils.py`、`reporting.py`） |
| 视图与分幅（`views/`） | `dxf_utils.py`、`plan_splitter.py`、`struct_splitter.py` |
| 对齐与标高（`geo/`） | `grid_aligner.py`、`elevation_extractor.py` |
| 八类构件检测（`elements/`） | `wall_detector.py`、`column_detector.py`、`beam_detector.py`、`slab_detector.py`、`opening_detector.py`、`stair_railing_detector.py` |
| IFC 导出与回读（`ifc_engine/`） | `builder.py`、`verifier.py` |
| 隔离评测与展示（`eval/`） | `compare_v01.py`、`env_check.py`、`render_3d_viewer.py`、`render_cat_views.py`、`render_review_html.py`、`build_threejs_showcase.py`（未通过模拟验收，见隔离清单） |

## 3. 测试、展示成品与文档

- **测试（`tests/`）**：
  - `test_01a_scan.py`、`test_batch_001_005.py`、`test_v01_pipeline.py`
  - `test_anti_hallucination.py`、`test_pr1_perf_and_packaging.py`、`test_prelim_readiness_and_verifier.py`
  - `test_frame_wp1_levels_and_splitter.py`、`test_frame_wp2_beam_propagation.py`、`test_frame_wp3_slab_drop_and_subroof.py`、`test_frame_wp4_column_and_gate.py`
- **仓库内轻量化展示（Git 跟踪）**：`showcase/README.md`、`showcase/case_001/`、`showcase/previews/`
- **独立离线成品区（Git 忽略，自包含相对路径）**：`反重力工作成品区/`（`00_总览说明_README.md`、`04_代码与模块清单.md`、`v09_验收报告.html`、`001`–`005/`、`002_降板修复试验/`、`1_~3_*.cmd`）
  - 注：其内部有 20 个文件与 `showcase/` 或 `artifacts/sample/` 字节完全一致，因离线 HTML 相对路径依赖暂留原位。
- **相关报告**：`docs/member/OPTIMIZATION_REPORT.md`、`docs/member/REPRODUCE.md`

## 4. 产物目录归属（`artifacts/`）

- `artifacts/sample/`（公开五题 `001`–`005` 历史批跑、`v02`–`v09` 报告与 `.cmd`）
- `artifacts/antihallucination_p0/`、`artifacts/antihallucination_p0_strict/`、`artifacts/antihallucination_p1_dev/`
- `artifacts/frame_wp1/`、`artifacts/frame_wp2_bal/`、`artifacts/frame_final_bal/`、`artifacts/frame_final_str/`
- `artifacts/threejs_showcase/`、`artifacts/threejs_showcase_acceptance_sim/`（模拟验收暂不通过，其重复副本 `regen_2208/` 已移入隔离区）

## 5. 合规与隔离红线

1. 生成链路严禁读取 `data/sample/*/reference.ifc`，仅 `cad2bim.eval` 可在离线评测时读取。
2. 不得直接修改 Codex 线专属文件；如需复用 Codex 能力，一律走 `src/cad2bim/adapters/codex_bridge.py` 只读薄适配层。
3. **旧版混合展示警示**：Git 分支 `codex/three-demo` 上另有 `showcase/retired_three_mixed_001/`（标记 `旧版混合展示·勿用于验收`），不要与本线成品混淆。

## 6. 检验与验收优先级（3D 效果检验最优先）

- **P1 强制门禁（最优先）**：交互式 3D 效果检验（`artifacts/three_inspector/index.html`、`*/3d_viewer.html`），重点核查体量/层叠/屋顶覆盖、八类视觉完整性、参考答案叠加对比与炸开拆解、逐件毫米尺寸及 100% 严格水密/0 非流形/无离群飞件。
- **P2 辅助定位**：50 mm 双向近似 F1、误差分桶与 `held.json` / `cross_discipline_audit.json` 审计。
- **P3 防回归底座**：`pytest` 单元测试。
- **否决原则**：3D 效果不合格（缺层、错位、飞件、屋顶残缺、非流形），即使定量分上涨也不得判为通过。
