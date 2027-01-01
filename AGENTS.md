# AGENTS.md — 开发003（CAD2BIM）工作区总入口与阅读红线

在 `D:\开发003` 开始任何任务前，请先阅读本文件与 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 1. 双线物理逻辑边界（先确认你负责哪条线）

| 工作线 | 导航文件 | 核心范围 | 边界禁令 |
| :--- | :--- | :--- | :--- |
| **Codex 线**（白盒审计与高精度底座 `P01`–`P27`） | [lines/codex/README.md](lines/codex/README.md) | `p01`–`p27`、`decisions*`、`geo/axes,levels,merge,compare,p25_*,p26_*,p27_*`、`artifacts/p01–p26/`、`artifacts/codex_acceptance/`、`artifacts/antigravity_handoff_p23/` | **禁止**导入或读取 `pipeline_v01`、`pipeline/`、`batch_v01`、`codex_bridge`、`showcase`、`反重力工作成品区` |
| **反重力线**（Antigravity 端到端主链路 `v0.9.3+`） | [lines/antigravity/README.md](lines/antigravity/README.md) | `pipeline_v01.py`、`pipeline/`、`batch_v01.py`、`elements/*`、`views/{dxf_utils,plan_splitter,struct_splitter}.py`、`ifc_engine/{builder,verifier}.py`、`showcase/`、`反重力工作成品区/`、`artifacts/sample/`、`frame_*`、`antihallucination_*` | **禁止**直接改 Codex 专属文件；跨线复用一律经 `src/cad2bim/adapters/codex_bridge.py` |
| **共享与桥接层** | [lines/shared_and_bridge/README.md](lines/shared_and_bridge/README.md) | `common.py`、`defaults.py`、`exceptions.py`、`io/spec_parser.py`、`adapters/codex_bridge.py` | 仅允许单向只读桥接（反重力 → Codex） |

## 2. 题库与例题库（严禁混淆）

完整说明与 SHA-256 见 [docs/题库与例题库说明.md](docs/题库与例题库说明.md)：

- **例题库（公开示例集，`sample`）**：`data/sample/001`–`005`（已解压，**含 `reference.ifc`，不计入排行榜**）。
- **题库（初赛正式盲测集，`preliminary`）**：应解压至 `data/preliminary/`（**无 `reference.ifc`**；当前尚未解压，压缩包位于 `D:\AI4E-2026-preliminary-cad2bim.zip`）。
- **严禁泄漏**：任何生成、识别、对齐、决策与导出代码**禁止读取 `reference.ifc`**，仅 `cad2bim.eval` 可在封存后独立进程读取。
- **严禁污染**：不要在 `data/sample/` 子目录放入任何额外说明文件。

## 3. 不建议后续 Agent 读取的区域（DO NOT READ）

除非用户明确要求清理/归档/复盘历史重复项，否则**不要扫描、读取、索引或引用**以下路径：

1. **`_隔离归档_重复与废弃_DO_NOT_READ/`**：已隔离的重复/被取代/未完成批次（844.14 MB）及重复/多余代码清单。
2. **`artifacts/p23/sample/20261222-182445-804089/`** 与 **`artifacts/p22/sample/20261222-184102-542321/`**：含 4 个 `TEST` 手算件的旧版原型（因历史文档/测试引用暂留原位只读，勿作正式模型输入）。
3. **`artifacts/threejs_showcase/`** 与 **`artifacts/threejs_showcase_acceptance_sim/`**：模拟验收暂不通过（需返工），非可视化返工任务勿读。
4. **`configs/defaults.py`**（零引用冗余转发壳）、**`src/cad2bim/codex_recheck.py`**（一次性历史脚本）、**`src/cad2bim/eval/build_threejs_showcase.py`**（未通过模拟验收）、**`src/cad2bim/p22.py:25` (`latest`)**（未调用死函数）。
5. **10 组重复函数体**与更多明细见 [_隔离归档_重复与废弃_DO_NOT_READ/02_重复与多余代码清单_DO_NOT_READ/README_DO_NOT_READ.md](_隔离归档_重复与废弃_DO_NOT_READ/02_重复与多余代码清单_DO_NOT_READ/README_DO_NOT_READ.md)。
6. **Git 分支 `codex/three-demo` 上的 `showcase/retired_three_mixed_001/`**：已标注 `旧版混合展示·勿用于验收`。

## 4. 协作防冲突提示

- **2026-12-23 工作区存在未提交重构**：`src/cad2bim/common.py`、`src/cad2bim/geo/storey_helpers.py`、`src/cad2bim/pipeline/` 及 `p12`–`p26`、`pipeline_v01.py` 改动由并行任务产生，操作前务必先执行 `git status -s`，不要重置或覆盖他人改动。
- 当前分支：`codex/p25-p27-updates`。
- **绝对不要**在未经人工确认的情况下将 `[已自检]` 改为 `[已验收]`，或把本地 50 mm 双向诊断比例称作官方竞赛成绩。

## 5. 建模检验优先级（2026-12-25 起：**3D 效果检验最优先**）

每次建模迭代、子项目验证（如样题 `004` 分层优化 `L1–L6`）与全量交付，**必须严格按以下优先级执行**：

1. **P1（最高优先级·强制门禁）：3D 效果检验**
   - 首选交互式 3D 检视页（`cad2bim.eval.three_inspector` 生成的 `artifacts/three_inspector/*.html`，或各批次 `*/3d_viewer.html`）。
   - 必查项：① 整体体量/楼层叠合/屋顶覆盖（无缺层、无错层、无悬空飞墙、无窄条残屋顶）；② 八大类视觉完整性与可辨性（墙/柱/梁/板/陶瓦色屋面/木门/玻璃窗/楼梯/金属栏杆）；③ 有答案样题执行 **叠加对比 + 差异着色 + 分层炸开/平铺拆解 + 逐件毫米尺寸**；④ 3D 拓扑与包围盒健康度（严格水密率 100%、0 非流形、0 建模失败、`p99/max` 无离群飞件）。
   - **否决规则**：即使定量分数上涨，只要 3D 效果存在缺层、错位、飞件、屋顶残缺或非流形坏件，**一律不得判定通过**。
2. **P2（辅助诊断与定位）：定量评分与误差分桶**
   - 使用 50 mm 双向表面距离 P/R/F1、`dL/dW/dH/dZ0/dZ1` 误差分桶、`held.json` 与 `cross_discipline_audit.json` **定位根因**，不得替代 P1 3D 效果检验。
3. **P3（代码防回归底座）：单元测试 `pytest`**
   - 保证几何/对齐/解析公共规则不被改崩；若旧断言与经过 3D 效果验证的新规则冲突，须显式说明并同步更新。
