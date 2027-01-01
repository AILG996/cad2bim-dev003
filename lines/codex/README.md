# Codex 线（白盒审计与高精度底座）目录总览

> 本文件仅做逻辑分区导航，**未改动 `src/cad2bim/`、`tests/` 或历史批次原始路径**，以保证 `python -m cad2bim.*`、`pytest`、HTML 导航页与封存 SHA-256 链完整可用。

## 1. 定位与当前状态

- **职责**：白盒分步解析、证据溯源、构件校验、IFC4 导出、独立回读与封存验收。
- **阶段覆盖**：`P01`–`P23`（23/23 `[已自检]`）+ 公共方案决策 + `P25`（多层结构）/`P26`（三层独立围护）/`P27`（整楼 IFC4 导出、回读与封存评测）。
- **最新状态**：全部为 `[已自检]` / **待人工验收**（未代签 `[已验收]`）。
- **关键封存批次**：
  - `sample:001` 旧基线（154 条围护）：`artifacts/codex_acceptance/20261222-180839-993344/`
  - `sample:001` 最新 P27 整楼封存（491 条记录 / 477 闭合体）：`artifacts/codex_acceptance/20261222-192622-812765/`
  - 其余公开题 `002`–`005`：当前仅完成 `P01`–`P07`，尚未进入 `P11+`。

## 2. 源码归属（`src/cad2bim/`）

| 类别 | 路径 |
| :--- | :--- |
| 分步入口与内置页 | `p01.py`–`p23.py`（及同名 `.html`）、`p03.js`、`p03_demo.py`、`p04_demo.py`、`p06_demo.py`、`p11_review.py`、`p25.py`、`p26.py`、`p27.py` |
| 方案决策与复查 | `decisions.py`、`decisions.html`、`decision_evidence.py`、`review3d.py`、`review3d.html`、`codex_recheck.py`（一次性旧脚本，见隔离清单） |
| 输入底座（`io/`） | `manifest.py`、`requirements.py`、`lines.py`、`blocks.py` |
| 视图与目录（`views/`） | `catalog.py`、`view_index.py` |
| 几何与结构底座（`geo/`） | `axes.py`、`levels.py`、`measure.py`、`measure_preview.py`、`registration.py`、`spatial.py`、`column_audit.py`、`column_sections.py`、`framing.py`、`framing_audit.py`、`framing_sources.py`、`subroof.py`、`subroof_sources.py`、`wall_edges.py`、`wall_topology.py`、`openings.py`、`curtains.py`、`stairs.py`、`merge.py`、`compare.py`、`handoff.py`、`packaging.py`、`structure.py`、`fullmodel.py`、`p25_structure.py`、`p26_enclosure.py`、`p27_export.py`、`storey_helpers.py` |
| 构件契约与回读（`ifc_engine/`） | `record_schema.py`、`records.py`、`readback.py` |
| 隔离评测（仅封存后调用） | `eval/codex_acceptance/`（`compare.py`、`geometry.py`、`measure.py`、`page.py`、`template.html`、`verify.py`、`view.js`） |

## 3. 测试、启动器与文档

- **测试（`tests/`）**：`test_p01.py`–`test_p27.py`、`test_decisions.py`、`audit_p02.py`–`audit_p23.py`、`audit_decisions.py`、`ui_p02.py`–`ui_p23.py`、`ui_decisions.py`、`demo_p01.py`、`demo_p02.py`
- **启动器**：`scripts/launchers/P01_题包检查.cmd`–`P23_结构合拢.cmd`、`scripts/launchers/方案决策_比赛自动.cmd`
- **文档与导航**：
  - `PROGRESS.md`
  - `开发003_任务导航.html`
  - `docs/guides/P01_使用与验收.md`–`P23_结构合拢.md`、`docs/guides/方案决策_使用与验收.md`
  - `docs/Codex_001_结构缺失处理方案.md`
  - `docs/反重力交接_结构修复_P23-P27.md`（历史交接单）
  - `lessons/01_wall/`（教学对照微课，关联 `v0.1` 墙段）

## 4. 产物目录归属（`artifacts/`）

- `artifacts/p01/`–`artifacts/p23/`、`artifacts/p25/`、`artifacts/p26/`
- `artifacts/decisions/`
- `artifacts/review3d/`
- `artifacts/codex_acceptance/`
- `artifacts/antigravity_handoff_p23/`（虽名为 handoff，内容是按 Codex 线规则执行的 P23–P27 阶段报告与验证批次）

> **注意**：`artifacts/p23/sample/20261222-182445-804089/`（含 4 个 TEST 手算件的旧原型 199 件）与 `artifacts/p22/sample/20261222-184102-542321/`（旧 199 件打包）因被历史测试/导航引用暂留原位只读，**勿作正式模型输入**，详见 [_隔离归档_重复与废弃_DO_NOT_READ/README_DO_NOT_READ.md](../../_隔离归档_重复与废弃_DO_NOT_READ/README_DO_NOT_READ.md)。

## 5. 合规与隔离红线

1. 生成链路严禁读取 `data/sample/*/reference.ifc` 或任何 `evaluation/` 目录。
2. 生成链路严禁导入或读取反重力线模块/产物（`pipeline_v01`、`pipeline/`、`batch_v01`、`codex_bridge`、`showcase`、`反重力工作成品区`）。
3. 评测仅可在阶段 A 写入不可变 `frozen.json` 后，由独立进程运行 `cad2bim.eval.codex_acceptance`。
