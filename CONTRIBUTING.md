# 协作与开发规范（Contributing）

感谢参与 CAD2BIM（开发003）开发。为保证长期迭代高分、不破坏合规底线且两条并行工作线互不干扰，请遵守以下规范。

## 一、四条合规铁律（红线）

1. **严禁参考文件泄漏**：任何生成、识别、对齐、查表、决策与导出代码（`io/`、`views/`、`geo/`、`elements/`、`ifc_engine/`、`adapters/`、`pipeline_v01.py`、`batch_v01.py`）**禁止读取 `reference.ifc`**。`reference.ifc` 仅允许 `cad2bim.eval` 用于开发期离线诊断。
2. **严禁题号硬编码**：不得针对 `001`–`005` 编写分支特判或硬编码坐标/标高/房间名；所有规则必须基于题面文本或通用几何/拓扑特征。
3. **严禁单一图层名硬匹配**：新增构件识别逻辑时，图层关键词只能作为高置信通道之一，须同时提供几何/拓扑/文字锚定兜底，确保陌生设计院盲测 DXF 可泛化。
4. **闭合三维实体**：输出 IFC 必须为标准 IFC2X3 或 IFC4、声明毫米或米单位，且所有构件具备有效闭合三维 `Body` 表达，水密回读校验须为 **`0` 失败件**。

## 二、双线文件修改边界

- **Antigravity 主链路区**：`pipeline_v01.py`、`batch_v01.py`、`elements/*`、`eval/*`、`views/dxf_utils.py`、`views/plan_splitter.py`、`views/struct_splitter.py`、`geo/grid_aligner.py`、`geo/elevation_extractor.py`、`ifc_engine/builder.py`、`ifc_engine/verifier.py`。
- **Codex / GPT 底座区**：`p01.py`–`p10.py`、`decisions.py`、`decision_evidence.py`、`io/blocks.py`、`io/manifest.py`、`io/requirements.py`、`views/catalog.py`、`views/view_index.py`、`geo/axes.py`、`geo/levels.py`、`geo/registration.py`、`ifc_engine/record_schema.py`、`ifc_engine/records.py`、`ifc_engine/readback.py`、`PROGRESS.md`、`P01_*`–`P10_*`、`tests/test_p01..p10.py`。
- **跨线复用原则**：需要调用另一条线的能力时，优先通过 `import` 或 `src/cad2bim/adapters/codex_bridge.py` 做薄适配，避免在未沟通的情况下直接改动对方专属文件。

## 三、提交前必查清单

1. **大文件与隐私检查**：确认未将 `artifacts/`、`data/sample/`、`反重力工作成品区/`、`*.egg-info/`、临时调试图或包含本机隐私路径的 JSON 提交进 Git。
2. **全量回归测试**：
   ```powershell
   python -m pytest -q --tb=short
   ```
   确保原有全部测试零回退，且新增核心逻辑附带纯合成单元测试（不依赖公开原图）。
3. **几何与指标验证**（涉及识别/导出改动时）：重跑五题批跑与隔离评测，确认水密回读 `failed_element_count == 0` 并记录改动前后五题 × 八类 P/R/F1 对比。

## 四、分支与 Commit 规范

- 主分支 `main` 保持随时可运行、全测试通过。
- 开发新功能或修 Bug 建议开短分支（如 `feat/door-wall-thickness`、`fix/eval-aggregates`）。
- Commit message 使用清晰的约定式前缀：
  - `feat:` 新功能 / 新识别能力
  - `fix:` 缺陷修复 / 回归修复
  - `perf:` 性能优化
  - `docs:` 文档与说明更新
  - `test:` 测试与合成基准
  - `chore:` 仓库整理、依赖与构建配置
