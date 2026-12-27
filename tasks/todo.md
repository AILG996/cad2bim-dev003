# 开发003（CAD2BIM）BIM 结构准确性提升 · 任务执行与验收清单（Todo Ledger）

> 关联主计划：[tasks/plan.md](plan.md) ｜ **滚动工作记录线与完成汇报看板**：[tasks/work_log/README.md](work_log/README.md)（最新期号：[R01 · 2026-12-27](work_log/R01_20261227_建筑语义与空间约束评审及首轮落地汇报.md)） ｜ 理论与文献依据：`cad2bim_dev003_literature_audit_and_structural_accuracy_plan.md`
> 调度铁律：**每波次最多并行 2 个子智能体**；严禁触碰 `reference.ifc`（仅 `eval` 例外）与 Codex 专属文件；每任务必过 `cad2bim-task-reviewer` 双门禁。

---

## Wave 1：评测标尺与底层溯源/IFC 聚合加固（2 路并行，零文件交集）

- [x] **Task 1 [Eval 线 · `cad2bim-eval-implementer`]**：升级 `src/cad2bim/eval/compare_v01.py` 双口径评测（保留原池化 50mm F1，新增 1-to-1 实例匈牙利匹配 F1、`BIM-Edit` 几何/语义/拓扑三轴分、逐层八类拆解表） + `tests/test_eval_dual_metrics.py`
- [x] **Task 2 [底座线 · `cad2bim-struct-implementer`]**：修复 `opening_detector.py` + `dxf_utils.py` 嵌套块虚拟实体父句柄继承与窗下墙/过梁墙句柄合并（清零 `prelim 010` 911 个 P08 拒收）；在 `builder.py` / `verifier.py` / `codex_bridge.py` 扩充 `IfcPlate`/`IfcMember` 与 `aggregate_container`（`IfcRelAggregates` 父子聚合） + `tests/test_virtual_handles_and_aggregates.py`

### Checkpoint 1（Wave 1 合流门禁）
- [x] `cad2bim-task-reviewer` 完成 Task 1 & Task 2 规范与防泄漏审查（`PASS` + `APPROVED`）
- [x] 导出 `sample 001–005` 双口径基线对照表；验证 `prelim 010` `missing_handle_count == 0`
- [ ] 建议人工动作：用现有或 Wave 1 修复包在初赛平台试交 1 次，锁定官方计分对“实例粒度”的敏感度

---

## Wave 2：轴网极限配准与平法梁攻坚（2 路并行，零文件交集）

- [x] **Task 3 [配准线 · `cad2bim-struct-implementer`]**：升级 `src/cad2bim/geo/grid_aligner.py` 支持单向共享轴 + 正交无标签轴线/跨层柱心 1D-RANSAC 平移配准（救活 `prelim 004` F5）及 `BlueprintAgent` 轴跨序列一致性过滤伪图例轴（适配 `prelim 005`） + `tests/test_grid_single_axis_and_partition.py`
- [x] **Task 4 [平法梁线 · `cad2bim-struct-implementer`]**：升级 `src/cad2bim/elements/beam_detector.py` 支持 XREF 块内分离文本展开、双行 `KL+BxH` 空间拼合、《梁表》解析、正交次梁打断愈合与柱墙支座分跨、`KL(N)` 跨数约束匈牙利全局二分匹配（攻克 `prelim 001` 818/818 梁高退化与跨内碎裂） + `tests/test_beam_pingfa_and_spans.py`

### Checkpoint 2（Wave 2 合流门禁）
- [x] `cad2bim-task-reviewer` 完成 Task 3 & Task 4 审查（含 Fix Round 1 复审全过：`PASS` + `APPROVED`）
- [x] `prelim 001` 梁高兜底率从 `100%` 降至 `26.5%`（294/400 恢复真实截面）；`prelim 004` 5/5 建筑视图全对齐（`beam 0 -> 514`，4,514 件 0 失败）；`sample 002/003` 梁类池化与实例 F1 双升（`002` 实例 `+24.6%`，`003` 实例 `+10.5%`）

---

## Wave 3：MIF 图层解码/结构共框 + 板基攻坚 + 异形柱/剪力墙拓扑与「结构-建筑错位自检」（2 路并行，零文件交集）

- [x] **Task 5 [板基与 MIF 线 · `cad2bim-struct-implementer`]**：升级 `dxf_utils.py` + `struct_splitter.py` + `slab_detector.py`（MIF 中文图层名全局解码救活 `prelim 004` 结构图；结构共框多图切分救活 `prelim 001` `ST-25/26`；叠合板总厚 + 空心板 `290/340 mm` 分区厚 + 同行打断板厚说明拼合 + 面层高差；`S-HOLE` 扣洞 + 泛化 `run_drop_trial_v2.py` 兑现真实降板面积守恒切分 + 四通道承台/独基） + `tests/test_slab_bays_drop_and_footings.py`
- [x] **Task 6 [柱墙与跨专业自检线 · `cad2bim-struct-implementer`]**：升级 `column_detector.py`（解锁 6–12 顶点正交 L/T/十字暗柱 + 柱表 + MIF 图层解码）、`wall_detector.py` + `codex_bridge.py`（融合 `S-WALL` 剪力墙 BFR 投票 + 只读桥接 `geo/wall_topology.py` L/T 转角闭合与共线墙跑合并），并新建 `src/cad2bim/pipeline/cross_discipline_audit.py`（**结构-建筑错位自检引擎**与人工快审队列） + `tests/test_orthogonal_columns_and_wall_fusion.py`

### Checkpoint 3（Wave 3 合流门禁）
- [x] `cad2bim-task-reviewer` 完成 Task 5 & Task 6 审查（含 Fix Round 1 复审全过：`PASS` + `APPROVED`）
- [x] 纯输入 DXF 核验 `prelim 004` 结构暂缓 `5→1`、`prelim 001` 暂缓 `6→1` 并检出 23 个带表承台、`sample 002` 空心板 `290/340 mm` 对齐、`cross_discipline_audit` 在 `<0.35s` 检出 `prelim 010` 590mm 柱断档与梁板错位（全量双轨复跑并入 Wave 5 总装一次性验收）

---

## Wave 4：建筑-结构交界弱类补齐与 `king` 关系台账智能体搭建（2 路并行，零文件交集）

- [x] **Task 7 [梯栏与幕墙线 · `cad2bim-struct-implementer`]**：升级 `stair_railing_detector.py`（嵌套 `'0'` 层图块展开、三跑/剪刀梯支持、剖面真实半平台标高提取、板边临空自由边拓扑栏杆推理）与 `opening_detector.py`（严格遵循 `instruction.md` 不强造单根龙骨，主攻幕墙带漏检召回与内嵌窗去重） + `tests/test_stair_railing_and_curtain_parts.py`
- [x] **Task 8 [关系台账智能体线 · `cad2bim-agent-orchestrator-implementer`]**：新建 `src/cad2bim/agent/{ledger,validators,vector_cropper,disambiguator}.py`（实现 `BlueprintAgent v1/v2` 前瞻关系需求议程 $\mathcal{Q}$、受权域 $\Omega_i$、依赖重验 $D_i$、四族校验器 $C_{\text{axis}}/C_{\text{geo}}/C_{\text{anno}}/C_{\text{3D}}$、轴号重贴局部裁剪器及离线确定性/在线国产 VLM·LLM 双模受限消歧器） + `tests/test_agent_ledger.py`

### Checkpoint 4（Wave 4 合流门禁）
- [x] `cad2bim-task-reviewer` 完成 Task 7 & Task 8 审查（`PASS` + `APPROVED`，零坐标生成、零离线外网依赖、零缺句柄）

---

## Wave 5：全链路总装、Random-Layer 洗白压测与 15 题交付验收（串行收官）

- [x] **Task 9 [总装与压测 · `cad2bim-struct-implementer` → `cad2bim-eval-implementer` → `cad2bim-task-reviewer`]**：
  - [x] 在 `pipeline_v01.py` 串联全部新接口并输出 `relation_ledger.json` 与 `cross_discipline_audit.json`（Task 9A `PASS` / `APPROVED`）
  - [x] 实现并跑通 `src/cad2bim/eval/perturbation_bench.py` 与 `tests/test_random_layer_perturbation.py`（Task 9B `PASS` / `APPROVED`）
  - [x] 跑通 `sample 001–005` 全链路双轨评测 + **旗舰离线 Three.js r180 3D 验收门户**，5/5 题 `0` 失败、`0` 拒收、`0` 缺句柄、`0` 未绑定宿主

---

## Wave 6（已自检）：时间戳自动最新机制 + 旗舰 3D 验收与精确测评重构 + AI 辅助底座 Wave 1–2

- [x] **转换时间戳与最新批次自动解析**：新增 `src/cad2bim/pipeline/run_registry.py`，全量转换产物写入 `generated_at`/`run_id`，默认独立批次目录 `run_YYYYMMDD_HHMMSS/` 与原子 `LATEST.json`（全失败/空批次隔离保护），全部 `eval/*` 入口自动锁定最新有效转换（`test_timestamped_runs_and_latest_inspector.py`）
- [x] **旗舰离线 Three.js r180 6 状态 3D 验收门户**：升级 `src/cad2bim/eval/three_inspector/`（`STRtree` 空间索引、非凸/开洞板 2D 网格防洗白、`exact/minor/covered/major/extra/missing` 6 状态守恒、五题统一门户 `three_inspector_index.html` 与固定入口 `LATEST_3D_INSPECTOR.html`）
- [x] **测评系统精确度与官方口径校准**：`compare_v01.py` 替换为全三角面 `STRtree` 零盲区精确点面距离（消除 `004` 墙 `-14.8%` / 梁 `-9.8%` 采样盲区）、多线程提取、幕墙/预制板父构件聚合、官方口径 `official_aligned`（门窗定向洞口盒 + 20 cm 连续防护栏杆）、拆合无关覆盖率 `coverage_score_100`、`BIM-Edit 3-Axis` 校准；`cross_discipline_audit.py` 修复齐边偏心与 `struct_fill_to_arch_applied` 误报（`test_eval_system_accuracy.py`）
- [x] **AI 辅助 CAD2BIM 底座 Wave 1–2（已自检通过双门禁）**：
  - [x] `opening_detector.py` 字段级证据拆分（`field_evidence`，揭露 `454` 扇默认 900 mm 窗台 `T3/unknown_default`）、`ledger.py` 按 `(楼层, 窗型, 朝向, 内外墙)` 严隔离 `129` 组、`vector_cropper.py` 强/弱候选分级与局部回查、`validators.py` 输出 `coverage.json` 并清零 `003` 台账 `SLAB_LEVEL_MISMATCH`
  - [x] `disambiguator.py` + `agent/__init__.py` + `pipeline_v01.py` 落地受限协议 `resolve_relation(issue, candidates, evidence)`（`choose/keep/requery/abstain` 四态、禁坐标/代码/弱推断越权、响应缓存与 180s 预算降级、密钥清洗）、A/B/C/D 消融开关（`--ai-commit-policy off|shadow|commit`）、窗+窗下墙+过梁联动副本试建与碰撞原子回滚、输出 `evidence.jsonl` 与 `decisions.jsonl`
  - [x] `stair_railing_detector.py` 落地板边栏杆多候选区间竞争与实体栏板框局部标架过滤（固定同口径下 `003` 栏杆 `31.6% → 49.6%` / `+18.0%`，整题官方口径 `78.52 → 80.57`，五题均值 `74.67 → 75.10`）
  - [x] Codex 侧通过 `codex exec` 已推进 `p03.py`（同名轴多候选+独立复核）与 `geo/column_audit.py`（开放两点直多段线），`test_p03.py` 26/26 通过（剩余 `p26`/`codex_cli` 留待额度恢复后 `codex exec resume 01a2b098-1528-7293-a0b4-c7abe099b2b6`）

---

## 🎯 下一阶段核心计划目标：**AI 辅助 CAD2BIM（AI-Assisted CAD2BIM）**

> **核心理念**：毫米级几何坐标由确定性 CAD 矢量程序负责；跨图语义理解、表格/总说明/剖面读图、现实建筑常识消歧与视觉-规则双闭环纠错交给受约束 AI（严禁 AI 生成原始坐标，所有修改经深拷贝副本试建、硬约束验证与自动回滚门禁）。

- [ ] **Target 1（真实剖面/立面回查 + 多模态 AI 闭环实测 C/D 对照）**：为 `vector_cropper.py` 接通真实 DXF 剖面/立面窗台标注提取与高清局部切片渲染，接入 OpenAI 兼容 / VLM 端点，按固定评测器在 `sample 001–005` 的 `129` 组（454 窗）默认窗台上跑通 **A 基线 → B 程序修复 → C AI Shadow 只记录 → D AI 受控自动提交/回滚** 四组严格消融验收
- [ ] **Target 2（多模态读表读说明 + 现实建筑逻辑约束引擎）**：用 VLM 补强非标门窗表/梁表/柱表/基础表及设计总说明提取（攻克 644 根梁高兜底与 `004/005` 缺失基础/屋面），结合房间功能语义（卫生间/阳台/楼梯间/封闭室内）升级现实常识过滤与图元类别消歧
- [ ] **Target 3（楼梯 + 残余栏杆 + 次梁主梁支座精修）**：结合平面+剖面多视图 AI 看图攻克楼梯（`48.6%`）与 `001` 残余栏杆（`30.3%`），补全次梁正交主梁支座投影以收敛 `BEAM_SPAN_COUNT_MISMATCH`
- [ ] **Target 4（Codex 底座续跑与初赛盲测集泛化）**：续跑 Codex 侧 `p26`/`codex_cli` 单题隔离与缺类完整性校验，在 `preliminary 001–010` 盲测集上验证 AI 辅助 CAD2BIM 的跨设计院泛化能力与全自动无人值守打包交付
