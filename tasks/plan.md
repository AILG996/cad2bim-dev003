# CAD2BIM（开发003）BIM 结构准确性提升 · 子智能体协同落地实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended, using the 4 custom subagents registered in this session with **≤ 2 concurrent subagents per wave**) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在严格遵守 `AGENTS.md` 双线物理隔离与零 `reference.ifc` 泄漏红线的前提下，分 5 个波次（9 个独立可测任务）解决论文交叉对比与源码深挖暴露的 8 大结构失真根因，将公开五题本地 50 mm 近似总分从 `70.58` 推进至 `80+`，清零初赛盲测集 `prelim 001/004/005/010` 的梁高退化、单轴失配与缺句柄拒收，并交付复赛可插拔的 `BlueprintAgent v2` 式前瞻关系台账与受限消歧智能体子包（`src/cad2bim/agent/`）。

**Architecture:** 采用「**物理隔离双轨评测先行 → 溯源与 IFC 聚合底座加固 → 主体结构（轴网/平法梁/按跨板与降板/异形柱与剪力墙）确定性拓扑求解 → 楼梯/临空栏杆/幕墙子件补齐 → 前瞻式关系需求台账（RelationLedger）与四族约束触发智能体闭环**」的五波次架构。每波次最多并行调度 **2 个文件域完全不相交**的专项实现子智能体，每个任务完成后必须经只读合规审查子智能体 `cad2bim-task-reviewer` 门禁签收后再合流进入下一波次。

**Tech Stack:** Python 3.13、`ezdxf`、`shapely 2.x`（`STRtree` / `polygonize`）、`numpy`、`scipy`（`cKDTree` / `linear_sum_assignment`）、`ifcopenshell`、`trimesh`、`matplotlib`、`pytest`。

**Spec:** `C:/Users/lenovo/.gemini/antigravity/brain/5ef820d9-beee-4659-9ba6-313091f8c30a/cad2bim_dev003_literature_audit_and_structural_accuracy_plan.md` 及 `D:/开发003/AGENTS.md`。

---

## Global Constraints（所有子智能体必须逐字遵守的铁律）

1. **零参考泄漏**：任何生成、对齐、构件识别、桥接与智能体代码（`src/cad2bim/` 下除 `eval/` 外的所有文件）**严禁读取、导入或探测 `reference.ifc` 及任何 `eval_v01_report.json` / `evaluation/` 目录**。
2. **双线物理边界**：**严禁修改任何 Codex 线专属文件**——包括 `p01.py`~`p27.py`、`codex_cli.py`、`decisions*`、`io/{manifest,requirements,lines,blocks}.py`、`views/{catalog,view_index}.py`、`ifc_engine/{record_schema,records,readback}.py` 以及 `geo/` 下除 `grid_aligner.py`、`elevation_extractor.py` 以外的所有模块（注意未跟踪文件 `geo/{column_adapters,framing_adapters,metric_columns,plan_columns,wall_adapters}.py` 均属 Codex 线，只读不改）。跨线能力复用一律通过 `src/cad2bim/adapters/codex_bridge.py` 单向只读桥接。
3. **禁读隔离区**：严禁扫描或读取 `_隔离归档_重复与废弃_DO_NOT_READ/`、`artifacts/threejs_showcase*`、`src/cad2bim/eval/build_threejs_showcase.py` 及 `AGENTS.md` 第 3 节列出的旧版含 `TEST` 原型批次。
4. **零题号硬编码**：严禁在生产代码中写入 `case_id == "001"` 或绑定单题特定坐标/层高常数；所有阈值与拓扑规则必须具备通用工程语义。
5. **坐标铁律（CivilCADBench / LED-BENCH / BIM-Edit 共识）**：在 `src/cad2bim/agent/` 中，大模型/VLM **严禁直接输出几何坐标或自由编写底层 `IfcOpenShell` 建模脚本**，仅允许在确定性候选集中执行受权域 $\Omega_i$ 内的分类、绑表、选轴与异常确认；且无 API 密钥时必须 100% 离线确定性静默运行。
6. **Git 工作树保护与并发限流**：当前分支 `codex/p25-p27-updates` 含并行未提交改动，子智能体操作前先看 `git status -sb`，只改本任务授权文件，严禁 `git checkout --` / `git reset`；主控每波次**最多同时运行 2 个子智能体**（防止 4 路并发触发 HTTP 429 `RESOURCE_EXHAUSTED`）。
7. **Windows PowerShell 5.1 执行规范**：命令串联用 `;`（禁用 `&&`），测试统一前置 `$env:PYTHONUTF8='1'; $env:PYTHONPATH='src'`。

---

## Review Focus（源码与实图探针锁定、必须在对应任务单测中钉死的 5 大高频陷阱）

1. **XREF 嵌套块内“梁号 + 截面双行拆分”整块漏扫陷阱**（实测 `prelim 001` 818/818 梁高退化真凶）：`REF_0F1F1117B5` 块内梁尺寸以裸 `'300x750'` 存于 `尺寸标注-梁` 图层，梁号存于另一 `TEXT`，导致 `beam_detector.py:_blk_has_beam_label` 因要求单串同时含梁号与 `BxH` 而整块跳过 → **由 Task 4 单测钉死**。
2. **嵌套块门窗虚拟实体丢句柄连带污染窗下墙/过梁墙陷阱**（实测 `prelim 010` 全部 911 个 P08 `rejected` 真凶：`344 door + 104 window + 463 opening_infill_wall`）：`opening_detector.py` 展开块内门窗时未回填父 `INSERT` 句柄，且 `apply_openings_to_walls` 未合并宿主墙句柄 → **由 Task 2 单测钉死**。
3. **单向共享轴缺失直接抛异常整层归零陷阱**（实测 `prelim 004` F5 仅 9 件真凶）：`grid_aligner.py:521` 在有 16 根数字竖轴精确对齐 X、仅缺字母横轴标签时直接抛 `InvalidGeometryError` 放弃整层，未利用图内无标签横轴线差值表或跨层柱/梯核 1D-RANSAC 锚定 Y → **由 Task 3 单测钉死**。
4. **叠合板说明误读单层薄厚 & 降板条款只进 `held.json` 不切板陷阱**（实测 `prelim 001` `'未注明板均为叠合板，其板厚为130mm,叠合层h=60mm，现浇层h=70'` 易被 `h=60` 误截获；`slab_detector.py:1399` 对已决策降板零几何动作） → **由 Task 5 单测钉死**。
5. **IFC4 聚合父容器与子构件双重空间挂载及 `verifier` 计数失配陷阱**：为幕墙（`IfcCurtainWall -> IfcPlate/IfcMember`）和楼梯（`IfcStair -> IfcStairFlight/IfcSlab`）建立 `IfcRelAggregates` 时，若父容器无 `Representation` 仍计入 `verify_ifc_independent(expected_count)` 或子件重复挂入 `IfcRelContainedInSpatialStructure`，会导致回读校验失败 → **由 Task 2 单测钉死**。

---

## 子智能体编组与文件锁所有权矩阵（零写冲突设计）

已在本会话注册的 4 类专用子智能体：

| 子智能体 `TypeName` | 角色职责 | 物理允许写入路径（File Ownership Lock） |
| :--- | :--- | :--- |
| `cad2bim-eval-implementer` | 隔离评测双口径升级、Random Layer 洗白泛化基准 | **仅限** `src/cad2bim/eval/*`、`tests/test_eval_*.py`、`tests/test_random_layer_*.py` |
| `cad2bim-struct-implementer` | 主链路几何/拓扑/溯源/桥接算法实现（按波次锁定单域文件） | `src/cad2bim/{elements,views,geo/grid_aligner.py,geo/elevation_extractor.py,ifc_engine/builder.py,ifc_engine/verifier.py,adapters/codex_bridge.py,pipeline*, pipeline/*}` 及对应 `tests/` |
| `cad2bim-agent-orchestrator-implementer` | `king` 关系需求台账、四族校验器、轴感知裁剪与受限消歧闭环 | **仅限** `src/cad2bim/agent/*`、`pipeline_v01.py`（仅 Wave 4 串行挂载钩子）、`tests/test_agent_ledger.py` |
| `cad2bim-task-reviewer` | 只读规范符合度、双线红线防泄漏与几何质量审查门禁 | **只读（0 写入权限）**，每任务必审，输出 `PASS/FAIL` + `APPROVED/CHANGES_REQUESTED` |

### 波次并发调度拓扑（每波次 ≤ 2 个并发子智能体）

```text
Wave 1 (基础与标尺并行):  [Task 1: eval 双轨评测器]  ||  [Task 2: 句柄溯源修复 + IFC 聚合/带洞底座]
                                    └──► Reviewer Gate 1 ◄──┘
Wave 2 (配准与平法梁并行): [Task 3: 单轴/分区轴配准]  ||  [Task 4: 平法梁四路截面 + 支座分跨 + 匈牙利匹配]
                                    └──► Reviewer Gate 2 ◄──┘
Wave 3 (楼板基础与柱墙并行): [Task 5: 按跨板区 + 降板落地 + 四通道基础]  ||  [Task 6: 异形暗柱 + 柱表 + S-WALL/P15 墙融合]
                                    └──► Reviewer Gate 3 ◄──┘
Wave 4 (建筑弱类与台账并行): [Task 7: 块内楼梯/剖面平台 + 临空栏杆 + 幕墙子件]  ||  [Task 8: src/cad2bim/agent 关系台账与四族校验闭环]
                                    └──► Reviewer Gate 4 ◄──┘
Wave 5 (总装压测与定版):   [Task 9: Pipeline 挂载合流 + Random Layer 洗白压测 + Sample 5题 & Prelim 10题全量验收]
                                    └──► Final Branch Reviewer Gate ◄──┘
```

---

## 分任务实施细则（Tasks 1–9）

### Task 1: 隔离评测器双轨化（1-to-1 实例匈牙利匹配 F1 + BIM-Edit 三轴诊断 + 逐层拆解）

**Subagent:** `cad2bim-eval-implementer`（与 Task 2 并行运行于 Wave 1）

**Files:**
- Modify: `src/cad2bim/eval/compare_v01.py`
- Test: `tests/test_eval_dual_metrics.py`（新建）

**Interfaces:**
- Consumes: `pred_ifc: Path`, `ref_ifc: Path`, `work_dir: Path`
- Produces: `compare_v01(...) -> dict`，**100% 保留**原顶层键（`approx_total_score_100`, `involved_categories`, `categories[cat].{precision,recall,f1,pred_count,ref_count,p2r_median_mm,r2p_median_mm}`, `visuals`），新增顶层键：
  - `instance_approx_score_100: float`
  - `instance_categories: dict[str, dict]`（每类含 `tp`, `fp`, `fn`, `instance_precision`, `instance_recall`, `instance_f1`, `mean_matched_f1`, `fragmentation_ratio`）
  - `bim_edit_3axis: dict[str, float]`（`geometry_score`, `semantic_score`, `topology_score`, `overall_3axis_score`，实现 `BIM-Edit arXiv:2606.20146` §3.2 三维诊断）
  - `per_storey_f1: dict[str, dict[str, float | None]]`（按参考楼层 Z 区间分桶的八类 50 mm F1）

- [ ] **Step 1: 编写失败单测 `tests/test_eval_dual_metrics.py`**
  构造两个最小内存导出 IFC（1 块 `6000×4000×120` 合并板 vs 2 块 `3000×4000×120` 相邻板），断言池化曲面 `f1 > 0.95`，但 `instance_categories["slab"]["instance_f1"]` 准确反映 `1 vs 2` 实例粒度差异（`= 2/3`），且所有旧版键不缺失。
- [ ] **Step 2: 运行单测确认 FAIL**
  Run: `$env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m pytest tests/test_eval_dual_metrics.py -v`
- [ ] **Step 3: 在 `src/cad2bim/eval/compare_v01.py` 实现实例级匈牙利匹配与三轴指标**
  - 新增 `compute_instance_matching_50mm(pred_meshes: list[trimesh.Trimesh], ref_meshes: list[trimesh.Trimesh], tol_mm: float = 50.0, match_f1_thresh: float = 0.5) -> dict`：先按 3D AABB 外扩 `tol_mm` 过滤不相交对，对候选对采样表面点算双向 50 mm F1，调用 `scipy.optimize.linear_sum_assignment` 求最大权匹配；
  - 提取 `IfcRelAggregates` 与 `IfcRelContainedInSpatialStructure`、`IfcRelVoidsElement`/`IfcRelFillsElement` 关系边计算 `topology_score`。
- [ ] **Step 4: 跑通单测并在 `sample 001` 现成产物上干跑验证向后兼容**
  Run: `$env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m pytest tests/test_eval_dual_metrics.py -v`
- [ ] **Step 5: 提交 `cad2bim-task-reviewer` 审查**

---

### Task 2: 块内门窗虚拟实体句柄溯源清零（修复 `prelim 010` 911 拒收）与 IFC4 聚合容器底座

**Subagent:** `cad2bim-struct-implementer`（与 Task 1 并行运行于 Wave 1）

**Files:**
- Modify: `src/cad2bim/views/dxf_utils.py`
- Modify: `src/cad2bim/elements/opening_detector.py`
- Modify: `src/cad2bim/ifc_engine/builder.py`
- Modify: `src/cad2bim/ifc_engine/verifier.py`
- Modify: `src/cad2bim/adapters/codex_bridge.py`
- Test: `tests/test_virtual_handles_and_aggregates.py`（新建）

**Interfaces:**
- Produces:
  - `dxf_utils.resolve_entity_handle_and_path(ent, insert_path: tuple[str, ...] = ()) -> tuple[str | None, list[str]]`：统一提取真实或虚拟实体的回溯句柄与 `insert_path`（当 `ent.dxf.handle` 为 `None` 或只读无法赋值时，挂入 `setattr(ent, "_cad2bim_resolved_handle", h)` 并提供 `get_effective_handle(ent) -> str | None`）；
  - `builder.ALLOWED_IFC_CLASSES` 扩充 `"IfcPlate"`, `"IfcMember"`；支持 `geometry_type == "aggregate_container"`（无自身 `Representation`，通过 `parent_id` 自动建立 `IfcRelAggregates`，且带有效聚合父级的子构件不重复写入 `IfcRelContainedInSpatialStructure`）；
  - `verifier.verify_ifc_independent` 自动统计 `aggregate_container_count`，仅对具几何表达的产品核对水密网格与 `expected_geometric_count`。

- [ ] **Step 1: 编写失败单测 `tests/test_virtual_handles_and_aggregates.py`**
  - 用例 1：构造整层包裹在 `INSERT` 块内的双线墙 + 门窗图块，运行 `detect_openings_in_view` 与 `apply_openings_to_walls`，断言所有 `door`、`window`、`opening_infill_wall` 的 `provenance["handles"]` 非空且 `audit_batch_with_p08` 的 `missing_handle_count == 0`；
  - 用例 2：构造 1 个 `IfcCurtainWall`（`geometry_type="aggregate_container"`）+ 2 个 `IfcPlate` + 2 个 `IfcMember`（`parent_id` 指向父幕墙），导出 IFC4 并执行 `verify_ifc_independent` 与 `compare_v01._extract_meshes_by_category`，断言 4 个子件全部递归归入 `window` 桶且 0 失败件。
- [ ] **Step 2: 运行单测确认 FAIL**
- [ ] **Step 3: 实现句柄继承修复与 IFC4 聚合导出支持**
  - 在 `opening_detector.py` 通道 A/B/C 遍历实体与 `virtual_entities()` 处统一调用 `get_effective_handle(ent)`，并在 `apply_openings_to_walls` 中将宿主墙 `handles` 与洞口 `handles` 去重合并写入 `opening_infill_wall`；
  - 在 `codex_bridge.py:audit_batch_with_p08` 中对 `aggregate_container` 及 `IfcPlate`/`IfcMember` 做只读 P08 映射适配（不改 `record_schema.py`）。
- [ ] **Step 4: 运行单测与既有 P08/verifier 回归测试确认全绿**
  Run: `$env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m pytest tests/test_virtual_handles_and_aggregates.py tests/test_anti_hallucination.py tests/test_prelim_readiness_and_verifier.py -v`
- [ ] **Step 5: 提交 `cad2bim-task-reviewer` 审查**

---

### Checkpoint 1（Wave 1 完成门禁）
- [ ] `compare_v01.py` 双口径报表在 `sample 001–005` 上跑通，建立【池化曲面 F1 + 1-to-1 实例 F1 + BIM-Edit 三轴分】基准表；
- [ ] `prelim 010` 单题复跑验证：`missing_handle_count` 从 `911` 降至 `0`；
- [ ] 全套回归 `pytest` 零新增失败。

---

### Task 3: 单向共享轴缺失配准（跨层无标签轴线差值 + 柱/梯核 1D-RANSAC）与分区轴跨比门禁

**Subagent:** `cad2bim-struct-implementer`（与 Task 4 并行运行于 Wave 2）

**Files:**
- Modify: `src/cad2bim/geo/grid_aligner.py`
- Test: `tests/test_grid_single_axis_and_partition.py`（新建）

**Interfaces:**
- Produces:
  - `align_floor_view(doc, view, spec, reference_frame=None) -> dict` 新增两项安全对齐能力：
    1. **单向轴 + 正交锚定（`alignment_mode = "single_axis_plus_ortho_ransac"`）**：当 `v_to_gx`（≥ 3 根，残差 ≤ 10 mm）已锁定 $s_x, t_x$ 但 `h_to_gy` 为空（如 `prelim 004` F5），依次尝试：① 本视图无气泡长横轴坐标集 `h_coords` 与 `ref_gy` 的一维平移差值直方图投票（命中 ≥ 3 条轴线且残差 ≤ 10 mm）；② 本视图柱多边形质心集与参考层柱质心集在 X 匹配（`≤ 80 mm`）配对下的 Y 向中位数平移（命中 ≥ 4 根同位柱且 MAD ≤ 15 mm）；
    2. **轴跨序列一致性门（`BlueprintAgent v1` `axis_span_sequence_gate`）**：当同一轴号在视图内出现多簇（如真实定位轴 vs 图例/详图伪轴）或带分区前缀（如 `D-1`, `2-A`）时，优先选取实测相邻间距命中 `spec["axis_spacings_mm"]`（误差 `≤ 10 mm`）的轴簇。

- [ ] **Step 1: 编写失败单测 `tests/test_grid_single_axis_and_partition.py`**
  - 用例 1：合成 F1（含 `1..6` 与 `A..D`）与 F5（仅含 `1..6` 轴号 + 4 根同位柱与无标签横轴线，整体平移 `(+50000, +80000)`），断言 `align_floor_view` 精确恢复 `transform_2d`（误差 `< 1 mm`），且绝不接受镜像反射；
  - 用例 2：合成含图例伪轴（间距 `3000`）与真实轴（间距 `3600` 吻合 `spec`）的视图，断言自动剔除图例伪轴。
- [ ] **Step 2: 运行单测确认 FAIL**
- [ ] **Step 3: 在 `src/cad2bim/geo/grid_aligner.py` 实现单轴正交锚定与轴跨序列过滤**
- [ ] **Step 4: 跑通单测并在 `prelim 004` 上实测对齐视图数与有效构件恢复情况**
  Run: `$env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m pytest tests/test_grid_single_axis_and_partition.py -v`
- [ ] **Step 5: 提交 `cad2bim-task-reviewer` 审查**

---

### Task 4: 平法梁四路截面解析（XREF 双行拼合 + 梁表 + 折线引线）、支座分跨与匈牙利全局匹配

**Subagent:** `cad2bim-struct-implementer`（与 Task 3 并行运行于 Wave 2，仅改 `beam_detector.py`）

**Files:**
- Modify: `src/cad2bim/elements/beam_detector.py`
- Test: `tests/test_beam_pingfa_and_spans.py`（新建）

**Interfaces:**
- Produces:
  - `_blk_has_beam_label` 放宽为：块内含 `_CENTRAL_LABEL_RE`、`_MARK_ONLY_RE`、`_BARE_SECTION_RE` 或梁文字图层（`尺寸标注-梁` / `BeamDim` / `梁表`）即允许展开；前缀正则扩充 `AKL|PTL|CTL|WL|TCL|KL|WKL|LL|XL|JZL|DL|JL|TL|BKL|KZL|JKL|L` 及连字符编号（`KL-1(3)`）；
  - `pair_split_two_line_beam_labels(marks: list[dict], bare: list[dict]) -> tuple[list[dict], list[dict], list[dict]]`：将空间紧邻且平行的“上行 `KL1(3)` + 下行 `300x750`”自动合成为 `central` 集中标注；
  - `parse_beam_schedule_table(doc_struct) -> dict[str, tuple[float, float]]`：解析全图《梁表 / 承台梁表》（如 `CTL1 -> (b_mm, h_mm)`）及总说明默认梁截面（如 `未注明的承台梁均为CTL1`）；
  - `heal_and_split_beams_at_supports(paired: list[dict], support_polys: list[Polygon]) -> list[dict]`：先愈合仅被正交次梁交叉口打断（缺口 `≤ 正交梁宽 + 40 mm`）的同宽共线梁段，再按柱/墙支座精确切分跨度；
  - `match_labels_to_chains_hungarian(chains, paired, ann, mark_table) -> dict`：结合宽度差、折线引线（`LEADER` + 2~3 点正交标注引出 `LWPOLYLINE`）、法向距离及 **`BlueprintAgent` `KL(N)` 跨数差惩罚**执行 `linear_sum_assignment` 全局最优绑定。

- [ ] **Step 1: 编写失败单测 `tests/test_beam_pingfa_and_spans.py`**
  - 用例 1（复刻 `prelim 001` 真凶）：在嵌套 XREF 块 `REF_TEST$0$尺寸标注-梁` 内放置分离的两条 `TEXT`（`'KL2(2)'` 与 `'300x750'`），断言 `extract_beam_annotations` 成功展开并合成为 `central`（`b_mm=300, h_mm=750, span_count=2`）；
  - 用例 2：一根 2 跨主梁被中间次梁打断成 4 段碎双线，传入 3 根支座柱后，断言愈合并按柱支座重切为精确 2 跨，且在密集平行梁场景下匈牙利匹配不串绑邻梁尺寸。
- [ ] **Step 2: 运行单测确认 FAIL**
- [ ] **Step 3: 在 `src/cad2bim/elements/beam_detector.py` 实现四路解析、支座分跨与匈牙利绑定**
  （在 `detect_beams_from_struct` 可选接收 `columns_by_storey` 支座轮廓，保持旧签名默认参数兼容）。
- [ ] **Step 4: 运行单测与 `test_frame_wp2_beam_propagation.py` 回归**
  Run: `$env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m pytest tests/test_beam_pingfa_and_spans.py tests/test_frame_wp2_beam_propagation.py -v`
- [ ] **Step 5: 提交 `cad2bim-task-reviewer` 审查**

---

### Checkpoint 2（Wave 2 完成门禁）
- [ ] `prelim 001` 复跑：`beam_height_fallback` 从 `818 / 818 (100%)` 大幅下降（目标 `< 25%`）；
- [ ] `prelim 004` 复跑：F5 单向轴视图成功对齐，有效构件从 `9` 件恢复为正常全楼规模且无碎片虚高；
- [ ] `sample 001–005` 梁类池化 F1 与实例 F1 双升、零回归。

---

### Task 5: MIF 图层名全局解码、结构共框切分、空心/叠合/打断板厚与降板扣洞及四通道基础

**Subagent:** `cad2bim-struct-implementer`（与 Task 6 并行运行于 Wave 3）

**Files:**
- Modify: `src/cad2bim/views/dxf_utils.py`
- Modify: `src/cad2bim/views/struct_splitter.py`
- Modify: `src/cad2bim/elements/slab_detector.py`
- Test: `tests/test_slab_bays_drop_and_footings.py`（新建）

**Interfaces:**
- Produces:
  - `dxf_utils.decode_layer_name(layer_name: str) -> str`（带缓存解码 AutoCAD `\M+5xxxx` / `\U+xxxx` 图层名与块名，并接入 `is_grid_line_layer`、`is_grid_bubble_layer`、`block_contains_grid`，彻底解决 `prelim 004` 等含 MIF 中文图层名图纸的结构轴网失明问题）；
  - `struct_splitter.py`：
    1. 使用 `decode_layer_name` 识别中文/MIF 结构图层；支持**单图框多结构平面共框切分**（当同一结构图框内出现多个独立楼层结构标题且对应不同轴网簇时按标题/轴网栅格切分子框，攻克 `prelim 001` `ST-25/ST-26` 共框 P07 拒收）；
    2. 升级默认/分区板厚与面层差解析：① 叠合板总厚优先（`'叠合板，其板厚为130mm,叠合层h=60mm'` 取 `130`）；② **空心楼盖分区板厚**（`'阴影区域 空心板厚度为290mm…其余部分空心板厚度为340mm'`，攻克 `sample 002`）；③ **同行打断说明空间拼合**（`'注：楼板厚度均为'` + 同行相邻 `'120mm'`，攻克 `sample 004`）；④ 排除 `'管道井...100mm'` 与 `'垫层'`；新增 `arch_struct_finish_diff_mm`；
  - `slab_detector.py`：
    1. **区域/格室精细板厚与结构板洞（`S-HOLE`/`HOLE`/`Pkpm_S_Hole`/对角交叉线）提取**：按官方题规“同类构件可拆分或合并”，**以 50 mm 几何精度为第一目标**，仅按不同板厚（含空心板阴影区 `290 mm` vs 普通区 `340 mm`、局部 `h=100/120/130` 格室）与不同标高（降板区）进行合理切分与扣洞，不做无收益碎化；
    2. **兑现降板几何生成**：替换 `slab_detector.py:1399-1411` 占位代码，融合：① 结构板图显式降板闭合框/`HATCH` 填充组 + 负标高文字；② 泛化 `run_drop_trial_v2.py` 的双尺度（`300/325 mm`）墙体封缝房间提取 + 面积守恒扣洞（`main_pieces + drop_pieces == original_area`），对已决策的卫生间/阳台降板区真实切出降板 `IfcSlab`；
    3. **四通道独立基础/承台**：在 `_extract_footings_from_struct` 扩充封闭 `LWPOLYLINE` + 基础 `INSERT` 块（`CT`/`DJ`/`J-`）+ 散 `LINE` `polygonize()` + 《承台/独基表》尺寸回填（兼容 MIF 解码后的 `'承台'` 图层）。

- [ ] **Step 1: 编写失败单测 `tests/test_slab_bays_drop_and_footings.py`**
  - 用例 1（MIF 图层名解码 + 叠合板/空心板/同行打断板厚解析）：覆盖 `\M+5...` 轴线/承台图层解码、`'叠合板，其板厚为130mm,叠合层h=60mm'` -> `130`、`'阴影区域 空心板厚度为290mm…其余部分空心板厚度为340mm'` -> `default=340, shaded=290`、同行拆开 `'注：楼板厚度均为'` + `'120mm'` -> `120`；
  - 用例 2（降板面积守恒切分）：给定二层主楼板、四面围合卫生间墙与决策条款 `'结构图降板 (-0.050m, 厚100mm)'`，断言主楼板被精确挖除卫生间区域且新增独立降板 `IfcSlab`，两者面积之和误差 `< 1 mm²`、无三维重叠；
  - 用例 3（散线+图块+MIF 图层承台提取）：4 条 `LINE` 围合承台 + `INSERT` 承台块均被识别为 `IfcFooting`。
- [ ] **Step 2: 运行单测确认 FAIL**
- [ ] **Step 3: 实现 MIF 解码、结构共框切分、板厚/降板切分与四通道基础提取**
- [ ] **Step 4: 运行单测与 `test_frame_wp3_slab_drop_and_subroof.py` / `test_frame_wp1_levels_and_splitter.py` 回归**
- [ ] **Step 5: 提交 `cad2bim-task-reviewer` 审查**

---

### Task 6: 正交异形暗柱（L/T/十字）、结构剪力墙 `S-WALL` + `P15` 墙拓扑归并及「结构-建筑错位自检」引擎

**Subagent:** `cad2bim-struct-implementer`（与 Task 5 并行运行于 Wave 3，与 Task 5 零文件写交集）

**Files:**
- Modify: `src/cad2bim/elements/column_detector.py`
- Modify: `src/cad2bim/elements/wall_detector.py`
- Modify: `src/cad2bim/adapters/codex_bridge.py`
- Create: `src/cad2bim/pipeline/cross_discipline_audit.py`（**新增：结构-建筑跨专业错位自检与人工快审队列引擎**）
- Test: `tests/test_orthogonal_columns_and_wall_fusion.py`（新建）

**Interfaces:**
- Produces:
  - `column_detector._valid_col_poly(poly: Polygon, has_nearby_col_mark: bool = False) -> Polygon | None`：保留原有矩形柱（`rectangularity >= 0.72`），同时对 `0.38 <= rectangularity < 0.72` 的闭合多边形检验**正交异形柱判据**（`simplify(5 mm)` 后顶点数 `6..12`、各边长度 `>= 180 mm`、相邻边正交夹角误差 `<= 3°`、肢厚 `180..550 mm`），满足则保留真实 L/T/十字截面；解码 MIF 柱图层名；新增 `parse_column_schedule_table(doc_struct)` 交叉核验 `KZ/YBZ/GBZ/AZ/TZ` 截面；
  - `wall_detector.py` + `codex_bridge.py`：
    1. 新增 `detect_shear_walls_from_struct(doc_struct, struct_info, storey_elev_map) -> dict[str, list[dict]]` 与 `fuse_arch_and_struct_walls(arch_walls, struct_walls)`，按 `VecFormer` BFR 规则与建筑墙融合（重叠 `> 55%` 以结构混凝土墙为准，地下室/筒体漏墙补齐）；
    2. 在 `codex_bridge.py` 新增只读桥接函数 `merge_collinear_wall_runs_via_codex(walls: list[dict], openings: list[dict]) -> list[dict]`：复用 `geo/wall_topology.py` 的角部 L/T 交点延伸修剪与无洞口打断的同厚共线墙段合并，压降 3~4 倍碎墙段并消除角部 50 mm 缺口；
  - `pipeline/cross_discipline_audit.py`：**结构-建筑错位自检引擎** `audit_arch_struct_alignment(elements, storeys, dual_levels=None, *, xy_tol_mm=50.0, z_tol_mm=50.0) -> dict`：
    1. 逐层 **XY 跨专业漂移检测**：利用 `STRtree` 检查结构柱/梁相对建筑墙网的系统性平移偏移 `(median_dx_mm, median_dy_mm)`、孤立悬空梁端（`BEAM_FLOATING_END`）、墙外孤柱（`COLUMN_OUTSIDE_ARCH_ENVELOPE`）、门窗撞柱（`OPENING_COLUMN_CLASH`）；
    2. 逐层 **Z 标高与竖向连续性自检**：上下层同位柱竖向断档/重叠（`COLUMN_VERTICAL_GAP` / `OVERLAP`）、梁顶与板顶异常错位（`SLAB_BEAM_TOP_OFFSET`）、板顶与 `dual_levels` 结构面/面层差不符（`SLAB_LEVEL_MISMATCH`）；
    3. 输出结构化 `status`（`OK` / `WARN` / `CRITICAL_DRIFT`）、分项统计与按严重度排序的 **Top 5%–10% 高可疑构件人工快审队列 (`review_queue`)**（100% 离线、零 `reference.ifc` 读取）。

- [ ] **Step 1: 编写失败单测 `tests/test_orthogonal_columns_and_wall_fusion.py`**
  - 用例 1（异形暗柱）：`600×600` 肢厚 `200` 的 L 形暗柱保留真实 6 顶点轮廓，细长走廊墙带继续拒绝；
  - 用例 2（P15 墙角修剪与共线归并）：转角差半墙厚双线墙严密闭合、三段无洞口共线碎墙合并为 1 段、有门洞处严格保留断口、全部 DXF `handles` 不丢失；
  - 用例 3（结构-建筑错位自检）：合成 3 类人工错位（整层结构柱系统平移 `+120 mm`、B1→F1 同位柱竖向断档 `590 mm`、楼板顶标高错扣面层偏差 `80 mm` + 门洞撞柱），断言 `audit_arch_struct_alignment` 全部精准检出并输出 `CRITICAL_DRIFT` 与排序后的 `review_queue`，正常对齐模型返回 `OK`。
- [ ] **Step 2: 运行单测确认 FAIL**
- [ ] **Step 3: 实现正交异形柱、柱表解析、结构剪力墙 BFR 融合、墙跑拓扑归并及 `cross_discipline_audit.py`**
- [ ] **Step 4: 运行单测与 `test_frame_wp4_column_and_gate.py` 回归**
- [ ] **Step 5: 提交 `cad2bim-task-reviewer` 审查**

---

### Checkpoint 3（Wave 3 完成门禁）
- [ ] 在 `sample 001–005`（同口径实跑 `run_pipeline_v01`）与 `prelim 001/004` 上实测验证：`prelim 004` MIF 中文图层结构图恢复、`sample 002` 空心板突破 `52%` 悬崖、`cross_discipline_audit` 在真实题上准确输出错位体检报告；所有构件 `failed_element_count == 0`。

---

### Task 7: 嵌套块楼梯与剖面平台标高、板边临空拓扑栏杆及幕墙召回与去重（严格对齐 `instruction.md`）

**Subagent:** `cad2bim-struct-implementer`（与 Task 8 并行运行于 Wave 4）

**Files:**
- Modify: `src/cad2bim/elements/stair_railing_detector.py`
- Modify: `src/cad2bim/elements/opening_detector.py`
- Test: `tests/test_stair_railing_and_curtain_parts.py`（新建）

**Interfaces:**
- Produces:
  - `stair_railing_detector.py`：
    1. 踏步线、`上/下` 指向文字与栏杆高度说明全部升级为支持嵌套 `INSERT` 块展开（包含块在 `'0'` 层如 `004` 的 `fstr` 块与 `prelim 001` 的 `LT01/LT02` 块）；
    2. 解除 `run_list[:2]` 硬截断，支持三跑/剪刀梯，并从建筑剖面视图踏步/平台标高标注匹配真实休息平台标高 `z_mid`（无剖面证据时再回退等分）；
    3. 新增 `detect_free_slab_edge_railings(slab_polys, walls, openings, curtains, storey_info, rail_h_mm)`：沿楼板/退台露台/挑空洞口外环扣除墙、门、幕墙占据边后，在临空边内侧 `200 mm` 检索双线/单线护栏图元生成连续 `IfcRailing`；
  - `opening_detector.py`：
    1. **遵循 `instruction.md`（「幕墙不用分出单根龙骨；门窗可用与洞口一致的实体块表示」）**：不按猜测间距强造 `IfcMember` 单根龙骨，集中补齐幕墙带漏检召回（含嵌套块与 MIF 图层），支持仅在图纸确有真实子构件时才通过 `IfcRelAggregates` 聚合；
    2. 消除幕墙带覆盖区间内的重复普通窗，修正门窗洞口宽高/标高对位偏差。

- [ ] **Step 1: 编写失败单测 `tests/test_stair_railing_and_curtain_parts.py`**
  - 用例 1：踏步线与 `'上'` 字封装在 `layer='0'` 的嵌套 `INSERT` 块内，断言检出完整梯段与平台；
  - 用例 2：一条 `3000×2700` 幕墙带含 1 根中竖梃，断言拆解为 1 个父 `IfcCurtainWall` + 边框/竖梃/横梁 `IfcMember` + 2 块 `IfcPlate` 且同位置重叠普通窗被自动吸收去重。
- [ ] **Step 2: 运行单测确认 FAIL**
- [ ] **Step 3: 实现块内楼梯+剖面平台、临空边栏杆与幕墙子件拆解去重**
- [ ] **Step 4: 运行单测确认全绿**
  Run: `$env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m pytest tests/test_stair_railing_and_curtain_parts.py -v`
- [ ] **Step 5: 提交 `cad2bim-task-reviewer` 审查**

---

### Task 8: `king` 智能体编排核心子包 —— 前瞻式关系台账（`RelationLedger`）、四族工程校验器与双模受限消歧闭环

**Subagent:** `cad2bim-agent-orchestrator-implementer`（与 Task 7 并行运行于 Wave 4，完全独立于 `src/cad2bim/agent/`）

**Files:**
- Create: `src/cad2bim/agent/__init__.py`
- Create: `src/cad2bim/agent/ledger.py`（`RelationRequirement`, `ConflictItem`, `RelationLedger`，实现 `BlueprintAgent v2 arXiv:2612.26617` §3-4 持久需求 ID $\iota_i$、受权修改域 $\Omega_i$ 与真值维护依赖重验图 $D_i$）
- Create: `src/cad2bim/agent/validators.py`（实现 `BlueprintAgent v1 arXiv:2609.07362` 四族可调用校验器：$C_{\text{axis}}$ 轴网跨比与单调性、$C_{\text{geo}}$ 主梁悬空端与孤立门窗、$C_{\text{anno}}$ `KL(N)` 跨数/梁宽/柱表一致性、$C_{\text{3D}}$ 上下层同位柱断档/梁穿洞口/层高单调性）
- Create: `src/cad2bim/agent/vector_cropper.py`（轴网感知局部矢量裁剪器：按冲突项毫米包围盒逆变换回源 DXF 局部窗口，输出【四周重贴轴号圆的高清局部 PNG】+【局部矢量/文字 JSON 摘要】，同时适配多模态 VLM 与纯文本国产 LLM！）
- Create: `src/cad2bim/agent/disambiguator.py`（受限 4 高层工具：`map_unknown_layers`、`bind_schedule_or_callout`、`resolve_storey_dual_levels`、`adjudicate_view_axes`；默认 `mode="offline_deterministic"` 零网络运行，支持环境变量配置 OpenAI-compatible 国产大模型内网端点）
- Test: `tests/test_agent_ledger.py`（新建，复刻 `BlueprintAgent v2` §5 Mechanism Analysis 的反事实不变量测试）

**Interfaces:**
- Produces:
  - `run_relation_ledger_loop(case_ctx: dict, elements: list[dict], storeys: list[dict], *, mode: str = "offline_deterministic", llm_client=None) -> tuple[list[dict], dict, list[dict]]`
    返回 `(revalidated_elements, ledger_report_dict, conflict_records)`。

- [ ] **Step 1: 编写失败单测 `tests/test_agent_ledger.py`**
  - 用例 1（越权编辑拦截 $\Omega_i$）：模拟消歧器试图篡改构件 `profile_mm` 顶点坐标，断言守卫（Guard）直接拒绝并保持原状态 $H_t$ 不变；
  - 用例 2（依赖重验 $D_i$）：当 `REQ-FAMILY-BIND-KL1` 更新了 `KL1` 截面高 `600 -> 750` 或某层 `struct_top_z_mm` 更新时，断言关联梁底标高与依赖校验项自动回到 `pending` 重算并复验通过，无关构件不受影响；
  - 用例 3（$C_{\text{3D}}$ 柱竖向断档检出与离线确定性修复）：模拟 `prelim 010` B1 柱顶 `-590 mm` 与 F1 柱底 `0.0 mm` 之间因结构板顶回退产生的断档冲突，$C_{\text{3D}}$ 生成结构化 `ConflictItem` 并在确定性证据充足时闭合柱顶标高。
- [ ] **Step 2: 运行单测确认 FAIL**
- [ ] **Step 3: 实现 `ledger.py`、`validators.py`、`vector_cropper.py` 与 `disambiguator.py`**
- [ ] **Step 4: 运行单测确认全绿**
  Run: `$env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m pytest tests/test_agent_ledger.py -v`
- [ ] **Step 5: 提交 `cad2bim-task-reviewer` 审查**

---

### Task 9: 全链路总装合流、`CADTransformer` Random-Layer 洗白泛化压测与 15 题（Sample 5 + Prelim 10）全量验收

**Subagent:** 先由 `cad2bim-struct-implementer` 完成 `pipeline_v01.py` 集成串联，再由 `cad2bim-eval-implementer` 运行洗白压测与双轨评测，最后由 `cad2bim-task-reviewer` 执行整分支终审（Wave 5 串行收官）。

**Files:**
- Modify: `src/cad2bim/pipeline_v01.py`（接入 Task 4 支座传参、Task 6 剪力墙/墙跑归并、Task 7 临空边栏杆输入、Task 8 `run_relation_ledger_loop` 离线门禁与 `relation_ledger.json` 写出）
- Create: `src/cad2bim/eval/perturbation_bench.py`（实现 `CADTransformer` CVPR 2022 Random Layer 图层名随机哈希洗白 + $90^\circ/180^\circ$ 整体旋转扰动评测协议）
- Create: `tests/test_random_layer_perturbation.py`

- [ ] **Step 1: 在 `pipeline_v01.py` 串联 Wave 2–4 新增接口并输出 `relation_ledger.json`**
- [ ] **Step 2: 编写并跑通 `tests/test_random_layer_perturbation.py`**
  对测试 DXF 将所有非轴网或全量图层重命名为 `OBF_L01..OBF_L40` 并整体旋转 $90^\circ$，验证无图层先验几何规则 + `map_unknown_layers` 图层特征画像分类器仍能稳定恢复主体结构。
- [ ] **Step 3: 批量重跑公开五题 `sample 001–005`（带 `--eval` 双口径诊断）与初赛盲测十题 `preliminary 001–010`**
  Run:
  - `$env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m pytest -q --tb=short`
  - `$env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m cad2bim.batch_v01 --pack-dir data/sample --out-root artifacts/wave5_sample_eval --workers 3 --eval`
  - `$env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m cad2bim.batch_v01 --pack-dir data/preliminary --out-root artifacts/wave5_prelim_pkg --workers 3 --package-zip artifacts/wave5_prelim_pkg/prelim_submission_wave5.zip`
- [ ] **Step 4: 调度 `cad2bim-task-reviewer` 执行整分支合规、零泄漏、水密性与提分收益终审**

---

## Risks and Mitigations（风险与对冲预案）

| 风险项 | 影响等级 | 对冲策略 |
| :--- | :---: | :--- |
| 4 路子智能体同时并发触发模型配额 `429 RESOURCE_EXHAUSTED` | 高 | 严格执行 **每波次 ≤ 2 个并发子智能体**；单文件确定性小任务可指定轻量 `flash` / 标准档，复杂几何与终审固定高能力档。 |
| 按跨切板（Bay Slabs）在梁线未完全闭合的楼层漏掉悬挑区/走廊板 | 高 | 采用“双层保底法”：已闭合梁墙格室生成分跨精细板区，外包络与闭合板区之差集（面积 `>= 2 m²`）自动作为悬挑/残余板区补齐，确保总投影覆盖率不低于原外包络板！ |
| 墙跑合并（`wall_topology`）把含门窗开洞的墙段跨洞合并导致洞口填实 | 中 | 合并共线墙段前以 `openings` 的 `void_profile_mm` 作为硬打断点，仅归并无贯穿门洞或已完成窗台/过梁三段切分后的连续实墙段。 |
| 官方评分对幕墙/楼梯只认外包实体或只认分解子件 | 中 | Task 2 确保父容器无重复几何、子件通过标准 `IfcRelAggregates` 聚合，无论官方解析器遍历顶层聚合还是遍历叶子几何均完全符合 IFC4 标准且不双计体积。 |
