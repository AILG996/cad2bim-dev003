# AI 读图与精确定位（开发003）执行方案 / Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在保留现有确定性 CAD2BIM 建模器的前提下，补齐“冻结确定性评测基准 → 全图目录与修订索引 → 证据图谱与切墙血缘 → 真实双图视觉审图（`deepseek-flash`）→ 联动副本试建与按组回滚 → 四组消融与泛化门禁”完整生产闭环，使 AI 先读懂施工图与补图关系，再由程序完成毫米级定位与水密 IFC 重建。

**Architecture:** 在建模流水线前新增无答案依赖的 `sheet_index`（全图与偏远补图发现）与 `evidence_graph`（6 类实体/关系/切墙血缘记录），升级 `vector_cropper` + `read_views`（复用 `MultiProviderClient.complete_json(..., role="vision", images=[...])`，模型仅绑定字符串 ID、严禁生成数值或坐标）；在建模后保留 `agent/__init__.py` 副本试建、复用只读 `geo/host_relink.py` 宿主核验、独立回读与原子回滚。默认 `offline_deterministic` 保持零网络与零密钥依赖；`openai_compatible` 按任务角色接入 `deepseek-flash` 并严格隔离 `off / shadow / commit`。

**Tech Stack:** Python 3.13, `ezdxf` (MIT), `shapely` (`STRtree`), `numpy`, `scipy`, `trimesh`, `matplotlib`, `ifcopenshell` (LGPL core), SQLite (optional read-only index with R-tree), `pytest`, OpenAI-compatible multimodal endpoint (`deepseek-flash` default).

**Spec:** [开发003_AI读图与精确定位实施方案.md](file:///C:/Users/lenovo/Documents/ChatGPT/deep%20seek/reports/dev003_ai_20261226/开发003_AI读图与精确定位实施方案.md)（配套 [复核说明.md](file:///C:/Users/lenovo/Documents/ChatGPT/deep%20seek/reports/dev003_ai_20261226/复核说明.md)、[shadow_api.py](file:///C:/Users/lenovo/Documents/ChatGPT/deep%20seek/reports/dev003_ai_20261226/shadow_api.py)、[nodes.json](file:///C:/Users/lenovo/Documents/ChatGPT/deep%20seek/reports/dev003_ai_20261226/pilot/nodes.json)、`dev003_joint_20261226/live/test_1..5.json` 及 `hosts_{sample,prelim}.json`）。

---

## Global Constraints

- **双线隔离铁律**：严禁修改 Codex 专属文件（`p01`–`p27`、`codex_cli.py`、`decisions*`、`io/{manifest,requirements,lines,blocks}.py`、`views/{catalog,view_index}.py`、`ifc_engine/{record_schema,records,readback}.py`、`geo/*` 除已允许的 `grid_aligner.py` / `elevation_extractor.py`）；`src/cad2bim/geo/host_relink.py`（17:00:23 已有外部更新）仅作为**只读依赖导入复用**，不得覆盖或重写。
- **零答案泄漏与零题号硬编码**：非 `eval` 源码绝不读取/引用 `reference.ifc`、`eval_v01_report.json`、`components.sqlite` 或任何诊断报告产物；生产规则严禁写死题号（如 `002`）或单图坐标/句柄（仅允许出现在隔离验收测试夹具中）。
- **坐标与权限铁律**：AI 只能返回枚举动作、字符串 ID 绑定与来源引用，严禁输出原始坐标、自由尺寸或代码；所有数值以内部统一 `mm` 由程序按矢量复量计算，不得用模型置信度覆盖明标尺寸。
- **密钥与内网降级**：凭据仅从环境变量读取（`DEEPSEEK_API_KEY` 等），产物统一经 `scrub_secrets()` 脱敏；默认 `offline_deterministic` 零外网请求；图片只发往显式授权的单一视觉端点，禁止跨提供方自动转图。
- **验收优先级**：P1 `LATEST_3D_INSPECTOR.html` 三维人工检查（100% 水密、0 非流形、0 建模失败、无缺层/错层/飞件/残缺屋面）→ P2 确定性 50 mm 量化指标 → P3 `pytest`。正式宣布前不写 `[已验收]`。
- **Shell 与并发规范**：Windows PowerShell 5.1 使用 `;` 而非 `&&`；命令前缀 `Set-Location 'd:\开发003'; $env:PYTHONUTF8='1'; $env:PYTHONPATH='src'`；并行子智能体不超过 2 路。
- **Git 策略**：工作区存在未提交改动（HEAD `ac3f16b`，分支 `codex/p25-p27-updates`）；禁止 `git reset` / `git checkout --`，仅在用户确认后提交。

## Review Focus

1. **同型号跨层污染**：修订补图仅替换 F2/F3 的 `C1519B` 与 F4 的 `C1528B` 时，F5 同型号 12 樘窗必须保持原值零误改（pinned in Task 2 & Task 4）。
2. **混合单位与 DXF 转义**：同一补图内标高用米（`+12.700`）、尺寸用毫米（`1000`）且含 MIF/`%%` 转义时，不得二次乘 1000 或漏解中文（pinned in Task 1 & Task 3）。
3. **同数值多来源歧义**：详情图中同时出现两个相同数字（如梁高 `900` 与另一处 `900` 或窗台 `1000` 与其他标注）时，`read_views` 必须拒收或返回 `requery`，严禁猜测绑定（pinned in Task 3）。
4. **评测随机熵假波动**：同一 IFC 连续两次评测必须 bit-for-bit 得出完全相同的 `pooled / official / coverage` 分值，且小承台不得按件数等权掩盖整层楼板覆盖率（pinned in Task 0）。
5. **切墙后宿主分离导致联动误贴**：窗的 `host_id` 指向已切分且距离 >1 m 的旧墙时，联动重建必须先经 `host_relink.restore_hosts` 核验，唯一可证才更新，否则保持 `held` 绝不乱贴最近墙（pinned in Task 2 & Task 4）。

---

## File Structure

| 文件 | 操作 | 职责 |
| --- | --- | --- |
| `src/cad2bim/eval/compare_v01.py` | Modify | 修复 `sample_surface` 未传 `seed` 的 OS 随机熵 bug；新增面积加权覆盖率字段（向后兼容） |
| `src/cad2bim/agent/sheet_index.py` | Create | 全 DXF 模型空间 + 布局扫描，发现常规楼层外补图、修订云线、标题/日期/版本/适用与保留范围及去重同源组 |
| `src/cad2bim/agent/contract_compiler.py` | Modify | 接入 `sheet_index` 摘要；为所有提取条款标注语义类型 `clause_kind`（赋值/下限/上限/条件/示例/引用/替换/保留/作废） |
| `src/cad2bim/agent/evidence_graph.py` | Create | 6 类结构化记录（`view / observation / clause / instance / relation / lineage`）、切墙映射与只读查询接口 |
| `src/cad2bim/agent/ledger.py` | Modify | 将触发范围从 `T3/unknown_default` 扩至 `T2/inferred`（`code_full_height_rule` / `code_high_window_rule`）及修订冲突，支持单实例作用域 |
| `src/cad2bim/agent/vector_cropper.py` | Modify | 增强双图渲染（平面红框目标图 + 原始详图），补齐 `MTEXT`、`LEADER`、带弧 `LWPOLYLINE` 及嵌套 `INSERT`，返回 `vector_tokens` 与 SHA256 |
| `src/cad2bim/agent/read_views.py` | Create | 生产化双图视觉审图器（`prepare_view_packet` / `validate_view_bindings` / `review_view_packet`），强白名单 ID 校验与分角色请求统计 |
| `src/cad2bim/agent/disambiguator.py` | Modify | 支持 `resolve_relation` / `complete_decision` 按需透传 `images` 到 `role="vision"`，分离 `relation_calls / vision_calls / table_calls / http_attempts` |
| `src/cad2bim/elements/opening_detector.py` | Modify | 接受前置修订证据覆盖，`height_mm >= 2400.0` 仅作 `T2/inferred` 候选而非终局落地窗 |
| `src/cad2bim/elements/beam_detector.py` | Modify | 接受受作用域限制的 `beam_soffit_mm` 修订证据与支座复核，禁止单剖面扩散到整条梁链 |
| `src/cad2bim/agent/__init__.py` | Modify | 联动试建窗洞/窗下墙/过梁/上部局部梁段；调用只读 `geo.host_relink.restore_hosts`；任一硬冲突整组原子回滚 |
| `src/cad2bim/pipeline_v01.py` & `src/cad2bim/batch_v01.py` | Modify | 串联前置 `sheet_index`、`evidence_graph`、`host_audit.json`、`vision_reviews.jsonl`；保持单题异常不阻断批处理 |
| `src/cad2bim/agent/validators.py` & `src/cad2bim/elements/slab_detector.py` | Modify | 初赛 6 题基础告警分类诊断（缺图/漏识/错层/误报），仅修真实漏识与厚/顶标高读取（零虚构基础） |
| `src/cad2bim/eval/perturbation_bench.py` | Modify | 扩充图框平移、节点乱序、图层洗白与标题改写压测，验证 AI 相对规则基线的真实增益 |

---

### Task 0: 冻结确定性评测基准（修复随机熵与面积加权覆盖率）

**Files:**
- Modify: `src/cad2bim/eval/compare_v01.py:820-835`, `src/cad2bim/eval/compare_v01.py:1265-1345`, `src/cad2bim/eval/compare_v01.py:1578-1600`, `src/cad2bim/eval/compare_v01.py:290-315`
- Test: `tests/test_eval_determinism_and_coverage.py`

**Interfaces:**
- Produces: `_compute_prf1(...)` 与 `_compute_official_railing_prf1(...)` 在同一输入下 100% 确定性；`coverage_categories[cat]` 保留原字段并新增 `area_weighted_pred_cov: float | None`、`area_weighted_ref_cov: float | None`、`area_weighted_coverage_f1: float | None`；顶层新增 `area_weighted_coverage_score_100: float`。

- [ ] **Step 1: Write the failing test**

```python
import trimesh
from cad2bim.eval.compare_v01 import _compute_prf1, _compute_official_railing_prf1, _compute_coverage_categories, _build_mesh_strtree

def test_prf1_and_railing_are_deterministic_without_global_rng():
    a = trimesh.creation.box(extents=[1000.0, 200.0, 3000.0])
    b = trimesh.creation.box(extents=[1000.0, 200.0, 3000.0]).apply_translation([25.0, 0.0, 0.0])
    res1 = _compute_prf1(a, b, tol_mm=50.0, n_query=2000)[0]
    res2 = _compute_prf1(a, b, tol_mm=50.0, n_query=2000)[0]
    assert res1 == res2
    idx_a, idx_b = _build_mesh_strtree(a), _build_mesh_strtree(b)
    r1 = _compute_official_railing_prf1(a, b, idx_a, idx_b, n_query=2000)
    r2 = _compute_official_railing_prf1(a, b, idx_a, idx_b, n_query=2000)
    assert r1 == r2

def test_area_weighted_coverage_not_swamped_by_small_footings():
    big_slab = trimesh.creation.box(extents=[20000.0, 20000.0, 120.0])
    tiny_bad_footings = [
        trimesh.creation.box(extents=[1000.0, 1000.0, 600.0]).apply_translation([i * 2000.0, 0.0, -3000.0])
        for i in range(10)
    ]
    pred_map = {c: [] for c in ("wall","slab","column","beam","door","window","stair","railing")}
    ref_map = {c: [] for c in pred_map}
    pred_map["slab"] = [big_slab, *tiny_bad_footings]
    ref_map["slab"] = [big_slab]
    cov, _ = _compute_coverage_categories(
        pred_map, ref_map,
        {"slab": _build_mesh_strtree(trimesh.util.concatenate(pred_map["slab"]))},
        {"slab": _build_mesh_strtree(big_slab)},
    )
    assert cov["slab"]["pred_coverage_rate"] < 0.2
    assert cov["slab"]["area_weighted_pred_cov"] > 0.90
```

- [ ] **Step 2: Run test to verify it fails**

Run: `Set-Location 'd:\开发003'; $env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m pytest -q tests/test_eval_determinism_and_coverage.py`
Expected: FAIL（`res1 != res2` 或缺少 `area_weighted_pred_cov`）。

- [ ] **Step 3: Implement deterministic `seed=` and area-weighted coverage**

- `_extract_ifc_eval_bundle`: 构建 `meshes`/`instances` 前对 `candidates` 按 `int(ent.id())` 排序，消除多线程 `iterator` 顺序抖动。
- `_compute_prf1`: 移除 `np.random.seed(42)`，改为 `sample_surface(pred_mesh, n_query_eff, seed=42)` 与 `sample_surface(ref_mesh, n_query_eff, seed=1042)`。
- `_compute_official_railing_prf1`: 移除 `np.random.seed(342)`，改为 `seed=342` 与 `seed=1342`。
- `_compute_coverage_categories`: 返回 `(cov_cats, score_100)` 不变（避免破坏既有调用签名），在 `cov_cats[cat]` 内写入 `area_weighted_pred_cov` / `area_weighted_ref_cov` / `area_weighted_coverage_f1`（沿用现有 `mean_pred_cov` / `mean_ref_cov` 面积加权口径计算），并在 `eval_v01_report.json` 写出 `area_weighted_coverage_score_100`。

- [ ] **Step 4: Run test & existing eval tests**

Run: `Set-Location 'd:\开发003'; $env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m pytest -q tests/test_eval_determinism_and_coverage.py tests/test_eval_system_accuracy.py`
Expected: PASS，且连续两次对同一 `004.ifc` 执行评测得到 `0.00` 差值。

- [ ] **Step 5: Snapshot baseline comparison (no commit yet)**

用修复后的确定性 `compare_v01.py` 对 `run_20261226_161515`（现基线 A）重评一次并记录固定 JSON（后续 Task 6 全部对照均基于同一份评估器版本）。

---

### Task 1: 全 DXF 图纸目录与修订索引（`sheet_index.py` + `contract_compiler.py`）

**Files:**
- Create: `src/cad2bim/agent/sheet_index.py`
- Modify: `src/cad2bim/agent/contract_compiler.py`
- Test: `tests/test_sheet_index_and_clauses.py`

**Interfaces:**
- Produces in `sheet_index.py`:
  - `build_sheet_index(doc_arch, doc_struct=None, *, arch_sha256: str = "", struct_sha256: str = "", known_bboxes: list[list[float]] | None = None, client=None, mode: str = "offline_deterministic") -> dict`
  - 返回结构：`{"schema_version": "1.0", "views": list[dict], "revisions": list[dict], "unassigned_regions": list[dict], "dedup_groups": list[dict], "coverage_summary": dict}`。
  - 每条 `view` / `revision` 含：`view_id`, `source_file`, `source_sha256`, `layout_name`, `bbox_mm`, `sheet_kind` (`plan|struct_plan|section|elevation|detail|schedule|general_notes|revision|unknown`), `title`, `revision_id`, `date`, `scope_floors`, `axis_span`, `replaces_scope`, `retains_scope`, `units_declared`, `dedup_group_id`, `outside_known_frames: bool`。
- Produces in `contract_compiler.py`:
  - `classify_clause_kind(text: str) -> str` 返回枚举：`explicit_assign | lower_bound | upper_bound | condition | example | reference | replace | retain | void`。
  - `compile_building_contract(..., sheet_index: dict | None = None)` 保留全部既有键，新增 `sheet_index_summary` 与带 `clause_kind` 的 `clauses` 数组；只有 `explicit_assign`（及经作用域验证的 `replace`）允许写入全局默认值。

- [ ] **Step 1: Write the failing test**

```python
import ezdxf
from cad2bim.agent.sheet_index import build_sheet_index
from cad2bim.agent.contract_compiler import classify_clause_kind

def test_discovers_far_away_r1_revision_and_dedups_arch_struct():
    doc_a = ezdxf.new("R2010")
    doc_s = ezdxf.new("R2010")
    for doc in (doc_a, doc_s):
        msp = doc.modelspace()
        msp.add_lwpolyline([(0,0),(10000,0),(10000,8000),(0,8000)], close=True)
        msp.add_text("首层建筑平面图", dxfattribs={"insert": (2000, -500), "height": 300})
        # Far-away R1 revision sheet (>200m from known floor plan)
        rx0, ry0 = 250000.0, 120000.0
        msp.add_lwpolyline([(rx0,ry0),(rx0+20000,ry0),(rx0+20000,ry0+12000),(rx0,ry0+12000)], close=True)
        msp.add_text("教学楼 建筑门窗—梁节点几何协调修订 R1 2026-11-22", dxfattribs={"insert": (rx0+500, ry0+11000), "height": 250})
        msp.add_text("仅替代二至四层 A 轴 3～4 轴，五层保留原图。标高以米计，其余尺寸以毫米计。", dxfattribs={"insert": (rx0+500, ry0+10200), "height": 180})
    idx = build_sheet_index(doc_a, doc_s, arch_sha256="aaa", struct_sha256="bbb", known_bboxes=[[0,0,10000,8000]])
    revs = idx["revisions"]
    assert len(revs) == 1  # arch + struct duplicate counts as 1 dedup_group
    assert revs[0]["outside_known_frames"] is True
    assert revs[0]["date"] == "2026-11-22"
    assert set(revs[0]["scope_floors"]) == {"F2", "F3", "F4"}
    assert revs[0]["retains_scope"]["floors"] == ["F5"]
    assert revs[0]["units_declared"] == {"elevation": "m", "dimension": "mm"}
    assert len(idx["dedup_groups"]) == 1

def test_clause_kind_distinguishes_condition_and_assignment():
    assert classify_clause_kind("所有结构板面低于建筑面层50mm以上时（含卫生间），回填部分需采用轻质填料") == "condition"
    assert classify_clause_kind("建筑完成面较结构板面高50mm") == "explicit_assign"
    assert classify_clause_kind("未注明处仅替代二至四层A轴3~4轴") == "replace"
    assert classify_clause_kind("五层其余原型号按原图处理") == "retain"
    assert classify_clause_kind("原旧图作废") == "void"
    assert classify_clause_kind("栏杆高度不应低于1100mm") == "lower_bound"
    assert classify_clause_kind("详闷顶层同位置处") == "reference"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `Set-Location 'd:\开发003'; $env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m pytest -q tests/test_sheet_index_and_clauses.py`
Expected: FAIL with `ModuleNotFoundError: cad2bim.agent.sheet_index`.

- [ ] **Step 3: Implement `sheet_index.py` and `classify_clause_kind` in `contract_compiler.py`**

- 遍历 `doc.modelspace()` 及 `doc.layouts` 中非 `Model` 布局，解耦 `decode_dxf_escapes` 与嵌套块文字，按封闭矩形图框 + 标题邻近 + 孤立文字/线条空间聚类（DBSCAN/网格桶，跨距 >20 m 独立成区）生成候选区域。
- 对无图框/无图号的独立小图保留进 `unassigned_regions`（不得丢弃）；识别修订关键词（`修订|变更|补充|协调|替代|作废|保留|R\d`）与日期 `YYYY-MM-DD`、混合单位声明、适用/保留楼层与轴跨。
- 跨专业去重：标准化标题 + 正文哈希相同且分属 `arch`/`struct` 时合并为同一 `dedup_group_id`（保留双方来源列表）。
- `contract_compiler.py` 的 `_find_matching_quote_for_field` 在 `clause_kind in {"condition", "example", "reference", "void"}` 时拒绝写入全局常量。

- [ ] **Step 4: Run test to verify it passes**

Run: `Set-Location 'd:\开发003'; $env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m pytest -q tests/test_sheet_index_and_clauses.py tests/test_phase2_contract_and_vlm.py`
Expected: PASS。

---

### Task 2: 证据图谱、切墙血缘与扩面触发队列（`evidence_graph.py` + `ledger.py`）

**Files:**
- Create: `src/cad2bim/agent/evidence_graph.py`
- Modify: `src/cad2bim/agent/ledger.py:594-715`
- Test: `tests/test_evidence_graph_and_triggers.py`

**Interfaces:**
- Produces in `evidence_graph.py`:
  - `class EvidenceGraph`:
    - `record_view(view: dict) -> str`
    - `record_observation(obs: dict) -> str`
    - `record_clause(clause: dict) -> str`
    - `record_instance(inst: dict) -> str`
    - `record_relation(rel: dict) -> str`
    - `record_lineage(old_id: str, new_ids: list[str], *, reason: str, handles: list[str] = ()) -> None`
    - `resolve_lineage(entity_id: str) -> list[str]`（环安全 BFS）
    - `query_objects_in_bbox(project: str, bbox_xyz_mm: tuple[float, float, float, float, float, float], categories: set[str] | None = None) -> list[dict]`
    - `audit_hosts_readonly(elements: list[dict]) -> dict`（内部只读调用 `cad2bim.geo.host_relink.WallIndex` / `restore_hosts` 汇总 `checked / separated_gt_50mm / separated_gt_1m / relinkable / held`，**不修改** `host_relink.py`）
    - `to_dict() -> dict`（可 JSON 序列化写入 `evidence_graph.json`）
- Modifies in `ledger.py`:
  - `enqueue_field_evidence_issues(elements, *, walls_by_storey=None, include_inferred_sills: bool = True, revision_scopes: list[dict] | None = None) -> list[dict]`
  - 将 `code_full_height_rule`、`code_high_window_rule`（`T2/inferred`）及命中 `revision_scopes` 的窗纳入队列；按 `revision_scopes` 命中的目标生成单实例/局部轴跨 `issue_id`（严禁混入未受影响的 `F5` 同型号窗）。

- [ ] **Step 1: Write the failing test**

```python
from cad2bim.agent.evidence_graph import EvidenceGraph
from cad2bim.agent.ledger import RelationLedger

def test_lineage_survives_multi_split_and_cycle_safe():
    g = EvidenceGraph(project="syn")
    g.record_lineage("W-F2-RAW", ["W-F2-A", "W-F2-B"], reason="opening_split", handles=["H1"])
    g.record_lineage("W-F2-A", ["W-F2-A1", "W-F2-A2"], reason="col_split", handles=["H1"])
    assert set(g.resolve_lineage("W-F2-RAW")) == {"W-F2-A1", "W-F2-A2", "W-F2-B"}

def test_ledger_queues_inferred_full_height_and_isolates_revision_scope():
    els = [
        {"element_id": "DW-F4-001", "category": "window", "storey_id": "F4", "sill_mm": 0.0,
         "center_mm": [13600.0, 0.0], "provenance": {"code": "C1528B", "field_evidence": {
             "sill_height_mm": {"value": 0.0, "tier": "T2", "status": "inferred", "source": "code_full_height_rule"}}}},
        {"element_id": "DW-F5-001", "category": "window", "storey_id": "F5", "sill_mm": 900.0,
         "center_mm": [13600.0, 0.0], "provenance": {"code": "C1519B", "field_evidence": {
             "sill_height_mm": {"value": 900.0, "tier": "T3", "status": "unknown_default", "source": "default_900"}}}},
        {"element_id": "DW-F2-001", "category": "window", "storey_id": "F2", "sill_mm": 900.0,
         "center_mm": [13600.0, 0.0], "provenance": {"code": "C1519B", "field_evidence": {
             "sill_height_mm": {"value": 900.0, "tier": "T3", "status": "unknown_default", "source": "default_900"}}}},
    ]
    rev_scopes = [{"revision_id": "R1", "scope_floors": ["F2", "F3", "F4"], "axis_bbox_xy_mm": [12200.0, -500.0, 15000.0, 500.0]}]
    ledger = RelationLedger()
    issues = ledger.enqueue_field_evidence_issues(els, include_inferred_sills=True, revision_scopes=rev_scopes)
    ids = {it["issue_id"]: it for it in issues}
    assert any("DW-F4-001" in it["affected_element_ids"] for it in issues)
    rev_hits = [it for it in issues if it.get("code") == "REVISION_SCOPE_REVIEW"]
    assert len(rev_hits) == 2
    assert all("DW-F5-001" not in it["affected_element_ids"] for it in rev_hits)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `Set-Location 'd:\开发003'; $env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m pytest -q tests/test_evidence_graph_and_triggers.py`
Expected: FAIL。

- [ ] **Step 3: Implement `evidence_graph.py` and extend `ledger.py`**

- `EvidenceGraph` 在内存维护 6 个有序字典，支持 `audit_hosts_readonly()` 只读调用 `cad2bim.geo.host_relink.restore_hosts`，输出脱敏汇总（严禁在日志中泄露无用大几何或秘钥）。
- `ledger.py` 新增 `is_opening_inferred_or_default_sill(el)`（兼容原 `is_opening_default_sill` 不改语义），并对 `revision_scopes` 生成独立 `REVISION_SCOPE_REVIEW` 任务，附带 `revision_id` 与作用域 `bbox_mm`；`enqueue_field_evidence_issues` 默认保持向后兼容（`include_inferred_sills=True` 仅增加待审问题，不改几何）。

- [ ] **Step 4: Run test & existing ledger tests**

Run: `Set-Location 'd:\开发003'; $env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m pytest -q tests/test_evidence_graph_and_triggers.py tests/test_agent_ledger.py`
Expected: PASS。

---

### Task 3: 双图矢量切片增强与真实视觉审图器（`vector_cropper.py` + `read_views.py` + `disambiguator.py`）

**Files:**
- Modify: `src/cad2bim/agent/vector_cropper.py`
- Create: `src/cad2bim/agent/read_views.py`
- Modify: `src/cad2bim/agent/disambiguator.py`
- Test: `tests/test_read_views_vision_guard.py`

**Interfaces:**
- Produces in `vector_cropper.py`:
  - `render_view_pair_pngs(doc_arch, *, plan_bbox_mm, target_outline_mm, detail_bbox_mm, mat=None, dpi: int = 160) -> dict`
  - 返回：`{"plan_png": bytes, "detail_png": bytes, "plan_sha256": str, "detail_sha256": str, "detail_tokens": list[dict], "plan_tokens": list[dict], "crop_meta": dict}`（支持 `LINE`, 带 bulge 圆弧离散化的 `LWPOLYLINE`, `TEXT`, `MTEXT`, `LEADER`, 及 `max_depth=3` 的嵌套 `INSERT`）。
- Produces in `read_views.py`:
  - `prepare_view_packet(item: dict, *, plan_png: bytes, detail_png: bytes) -> tuple[dict, list[bytes]]`
  - `validate_view_bindings(item: dict, answer: dict, expected_whitelist: dict[str, set[str]]) -> tuple[str, dict[str, str]]`（状态：`shadow_match | reject_evidence | invalid_schema | wrong_scope | requery | abstain`）
  - `review_view_packet(client, item: dict, *, plan_png: bytes, detail_png: bytes, expected_ids: dict[str, str] | None = None, timeout_s: float = 25.0) -> dict`
  - **关键硬检查**：校验 `call_history` 新增恰好 1 条记录且 `has_images is True and role == "vision" and ok is True`；若 `images` 缺失或未走视觉通道，强制返回 `status="missing_visual_reply"`。严禁在 `payload` 中泄露现模型数值、拟修值或参考答案。
- Modifies in `disambiguator.py`:
  - `complete_decision(..., images: list[bytes] | None = None)` 透传 `images` 到 `complete_json`；`MultiProviderClient` 新增 `telemetry_counters()` 返回分项计数：`{"relation_calls", "vision_calls", "table_calls", "http_attempts"}`。
  - `resolve_relation(..., images: list[bytes] | None = None)` 在提供图像时自动走 `role="vision"` 通道（离线模式零调用不变）。

- [ ] **Step 1: Write the failing test**

```python
import base64, json
from cad2bim.agent.disambiguator import MultiProviderClient, ProviderConfig
from cad2bim.agent.read_views import review_view_packet

def _png():
    return b"\x89PNG\r\n\x1a\n" + b"0" * 32

def _base_item():
    return {
        "packet_id": "F4_EE28",
        "scope": {"storey_id": "F4", "axis_x_span_mm": [12200.0, 15000.0]},
        "plan": {"mark": {"handle": "E86C", "text": "C1528B"}, "outline_handle": "E869"},
        "detail_tokens": [
            {"handle": "EE28", "text": "四层 C1528B 节点"},
            {"handle": "EE6C", "text": "+11.700"},
            {"handle": "EE71", "text": "+12.700"},
            {"handle": "EE76", "text": "+15.500"},
            {"handle": "EE7B", "text": "+15.550"},
            {"handle": "EE5B", "text": "1000"},
            {"handle": "EE5C", "text": "900"},
            {"handle": "EE7D", "text": "净距50"},
        ],
        "schedule_row": [{"handle": "EEEC", "text": "1500x2800"}],
        "unit_note": {"handle": "U1", "text": "标高以米计，其余尺寸以毫米计"},
        "revision_clauses": ["仅替代二至四层 A 轴 3~4 轴"],
    }

def _mock_client(reply_fn):
    cfg = ProviderConfig(name="mock", base_url="https://mock.invalid/v1", model="mock-vlm")
    return MultiProviderClient(providers=[cfg], transport=reply_fn, env={})

def test_review_view_packet_sends_two_pngs_and_rejects_bad_bindings():
    item = _base_item()
    p_png, d_png = _png(), _png() + b"1"
    exp = {"plan_mark":"E86C","detail_title":"EE28","schedule_size":"EEEC",
           "finish":"EE6C","sill_level":"EE71","head_level":"EE76",
           "beam_soffit":"EE7B","sill_dimension":"EE5B","gap_note":"EE7D"}

    # 1. Valid 2-image byte-exact roundtrip
    def ok_tx(req, timeout_s):
        body = json.loads(req.data)
        blocks = body["messages"][1]["content"]
        assert len(blocks) == 3
        dec = [base64.b64decode(b["image_url"]["url"].split(",",1)[1]) for b in blocks[1:]]
        assert dec == [p_png, d_png]
        return 200, json.dumps({"choices":[{"message":{"content":json.dumps({"packet_id":"F4_EE28","decision":"link","bindings":exp})}}]})
    c = _mock_client(ok_tx)
    r = review_view_packet(c, item, plan_png=p_png, detail_png=d_png, expected_ids=exp)
    assert r["status"] == "shadow_match" and r["committed"] is False
    assert c.telemetry_counters()["vision_calls"] == 1

    # 2. Beam depth (EE5C=900) confused as sill_dimension -> reject_evidence
    bad = dict(exp, sill_dimension="EE5C")
    r_bad = review_view_packet(_mock_client(lambda req, t: (200, json.dumps({"choices":[{"message":{"content":json.dumps({"packet_id":"F4_EE28","decision":"link","bindings":bad})}}]}))), item, plan_png=p_png, detail_png=d_png, expected_ids=exp)
    assert r_bad["status"] == "reject_evidence"

    # 3. Extra numeric/coord field -> invalid_schema
    r_num = review_view_packet(_mock_client(lambda req, t: (200, json.dumps({"choices":[{"message":{"content":json.dumps({"packet_id":"F4_EE28","decision":"link","bindings":exp,"sill_mm":1000})}}]}))), item, plan_png=p_png, detail_png=d_png, expected_ids=exp)
    assert r_num["status"] == "invalid_schema"

    # 4. Wrong packet_id -> wrong_scope
    r_sc = review_view_packet(_mock_client(lambda req, t: (200, json.dumps({"choices":[{"message":{"content":json.dumps({"packet_id":"F2_ED7C","decision":"link","bindings":exp})}}]}))), item, plan_png=p_png, detail_png=d_png, expected_ids=exp)
    assert r_sc["status"] == "wrong_scope"

    # 5. Cross-storey abstain -> abstain
    r_ab = review_view_packet(_mock_client(lambda req, t: (200, json.dumps({"choices":[{"message":{"content":json.dumps({"packet_id":"F4_EE28","decision":"abstain","bindings":{}})}}]}))), item, plan_png=p_png, detail_png=d_png, expected_ids=exp)
    assert r_ab["status"] == "abstain"

    # 6. Duplicate numeric token ("1000" appears twice) without expected_ids -> requery
    item_dup = dict(item, detail_tokens=[*item["detail_tokens"], {"handle": "EE99", "text": "1000"}])
    r_dup = review_view_packet(_mock_client(ok_tx), item_dup, plan_png=p_png, detail_png=d_png)
    assert r_dup["status"] in ("requery", "reject_evidence")

    # 7. Transport timeout -> transport_exception
    def boom(req, t): raise TimeoutError("simulated")
    r_to = review_view_packet(_mock_client(boom), item, plan_png=p_png, detail_png=d_png, expected_ids=exp)
    assert r_to["status"] in ("transport_exception", "missing_visual_reply")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `Set-Location 'd:\开发003'; $env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m pytest -q tests/test_read_views_vision_guard.py`
Expected: FAIL。

- [ ] **Step 3: Implement `vector_cropper.py` pair renderer, `read_views.py`, and `disambiguator.py` counters**

- `read_views.py` 复用 `shadow_api.py` 的系统提示与白名单校验协议，同时扩展为生产双模式：当无 `expected_ids` 时，由本地确定性尺寸链验算器检查绑定引用的文本是否满足 `unit_note` 换算后 `head - sill == height`、`beam_soffit - head == gap` 且无多处歧义重复数值；否则降级返回 `requery` / `reject_evidence`。
- `vector_cropper.py` 确保无 `matplotlib` 场景仍安全返回 `vector_tokens` 并优雅降级；对带弧 `LWPOLYLINE` 按 `ezdxf.math` 或 bulge 角采样离散，支持 `MTEXT` 与 `LEADER` 及嵌套 `INSERT`。
- `disambiguator.py` 增加 `telemetry_counters()`，在 `complete_json` 每次实际尝试发送 HTTP 时累加 `http_attempts`，按 `role` 累加 `vision_calls` / `table_calls` / `relation_calls`；`resolve_relation` 接收 `images` 时透传给 `complete_decision`。

- [ ] **Step 4: Run test & existing VLM tests**

Run: `Set-Location 'd:\开发003'; $env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m pytest -q tests/test_read_views_vision_guard.py tests/test_phase2_contract_and_vlm.py`
Expected: PASS。

---

### Task 4: 前置修订注入、联动副本试建与原子回滚（`opening_detector` + `beam_detector` + `agent/__init__` + `pipeline_v01`）

**Files:**
- Modify: `src/cad2bim/elements/opening_detector.py:415-465`
- Modify: `src/cad2bim/elements/beam_detector.py`
- Modify: `src/cad2bim/agent/__init__.py`
- Modify: `src/cad2bim/pipeline_v01.py` & `src/cad2bim/batch_v01.py`
- Test: `tests/test_revision_rebuild_rollback.py`

**Interfaces:**
- Consumes: Task 1 `build_sheet_index`, Task 2 `EvidenceGraph`, Task 3 `render_view_pair_pngs` + `review_view_packet`, read-only `cad2bim.geo.host_relink.restore_hosts`.
- Produces:
  - `apply_revision_packet_trial(elements: list[dict], revision_binding: dict, storeys: list[dict], *, case_ctx: dict) -> tuple[bool, str | None, list[dict], dict]`（联动修改目标窗上下口 + 同跨洞口/窗下墙/过梁 + 正交重叠局部梁底，调用 `restore_hosts` 审计并校验水密/净距/碰撞；任一新增强冲突整组回滚并返回原因）。
  - `pipeline_v01.py` 在 `odir` 额外输出（全部经 `_scrub_artifact_secrets` 脱敏）：`sheet_index.json`, `evidence_graph.json`, `host_audit.json`, `vision_reviews.jsonl`；并在 `run_pipeline_v01` 汇总 `telemetry_counters`。
  - `batch_v01.py` 确保单题抛出未捕获异常时记录 `status="failed"` 并继续执行后续题目（不中断整批）。

- [ ] **Step 1: Write the failing test**

```python
from cad2bim.agent import apply_revision_packet_trial

def test_coupled_revision_trial_updates_only_scoped_window_and_beam_segment():
    # Isolated synthetic fixture mirroring F2/F3/F4 A-axis 3-4 window-beam coordination (F5 preserved)
    elements = [
        {"element_id": "W-F4-01", "category": "wall", "storey_id": "F4", "unit": "mm",
         "geometry_type": "vertical_extrusion", "thickness_mm": 200.0,
         "profile_mm": [[12000,-100],[12850,-100],[12850,100],[12000,100]], "z_bottom_mm": 11700.0, "z_top_mm": 15600.0,
         "provenance": {"file":"architecture.dxf","view_id":"F4","handles":["W1"]}},
        {"element_id": "DW-F4-01", "category": "window", "storey_id": "F4", "unit": "mm",
         "host_id": "W-F4-01", "width_mm": 1500.0, "height_mm": 2800.0, "host_thickness_mm": 200.0,
         "sill_mm": 0.0, "z_bottom_mm": 11700.0, "z_top_mm": 14500.0,
         "void_profile_mm": [[12850,-100],[14350,-100],[14350,100],[12850,100]],
         "provenance": {"code":"C1528B","file":"architecture.dxf","view_id":"F4","handles":["E869"]}},
        {"element_id": "DW-F5-01", "category": "window", "storey_id": "F5", "unit": "mm",
         "host_id": "W-F5-01", "width_mm": 1500.0, "height_mm": 1900.0, "host_thickness_mm": 200.0,
         "sill_mm": 900.0, "z_bottom_mm": 17400.0, "z_top_mm": 19300.0,
         "void_profile_mm": [[12850,-100],[14350,-100],[14350,100],[12850,100]],
         "provenance": {"code":"C1519B","file":"architecture.dxf","view_id":"F5","handles":["F5W"]}},
        {"element_id": "B-F5-01", "category": "beam", "storey_id": "F5", "unit": "mm",
         "z_bottom_mm": 15750.0, "z_top_mm": 16450.0, "height_mm": 700.0,
         "centerline_mm": [[12200,0],[15000,0]], "fallback_reasons": ["beam_height_fallback"],
         "provenance": {"handles":["B1"]}},
        {"element_id": "B-F5-OTHER", "category": "beam", "storey_id": "F5", "unit": "mm",
         "z_bottom_mm": 15750.0, "z_top_mm": 16450.0, "height_mm": 700.0,
         "centerline_mm": [[15000,0],[18000,0]], "fallback_reasons": ["beam_height_fallback"],
         "provenance": {"handles":["B2"]}},
    ]
    rev = {"target_element_id": "DW-F4-01", "z_bottom_mm": 12700.0, "z_top_mm": 15500.0,
           "sill_mm": 1000.0, "beam_id": "B-F5-01", "beam_soffit_mm": 15550.0, "gap_mm": 50.0, "tolerance_mm": 1.0}
    ok, reason, out, info = apply_revision_packet_trial(elements, rev, [], case_ctx={})
    assert ok is True and reason is None
    by_id = {e["element_id"]: e for e in out}
    assert by_id["DW-F4-01"]["z_bottom_mm"] == 12700.0 and by_id["DW-F4-01"]["z_top_mm"] == 15500.0
    assert by_id["B-F5-01"]["z_bottom_mm"] == 15550.0 and by_id["B-F5-01"]["height_mm"] == 900.0
    assert by_id["B-F5-OTHER"]["z_bottom_mm"] == 15750.0  # non-propagation across beam chain!
    assert by_id["DW-F5-01"]["z_bottom_mm"] == 17400.0    # F5 retained zero mutation!

def test_coupled_revision_trial_rolls_back_on_beam_clash():
    elements = [
        {"element_id": "DW-F4-01", "category": "window", "storey_id": "F4", "unit": "mm",
         "width_mm": 1500.0, "height_mm": 2800.0, "sill_mm": 0.0, "z_bottom_mm": 11700.0, "z_top_mm": 14500.0,
         "void_profile_mm": [[12850,-100],[14350,-100],[14350,100],[12850,100]], "provenance": {"handles":["E869"]}},
        {"element_id": "B-F5-01", "category": "beam", "storey_id": "F5", "unit": "mm",
         "z_bottom_mm": 15400.0, "z_top_mm": 16450.0, "height_mm": 1050.0,
         "centerline_mm": [[12200,0],[15000,0]], "fallback_reasons": [], "provenance": {"handles":["B1"]}},
    ]
    # Window head (15500) penetrates beam soffit (15400) with no explicit soffit revision allowed
    rev = {"target_element_id": "DW-F4-01", "z_bottom_mm": 12700.0, "z_top_mm": 15500.0,
           "sill_mm": 1000.0, "beam_id": "B-F5-01", "beam_soffit_mm": None}
    ok, reason, out, _ = apply_revision_packet_trial(elements, rev, [], case_ctx={})
    assert ok is False and "clash" in (reason or "").lower()
    assert out[0]["z_bottom_mm"] == 11700.0  # untouched rollback
```

- [ ] **Step 2: Run test to verify it fails**

Run: `Set-Location 'd:\开发003'; $env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m pytest -q tests/test_revision_rebuild_rollback.py`
Expected: FAIL。

- [ ] **Step 3: Implement coupled trial-rebuild, `opening_detector` soft inference, and pipeline wiring**

- 在 `opening_detector.py` 标明 `code_full_height_rule` 的 `T2/inferred` 可被显式修订证据覆盖（`revision_overrides` 参数，默认 `None` 保持零副作用）。
- 在 `agent/__init__.py` 实现 `apply_revision_packet_trial`（深拷贝操作，同步重算窗洞上下口、窗下墙顶、过梁墙底/顶及指定梁段 `z_bottom_mm` / `height_mm`；调用 `restore_hosts` 复核宿主；校验 `head <= beam_soffit` 与 `z_top > z_bottom`；不扩散到邻跨梁）。
- 在 `pipeline_v01.py` 串接 `build_sheet_index` → `compile_building_contract(..., sheet_index=...)` → 建模 → `EvidenceGraph` + `audit_hosts_readonly` → 在 `ai_mode == "openai_compatible"` 且有待审双图包时运行 `review_view_packet`（`shadow` 只写 `vision_reviews.jsonl` 不改几何；`commit` 走 `apply_revision_packet_trial` 并复核水密回读）。

- [ ] **Step 4: Run test & 002 R1 isolated acceptance fixture**

Run: `Set-Location 'd:\开发003'; $env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m pytest -q tests/test_revision_rebuild_rollback.py tests/test_phase2b_pipeline_and_loadpath.py tests/test_v01_pipeline.py`
Expected: PASS，并附加读取 `dev003_ai_20261226/pilot/nodes.json`（仅在 `tests/` 隔离夹具中）核验三窗位置误差 `<= 1 mm`、梁底均符合 `15550/10750/6850` 且 `F5` 零误改。

---

### Task 5: 初赛 6 题基础告警根因分类与真实厚/标高补强（`validators.py` + `slab_detector.py`）

**Files:**
- Modify: `src/cad2bim/agent/validators.py`
- Modify: `src/cad2bim/elements/slab_detector.py`
- Test: `tests/test_foundation_gap_diagnostics.py`

**Interfaces:**
- Produces: `classify_foundation_gap(doc_struct, struct_info, elements, storey_elev_map) -> dict` 返回 `{"diagnosis": "missing_in_dxf | undetected_footing | wrong_storey_assignment | false_alarm_checker | supported", "evidence": dict}`（严禁为消警虚构无几何支撑的基础）。

- [ ] **Step 1: Write the failing test**

构造合成 DXF 覆盖四种情形（无基础图元 `missing_in_dxf`、有基础图元未提取 `undetected_footing`、有基础但挂在 `F1` 错层 `wrong_storey_assignment`、检查器误报 `false_alarm_checker`），断言分类精确。

- [ ] **Step 2: Run test to verify it fails**

Run: `Set-Location 'd:\开发003'; $env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m pytest -q tests/test_foundation_gap_diagnostics.py`
Expected: FAIL。

- [ ] **Step 3: Implement `classify_foundation_gap` and inspect `prelim 003/004/005/008/009/010` + `sample 004/005` footing thickness notes**

- 对 `prelim 003/004/005/008/009/010` 纯输入 DXF 跑诊断，输出根因表；仅修复确认为 `undetected_footing` 或 `wrong_storey_assignment` 的通用解析缺口。
- 检查 `structure.dxf` 中基础表/说明里的真实承台厚度与基顶标高标注（如 `004/005` 默认 `600mm` 导致面积与 `50mm` 底面不吻合），若存在明确图面标注则通用提取，严禁写死厚度。

- [ ] **Step 4: Run test & targeted prelim re-run**

Run: `Set-Location 'd:\开发003'; $env:PYTHONUTF8='1'; $env:PYTHONPATH='src'; python -m pytest -q tests/test_foundation_gap_diagnostics.py tests/test_phase1b_foundation_and_alignment.py tests/test_slab_bays_drop_and_footings.py`
Expected: PASS。

---

### Task 6: 冻结四组严格消融（A/B/C/D）、泛化扰动压测与 3D 总检

**Files:**
- Modify: `src/cad2bim/eval/perturbation_bench.py`
- Run outputs (untracked artifacts): `artifacts/ablation_p5_{A,B,C,D}/`, `artifacts/prelim_runs_p5/`

- [ ] **Step 1: Expand `perturbation_bench.py` with sheet-shift, node-shuffle, layer-scrub, and title-rewording perturbations**

验证当图框平移、节点顺序打乱、图层洗白与标题同义改写后，确定性规则受限时 `read_views` 仍能基于双图与矢量 token 准确绑定并拒绝错配。

- [ ] **Step 2: Run 4-arm ablation on frozen `sample 001–005` + deterministic Task 0 evaluator**

- **A**：Task 0 评估器重评既有 `run_20261226_161515`
- **B**：启用 Task 1–4 代码，`--ai-mode offline_deterministic --ai-commit-policy off`
- **C**：同 B + `--ai-mode openai_compatible --ai-commit-policy shadow`（**硬断言：C 与 B 的 `parts_v01.json` 几何差异为 0！**）
- **D**：同 B + `--ai-mode openai_compatible --ai-commit-policy commit`

输出对照表：`relation_calls / vision_calls / table_calls / http_attempts`、正确绑定数、误改数、未解数、八类 P/R/F1（含 `area_weighted_coverage_f1`）、耗时、token 成本及 `secret_leaked_files == 0`。

- [ ] **Step 3: Run full `pytest`, `preliminary 001–010` blind-set, and rebuild 3D portals**

```powershell
Set-Location 'd:\开发003'; $env:PYTHONUTF8='1'; $env:PYTHONPATH='src'
python -m pytest -q --tb=short
python -m cad2bim.batch_v01 --pack-dir data/preliminary --out-root artifacts/prelim_runs_p5 --workers 2
python -m cad2bim.eval.three_inspector --out-root artifacts/ablation_p5_D --pack-dir data/sample
python -m cad2bim.eval.three_inspector --out-root artifacts/prelim_runs_p5
```

Expected: 全量单测绿灯；`sample` 5/5、`prelim` 10/10 全部 0 失败、100% 水密、0 非流形；输出双门户链接待人工 P1 3D 验收。

- [ ] **Step 4: Handoff & integrity check**

```powershell
Set-Location 'd:\开发003'; git status -sb; git diff --stat
```

核验零 Codex 专属文件改动、零参考泄漏、零密钥泄漏后，更新 [tasks/todo.md](file:///d:/开发003/tasks/todo.md) 并请用户审阅 3D 门户与提交决策。

---

## Self-Review Check (Executed)

1. **Spec coverage**：对应 GPT 主方案 §3 五步与 §5 六项顺序（§1 `002` R1 三窗作隔离夹具、§2 四大缺口全覆盖：视觉进路径 / `T2` 推断入队 / 切墙宿主血缘 / 条款语义分类、§4 `deepseek-flash` 单端点 + 字节级校验 + 独立统计、§5 四组消融 + 扰动泛化 + 1 mm 容差）。额外前置 Task 0 修复已实锤的 `compare_v01.py` OS-entropy 非确定性 bug 与面积加权覆盖率失真。
2. **Boundary check**：`geo/host_relink.py` 明确只读复用，绝不覆盖；零 `reference.ifc` 泄漏；`002` 句柄仅在隔离测试夹具中出现。
3. **Type consistency**：`build_sheet_index` → `compile_building_contract(..., sheet_index=...)` → `EvidenceGraph` → `render_view_pair_pngs` → `review_view_packet` → `apply_revision_packet_trial` 参数与返回类型前后一致。
4. **Review Focus**：5 个最易漏测的故障模式均已映射到对应任务的测试用例。
5. **Proportionality**：无冗余实现正文，仅保留精确接口、算法要点、断言代码与 PowerShell 验证命令。
