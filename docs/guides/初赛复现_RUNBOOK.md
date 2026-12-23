# 初赛复现 RUNBOOK（`my/prelim-adapt` 分支）

> 面向对象：队友接手复核、以及复赛阶段的代码审查员。
> 目标：**在一台干净机器上，用一条命令把初赛 10 题从 DXF 跑到 `.ifc`，并打出符合提交格式的结果包。**
> 本分支成果口径：10/10 有视图、9/10 有标高、9/10 导出合法 IFC、6 题八类齐全（详见根目录 `初赛打通交付_20261223.md`）。

---

## 1. 环境准备

要求 Python **>= 3.10**（本分支实测于 **3.12.10**，Windows）。

```powershell
# 在仓库根目录
python -m venv .venv
.\.venv\Scripts\Activate.ps1           # Linux/macOS 用 source .venv/bin/activate
pip install -r requirements.lock       # 锁定版本，别用 requirements.txt 装浮动版本
pip install -e .                       # 让 cad2bim 包可导入（脚本靠 from cad2bim.pipeline_v01 import ...）
```

安装后先跑回归，确认环境没有装歪：

```powershell
python -m pytest -q
```

本分支预期：**522 passed / 18 failed / 32 skipped**。

- 那 18 个失败**全部**是 P22/P23/P27 的验收断言在找 `artifacts/` 历史批次文件（`artifacts/` 不进 git，只存在于出包机器本地），**不是代码缺陷**。
- 判定方法：`git stash` 掉本分支改动后失败集合逐字不变，即为同一批。

## 2. 数据放置（不在 git 里，必须手动就位）

`.gitignore` 里有 `data/*`，赛题原始包与参考模型**不随仓库分发**。需要手动准备两个目录：

```
data/
  preliminary/          ← AI4E-2026-preliminary-cad2bim.zip 解包后的 10 题
    001/
      input/architecture.dxf
      input/structure.dxf
      instruction.md
    ...
    010/
  sample/               ← AI4E-2026-sample-cad2bim.zip（公开样题，带 reference.ifc）
    001/ ... 005/
```

要点：

- 题目录名必须是**两位数字**（`001`…`010`），批跑脚本按这个拼路径。
- `instruction.md` 是**逐题不同的**坐标原点/轴向/标高基准，不能沿用样题 001 的设定。
- `reference.ifc` 只允许用于**人工对照调试**。任何"从 reference 读构件参数贴到自己输出"的做法都是违规（本赛明确禁止），仓库里不得出现此类代码路径。

## 3. 一条命令跑完 10 题

```powershell
.\.venv\Scripts\python.exe _run_all10.py
```

- 输入 `data/preliminary/<题号>`，输出 `artifacts/prelim/<题号>/`
- 汇总落 `artifacts/prelim_run.json`（每题：八类计数、valid 构件数、水密体积、视图数）
- 全程约 **5 分钟**（优化前 ~45 分钟；性能来源见第 7 节，**不要回退**）
- 中途单题异常不会中断整批：该题在汇总里记为 `{"err": ...}`

只想跑单题：`python _run_prelim.py`（改脚本里的题号元组即可，核心调用是
`run_pipeline_v01("data/preliminary/001", "artifacts/prelim/001")`）。

## 4. 每题产出物怎么读

`artifacts/prelim/<题号>/` 下：

| 文件 | 看什么 |
|---|---|
| `<题号>.ifc` | 最终交付物，IFC4 |
| `pipeline_summary.json` | 总览：`views_detected` / `storeys` / `elevation_source` / `category_counts` / `alignment_summary` / `export_summary` |
| `verify_readback.json` | 回读校验：`valid_element_count`、`count_matches_expected`、`total_watertight_volume_m3` |
| `held.json` | **被门禁拦下的东西与原因**，排障第一站。看 `items[].reason_code` + `evidence_summary.error` |
| `views.json` / `frames.json` | 视图识别结果与图框候选 |
| `elevations.json` | 标高档位与来源（题规表 / 1:1 列 / 标高链 / 层高表兜底 / 外推） |
| `struct_views.json` | 结构视图分类（beam/column/foundation/slab plans）与对齐告警 |
| `anti_hallucination_report.json` / `unit_audit.json` | 证据分级与单位审计 |

排障顺序建议：`pipeline_summary` 看有没有视图 → `held.json` 看为什么被拦 → 再进对应提取器。

## 5. 打提交包（zip 根目录平铺）

```powershell
.\.venv\Scripts\python.exe _check_pkg.py
```

产出 `artifacts/submission_check.zip`，并逐题打印结构校验结果。脚本做四件事：

1. 把 `artifacts/prelim/<题号>/<题号>.ifc` 以 **`<题号>.ifc` 为 arcname** 写入 zip 根目录（**不得有外层文件夹**：`results/001.ifc` 这类结构直接 0 分）；
2. 校验 10 题齐全、扁平无嵌套；
3. 逐个 `ifcopenshell.open()` 确认可解析、schema 为 IFC4；
4. 统计 `IfcProduct` 数与真实 3D 实体数（`IfcExtrudedAreaSolid` + `IfcFacetedBrep`）。

提交包硬门槛对照：

- IFC 无法解析 / 损坏 / **不含有效三维构件几何** → 该题 0 分；
- 文件内必须正确声明长度单位（本管线输出 `LENGTHUNIT` + `AREAUNIT` + `VOLUMEUNIT`，毫米）。

## 6. 视图/轴网/标高体检脚本（改动前后都要跑）

| 脚本 | 用途 |
|---|---|
| `check_views.py` | 15 题（prelim 10 + sample 5）视图识别总览，**回归主看这个** |
| `diag_frames.py` | 逐图框判定（为什么这个框被算/不算） |
| `diag_place.py` | 图名落点 vs 框覆盖（无图框回退的定位问题） |
| `diag_prelim.py` | 图层/标题普查（补正则前先跑它拿真实写法） |
| `_scan_titles.py` | prelim+sample 全量"像图名但未命中"的文字扫描（数据驱动补正则） |
| `_diag005.py` / `_diag005b.py` / `_diag005c.py` / `_verify005.py` | 005 专题：标高来源、块内文字、两套轴网空间分布、块内 1:1 验证 |
| `_diag008.py` / `_diag008b.py` | 008 专题：真实轴号标签写法、附轴气泡中心与轴线偏差 |
| `_stair001.py` | 001 `stair=0` 定位：楼梯检测器各层输入证据与拒绝点 |
| `_floorheight_probe.py` / `_chain_all.py` / `_elev_all.py` / `_repro_elev.py` | 标高链路：层高表探查、标高链全题扫描、候选复现 |
| `tools_elev_fit.py` / `tools_elev_fascade.py` / `_ap_*.py` / `_measure_ratio.py` | 立面标高候选的 `y = k·z·1000 + y0` 最小二乘拟合与比例实测 |
| `_ab_off.py` / `_exp_tol.py` | 消融实验：单独量化"放宽 X 聚类阈值"的贡献（别把功劳记错地方） |
| `_wall_dist.py` / `_gap_sweep.py` / `_flight_test.py` | 墙长分布诊断（004 虚高取证）、梯段间距扫描与对照 |
| `_final_summary.py` / `_run_cases.py` / `_rerun.py` | 汇总、分批跑、重跑 |
| `_nest_probe.py` | 三条改法的**前置假设**验证：块内 BYBLOCK 图层、虚线段长分桶、INSERT 嵌套深度 |
| `_cmp_axis_fix.py` | 轴号几何判据改造前后的 10 题对照表（基线取 PR 正文表格，输出 valid/vol/views/分类） |
| `_dash_diag.py` / `_dash_diag2.py` | 虚线共线累加的**证伪取证**：视图 bbox 内短段计数、整图合并结果与轴号圆对齐度（见 8.3） |
| `_revert_dash.py` | 按行标志回退该通道的操作脚本（本仓 CRLF，别用 `\n` 硬匹配的正则） |

## 7. 三条红线（改提取器前必读）

1. **立面 1:1 比例自验不可放宽**。团队有测试要求"1:3 缩放列必须严格拒绝"。本分支标高从 2/10 提到 9/10 的**主功臣是把 X 聚类阈值 800mm 放宽到 3000mm**（立面标高文字沿引出线天然有横向偏移，800mm 会把整列打散成 1–2 点，看着像"图不合规"其实是提取器瞎），**同宽替换、不是绕过**。同列内不同图纸的分隔仍由原有 25000mm Y 向断档保证。新增的"标高链"判据除值差 2.2–6.5m 外，**还要求 ΔY 与 Δz 同步（实测真实立面 ΔY/Δz = 1.0）**，所以那条红线测试仍然通过。用 `_ab_off.py` / `_exp_tol.py` 可复核这条归因。
2. **P07 间距门禁只放开"附轴"**。标签含 `/` 的附轴单条超差降级为警告并记入 `secondary_spacing_warnings`（依据：P008 题规写 `1/0A→A=1400`、图面实测 1005，而**同图** `1/01→1=1400` 完全吻合 —— 一条附轴的标注习惯差异不该否决整层）。**主-主间距仍硬拒，镜像/缩放/正交三条红线一字未动。**
3. **楼梯检测只补输入、不放宽几何阈值**。`stair=0` 的真因是①楼梯图层名带顿号（`A-平-楼面-楼、电梯`）不匹配、②踏步线全在 INSERT 块内（顶层扫 0 段，展开后 93 段）。对照实验证明：把 gap 下限从 180 放宽到 130，得到的梯段数量与参数**完全相同** —— 阻塞从来是取不到输入。故最终只补输入。

性能相关（**不要回退**）：视图 bbox 用 `ezdxf.bbox.CachedContext` 批量缓存 + 楼梯检测改懒展开/整 doc 缓存/块命中预筛，**004 从 2545s → 29s（≈88×）**。初赛每天只有 3 次提交额度，这条直接决定迭代循环能不能转起来。

## 8. 当前已知缺陷（接手优先级）

| 优先级 | 问题 | 实测依据 |
|---|---|---|
| ✅ **已落地** | **三题共性根因 = 轴号取不全**（轴号认定绑死图层名与块名，见 8.1）已按"几何结构优先"打通：合计有效构件 **17829 → 20630（+2801）**，004 `9 → 2494`、010 `166 → 482` 且视图 `1 → 3`，其余 7 题逐字未变。详见 8.2 | `_cmp_axis_fix.py`、`check_views.py` |
| P0 | **005 仍为 0 件，需要懂土木的人工开 CAD 看图**。题规原点 `D-1 ∧ D-A`，但所有视图框内完全取不到 D- 轴；块内 D- 标签在 `x≈13/107, y≈-5/-51`，实测 `D-1→D-2 = 4000/3000mm` 与题规 3600mm 不符 —— D 区标签更像图例/示意而非定位轴。**8.2 的轴号修法对 005 零收益**（已实测），它卡在 `D-` 前缀轴与视图框选区，不是块展开深度。规则硬猜不如人眼看一次 | `_diag005c.py` 输出、`held.json`（`竖轴=['1'..'6'] 横轴=[]`） |
| P0 | **004 的 `valid=15229` 是历史虚高，勿据此排期**。轴号修法后的真实值 **2494**（vol 1636.2 m³，八类齐了 7 类，**仍缺 beam**）。虚高原真因：004 的 F5 图幅**本身没有字母轴 A/B**，原先 101×341m 巨型框能过 P07 是吃进了其它视图的 A/B 轴定 Y 原点，整层坐标系是错的 | `_wall_dist.py`（wall=14422、墙长中位 256mm、89% 短于 500mm）+ `held.json` |
| P1 | **010 的真瓶颈是视图分区（bbox），不是轴线判据**：`轴0/圆22` 的成因是回退框 `GRID_CLUSTER_FALLBACK#split` 选错了区域——框内网格层长线段为 0，那些短段是墙线/标注碎线。已按建议实现「虚线共线累加」并**实测证伪后回退**（见 8.3），别再去放宽线段长度门槛 | `_dash_diag.py` / `_dash_diag2.py`：010 框内短段 `v=8/2/4`、整图合并 7 条仅 `1/7` 对齐轴号圆 |
| P1 | **性能代价**：`pytest -q` 27s → 148s，10 题批跑 ~5min → ~15min（展开实体变多）。初赛每天只有 3 次提交额度，这条决定迭代循环能不能转。优先给 `block_has_axis_bubble_geometry` 加**文档级**缓存（现仅按单次调用缓存），**不要回退深度与图层继承** | 两轮 `pytest -q` 计时对比 |
| P2 | `stair` 在 002–010 仍未全面命中；008 缺 door | `pipeline_summary.json` 的 `category_counts` |
| P2 | `detect_sheet_regions()` 空白带分区**已进仓库但未接入主流程**，需先做 bbox 批量缓存再融合 —— 别按它已工作来排期 | 代码 + `docs` 记录 |
| P2 | 005/010 的 `3Dgeom` 偏低（005 为 0）：该题按规则即 0 分，缺交与交空文件同分，但 zip 仍须 10 个文件齐全 | `_check_pkg.py` |

### 8.1 轴号根因实测（2026-12-23 追加，`_axis_probe.py` + `_bubble_probe.py`）

现有实现的三处判据与初赛真实出图习惯不符：

| 位置 | 现有判据 | 初赛实测事实 | 后果 |
|---|---|---|---|
| `dxf_utils.is_grid_bubble_layer` | 图层名含 `GRID/AXIS/DOTE/IDEN` 或「轴」 | 轴号**文字**贴在 `PUB_TEXT`（建筑）/ `TEXT`（结构），`gridline=0 bubble=0` | 轴号文字不被当作轴号候选图层 |
| 同上文件的通道 B 配对 | `CIRCLE`(须 bubble 层) + 1.6r 内最近合法文字 | 004 建筑确有 `AXIS` 层 `r=500` 圆 47 个，但同名标签噪声极大：**"2" 出现 501 次**（`PUB_TEXT`） | 圆内最近文字被尺寸数字抢占；004 字母轴 `A/B` 在文字层根本没出现 |
| `dxf_utils.block_contains_grid` | 块名含 `AXIS/GRID/轴`，或块内含 ≥1 轴线层图元 | **005 顶层 `CIRCLE` 数 = 0**，全图装在 `$0$A$C1121567A`(INSERT 123) / `ST_SHEET_21`(TEXT 86) 等块内；**010 建筑无 `AXIS` 层圆**，轴号在天正匿名块 `GGH4FG`(71) / `HT5`(59) / `HHFFD`(58) / `3GH4`(57) 内 | 判 False → **整块不展开** → 005 `横轴=[]`、010 `竖轴=[]` |

补充观察：004 结构图里有规规整整的 **`AxisMark` 块（`LINE 4 + CIRCLE 1 + ATTDEF 1`）**，块名能被认，但轴号载体是 **`ATTDEF`**，而 `_extract_axes_in_view` 的 INSERT 分支只读实例 `ent.attribs`、`iter_grid_entities._relevant` 又不收 `ATTDEF` → 属性定义型轴号块拿不到值。

**建议修法（不动 P07 红线）**：轴号认定改为**几何结构优先**——「半径 ∈ [150, 600] 的圆 + 圆内恰好 1 个合法轴号文字 + 圆心共线且等距」；块展开判据补一条「块内含小圆 + 合法轴号文字即视为轴号块」，不再只看块名；`ATTDEF` 纳入轴号候选通道。三条都只放宽"从哪儿取输入"，不放宽"取到后怎么对齐"。

### 8.2 上述三条已落地（实测数据）

改动共 3 处，全在"取输入"环节：

| 文件 | 改动 | 依据 |
|---|---|---|
| `dxf_utils.block_has_axis_bubble_geometry()` | **新增**结构判据：块内含 `r∈[150,600]` 圆 + ≥2 个合法轴号文字 → 视为轴号块 | 010 `GGH4FG`/`HT5`、005 `$0$…`/`ST_SHEET_xx` 块名无关键词 |
| `dxf_utils.block_contains_grid()` | 命名判据失败后回落到上述结构判据 | 同上 |
| `dxf_utils.iter_grid_entities()` | ①补 **BYBLOCK 图层继承**（`layer=="0"` 子实体继承父 INSERT 图层，与 `iter_filtered_entities` 同口径）②`_relevant` 收 `ATTDEF`/`ATTRIB` ③默认深度 2 → 5 | 004 有 32 个 BYBLOCK 轴号圆、010 约 82 个；`AxisMark` 块轴号写在 ATTDEF；010 实测嵌套 5 层 |
| `grid_aligner._extract_axes_in_view()` | INSERT 属性轴号采集去掉块名白名单，改「bubble 层 **或** 块含轴号气泡几何」 | 同 8.1 |

**实测结果**（`_cmp_axis_fix.py`，基线取 PR #2 正文表格）：

```
case  valid_old  valid_new  delta   vol_old    vol_new
004          9       2494   +2485      8.3     1636.2     ← 七类齐（仍缺 beam）
010        166        482     +316    120.5      525.2     ← 视图 1 → 3
001/002/003/006/007/008/009 逐字未变（零副作用）
005          0          0        0      0.0        0.0     ← D- 轴问题独立，未解
合计有效构件 17829 → 20630（+2801）
```

回归双验：`pytest -q` = **18 failed / 522 passed / 32 skipped**（与基线逐字一致）；
`check_views.py` 样题 **S001–S005 = 4/7/4/7/6 一字未变**，初赛 10/10 有视图（P010 由 1 视图升至 3）。

**两条待办与一处代价**：

1. **虚线轴线共线累加已实现并证伪，代码已回退**：详见 8.3（三条实测数据 + 下一步方向）。010 的瓶颈在视图分区，不在线段长度门槛。
2. **嵌套深度实测：004/005 ≈ 2、010 ≈ 5** —— 深度不是 005 的瓶颈，别再往深调；005 卡在 `D-` 前缀轴与视图框选区。
3. **性能代价**：`pytest -q` 由 27s → 148s，10 题批跑由 ~5min → ~15min（展开实体变多）。
   若嫌慢，优先给 `block_has_axis_bubble_geometry` 加文档级缓存（现仅按单次调用缓存），**不要回退深度与继承**。

### 8.3 「虚线共线累加」这条建议已实测证伪，勿再走（2026-12-24 追加，`_dash_diag.py` + `_dash_diag2.py`）

8.2 待办第 1 条写的是「虚线轴线未合并 → 建议按共线累加跨度再判」。本轮**已把它实现并验证，结论是无效，代码已回退**（`_revert_dash.py` 按行标志删除，回退后 `pytest -q` = 18 failed / 522 passed / 32 skipped，与基线逐字一致）。

实现内容（供后人少走一遍）：新增 `_merge_collinear_runs()` —— 把同一 X（竖）/同一 Y（横）上的短段按**区间并集**累加，门槛沿用原判据的 4000mm，另加 `≥3 段` 与 `覆盖率 covered/span ≥ 0.4` 两道闸，`max_gap 2500mm` 断链；且**只补**既有实线簇覆盖不到的坐标、每条达标链只追加一个点（不破坏聚类 counts 语义）。单元行为正确（5 段拼成 4.6m → 识别；2 段 / 稀疏远距离段 → 拒绝）。

**实测三条数据，全部指向"此路不通"**：

| 观测 | 数字 | 含义 |
|---|---|---|
| 视图尺度产出 | 010 三个视图 bbox 内 AXIS/DOTE 短段仅 `v=8 / 2 / 4`、`h=2 / 2 / 4`，合并产出 **0 条**；005 建筑 `shortV=106 → merged 0`；004 两图 `mergedV=0` | 框内根本没有"同坐标密集短段"，通道**对所有 15 题零产出**（`check_views.py` 改前后轴/圆计数逐字未变） |
| 整图尺度质量 | 010 建筑 `shortV=328 → merged 7 条`，但落在轴号圆 150mm 内的只有 **1/7**；合并轴间距出现 `47533 / 295mm` 这类非轴距 | 一旦脱离 bbox 硬凑，产出的是**假轴**，会污染 P07 间距门禁的输入 |
| 010 短段真身 | AXIS/DOTE 短段长度分布 `0-1000:155、1000-2000:214、2000-3000:49、3000-4000:140`；而视图框内网格层**长线段（≥4000）= 0**，轴号圆却有 22 个 | 这些短段是墙线/标注类碎线，**不是被拆开的轴线**；「轴线在框内为 0、轴号圆在框内有」说明框与轴网**不在同一区域** |

**真瓶颈重定位**：010 卡在**视图分区（bbox）**，不在轴线判据。F1 走的是 `GRID_CLUSTER_FALLBACK#split` 回退路径（`views.json`：`grid_line_count=0, grid_circle_count=10`，bbox `[134185,-65077,172361,-48841]`）—— 回退框的位置本身就选错了，在它内部再怎么放宽取线判据都救不回来。

**下一步该做的（按此顺序）**：先量化「010 的 22 个轴号圆中心相对三个视图框的偏移分布」（`_dash_diag.py` 已备好遍历骨架，改一下输出即可），据此判断是**修分区切分**还是**给回退框按气泡外扩**；不要在轴线长度门槛上继续做文章。

**方法论教训（写给接手的兄弟）**：放宽「从哪儿取输入」的判据，必须同时用一条**独立证据**复核产出物的正确性——这里有效的复核是「合并出的轴是否与轴号圆对齐」。只看"数量变多 / 构件变多"会把假轴当成进步，而假轴在本地评测里未必立刻掉分，到官方 50mm 采样才暴雷，白白烧掉每天 3 次提交额度。

### 8.4 010 真因第二层：fallback 路径漏改目录判据（2026-12-24 已修复，端到端 0 → **672 件**）

8.3 把方向定到"视图分区"后，读 `plan_splitter._detect_views_by_grid_clusters` 找到具体一行：

| 路径 | 目录判据 | 状态 |
|---|---|---|
| 图框主路径（本文件 L824 一带） | `len(deduped) >= 4 and (g_in + c_in) < max(8, 2*len(deduped))` —— 轴网密度优先 | 已修 |
| **grid cluster fallback（原 L665）** | **裸 `len(deduped) >= 4: continue`** | **漏改，本轮补齐** |

**后果链**（`_010_bbox.py` 实测）：010 建筑图正 Y 区那一簇并排了 ≥4 个楼层平面、轴网密集
（该簇 `longV=19 / longH=7`、含 7 个轴号气泡），却被裸判据**整簇丢弃**；剩下的负 Y 区杂线簇
反而成框 → 三个视图框内**轴号气泡全为 0、轴线全空**（`F1/F2` 落在 `Y∈[-82038,-48841]`，
而全部 112 个轴号气泡在 `Y∈[+56841,+103478]`）。

修复后（同判据同门槛，只是补到漏改的那条路径）：

```
check_views:  P010 视图 3 → 6 [B1,F1,F2,F3,F7,F8]   圆 22 → 46   其余 9 题逐字未变
样题 S001–S005 = 4/7/4/7/6 一字未变
```

### 8.5 由 8.4 引出的必须知道的坑：视图变多会让原本不触发的下游 gate 首次触发

010 新增识别出 **B1（地下室）** 视图后，`elevation_extractor._build_result_from_columns`
里那条"地下室必须有 ≤ −2000mm 的 1:1 自验负标高"硬校验**第一次被触发**，而 010 题规只写
「首层 ±0.000 对应 Z = 0」、图纸里没有任何负标高证据 → 整个函数 `return None` →
流水线抛 `InvalidGeometryError` → **010 从 482 件直接归零**。

只跑 `check_views.py` 是看不出来的（它显示"视图 3→6、圆 22→46"，一片大好）。

**修法**：把"证据不足的地下室层"从**整题失败**降级为**剔除该层 + 留审计条目**：

- 有负标高证据的 B 层照常建；
- 无证据的 B 层不建——按猜测标高硬建会同时伤 P 与 R，也违反本模块
  「缺值严禁静默混用」的既有红线；
- 剔除信息以 `kind="audit_note"` 的条目挂在 `elevations.json` 末尾：
  `_resolve_storey_elevations` 只取 `kind=="arch_finish"`，所以它**不会**被建成楼层，
  但排障时第一眼就能看到"这层为什么没建"。

修后 010 端到端：

```
010 OK 179s  views=[B1,F1,F2,F3,F7,F8]  valid=672  vol=665.6
cats = column 122 / beam 549 / slab 1     （beam 从 0 → 549）
held = 14  reason_codes = alignment_gate_failed, column_plan_storey_unresolved
```

回归：`pytest -q` = **18 failed / 522 passed / 32 skipped**，与基线逐字一致。

**纪律（写给每一个改提取器的人）**：改动 `views` 的数量之后，**必须重跑端到端**再宣称进步
（`python _run_one.py 010` 单题约 3 分钟）。初赛每天只有 3 次提交额度，把"视图变多"当成进步
直接交上去，交的是一个 0 分题。

**方法论教训（写给接手的兄弟）**：放宽「从哪儿取输入」的判据，必须同时用一条**独立证据**复核产出物的正确性——这里有效的复核是「合并出的轴是否与轴号圆对齐」。只看"数量变多 / 构件变多"会把假轴当成进步，而假轴在本地评测里未必立刻掉分，到官方 50mm 采样才暴雷，白白烧掉每天 3 次提交额度。

### 8.6 通道 C「纯文字轴号」落地 + 天正代理对象旧说彻底作废（2026-12-24 追加，`_010_axes_probe.py` / `_proxy_check.py`）

**代理对象旧说的最终证伪**（`_proxy_check.py` 实测 5 题 10 张 DXF）：顶层 `ACAD_PROXY_ENTITY` 数量**全为 0**，`$PROXYGRAPHICS=1` 只是头变量残影。此前 stderr 里 `copy process ignored ACAD_PROXY_OBJECT` 来自 ezdxf 块展开的内部复制，不是数据缺失。**005/010 不存在"图元被锁进代理对象"，别再写 proxy 恢复代码。**

**010 的真实缺口**（`_010_axes_probe.py`）：F1 框内确有两条 `A` 文字位于**同一 Y(-58387)、分居轴线两端**——就是横轴 A 的两端轴号，但 010 的天正画法**不给它配 r∈[150,1500] 的圈**，通道 B（圈+字配对）必然漏检 → F1 永远缺基准轴。8.3 里"框与轴网不在同一区域"的判断**也不完整**：F1 的竖轴 1/2（间距 9200=题规 ✓）就在框内，缺的只是字母轴的标签证据。

**修法：通道 C**（`grid_aligner._extract_axes_in_view`，+24 行）：通道 B 配对后，**未被任何圈配走的合法轴号文字**按质心合成"伪气泡"，只进入**第二步补全**（同走 `_best_collinear_cluster`：同标签、同固定坐标、跨度 ≥4000 才成轴）。三道安全边界：
1. 伪气泡**不参与**第一步 150mm 投票（不干扰既有气泡-轴线票数与 counts 语义）；
2. 已有轴线的标签直接跳过（第二步原逻辑）；
3. 补出的轴集仍要过 P07 轴距门禁——只放宽"从哪儿取输入"。
思路同型 `mechga-align/core/axes.py` 的"标签贴线证据 + 聚类打分"（该仓无 LICENSE，未抄代码）。

**实测**：

```
010 F1 横轴 [E] → [E, A]；B1 横轴 [] → [B]
check_views 15 题视图/轴/圆计数：与 8.5 时点逐字一致
_run_all10：002 wall 932→935、column 160→166（+9 件，正向）；其余 9 题逐字未变
合计有效构件 20820 → **20829**
已见副作用：010 F7 竖轴多出假 '26'（同 X 两条 "26" 文字行）——该视图本就 held 未影响 valid；
           说明文字行证据需要 mechga 式贴线打分加严，列入待办。
```

**005 的 D- 轴自动裁决**（`python _010_axes_probe.py 005 D`）：世界坐标层含块内展开后，匹配 `D*` 的标签只有 5 处 `DK1824`（竖井编号），**不存在 D-1/D-2 文字**。→ 005 结论收窄：题规 D- 轴在文字层无任何实体证据，正确路线是**按题规轴距表直接外推建轴**（8.7），而不是继续找 D- 标签或等人工看图。

### 8.7 下一根支柱：尺寸链最小二乘反推轴线（MIT 参考实现已抓到 `_raw\cadvec.py`，未接入）

第四轮 GitHub 侦察（索引 `research\INDEX-round4.md`，检索脚本 `_gh_mine.py`）最大收获 **CanvasAnvil `cadvec.py`（MIT，已存 `_raw\`）**：

- `dims_from_textlayer()`：尺寸线刻度成对 + `\d{2,6}` 数字文字匹配 → 每段尺寸值（带自验 ok）；
- `build_axis(orient)`："刻度 i 与刻度 j 之间 = v mm"当**线性方程组**，`np.linalg.lstsq` 加权求解全部刻度节点绝对坐标；权重：外侧主尺寸按 `分段数²` 优先、室内细部 0.02；迭代剔除残差 >max(25mm, 2%) 的方程，防读错的数字污染；
- 正好补 010 缺 B 轴、005 缺 D- 轴的同一块拼图：**轴号文字会缺，但图纸外围尺寸链永远把轴距数字写全**（8500/9200 这类数字文字识别难度远低于轴号）。

接入计划（未执行）：`grid_aligner` 加"尺寸链证据"通道 → 与轴号气泡/文字行互验 → P07 终审。005 可先行：题规给了 `D-1∧D-A` 原点与全部轴距，**直接按表外推建轴**不依赖图面证据。

其余第四轮情报：`_raw\cross_context.py`（MIT，轴号正则含 A-HJ-Z 排除 I/O、`1-5轴` 范围写法）；`research\pointcloud-eval`（双向 kd-tree 阈值命中，可照搬成官方 50mm 采样 F1 的本地评测器）；`dwg-quantity-takeoff` 的 proxy 结论已被 8.6 实测取代。

### 8.8 spec 轴距外推已落地（grid_aligner._spec_extrapolate_missing + 单测 5 条）

按 8.7 的最小版先接了**题规轴距链**证据（CanvasAnvil build_axis 的尺寸链完整版仍未做）：
缺基准轴时从已知锚轴 ± 标称距离生成双向候选，候选落点必须有网格层长线（≥1 条、±2500mm、
离其他已知轴 >500mm）才补入，补的轴记入 `view["spec_extrapolated_axes"]` 审计；P07 终审不变。

实测边界（诚实记录）：**010/005 的 valid 均未因此变化**——

- 010 F1：B 候选位 ±2500mm 内网格层长线为 0（F1 的 h_ys 只有 [-61951,-60341,-57451,-57142]，
  都贴着 A），B 轴**线本身**不在 F1 框内 → 外推正确地拒绝凭空造轴；
- 005：已识别竖轴是 `1..6` 命名系，题规链是 `D-1/D-2` 系，两套标签无交集 → 链式外推无从起锚。
  005 的正解仍是 8.6 的结论：按题规**整表直接建 D 系轴网，再对实测 1..6 系做间距序列链匹配
  重标**，或走尺寸链（8.7 完整版）——这就是下一根支柱的立项依据。

回归：`pytest -q` = 18 failed / **532 passed** / 32 skipped；`_run_all10` 十题与 8.6 时点逐字一致
（合计 20829）。新增 `tests/test_spec_extrapolate.py` 5 条（补全 / 拒无证据 / 拒撞轴 / 双向择强 / 链式两跳）。

## 9. 与上游的同步约定

- 团队真实进度在 `codex/three-demo` / `codex/p25-p27-updates`，**不是 `main`**（`main` 缺 P15–P23）。本分支以 `e4534b1`(`codex/p25-p27-updates`) 为基线。
- 本分支改动集中在 5 个提取器文件（`plan_splitter` / `grid_aligner` / `struct_splitter` / `elevation_extractor` / `stair_railing_detector`），**不动评测口径、不动门禁红线**，便于并行开发不冲突。
