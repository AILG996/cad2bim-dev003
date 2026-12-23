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

## 7. 三条红线（改提取器前必读）

1. **立面 1:1 比例自验不可放宽**。团队有测试要求"1:3 缩放列必须严格拒绝"。本分支标高从 2/10 提到 9/10 的**主功臣是把 X 聚类阈值 800mm 放宽到 3000mm**（立面标高文字沿引出线天然有横向偏移，800mm 会把整列打散成 1–2 点，看着像"图不合规"其实是提取器瞎），**同宽替换、不是绕过**。同列内不同图纸的分隔仍由原有 25000mm Y 向断档保证。新增的"标高链"判据除值差 2.2–6.5m 外，**还要求 ΔY 与 Δz 同步（实测真实立面 ΔY/Δz = 1.0）**，所以那条红线测试仍然通过。用 `_ab_off.py` / `_exp_tol.py` 可复核这条归因。
2. **P07 间距门禁只放开"附轴"**。标签含 `/` 的附轴单条超差降级为警告并记入 `secondary_spacing_warnings`（依据：P008 题规写 `1/0A→A=1400`、图面实测 1005，而**同图** `1/01→1=1400` 完全吻合 —— 一条附轴的标注习惯差异不该否决整层）。**主-主间距仍硬拒，镜像/缩放/正交三条红线一字未动。**
3. **楼梯检测只补输入、不放宽几何阈值**。`stair=0` 的真因是①楼梯图层名带顿号（`A-平-楼面-楼、电梯`）不匹配、②踏步线全在 INSERT 块内（顶层扫 0 段，展开后 93 段）。对照实验证明：把 gap 下限从 180 放宽到 130，得到的梯段数量与参数**完全相同** —— 阻塞从来是取不到输入。故最终只补输入。

性能相关（**不要回退**）：视图 bbox 用 `ezdxf.bbox.CachedContext` 批量缓存 + 楼梯检测改懒展开/整 doc 缓存/块命中预筛，**004 从 2545s → 29s（≈88×）**。初赛每天只有 3 次提交额度，这条直接决定迭代循环能不能转起来。

## 8. 当前已知缺陷（接手优先级）

| 优先级 | 问题 | 实测依据 |
|---|---|---|
| P0 | **004 的 `valid=15229` 是历史虚高，勿据此排期**。现值 9 件。真因：004 的 F5 图幅**本身没有字母轴 A/B**，原先 101×341m 巨型框能过 P07 是吃进了其它视图的 A/B 轴定 Y 原点，整层坐标系是错的 | `_wall_dist.py`（wall=14422、墙长中位 256mm、89% 短于 500mm）+ `held.json`（`竖轴=['C','D','12'] 横轴=['D']`） |
| P0 | **005 需要懂土木的人工开 CAD 看图**。题规原点 `D-1 ∧ D-A`，但所有视图框内完全取不到 D- 轴；块内 D- 标签在 `x≈13/107, y≈-5/-51`，实测 `D-1→D-2 = 4000/3000mm` 与题规 3600mm 不符 —— D 区标签更像图例/示意而非定位轴。规则硬猜不如人眼看一次 | `_diag005c.py` 输出、`held.json`（`竖轴=['1'..'6'] 横轴=[]`） |
| P1 | **010 只有 1 视图**：天正 `ACAD_PROXY_OBJECT` 把轴网锁在代理对象里（顶层仅 19 条轴线 vs 111 个轴号圆） | `check_views.py` |
| P1 | **三题共性根因 = 轴号取不全**，且已实测定位到设计缺陷：**轴号认定绑死图层名与块名**（见 8.1）。打通一条"按几何结构认定轴号"的通路可三题齐救，是**性价比最高的涨分点** | `_axis_probe.py` / `_bubble_probe.py` |

### 8.1 轴号根因实测（2026-12-23 追加，`_axis_probe.py` + `_bubble_probe.py`）

现有实现的三处判据与初赛真实出图习惯不符：

| 位置 | 现有判据 | 初赛实测事实 | 后果 |
|---|---|---|---|
| `dxf_utils.is_grid_bubble_layer` | 图层名含 `GRID/AXIS/DOTE/IDEN` 或「轴」 | 轴号**文字**贴在 `PUB_TEXT`（建筑）/ `TEXT`（结构），`gridline=0 bubble=0` | 轴号文字不被当作轴号候选图层 |
| 同上文件的通道 B 配对 | `CIRCLE`(须 bubble 层) + 1.6r 内最近合法文字 | 004 建筑确有 `AXIS` 层 `r=500` 圆 47 个，但同名标签噪声极大：**"2" 出现 501 次**（`PUB_TEXT`） | 圆内最近文字被尺寸数字抢占；004 字母轴 `A/B` 在文字层根本没出现 |
| `dxf_utils.block_contains_grid` | 块名含 `AXIS/GRID/轴`，或块内含 ≥1 轴线层图元 | **005 顶层 `CIRCLE` 数 = 0**，全图装在 `$0$A$C1121567A`(INSERT 123) / `ST_SHEET_21`(TEXT 86) 等块内；**010 建筑无 `AXIS` 层圆**，轴号在天正匿名块 `GGH4FG`(71) / `HT5`(59) / `HHFFD`(58) / `3GH4`(57) 内 | 判 False → **整块不展开** → 005 `横轴=[]`、010 `竖轴=[]` |

补充观察：004 结构图里有规规整整的 **`AxisMark` 块（`LINE 4 + CIRCLE 1 + ATTDEF 1`）**，块名能被认，但轴号载体是 **`ATTDEF`**，而 `_extract_axes_in_view` 的 INSERT 分支只读实例 `ent.attribs`、`iter_grid_entities._relevant` 又不收 `ATTDEF` → 属性定义型轴号块拿不到值。

**建议修法（不动 P07 红线）**：轴号认定改为**几何结构优先**——「半径 ∈ [150, 600] 的圆 + 圆内恰好 1 个合法轴号文字 + 圆心共线且等距」；块展开判据补一条「块内含小圆 + 合法轴号文字即视为轴号块」，不再只看块名；`ATTDEF` 纳入轴号候选通道。三条都只放宽"从哪儿取输入"，不放宽"取到后怎么对齐"。
| P2 | `stair` 在 002–010 仍未全面命中；008 缺 door | `pipeline_summary.json` 的 `category_counts` |
| P2 | `detect_sheet_regions()` 空白带分区**已进仓库但未接入主流程**，需先做 bbox 批量缓存再融合 —— 别按它已工作来排期 | 代码 + `docs` 记录 |
| P2 | 005/010 的 `3Dgeom` 偏低（005 为 0）：该题按规则即 0 分，缺交与交空文件同分，但 zip 仍须 10 个文件齐全 | `_check_pkg.py` |

## 9. 与上游的同步约定

- 团队真实进度在 `codex/three-demo` / `codex/p25-p27-updates`，**不是 `main`**（`main` 缺 P15–P23）。本分支以 `e4534b1`(`codex/p25-p27-updates`) 为基线。
- 本分支改动集中在 5 个提取器文件（`plan_splitter` / `grid_aligner` / `struct_splitter` / `elevation_extractor` / `stair_railing_detector`），**不动评测口径、不动门禁红线**，便于并行开发不冲突。
