# CAD2BIM（开发003）

> **[查看 P01–P14 任务交接表](PROGRESS.md)** · [离线导航文件](开发003_任务导航.html)
>
> 本仓库同步截至 2026-12-22 的开发记录。代码基线为 P10 并加入 P11 轻量实现；P12–P14 仅附验收文档，P11 完整工程记录见 [P11_使用与验收_完整工程版.md](P11_使用与验收_完整工程版.md)。导航可下载后离线搜索，原图、模型和历史批次需在本地完整工程中查看。

基于 **2D CAD 建筑 / 结构双专业 DXF 施工图**，全自动重建标准 **IFC4** 三维闭合实体 BIM 模型的模块化工程。

- **八类等权构件**：墙、板/基础/屋面、柱、梁、门、窗/幕墙、楼梯、栏杆
- **精度与几何要求**：统一毫米坐标，位置容许误差 50 mm，全部构件采用闭合三维实体（`Body`：`IfcExtrudedAreaSolid` / `IfcTriangulatedFaceSet`）
- **完全离线 & 合规隔离**：零外网依赖、零题号硬编码；建模主链路**严禁读取 `reference.ifc`**，评测与可视化严格隔离在 `cad2bim.eval`
- **双核并行架构**：端到端全自动建模主链路（Antigravity 线）+ 白盒审计高精度底座（Codex / GPT 线 `P01`–`P23`），通过薄适配桥逐步合流
- **双核并行架构**：端到端全自动建模主链路（Antigravity 线）+ 白盒审计高精度底座（Codex / GPT 线 `P01`–`P14`），通过薄适配桥逐步合流

> **免下载原图直看效果**：仓库内置轻量化示例 [`showcase/case_001/`](showcase/README.md)——双击离线 WebGL2 查看器 [3d_viewer.html](showcase/case_001/3d_viewer.html) 即可旋转/剖切三维模型，或用 Blender / BIMvision / Revit 直接打开 [001.ifc](showcase/case_001/001.ifc)。

---

## 可视化效果展示

### 公开题 001（611 有效 / 0 失败，6 坡面闭合坡屋面，均分 72.50）

![001 三维模型并排对比](showcase/case_001/visuals/02_3d_side_by_side.png)

| 主体结构（墙 / 板 / 柱 / 梁）2×2 叠图 | 建筑构件（门 / 窗 / 楼梯 / 栏杆）2×2 叠图 |
| :---: | :---: |
| ![001 主体结构叠图](showcase/case_001/visuals/04_cat_overlay_struct.png) | ![001 建筑构件叠图](showcase/case_001/visuals/05_cat_overlay_arch.png) |

### 更多题型三维对比预览（003 / 004）

| 公开题 003（2,422 有效 / 0 失败，均分 67.08） | 公开题 004（12,635 有效 / 0 失败，含变形缝裙房，均分 64.36） |
| :---: | :---: |
| ![003 三维并排对比](showcase/previews/003_3d_side_by_side.png) | ![004 三维并排对比](showcase/previews/004_3d_side_by_side.png) |

---

## 当前量化进度与双线概览

### 1. 公开五题（`001`–`005`）端到端自动建模成绩

稳定发布基线 **`v0.9.3`**（50 mm 双向表面采样近似 F1，**仅作本地版本对比诊断，不等价于官方最终评分**）：

| 题号 | 有效 / 失败件 | 墙 | 板/基/屋 | 柱 | 梁 | 门 | 窗/幕墙 | 楼梯 | 栏杆 | 均分 |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **001** | 611 / 0 | 82.4% | 81.5% | 97.4% | 84.8% | 60.3% | 90.2% | 56.0% | 27.5% | **72.50** |
| **002** | 2,342 / 0 | 83.1% | 27.2%* | 89.3% | 86.4% | 70.2% | 66.9% | 60.4% | 29.1% | **64.08** |
| **003** | 2,422 / 0 | 78.7% | 74.5% | 96.5% | 88.4% | 49.2% | 69.8% | 57.9% | 21.7% | **67.08** |
| **004** | 12,635 / 0 | 75.1% | 61.0% | 85.0% | 75.0% | 59.7% | 68.1% | 45.3% | 45.8% | **64.36** |
| **005** | 3,243 / 0 | 79.8% | 72.7% | 89.6% | 62.6% | 60.5% | 74.5% | 23.8% | 17.6% | **60.16** |
| **均值** | **21,253 / 0** | **79.8%** | **63.4%** | **91.6%** | **79.4%** | **60.0%** | **73.9%** | **48.7%** | **28.3%** | **65.64** |

> *说明：`002` 参考模型将部分装配式空心板导为 `IfcSlab → IfcBuildingElementPart` 子构件，当前本地评测器尚未递归归桶，导致该项表显偏低。*
>
> **历史开发快照**　接入 `codex_bridge.py` 适配桥并强化栏杆与 `005` 门去重后，五题本地均分已提升至 **`67.25`**（栏杆均值 `28.3% → 41.3%`，`005` 门 `60.5% → 71.8%`）。当时的优化计划包括修正评测聚合口径、修复 `002` 屋面图归属与 `004` 门召回回归、将门厚同步为宿主墙厚、校正 `003` 门高与 `005` 楼梯/梁误差。

### 2. 双线并行模块进度

| 工作线 | 定位与职责 | 当前状态 |
| :--- | :--- | :--- |
| **Antigravity 线** | 端到端全自动建模主链路（`pipeline_v01.py`、`batch_v01.py`、`elements/*`、`ifc_engine/builder.py`、`eval/*`） | **`v0.9.3` 5/5 跑通**，21,253 有效 / 0 失败；持续攻关门、栏杆、楼梯与评测校准 |
| **Codex / GPT 线** | 白盒审计与高精度底座，另有公共方案决策模块 | **`P01`–`P23` 共 23/23 项 `[已自检]`**，待人工验收。P11–P23 覆盖局部结构、墙边、墙段、门窗、幕墙、楼梯与 199 构件结构合拢 |
| **Codex / GPT 线** | 白盒审计与高精度底座，另有公共方案决策模块 | **`P01`–`P14` 共 14/22 项 `[已自检]`**，待人工验收。P11–P14 覆盖局部结构与墙边样本。下一项是 P15 墙段连接与缺口检查 |
| **合流适配层** | `src/cad2bim/adapters/codex_bridge.py` | 已实现无盘方案决策、双轨标高提取与 P08 前置体检只读桥接 |

[进度与交接](PROGRESS.md) · [模块与数据契约](docs/ARCHITECTURE.md) · [离线任务导航](开发003_任务导航.html)。本机双击导航页即可查看各模块的验收说明与已有成果。成果链接依赖本机 `artifacts/` 目录。

---

## 系统架构

```mermaid
flowchart LR
    A["输入：architecture.dxf + structure.dxf + instruction.md"] --> B["底座解析层<br/>P01 题规 / 决策 / P04 块展开 / P05 分幅索引"]
    B --> C["坐标与标高<br/>P06 轴网 / P07 刚体留出对齐 + 双标高 / 变形缝 RANSAC"]
    C --> D["八类构件建模引擎<br/>柱 · 墙 · 梁 · 板/基/屋 · 门 · 窗/幕墙 · 楼梯 · 栏杆"]
    D --> E["质量门禁与导出<br/>P08 构件校验 / builder.py IFC4 闭合实体"]
    E --> F["独立回读校验<br/>verifier.py / readback.py (0 失败)"]
    F --> G["隔离评测与展示<br/>cad2bim.eval (唯一可接触 reference.ifc)"]
```

---

## 快速开始（Quick Start）

### 1. 环境准备

- **Python** ≥ 3.10（当前核验环境：Python 3.13）
- 克隆仓库并安装依赖：

```powershell
git clone <仓库地址>
cd 开发003

# 安装核心与 BIM 依赖（也可参考 requirements.lock 锁定精确版本）
pip install -r requirements.txt
pip install -e .

# 环境与依赖自检
python -m cad2bim.eval.env_check
```

### 2. 放置数据（可选，若仅浏览示例可跳过）

公开示例集与盲测集不随仓库分发。请按 [data/README.md](data/README.md) 说明将题包解压至 `data/sample/`。

### 3. 常用命令

```powershell
# 运行全套单元测试（双线回归）
python -m pytest -q --tb=short

# 单题全自动重建 IFC4（生成链路零读取 reference.ifc）
python -m cad2bim.pipeline_v01 --case-dir data/sample/001 --out-dir artifacts/sample/001

# 五题批量转换 + 隔离评测
python -m cad2bim.batch_v01 --pack-dir data/sample --out-root artifacts/sample --eval

# 运行白盒底座模块（P01–P23 均在 scripts/launchers/ 提供 .cmd 双击启动器，也支持命令行）
# 运行白盒底座模块（此分支 P01–P10 均提供根目录 .cmd 双击启动器，也支持命令行）
python -m cad2bim.p01 --help
python -m cad2bim.p08 --help
python -m cad2bim.p09 --help
python -m cad2bim.p10 --help
python -m cad2bim.p14 --help
python -m cad2bim.p15 --help
python -m cad2bim.p16 --help
python -m cad2bim.p17 --help
python -m cad2bim.p18 --help
python -m cad2bim.p19 --help
python -m cad2bim.p20 --help
python -m cad2bim.p21 --help
python -m cad2bim.p22 --help
python -m cad2bim.p23 --help
```

---

## 仓库目录导航

```text
.
├── README.md                    # 项目总览与快速开始
├── CONTRIBUTING.md              # 协作规范与合规铁律
├── PROGRESS.md                  # Codex / GPT 线里程碑进度表（P01–P23）
├── 开发003_任务导航.html         # 离线模块与验收导航主页
├── PROGRESS.md                  # Codex / GPT 线里程碑进度表（P01–P14）
├── P01_*.md ~ P14_*.md          # 各模块使用与验收说明
├── P01_*.cmd ~ P10_*.cmd        # Windows 一键启动脚本
├── 方案决策_使用与验收.md / .cmd  # 二选一题面条款自动决策与开发对比入口
├── pyproject.toml               # 包配置与 pytest 设置
├── requirements.txt / .lock     # 依赖清单与实测版本锁定
├── scripts/
│   └── launchers/               # Windows 一键启动脚本（P01–P23 与方案决策）
├── src/cad2bim/                 # 核心源码
│   ├── io/                      # 题包清单、题规解析、全块展开与 DXF 直线读取
│   ├── views/                   # 图纸分幅、双拼拆幅、排除框与详图索引
│   ├── geo/                     # 单位量距、轴网识别、刚体对齐/RANSAC 与双标高
│   ├── elements/                # 八类建筑/结构构件识别器
│   ├── ifc_engine/              # 构件契约校验、IFC4 闭合导出与独立回读
│   ├── adapters/                # 双线只读薄适配桥（codex_bridge.py）
│   ├── eval/                    # 隔离评测、3D 查看器与诊断图渲染
│   ├── pipeline_v01.py          # 端到端单题主流程
│   ├── batch_v01.py             # 多题批量转换与评测入口
│   └── p01.py ~ p23.py          # P01–P23 模块入口及内置离线 HTML 查看页
├── tests/                       # pytest 单元测试、audit 独立复算与 UI 校验脚本
├── configs/                     # 通用默认配置与公开题审题核对卡
├── docs/
│   ├── ARCHITECTURE.md          # 架构、模块职责与数据契约详情
│   ├── guides/                  # P01–P23 与方案决策使用与验收文档
│   ├── member/                  # 性能排查报告（OPTIMIZATION_REPORT.md）与复现指南（REPRODUCE.md）
│   └── research/                # 项目拆解与同类型参考调研（.docx）
├── lessons/                     # 教学示例（墙段读取与 IFC 对照微课）
├── showcase/                    # 免下载原图的轻量化成品展示（case_001 + 对比图）
└── data/                        # 数据目录说明（实际题包被 .gitignore 屏蔽）
```

---

## 合规与演进路线

- **零泄漏隔离**：`reference.ifc` 仅在开发期被 `cad2bim.eval` 读取以计算近似 F1 诊断指标，生成与导出代码无任何读取路径；`data/` 与 `artifacts/`（约 4.2 GB 过程产物）均已通过 `.gitignore` 屏蔽。
- **长期高分路线图**：
  1. **M1 底座合流与评测校准**：修复 `compare_v01.py` 聚合子件与 `LANDING` 平台归桶口径；用 P08 门禁扫描并清除隐蔽几何/宿主问题。
  2. **M2 短板拓扑重构**：门（墙心吸附 + 宿主墙厚 + 门窗表高度）、栏杆（全展开 + 临空边拓扑）、楼梯（真实斜底板闭合网格 + 方向与平台标高）。
  3. **M3 跨图联动与全楼拓扑**：梁墙闭合图推导楼板/扣洞/通用降板、立剖面联动校标高、大图 `STRtree` 性能瘦身。
  4. **M4 盲测极限抗压**：图层名乱码重命名、整体旋转、嵌套镜像与缺失单位的自动化扰动压力测试。

协作提交前请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。
