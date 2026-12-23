# 架构与数据契约（Architecture）

本文档说明 `src/cad2bim/` 的分层结构、双线职责边界以及核心数据契约，供新加入成员和评审者快速定位代码。

## 一、源码子包职责

| 目录 / 文件 | 职责 | 所属工作线 |
| :--- | :--- | :--- |
| `src/cad2bim/io/` | `manifest.py`（输入白名单与 SHA-256 隔离）、`spec_parser.py` / `requirements.py`（题规解析）、`lines.py`（原始直线保序）、`blocks.py`（嵌套图块展开、`0` 层继承、平面镜像判定、精确文字锚点） | 底座 / Codex |
| `src/cad2bim/views/` | `dxf_utils.py`（DXF 读取与 `\M+5` 转义解码）、`plan_splitter.py` / `struct_splitter.py`（建/结平面分幅、双拼拆幅与基础/降标高识别）、`catalog.py` / `view_index.py`（纸框编号、排除区屏蔽、详图索引与楼层配对） | 双线共用 |
| `src/cad2bim/geo/` | `measure.py` / `measure_preview.py`（单位换算与量距）、`axes.py`（轴线与轴号识别）、`grid_aligner.py`（刚体对齐 + 变形缝 RANSAC 共识）、`registration.py`（固定三点大三角形拟合 + 留出校验 + 禁反射）、`elevation_extractor.py` / `levels.py`（双轨标高提取） | 双线共用 |
| `src/cad2bim/elements/` | 八类构件检测器：`wall_detector.py`、`column_detector.py`、`beam_detector.py`、`slab_detector.py`（含直骨架 3D 坡屋面与筏板/独基底座）、`opening_detector.py`（门/窗/幕墙与宿主墙留洞）、`stair_railing_detector.py`（跨层梯井、踏步、休息平台与护栏） | Antigravity 主链路 |
| `src/cad2bim/ifc_engine/` | `builder.py`（IFC4 `IfcExtrudedAreaSolid` + `IfcTriangulatedFaceSet` 闭合导出）、`verifier.py` / `readback.py`（独立重开磁盘 `.ifc` 的几何与水密回读校验）、`record_schema.py` / `records.py`（`CanonicalElement` 字段/几何/引用校验） | 双线共用 |
| `src/cad2bim/adapters/` | `codex_bridge.py`：在不修改 Codex 文件的前提下，为 `pipeline_v01.py` 提供内存态方案决策、双轨标高提取与 P08 前置体检适配 | 合流适配层 |
| `src/cad2bim/eval/` | `compare_v01.py`（50 mm 双向表面采样诊断）、`render_3d_viewer.py`（单文件离线 WebGL2 3D 查看器）、`render_cat_views.py`（2×2 叠图渲染）、`render_review_html.py`（总验收报告）、`env_check.py`（环境自检） | **严格隔离评测区** |
| `src/cad2bim/pipeline_v01.py` | 端到端单题全自动建模主程序 | Antigravity 主链路 |
| `src/cad2bim/batch_v01.py` | 多题批量转换与可选隔离评测入口 | Antigravity 主链路 |
| `src/cad2bim/decisions.py` / `decision_evidence.py` | 题面二选一许可条款的比赛自动决策与开发对比 | Codex 底座 |
| `src/cad2bim/p01.py` ~ `p17.py` | 白盒分步工具入口（每步附带独立 HTML 离线查看模板） | Codex 底座 |
| `src/cad2bim/p01.py` ~ `p14.py`（本分支代码至 P10） | 白盒分步工具入口（每步附带独立 HTML 离线查看模板） | Codex 底座 |

## 二、核心数据契约

1. **统一单位与坐标系**
   - 内部计算与输出 IFC 长度单位统一为 **毫米（`mm`）**。
   - 平面坐标以首层建筑平面 `1×A`（或题规指定）交点为全局原点 `(0, 0)`，各层按同名轴线做二维刚体变换（禁止镜像反射与非等比缩放）。
   - 构件绝对标高采用全球统一 Z 坐标（首层建筑完成面为 `0.0 mm`），允许负值（地下室/基础）。
2. **双轨独立标高（`geo/levels.py`）**
   - `arch_finish_z_mm`：建筑完成面标高（墙底、门底、窗台基准、楼梯起终点、栏杆底参考）。
   - `struct_top_z_mm`：结构板顶标高（楼板顶、梁顶、柱分层截断参考）。
   - 同层同类存在矛盾或缺证时保留 `None` 并写入 `issues`，禁止静默混用或用多数票覆盖。
3. **标准构件记录 `CanonicalElement`（`ifc_engine/record_schema.py`）**
   - 必含字段：`element_id`、`category`、`ifc_class`、`predefined_type`、`storey_id`、`unit`（固定 `"mm"`）、`geometry_type`、`profile_mm`、`z_bottom_mm`、`z_top_mm`、`host_id`、`parent_id`、`provenance`（`file`、`handle`、`insert_path`、`view_id`、`source_type`）。
   - 几何约束：数值必须有限；`z_top_mm > z_bottom_mm`；轮廓不允许自相交或退化；重号与悬空宿主引用一律拦截。
   - 当前 P08 校验覆盖 `vertical_extrusion` 与 `opening` 两类；坡屋面等三角网构件由 `builder.py` 导出并经 `verifier.py` / `readback.py` 独立回读验证闭合性。
4. **双模决策隔离（`decisions.py`）**
   - `competition` 模式：每次从题包输入重新取证并输出唯一选择，拒绝导入任何人工实验文件。
   - `development` 模式：允许显式导入手选实验 JSON 进行对照，产物存入独立目录。

5. **局部样本与墙段交接（P11–P23）**
   - P11 引用 P07 的定位结果。P12 梁板、P13 基础与屋面、P14 墙边分别引用 P07 与 P11 的批次，样本范围见[进度与交接](../PROGRESS.md)。
   - P14 输出全局 XY 毫米坐标的墙边对。P15 仅消费 `wall_edge_pairs.json` 的 `pairs`，按 `edges` 回查 `sources`。`aliases` 仅作追溯，待核和剔除记录不进入墙段连接。详见 [P14 验收说明](guides/P14_使用与验收.md)。
   - P15 把墙段连接成节点与墙跑，缺口独立编号。疑似门洞只标记、不填平，`filled_mm` 必须为 0。P16 只消费 `gaps.json` 中的门洞与洞口候选，交接缝、长断开和自由端不得当作门窗。详见 [P15 验收说明](guides/P15_使用与验收.md)。
   - P16 回到 P04/P07 的建筑图解析门窗表与门窗块，输出门窗定位和开洞体。未决洞口不硬配、不补墙，`wall_added_mm` 与 `filled_mm` 必须为 0；墙体扣洞留给整楼合流。详见 [P16 验收说明](guides/P16_使用与验收.md)。
   - P17 只读 P16 的 12 门、4 窗与 16 个开洞体，按 A-07/A-08 立面的轴号、层高线和 `立面门窗` 闭合外框标定四个立面，筛出二层通高玻璃单元并按墙线并带；同一区域的普通窗并入幕墙分格，分格保留父级幕墙带。未决洞口不参与，`walls_added_mm` 与 `filled_mm` 仍为 0。详见 [P17 验收说明](guides/P17_使用与验收.md)。
   - P18 只读 P17 批次与 P04/P07 的 A-03、A-04、A-05、A-09，按 `0A-E-STRS` 踏面定梯段、按剖面半平台定级数，生成 2 条楼梯、4 个梯段和 2 个平台；栏杆取 `0A-E-STRS-RAIL` 与建筑说明第 12 条。室内外踏步、护窗栏杆不纳入，`walls_added_mm` 与 `filled_mm` 仍为 0。详见 [P18 验收说明](guides/P18_使用与验收.md)。
   - P19 把 P15 墙段按 `run_id` 归到墙跑父级，把 P16 门窗、P17 幕墙分格、P18 楼梯平台栏杆统一到 F1–F3 楼层容器；对已定位门窗补过梁、窗下墙，O002 并入幕墙后不再生成普通窗，5 扇带内门保留，6 个未决洞口不补。重复构件与补洞重叠均须为 0。详见 [P19 验收说明](guides/P19_使用与验收.md)。
   - P20 从 P11–P18 报告取应有数量，扣掉已并入幕墙的窗，与 P19 模型逐类求差；再检查父级、编号、几何位移，并以 P18 交付为基准做版本增删。结构构件缺失单列为漏建，P19 新增的过梁、窗下墙不计入多建。详见 [P20 验收说明](guides/P20_使用与验收.md)。
   - P21 只读 P01–P20 批次，逐题检查 P01 `cases` 与 P02–P07 `complete_cases`，P11–P20 只对 001 放行；校验五题 15 份输入的字节数与 SHA-256，输出“题 × 阶段”矩阵、阻塞点、6 项交接缺口和 9 条复现命令。不重跑上游、不生成 IFC。详见 [P21 验收说明](guides/P21_使用与验收.md)。
   - P22 把 P19–P21 的关键 JSON、P23 完整模型与 3D 页、截图、P01–P23 源码测试与文档复制到 `package/`，逐文件写 SHA-256，扫描 `.ifc`、`reference`、`data/sample` 后压缩成 `submission.zip`；8 项检查覆盖矩阵、输入、199 构件、漏建 0、哈希、合规、源码与回归。详见 [P22 验收说明](guides/P22_使用与验收.md)。
   - P23 只读 P19 模型、P20 报告与 P11–P13 已放行结构 JSON，把柱 12、梁 11、板 11、基础 1、屋面 6、踏步 2、山墙 2 共 45 件按 `S-{category}-{element_id}` 编号并入，输出 `model_full.json`（199 构件）与 `structure.json`；漏建按“应有 −（实有 − 过梁/窗下墙补洞）”计算为 0。P19 原 `model.json` 不改写，屋面按 RF 10500 原标高保留并在报告标注 3300 mm 待核。详见 [P23 验收说明](guides/P23_结构合拢.md)。

## 三、关联资料索引

- 里程碑与单模块验收文档：[PROGRESS.md](../PROGRESS.md)、`docs/guides/P01_使用与验收.md` ~ `docs/guides/P22_使用与验收.md`、`docs/guides/P23_结构合拢.md`、`docs/guides/方案决策_使用与验收.md`
- 早期调研与方案拆解：`docs/research/开发003_项目拆解与参考调研.docx`、`docs/research/开发003_同类型项目与参考调研.docx`
5. **局部样本与墙边交接（P11–P14）**
   - P11 引用 P07 的定位结果。P12 梁板、P13 基础与屋面、P14 墙边分别引用 P07 与 P11 的批次，样本范围见[进度与交接](../PROGRESS.md)。
   - P14 输出全局 XY 毫米坐标的墙边对。P15 仅消费 `wall_edge_pairs.json` 的 `pairs`，按 `edges` 回查 `sources`。`aliases` 仅作追溯，待核和剔除记录不进入墙段连接。详见 [P14 验收说明](../P14_使用与验收.md)。

## 三、关联资料索引

- 里程碑与单模块验收文档：[PROGRESS.md](../PROGRESS.md)、根目录 `P01_使用与验收.md` ~ `P14_使用与验收.md`、`方案决策_使用与验收.md`
- 早期调研与方案拆解：根目录 `开发003_项目拆解与参考调研.docx`、`开发003_同类型项目与参考调研.docx`
- 展示成品包与脱敏摘要：[showcase/README.md](../showcase/README.md)
