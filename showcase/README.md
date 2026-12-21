# 轻量展示示例（Showcase）

本目录收录了从**零 `reference.ifc` 泄漏、零题号硬编码**的端到端自动建模流程中导出的轻量化示例文件，供克隆仓库后**免安装 Python / 免下载原始 DXF** 直接离线浏览效果。

## 目录内容

### `case_001/` — 公开题 001 完整可看成品（稳定版 v0.9.3）

- **构件统计**：611 个有效闭合三维实体 / **0 失败**（全部通过 `ifcopenshell.geom` + `trimesh` 水密回读），总闭合体积 `593.4097 m³`。
- **本地近似得分**（50 mm 双向表面采样 F1，仅用于版本对比诊断）：**`72.50 / 100`**（柱 `97.4%`、窗/幕墙 `90.2%`、梁 `84.8%`、墙 `82.4%`、板/基础/屋面 `81.5%`、门 `60.3%`、楼梯 `56.0%`、栏杆 `27.5%`）。
- **几何亮点**：包含由 `IfcTriangulatedFaceSet` 构建的直骨架 6 坡面闭合坡屋面。

| 文件 | 说明 |
| :--- | :--- |
| [001.ifc](case_001/001.ifc) | 标准 **IFC4** 闭合三维实体模型，可直接拖入 Blender（Bonsai）/ BIMvision / Revit 查看 |
| [3d_viewer.html](case_001/3d_viewer.html) | **单文件零外网** WebGL2 交互式 3D 对比查看器（支持旋转/缩放、蓝橙叠加、八类构件开关、Z 轴剖切、透明度调节） |
| [pipeline_summary.json](case_001/pipeline_summary.json) | 自动转换摘要（楼层、对齐残差、构件统计与回读指标，路径已脱敏为相对路径） |
| [verify_readback.json](case_001/verify_readback.json) | 独立重开磁盘 `.ifc` 后的几何水密回读校验报告 |
| [eval_v01_report.json](case_001/eval_v01_report.json) | 八类构件 50 mm 近似 F1 评测明细 |
| `visuals/01_f1_plan_overlay.png` | 首层原始 CAD 墙线 + 轴网 + 自动识别墙体叠图 |
| `visuals/02_3d_side_by_side.png` | 三维重建模型与参考模型并排对比图 |
| `visuals/04_cat_overlay_struct.png` | 主体结构（墙/板/柱/梁）2×2 蓝橙叠加诊断图 |
| `visuals/05_cat_overlay_arch.png` | 建筑构件（门/窗/楼梯/栏杆）2×2 蓝橙叠加诊断图 |

### `previews/` — 其他题型 3D 对比预览

- `003_3d_side_by_side.png`：公开题 003（2,422 有效 / 0 失败，均分 `67.08`）三维并排对比图
- `004_3d_side_by_side.png`：公开题 004（12,635 有效 / 0 失败，均分 `64.36`，含变形缝裙房结构图）三维并排对比图

## 如何查看

1. **浏览器离线看 3D**：直接双击本地 `showcase/case_001/3d_viewer.html`（无需联网或启动本地服务）。
2. **BIM 软件查验 IFC**：使用 Blender（安装 Bonsai 插件）、BIMvision 或 Revit 打开 `showcase/case_001/001.ifc`。
