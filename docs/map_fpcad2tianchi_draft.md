# FloorPlanCAD 35 类 → 天池 PNG2SVG 26 类映射草案（R280，未实战验证）

> 来源：`VITA-Group/CADTransformer/config/anno_config.py`（官方源码直读，2026-12-27 抓取）。
> 目标类集来源：`artifacts/png2svg_eval_final.json` 逐类聚合（sample reference 实测 26 类）。
> 状态：**草案**。凡标 ⚠ 的行需在 sample 上实证后再定，不得凭猜测进训练管线。

## 1:1 直接映射（高置信）
| FloorPlanCAD | 天池 | 依据 |
|---|---|---|
| single door (1) | single_leaf_door | 同义 |
| double door (2) | double_leaf_door | 同义 |
| window (7) | glass | 天池无 window 类，窗玻璃即 glass |
| bay window (8) | glass | 同上 ⚠（凸窗线形差异需验证） |
| blind window (9) | glass | ⚠ 死窗是否也标 glass |
| opening symbol (10) | opening | 同义 |
| sofa (11) | sofa | 同义 |
| bed (12) | bed | 同义 |
| chair (13) | chair | 同义 |
| table (14) | table | 同义 |
| sink (19) | sink | 同义 |
| bath tub (23) | bathtub | 同义 |
| squat toilet (25) | squat_toilet | 同义 |
| urinal (26) | urinal | 同义 |
| toilet (27) | toilet | 同义 |
| stairs (28) | stairs | 同义 |
| elevator (29) | elevator | 同义 |
| wall (33) | wall | 同义 |

## 归并映射（需裁决）
| FloorPlanCAD | 建议天池类 | 理由/风险 |
|---|---|---|
| sliding door (3) | single_leaf_door ⚠ | 天池无滑动门；单弧≈单开，但滑动门图例常无弧——可能该进 opening |
| folding/revolving/rolling door (4,5,6) | double_leaf_door / opening ⚠ | 罕见类，训练时可并入 nearest，推理仲裁时用规则弧数 |
| bath (22) | bathtub ⚠ | bath 与 bath tub 在 FPCAD 分两类，天池只有一个 bathtub |
| washing machine (24) | other_plumbing_fixture ⚠ | 天池无洗衣机；洁具类兜底 |
| gas stove (18)/refrigerator (20)/airconditioner (21) | 丢弃（不输出） | 天池 26 类无对应 → 输出必造 0 分类（R265 定律） |
| TV cabinet/Wardrobe/cabinet (15,16,17) | 丢弃 | 同上（天池无家具柜类） |
| escalator (30) | 丢弃（或 stairs ⚠） | 先丢弃保 precision |
| row chairs (31)/parking spot (32) | 丢弃 | 天池无对应 |
| curtain wall (34) | glass ⚠ | 玻璃幕墙→glass 与 CAD2BIM 侧词表同构，但需 sample 实证 |
| railing (35) | 丢弃 | 天池 26 类**无** railing（SVG 侧） |

## 天池独有类（FloorPlanCAD 无 → 继续走现有规则通道）
`grid / concrete_column / concrete_beam / steel_beam / steel_column / foundation / rebar / drain / annotation / other_plumbing_fixture(部分)`
→ 这些正是我们规则管线已覆盖或已定性的（R261/R267/R270），模型与规则**分工不重叠**。

## 冲突仲裁原则（模型 vs 规则同时给标签时）
1. 规则高证据类优先：door 弧（R220+R263）、grid 气泡传播（R266）——它们的 precision 已验证。
2. 模型只负责补"规则恒 0 且映射高置信"的类：furniture/toilet/wall-opening 等。
3. 任何类是否启用，以 sample 十题 A/B 净效应为准（本会话基线纪律）。

## 落地清单（GPU 到位后顺序）
1. ~~下载~~ **已核实可直接下载（R280 实测 status 200）**：
   - Train set1: `https://drive.google.com/uc?id=1HcyKt6qWeXog-tRfvEjdO3O3TN91PXGL`（1.456 GB）
   - Train set2: `https://drive.google.com/uc?id=1kSS7OB_EEu7VJzb0W8DK9_nu1EvshioV`（2.127 GB）
   - Test set: `https://drive.google.com/uc?id=1jxpYgxnLUbXEzMOsjaMPQFSuvmvHimiZ`（1.843 GB）
   本地暂存 `D:\天池赛2个\data\floorplancad\`（下载不占推理预算，本机硬盘已确认容量）。
2. 用 `preprocess/preprocess_svg.py` 出图元；套本映射表转 26 类。
3. CADTransformer 从零训（issue#27 确认无预训练权重；~2h/epoch CUDA）。
4. 推理：我们的 prelim PNG → 矢量化图元（extract.py 现成）→ 模型分类 → 与规则输出仲裁合并。
5. ArchCAD-400k（更大增强池）需用户实名申请 gated 访问——**非必需**（FloorPlanCAD 已够起步）。
