# CAD2BIM dev003 性能排查与优化报告

> 环境：macOS 15.0.1 / Intel i9-9880H（16 线程）/ 16 GB；Python 3.12.16；依赖按 `requirements.lock` 锁定。
> 数据：公开样题 `sample 001–005`、初赛测试集 `preliminary 001–010`（赛题 ZIP，未随仓库分发）。
> 结论先行：**不是单点变慢，而是“轴网块被反复展开 + 逐件 IFC API + 串行批跑”叠加；另外 P11 只写了一半、未接线。**

## 一、复现的“慢”在哪里

### 1. 主链路单题耗时（优化前）

| 题号 | 墙/柱/梁/板/门/窗/梯/栏 | 有效件 | 墙钟耗时 | 主要阶段 |
|---|---|---:|---:|---|
| 001 | 311/43/120/11/32/20/6/24 | 567 | **47.82 s** | `detect_and_align_struct_views` 31.9 s |
| 004 | 6021/646/3049/82/719/457/75/125 | 11174 | **200.39 s** | `export_elements_to_ifc` 52.3 s、`verify_ifc_independent` 43.0 s、`detect_and_align_struct_views` 28.4 s、`audit_batch_with_p08` 10.3 s |

拆解 001：`detect_and_align_struct_views` 占 31.86 s/46.63 s；其中 `align_floor_view` 对 16 个视图反复调用 `_extract_axes_in_view`，每次重新展开结构图块。001 结构图有 13,905 个“轴网候选图元”（其中 2,529 个文字），`iter_grid_entities` 在 20 次调用里重复复制/展开。004 结构图更夸张：68,512 个图元、21 个视图；另外 11,174 个构件的 IFC 导出/回读是第二大头。

### 2. P11 的真实状态

仓库的 P11 只有 `geo/column_sections.py`、`geo/column_audit.py` 两个半成品：没有 CLI、没有测试、没有接入 P08–P10。`recognize()` 直接拿整张结构图的 rows 匹配：

- 整图有 277 根 `COLU` 轮廓，但只有 15 根在 F2 墙柱平面内；
- `KZ4` 这个柱号在 3 个图框各有一份柱表 → `column_table()` 抛“匹配到 3 项”，277 根里只认出 1 根（KZ4a）；
- 不是“算得慢”，是**跨图框重复匹配**导致大部分柱被 held、P11 结果不完整。

## 二、改了什么

| 文件 | 改动 | 效果 |
|---|---|---|
| `views/dxf_utils.py` | ① `block_contains_grid` 要求块内至少有 1 条真正轴线（避免把带 `DIM_IDEN` 的详图块误判为轴网块）；② 同一文档缓存展开后的轴网实体；③ 只保留轴线/轴号/文字/INSERT，丢弃 DIMENSION/HATCH 等无关图元 | 001 结构轴网图元 13,905 → 3,426；004 68,512 → 18,525；轴网提取不再随视图数重复展开 |
| `ifc_engine/builder.py` | ① 所有构件共享原点恒等 `IfcLocalPlacement`，不再逐件 `geometry.edit_object_placement`；② 直接构造 `IfcPropertySet`/`IfcRelDefinesByProperties`，不再逐件 pset API；③ 直接建 `IfcRelContainedInSpatialStructure`，不再调用会逐件重算局部放置的 `spatial.assign_container` | 004 导出 52.98 s → **18.97 s**；001 导出约 1.3 s → 1.1 s；IFC 体积/回读结果不变 |
| `batch_v01.py` | 新增 `--workers N`（多进程、按题隔离、异常不吞整批）与 `--package-zip`（强制 zip 根目录 `001.ifc`…、文件数/大小预检）；新增 `wall_seconds` | 5 题 4 进程总墙钟 **95.17 s**；5/5 成功，提交包 4.18 MB |
| `p05.py` | 中文字体不再写死 Windows/Linux 路径，按 `CAD2BIM_CJK_FONT` → Windows → Linux → macOS 字体回退；找不到时明确报错 | 修复 macOS 上 P05 “cannot open resource”，P05–P07 链路可跑 |
| `io/spec_parser.py` | 单位声明兼容“输入 DXF 按 1:1 绘制，单位为毫米”；轴号正则支持 `2-1`、`D-1`、`1/01` 等 | 公开样题 + 初赛 10 题 instruction 均可解析 |
| `geo/column_sections.py` | `recognize()` 增加视图范围过滤（frame bbox + 1 m 余量） | 001 F2 由 1 根恢复为 **12 根真实柱**；3 根因轴边/交点证据不足显式 held |
| `p11.py`（新增） | P11 入口：P04–P07 最新批次 → 选墙柱视图 → 按偏心距排序 → 独立复量 → P08→P09→P10 → 报告 | 选中 `F2-KZ6-3-A-A6C`；P10 `ok=True`；复量 vs 回读最大误差 0.0 mm |
| `tests/test_p11.py`（新增） | 视图范围过滤单测 + 真实 001 识别回归（无 artifacts 自动 skip） | 2 passed |
| `tests/test_01a_scan.py`、`tests/test_v01_pipeline.py` | 去掉硬编码 `d:\开发003\...`，改为仓库相对路径；数据缺失时 skip | macOS 可跑；2 个原先失败用例恢复 |
| `P11_使用与验收.md`（新增） | P11 验收与复现说明 | — |

## 三、优化后结果

### 1. 单题对比（同一台机器、同一份数据）

| 指标 | 001 优化前 | 001 优化后 | 004 优化前 | 004 优化后 |
|---|---:|---:|---:|---:|
| 墙钟 | 47.82 s | **18.63 s** | 200.39 s | **124.48 s**（独立）/ **90.05 s**（4 进程批跑内） |
| pipeline 内部计时 | 44.27 s | **15.81 s** | 197.50 s | **121.50 s** |
| 有效/失败件 | 567 / 0 | 567 / 0 | 11174 / 0 | 11174 / 0 |
| 分类计数 | 与优化前一致 | 与优化前一致 | 与优化前一致 | 与优化前一致 |
| 回读体积 | 594.8733 m³ | 594.8733 m³ | 13433.072 m³ | 13433.072 m³ |

> 001 约 **2.6×**；004 独立约 **1.6×**，在 4 进程批跑窗口内 90 s。004 的剩余大头是 `verify_ifc_independent`（约 40 s，逐件 `ifcopenshell.geom.create_shape` + 水密体积）和结构对齐（约 20–28 s）；本轮未强改 verifier，避免影响 P08–P10 的独立校验口径。

### 2. 公开样题 5 题批跑（4 进程）

```text
[1/5] 001 ok 17.35s   → 567 有效 / 0 失败
[2/5] 003 ok 29.47s   → 2067 / 0
[3/5] 005 ok 30.15s   → 2865 / 0
[4/5] 002 ok 50.57s   → 2074 / 0
[5/5] 004 ok 90.05s   → 11174 / 0
总墙钟 95.17 s；5/5 成功；sample_submission.zip 4.18 MB
```

命令：

```bash
PYTHONPATH=src .venv/bin/python -m cad2bim.batch_v01 \
  --pack-dir data/sample --out-root artifacts/sample --workers 4 \
  --package-zip artifacts/sample/sample_submission.zip
```

（提交包只打包 IFC；本报告不构成上传/提交动作。）

### 3. P11 真实柱

```text
python -m cad2bim.p11 --case-dir data/sample/001 --artifacts artifacts
→ P11 ok: F2-KZ6-3-A-A6C | 偏心 [-55.0, -80.0] mm | 体积 0.462 m³ | P10=True
```

- 001 F2 墙柱平面识别 12 根真实柱，按偏心距排序选 `F2-KZ6-3-A-A6C`；独立复量四边 `[-230, 120, -280, 120] mm`、标高 `3800→7100 mm`、体积 `0.462 m³`；P08→P09→P10 全通过；最大误差 `0.0 mm`。
- 详见 `P11_使用与验收.md`；生成物在本地 `artifacts/p11/sample/<run>/`（不入库）。

### 4. 回归测试

`pytest -q`：**236 passed, 7 skipped**（macOS/Python 3.12；此前 2 个 Windows 硬编码用例已修复）。P05–P07 专项 64 passed；P11 专项 2 passed。

## 四、初赛 10 题：本轮**没有**产出可提交结果（重要）

我尝试对 `data/preliminary` 执行 10 题批跑，**全部在 0.01 s 内失败**；随后单跑 001，定位到根因：

1. 初赛 `instruction.md` 没有公开样题那样的“首层/二层/三层完成面标高”表，只有“首层完成面 ±0.000 对应 Z=0”；
2. 初赛图纸的楼层平面标题/图框体系与公开样题不同：`detect_floor_plan_views()` 对 prelim 001 返回 **0 个视图**（23 个候选框，0 个通过）；对 10 题逐题扫描的结果是：**8/10 题视图数为 0**（001、002、004、005、006、007、009、010），003 检出 6 个但 `title=None`，008 检出 4 个但 `title=None`，10 题题规标高表均为 0 条；
3. `extract_storey_elevations()` 因无题规标高表、视图为空而抛 `InvalidGeometryError`。

也就是说：**当前 `pipeline_v01` 只对公开样题 001–005 这套出图风格有效；初赛 10 题需要补“初赛视图识别 + 立面/剖面/层高表标高提取”的适配，这不是靠性能优化能解决的。** 因此本轮没有把 10 个 IFC 塞进提交包，也没有向天池上传任何内容；避免用不完整/错误结果占提交次数。建议下一步单独立项：用 prelim 001 做第一个闭环，先把 10 题都跑到“文件级有效”，再谈分。

## 五、复现环境与数据

```bash
cd cad2bim-dev003
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.lock -i https://pypi.tuna.tsinghua.edu.cn/simple
# data/sample、data/preliminary 解压到 data/ 下（不随 git 分发）
PYTHONPATH=src .venv/bin/python -m cad2bim.p11 --case-dir data/sample/001 --artifacts artifacts
```

## 六、剩余风险 / 建议

1. **初赛 10 题适配**是最高优先级；当前不能直接提交 10 个 IFC。
2. `verify_ifc_independent` 仍是最慢单点（004 约 40 s）；如需再提速，可做“按 STEP id 分片的多进程回读”，但需保持独立校验口径不变。
3. P11 目前只覆盖“中间楼层板面~板面”的墙柱视图（001 的 F2）；F1 基顶、F3 屋面层需补标高口径后才能纳入。
4. 批跑默认 `workers=1`；建议 `workers=3–4`，每进程约 0.6–1.5 GB 内存，机器 16 GB 足够；不要把 workers 开到 8+。
5. 本轮没有改 `reference.ifc` 隔离、P08/P09/P10 校验口径和硬编码红线；所有生成链路仍未读取 reference.ifc。

## 七、第七轮整改（2026-12-27）

本轮不做识别判据改动，只做可移植性、可观测性与默认参数防呆：

- 全量回归 `18 failed / 532 passed / 32 skipped / 64.58s` → **`0 failed / 545 passed / 50 skipped / 31.95s`**（搬到主仓最新 `main` = `75561c8`/R285 后复跑 `0 failed / 546 passed / 50 skipped / 30.35s`）（18 个红字的真因是测试读本机 `artifacts/` 时间戳批次目录，已改为显式 skip 契约）
- 轴号块判据加文档级缓存：A/B 实测 **4.80×–26.33×**，判据逐位一致；但该环节占单题端到端 < 1.3%，**端到端墙钟无可测变化**
- `p11`/`p25` 去掉「忘传参数就静默跑 001/F2」的默认值，新增 `cad2bim.io.runs`
- 新增 `cad2bim.obs.counters`，10 处刻意静默的 `except Exception` 变为可计数
- 十题端到端逐类构件数、有效件数、水密体积**零变化**

完整取证与下一步判据见 [docs/member/第七轮整改_20261227.md](docs/member/第七轮整改_20261227.md)。
