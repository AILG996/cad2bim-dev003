# 复现指南（macOS / Python 3.12）

## 0. 环境

```bash
cd cad2bim-dev003
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.lock -i https://pypi.tuna.tsinghua.edu.cn/simple
.venv/bin/pip install -e .
export PYTHONPATH=src
```

> 如果 3.12 不在 PATH：用本机 Python 3.12 解释器的完整路径执行 `<python3.12 路径> -m venv .venv`。Windows 可用 `py -3.12 -m venv .venv`，之后把 `.venv/bin/` 换成 `.venv\Scripts\`。

## 1. 解压题包

将两份原始题包 zip 放到 `data/` 下（题包不随仓库分发，`.gitignore` 已屏蔽）：

```bash
unzip -q data/AI4E-2026-sample-cad2bim.zip -d data/sample
unzip -q data/AI4E-2026-preliminary-cad2bim.zip -d data/preliminary
```

## 2. 公开样题 5 题批跑（推荐）

```bash
.venv/bin/python -m cad2bim.batch_v01 \
  --pack-dir data/sample --out-root artifacts/sample \
  --workers 4 --package-zip artifacts/sample/sample_submission.zip
```

预期：5/5 成功；001–005 的 IFC 在 `artifacts/sample/001/...`，zip 根目录为 `001.ifc`–`005.ifc`；本机实测 95.17 s（4 进程）。
如需本地近似评分（较慢，004 的 3D 对比渲染最重）：

```bash
.venv/bin/python -m cad2bim.batch_v01 --pack-dir data/sample --out-root artifacts/sample_eval --workers 4 --eval
```

## 3. P11 真实偏心柱（先跑 P01–P07 的 001 批次）

```bash
for m in p01 p02 p03 p04 p05 p06 p07; do
  if [ "$m" = "p01" ]; then
    .venv/bin/python -m cad2bim.$m --input-dir data/sample --pack-id sample
  else
    .venv/bin/python -m cad2bim.$m --cases 001
  fi
done
.venv/bin/python -m cad2bim.p11 --case-dir data/sample/001 --artifacts artifacts
```

> P11 默认取 `artifacts/p04..p07` 最新且链路一致的批次；也可用 `--keep-all` 把 12 根真实柱全部送入 P08–P10。
> 运行后会生成新的 `artifacts/p11/sample/<run>/`（`report.json`、`P11_真实柱验收.md`、P08/P09/P10 页面与 IFC）；这些生成物不入库。

## 4. 回归测试

```bash
.venv/bin/python -m pytest -q --tb=short
```

预期：236 passed, 7 skipped（`tests/test_01a_scan.py`、`test_v01_pipeline.py` 需要 `data/sample`；P11 集成测试需要 P04–P07 artifacts，否则自动 skip）。

## 5. 初赛 10 题（当前不可直接产出，见报告第四节）

```bash
.venv/bin/python -m cad2bim.batch_v01 --pack-dir data/preliminary --out-root artifacts/preliminary --workers 4
```

当前会失败：初赛 instruction 无楼层标高表，且初赛图纸的平面视图/图框体系与公开样题不同（8/10 题 `detect_floor_plan_views` 返回 0）。需要先补“初赛视图识别 + 立面/剖面/层高表标高提取”适配；不要把这个批次的失败结果当成提交包。
