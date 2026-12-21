# 数据目录说明

本仓库**不包含**公开示例集、初赛/复赛测试集及参考模型 `reference.ifc`（合计约 200+ MB，已在 `.gitignore` 中屏蔽）。

## 标准目录结构

请将获取到的题包按以下结构解压放置在 `data/` 目录下：

```text
data/
├── README.md                  # 本说明（仓库唯一跟踪的数据目录文件）
└── sample/                    # 公开示例集（5 题：001–005）
    ├── 说明.md
    ├── 001/
    │   ├── instruction.md     # 题规、单位、坐标原点、轴距与建模范围
    │   ├── reference.ifc      # 标准参考 IFC（仅允许 cad2bim.eval 隔离评测读取）
    │   └── input/
    │       ├── architecture.dxf   # 建筑施工图 DXF（1:1 毫米）
    │       └── structure.dxf      # 结构施工图 DXF（1:1 毫米）
    ├── 002/
    ├── 003/
    ├── 004/
    └── 005/
```

## 合规提醒

1. 请勿将任何说明文件（如本 `README.md`）放入 `data/sample/` 子目录，以免干扰题包扫描器的透明忽略测试（`scan_case_dirs`）。
2. 生成、识别、对齐与导出链路（`views/`、`geo/`、`elements/`、`ifc_engine/`、`adapters/`、`pipeline_v01.py`）**严禁读取 `reference.ifc`**；该文件仅用于 `cad2bim.eval` 的离线开发期诊断。
3. 正式盲测题包无 `reference.ifc`，放入如 `data/blind/` 的独立目录后直接指定 `--case-dir` 或 `--pack-dir` 运行即可。
