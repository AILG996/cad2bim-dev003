# 共享基础与跨线桥接层目录总览

本目录说明 **Codex 线** 与 **反重力线** 共同依赖的少量基础模块和只读适配桥。

| 路径 | 职责 | 使用方 | 备注 |
| :--- | :--- | :--- | :--- |
| `src/cad2bim/common.py` | 纯标准库工具 `sha256_file` | Codex 线 14 个模块 | 2026-12-23 新增，已消除 14 处重复 `sha256`/`digest` 实现 |
| `src/cad2bim/defaults.py` | 全局默认参数与工程常量（单位表、容差、字体候选） | 双线共用 | 唯一事实来源；根目录 `configs/defaults.py` 只是零引用的冗余转发壳 |
| `src/cad2bim/exceptions.py` | 项目统一异常类型 | 双线共用 | — |
| `src/cad2bim/io/spec_parser.py` | `instruction.md` 题规解析（兼容公开样题与初赛题规） | 反重力线及共享解析 | — |
| `src/cad2bim/adapters/codex_bridge.py` | **跨线只读薄适配桥**（决策、双轨标高、P08 预检、证据分级） | **仅反重力线调用** | Codex 线严禁反向导入此模块 |
| `configs/p01_sample_review.json` | 公开例题 `P01` 人工复核配置 | Codex 线 | — |
| `configs/p10_column.json`、`configs/p10_elevated.json` | `P10` 模拟柱与抬高层回读夹具 | Codex 线 | — |
| `pyproject.toml`、`requirements.txt`、`requirements.lock` | 包定义、依赖与测试配置 | 双线共用 | `pytest` 搜索 `tests/`，`pythonpath = ["src", "."]` |

## 边界原则

- 跨线调用只允许 **反重力线 → `adapters/codex_bridge.py` → Codex 基础能力** 单向只读依赖。
- Codex 线独立验收链路必须物理禁止加载 `adapters/codex_bridge.py`、`pipeline_v01.py`、`pipeline/` 与 `batch_v01.py`。
- `src/cad2bim/geo/storey_helpers.py`（2026-12-23 新增）目前由 Codex 线 `p12`/`p18`/`p25`/`p26`/`geo/stairs.py` 使用，如需跨线复用应保持纯函数无业务依赖。
