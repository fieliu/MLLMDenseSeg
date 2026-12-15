# DenseSegMLLM

面向二维分割的多模态模型研究仓库。当前已建立目录和 Python 包，训练、推理和评测入口待实现。

## 代码放在哪里

| 路径 | 用途 |
| --- | --- |
| `original/<项目名>/` | 原始代码快照，保留原目录、许可证和来源版本信息 |
| `src/densesegmllm/data/` | 数据集适配、指令构造、采样与批处理 |
| `src/densesegmllm/models/` | 模型组装，下分 `backbones/`、`geometry/`、`fusion/`、`heads/` |
| `src/densesegmllm/training/` | 损失、优化器和训练循环 |
| `src/densesegmllm/inference/` | 推理、解码和掩码还原 |
| `src/densesegmllm/evaluation/` | 评测协议与指标 |
| `configs/` | 可复用的 `data/`、`models/`、`train/`、`eval/` 配置，实验组合放在 `experiments/` |
| `tools/data/`、`tools/diagnostics/` | 离线数据处理与独立诊断工具 |
| `scripts/` | 训练、推理及评测启动脚本 |
| `tests/unit/`、`tests/integration/` | 单元测试与跨模块测试 |

引入外部代码时，将源码单独提交到 `original/<项目名>/`，跳过嵌套的 `.git`、数据和权重，记录上游地址与版本。后续改动放进 `src/densesegmllm/`，方便回查原始实现。自研代码可以直接放入对应模块。

## 本地目录

Git 忽略根目录下的 `docs/`（研究计划与设计）、`data/`（原始数据、清单和缓存）、`weights/`（预训练权重）、`outputs/`（训练产物和评测结果）以及 `configs/local/`（本机配置）。克隆仓库后按需创建这些目录，研究资料需单独备份。

提交前运行 `git status --short` 查看文件范围。用 `git check-ignore -v <路径>` 查询具体忽略规则。
