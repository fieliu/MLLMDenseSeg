# DenseSegMLLM

面向二维分割的多模态模型研究仓库。当前实现第一阶段的冻结主干训练和数字交换诊断。B0 使用 Qwen3.5 原生视觉网格，B1 加入 DINOv3，B2 加入 MoGe-2 几何加权和参照物外观，B4 限制参照支路传递的信息并学习局部更新门控。四组均复用冻结的 LM Head，在全部词表上归一化并直接取最大值。

## 本地验证

在已安装匹配 CUDA 的 PyTorch 环境中执行以下命令。无需下载模型权重。

```bash
python -m pip install -e ".[test,refcoco]"
python -m pytest -q
python -m densesegmllm.training.train --smoke --variant B0 --steps 100 --lr 0.01 --output outputs/smoke-b0
python -m densesegmllm.training.train --smoke --variant B4 --steps 100 --lr 0.01 --output outputs/smoke-b4
python -m densesegmllm.evaluation.swap outputs/smoke-b0/step-000100 outputs/smoke-b4/step-000100
```

`--smoke` 使用随机初始化的小型 Qwen3.5、按需加载的随机小型 DINOv3、模拟分词、合成矩形和点图，默认保留 248,320 个词表位置。只用于检查实现。CPU 调试可加 `--precision no --smoke-vocab 256`。重复运行请换用新的输出目录。

## 真实数据训练

将本地 Hugging Face 模型目录放在 `weights/Qwen3.5-2B/` 和 `weights/dinov3-vitb16/`。B0 只需前者。B2 和 B4 还需要安装 [MoGe 官方实现](https://github.com/microsoft/MoGe) 及其依赖，权重放在 `weights/moge-2-vits-normal/model.pt`。可用 `--weights` 替换根目录。

准备好 `data/raw/refcoco_annotations.zip` 与 `data/raw/train2014.zip` 后，以下命令从 RefCOCO UNC 训练划分抽取 32 张图，每个标注使用第一条描述。建议按 B0、B1、B2、B4 的顺序分别跑通。单卡先验证数步，再增加更新次数与累积步数。

```bash
python tools/data/prepare_refcoco.py data/raw data/pilot --images 32
python -m densesegmllm.training.train --manifest data/pilot/train.jsonl --variant B0 --steps 10 --accum 1 --output outputs/pilot-b0
python -m densesegmllm.training.train --manifest data/pilot/train.jsonl --variant B4 --steps 10 --accum 1 --output outputs/pilot-b4
```

也可自行提供 JSONL 清单，每条记录中的图片和掩码路径相对于清单所在目录。掩码为单通道类别索引，0 表示背景，255 忽略。等比例补边后按 16×16 像素块计算软标签。每条指令支持 2 至 10 个类别。

```json
{"image":"0001.jpg","mask":"0001.png","classes":["outside","target"],"query":"Segment the cup closest to the kettle."}
```

使用 `--mapping random` 随机分配数字并打乱类别排列，默认 `fixed`。用独立的二类开发集检查交换数字前后的正确率，非法词表预测按错误计入。以下命令需要事先准备开发集。

```bash
python -m densesegmllm.evaluation.swap outputs/pilot-b4/step-000010 --manifest data/dev/dev.jsonl --digits 7 3
```

`both_correct` 是两条指令都正确的有效像素比例，按网格预测与块内像素占比计分。它与正式评测的目标选择双正确率、原图 IoU 不同。

## 加速与恢复

- 单卡默认 BF16、PyTorch SDPA、CUDA 融合 AdamW。每进程微批为 1，有效批量为进程数乘 `--accum`。真实训练默认累积 32 次，使用 5% 预热和余弦退火。在多卡环境可用 `accelerate launch --multi_gpu --num_processes 2 -m densesegmllm.training.train ...`，按进程数调整累积步数。
- 兼容环境中安装 FlashAttention-2 后通过 `--attention flash_attention_2` 指定 Qwen 后端。Qwen3.5 线性注意力的可选快速实现还依赖 `flash-linear-attention` 和 `causal-conv1d`。以实际启动日志和测速为准。
- `--gradient-checkpointing` 对语言层重计算。全词表损失另按 `--chunk 64` 个空间位置分块重计算。显存紧张时可降至 16，词表大小不变。
- 在 CUDA 设备上运行 `python tools/diagnostics/bench_vocab.py --chunks 64 16` 可单测 1,024 个位置、2,048 维、248,320 个词表位置的随机输出层。显存统计扣除了已分配的输入和权重，结果仅覆盖输出层及损失的前向与反向。
- `train.jsonl` 记录损失、合法符号率、网格准确率、梯度范数、耗时和峰值显存。每 `--save-every` 步及末步保存可训练层、优化器和随机状态。保持模型权重、清单、训练参数和进程数不变，原命令加 `--resume outputs/<运行名>/step-000500` 恢复中断的训练。
- 当前范围为分割对齐阶段。尚未实现问答混训、LoRA 后续阶段及正式 Benchmark 评测。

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
