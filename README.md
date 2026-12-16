# DenseSegMLLM

面向二维分割的多模态模型研究仓库。当前主版本为 Qwen3.5-2B + DINOv3 ViT-B/16。三个 DINO 版本均冻结视觉塔和 LM Head，使用全部词表归一化与预测。早期 B0、B1、B2、B4 入口保留兼容。

## DINO V1

默认主模型为 `DINO-B`，采用 `--injection premerge`。在 Qwen 原始 Merger 前做一次融合，计算 `F = Qwen_patch + α × MLP(LN(DINO_patch))`。α 为可训练标量，初值为 0.02。两路输入均取视觉编码器末层，DINOv3 固定为 ViT-B/16，变体名称只区分专家结构。

- 语言分支将 F 按原生 2×2 顺序交给冻结 Merger。512×512 图像产生 256 个语言模型视觉 Token；768×768 适配阶段产生 576 个，密集网格为 48×48，见[分辨率适配](#分辨率适配从-512-到-768)。
- 密集分支直接投影同一个 F，保留 1024 个位置并加入二维位置编码。生成 `<SEG>` 后，六层专家依次读取 Qwen 六个全注意力层的上下文隐藏状态，每层只更新密集查询。默认宽 512，8 个头。

| `--variant` | 读取的 Qwen3.5 层（从 1 计数） | 分割模块 |
| --- | --- | --- |
| DINO-Base | 24 | 一次交叉注意力 |
| DINO-S | 8、16、24 | 三层联合注意力，对照 |
| DINO-B | 4、8、12、16、20、24 | 六层联合注意力，默认主模型 |

使用下方的安装命令安装依赖。模型目录为 `weights/Qwen3.5-2B` 和 `weights/dinov3-vitb16`，可用 `--weights` 替换。DINO 版本无需深度数据或 MoGe。以下命令从仓库根目录执行，输出目录需为空。

```bash
python -m densesegmllm.training.train --variant DINO-B --smoke --steps 2 --output outputs/dino-b-smoke
python tools/data/prepare_refcoco.py data/raw data/pilot --images 32
python -m densesegmllm.training.train --variant DINO-B --manifest data/pilot/train.jsonl --steps 10 --accum 1 --gradient-checkpointing --output outputs/dino-b-pilot
```

### 先做纯规则分割实验

用上一步导出的 RefCOCO 训练集构造提示、数字和目标回答。图像、指代表达和掩码沿用原标注，无需调用大模型。以下实验从头训练新增模块和 rank 8 LoRA，不混通用问答，不训练解释文本。原始 LM Head 保持冻结。

```bash
python tools/data/prepare_rules.py data/pilot/train.jsonl data/rules --dev-images 8
python -m densesegmllm.training.train --mapping rules --manifest data/rules/train_fixed.jsonl --steps 4 --accum 1 --lora-rank 8 --lr 1e-4 --lora-lr 1e-4 --text-weight 1 --chunk 128 --output outputs/rules-fixed
python -m densesegmllm.training.train --mapping rules --manifest data/rules/train_paired.jsonl --steps 6 --accum 2 --lora-rank 8 --lr 1e-4 --lora-lr 1e-4 --text-weight 1 --chunk 128 --init-from outputs/rules-fixed/step-000004 --output outputs/rules-paired
```

以上步数只验证训练流程。生成器按图像划分，最后 8 张不同图片留出。每条样本的 `symbols` 按掩码类别顺序排列，文本标记只监督一次。使用单清单成对训练时，每次将正反两条分配给相邻微批次。单卡用偶数梯度累积步数可让每次更新同时看到两个方向。

| 清单后缀 | 输入 | 目标回答 |
| --- | --- | --- |
| fixed | 给定 outside=0、target=1 | `<SEG>` |
| paired | 同图同目标，0/1 与 1/0 各一次 | `<SEG>` |
| 01echo | 与 paired 相同的目标和数字，要求先复述 | 映射表及 `<SEG>` |
| random | 其他数字组合，打乱表格行序并配对交换 | `<SEG>` |
| echo | 提供完整映射，要求按标准顺序复述 | 映射表及 `<SEG>` |
| assign | 提供起始数字及类别顺序，要求连续编号 | 按规则生成映射表及 `<SEG>` |
| heldout | 只在验证集提供 3/7 与 7/3 | `<SEG>` |

验证阶段先检查 paired，通过后再用 random、echo 和 assign 各自的清单续训。assign 验证按规则编号，类别名称已给出。heldout 留出的是数字组合，单个 3、7 可出现在其他训练组合中。

```bash
python -m densesegmllm.evaluation.swap outputs/rules-paired/step-000006 --rules --manifest data/rules/dev_paired.jsonl
python -m densesegmllm.evaluation.swap outputs/rules-paired/step-000006 --rules --manifest data/rules/dev_paired.jsonl --generate --max-tokens 8
```

`--rules` 使用成对清单内的实际提示与编码。默认提供完整目标回答，`--generate` 让模型自由生成。记录触发率、完整回答 token 匹配率、两个方向的前景 IoU 和同时正确率。分割始终按任务指定的映射计分。测试表格生成时换用对应检查点和 dev_echo 或 dev_assign，生成长度建议至少 32。单向 fixed 清单不能用于成对诊断。

### 从原始标注生成 VLM 训练分片

从仓库根目录执行。准备 `data/raw/` 下的 refcoco_annotations.zip、refclef.zip、annotations_trainval2014.zip、ReasonSeg.zip、saiapr_tc-12.zip 和 train2014.zip。解压和生成命令只写新目录，已有数据可直接从检查命令开始。若未创建小样本开发集，可省略 `--exclude data/pilot/dev.jsonl`。

```bash
python -m pip install -e ".[vlm]"
python tools/data/unpack_annotations.py data/raw data/unpacked
python -m tools.data.prepare_vlm data/unpacked data/raw/train2014.zip data/vlm --exclude data/pilot/dev.jsonl
python -m tools.data.audit_vlm data/vlm --size 512 --max-seq-len 1024
```

每个来源的 `index.json` 记录分片文件名和行数。每片最多 2048 行，保留相邻正反指令。每行含 `messages`、`images`、`classes`、`symbols`、`mask` 等字段。类别顺序对应掩码索引，`symbols` 给出本轮任务的数字映射。图片路径以索引目录为基准，COCO 用 `压缩包路径::成员路径` 按需读取。掩码为压缩 RLE 或 PNG，255 为忽略区。其他框架需适配图片加载、空间监督和专家前向。

- RefCOCO / RefCOCO+ 用 UNC，RefCOCOg 用 UMD，RefCLEF 用 UNC。只使用 train，跨三个 COCO 指代库按图片排除所选划分的验证集与测试集。原始 Google、Berkeley 等其他划分保留在解压目录中。
- COCO 使用训练集实例标注合并同类目标，忽略同类 crowd 区域，生成 8/3 和 3/8。通用字幕与关键点仅解压。指代与 ReasonSeg 使用 0/1 和 1/0。
- ReasonSeg 只转换 train，跳过 flag，保留 ignore。问题与掩码已配对，不生成解释。单独存放，默认不进首轮训练。

单卡试验配置共 100 次更新、800 条采样，使用 5 个非推理分割来源。单来源试跑可替换为第二行命令。分片限制读取内存。每次只送一张图，限制序列长度并分块计算词表，超长时在视觉前向前报错，保留完整指令与监督标记。

```bash
python -m densesegmllm.training.train --recipe configs/train/rules_vlm.toml --max-seq-len 1024 --chunk 64 --output outputs/rules-vlm
python -m densesegmllm.training.train --manifest data/vlm/coco/index.json --mapping rules --steps 1 --accum 2 --lora-rank 8 --lr 1e-4 --lora-lr 1e-4 --chunk 64 --max-seq-len 1024 --output outputs/vlm-coco-check
```

### 映射表、推理分割和普通问答的混合 SFT

先完成上一节的标注转换，并保留 `data/pilot/dev.jsonl`。另需以下文件。

- `data/extended/llava/llava_instruct_150k.json` 及 `data/raw/train2014.zip`。每个对话只取首轮问题和回答，训练回答及结束符。
- `data/raw/stuffthingmaps_trainval2017.zip` 和 [COCO-Stuff 类别文件](https://raw.githubusercontent.com/nightrome/cocostuff/master/labels.txt)，后者放到 `data/sft/labels.txt`。
- `data/extended/panoptic/train2017_pairs.jsonl` 按图像列出 train2017 的照片位置，可复用 train2014 压缩包。每行至少包含 `{"image_id":9,"image":"data/raw/train2014.zip::train2014/COCO_train2014_000000000009.jpg"}`，也可直接指向仓库根目录下的 JPG。掩码读取 Stuff 标注。
- `data/unpacked/ReasonSeg/explanatory/train.json` 提供已有解释，按图片名和问题匹配训练集掩码。

在新目录生成分片。使用 `--sources llava reason stuff` 可选择尚未生成的部分。LLaVA 和 Stuff 训练数据排除三个 COCO 指代数据集所选划分的验证与测试图片，以及小样本开发集。Stuff 的 `dev_*` 仅存放小样本开发集里符合筛选条件的图。

~~~bash
python -m tools.data.prepare_sft --workers 6
python -m tools.data.audit_vlm data/sft
python -m tools.data.audit_vlm data/vlm --echo
python -m densesegmllm.training.train --recipe configs/train/sft_check.toml --chunk 64 --max-seq-len 1024 --output outputs/sft-check
~~~

Stuff 保留面积至少占全图 0.5% 的前九个类别，剩余有效像素归入 other，255 仍忽略。每个样本配一条数字顺序相反的指令。表格中的单个数字对应一个词表位置。模型自回归生成文本，遇到 `<SEG>` 后并行预测网格，训练时使用标准答案作为上下文。

| 来源 | 文本监督 | 单卡混训采样数 |
| --- | --- | ---: |
| 四个指代分割集 | 读取二值映射并复述，输出 `<SEG>` | 60,000 |
| Stuff echo | 复述给定的多类数字表，输出 `<SEG>` | 48,000 |
| Stuff discover | 根据图像列类，按指定升序或降序编号，输出 `<SEG>` | 24,000 |
| ReasonSeg | 复述映射表，输出 `<SEG>` | 3,600 |
| ReasonSeg explain | 复述映射表，给出原标注解释，输出 `<SEG>` | 400 |
| LLaVA | 普通回答，无分割损失 | 24,000 |

上面的检查只跑一次更新。建议先在纯分割实验中测量交换数字前后的前景 IoU 及双正确率，再考虑下方的 5,000 步实验。采样总数为 160,000，问答占 15%。小数据源可能重复采样。训练结束后需要独立检查生成映射表的正确性、分割效果及普通问答中的误触发率。

~~~bash
python scripts/train_sft.py --gpus 1 --mode train --output outputs/sft-mixed
~~~

### 单机多卡混训

在仓库根目录、已安装本项目及依赖的环境中启动。默认使用 DDP，`--strategy fsdp2` 启用 PyTorch 原生 `fully_shard`。两种模式都在每张卡保留冻结的 Qwen3.5、DINOv3 和 LM Head。FSDP2 只对融合模块、密集专家、投影和 LoRA 的参数、梯度及优化器状态分片。问答样本跳过密集专家计算，对该分支提供零梯度，以便和正在处理分割的其他进程同步。

`sft_mixed.toml` 的全局批量固定为 32。通过 `--micro-batch` 设置每张卡同时处理的图片数，程序按 `32 ÷ GPU 数 ÷ 每卡图片数` 计算梯度累积次数，要求整除。默认每卡 1 张。若设为 4，单卡、双卡、四卡、八卡分别累积 8、4、2、1 次。所有进程按全局位置取样，混合比例按整个 5,000 步计算。不要额外传 `--accum`。旧配置里的 `accum` 仍表示每进程累积次数。

多图训练适用于 DINO V1 的 `premerge` 模式。图像编码和语言模型前向按批执行。变长文本在右侧补齐，语言模型与密集专家都屏蔽补齐位置。一个微批可以同时包含不同类别数的分割任务和普通问答。密集专家仅处理有掩码的图片，每张图独立计算文本和分割损失，再对样本取平均。`--chunk` 控制每次计算全词表的位置数，可与每卡图片数分开调整。比较速度时固定全局批量和样本，排除预热步骤，再检查 `samples_per_second` 与 `peak_MiB`。恢复训练需沿用原微批大小和词表分块大小。

~~~bash
# 四卡示例。默认 check 模式使用正式配方的前 64 次采样，独立运行两步。
python scripts/train_sft.py --gpus 4 --micro-batch 4 --strategy ddp --output outputs/check-ddp4
python scripts/train_sft.py --gpus 4 --micro-batch 4 --strategy fsdp2 --output outputs/check-fsdp4
# 正式运行和断点续训示例，选用同样的策略、GPU 数和训练配置。
python scripts/train_sft.py --gpus 4 --micro-batch 4 --strategy ddp --mode train --output outputs/sft4
python scripts/train_sft.py --gpus 4 --micro-batch 4 --strategy ddp --mode train --output outputs/sft4 --resume outputs/sft4/step-001200
~~~

加 `--dry-run` 只打印预算和启动命令。实际启动时检查 GPU 数量、模型配置、分片及每个来源首条样本，并检查 Stuff 额外图片路径。迁移到新实例时注意恢复 `weights`、`data` 下的外部链接及其目标文件。启动脚本默认每 100 步及末步保存，最多保留 3 份完整检查点。DINO-B 当前配置每份约 412 MiB。FSDP2 保存时将训练权重和优化器状态汇总至主进程的 CPU 内存，导出的 `model.safetensors` 可用于现有评测。两步检查使用短学习率计划，正式训练请换新目录。

### 训练期间的换码验证

第一条命令从 RefCOCO UNC 和 ReasonSeg 的 val 划分各取 16 张不同图片，生成 0/1 和 1/0 两种映射的配对清单。已生成时跳过此命令。以下单卡命令使用混训配置的 5,000 步计划，每次更新处理 32 条样本。

~~~bash
python -m tools.data.prepare_validation
python scripts/train_sft.py --mode train --gpus 1 --micro-batch 4 --chunk 256 --save-every 100 --save-total-limit 3 --val-manifest data/val_swap/refcoco.jsonl data/val_swap/reasonseg.jsonl --output outputs/sft-l40-v1
~~~

指定验证清单后，第 1 步、每个保存间隔及末步让模型自由生成回答和掩码，结果写入 `validation.jsonl`。每个数据集取两种映射中较低的前景网格 IoU，再对数据集求平均来选最佳检查点。另记录两次均正确的前景像素比例、触发率及表格匹配率。这组小样本用于观察训练趋势，正式评测仍需完整验证集。

`checkpoints.json` 记录 `best.folder`、`latest` 和保留步数。先写完新检查点再清理超额的旧检查点，最佳检查点占一个名额。保留 3 份时要预留第 4 份的临时空间。传 `--save-total-limit 0` 关闭数量限制。中断后沿用启动参数并加 `--resume outputs/sft-l40-v1/step-XXXXXX`，将目录名换成 `latest` 的实际值。

### 分辨率适配：从 512 到 768

当前图像按长边等比例缩放后居中补边，不拉伸；限制小目标的是固定的 512 输入和 32×32 网格，而不是长宽比。Qwen3.5-2B 的视觉位置表为 48×48＝2304 个 patch，768×768 正好用满且无需插值；DINOv3 使用 RoPE，可处理该分辨率。此时密集网格为 48×48（2304 个位置），语言分支有 576 个视觉 Token。相对 512，长边线性分辨率提高 1.5 倍；ReasonSeg 原图长边中位数约 2,600，小目标在网格上的占用约提高到 2.25 倍。

DINO V1 的融合、专家、投影和 LoRA 权重形状不依赖网格大小（二维位置编码在运行时按网格生成），因此可从已完成的 512 阶段转移到 768 再以较低学习率适配。`--resize-init` 显式允许这种尺寸变化：

~~~bash
python scripts/train_sft.py --mode train --gpus 1 --micro-batch 4 --chunk 256 \
  --recipe configs/train/sft_mixed_768.toml --size 768 --max-seq-len 1152 \
  --init-from outputs/sft-l40-v1/step-005000 --resize-init \
  --save-every 100 --save-total-limit 3 \
  --val-manifest data/val_swap/refcoco.jsonl data/val_swap/reasonseg.jsonl \
  --output outputs/sft-l40-v2-768
~~~

`--max-seq-len` 必须覆盖“图像 Token＋提示＋回答”。768 下训练集最长样本约 1,042 个 Token（来自 LLaVA 问答），所以这里用 1,152；512 阶段的 1,024 会拒绝该样本。`sft_mixed_768.toml` 保持相同混合比例，计数取原配方的 30%，对应 1,500 次更新、学习率 5e-5。

换码验证的网格 IoU 在 48×48 上计算，不能和 512 阶段的 32×32 分数直接比较；跨分辨率比较请用 `tools/diagnostics/benchmark.py` 的原始图像分辨率 cIoU/gIoU，该脚本从检查点 `run.json` 读取 `size`。正式评测前固定一份检查点副本，避免被轮换。若 768 的原始分辨率指标明显改善，下一步才值得插值 Qwen 视觉位置表做 1,024 输入（最长训练样本约 1,280 Token，需要 `--max-seq-len` 至少 1,536），或引入 STAMPlus 式高分辨率掩码分支；这两项会显著增加显存和计算。

### 自定义联合训练清单

准备四个 JSONL 清单，图像和掩码路径相对于各自清单。以下是每个文件的一行示例。正式训练前按图像和场景排除验证、测试样本。

- `data/manifests/ref_train.jsonl` 和 `reason_train.jsonl` 使用下方分割格式。
- `data/manifests/stuff_train.jsonl` 形如 `{"image":"s.jpg","mask":"s.png","query":"Segment by code.","classes":["other","car","road"]}`。将掩码转换成对应的 0～9 连续索引。自主列类使用图中实际出现的前景类及固定顺序，类表只进回答。分组时应区分其他类与忽略区。
- `data/manifests/qa_train.jsonl` 形如 `{"image":"v.jpg","query":"What color is the car?","answer":"Red."}`。当前每行处理一轮，训练普通回答和结束符。

单卡默认每次更新累积 32 个样本。多卡时把 `--accum` 改为 32 除以进程数。每阶段用新目录，跨阶段用 `--init-from` 转移模型参数，同阶段中断用 `--resume` 恢复优化器和进度。另两个版本使用各自的输出和初始化目录。

```bash
python -m densesegmllm.training.train --variant DINO-B --recipe configs/train/dino_u1.toml --output outputs/b-u1 --gradient-checkpointing
python -m densesegmllm.training.train --variant DINO-B --recipe configs/train/dino_u2.toml --init-from outputs/b-u1/step-001000 --output outputs/b-u2 --gradient-checkpointing
python -m densesegmllm.training.train --variant DINO-B --recipe configs/train/dino_u3.toml --init-from outputs/b-u2/step-005000 --output outputs/b-u3 --gradient-checkpointing
```

`--recipe` 的各来源独立设定采样数和编号方式，`--mapping` 仅用于单清单训练。旧版对照使用 `--injection early` 在语言层 1、2、3 输出的图像位置注入残差。`--injection input` 改为输入端注入，`--injection full` 改为第 4、8、12 层。旧版 DINO-S 断点续训需显式指定 `--variant DINO-S --injection early`，新架构请重新训练。

训练中分割回答以原词表编码的 `<SEG>` 结尾。U1 由程序提供标记，U2、U3 对回答和标记进行文本监督。

### 二值数字交换诊断

第一条命令提供正确触发标记，第二条命令让模型自由生成并报告触发率。未触发的样本按预测失败计入。只有指定的两位数字参与计分，预测时所有词表位置都能获胜。

```bash
python -m densesegmllm.evaluation.swap outputs/b-u3/step-000500 --manifest data/manifests/ref_dev.jsonl --digits 7 3
python -m densesegmllm.evaluation.swap outputs/b-u3/step-000500 --manifest data/manifests/ref_dev.jsonl --digits 7 3 --generate
```

### 完整的二值指代与推理分割评测

使用 DINO-B premerge 检查点，安装 `.[vlm]` 依赖，保留原始 train2014.zip 和解压后的标注。长时间评测前请固定一份检查点的 `run.json` 和 `model.safetensors`，避免被训练轮换掉。

~~~bash
python -m tools.diagnostics.benchmark outputs/bench-sft1500/step-001500 --output outputs/bench-sft1500/greedy --batch 12 --chunk 512
~~~

- ReasonSeg 用 val、test 每图第一条问题。RefCOCO 和 RefCOCO+ 用 UNC 的 val、testA、testB，RefCOCOg 用 UMD 的 val、test。逐条评测全部表达，共 58,436 条。可用 `--datasets reasonseg` 单独运行。
- 输入指定 background=0、target=1 并要求复述。用固定的表格和标记作为草稿，对因果模型逐位置核验完整词表的贪心结果。只要一个 token 不匹配，就丢弃对应草稿预测，从原提示重新生成，最多 32 个 token。真值掩码不参与推理。批量 BF16 和逐条缓存解码可能有数值差异。
- 在完整词表取最大值，只有目标数字算前景。使用最近邻恢复网格、移除居中补边后还原到原图尺寸，忽略标签 255。未触发视为空掩码，样本 IoU 计零。无外部掩码精修。
- 每个划分的 JSONL 记录每条表达的交并像素数、触发和草稿匹配情况。JSON 汇总 cIoU（总交集除以总并集）和 gIoU（逐条 IoU 的算术平均），单位为百分比。在相同数据、相同输出目录下重跑原命令即可续评。使用 `--limit` 调试时请另设目录。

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

`both_correct` 是两条指令都正确的有效像素比例，按网格预测与块内像素占比计分。`both_correct_fg` 和 `both_correct_bg` 分别以目标像素和背景像素为分母，用于排查只学会背景换码的情况。这些诊断与正式评测的目标选择双正确率、原图 IoU 不同。

## 加速与恢复

- 对已切成单个图像块的 Qwen 输入，`--linear-patches` 将原有冻结的三维卷积核展开为矩阵，一次乘法完成每块的投影。适用于原生 Conv3d 明显耗时的环境。BF16 下舍入误差可能影响预测，进行消融时各组应保持一致。默认沿用原生卷积，恢复训练时保持原选项。
- 单卡默认 BF16、PyTorch SDPA、CUDA 融合 AdamW。有效批量为进程数 × 每卡微批 × 累积次数。未指定配方时真实训练默认累积 32 次，使用 5% 预热和余弦退火。
- 兼容环境中安装 FlashAttention-2 后通过 `--attention flash_attention_2` 指定 Qwen 后端。Qwen3.5 线性注意力的可选快速实现还依赖 `flash-linear-attention` 和 `causal-conv1d`。以实际启动日志和测速为准。
- `--gradient-checkpointing` 对语言层重计算。全词表损失另按 `--chunk 64` 个空间位置分块重计算。显存紧张时可降至 16，词表大小不变。
- 在 CUDA 设备上运行 `python tools/diagnostics/bench_vocab.py --chunks 64 16` 可单测 1,024 个位置、2,048 维、248,320 个词表位置的随机输出层。显存统计扣除了已分配的输入和权重，结果仅覆盖输出层及损失的前向与反向。
- `train.jsonl` 记录损失、合法符号率、网格准确率、梯度范数、耗时和峰值显存。每 `--save-every` 步及末步保存可训练层、优化器和随机状态。保持模型权重、清单、训练参数和进程数不变，原命令加 `--resume outputs/<运行名>/step-000500` 恢复中断的训练。
- B0 至 B4 只支持分割训练。DINO V1 支持单轮 QA、LoRA、分割触发和密集输出。premerge 模型支持上文的 ReasonSeg 和三个指代分割数据集的全量评测。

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
