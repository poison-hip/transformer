# Transformer

这是一个基于 PyTorch 的简化版 Transformer 练习项目，当前代码已经包含模型定义、JSON 数据加载、批处理拼接和基础训练脚本。

## Project Structure

- `transformer.py`
  Transformer 模型实现，包含词嵌入、位置编码、缩放点积注意力、多头注意力、前馈网络、编码器层、解码器层和完整的 `Transformer` 类。
- `Dataloder.py`
  数据集和批处理逻辑，包含 `TranslationDataset` 和 `collate_fn`。
- `utils.py`
  数据文件检查和 JSON 数据加载工具函数。
- `train.py`
  训练入口脚本，负责解析命令行参数、构建数据集和 `DataLoader`、初始化模型、执行训练并保存权重。
- `sample_data.json`
  根目录下的示例 token-id 数据，可直接用于跑通训练流程。

## Model Overview

`transformer.py` 中的主要模块如下：

- `Embeddings`
  将 token id 映射到 `d_model` 维向量，并乘以 `sqrt(d_model)` 做缩放。
- `PositionalEmbedding`
  使用正弦和余弦位置编码，为输入序列加入位置信息。
- `attention`
  实现缩放点积注意力，支持可选 `mask` 和 `dropout`。
- `MutiHeadAttention`
  将输入拆分为多个注意力头，分别计算注意力后再拼接输出。
- `FeedForward`
  两层前馈网络，中间使用 `ReLU` 和 `Dropout`。
- `AddNorm`
  实现残差连接加 LayerNorm。
- `EncoderLayer`
  一层编码器，包含自注意力和前馈网络。
- `DecoderLayer`
  一层解码器，包含 masked self-attention、cross-attention 和前馈网络。
- `Transformer`
  组合完整编码器和解码器，输入源序列和目标序列，输出 target vocab 上的 logits。

## Data Pipeline

`Dataloder.py` 中的数据流程分成两部分：

- `TranslationDataset`
  从 JSON 文件读取样本。每条样本需要是以下格式：

```json
[
  {"src": [2, 15, 33, 3], "tgt": [1, 8, 9, 3]},
  {"src": [2, 10, 3], "tgt": [1, 4, 5, 6, 3]}
]
```

- `collate_fn`
  在 `DataLoader` 中负责：
  - 收集一个 batch 的 `src` 和 `tgt`
  - 使用 `pad_sequence` 对变长序列补齐
  - 生成 `tgt_input` 和 `tgt_output`
  - 生成 `src_mask`
  - 生成带因果约束的 `tgt_mask`

返回的 batch 字典结构如下：

```python
{
    "src": src,
    "tgt_input": tgt_input,
    "tgt_output": tgt_output,
    "src_mask": src_mask,
    "tgt_mask": tgt_mask,
}
```

## Utilities

`utils.py` 中包含两个工具函数：

- `check_json_path`
  检查输入路径是否存在、是否是文件、是否为 `.json` 文件。
- `load_json_data`
  读取 JSON 数据，并验证最外层是否为 `list`，每条样本是否为包含 `src` 和 `tgt` 的字典。

## Training

可以直接使用根目录下的 `sample_data.json` 测试训练流程：

```bash
python3 train.py \
  --data_path sample_data.json \
  --src_vocab_size 40 \
  --tgt_vocab_size 30
```

当前 `train.py` 支持的主要参数：

- `--data_path`
  训练数据 JSON 路径。
- `--batch_size`
  批大小。
- `--epochs`
  训练轮数。
- `--lr`
  学习率。
- `--optim`
  优化器，可选 `SGD` 或 `Adam`。
- `--src_vocab_size`
  源词表大小。
- `--tgt_vocab_size`
  目标词表大小。
- `--save_dir`
  模型保存目录。

训练结束后，模型参数会默认保存到：

```text
checkpoint/last.pt
```

## Minimal Usage

```python
from torch.utils.data import DataLoader

from Dataloder import TranslationDataset, collate_fn
from transformer import Transformer

dataset = TranslationDataset("data.json")
loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)

model = Transformer(vocab=1000, tag_vocab=1000)

for batch in loader:
    logits = model(
        batch["src"],
        batch["tgt_input"],
        batch["src_mask"],
        batch["tgt_mask"],
    )
    print(logits.shape)
    break
```

## Current Status

当前仓库已经具备：

- 基础 Transformer 模型实现
- JSON 数据读取
- 变长序列 batch padding
- encoder 和 decoder 所需 mask 构造
- 基础训练脚本
- 示例训练数据

还可以继续补充：

- 损失函数与优化器配置
- 词表和 tokenizer
- 验证与推理脚本
- 单元测试
