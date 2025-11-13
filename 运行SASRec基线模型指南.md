# 运行SASRec基线模型指南

本文档介绍如何运行不带PCRec的基线模型（SASRec）进行序列推荐训练。

## 📋 环境要求

- **操作系统**: Ubuntu 22.04（推荐）或其他Linux发行版
- **Python**: 3.10 或 3.11
- **CUDA**: 12.4+（如果使用GPU）
- **GPU**: 建议24GB+ 显存（对于大数据集）
- **磁盘空间**: 至少10GB用于数据和模型

## 🚀 快速开始

### 第1步：克隆仓库

```bash
cd /home/user
git clone https://github.com/meta-recsys/generative-recommenders.git
cd generative-recommenders
```

### 第2步：安装依赖

**方法1 - 使用requirements.txt（推荐）**:
```bash
pip3 install -r requirements.txt
```

**方法2 - 手动安装**:
```bash
# 先根据CUDA版本安装PyTorch
# 访问 https://pytorch.org/get-started/locally/ 获取对应命令

# 安装其他依赖
pip3 install gin-config pandas fbgemm_gpu torchrec tensorboard
```

**验证安装**:
```bash
python3 -c "import torch; import gin; import fbgemm_gpu; import torchrec; print('✅ 所有依赖安装成功!')"
```

### 第3步：准备数据集

**自动下载并预处理MovieLens数据集**:
```bash
mkdir -p tmp/
python3 preprocess_public_data.py
```

此脚本会自动下载和预处理以下数据集：
- **MovieLens-1M**: 约6K用户，4K电影（~6MB，适合快速测试）
- **MovieLens-20M**: 约138K用户，27K电影（~190MB）
- **Amazon Books**: 大规模数据集

预处理后的数据会保存在 `tmp/` 目录下。

### 第4步：运行SASRec训练

**创建日志目录**:
```bash
mkdir -p logs/ml-1m-l200/
```

**开始训练（单GPU）**:
```bash
CUDA_VISIBLE_DEVICES=0 python3 main.py \
  --gin_config_file=configs/ml-1m/sasrec-sampled-softmax-n128-final.gin \
  --master_port=12345 \
  2>&1 | tee logs/ml-1m-l200/sasrec.log
```

**多GPU训练**:
```bash
# 使用4块GPU
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 main.py \
  --gin_config_file=configs/ml-1m/sasrec-sampled-softmax-n128-final.gin \
  --master_port=12345 \
  2>&1 | tee logs/ml-1m-l200/sasrec-4gpu.log
```

**CPU训练（仅用于测试）**:
```bash
# 移除CUDA_VISIBLE_DEVICES环境变量
python3 main.py \
  --gin_config_file=configs/ml-1m/sasrec-sampled-softmax-n128-final.gin \
  --master_port=12345
```

### 第5步：监控训练进度

**启动TensorBoard**（在新终端中）:
```bash
tensorboard --logdir ~/generative-recommenders/exps/ml-1m-l200/ \
  --port 6006 --bind_all
```

然后在浏览器中访问: `http://localhost:6006`

## 📊 可用的配置文件

### MovieLens-1M（小型，快速测试）
```bash
# SASRec基线
configs/ml-1m/sasrec-sampled-softmax-n128-final.gin

# HSTU模型
configs/ml-1m/hstu-sampled-softmax-n128-final.gin
configs/ml-1m/hstu-sampled-softmax-n128-large-final.gin
```

### MovieLens-20M（中型）
```bash
# SASRec基线
configs/ml-20m/sasrec-sampled-softmax-n128-final.gin

# HSTU模型
configs/ml-20m/hstu-sampled-softmax-n128-final.gin
configs/ml-20m/hstu-sampled-softmax-n128-large-final.gin
```

### MovieLens-3B（大型合成数据集）
```bash
configs/ml-3b/sasrec-sampled-softmax-n96-seqlen500-final.gin
configs/ml-3b/hstu-sampled-softmax-n96-seqlen500-final.gin
```

### Amazon Books
```bash
configs/amzn-books/hstu-sampled-softmax-n512-final.gin
```

## ⚙️ SASRec配置参数说明

以下是 `configs/ml-1m/sasrec-sampled-softmax-n128-final.gin` 的关键参数：

```python
train_fn.dataset_name = "ml-1m"              # 数据集名称
train_fn.max_sequence_length = 200            # 最大序列长度
train_fn.local_batch_size = 128               # 批大小
train_fn.main_module = "SASRec"               # 模型类型
train_fn.item_embedding_dim = 50              # 嵌入维度
train_fn.num_epochs = 101                     # 训练轮数

sasrec_encoder.num_blocks = 2                 # Transformer块数
sasrec_encoder.num_heads = 1                  # 注意力头数
sasrec_encoder.ffn_hidden_dim = 50            # 前馈网络隐藏维度
sasrec_encoder.ffn_activation_fn = "relu"     # 激活函数

train_fn.learning_rate = 1e-3                 # 学习率
train_fn.loss_module = "SampledSoftmaxLoss"   # 损失函数
train_fn.num_negatives = 128                  # 负样本数量
```

## 🔧 自定义配置

如需自定义配置，可以复制现有配置文件并修改：

```bash
# 复制配置文件
cp configs/ml-1m/sasrec-sampled-softmax-n128-final.gin \
   configs/ml-1m/my-custom-config.gin

# 编辑配置文件
vim configs/ml-1m/my-custom-config.gin

# 使用自定义配置运行
CUDA_VISIBLE_DEVICES=0 python3 main.py \
  --gin_config_file=configs/ml-1m/my-custom-config.gin \
  --master_port=12345
```

**常见修改项**:
- `train_fn.local_batch_size`: 如果显存不足，减小此值
- `train_fn.num_epochs`: 增加训练轮数
- `sasrec_encoder.num_blocks`: 增加模型深度（2 → 4）
- `train_fn.item_embedding_dim`: 增加嵌入维度（50 → 100）
- `train_fn.learning_rate`: 调整学习率

## 📈 预期输出

训练过程中会看到以下输出：

```
Epoch 1/101
Train Loss: 5.234
Eval Metrics:
  - NDCG@10: 0.123
  - HR@10: 0.234
  - MRR: 0.089
Saving checkpoint to exps/ml-1m-l200/...

Epoch 2/101
Train Loss: 4.567
...
```

**评估指标说明**:
- **NDCG@10**: 归一化折损累计增益（越高越好，0-1之间）
- **HR@10**: 命中率@10（越高越好，0-1之间）
- **MRR**: 平均倒数排名（越高越好，0-1之间）

## 💾 输出文件位置

```
generative-recommenders/
├── exps/ml-1m-l200/           # 模型检查点和事件日志
│   ├── checkpoint_epoch_*.pt   # 模型权重
│   └── events.out.tfevents.*   # TensorBoard日志
└── logs/ml-1m-l200/           # 训练日志
    └── sasrec.log              # 完整训练日志
```

## 🐛 常见问题

### 1. CUDA Out of Memory
**问题**: `RuntimeError: CUDA out of memory`

**解决方案**:
```bash
# 减小批大小
train_fn.local_batch_size = 64  # 从128降到64

# 或减少序列长度
train_fn.max_sequence_length = 100  # 从200降到100
```

### 2. 找不到模块
**问题**: `ModuleNotFoundError: No module named 'gin'`

**解决方案**:
```bash
pip3 install gin-config
```

### 3. 数据集下载失败
**问题**: 网络问题导致下载失败

**解决方案**:
```bash
# 手动下载MovieLens-1M
wget https://files.grouplens.org/datasets/movielens/ml-1m.zip
mkdir -p tmp/ml-1m
unzip ml-1m.zip -d tmp/
mv tmp/ml-1m/* tmp/ml-1m/
```

### 4. fbgemm_gpu安装失败
**问题**: `ERROR: Could not build wheels for fbgemm_gpu`

**解决方案**:
```bash
# 确保安装了正确的PyTorch版本
pip3 install torch --index-url https://download.pytorch.org/whl/cu124

# 然后安装fbgemm_gpu
pip3 install fbgemm_gpu
```

### 5. 多GPU训练报错
**问题**: `RuntimeError: NCCL error`

**解决方案**:
```bash
# 检查GPU是否可用
nvidia-smi

# 使用单GPU测试
CUDA_VISIBLE_DEVICES=0 python3 main.py ...
```

## 🎯 运行其他基线模型

### 运行HSTU模型
```bash
CUDA_VISIBLE_DEVICES=0 python3 main.py \
  --gin_config_file=configs/ml-1m/hstu-sampled-softmax-n128-final.gin \
  --master_port=12345
```

### 运行大型HSTU模型
```bash
CUDA_VISIBLE_DEVICES=0 python3 main.py \
  --gin_config_file=configs/ml-1m/hstu-sampled-softmax-n128-large-final.gin \
  --master_port=12345
```

## 📚 更多资源

- **官方仓库**: https://github.com/meta-recsys/generative-recommenders
- **HSTU论文**: https://arxiv.org/abs/2402.17152
- **SASRec论文**: https://arxiv.org/abs/1808.09781
- **代码位置**:
  - SASRec实现: `generative_recommenders/modeling/sequential/sasrec.py`
  - HSTU实现: `generative_recommenders/modeling/sequential/hstu.py`
  - 训练脚本: `generative_recommenders/trainer/train.py`

## 🔄 下一步：集成PCRec

如果要运行PCRec模型（带KL散度优化），请参考PCRec仓库的说明：

1. 将PCRec的 `train.py` 替换到框架中
2. 复制PCRec模块到框架
3. 创建PCRec配置文件
4. 运行训练

详细步骤请查看 `PCRec/README.md`。

---

**最后更新**: 2025-11-13
**作者**: PCRec项目文档
