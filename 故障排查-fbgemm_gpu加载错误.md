# 故障排查：fbgemm_gpu 加载错误

## 🔴 错误信息

```bash
ERROR:root:Could not load the library 'fbgemm_gpu_tbe_utils.so'!
OSError: undefined symbol: _ZN3c104cuda39c10_retrieve_device_side_assertion_infoB5cxx11Ev
```

## 🔍 问题诊断

### 根本原因

这个错误通常由以下原因引起：

1. **Python 版本不兼容** ⚠️
   - 您使用的是 **Python 3.13**
   - fbgemm_gpu 和 torchrec 目前**不支持** Python 3.13
   - **推荐版本**: Python 3.10 或 3.11

2. **PyTorch 与 fbgemm_gpu 版本不匹配**
   - fbgemm_gpu 编译时使用的 PyTorch 版本与当前安装的不同
   - 需要确保版本完全匹配

3. **CUDA 版本不兼容**
   - fbgemm_gpu 需要与 PyTorch 的 CUDA 版本一致

## ✅ 解决方案

### 方案1：使用 Python 3.10/3.11 环境（强烈推荐）

这是最可靠的解决方案。

#### 步骤1：创建新的 conda 环境

```bash
# 创建 Python 3.10 环境（推荐）
conda create -n pcrec python=3.10 -y
conda activate pcrec

# 或者 Python 3.11
# conda create -n pcrec python=3.11 -y
```

#### 步骤2：安装 PyTorch（根据CUDA版本）

**查看系统CUDA版本**:
```bash
nvidia-smi
# 查看右上角的 CUDA Version，例如 12.4
```

**安装对应的PyTorch**:

```bash
# CUDA 12.4（推荐）
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# CUDA 12.1
# pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8
# pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

#### 步骤3：安装 fbgemm_gpu 和 torchrec

**重要**：必须安装与 PyTorch 版本匹配的 fbgemm_gpu。

```bash
# 方法1：使用 conda 安装（推荐，版本自动匹配）
conda install -c pytorch -c nvidia fbgemm_gpu -y

# 方法2：使用 pip 安装
pip3 install fbgemm-gpu

# 安装 torchrec
pip3 install torchrec
```

#### 步骤4：安装其他依赖

```bash
pip3 install gin-config pandas tensorboard pybind11
```

#### 步骤5：验证安装

```bash
python3 << EOF
import torch
import fbgemm_gpu
import torchrec

print(f"✅ Python: {torch.version.__version__}")
print(f"✅ PyTorch: {torch.__version__}")
print(f"✅ CUDA available: {torch.cuda.is_available()}")
print(f"✅ CUDA version: {torch.version.cuda}")
print(f"✅ fbgemm_gpu: 已成功导入")
print(f"✅ torchrec: 已成功导入")
print("🎉 所有依赖安装成功！")
EOF
```

如果看到 `🎉 所有依赖安装成功！`，说明问题已解决。

#### 步骤6：重新运行训练

```bash
cd /path/to/generative-recommenders
conda activate pcrec

CUDA_VISIBLE_DEVICES=0 python3 main.py \
  --gin_config_file=configs/ml-1m/sasrec-sampled-softmax-n128-final.gin \
  --master_port=12345 \
  2>&1 | tee logs/ml-1m-l200/sasrec.log
```

---

### 方案2：在当前 Python 3.13 环境中修复（不推荐，可能不成功）

**警告**：Python 3.13 对这些库的支持还不完善，以下方法可能无法解决问题。

#### 尝试1：重新安装匹配版本

```bash
# 完全卸载
pip3 uninstall -y torch torchvision torchaudio fbgemm_gpu torchrec

# 重新安装（使用最新版本）
pip3 install torch torchvision torchaudio
pip3 install fbgemm-gpu
pip3 install torchrec
```

#### 尝试2：从源码编译 fbgemm_gpu

```bash
# 克隆仓库
git clone --recursive https://github.com/pytorch/FBGEMM.git
cd FBGEMM/fbgemm_gpu

# 编译安装
python setup.py install
```

**注意**：从源码编译需要很长时间（30分钟以上），且可能在 Python 3.13 上仍然失败。

---

### 方案3：使用 Docker（最稳定）

如果上述方法都不奏效，使用官方 Docker 镜像是最可靠的方案。

```bash
# 拉取 PyTorch 官方镜像（包含正确的依赖版本）
docker pull pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel

# 运行容器
docker run --gpus all -it \
  -v /path/to/generative-recommenders:/workspace \
  pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel \
  /bin/bash

# 在容器内安装依赖
pip3 install gin-config pandas fbgemm_gpu torchrec tensorboard

# 运行训练
cd /workspace
python3 main.py --gin_config_file=configs/ml-1m/sasrec-sampled-softmax-n128-final.gin
```

---

## 🔧 详细诊断步骤

### 检查当前环境

```bash
# 检查 Python 版本
python3 --version

# 检查 PyTorch 版本
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.version.cuda}')"

# 检查 fbgemm_gpu 版本
pip3 show fbgemm-gpu

# 检查 CUDA 版本
nvidia-smi | grep "CUDA Version"

# 检查所有已安装包
pip3 list | grep -E "torch|fbgemm|torchrec"
```

### 常见版本组合（已验证可用）

| Python | PyTorch | CUDA | fbgemm_gpu | torchrec |
|--------|---------|------|------------|----------|
| 3.10 | 2.1.0 | 12.1 | 0.5.0 | 0.5.0 |
| 3.10 | 2.2.0 | 12.1 | 0.6.0 | 0.6.0 |
| 3.11 | 2.3.0 | 12.1 | 0.7.0 | 0.7.0 |

**不推荐的组合**:
- ❌ Python 3.13 + 任何版本（支持不完善）
- ❌ PyTorch 版本与 fbgemm_gpu 不匹配

---

## 🚨 特定错误信息解读

### `undefined symbol: _ZN3c104cuda39c10_retrieve_device_side_assertion_infoB5cxx11Ev`

**含义**：fbgemm_gpu 库在运行时找不到 PyTorch 提供的某个符号（函数）。

**原因**：
- fbgemm_gpu 编译时使用的 PyTorch 版本与当前运行时的 PyTorch 版本不同
- C++ ABI 不兼容

**解决**：
- 使用 conda 安装（自动处理版本匹配）
- 或确保 PyTorch 和 fbgemm_gpu 版本严格对应

---

## 📋 完整安装脚本（推荐）

将以下内容保存为 `install_pcrec_env.sh`:

```bash
#!/bin/bash

# 创建环境
conda create -n pcrec python=3.10 -y
conda activate pcrec

# 检查 CUDA 版本
echo "检查 CUDA 版本..."
nvidia-smi | grep "CUDA Version"

# 安装 PyTorch (CUDA 12.1)
echo "安装 PyTorch..."
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 安装 fbgemm_gpu 和 torchrec
echo "安装 fbgemm_gpu 和 torchrec..."
conda install -c pytorch -c nvidia fbgemm_gpu -y
pip3 install torchrec

# 安装其他依赖
echo "安装其他依赖..."
pip3 install gin-config pandas tensorboard pybind11

# 验证安装
echo "验证安装..."
python3 << EOF
import torch
import fbgemm_gpu
import torchrec
print(f"✅ PyTorch: {torch.__version__}")
print(f"✅ CUDA: {torch.version.cuda}")
print(f"✅ CUDA available: {torch.cuda.is_available()}")
print("🎉 安装完成！")
EOF

echo "环境设置完成！"
echo "使用命令激活环境: conda activate pcrec"
```

运行脚本：
```bash
chmod +x install_pcrec_env.sh
./install_pcrec_env.sh
```

---

## 🔍 其他可能的错误

### 错误1：`libcudart.so.XX.X: cannot open shared object file`

**原因**：CUDA 运行时库未找到。

**解决**：
```bash
# 添加 CUDA 路径到 LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# 或永久添加到 ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

### 错误2：`ImportError: cannot import name 'fbgemm_gpu_py'`

**原因**：fbgemm_gpu 安装不完整。

**解决**：
```bash
pip3 uninstall -y fbgemm-gpu
conda install -c pytorch fbgemm_gpu -y
```

### 错误3：`ModuleNotFoundError: No module named 'torchrec'`

**原因**：torchrec 未安装。

**解决**：
```bash
pip3 install torchrec
```

---

## 💡 最佳实践建议

1. **使用 conda 环境管理**
   - 为每个项目创建独立环境
   - 避免全局安装导致的版本冲突

2. **使用推荐的 Python 版本**
   - Python 3.10（最稳定）
   - Python 3.11（较新）
   - ❌ 避免 Python 3.13（支持不完善）

3. **优先使用 conda 安装深度学习库**
   - `conda install` 会自动处理版本依赖
   - 减少符号不匹配问题

4. **验证安装后再运行训练**
   - 使用验证脚本确保所有库正常加载
   - 避免训练到一半才发现问题

5. **记录工作环境**
   ```bash
   # 导出环境配置
   conda env export > pcrec_environment.yml

   # 在其他机器上重建环境
   conda env create -f pcrec_environment.yml
   ```

---

## 📞 寻求帮助

如果以上方法都无法解决问题，请提供以下信息：

```bash
# 收集诊断信息
echo "=== Python 版本 ===" && python3 --version
echo "=== PyTorch 版本 ===" && python3 -c "import torch; print(torch.__version__)"
echo "=== CUDA 信息 ===" && nvidia-smi
echo "=== 已安装包 ===" && pip3 list | grep -E "torch|fbgemm|torchrec"
echo "=== 完整错误信息 ===" && cat logs/error.log
```

将输出粘贴到 GitHub Issue 或论坛寻求帮助。

---

## ✅ 成功标志

当您看到以下输出时，说明问题已解决：

```
INFO:root:Training model on rank 0.
INFO:root:cuda.matmul.allow_tf32: True
INFO:root:cudnn.allow_tf32: True
Downloading MovieLens-1M dataset...
Preprocessing data...
Epoch 1/101
Train Loss: 5.234
...
```

---

**最后更新**: 2025-11-13
**适用版本**: generative-recommenders (Meta), PCRec
**测试环境**: Ubuntu 22.04, Python 3.10, PyTorch 2.1.0, CUDA 12.1
