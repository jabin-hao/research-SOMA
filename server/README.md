# SOMA 本地服务器单卡隔离复现指南

本文档汇总了在共享 Linux 服务器（仅限使用 `/media/ubuntu/data4t/syx` 目录、仅使用物理显卡 1）上零源码修改复现 **SOMA**（*Feature Gradient Enhanced Affine-Flow Matching for SAR-Optical Registration*, `arXiv:2511.13168`）的完整流程。

---

## 1. 环境与隔离约束

- **目录完全隔离**：Conda 环境、pip 依赖、PyTorch 自带 CUDA/cuDNN/cuBLAS 库、DINOv2/ResNet50 权重、CUDA/Triton/Inductor 编译缓存、日志与临时文件全部限制在 `/media/ubuntu/data4t/syx` 内，不写入 `/home/ubuntu`、`/tmp`、`/home/F` 或系统目录。
- **单卡严格锁定**：通过 `CUDA_VISIBLE_DEVICES=1` 仅暴露物理 **GPU 1**（NVIDIA RTX PRO 4000 Blackwell，24 GB），PyTorch 内看到 `cuda:0` 即对应物理卡 1，不会占用卡 0。
- **Blackwell 架构适配**：RTX PRO 4000 Blackwell（`sm_120`，驱动 CUDA 12.8）使用 `cu128` 版 PyTorch 与 torchvision。
- **零源码修改**：[run_train.py](run_train.py) 与 [run_test.py](run_test.py) 在内存中兼容 PyTorch 2.6+ 的 `ReduceLROnPlateau` 参数并重定向 [models/encoder.py](../models/encoder.py) 中硬编码的 `/home/F/.../facebookresearch_dinov2_main` 路径，不修改任何原仓库代码。

---

## 2. 目录规划一览（均位于 `/media/ubuntu/data4t/syx`）

| 路径 | 用途 |
| :--- | :--- |
| `/media/ubuntu/data4t/syx/conda_envs/soma/` | 独立 Conda 环境（Python 3.11 + PyTorch `cu128` + CUDA/cuDNN 运行库 + SOMA 依赖） |
| `/media/ubuntu/data4t/syx/soma_work/research-SOMA/` | SOMA 仓库代码、训练断点与最佳权重（`checkpoints/`）、评估可视化结果（`vis/`） |
| `/media/ubuntu/data4t/syx/soma_work/torch_hub/` | ResNet50 & DINOv2 预训练权重、`cuda_cache/`、`triton_cache/`、`inductor_cache/`、`torch_extensions/` |
| `/media/ubuntu/data4t/syx/soma_work/facebookresearch_dinov2_main/` | DINOv2 本地源码仓库 |
| `/media/ubuntu/data4t/syx/soma_work/sopatch_zips/` | 手动上传的 SOPatch 压缩包存放目录（可选） |
| `/media/ubuntu/data4t/syx/soma_work/sodata/` | 解压后的 SOPatch 数据集根目录 |
| `/media/ubuntu/data4t/syx/.cache/` & `/media/ubuntu/data4t/syx/tmp/` | Conda 包缓存、pip 缓存、matplotlib/wandb/XDG 缓存及临时目录 |

---

## 3. 数据集准备（上传 SOPatch `Image` 目录）

请上传 SOPatch **`Image/`** 目录下的原生 **`512×512`** 1 对 1 精配准数据集（**不要**使用 `Patch/` 下的切块数据），支持以下两种方式任选其一：

1. **上传压缩包**：将 `SEN1-2.zip`、`OSdataset.zip`、`WHU-SEN-City.zip` 放入：
   `/media/ubuntu/data4t/syx/soma_work/sopatch_zips/`（或直接放在 `sodata/` 根目录），随后运行 `bash server/setup.sh` 会自动解压并校验。
2. **上传已解压文件夹**：直接放入 `/media/ubuntu/data4t/syx/soma_work/sodata/`，确保目录层级严格为：
   ```text
   sodata/
   ├── SEN1-2/
   │   ├── train/{sar,opt}   # 2860 对
   │   ├── val/{sar,opt}     # 408 对
   │   └── test/{sar,opt}    # 818 对
   ├── OSdataset/
   │   ├── train/{sar,opt}   # 2011 对
   │   ├── val/{sar,opt}     # 238 对
   │   └── test/{sar,opt}    # 424 对
   └── WHU-SEN-City/
       ├── train/{sar,opt}   # 963 对
       ├── val/{sar,opt}     # 135 对
       └── test/{sar,opt}    # 277 对
   ```

---

## 4. 完整执行步骤

### 步骤 1：更新仓库并检查目录

```bash
cd /media/ubuntu/data4t/syx/soma_work/research-SOMA
git pull
# 若直连 GitHub 超时，改用国内镜像拉取：
# git pull https://ghfast.top/https://github.com/jabin-hao/research-SOMA.git main
ls -la ../sodata
```

### 步骤 2：一键初始化环境、权重与数据校验

```bash
bash server/setup.sh
```

`setup.sh` 会依次自动完成：
1. 加载 [env.sh](env.sh)，将所有环境变量与缓存目录锁定在 `/media/ubuntu/data4t/syx`；
2. 在 `/media/ubuntu/data4t/syx/conda_envs/soma` 创建 Python 3.11 环境并校验 `python` 路径；
3. 安装 PyTorch + torchvision (`cu128`) 与 SOMA 依赖，并验证仅可见 1 张卡（GPU 1）及 Blackwell 计算正常；
4. 断言打印 `sys.executable`、`torch.__file__`、`TORCH_HOME`、`CUDA_CACHE_PATH`、`TORCH_EXTENSIONS_DIR`、`TORCHINDUCTOR_CACHE_DIR`、`TRITON_CACHE_DIR`、`CONDA_PKGS_DIRS`、`PIP_CACHE_DIR`、`TMPDIR` 全部位于 `/media/ubuntu/data4t/syx` 内；
5. 克隆 `facebookresearch/dinov2` 并从国内镜像下载 `dinov2_vitl14_reg4_pretrain.pth`（约 1.13 GB）到 `torch_hub/hub/checkpoints/`；
6. 若存在本地 `.zip` 且尚未解压则自动解压，最后统计并打印各数据集 `train / val / test` 图像对数。

### 步骤 3：在 `tmux` 中启动后台训练（仅显卡 1）

```bash
tmux new -s soma
cd /media/ubuntu/data4t/syx/soma_work/research-SOMA
source server/env.sh
conda activate "$CONDA_ENV_PATH"

python -u server/run_train.py 2>&1 | tee -a "$WORK/train.log"
```

> 看到进度条开始推进后，先按 **`Ctrl+B`** 松手再按 **`D`** 即可将 `tmux` 切入后台（断开 SSH 训练继续）。建议立即另开终端运行 `nvidia-smi` 确认：**GPU 0 显存保持空闲，仅 GPU 1 占用约 14–17 GB 显存**。

### 步骤 4：训练监控与断点续训

- **查看实时训练日志**：
  ```bash
  tail -f /media/ubuntu/data4t/syx/soma_work/train.log
  ```
- **查看每轮验证集 RMSE**：
  ```bash
  cat /media/ubuntu/data4t/syx/soma_work/research-SOMA/val_loss.txt
  ```
- **回到 `tmux` 会话**：
  ```bash
  tmux attach -t soma
  ```
- **断点续训**：训练每轮自动保存 `checkpoints/backup.pth` 与最优权重 `checkpoints/best_modelss_ex.pth`；若意外中断，重新执行步骤 3 同一条命令会自动从上一轮恢复。

### 步骤 5：评估与可视化测试

训练完成后，在 `SEN1-2`、`WHU-SEN-City`、`OSdataset` 三个测试集上分别统计 RMSE、CMR@1px~5px，并生成可视化样本（保存于 `vis/`）：

```bash
cd /media/ubuntu/data4t/syx/soma_work/research-SOMA
source server/env.sh
conda activate "$CONDA_ENV_PATH"

python -u server/run_test.py --per-dataset 2>&1 | tee "$WORK/test.log"
```

---

## 5. 可调参数与耗时参考

### 常用启动参数

- `server/run_train.py`：
  - `--gpu`：默认 `1`
  - `--batch-size`：默认 `2`（单卡 24 GB 稳跑；原论文双 4090 为总 `batch_size=4`，即每卡 2 张）
  - `--lr`：默认 `5e-5`
  - `--epochs`：默认 `100`
  - `--early-stop`：默认 `15`
  - `--warmup-epochs`：默认 `5`
  - `--data-root`：默认 `/media/ubuntu/data4t/syx/soma_work/sodata`
- `server/run_test.py`：
  - `--gpu`：默认 `1`
  - `--checkpoint`：默认 `checkpoints/best_modelss_ex.pth`
  - `--batch-size`：默认 `2`
  - `--seed`：默认 `2025`
  - `--per-dataset`：分别评估 `SEN1-2`、`WHU-SEN-City`、`OSdataset` 并输出汇总表

### 训练耗时估算（`SEN1-2` `2,860` 对，`batch_size=2`）

- **每轮步数**：训练 `1,430` 步 + 验证 `204` 步
- **单轮耗时**：RTX PRO 4000 Blackwell 开启 AMP + TF32 后约 **5–9 分钟 / epoch**
- **总耗时**：早停（通常 40–70 轮）约 **4–9 小时**；若跑满 100 轮约 **8–15 小时**

---

## 6. 常见问题排查

1. **数据集提示 `NOT FOUND`**：检查是否多套了一层目录（例如 `sodata/SEN1-2/SEN1-2/train/sar`），需将内层 `SEN1-2/` 上移到 `sodata/SEN1-2/`。
2. **日志出现 `xFormers is not available`**：正常提示，DINOv2 会自动使用 PyTorch 原生 SDPA，无需额外安装 `xformers`。
3. **DINOv2 权重下载失败**：可在加载 [env.sh](env.sh) 后手动下载到 `$TORCH_HOME/hub/checkpoints/dinov2_vitl14_reg4_pretrain.pth`：
   ```bash
   curl -L --fail -o "$TORCH_HOME/hub/checkpoints/dinov2_vitl14_reg4_pretrain.pth" \
       "https://hf-mirror.com/Rayonapp/dinov2/resolve/main/dinov2_vitl14_reg4_pretrain.pth"
   ```
4. **验证未写入个人目录之外**：每次运行 `bash server/setup.sh` 时都会打印全部核心路径以供核对；训练中也可运行 `ls -la ~/.nv ~/.triton 2>/dev/null` 确认未在 `/home/ubuntu` 下产生缓存。
