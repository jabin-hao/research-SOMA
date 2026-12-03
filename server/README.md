# SOMA 本地服务器双卡隔离复现指南

本文档汇总了在共享 Linux 服务器（仅限使用 `/media/ubuntu/data4t/syx` 目录、默认使用物理双卡 `0,1`）上零源码修改复现 **SOMA**（*Feature Gradient Enhanced Affine-Flow Matching for SAR-Optical Registration*, `arXiv:2511.13168`）的完整流程。

---

## 1. 环境与隔离约束

- **目录完全隔离**：Conda 环境、pip 依赖、PyTorch 自带 CUDA/cuDNN/cuBLAS 库、DINOv2/ResNet50 权重、CUDA/Triton/Inductor 编译缓存、日志与临时文件全部限制在 `/media/ubuntu/data4t/syx` 内，不写入 `/home/ubuntu`、`/tmp`、`/home/F` 或系统目录。
- **双卡论文同款配置（DDP）**：使用 [run_train_ddp.py](run_train_ddp.py) + `torchrun --master_addr=127.0.0.1 --master_port=29500 --nproc_per_node=2` 在物理双卡 `0,1`（2× RTX PRO 4000 Blackwell，24 GB × 2）上运行，每卡 `per_gpu_batch_size=2`（全局 `batch_size=4`，与原论文一致）。相比原版 `DataParallel` 跨双路 PCIe 每步重复搬运权重造成的严重瓶颈，DDP 在各卡常驻一份模型，提速 100 倍以上。若仅使用单卡，可改用 [run_train.py](run_train.py) 加 `--gpu 1 --batch-size 2`。
- **Blackwell 架构适配**：RTX PRO 4000 Blackwell（`sm_120`，驱动 CUDA 12.8）使用 `cu128` 版 PyTorch 与 torchvision。
- **零源码修改**：[run_train_ddp.py](run_train_ddp.py)、[run_train.py](run_train.py) 与 [run_test.py](run_test.py) 在内存中关闭 OpenCV 多线程防 `DataLoader` 死锁，并重定向 [models/encoder.py](../models/encoder.py) 中硬编码的 `/home/F/.../facebookresearch_dinov2_main` 路径，不修改任何原仓库代码。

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
3. 安装 PyTorch + torchvision (`cu128`) 与 SOMA 依赖，并验证可见双卡（GPU 0, 1）及 Blackwell 计算正常；
4. 断言打印 `sys.executable`、`torch.__file__`、`TORCH_HOME`、`CUDA_CACHE_PATH`、`TORCH_EXTENSIONS_DIR`、`TORCHINDUCTOR_CACHE_DIR`、`TRITON_CACHE_DIR`、`CONDA_PKGS_DIRS`、`PIP_CACHE_DIR`、`TMPDIR` 全部位于 `/media/ubuntu/data4t/syx` 内；
5. 克隆 `facebookresearch/dinov2` 并从国内镜像下载 `dinov2_vitl14_reg4_pretrain.pth`（约 1.13 GB）到 `torch_hub/hub/checkpoints/`；
6. 若存在本地 `.zip` 且尚未解压则自动解压，最后统计并打印各数据集 `train / val / test` 图像对数。

### 步骤 3：后台启动双卡 DDP 训练（`0,1`，全局 `batch_size=4`）

推荐使用 `nohup` 一键放入后台（关掉终端或断网也不会中断）：

```bash
cd /media/ubuntu/data4t/syx/soma_work/research-SOMA
source server/env.sh
conda activate "$CONDA_ENV_PATH"

nohup torchrun --master_addr=127.0.0.1 --master_port=29500 --nproc_per_node=2 server/run_train_ddp.py > "$WORK/train.log" 2>&1 &
echo "DDP 训练主进程 PID: $!"
```

> 若习惯用 `tmux`，也可以先 `tmux new -s soma` 后再运行 `torchrun --master_addr=127.0.0.1 --master_port=29500 --nproc_per_node=2 server/run_train_ddp.py 2>&1 | tee -a "$WORK/train.log"`，按 `Ctrl+B` 松手再按 `D` 切回后台。启动后运行 `nvidia-smi` 确认：**GPU 0 与 GPU 1 各起一个进程且显存占用均衡**。

### 步骤 4：训练监控与断点续训

- **查看最新实时进度**（[run_train_ddp.py](run_train_ddp.py) 按行输出步数与 `ETA`，`tail -f` 可直接实时刷新）：
  ```bash
  tail -f /media/ubuntu/data4t/syx/soma_work/train.log
  ```
- **查看每轮验证集 RMSE**：
  ```bash
  cat /media/ubuntu/data4t/syx/soma_work/research-SOMA/val_loss.txt
  ```
- **停止训练**（仅在需要手动终止时执行）：
  ```bash
  pkill -f "server/run_train_ddp.py"
  ```
- **断点续训**：训练每轮自动保存 `checkpoints/backup.pth` 与最优权重 `checkpoints/best_modelss_ex.pth`（权重格式与 [test.py](../test.py) 完全兼容）；若意外中断，重新执行步骤 3 同一条命令会自动从上一轮恢复。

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

- `server/run_train_ddp.py`（双卡推荐，`torchrun --master_addr=127.0.0.1 --master_port=29500 --nproc_per_node=2` 启动）：
  - `--per-gpu-batch-size`：默认 `2`（双卡全局 `batch_size=4`，与论文一致）
  - `--lr`：默认 `5e-5`
  - `--epochs`：默认 `100`
  - `--early-stop`：默认 `15`
  - `--warmup-epochs`：默认 `5`
  - `--num-workers`：默认 `4`
  - `--log-interval`：默认 `50`（每 50 步输出一次日志）
  - `--data-root`：默认 `/media/ubuntu/data4t/syx/soma_work/sodata`
- `server/run_train.py`（仅单卡调试或单卡训练时使用）：
  - `--gpu 1 --batch-size 2`
- `server/run_test.py`：
  - `--gpu`：默认 `0,1`（[test.py](../test.py) 内部使用 `cuda:0` 单卡评估）
  - `--checkpoint`：默认 `checkpoints/best_modelss_ex.pth`
  - `--batch-size`：默认 `2`
  - `--seed`：默认 `2025`
  - `--per-dataset`：分别评估 `SEN1-2`、`WHU-SEN-City`、`OSdataset` 并输出汇总表

### 训练耗时估算（`SEN1-2` `2,860` 对，双卡 DDP 全局 `batch_size=4`）

- **每轮步数**：每卡处理 `1,430` 对（`per_gpu_batch_size=2`），即 **每轮 `715` 步** + 验证 `102` 步
- **单轮耗时**：2× RTX PRO 4000 Blackwell 在 DDP 模式下约 **0.9–1.2 秒/步**，约 **10–15 分钟 / epoch**
- **总耗时**：早停（通常 40–70 轮）约 **7–15 小时**；若跑满 100 轮约 **17–24 小时**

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
