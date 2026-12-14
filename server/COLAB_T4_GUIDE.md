# SOMA Colab 免费 `T4 (16 GB)` 实战手册

> 面向 Google Colab 免费版 `T4 GPU (16 GB 显存)` + `~12.7 GB 系统内存`：零修改原版源码，直接复跑 **Phase 0 边界诊断 + 棋盘格出图** 与 **Phase 1 单卡 `fp16 + --safe-loss` 续训闭环**。

---

## 0. 准备工作（Google Drive 建议目录）

在你的 Google Drive 中建一个目录 `/MyDrive/paper/SOMA_workspace/colab_t4/`，放入：
- 压缩包：`SEN1-2.zip`（必需），可选 `WHU-SEN-City.zip`、`OSdataset.zip`
- Stage 1 权重：`best_epoch38_rmse0.9030.pth`（即 [checkpoints/best_modelss_ex.pth](file:///D:/code/paper/research-SOMA/checkpoints/best_modelss_ex.pth)）

---

## Cell 1：挂载 Drive、拉取仓库、解压数据到本地 `/content/`（防断连 + 防爆 12.7 GB 内存）

> **每次 Colab 重连后先跑一次 Cell 1**（数据解压到 Colab 本地 SSD `/content/sodata/`，速度比直读 Drive 快 10 倍；权重与日志写回 Drive）。

```python
from google.colab import drive
import os, subprocess

drive.mount('/content/drive')

# 1. 克隆或更新仓库（含 server/run_phase0_diag.py 与 --grad-accum 支持）
if not os.path.exists('/content/research-SOMA'):
    !git clone https://github.com/jabin-hao/research-SOMA.git /content/research-SOMA
else:
    !git -C /content/research-SOMA pull --ff-only

# 2. 防止 Colab 预装 HuggingFace datasets 遮蔽本地 datasets/ 目录
for pkg in ("datasets", "models"):
    open(f"/content/research-SOMA/{pkg}/__init__.py", "a").close()

!pip install -q opencv-python-headless tqdm matplotlib wandb kornia

# 3. 拉取 DINOv2 源码到 /content/dinov2（或使用 Drive 缓存）
DINO_DIR = "/content/dinov2"
if not os.path.isfile(f"{DINO_DIR}/hubconf.py"):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/facebookresearch/dinov2.git", DINO_DIR], check=True)

# 4. 从 Google Drive 解压 SOPatch 数据集到 Colab 本地盘 /content/sodata
DRIVE_DIR = "/content/drive/MyDrive/paper/SOMA_workspace/colab_t4"
DATA_ROOT = "/content/sodata"
os.makedirs(DATA_ROOT, exist_ok=True)
for name in ("SEN1-2", "WHU-SEN-City", "OSdataset"):
    z = f"{DRIVE_DIR}/{name}.zip"
    if os.path.isfile(z) and not os.path.isdir(f"{DATA_ROOT}/{name}"):
        print(f"Extracting {name}.zip -> {DATA_ROOT} ...")
        !unzip -q "{z}" -d "{DATA_ROOT}"

!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
```

---

## Cell 2：Phase 0 边界失效诊断 + 计算账单 + 棋盘格出图（几分钟跑完）

直接运行 [run_phase0_diag.py](file:///D:/code/paper/research-SOMA/server/run_phase0_diag.py)，结果（JSON/CSV、失效边界三联图、棋盘格 PNG）实时存入 Google Drive：

```bash
%cd /content/research-SOMA
SOMA_BASE=/content/soma_cache python -u server/run_phase0_diag.py \
  --checkpoint /content/drive/MyDrive/paper/SOMA_workspace/colab_t4/best_epoch38_rmse0.9030.pth \
  --data-root /content/sodata \
  --dino-dir /content/dinov2 \
  --out-dir /content/drive/MyDrive/paper/SOMA_workspace/colab_t4/phase0_diag \
  --batch-size 2 \
  --seed 2025 \
  --vis-count 3
```

> **快速冒烟预览（仅测 50 对/档，约 1~2 分钟）**：可临时加上 `--max-samples 50 --skip-baseline`。  
> 跑完后在 Drive `/MyDrive/paper/SOMA_workspace/colab_t4/phase0_diag/` 即可查看：
> - `phase0_boundary_curves.png`（旋转 `±5°~±90°`、缩放 `1.0~[0.8,1.2]`、SAR 斑点噪声退化曲线）
> - `phase0_summary.json` / `phase0_summary.csv`（含参数量、T4 峰值显存、单对推理延迟）
> - `vis/*.png`（最佳对齐 & 典型失效样本的 8×8 棋盘格与像素误差热力图）

---

## Cell 3：Phase 1 单卡 T4 `fp16 + --safe-loss` 低学习率续训闭环（断连自动续训）

利用 T4 原生 `fp16` 加速 + `--grad-accum 4` 等效原论文 `batch_size=4`，从 `Ep.38` 权重接续低学习率精调（避开 `bf16` 7-bit 尾数上限和原版 `fp16 sqrt(0)` 溢出）：

```bash
%cd /content/research-SOMA
SOMA_BASE=/content/soma_cache python -u server/run_train_ddp.py \
  --data-root /content/sodata \
  --dino-dir /content/dinov2 \
  --init-weights /content/drive/MyDrive/paper/SOMA_workspace/colab_t4/best_epoch38_rmse0.9030.pth \
  --per-gpu-batch-size 1 \
  --grad-accum 4 \
  --num-workers 2 \
  --amp-dtype fp16 \
  --safe-loss \
  --lr 1.25e-5 \
  --warmup-epochs 2 \
  --epochs 20 \
  --early-stop 0 \
  --lr-patience 4 \
  --save-dir /content/drive/MyDrive/paper/SOMA_workspace/colab_t4/ckpt_ft1px_fp16 \
  --val-log /content/drive/MyDrive/paper/SOMA_workspace/colab_t4/val_loss_ft1px_fp16.txt
```

- **为什么 `num_workers=2` 与 `per-gpu-batch-size=1`？**：严格锁死在免费 Colab 的 `12.7 GB` 系统内存与 `16 GB` 显存安全线内（如实测显存充裕可试 `--per-gpu-batch-size 2 --grad-accum 2`）。
- **断连怎么办？**：每个 epoch 都会把完整状态（模型/优化器/scaler/epoch）原子写入 Drive 上的 `backup.pth`。下次重连先运行 Cell 1，再**原封不动重跑 Cell 3** 即可从上一个完整 epoch 无缝续训。

---

## 续训完成后：用新权重验证 3 数据集

```bash
%cd /content/research-SOMA
SOMA_BASE=/content/soma_cache python -u server/run_phase0_diag.py \
  --checkpoint /content/drive/MyDrive/paper/SOMA_workspace/colab_t4/ckpt_ft1px_fp16/best_cmr1.pth \
  --data-root /content/sodata \
  --dino-dir /content/dinov2 \
  --out-dir /content/drive/MyDrive/paper/SOMA_workspace/colab_t4/phase1_eval \
  --batch-size 2 \
  --seed 2025 \
  --vis-count 2
```
