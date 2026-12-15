# SOMA Direction A — VFM 特征蒸馏 & 旋转/尺度解耦配准实验库

> **零历史冗余，自包含科研工程架构**（参考 LTFormer + Meta Hydra 分层设计）。  
> 核心基准权重来自 Phase 1 Ep.9 Anchor Baseline（`SEN1-2 WHOLE RMSE = 0.5707 px, CMR@1px = 96.82%`），本分支专注解决两大痛点：  
> 1. **推理轻量化（-71.8% 参数量）**：用 ResNet50 `1/16` 轻量 `VFMStudentAdapter` 在训练期蒸馏冻结 `DINOv2`（`304.38M`），**推理期彻底移除 `DINOv2`**（`414.72M → 117.10M`）；  
> 2. **破旋转/尺度失效悬崖**：用 `Dual-Softmax` 全局相关 + 零 SVD 可微 **2D Weighted Procrustes** + 残差精修替换原版 `CoarseMatcher`，显式求解 $(s, R(\theta), t)$。

---

## 目录结构

```text
.
├── config/                         # Hydra 实验配置
│   ├── config_train_dir_a.yaml     # 训练与消融主配置
│   ├── config_eval_dir_a.yaml      # 全图 WHOLE + 旋转/尺度扫频配置
│   └── config_smoke_3050.yaml      # 本地 4GB GPU 冒烟配置
├── src/                            # 核心模块源码（100% 自包含）
│   ├── models/
│   │   ├── components.py           # ResNet50, SCConv, FGE, TFMatcher, RefineMatcher
│   │   ├── student_encoder.py      # VFMStudentAdapter + 可选训练期 DINOv2 教师
│   │   ├── rotscale_coarse_matcher.py  # Dual-Softmax + 可微 2D Procrustes 粗匹配器
│   │   ├── dir_a_soma.py           # 分辨率自适应 DirAGLAM + DirASOMA（兼容 Ep.9 热启动）
│   │   └── arch_factory.py         # model_factory(cfg) 单变量消融工厂
│   ├── losses/dir_a_losses.py      # 安全开方 5 项配准损失 + VFM 蒸馏 + 粗仿射监督
│   ├── datasets/rotscale_so_dataset.py  # 可控旋转/尺度数据集 + theta_gt 精确换算
│   └── utils/{path,ema,restart}.py # Hydra cwd、ModelEMA、原子断点读写
├── run_smoke_dir_a.py              # 本地 4GB GPU 一键冒烟验证入口
├── run_train_dir_a.py              # 单卡 / torchrun DDP 训练入口
├── run_eval_dir_a.py               # 严格 WHOLE + 边界扫频评测入口
├── colab_dir_a.ipynb               # Google Colab Free T4 启动 Notebook
├── kaggle_dir_a_t4x2.ipynb         # Kaggle Free T4x2 DDP 启动 Notebook（含 rclone 备份）
└── server_run_dir_a.sh             # 实验室双卡服务器脚本（含 10min 等卡，路径严格隔离）
```

---

## 快速运行

### 1. 本地 WSL (`soma-exp`) 一键冒烟验证（`RTX 3050 Ti 4 GB`）
```bash
/root/miniconda3/envs/soma-exp/bin/python -u run_smoke_dir_a.py hydra.run.dir=/tmp/soma_smoke
```

### 2. 训练与消融变体（Hydra CLI 零改代码切换）
```bash
# 完整 Direction A（VFM 蒸馏 + RotScale Procrustes + EMA）
torchrun --nproc_per_node=2 run_train_dir_a.py paths.data_root=/path/to/SOPatch paths.dino_dir=/path/to/dinov2

# 仅 VFM 蒸馏消融
python run_train_dir_a.py model.name=dir_a_distill_only paths.data_root=/path/to/SOPatch paths.dino_dir=/path/to/dinov2

# 仅旋转/尺度粗匹配器消融
python run_train_dir_a.py model.name=dir_a_rotscale_only model.use_teacher_distill=false paths.data_root=/path/to/SOPatch
```

### 3. 全量 `WHOLE` + 旋转/尺度边界扫频评测
```bash
python -u run_eval_dir_a.py paths.data_root=/path/to/SOPatch paths.checkpoint=/path/to/best_cmr1.pth
```
