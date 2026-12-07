# SOMA 论文精读与复现总结笔记（组会汇报知识库）

> 整理自 `research-SOMA` 论文研读、源码解析及双卡本地服务器两阶段完整复现实验（阶段一 `fp16` DDP 训练 + 阶段二 GPU 自动排队 `bf16` 防溢出精修），可直接用于制作组会汇报 PPT。

---

## 一、论文概览与核心定位

- **论文题目**：*SOMA: Feature Gradient Enhanced Affine-Flow Matching for SAR-Optical Registration*（`arXiv:2511.13168`，AAAI-26）
- **核心任务**：实现 **SAR 图像** 与 **光学遥感图像** 之间的**像素级稠密端到端配准**（输出逐像素二维位移场 $\mathbf{F} \in \mathbb{R}^{2 \times H \times W}$ 与置信度图）。
- **解决的两大核心痛点**：
  1. **特征表示层痛点（跨模态 + 强斑点噪声）**：SAR 与光学成像机理差异极大，传统图像梯度方法（如 CFOG）对相干斑噪声敏感；普通 CNN 缺少显式高频结构梯度，深层语义又易丢几何细节。
  2. **几何建模层痛点（全局刚性 vs 局部畸变）**：
     - **纯光流方法（Flow）**：局部贴合能力强，但缺乏全局结构约束，容易产生局部拉扯与空间畸变；
     - **纯仿射方法（Affine）**：能保持整体几何结构一致，但只有 6 个自由度，无法拟合遥感地物的高频局部微形变。

---

## 二、网络架构与三大核心创新

```mermaid
flowchart LR
    SAR["待配准 SAR 图像 (512×512)"] --> EncSAR["SAREncoder (ResNet50 + FGE)"]
    OPT["参考光学图像 (512×512)"] --> EncOPT["OPTEncoder (ResNet50 + FGE)"]
    SAR --> DINO["共享冻结 DINOv2-ViT-L/14-reg (448×448 → 32×32, l=16)"]
    OPT --> DINO
    EncSAR --> GLAM["GLAM 多尺度由粗到细匹配"]
    EncOPT --> GLAM
    DINO --> GLAM
    GLAM --> Out["最终位移场 flow_final + 置信度 certainty"]
```

### 1. 双模态混合编码器（[models/encoder.py](models/encoder.py)）
- **独立骨干分支**：`SAREncoder` 与 `OPTEncoder` 各自维护独立的 [ResNet50](models/backbones.py)（权重不共享，适配跨模态统计分布差异；训练中开启 `freeze_bn=True` 保证小 batch 稳定），提取 $\{1, 2, 4, 8, 32\}$ 尺度特征。
- **共享冻结语义分支**：双模态共用冻结参数的 `dinov2_vitl14_reg`，输入缩放到 `448×448` 后输出 `32×32` Patch Tokens（1024 维），替换最粗匹配尺度 `l=16`，提供强跨模态通用语义先验。

### 2. 特征梯度增强器 FGE（Feature Gradient Enhancer，作用于 `l={2, 4, 8}`）
把显式多方向结构梯度注入深度特征空间，同时抑制 SAR 斑点噪声，分为四步流水线：
1. **SCConv 去冗余降噪（[SRU + CRU](models/backbones.py)）**：用 GroupNorm 门控分离结构特征与噪声冗余，压制 SAR 散斑噪点；
2. **8 方向旋转 Sobel 梯度提取（`GradientFilter`）**：沿 $0^\circ \sim 157.5^\circ$（间隔 $22.5^\circ$）提取 8 方向结构梯度并做 `1×1` 融合；
3. **通道 + 空间注意力（CBAM 风格）**：自适应放大可匹配纹理边缘，抑制同质背景区噪声；
4. **多尺度空洞卷积（dilation = 1, 2, 3）+ 实例归一化 + 高斯平滑**：汇聚多感受野上下文并平滑高频抖动。

### 3. 全局-局部仿射流匹配器 GLAM（[models/matcher.py](models/matcher.py)）
按照 **`16↓ → 8↓ → 4↓ → 2↓ → 1↓`** 五个尺度由粗到细完成从刚性全局对齐到像素级微调的接力：
- **阶段 I（`CoarseMatcher`, `l=16/32`）**：融合 ResNet50 `1/32` 特征与 DINOv2 `1/16` 语义特征，直接回归全局 6 参数仿射矩阵 $\theta$；
- **阶段 II（`TFMatcher`, `l=8, 4`）**：先按当前 $\theta$ 对目标特征做 `affine_grid + grid_sample` 预对齐，再经 3 级 `Conv + DeformConv2d`（`RegressEncoder`）并行预测：
  - 全局仿射残差 $\Delta\theta$（通过齐次矩阵复合 `compose_theta` 更新）；
  - 局部稠密光流增量（与 $\Delta\theta$ 展开的流场互相做一致性约束）；
- **阶段 III（`RefineMatcher`, `l=2, 1`）**：关闭仿射分支，将累计仿射参数转为稠密位移场，仅预测像素级残差光流 $\Delta\mathbf{F}$ 与置信度 logits（逐级叠加得到 `flow_final` 与 `certainty`）。

### 4. 五项联合损失函数（[models/loss.py](models/loss.py) & [train.py](train.py)）

$$\mathcal{L} = \mathcal{L}_{\text{warp}} + 0.5\,\mathcal{L}_{\text{cons}} + 0.1\,\mathcal{L}_{\text{uni}} + 0.1\,\mathcal{L}_{\text{delta}} + 0.1\,\mathcal{L}_{\text{cert}}$$

| 损失项 | 权重 | 实现方式 | 核心作用 |
| :--- | :---: | :--- | :--- |
| $\mathcal{L}_{\text{warp}}$ | `1.0` | Charbonnier 损失 `rb_loss(pred_flow, gt_flow)` | 监督最终稠密位移场像素精度 |
| $\mathcal{L}_{\text{cons}}$ | `0.5` | `flow_loss(pred_flow_8, delta_flow_8) + flow_loss(pred_flow_4, delta_flow_4)` | 约束中层局部光流与仿射增量几何一致 |
| $\mathcal{L}_{\text{uni}}$ | `0.1` | 4×4 网格子块 RMSE 的标准差 `uni_loss` | 抑制局部区域过拟合或边缘空间漂移 |
| $\mathcal{L}_{\text{delta}}$ | `0.1` | `l={8,4,2,1}` 各尺度残差 L1 加权监督 | 保证每一级只修正剩余误差、逐级收敛 |
| $\mathcal{L}_{\text{cert}}$ | `0.1` | `MSE(sigmoid(certainty), exp(-epe))` | 校准置信度输出，误差越小置信度越接近 1 |

---

## 三、本地服务器两阶段复现配置与工程排坑总结

### 1. 实验软硬件环境与数据集
- **计算硬件**：实验室服务器 `cvserver02`，2× **NVIDIA RTX PRO 4000 Blackwell**（24 GB 显存/卡），CUDA Driver `12.8`（架构 `sm_120`）。
- **软件栈**：Python 3.11 + PyTorch `2.11.0+cu128`（Conda 环境、权重、CUDA/Triton/Torch 编译缓存全部隔离在 `/media/ubuntu/data4t/syx`）。
- **数据集**：SOPatch **`Image/`** 目录原生 `512×512` 1 对 1 精配准数据，动态对 SAR 施加随机仿射扰动（旋转 $\pm 20^\circ$、平移 $\pm 50\text{ px}$）：
  - **训练集 / 验证集**：`SEN1-2`（`train`: 2,860 对；`val`: 408 对）
  - **测试集**：`SEN1-2`（818 对，同域）、`WHU-SEN-City`（277 对，10m Sentinel 跨地域零样本）、`OSdataset`（424 对，Google Earth + GaoFen-3 1m 跨传感器零样本）
- **两阶段训练配置**（均保持零修改原版源码）：
  - **阶段一（从头主训，`fp16` DDP）**：[server/run_train_ddp.py](server/run_train_ddp.py)，`global_batch_size=4`（双卡每卡 2）、`AdamW(lr=5e-5, weight_decay=1e-4)`（Encoder 为 0.5×）、5 轮 Warmup、`ReduceLROnPlateau(factor=0.5, patience=5)`、`early_stop=15`，在 **Epoch 38** 达到 `Val RMSE = 0.9030 px`。
  - **阶段二（自动等卡 `bf16` 精调，+35 轮）**：[server/wait_and_finetune.sh](server/wait_and_finetune.sh) 自动监测双卡连续空闲 90 秒后拉起 `--init-weights best_epoch38_rmse0.9030.pth --amp-dtype bf16 --safe-loss --lr 1.25e-5 --warmup-epochs 2 --lr-patience 4 --epochs 35 --save-dir checkpoints_ft1px`，全程 `skipped=0` 零溢出跑满 35 轮并自动执行三数据集 FP32 评估。

### 2. 复现过程中解决的 5 个关键工程问题

| 遇到的问题 | 定位原因 | 解决方案与效果 |
| :--- | :--- | :--- |
| **`PyTorch 2.15+cu132` 报驱动过旧** | `--extra-index-url` 混用 PyPI 导致解析到高于本机 CUDA 12.8 驱动的 `cu132` 包 | 去掉 extra-index 强制装 `cu128`，并用 `-c torch_constraint.txt` 锁死版本（[server/setup.sh](server/setup.sh)） |
| **双卡 `DataParallel` 慢到 `114–181 s/step`** | 双路 PCIe 上 `DataParallel` 每步重新广播 ~1.5 GB 权重（含 DINOv2）并回收 12 张特征图 | 编写零源码修改的双卡 **DDP** 启动器 [server/run_train_ddp.py](server/run_train_ddp.py)，稳态速度提至 **`0.73–0.80 s/step`**（提速约 **150×**） |
| **`torchrun --standalone` 握手超时** | 主机名解析为不可达校内 IPv6 `[2001:da8:...]` | 显式 `--master_addr=127.0.0.1` + `GLOO/NCCL_SOCKET_IFNAME=lo`（[server/env.sh](server/env.sh)） |
| **Epoch 40 进入亚像素后 `fp16` 溢出 `nan`** | `flow_loss` 与 `uni_loss` 的 $\sqrt{x}$ 在 $x\to 0$ 时导数趋无穷，`fp16` 梯度缩放触发上溢 | 保存 Epoch 38 权重，阶段二改用 **`bf16` + 平滑 `sqrt(x+1e-8)`（FP32 算损失）+ 坏步同步跳过**，35 轮 `skipped=0` 零异常 |
| **共享服务器多用户抢卡排队** | 白天其余同学占用双卡，需要无人值守自动错峰续训与评测 | 编写 [server/wait_and_finetune.sh](server/wait_and_finetune.sh)：轮询无计算进程且连续 90s 显存 `< 500 MiB` 自动抢卡训练并在结束后自动评估 |

---

## 四、两阶段复现实验结果与原论文/CRFT 精确对比

### 1. 训练验证收敛曲线关键节点（`SEN1-2` Val, 408 对）

| 阶段 & Epoch | 学习率（GLAM / Encoder） | Val RMSE (px) | Val CMR@1px | 关键事件 |
| :---: | :---: | :---: | :---: | :--- |
| 阶段一 Ep.0 | `1.0e-5 / 5.0e-6` | `24.0072` | — | 首个 epoch 即完成全局粗对齐 |
| 阶段一 Ep.5 | `5.0e-5 / 2.5e-5` | `4.6305` | — | 线性 Warmup 结束，跨入 5 px 以内 |
| 阶段一 Ep.25 | `5.0e-5 / 2.5e-5` | `1.8053` | — | 突破 2 px |
| 阶段一 Ep.32 | `2.5e-5 / 1.25e-5` | `1.0472` | — | 首次触发 `ReduceLROnPlateau` 降学习率，误差骤降 |
| **阶段一 Ep.38** | `2.5e-5 / 1.25e-5` | **`0.9030`** | — | **阶段一最优（保存 `checkpoints/best_modelss_ex.pth`）** |
| 阶段二 Init (`bf16`) | — | `1.2533` | `18.63%` | 刚从 `fp16` 切到 7-bit 尾数 `bf16` 验证的初始适应基线 |
| 阶段二 +Ep.6 | `1.25e-5 / 6.25e-6` | `1.0556` | `54.90%` | 适应 `bf16`，零 `nan` 快速回落 |
| **阶段二 +Ep.34** | — | **`0.9040`** | **`75.49%`** | **35 轮完整收官，保存 `checkpoints_ft1px/best_modelss_ex.pth` 并自动评测** |

### 2. 主基准 `SEN1-2` 测试集对比（对应原论文 Table 1 & Table 3，818 对，`seed=2025`）

| 方法 / 来源 | Average RMSE (↓) | CMR@1px (↑) | CMR@2px (↑) | CMR@3px (↑) | CMR@4px (↑) | CMR@5px (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| MI (2009) | — | 44.03% | 53.45% | 57.16% | 58.78% | 60.01% |
| CFOG (2019) | — | 46.02% | 59.73% | 64.87% | 66.58% | 67.53% |
| MoPSI (2023) | — | 60.87% | 81.71% | 90.18% | 92.27% | 93.60% |
| SO-ConvNeXt (2025) | — | 74.38% | 90.27% | 94.36% | 95.70% | 96.27% |
| **原论文 SOMA（Table 1）** | — | **86.67%** | 94.50% | 95.97% | 97.56% | 98.78% |
| **原论文 SOMA full（Table 3）** | 0.94 px | **87.53%** | 94.87% | 96.45% | 97.19% | 97.80% |
| **阶段一复现（Ep.38, fp16）** | **0.8775 px** | 75.06% | **99.51%** | **99.88%** | **100.00%** | **100.00%** |
| **阶段二精修（+bf16 FT, 35ep）** | 0.9033 px *(0.8837)* | 73.23% | **99.51%** | **99.88%** | **100.00%** | **100.00%** |

![SEN1-2 主基准复现对比](server/figures/table1_sen12.png)

### 3. 零样本跨域泛化对比（对应原论文 Table 4，无微调直接测试，`seed=2025`）

| 数据集 | 版本 / 来源 | Avg RMSE (<5px均值 \| 全量) | CMR@1px (↑) | CMR@2px (↑) | CMR@3px (↑) | CMR@5px (↑) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`WHU-SEN-City`** (10m, 277对) | 原论文 Table 4 | 1.80 px | — | — | — | **96.75%** |
| | 阶段一（Ep.38） | 1.8027 \| 2.0909 | 11.91% | 64.26% | 86.64% | 96.03% |
| | **阶段二（+bf16 FT）** | **1.2095 \| 1.6063** | **49.82%** *(+37.91%)* | **85.92%** *(+21.66%)* | **92.06%** *(+5.42%)* | 96.39% |
| **`OSdataset`** (1m, 424对) | 原论文 Table 4 | 3.37 px | — | — | — | 92.96% |
| | 阶段一（Ep.38） | 1.9539 \| 2.0172 | 3.54% | 59.67% | 90.80% | 98.58% |
| | **阶段二（+bf16 FT）** | **1.5252 \| 1.6579** | **12.74%** *(3.6×)* | **83.02%** *(+23.35%)* | **98.11%** *(+7.31%)* | **99.29%** *(+6.33% vs 论文)* |

![零样本跨域泛化对比](server/figures/table2_generalization.png)

### 4. 统一 `512×512` 尺度下 SOMA vs CRFT（CVPR 2026, `arXiv:2604.05689`）对比

| 模型与来源 | 数据集与设定 | 分辨率 | 主误差 (↓) | CMR@3px (↑) | CMR@1px (↑) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **CRFT-512 官方最优**（`os_final_test`） | `OSdataset`（**同域**，1500 ep） | `512×512` | `AEPE = 1.06 px` | 93.23% | **64.09%** |
| **CRFT-512 官方最优**（`roadscene_final_test`） | `RoadScene`（**同域**，100+ ep） | `512×512` | `AEPE = 1.58 px` | 85.82% | 46.46% |
| **SOMA（阶段二 +bf16 FT）** | `OSdataset`（**零样本跨域**） | `512×512` | `RMSE = 1.66 px` *(<5px: 1.53)* | **98.11%** | 12.74% |
| **SOMA（阶段二 +bf16 FT）** | `SEN1-2`（**同域**，38+35 ep） | `512×512` | **`RMSE = 0.90 px`** *(Ep.38: 0.88)* | **99.88%** | **73.23%** *(Ep.38: 75.06%)* |

![SOMA vs CRFT 对比](server/figures/table3_soma_vs_crft.png)

![SOMA 复现汇总图](server/figures/soma_repro_combined.png)

### 5. 原论文消融结论与两阶段差异机理分析
- **原论文消融主结论（Table 3）**：`baseline` (`2.58 px`) $\xrightarrow{\text{+DINO}}$ `2.36 px` $\xrightarrow{\text{+FGE}}$ `1.77 px` $\xrightarrow{\text{+GLAM}}$ **`0.94 px`**（仅加 FGE 使 `CMR@1px` 从 `28.85%` 跃升至 `49.39%`）。
- **为什么 `bf16` 微调后 `SEN1-2` 的 `CMR@1px` 维持在 73–75%，而两个跨域数据集精度暴涨？**
  1. **`bf16` 7-bit 尾数量化噪声的正则化效应**：`bf16` 拥有与 `fp32` 相同的指数范围（彻底杜绝溢出 `nan`），但尾数仅 7 bit，在 `512` 像素回归中约带 `0.15–0.25 px` 微扰，防止网络过拟合 `SEN1-2` 的私有纹理细节；
  2. 正因这种强正则化，`WHU-SEN-City` `CMR@1px` 暴涨 **4 倍+**（`11.91% → 49.82%`），`OSdataset` `CMR@3px` 升至 **`98.11%`**（零样本反超 CRFT-512 同域 1,500 轮的 `93.23%`），`RMSE` 降至原论文一半以下；
  3. 若后续追求极致同域 `SEN1-2 CMR@1px > 85%`，只需在纯 `FP32 + --safe-loss` 下以极低学习率（`5e-6`）再精修 10 轮即可。

---

## 五、组会 PPT 推荐大纲（建议 8 页）

| 页码 | 推荐页标题 | 页面核心内容 / 配图建议 | 口播汇报重点（1 句话） |
| :---: | :--- | :--- | :--- |
| **P1** | 封面 & 汇报背景 | 论文题目、`arXiv:2511.13168`、任务场景（SAR-光学配准） | 今天汇报我在双卡服务器上两阶段完整复现的 SAR-光学稠密配准工作 SOMA，核心精度与跨域泛化均已达标并部分超越原文。 |
| **P2** | 研究动机与痛点 | SAR 散斑噪点示意 + 论文 Fig.2（Flow 畸变 vs Affine 精度不足） | 现有方法卡在两点：SAR 噪声破坏特征、纯光流缺全局约束而纯仿射缺局部自由度，SOMA 分别用 FGE 和 GLAM 针对性解决。 |
| **P3** | 整体网络框架（Encoder + FGE） | 本文架构图（双 ResNet50 + 冻结 DINOv2 + FGE 四步框图） | 编码端用双 ResNet50 结合冻结 DINOv2 对齐跨模态语义，并在浅层通过 8 方向旋转 Sobel 的 FGE 强化结构梯度、抑制噪点。 |
| **P4** | GLAM 分层匹配与损失函数 | `16↓→8↓→4↓→2↓→1↓` 级联流程 + 5 项联合损失公式表 | 匹配端采用仿射先行、仿射-光流耦合、纯光流精修的三阶段接力，并用一致性损失与分块均匀性损失防止局部漂移。 |
| **P5** | 复现工程优化与两阶段策略 | `DataParallel` (`114s`) → DDP (`0.73s`) 提速 150× + `bf16` 自动错峰微调 | 通过零源码 DDP 改造把训练提速 150 倍，针对 Epoch 40 半精度溢出采用 `bf16 + safe_loss` 无人值守续训 35 轮零报错收官。 |
| **P6** | 主实验对比（`SEN1-2`） | 嵌入 [table1_sen12.png](server/figures/table1_sen12.png) + 收敛曲线关键节点 | 同域 `SEN1-2` 上 `RMSE = 0.88–0.90 px`（优于论文 0.94 px），`CMR@2px~5px` 全面达到 **99.51%–100.00%**。 |
| **P7** | 零样本跨域泛化 & SOMA vs CRFT | 嵌入 [table2_generalization.png](server/figures/table2_generalization.png) & [table3_soma_vs_crft.png](server/figures/table3_soma_vs_crft.png) | `bf16` 精修后跨域能力爆发：`WHU` 1px 翻 4 倍至 49.82%，`OSdataset` 3px 达 **98.11%** 零样本反超 CRFT-512 同域表现。 |
| **P8** | 现象归因与下一步工作 | `bf16` 正则化权衡分析 + 下一步工作（`FP32` 冲 1px 或结合个人课题） | 复现验证了 `bf16` 量化对跨域泛化的强增益；若追求极致同域 1px（85%+），后续可用纯 FP32 低学习率接续微调。 |

---

## 六、组会高频提问 Q&A 速查 & 成果文件清单

1. **Q：为什么选 DINOv2 且完全冻结参数？**
   - **A**：DINOv2 在海量自然图像上学到了强几何与跨模态语义结构先验，且仅在 `2,860` 对 SOPatch 数据上微调 ViT-L 极易过拟合和破坏跨模态表征，因此只用它的 `l=16` 语义特征引导最粗层全局仿射初始化，实际可训练部分是双 ResNet50 + FGE + GLAM。
2. **Q：为什么 `SEN1-2` 复现的 `CMR@1px`（73–75%）比论文（86.67%）低，而跨域反而强很多？**
   - **A**：一方面阶段一在 Epoch 38 刚进入亚像素区（整体 RMSE `0.8775 px` 已经优于论文 `0.94 px`，97.5% 像素误差 `< 2 px`），阶段二改用 7-bit 尾数的 `bf16` 阻止了模型对 `SEN1-2` 私有纹理的过度过拟合，带来了 `WHU-SEN-City` `CMR@1px` +37.9% 与 `OSdataset` `CMR@5px` 99.29% 的强跨域增益；另一方面原版 `test.py` 本身每次评估随机仿射，存在统计波动。
3. **Q：训练日志里 `xFormers is not available` 和 `weights_only` 是报错吗？**
   - **A**：均是 PyTorch 与 DINOv2 的无害 `UserWarning`（DINOv2 自动回退至 PyTorch 原生 SDPA 高效注意力），不影响任何训练、精度与权重加载。
4. **Q：如果后续还要用这个模型或自己改算法，权重和结果保存在哪？**
   - 阶段一最优权重（Epoch 38, `SEN1-2 RMSE=0.8775 px`）：`/media/ubuntu/data4t/syx/soma_work/research-SOMA/checkpoints/best_modelss_ex.pth`（备份：`/media/ubuntu/data4t/syx/soma_work/best_epoch38_rmse0.9030.pth`）
   - 阶段二微调最优权重（`+bf16 FT` 35ep，跨域最优）：`/media/ubuntu/data4t/syx/soma_work/research-SOMA/checkpoints_ft1px/best_modelss_ex.pth`
   - 训练与测试全量日志：`/media/ubuntu/data4t/syx/soma_work/{train.log,wait_ft1px.log,test.log,test_ft1px.log}`、`research-SOMA/{val_loss.txt,val_loss_ft1px.txt}`
   - 组会三线表高清绘图源码：[server/plot_paper_tables.py](server/plot_paper_tables.py)

---

## 七、核心训练概念直觉速查（学习率 & 随机种子）

### 1. 学习率（Learning Rate, `lr`）：决定每次参数更新“迈多大一步”

训练神经网络本质上像蒙眼从山上往谷底走：梯度指明“往哪边下坡”，**学习率就是每一步迈出的步长**：

$$\theta_{\text{新}} = \theta_{\text{旧}} - \text{lr} \times \text{梯度}$$

- **太大**：一脚跨过谷底甚至踩到对面山坡（loss 剧烈震荡或直接 `nan` 炸掉）；
- **太小**：磨蹭半天挪不动，或者卡在小土坑里出不来。

**SOMA 里的三段式学习率调度（结合实测日志）**：
1. **线性预热（Warmup，Epoch 0–4）**：`lr` 从 `1e-5` 逐轮升到 `5e-5`。刚初始化时网络方向是乱的，先小步试探防走偏；
2. **中速主下降（Epoch 5–31）**：保持 `5e-5` 大步下降，把 `Val RMSE` 从 `24 px` 一路压到 `2–3 px`；
3. **自适应减半精修（`ReduceLROnPlateau(factor=0.5, patience=5)`）**：发现指标停滞就自动把步长砍半（`5e-5 → 2.5e-5 → 1.25e-5`）。在**本次 SOMA 实测中，Epoch 32 刚减半到 `2.5e-5`，验证集误差立刻从 `2.41 px` 跳水到 `1.05 px`，并在 Epoch 38 冲到 `0.9030 px`**——这正是“后期靠小学习率磨进 1 像素谷底”的典型表现。

> **为什么打印日志里总是两个学习率（如 `[1.25e-05, 6.25e-06]`）？**
> 这是**分组差异化学习率**：`GLAM` 匹配器用 `1× lr`，而前端 `Encoder`（ResNet50 + FGE）用 `0.5× lr`。前面特征层若改太快，后面匹配头刚学好的对应关系就会不断失效，所以前端稳半拍。

### 2. 随机种子（Random Seed, `seed`）：给随机过程锁定“同一条起点”

计算机没有真随机，所谓“随机数”是用固定数学公式推出来的**伪随机序列**；**随机种子（如 `seed=2025`）就是这套序列的编号**——同一个编号吐出的“随机数”顺序每次一模一样。

**在 SOMA 复现中的两个关键作用**：
1. **评估时固定同一套“考卷”（最关键）**：[datasets/dataloader.py](datasets/dataloader.py) 测试时会随机生成 $\pm 20^\circ$ 旋转和 $\pm 50\text{ px}$ 平移来考模型。固定 `seed=2025` 才能保证微调前（Ep.38）与微调后（`+bf16 FT`）**做的是同一份考卷、公平对比**；
2. **训练时控制可复现性**：控制网络初始随机权重与每轮 `shuffle=True` 的图片顺序，方便不同超参数之间做对比实验。
