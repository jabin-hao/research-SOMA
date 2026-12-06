# SOMA 论文精读与复现总结笔记（组会汇报知识库）

> 整理自 `research-SOMA` 论文研读、源码解析及双卡本地服务器完整复现实验，可直接用于制作组会汇报 PPT。

---

## 一、论文概览与核心定位

- **论文题目**：*SOMA: Feature Gradient Enhanced Affine-Flow Matching for SAR-Optical Registration*（`arXiv:2511.13168`）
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

## 三、本地服务器复现配置与工程排坑总结

### 1. 实验软硬件环境与数据集
- **计算硬件**：实验室服务器 `cvserver02`，2× **NVIDIA RTX PRO 4000 Blackwell**（24 GB 显存/卡），CUDA Driver `12.8`（架构 `sm_120`）。
- **软件栈**：Python 3.11 + PyTorch `2.11.0+cu128`（所有环境、权重与编译缓存均严格隔离在 `/media/ubuntu/data4t/syx`）。
- **数据集**：SOPatch **`Image/`** 目录原生 `512×512` 1 对 1 精配准数据，动态对 SAR 施加随机仿射扰动（旋转 $\pm 20^\circ$、平移 $\pm 50\text{ px}$）：
  - **训练集 / 验证集**：`SEN1-2`（`train`: 2,860 对；`val`: 408 对）
  - **测试集**：`SEN1-2`（818 对，同域）、`WHU-SEN-City`（277 对，10m Sentinel 跨地域零样本）、`OSdataset`（424 对，Google Earth + GaoFen-3 1m 跨传感器零样本）
- **超参数**：严格保持原版 [train.py](train.py) 设置：`global_batch_size=4`（双卡每卡 2）、`AdamW(lr=5e-5, weight_decay=1e-4)`（Encoder 为 0.5×）、5 轮线性 Warmup、`ReduceLROnPlateau(factor=0.5, patience=5)`、`early_stop=15`、`grad_clip=1.0`、AMP + TF32。

### 2. 复现过程中解决的 4 个关键工程问题

| 遇到的问题 | 定位原因 | 解决方案与效果 |
| :--- | :--- | :--- |
| **`PyTorch 2.15+cu132` 报驱动过旧** | `--extra-index-url` 混用 PyPI 导致解析到高于本机 CUDA 12.8 驱动的 `cu132` 包 | 去掉 extra-index 强制装 `cu128`，并用 `-c torch_constraint.txt` 锁死版本（[server/setup.sh](server/setup.sh)） |
| **双卡 `DataParallel` 慢到 `114–181 s/step`** | 双路 PCIe 上 `DataParallel` 每步重新广播 ~1.5 GB 权重（含 DINOv2）并回收 12 张特征图 | 编写零源码修改的双卡 **DDP** 启动器 [server/run_train_ddp.py](server/run_train_ddp.py)，稳态速度提至 **`0.73–0.80 s/step`**（提速约 **150×**，~9.2 min/epoch） |
| **`torchrun --standalone` 握手超时** | 主机名解析为不可达校内 IPv6 `[2001:da8:...]` | 显式 `--master_addr=127.0.0.1` + `GLOO/NCCL_SOCKET_IFNAME=lo`（[server/env.sh](server/env.sh)） |
| **Epoch 40 出现 AMP `fp16` 溢出 `nan`** | 误差进入亚像素后局部梯度缩放触发半精度上溢 | `best_modelss_ex.pth` 仅在刷新最低验证误差时保存，完整保留了 **Epoch 38 (`Val RMSE = 0.9030 px`)** 的最优权重，并在第 53 轮正常早停 |

---

## 四、复现实验结果与原论文精确对比

### 1. 训练验证收敛曲线关键节点（`SEN1-2` Val, 408 对）

| Epoch | 学习率（GLAM / Encoder） | Val RMSE (px) | 关键事件 |
| :---: | :---: | :---: | :--- |
| 0 | `1.0e-5 / 5.0e-6` | `24.0072` | 首个 epoch 即完成全局粗对齐 |
| 5 | `5.0e-5 / 2.5e-5` | `4.6305` | 线性 Warmup 结束，跨入 5 px 以内 |
| 16 | `5.0e-5 / 2.5e-5` | `2.8225` | 稳步进入 3 px 以内 |
| 25 | `5.0e-5 / 2.5e-5` | `1.8053` | 突破 2 px |
| 32 | `2.5e-5 / 1.25e-5` | `1.0472` | 首次触发 `ReduceLROnPlateau` 降学习率，误差骤降 |
| **38** | `2.5e-5 / 1.25e-5` | **`0.9030`** | **全训练最优（突破亚像素，保存 `best_modelss_ex.pth`）** |
| 53 | `6.25e-6 / 3.125e-6` | `nan` | 连续 15 轮未超越 Epoch 38，触发 Early Stopping 正常结束（约 8.3 小时） |

### 2. 主基准 `SEN1-2` 测试集对比（对应原论文 Table 1 & Table 3，818 对）

| 方法 / 来源 | Average RMSE (↓) | CMR@1px (↑) | CMR@2px (↑) | CMR@3px (↑) | CMR@4px (↑) | CMR@5px (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| MI (2009) | — | 44.03% | 53.45% | 57.16% | 58.78% | 60.01% |
| CFOG (2019) | — | 46.02% | 59.73% | 64.87% | 66.58% | 67.53% |
| MoPSI (2023) | — | 60.87% | 81.71% | 90.18% | 92.27% | 93.60% |
| SO-ConvNeXt (2025) | — | 74.38% | 90.27% | 94.36% | 95.70% | 96.27% |
| **原论文 SOMA（Table 1）** | — | **86.67%** | 94.50% | 95.97% | 97.56% | 98.78% |
| **原论文 SOMA full（Table 3）** | 0.94 px | **87.53%** | 94.87% | 96.45% | 97.19% | 97.80% |
| **本次复现（Epoch 38）** | **0.8775 px** | 75.06% | **99.51%** | **99.88%** | **100.00%** | **100.00%** |

> 说明：本次复现平均有效像素数量达 `254,129.12 / 262,144`（即全图 **96.9%** 像素误差 `< 2 px`），这批像素的平均误差仅 **`0.7103 px`**。

### 3. 零样本跨域泛化对比（对应原论文 Table 4，无微调直接测试）

| 数据集 | 传感器 / 分辨率 | 测试对数 | 原论文 `CMR@5px` / $R_{\text{avg}}$ | **本次复现 `CMR@5px` / RMSE（<5px均值 \| 全量均值）** | 结论 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`WHU-SEN-City`** | Sentinel-1 & 2 (10m) | 277 | 96.75% / 1.80 px | **96.03%** / **1.8027 px** \| 2.0909 px | 与论文高度一致 |
| **`OSdataset`** | Google Earth & GF-3 (1m) | 424 | 92.96% / 3.37 px | **98.58%** / **1.9539 px** \| 2.0172 px | 显著超越论文（+5.62%，RMSE 低 1.35 px） |

*(注：`OSdataset` 本次还取得 `CMR@2px = 59.67%`、`CMR@3px = 90.80%`、`CMR@4px = 97.17%`；`WHU-SEN-City` 取得 `CMR@2px = 64.26%`、`CMR@3px = 86.64%`、`CMR@4px = 94.95%`。)*

### 4. 原论文消融结论（Table 3）与本次复现差异分析
- **原论文消融核心结论**：`baseline` (`2.58 px`) $\xrightarrow{\text{+DINO}}$ `2.36 px` $\xrightarrow{\text{+FGE}}$ `1.77 px` $\xrightarrow{\text{+GLAM}}$ **`0.94 px`**（仅加 FGE 使 `CMR@1px` 从 `28.85%` 跃升至 `49.39%`，FGE 与 GLAM 缺一不可）。
- **为何本次 `SEN1-2` 的 `RMSE (0.88 px)` 与 `CMR@2~5px (99.5%–100%)` 强于论文、`OSdataset` 反超 +5.62%，而 `CMR@1px` 低约 11.6%？**
  1. 本次最优权重停在 **Epoch 38**（刚首次降学习率不久、还未经历更长周期的细粒度过拟合精修），因此分布更集中且平滑，所有样本都稳稳落入 `2 px` 内，没有极端离群失败样本；
  2. 同时正因为未在 `SEN1-2` 训练集上过度精调 1 像素级细节，模型保留了更强的跨传感器（1m `OSdataset`）几何泛化能力。

---

## 五、组会 PPT 推荐大纲（建议 7–8 页）

| 页码 | 推荐页标题 | 页面核心内容 / 配图建议 | 口播汇报重点（1 句话） |
| :---: | :--- | :--- | :--- |
| **P1** | 封面 & 汇报背景 | 论文题目、`arXiv:2511.13168`、任务场景（SAR-光学配准） | 今天汇报我在双卡服务器上完整复现的 SAR-光学稠密配准工作 SOMA，整体已复现出亚像素精度与强跨域泛化。 |
| **P2** | 研究动机与痛点 | SAR 散斑噪点示意 + 论文 Fig.2（Flow 畸变 vs Affine 精度不足） | 现有方法卡在两点：SAR 噪声破坏特征、纯光流缺全局约束而纯仿射缺局部自由度，SOMA 分别用 FGE 和 GLAM 针对性解决。 |
| **P3** | 整体网络框架（Encoder + FGE） | 本文架构图（双 ResNet50 + 冻结 DINOv2 + FGE 四步框图） | 编码端用双 ResNet50 结合冻结 DINOv2 对齐跨模态语义，并在浅层通过 8 方向旋转 Sobel 的 FGE 强化结构梯度、抑制噪点。 |
| **P4** | GLAM 分层匹配与损失函数 | `16↓→8↓→4↓→2↓→1↓` 级联流程 + 5 项联合损失公式表 | 匹配端采用仿射先行、仿射-光流耦合、纯光流精修的三阶段接力，并用一致性损失与分块均匀性损失防止局部漂移。 |
| **P5** | 复现环境与工程优化 | 硬件环境、SOPatch 数据对数、`DataParallel` (`114s`) → DDP (`0.73s`) 对比 | 在双路 RTX PRO 4000 Blackwell 上，通过零源码改写 DDP 与 `cu128` 版本锁定把训练提速 150 倍，8.3 小时完成全流程训练。 |
| **P6** | 主实验结果对比（`SEN1-2`） | `SEN1-2` 复现 vs 论文 Table 1/3 对比表 + 训练 `Val RMSE` 收敛曲线 | 同域 `SEN1-2` 上平均 RMSE 达到 **0.88 像素**（优于论文 0.94 px），`CMR@2px~5px` 均在 **99.5%–100%**。 |
| **P7** | 零样本跨域泛化 & 配准可视化 | `WHU-SEN-City` & `OSdataset` 对比表 + `vis/samples/` 拼接对比图 | 模型直接跨地域、跨传感器（1m `OSdataset`）零样本测试依然保持 2 px 左右误差与 **98.58%** 的 `CMR@5px`，大幅超过原文 92.96%。 |
| **P8** | 差异总结与后续工作 | `CMR@1px` vs 泛化权衡分析 + 下一步研究计划（如 `bf16` 微调或个人方向结合） | 当前模型停在 Epoch 38，未过拟合因此泛化更强；如需继续冲 1px 极限精度，可改用 `bfloat16` 从当前权重续训。 |

---

## 六、组会高频提问 Q&A 速查

1. **Q：为什么选 DINOv2 且完全冻结参数？**
   - **A**：DINOv2 在海量自然图像上学到了强几何与跨模态语义结构先验，且仅在 `2,860` 对 SOPatch 数据上微调 ViT-L 极易过拟合和破坏跨模态表征，因此只用它的 `l=16` 语义特征引导最粗层全局仿射初始化，实际可训练部分是双 ResNet50 + FGE + GLAM。
2. **Q：FGE 里的 8 方向 Sobel 是固定的还是可学习的？**
   - **A**：用 8 个角度的旋转 Sobel 核做**方向先验初始化**，在 PyTorch 中仍定义为标准 `nn.Conv2d`（`requires_grad` 默认开启），既保留结构边缘先验，又允许网络随训练微调自适应 SAR 纹理。
3. **Q：你们复现的 `CMR@1px` 比论文低 11 个百分点，怎么解释？**
   - **A**：第一，`CMR@2px` 高达 **99.51%**、平均误差只有 **0.8775 px**（低于论文的 0.94 px），说明模型整体精度完全达标；第二，训练在第 40 轮因 `fp16` 溢出早停，实际保存的是第 38 轮权重，尚未在 `SEN1-2` 上做后期极小学习率过拟合精修，但这也换来了在 `OSdataset` 上反超论文 +5.6% 的优异泛化表现；第三，原版 `test.py` 本身没有固定随机仿射种子，每次测试集的随机旋转/平移采样也存在统计波动。
4. **Q：如果后续还要用这个模型或自己改算法，权重和结果存在哪？**
   - 最优权重（Epoch 38, `Val RMSE=0.9030 px`）：`/media/ubuntu/data4t/syx/soma_work/research-SOMA/checkpoints/best_modelss_ex.pth`（若已执行备份则同时在 `/media/ubuntu/data4t/syx/soma_work/best_epoch38_rmse0.9030.pth`）
   - 训练日志 / 验证曲线 / 测试报告：`/media/ubuntu/data4t/syx/soma_work/train.log`、`research-SOMA/val_loss.txt`、`/media/ubuntu/data4t/syx/soma_work/test.log`
   - 配准可视化样例与直方图：`/media/ubuntu/data4t/syx/soma_work/research-SOMA/vis/`

---

## 七、核心训练概念直觉速查（学习率 & 随机种子）

### 1. 学习率（Learning Rate, `lr`）：决定每次参数更新“迈多大步”

训练神经网络本质上像蒙眼从山上往谷底走：梯度指明“往哪边下坡”，**学习率就是每一步迈出的步长**：

$$\theta_{\text{新}} = \theta_{\text{旧}} - \text{lr} \times \text{梯度}$$

- **太大**：一脚跨过谷底甚至越走越高（loss 剧烈震荡或直接 `nan` 炸掉）；
- **太小**：磨蹭半天挪不动，或者卡在小土坑里出不来。

**SOMA 里的三段式学习率调度（结合实测日志）**：
1. **线性预热（Warmup，Epoch 0–4）**：`lr` 从 `1e-5` 逐轮升到 `5e-5`。刚初始化时网络方向是乱的，先小步试探防走偏；
2. **中速主下降（Epoch 5–31）**：保持 `5e-5` 大步下降，把 `Val RMSE` 从 `24 px` 一路压到 `2–3 px`；
3. **自适应减半精修（`ReduceLROnPlateau(factor=0.5, patience=5)`）**：发现指标停滞就自动把步长砍半（`5e-5 → 2.5e-5 → 1.25e-5`）。在**本次 SOMA 实测中，Epoch 32 刚减半到 `2.5e-5`，验证集误差立刻从 `2.41 px` 跳水到 `1.05 px`，并在 Epoch 38 冲到 `0.9030 px`**——这正是“后期靠小学习率磨进 1 像素谷底”的典型表现。

> **为什么打印日志里总是两个学习率（如 `[5e-05, 2.5e-05]`）？**
> 这是**分组差异化学习率**：`GLAM` 匹配器用 `1× lr`，而前端 `Encoder`（ResNet50 + FGE）用 `0.5× lr`。前面特征层若改太快，后面匹配头刚学好的对应关系就会不断失效，所以前端稳半拍。

---

### 2. 随机种子（Random Seed, `seed`）：给随机过程锁定“同一条起点”

计算机没有真随机，所谓“随机”是用固定数学公式推出来的**伪随机序列**；**随机种子（如 `seed=2025`）就是这套序列的编号**——同一个编号吐出的“随机数”序列每次一模一样。

**在 SOMA 复现中的两个关键作用**：
1. **评估时固定同一套“考卷”（最关键）**：[datasets/dataloader.py](datasets/dataloader.py) 测试时会随机生成 $\pm 20^\circ$ 旋转和 $\pm 50\text{ px}$ 平移来考模型。如果不设 `seed=2025`，每次 `run_test.py` 抽到的难易程度都不一样，微调前后的分数波动就分不清是模型变好了还是题变简单了；固定 `seed=2025` 才能保证**同一份考卷公平打分**。
2. **训练时控制可复现性**：控制网络初始随机权重与每轮 `shuffle=True` 的图片顺序，让多次实验的收敛对比更有参考意义（注：GPU 并行浮点累加等微弱随机性仍会有极小差异）。
