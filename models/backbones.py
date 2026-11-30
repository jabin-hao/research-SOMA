"""
================================================================================
SOMA 骨干网络与特征去冗余基础组件（ResNet50 & SCConv: SRU/CRU）
================================================================================
包含：
  1. ResNet50：多尺度 CNN 特征提取器，输出下采样倍率 {1, 2, 4, 8, (16, 32)} 的特征金字塔；
  2. SRU（Spatial Reconstruction Unit，空间重建单元）：基于 GroupNorm 权重分离并重构空间特征，抑制斑点噪点；
  3. CRU（Channel Reconstruction Unit，通道重建单元）：分割-变换-融合结构，消除通道冗余；
  4. SC：串联 SRU 与 CRU，用于 FGE 特征梯度增强器的第一步去冗余降噪。
================================================================================
"""
from typing import Optional, Union
import torch
from torch import device
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
import gc
from models.utils import get_autocast_params


class ResNet50(nn.Module):
    """多尺度 ResNet50 特征提取骨干（支持早退 early_exit 只提取至 1/8 尺度）。"""

    def __init__(self, pretrained=False, high_res=False, weights=None,
                 dilation=None, freeze_bn=True, anti_aliased=False, early_exit=False, amp=False, amp_dtype=torch.float16) -> None:
        # 1. 调用父类 nn.Module 的初始化方法，必须放在自定义网络 __init__ 的第一行
        super().__init__()
        # 2. 默认不在 layer2/3/4 中用空洞卷积替换步长下采样（保持标准的 1/2 逐级下采样）
        if dilation is None:
            dilation = [False, False, False]
        # 3. 预留抗锯齿下采样分支（当前代码未启用，直接走 else 分支）
        if anti_aliased:
            pass
        else:
            # 4. 从 torchvision.models 加载 ResNet50（新版 PyTorch 用 weights 参数，旧版用 pretrained 参数）
            if weights is not None:
                self.net = tvm.resnet50(weights=weights, replace_stride_with_dilation=dilation)
            else:
                self.net = tvm.resnet50(pretrained=pretrained, replace_stride_with_dilation=dilation)
        # 5. 保存配置属性供后续 forward / train 使用
        self.high_res = high_res      # 预留高分辨率标志位
        self.freeze_bn = freeze_bn    # 是否在训练时冻结 BatchNorm 统计量（小 batch_size 下更稳定）
        self.early_exit = early_exit  # 若为 True，提取到 stride=8 (layer2) 即返回，省去深层计算
        self.amp = amp                # 是否启用自动混合精度（AMP）
        self.amp_dtype = amp_dtype    # 混合精度计算数据类型（默认 float16）

    def forward(self, x, **kwargs):
        # 1. 根据输入张量所在设备（CPU/GPU）获取自动混合精度上下文参数
        autocast_device, autocast_enabled, autocast_dtype = get_autocast_params(x.device, self.amp, self.amp_dtype)
        # 2. 在 autocast 上下文中执行前向传播，自动用半精度加速卷积并省显存
        with torch.autocast(autocast_device, enabled=autocast_enabled, dtype=autocast_dtype):
            net = self.net
            feats = {1: x}          # l=1: 保存原始输入图像 [B, 3, H, W]
            x = net.conv1(x)        # 7x7 卷积，stride=2，空间分辨率减半（64 通道）
            x = net.bn1(x)          # 批归一化
            x = net.relu(x)         # ReLU 激活
            feats[2] = x            # l=2: 保存 1/2 下采样特征 [B, 64, H/2, W/2]
            x = net.maxpool(x)      # 3x3 最大池化，stride=2，分辨率再减半至 1/4
            x = net.layer1(x)       # ResNet 第 1 阶段残差块组（输出 256 通道）
            feats[4] = x            # l=4: 保存 1/4 下采样特征 [B, 256, H/4, W/4]
            x = net.layer2(x)       # ResNet 第 2 阶段残差块组，stride=2（输出 512 通道）
            feats[8] = x            # l=8: 保存 1/8 下采样特征 [B, 512, H/8, W/8]
            if self.early_exit:     # 若开启早退，直接返回 {1, 2, 4, 8} 四层特征
                return feats
            x = net.layer3(x)       # ResNet 第 3 阶段残差块组，stride=2（输出 1024 通道）
            feats[16] = x           # l=16: 保存 1/16 下采样特征 [B, 1024, H/16, W/16]
            x = net.layer4(x)       # ResNet 第 4 阶段残差块组，stride=2（输出 2048 通道）
            feats[32] = x           # l=32: 保存 1/32 下采样特征 [B, 2048, H/32, W/32]
            return feats            # 返回多尺度特征字典

    def train(self, mode=True):
        # 1. 先按 PyTorch 默认行为切换模型训练/评估模式
        super().train(mode)
        # 2. 若开启 freeze_bn，遍历所有子模块，强制 BatchNorm2d 保持 eval() 模式（固定均值方差，不随小 batch 波动）
        if self.freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
                pass


class SRU(nn.Module):
    """空间重建单元（Spatial Reconstruction Unit，出自 SCConv CVPR 2023）：抑制空间噪声与冗余。"""

    def __init__(
            self,
            channels: int,
            group_num: int = 4,
            gate_threshold: float = 0.5,
    ):
        super(SRU, self).__init__()
        self.gn = nn.GroupNorm(group_num, channels)
        self.gate_threshold = gate_threshold
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor):
        gn_x = self.gn(x)
        # 用 GroupNorm 的可学习缩放权重衡量各通道/空间位置的信息丰富度
        w = (self.gn.weight / torch.sum(self.gn.weight)).view(1, -1, 1, 1)
        w = self.sigmoid(w * gn_x)
        # 分离出“高信息量结构特征”与“低信息量冗余/噪声特征”
        infor_mask = w >= self.gate_threshold
        less_infor_maks = w < self.gate_threshold
        x1 = infor_mask * gn_x
        x2 = less_infor_maks * gn_x
        # 交叉重构：拆半交叉相加，用强特征补强弱特征、压制孤立噪点
        x11, x12 = torch.split(x1, x1.size(1) // 2, dim=1)
        x21, x22 = torch.split(x2, x2.size(1) // 2, dim=1)
        out = torch.cat([x11 + x22, x12 + x21], dim=1)
        return out


class CRU(nn.Module):
    """通道重建单元（Channel Reconstruction Unit，出自 SCConv CVPR 2023）：减少通道维度冗余。"""

    def __init__(
            self,
            channels: int,
            alpha: float = 0.5,
            squeeze_ratio: int = 2,
            groups: int = 2,
            stride: int = 1,
    ):
        super(CRU, self).__init__()
        self.upper_channel = int(channels * alpha)
        self.low_channel = channels - self.upper_channel
        s_up_c, s_low_c = self.upper_channel // squeeze_ratio, self.low_channel // squeeze_ratio
        # 上下两路先各自 1x1 卷积压缩通道
        self.squeeze_up = nn.Conv2d(self.upper_channel, s_up_c, 1, stride=stride, bias=False)
        self.squeeze_low = nn.Conv2d(self.low_channel, s_low_c, 1, stride=stride, bias=False)

        # 上支路（主信息）：分组卷积 GWC + 逐点卷积 PWC 提炼高级特征
        self.gwc = nn.Conv2d(s_up_c, channels, 3, stride=1, padding=1, groups=groups)
        self.pwc1 = nn.Conv2d(s_up_c, channels, 1, bias=False)

        # 下支路（补充信息）：仅用轻量 1x1 卷积保留浅层细节
        self.pwc2 = nn.Conv2d(s_low_c, channels - s_low_c, 1, bias=False)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor):
        # 1. 分割（Split）
        up, low = torch.split(x, [self.upper_channel, self.low_channel], dim=1)
        up, low = self.squeeze_up(up), self.squeeze_low(low)

        # 2. 差异化变换（Transform）
        y1 = self.gwc(up) + self.pwc1(up)
        y2 = torch.cat((low, self.pwc2(low)), dim=1)

        # 3. 自适应加权融合（Fuse）
        out = torch.cat((y1, y2), dim=1)
        out_s = self.softmax(self.gap(out))
        out = out * out_s
        out1, out2 = torch.split(out, out.size(1) // 2, dim=1)

        return out1 + out2


class SC(nn.Module):
    """空间-通道重建模块（串联 SRU + CRU），嵌入在 FGE 最前端执行去冗余降噪。"""

    def __init__(
            self,
            channels: int,
            group_num: int = 4,
            gate_threshold: int = 0.5,
            alpha: float = 0.5,
            squeeze_ratio: int = 2,
            groups: int = 2,
            stride: int = 1,
    ):
        super(SC, self).__init__()
        self.sru = SRU(channels, group_num, gate_threshold)
        self.cru = CRU(channels, alpha, squeeze_ratio, groups, stride)

    def forward(self, x: torch.Tensor):
        x = self.sru(x)
        x = self.cru(x)
        return x
