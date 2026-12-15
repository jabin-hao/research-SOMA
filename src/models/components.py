"""
================================================================================
Direction A 自包含基础网络组件（ResNet50, SCConv, FGE, Deformable/TF/Refine Matchers）
================================================================================
完全保留与 Phase 1 Ep.9 Anchor Baseline 100% 兼容的参数命名，支持零冲突热启动，
同时消除旧版 deprecated `pretrained=` 警告与 `check_na(... exit())` 硬退出调用。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from torchvision.ops import DeformConv2d


class ResNet50(nn.Module):
    """Multi-scale ResNet50 backbone outputting strides {1, 2, 4, 8, 16, 32}."""

    def __init__(self, weights=None, dilation=None, freeze_bn=True, early_exit=False):
        super().__init__()
        if dilation is None:
            dilation = [False, False, False]
        self.net = tvm.resnet50(weights=weights, replace_stride_with_dilation=dilation)
        self.freeze_bn = bool(freeze_bn)
        self.early_exit = bool(early_exit)

    def forward(self, x):
        net = self.net
        feats = {1: x}
        x = net.conv1(x)
        x = net.bn1(x)
        x = net.relu(x)
        feats[2] = x
        x = net.maxpool(x)
        x = net.layer1(x)
        feats[4] = x
        x = net.layer2(x)
        feats[8] = x
        if self.early_exit:
            return feats
        x = net.layer3(x)
        feats[16] = x
        x = net.layer4(x)
        feats[32] = x
        return feats

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self


class SRU(nn.Module):
    """Spatial Reconstruction Unit (SCConv) suppressing SAR speckle and redundancy."""

    def __init__(self, channels: int, group_num: int = 4, gate_threshold: float = 0.5):
        super().__init__()
        self.gn = nn.GroupNorm(group_num, channels)
        self.gate_threshold = gate_threshold
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor):
        gn_x = self.gn(x)
        w = (self.gn.weight / torch.sum(self.gn.weight)).view(1, -1, 1, 1)
        w = self.sigmoid(w * gn_x)
        infor_mask = w >= self.gate_threshold
        less_infor_mask = w < self.gate_threshold
        x1 = infor_mask * gn_x
        x2 = less_infor_mask * gn_x
        x11, x12 = torch.split(x1, x1.size(1) // 2, dim=1)
        x21, x22 = torch.split(x2, x2.size(1) // 2, dim=1)
        return torch.cat([x11 + x22, x12 + x21], dim=1)


class CRU(nn.Module):
    """Channel Reconstruction Unit (SCConv) reducing channel redundancy."""

    def __init__(self, channels: int, alpha: float = 0.5, squeeze_ratio: int = 2, groups: int = 2, stride: int = 1):
        super().__init__()
        self.upper_channel = int(channels * alpha)
        self.low_channel = channels - self.upper_channel
        s_up_c = self.upper_channel // squeeze_ratio
        s_low_c = self.low_channel // squeeze_ratio
        self.squeeze_up = nn.Conv2d(self.upper_channel, s_up_c, 1, stride=stride, bias=False)
        self.squeeze_low = nn.Conv2d(self.low_channel, s_low_c, 1, stride=stride, bias=False)
        self.gwc = nn.Conv2d(s_up_c, channels, 3, stride=1, padding=1, groups=groups)
        self.pwc1 = nn.Conv2d(s_up_c, channels, 1, bias=False)
        self.pwc2 = nn.Conv2d(s_low_c, channels - s_low_c, 1, bias=False)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor):
        up, low = torch.split(x, [self.upper_channel, self.low_channel], dim=1)
        up, low = self.squeeze_up(up), self.squeeze_low(low)
        y1 = self.gwc(up) + self.pwc1(up)
        y2 = torch.cat((low, self.pwc2(low)), dim=1)
        out = torch.cat((y1, y2), dim=1)
        out = out * self.softmax(self.gap(out))
        out1, out2 = torch.split(out, out.size(1) // 2, dim=1)
        return out1 + out2


class SC(nn.Module):
    """Combined Spatial-Channel Reconstruction module."""

    def __init__(self, channels: int, group_num: int = 4, gate_threshold: float = 0.5):
        super().__init__()
        self.sru = SRU(channels, group_num, gate_threshold)
        self.cru = CRU(channels)

    def forward(self, x: torch.Tensor):
        return self.cru(self.sru(x))


class GradientFilter(nn.Module):
    """8-direction rotated Sobel gradient extractor."""

    def __init__(self, in_channels, branch_channels, num_directions=8, kernel_size=3):
        super().__init__()
        self.num_directions = num_directions
        self.branches = nn.ModuleList()
        angles = [0, 22.5, 45, 67.5, 90, 112.5, 135, 157.5][:num_directions]
        for angle in angles:
            branch = nn.Conv2d(
                in_channels, branch_channels, kernel_size=kernel_size, padding=kernel_size // 2, bias=False
            )
            weight = self._rotated_sobel(angle, in_channels, branch_channels, kernel_size)
            branch.weight.data.copy_(weight)
            self.branches.append(branch)
        self.fusion_conv = nn.Conv2d(branch_channels * num_directions, in_channels, kernel_size=1)
        self.norm = nn.BatchNorm2d(in_channels)

    @staticmethod
    def _rotated_sobel(angle, in_channels, out_channels, kernel_size):
        base = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32)
        theta = math.radians(angle)
        rotated = torch.zeros_like(base)
        center = kernel_size // 2
        for i in range(kernel_size):
            for j in range(kernel_size):
                x, y = j - center, i - center
                xi = int(round(x * math.cos(theta) - y * math.sin(theta))) + center
                yi = int(round(x * math.sin(theta) + y * math.cos(theta))) + center
                if 0 <= xi < kernel_size and 0 <= yi < kernel_size:
                    rotated[i, j] = base[yi, xi]
        return rotated.unsqueeze(0).unsqueeze(0).repeat(out_channels, in_channels, 1, 1)

    def forward(self, x):
        multi_grad = torch.cat([F.relu(branch(x)) for branch in self.branches], dim=1)
        return self.norm(self.fusion_conv(multi_grad))


class FGE(nn.Module):
    """Feature Gradient Enhancer (SC -> 8-dir Sobel -> CA/SA -> dilated conv + Gaussian)."""

    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels
        self.sc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            SC(in_channels),
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
        )
        self.md_gradient = GradientFilter(in_channels, branch_channels=in_channels // 2, num_directions=8)
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 8, in_channels, 1),
            nn.Sigmoid(),
        )
        self.spatial_att = nn.Sequential(nn.Conv2d(in_channels, 1, 1), nn.Sigmoid())
        self.dilated_conv = nn.ModuleList([
            nn.Conv2d(in_channels, in_channels, kernel_size=3, dilation=d, padding=d)
            for d in (1, 2, 3)
        ])
        self.fusion_multi_scale = nn.Conv2d(in_channels * 3, in_channels, kernel_size=1)
        self.norm = nn.InstanceNorm2d(in_channels, eps=1e-6)
        self.gaussian = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False)
        nn.init.normal_(self.gaussian.weight, mean=0.0, std=0.01)

    def forward(self, x):
        x = x.float()
        feat = self.sc(x) + x
        fused = feat + self.md_gradient(feat)
        att_feat = fused * self.channel_att(fused) * self.spatial_att(fused) + fused
        h, w = att_feat.shape[2:]
        ms_feats = [F.interpolate(conv(att_feat), size=(h, w), mode="bilinear", align_corners=False) for conv in self.dilated_conv]
        ms_fused = self.fusion_multi_scale(torch.cat(ms_feats, dim=1))
        return self.gaussian(self.norm(ms_fused)) + att_feat


class ChannelReducer(nn.Module):
    """1x1 convolution + BN + ReLU channel compressor."""

    def __init__(self, in_channels, out_channels=256):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.reduce(x)


class CoarseMatcher(nn.Module):
    """Legacy Stage-I coarse affine regressor kept for ablation comparison."""

    def __init__(self, in_channels):
        super().__init__()
        self.regressor = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 6),
        )

    def forward(self, feat1, feat2):
        return self.regressor(torch.cat([feat1, feat2], dim=1)).view(-1, 2, 3)


def compose_theta(theta, delta_theta):
    """Compose two [B, 2, 3] homogeneous affine transforms: composed = delta_theta @ theta."""
    b = theta.shape[0]
    ones = torch.tensor([0.0, 0.0, 1.0], dtype=theta.dtype, device=theta.device).view(1, 1, 3).expand(b, 1, 3)
    theta_h = torch.cat([theta, ones], dim=1)
    delta_h = torch.cat([delta_theta, ones], dim=1)
    return torch.bmm(delta_h, theta_h)[:, :2, :]


class DeformableBlock(nn.Module):
    """Offset prediction conv + DeformConv2d."""

    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.offset_conv = nn.Conv2d(in_channels, 2 * kernel_size * kernel_size, kernel_size=3, padding=1)
        self.defconv = DeformConv2d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2)

    def forward(self, x):
        return self.defconv(x, self.offset_conv(x))


class RegressEncoder(nn.Module):
    """Shared deformable regression backbone for TFMatcher and RefineMatcher."""

    def __init__(self, in_channels):
        super().__init__()
        self.stage1 = self._make_block(in_channels, 128, kernel_size=3)
        self.stage2 = self._make_block(128, 128, kernel_size=3)
        self.stage5 = self._make_block(128, 64, kernel_size=3)

    @staticmethod
    def _make_block(in_ch, out_ch, kernel_size):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.LeakyReLU(0.2, inplace=True),
            DeformableBlock(out_ch, out_ch, kernel_size=3),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.stage5(self.stage2(self.stage1(x)))


class TFMatcher(nn.Module):
    """Stage-II coupled affine delta + local flow matcher (l=8, 4)."""

    def __init__(self, in_channels):
        super().__init__()
        self.encoder = RegressEncoder(in_channels * 2)
        self.theta_decoder = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 6),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.flow_decoder = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 2, kernel_size=3, padding=1),
        )

    def forward(self, feat1, feat2, theta):
        b, _, h, w = feat2.shape
        grid = F.affine_grid(theta, size=(b, feat2.size(1), h, w), align_corners=False)
        warped_feat2 = F.grid_sample(feat2, grid, align_corners=False)
        encoded = self.encoder(torch.cat([feat1, warped_feat2], dim=1))
        return self.theta_decoder(encoded).view(b, 2, 3), self.flow_decoder(encoded)


class RefineMatcher(nn.Module):
    """Stage-III pixel residual flow + certainty refinement matcher (l=2, 1)."""

    def __init__(self, in_channels, use_certainty=True, concat_logits=True):
        super().__init__()
        self.use_certainty = use_certainty
        self.concat_logits = concat_logits
        self.disp_emb = nn.Conv2d(2, 16, 1)
        self.in_dim = in_channels * 2 + 16 + (1 if concat_logits else 0)
        self.encoder = RegressEncoder(in_channels=self.in_dim)
        self.out_conv = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
        )

    def forward(self, x_feat, y_feat, flow, logits=None):
        b, _, h, w = x_feat.shape
        if flow.shape[2:] != (h, w):
            flow = F.interpolate(flow, size=(h, w), mode="bilinear", align_corners=False)
        if self.concat_logits and logits is not None and logits.shape[2:] != (h, w):
            logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)

        norm_flow = torch.stack([flow[:, 0] / ((w - 1) / 2), flow[:, 1] / ((h - 1) / 2)], dim=1)
        grid = torch.stack(torch.meshgrid(
            torch.linspace(-1 + 1 / h, 1 - 1 / h, h, device=x_feat.device),
            torch.linspace(-1 + 1 / w, 1 - 1 / w, w, device=x_feat.device),
            indexing="ij",
        ), dim=0).unsqueeze(0).expand(b, -1, -1, -1)
        warped_y = F.grid_sample(y_feat, (norm_flow + grid).permute(0, 2, 3, 1), align_corners=False)

        features = [x_feat, warped_y, self.disp_emb(flow)]
        if self.concat_logits and logits is not None:
            features.append(logits)
        out = self.out_conv(self.encoder(torch.cat(features, dim=1)))
        return out[:, :2], out[:, 2:3]
