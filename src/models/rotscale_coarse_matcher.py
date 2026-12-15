"""
================================================================================
Direction A 旋转/尺度显式解耦粗匹配器（RotScaleCoarseMatcher）
================================================================================
解决原版 CoarseMatcher（直接通道拼接 + 全局平均池化回归 6 参数）对 >20° 旋转与
±10% 尺度缩放完全崩塌的几何缺陷：
  1. 将双模态粗特征投影至统一 L2 归一化语义空间；
  2. 计算全空间 4D 全局相关性，并施加双向 Dual-Softmax 抑制单向误匹配；
  3. 对每个空间网格位置计算软匹配目标坐标与双向置信度权重；
  4. 通过零 SVD、全程可微的 2D 加权 Procrustes 闭式解析解直接求得相似变换 (s, R(θ), t)；
  5. 以该相似矩阵预对齐目标特征，再用零初始化轻量残差头微调小量非刚性仿射残差。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.components import compose_theta


def analytic_weighted_procrustes_2d(src_pts, dst_pts, weights, scale_min=0.5, scale_max=2.0, eps=1e-6):
    """
    Closed-form, SVD-free differentiable 2D weighted similarity estimator.
    Solves dst_pts ~= s * R(theta) @ src_pts + t -> [B, 2, 3] homogeneous affine matrix.

    Args:
        src_pts: [B, N, 2] normalized (x, y) coordinates in target grid frame (feat1 / sar)
        dst_pts: [B, N, 2] matched normalized (x, y) coordinates in source frame (feat2 / opt)
        weights: [B, N] non-negative correspondence weights
    """
    w = weights.float().clamp(min=0.0)
    w_sum = w.sum(dim=1, keepdim=True).clamp(min=eps)  # [B, 1]
    w_norm = w / w_sum                                  # [B, N]

    src_mean = (w_norm.unsqueeze(-1) * src_pts).sum(dim=1, keepdim=True)  # [B, 1, 2]
    dst_mean = (w_norm.unsqueeze(-1) * dst_pts).sum(dim=1, keepdim=True)  # [B, 1, 2]

    src_c = src_pts - src_mean  # [B, N, 2]
    dst_c = dst_pts - dst_mean  # [B, N, 2]

    # Cross-covariance H = sum_i w_i * dst_c[i]^T * src_c[i] (maps src -> dst: dst = s*R*src)
    w_dst = w_norm.unsqueeze(-1) * dst_c
    h00 = (w_dst[..., 0] * src_c[..., 0]).sum(dim=1)
    h01 = (w_dst[..., 0] * src_c[..., 1]).sum(dim=1)
    h10 = (w_dst[..., 1] * src_c[..., 0]).sum(dim=1)
    h11 = (w_dst[..., 1] * src_c[..., 1]).sum(dim=1)

    # Optimal proper 2D rotation (det = +1) maximizes tr(R^T H) = (h00 + h11) cos + (h10 - h01) sin
    a = h00 + h11
    b = h10 - h01
    norm = torch.sqrt(a * a + b * b + eps * eps)
    cos_t = a / norm
    sin_t = b / norm

    # Optimal positive scale s = tr(R^T H) / sum_i w_i ||src_c[i]||^2
    src_var = (w_norm * (src_c * src_c).sum(dim=-1)).sum(dim=1).clamp(min=eps)
    scale = (norm / src_var).clamp(min=scale_min, max=scale_max)

    r00 = scale * cos_t
    r01 = -scale * sin_t
    r10 = scale * sin_t
    r11 = scale * cos_t

    sx = src_mean[:, 0, 0]
    sy = src_mean[:, 0, 1]
    dx = dst_mean[:, 0, 0]
    dy = dst_mean[:, 0, 1]

    tx = dx - (r00 * sx + r01 * sy)
    ty = dy - (r10 * sx + r11 * sy)

    row0 = torch.stack([r00, r01, tx], dim=-1)
    row1 = torch.stack([r10, r11, ty], dim=-1)
    return torch.stack([row0, row1], dim=1)  # [B, 2, 3]


class RotScaleCoarseMatcher(nn.Module):
    """Explicit rotation/scale decoupled global coarse matcher using Dual-Softmax + 2D Procrustes."""

    def __init__(self, in_channels=1024, corr_dim=256, temperature=0.1, scale_min=0.5, scale_max=2.0):
        super().__init__()
        self.temperature = float(temperature)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)

        self.proj_1 = nn.Sequential(
            nn.Conv2d(in_channels, corr_dim, kernel_size=1, bias=False),
            nn.GroupNorm(16, corr_dim),
            nn.GELU(),
            nn.Conv2d(corr_dim, corr_dim, kernel_size=3, padding=1),
        )
        self.proj_2 = nn.Sequential(
            nn.Conv2d(in_channels, corr_dim, kernel_size=1, bias=False),
            nn.GroupNorm(16, corr_dim),
            nn.GELU(),
            nn.Conv2d(corr_dim, corr_dim, kernel_size=3, padding=1),
        )

        # Zero-initialized residual head refines small shear/anisotropy after Procrustes warp
        self.res_head = nn.Sequential(
            nn.Conv2d(corr_dim * 2, 128, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 6),
        )
        nn.init.zeros_(self.res_head[-1].weight)
        nn.init.zeros_(self.res_head[-1].bias)
        self.return_aux = False

    @staticmethod
    def _normalized_coords(h, w, device, dtype):
        # Match F.affine_grid(..., align_corners=False) centers: -1 + 1/W .. 1 - 1/W
        xs = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, device=device, dtype=dtype)
        ys = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([grid_x, grid_y], dim=-1).reshape(-1, 2)  # [H*W, 2]
        return coords

    def forward(self, feat1, feat2):
        b, _, h1, w1 = feat1.shape
        _, _, h2, w2 = feat2.shape

        q1 = F.normalize(self.proj_1(feat1).float(), dim=1)  # [B, D, H1, W1]
        k2 = F.normalize(self.proj_2(feat2).float(), dim=1)  # [B, D, H2, W2]

        q1_flat = q1.flatten(2).transpose(1, 2)  # [B, N1, D]
        k2_flat = k2.flatten(2)                  # [B, D, N2]

        sim = torch.bmm(q1_flat, k2_flat) / max(self.temperature, 1e-4)  # [B, N1, N2]
        # Dual-Softmax: enforce reciprocal uniqueness between SAR and Optical patches
        prob_1to2 = F.softmax(sim, dim=-1)
        prob_2to1 = F.softmax(sim, dim=-2)
        corr_prob = prob_1to2 * prob_2to1

        src_pts = self._normalized_coords(h1, w1, feat1.device, torch.float32).unsqueeze(0).expand(b, -1, -1)
        dst_grid = self._normalized_coords(h2, w2, feat2.device, torch.float32).unsqueeze(0).expand(b, -1, -1)

        weights = corr_prob.sum(dim=-1)  # [B, N1], high when match is crisp & mutual
        corr_norm = corr_prob / weights.unsqueeze(-1).clamp(min=1e-8)
        dst_pts = torch.bmm(corr_norm, dst_grid)  # [B, N1, 2] reciprocal-weighted target location

        theta_sim = analytic_weighted_procrustes_2d(
            src_pts, dst_pts, weights,
            scale_min=self.scale_min,
            scale_max=self.scale_max,
        )

        # Pre-align k2 to q1 via theta_sim, then predict zero-centered small affine residual
        grid = F.affine_grid(theta_sim, size=(b, k2.size(1), h1, w1), align_corners=False)
        warped_k2 = F.grid_sample(k2, grid, align_corners=False)

        delta_res = self.res_head(torch.cat([q1, warped_k2], dim=1)).view(b, 2, 3)
        eye = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device=feat1.device, dtype=torch.float32)
        theta_res = eye.unsqueeze(0).expand(b, -1, -1) + 0.1 * delta_res
        theta_final = compose_theta(theta_sim, theta_res)

        if self.return_aux:
            corr_aux = {"sim": sim, "h1": h1, "w1": w1, "h2": h2, "w2": w2} if self.training else None
            return theta_final, theta_sim, corr_aux
        return theta_final
