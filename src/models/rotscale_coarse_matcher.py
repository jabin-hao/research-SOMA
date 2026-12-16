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
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.components import compose_theta


def _apply_2d_rope(x, h, w):
    """Apply resolution-agnostic 2D Rotary Position Embeddings on [B, heads, H*W, head_dim]."""
    head_dim = x.shape[-1]
    d_half = (head_dim // 4) * 2
    if d_half <= 0:
        return x

    device = x.device
    dtype = x.dtype
    n_freqs = d_half // 2
    freqs = (2.0 ** torch.linspace(0.0, 3.0, n_freqs, device=device, dtype=torch.float32)) * math.pi

    xs = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, device=device, dtype=torch.float32)
    ys = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gx = gx.reshape(-1, 1) * freqs.view(1, -1)  # [N, n_freqs]
    gy = gy.reshape(-1, 1) * freqs.view(1, -1)  # [N, n_freqs]

    cos_x, sin_x = gx.cos().to(dtype), gx.sin().to(dtype)
    cos_y, sin_y = gy.cos().to(dtype), gy.sin().to(dtype)

    x_part = x[..., :d_half]
    y_part = x[..., d_half : 2 * d_half]
    rest = x[..., 2 * d_half :]

    def _rot(t, c, s):
        t0 = t[..., 0::2]
        t1 = t[..., 1::2]
        out0 = t0 * c.unsqueeze(0).unsqueeze(0) - t1 * s.unsqueeze(0).unsqueeze(0)
        out1 = t0 * s.unsqueeze(0).unsqueeze(0) + t1 * c.unsqueeze(0).unsqueeze(0)
        return torch.stack([out0, out1], dim=-1).flatten(-2)

    out_x = _rot(x_part, cos_x, sin_x)
    out_y = _rot(y_part, cos_y, sin_y)
    return torch.cat([out_x, out_y, rest], dim=-1) if rest.shape[-1] > 0 else torch.cat([out_x, out_y], dim=-1)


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


class CoarseCrossAttnBlock(nn.Module):
    """2D-RoPE Self-Attn + Content-Only Cross-Attn + 3x3 DWConv Mix-FFN over coarse tokens."""

    def __init__(self, dim=256, num_heads=8, mlp_ratio=2.0):
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = dim // self.num_heads

        self.norm_self = nn.LayerNorm(dim)
        self.self_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.self_proj = nn.Linear(dim, dim, bias=False)

        self.norm_cross_q = nn.LayerNorm(dim)
        self.norm_cross_kv = nn.LayerNorm(dim)
        self.cross_q = nn.Linear(dim, dim, bias=False)
        self.cross_kv = nn.Linear(dim, dim * 2, bias=False)
        self.cross_proj = nn.Linear(dim, dim, bias=False)

        hidden_dim = int(dim * mlp_ratio)
        self.norm_ffn = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.dwconv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def _mh_self_attn(self, x, h, w):
        b, n, c = x.shape
        qkv = self.self_qkv(self.norm_self(x)).view(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q = _apply_2d_rope(q, h, w)
        k = _apply_2d_rope(k, h, w)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, n, c)
        return x + self.self_proj(out)

    def _mh_cross_attn(self, q_tokens, kv_tokens):
        b, nq, c = q_tokens.shape
        nkv = kv_tokens.shape[1]
        q = self.cross_q(self.norm_cross_q(q_tokens)).view(b, nq, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.cross_kv(self.norm_cross_kv(kv_tokens)).view(b, nkv, 2, self.num_heads, self.head_dim)
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, nq, c)
        return q_tokens + self.cross_proj(out)

    def _mix_ffn(self, x, h, w):
        b = x.shape[0]
        y = self.fc1(self.norm_ffn(x)).transpose(1, 2).view(b, -1, h, w)
        y = self.act(self.dwconv(y)).flatten(2).transpose(1, 2)
        return x + self.fc2(y)

    def forward(self, t1, t2, h1, w1, h2, w2):
        t1 = self._mh_self_attn(t1, h1, w1)
        t2 = self._mh_self_attn(t2, h2, w2)
        t1_c = self._mh_cross_attn(t1, t2)
        t2_c = self._mh_cross_attn(t2, t1)
        t1 = self._mix_ffn(t1_c, h1, w1)
        t2 = self._mix_ffn(t2_c, h2, w2)
        return t1, t2


class RotScaleCoarseMatcher(nn.Module):
    """Explicit rotation/scale decoupled global coarse matcher using Self/Cross Attn + Dual-Softmax + 2D Procrustes."""

    def __init__(
        self,
        in_channels=1024,
        corr_dim=256,
        temperature=0.1,
        scale_min=0.5,
        scale_max=2.0,
        num_attn_layers=2,
        use_res_head=False,
    ):
        super().__init__()
        self.temperature = float(temperature)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.use_res_head = bool(use_res_head)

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

        self.attn_blocks = nn.ModuleList(
            [CoarseCrossAttnBlock(corr_dim, num_heads=8, mlp_ratio=2.0) for _ in range(int(num_attn_layers))]
        )

        self.res_head = None
        if self.use_res_head:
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

    def forward(self, feat1, feat2, valid_mask_1=None):
        b, _, h1, w1 = feat1.shape
        _, _, h2, w2 = feat2.shape

        f1 = self.proj_1(feat1).float()  # [B, D, H1, W1]
        f2 = self.proj_2(feat2).float()  # [B, D, H2, W2]

        t1 = f1.flatten(2).transpose(1, 2)  # [B, N1, D]
        t2 = f2.flatten(2).transpose(1, 2)  # [B, N2, D]
        for block in self.attn_blocks:
            t1, t2 = block(t1, t2, h1, w1, h2, w2)

        q1_flat = F.normalize(t1, dim=-1)                  # [B, N1, D]
        k2_flat = F.normalize(t2, dim=-1).transpose(1, 2)  # [B, D, N2]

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

        if valid_mask_1 is not None:
            vm = valid_mask_1.to(device=weights.device, dtype=weights.dtype)
            use_vm = vm.sum(dim=1, keepdim=True) >= 4.0
            eff_mask = torch.where(use_vm, vm, torch.ones_like(vm))
            weights = weights * eff_mask

        theta_sim = analytic_weighted_procrustes_2d(
            src_pts, dst_pts, weights,
            scale_min=self.scale_min,
            scale_max=self.scale_max,
        )

        if self.res_head is not None:
            q1_map = q1_flat.transpose(1, 2).view(b, -1, h1, w1)
            k2_map = F.normalize(t2, dim=-1).transpose(1, 2).view(b, -1, h2, w2)
            grid = F.affine_grid(theta_sim, size=(b, k2_map.size(1), h1, w1), align_corners=False)
            warped_k2 = F.grid_sample(k2_map, grid, align_corners=False)
            delta_res = self.res_head(torch.cat([q1_map, warped_k2], dim=1)).view(b, 2, 3)
            eye = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device=feat1.device, dtype=torch.float32)
            theta_res = eye.unsqueeze(0).expand(b, -1, -1) + 0.1 * delta_res
            theta_final = compose_theta(theta_sim, theta_res)
        else:
            theta_final = theta_sim

        if self.return_aux:
            corr_aux = {"sim": sim, "h1": h1, "w1": w1, "h2": h2, "w2": w2} if self.training else None
            return theta_final, theta_sim, corr_aux
        return theta_final
