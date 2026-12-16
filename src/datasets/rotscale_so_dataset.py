"""
================================================================================
Direction A 可配置旋转/尺度 SAR-Optical 数据集（零源码修改外部扩展）
================================================================================
扩展自原版 SODataset 的变换口径：
  - 支持任意正方形分辨率 image_size（256 本地冒烟 / 512 正式训练评测）；
  - 支持可控最大旋转角 max_rot_deg (±20°/±45°/±90°)、最大平移 max_trans_px 与缩放区间 [scale_min, scale_max]；
  - 除逐像素真值位移场 warp [H, W, 2] 与 OpenCV M [2, 3] 外，精确换算与 PyTorch
    F.affine_grid(..., align_corners=False) 完全对齐的归一化 2x3 仿射真值 theta_gt；
  - 提供 SyntheticRotScaleDataset 供无本地数据集时在 4 GB 显卡跑离线冒烟测试。
"""
import os
import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms


def pixel_affine_to_normalized_theta(M_inv, height, width):
    """Convert pixel-space 2x3 M_inv (sar -> opt) into align_corners=False normalized theta [2, 3]."""
    A_N = np.array([
        [width / 2.0, 0.0, (width - 1.0) / 2.0],
        [0.0, height / 2.0, (height - 1.0) / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    A_N_inv = np.array([
        [2.0 / width, 0.0, 1.0 / width - 1.0],
        [0.0, 2.0 / height, 1.0 / height - 1.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    M_inv_h = np.vstack([np.asarray(M_inv, dtype=np.float64), [0.0, 0.0, 1.0]])
    theta_h = A_N_inv @ M_inv_h @ A_N
    return torch.from_numpy(theta_h[:2, :].astype(np.float32))


def compute_flow_and_theta(height, width, M):
    """Compute exact dense pixel displacement field [H, W, 2] and normalized theta_gt [2, 3]."""
    M_inv = cv2.invertAffineTransform(M)
    coords = np.stack(np.meshgrid(np.arange(width), np.arange(height)), axis=-1)
    coords_homo = np.concatenate([coords, np.ones((*coords.shape[:2], 1), dtype=np.float32)], axis=-1)
    new_coords = np.einsum("ij,hwj->hwi", M_inv, coords_homo)
    flow = new_coords - coords.astype(np.float32)
    flow_tensor = torch.tensor(flow, dtype=torch.float32)
    theta_gt = pixel_affine_to_normalized_theta(M_inv, height, width)
    return flow_tensor, theta_gt


def apply_affine_pair(
    sar_img,
    max_rot_deg=20.0,
    max_trans_px=50.0,
    scale_min=1.0,
    scale_max=1.0,
    border_mode="constant",
):
    """Apply random similarity transform (angle, tx, ty, scale) to PIL image sar_img."""
    img_np = np.array(sar_img)
    h, w = img_np.shape[:2]

    angle = np.random.uniform(-float(max_rot_deg), float(max_rot_deg))
    tx = np.random.uniform(-float(max_trans_px), float(max_trans_px))
    ty = np.random.uniform(-float(max_trans_px), float(max_trans_px))
    scale = np.random.uniform(float(scale_min), float(scale_max))

    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, scale)
    M[:, 2] += [tx, ty]

    flow, theta_gt = compute_flow_and_theta(h, w, M)
    cv_border = cv2.BORDER_REFLECT_101 if str(border_mode).lower() == "reflect" else cv2.BORDER_CONSTANT
    transformed_np = cv2.warpAffine(img_np, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv_border)
    return Image.fromarray(transformed_np), flow, M, theta_gt


class RotScaleSODataset(Dataset):
    """Real SOPatch dataset with configurable resolution, rotation range, and scale range."""

    def __init__(
        self,
        root,
        split="train",
        dataset_folder=None,
        image_size=512,
        apply_transform=True,
        max_rot_deg=20.0,
        max_trans_px=50.0,
        scale_min=1.0,
        scale_max=1.0,
        border_mode="constant",
        easy_mix_prob=0.0,
        easy_max_rot_deg=20.0,
        easy_max_trans_px=50.0,
        easy_scale_min=1.0,
        easy_scale_max=1.0,
    ):
        self.image_size = int(image_size)
        self.apply_transform = bool(apply_transform)
        self.max_rot_deg = float(max_rot_deg)
        self.max_trans_px = float(max_trans_px)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.border_mode = str(border_mode)
        self.easy_mix_prob = float(easy_mix_prob)
        self.easy_max_rot_deg = float(easy_max_rot_deg)
        self.easy_max_trans_px = float(easy_max_trans_px)
        self.easy_scale_min = float(easy_scale_min)
        self.easy_scale_max = float(easy_scale_max)
        self.to_tensor = transforms.ToTensor()

        dataset_folders = ["OSdataset", "WHU-SEN-City", "SEN1-2"] if dataset_folder is None else list(dataset_folder)
        self.pairs = []
        for ds in dataset_folders:
            sar_dir = os.path.join(root, ds, split, "sar")
            opt_dir = os.path.join(root, ds, split, "opt")
            if not os.path.isdir(sar_dir) or not os.path.isdir(opt_dir):
                continue
            for fn in sorted(os.listdir(sar_dir)):
                sar_path = os.path.join(sar_dir, fn)
                if ds == "GFGE" and fn.startswith("sar"):
                    opt_path = os.path.join(opt_dir, fn.replace("sar", "opt", 1))
                else:
                    opt_path = os.path.join(opt_dir, fn)
                if os.path.isfile(sar_path) and os.path.isfile(opt_path):
                    self.pairs.append((sar_path, opt_path))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        sar_path, opt_path = self.pairs[index]
        sar_orig = Image.open(sar_path).convert("RGB")
        opt_orig = Image.open(opt_path).convert("RGB")

        if sar_orig.size != (self.image_size, self.image_size):
            sar_orig = sar_orig.resize((self.image_size, self.image_size), Image.BILINEAR)
        if opt_orig.size != (self.image_size, self.image_size):
            opt_orig = opt_orig.resize((self.image_size, self.image_size), Image.BILINEAR)

        out = {
            "sar_original": self.to_tensor(sar_orig),
            "opt_original": self.to_tensor(opt_orig),
        }
        if self.apply_transform:
            if self.easy_mix_prob > 0.0 and np.random.rand() < self.easy_mix_prob:
                rot_d, tr_px = self.easy_max_rot_deg, self.easy_max_trans_px
                s_min, s_max = self.easy_scale_min, self.easy_scale_max
            else:
                rot_d, tr_px = self.max_rot_deg, self.max_trans_px
                s_min, s_max = self.scale_min, self.scale_max
            sar_trans, warp, M, theta_gt = apply_affine_pair(
                sar_orig,
                max_rot_deg=rot_d,
                max_trans_px=tr_px,
                scale_min=s_min,
                scale_max=s_max,
                border_mode=self.border_mode,
            )
            out["sar_transformed"] = self.to_tensor(sar_trans)
            out["warp"] = warp
            out["M"] = torch.tensor(M, dtype=torch.float32)
            out["theta_gt"] = theta_gt
        else:
            out["sar_transformed"] = out["sar_original"]
        return out


class SyntheticRotScaleDataset(Dataset):
    """Offline synthetic multi-modal structured patterns for zero-disk local smoke testing."""

    def __init__(
        self,
        num_samples=16,
        image_size=256,
        max_rot_deg=90.0,
        max_trans_px=24.0,
        scale_min=0.8,
        scale_max=1.2,
        border_mode="constant",
    ):
        self.num_samples = int(num_samples)
        self.image_size = int(image_size)
        self.max_rot_deg = float(max_rot_deg)
        self.max_trans_px = float(max_trans_px)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.border_mode = str(border_mode)
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return self.num_samples

    def _make_structured_pair(self, seed_idx):
        rng = np.random.default_rng(1000 + seed_idx)
        h = w = self.image_size
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        base = (
            np.sin(xx / 18.0 + rng.uniform(0, 3.14))
            + np.cos(yy / 22.0 + rng.uniform(0, 3.14))
            + 0.7 * np.sin((xx + yy) / 31.0)
        )
        # Add synthetic roads / blocks for crisp gradients
        for _ in range(8):
            x0, y0 = rng.integers(10, w - 30), rng.integers(10, h - 30)
            bw, bh = rng.integers(12, 48), rng.integers(12, 48)
            base[y0:y0 + bh, x0:x0 + bw] += rng.uniform(0.8, 1.8)

        norm = (base - base.min()) / max(base.max() - base.min(), 1e-5)
        opt_rgb = np.stack([norm * 0.9, norm * 0.95, np.clip(1.0 - norm * 0.5, 0, 1)], axis=-1)
        speckle = rng.gamma(shape=4.0, scale=0.25, size=(h, w)).astype(np.float32)
        sar_gray = np.clip((1.0 - norm) * 0.65 * speckle + 0.25 * norm, 0.0, 1.0)
        sar_rgb = np.repeat(sar_gray[..., None], 3, axis=-1)

        opt_pil = Image.fromarray((np.clip(opt_rgb, 0, 1) * 255).astype(np.uint8))
        sar_pil = Image.fromarray((np.clip(sar_rgb, 0, 1) * 255).astype(np.uint8))
        return sar_pil, opt_pil

    def __getitem__(self, index):
        sar_orig, opt_orig = self._make_structured_pair(index)
        sar_trans, warp, M, theta_gt = apply_affine_pair(
            sar_orig,
            max_rot_deg=self.max_rot_deg,
            max_trans_px=self.max_trans_px,
            scale_min=self.scale_min,
            scale_max=self.scale_max,
            border_mode=self.border_mode,
        )
        return {
            "sar_original": self.to_tensor(sar_orig),
            "opt_original": self.to_tensor(opt_orig),
            "sar_transformed": self.to_tensor(sar_trans),
            "warp": warp,
            "M": torch.tensor(M, dtype=torch.float32),
            "theta_gt": theta_gt,
        }
