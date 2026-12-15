"""
================================================================================
Direction A 轻量 VFM 蒸馏双模态编码器（零源码修改复用 ResNet50 + FGE）
================================================================================
核心思想：
  - 原版 OPTEncoder/SAREncoder 用冻结 DINOv2 (304.38M) 覆盖 ResNet50 的 1/16 特征；
  - 本模块在 ResNet50 layer3 (feats[16], 1024ch) 之上挂载轻量 VFMStudentAdapter，
    在训练期通过 Cosine + L2 特征对齐蒸馏学习 DINOv2 跨模态结构先验；
  - 推理/评测阶段无需加载任何 DINOv2 参数（参数量从 414.72M 直降至 ~115M，-72%）。
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbones import ResNet50
from models.encoder import FGE


class VFMStudentAdapter(nn.Module):
    """Lightweight residual bottleneck adapting ResNet50 layer3 features to DINOv2 semantic space."""

    def __init__(self, in_channels=1024, hidden_channels=512, out_channels=1024):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.GroupNorm(32, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(32, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=True),
        )
        # Zero-init final conv so initial output starts smoothly from ResNet50 layer3
        nn.init.zeros_(self.proj[-1].weight)
        if self.proj[-1].bias is not None:
            nn.init.zeros_(self.proj[-1].bias)

    def forward(self, x):
        return x + self.proj(x)


class ModalityBranchEncoder(nn.Module):
    """Single-modality branch reusing ResNet50 + FGE (l=2,4,8) + optional VFMStudentAdapter (l=16)."""

    def __init__(self, resnet_attr, use_student_vfm=True, student_hidden_dim=512, freeze_bn=True):
        super().__init__()
        # Keep attribute name resnet_opt / resnet_sar compatible with Ep.9 anchor checkpoints
        backbone = ResNet50(pretrained=False, freeze_bn=freeze_bn)
        setattr(self, resnet_attr, backbone)
        self._resnet_attr = resnet_attr

        self.fgeset = nn.ModuleDict({
            "2": FGE(64),
            "4": FGE(256),
            "8": FGE(512),
        })
        self.use_student_vfm = bool(use_student_vfm)
        self.vfm_student = (
            VFMStudentAdapter(1024, student_hidden_dim, 1024) if self.use_student_vfm else None
        )

    def forward(self, x):
        x = x.float()
        resnet = getattr(self, self._resnet_attr)
        feats_raw = resnet(x)
        feats_raw = {k: v.float() for k, v in feats_raw.items()}

        out = {str(k): v for k, v in feats_raw.items()}
        for scale in ("2", "4", "8"):
            out[scale] = self.fgeset[scale](feats_raw[int(scale)])

        if self.vfm_student is not None:
            out["16"] = self.vfm_student(feats_raw[16])
        return out


class DirAEncoder(nn.Module):
    """Dual-branch encoder supporting optional training-only frozen DINOv2 teacher."""

    def __init__(self, use_student_vfm=True, student_hidden_dim=512, freeze_bn=True):
        super().__init__()
        self.use_student_vfm = bool(use_student_vfm)
        self.freeze_bn = bool(freeze_bn)
        self.opt_encoder = ModalityBranchEncoder(
            "resnet_opt",
            use_student_vfm=self.use_student_vfm,
            student_hidden_dim=student_hidden_dim,
            freeze_bn=self.freeze_bn,
        )
        self.sar_encoder = ModalityBranchEncoder(
            "resnet_sar",
            use_student_vfm=self.use_student_vfm,
            student_hidden_dim=student_hidden_dim,
            freeze_bn=self.freeze_bn,
        )
        # Non-persistent reference to optional training-only frozen teacher
        self._teacher_dino = None

    def attach_teacher(self, dino_dir, device=None):
        """Attach frozen DINOv2 ViT-L/14 teacher for training-time distillation only."""
        if not dino_dir or not os.path.isdir(dino_dir):
            raise FileNotFoundError(f"DINOv2 repo dir not found: {dino_dir}")
        dino = torch.hub.load(dino_dir, "dinov2_vitl14_reg", source="local")
        dino.eval()
        for p in dino.parameters():
            p.requires_grad = False
        if device is not None:
            dino = dino.to(device)
        # Store outside nn.Module parameter registry so inference/state_dict stays teacher-free
        object.__setattr__(self, "_teacher_dino", dino)

    def detach_teacher(self):
        object.__setattr__(self, "_teacher_dino", None)

    @property
    def has_teacher(self):
        return self._teacher_dino is not None

    @torch.no_grad()
    def extract_teacher_16(self, x, target_hw=None):
        if self._teacher_dino is None:
            return None
        b = x.shape[0]
        x_dino = F.interpolate(x.float(), size=(448, 448), mode="bilinear", align_corners=False)
        dino_feats = self._teacher_dino.forward_features(x_dino)
        dino_out = dino_feats["x_norm_patchtokens"].permute(0, 2, 1).reshape(b, 1024, 32, 32).float()
        if target_hw is not None and dino_out.shape[2:] != tuple(target_hw):
            dino_out = F.interpolate(dino_out, size=target_hw, mode="bilinear", align_corners=False)
        return dino_out

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self

    def forward(self, x, label, return_teacher=False):
        if label == "sar":
            feats = self.sar_encoder(x)
        elif label == "opt":
            feats = self.opt_encoder(x)
        else:
            raise ValueError(f"Unknown modality label: {label}")

        if return_teacher and self.has_teacher:
            feats["teacher_16"] = self.extract_teacher_16(x, target_hw=feats["16"].shape[2:])
        return {label: feats}
