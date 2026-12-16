"""
================================================================================
Direction A 完整模型封装（DirAGLAM + DirASOMA）
================================================================================
核心设计：
  - 零修改直接复用原仓库 models/matcher.py 中的 ChannelReducer, CoarseMatcher,
    TFMatcher, RefineMatcher, compose_theta；
  - 动态读取输入图像尺寸 (H1, W1) 与 (H2, W2)，支持本地 3050 (256x256) 与云端 (512x512)；
  - 支持从 Phase 1 Ep.9 Anchor Baseline (best_modelss_ex.pth) 一键热启动共享骨干与精修分支；
  - 通过开关 use_student_vfm / use_rotscale_coarse 实现单变量严格消融。
"""
import logging
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.components import (
    ChannelReducer,
    CoarseMatcher,
    TFMatcher,
    RefineMatcher,
    compose_theta,
)
from src.models.student_encoder import DirAEncoder
from src.models.rotscale_coarse_matcher import RotScaleCoarseMatcher

logger = logging.getLogger(__name__)


def theta_to_flow_aligned(theta, height, width):
    """Convert normalized theta [B, 2, 3] (align_corners=False) to pixel displacement [B, 2, H, W]."""
    b = theta.shape[0]
    grid = F.affine_grid(theta, size=(b, 1, height, width), align_corners=False)
    xs = torch.linspace(-1.0 + 1.0 / width, 1.0 - 1.0 / width, width, device=theta.device, dtype=theta.dtype)
    ys = torch.linspace(-1.0 + 1.0 / height, 1.0 - 1.0 / height, height, device=theta.device, dtype=theta.dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    base_grid = torch.stack((grid_x, grid_y), dim=2).unsqueeze(0).expand(b, -1, -1, -1)
    norm_flow = grid - base_grid
    flow = torch.empty(b, 2, height, width, device=theta.device, dtype=theta.dtype)
    flow[:, 0] = norm_flow[..., 0] * (width / 2.0)
    flow[:, 1] = norm_flow[..., 1] * (height / 2.0)
    return flow


class DirAGLAM(nn.Module):
    """Resolution-agnostic GLAM supporting RotScaleCoarseMatcher ablation."""

    def __init__(
        self,
        reduce_channels=512,
        use_rotscale_coarse=True,
        corr_dim=256,
        corr_temperature=0.1,
        coarse_attn_layers=2,
        use_res_head=False,
    ):
        super().__init__()
        self.use_rotscale_coarse = bool(use_rotscale_coarse)

        self.reducer_16_1 = ChannelReducer(in_channels=1024, out_channels=reduce_channels)
        self.reducer_32_1 = ChannelReducer(in_channels=2048, out_channels=reduce_channels)
        self.reducer_16_2 = ChannelReducer(in_channels=1024, out_channels=reduce_channels)
        self.reducer_32_2 = ChannelReducer(in_channels=2048, out_channels=reduce_channels)

        if self.use_rotscale_coarse:
            self.coarse_matcher = RotScaleCoarseMatcher(
                in_channels=reduce_channels * 2,
                corr_dim=corr_dim,
                temperature=corr_temperature,
                num_attn_layers=coarse_attn_layers,
                use_res_head=use_res_head,
            )
            self.coarse_matcher.return_aux = True
        else:
            self.coarse_matcher = CoarseMatcher(in_channels=reduce_channels * 4)

        self.fine_matcher_8 = TFMatcher(in_channels=512)
        self.fine_matcher_4 = TFMatcher(in_channels=256)
        self.fine_matcher_2 = RefineMatcher(in_channels=64, use_certainty=False, concat_logits=False)
        self.fine_matcher_1 = RefineMatcher(in_channels=3, use_certainty=True, concat_logits=True)

    def forward(self, feats1, feats2, coarse_only=False):
        f1_16 = self.reducer_16_1(feats1["16"])
        f1_32 = self.reducer_32_1(feats1["32"])
        f2_16 = self.reducer_16_2(feats2["16"])
        f2_32 = self.reducer_32_2(feats2["32"])
        f1_32 = F.interpolate(f1_32, size=f1_16.shape[2:], mode="bilinear", align_corners=False)
        f2_32 = F.interpolate(f2_32, size=f2_16.shape[2:], mode="bilinear", align_corners=False)

        feat1_coarse = torch.cat([f1_16, f1_32], dim=1)
        feat2_coarse = torch.cat([f2_16, f2_32], dim=1)

        if self.use_rotscale_coarse:
            valid_px = (feats1["1"].abs().sum(dim=1, keepdim=True) > 1e-4).float()
            valid_mask_1 = (F.adaptive_avg_pool2d(valid_px, output_size=feat1_coarse.shape[2:]) > 0.9).float().flatten(1)
            theta, theta_sim, corr_aux = self.coarse_matcher(feat1_coarse, feat2_coarse, valid_mask_1=valid_mask_1)
        else:
            theta = self.coarse_matcher(feat1_coarse, feat2_coarse)
            theta_sim = theta
            corr_aux = None

        _, _, h1, w1 = feats1["1"].shape
        flow_8 = theta_to_flow_aligned(theta, height=h1, width=w1)
        if coarse_only:
            out_dict = {
                "coarse_theta": theta,
                "coarse_theta_sim": theta_sim,
                "flow_8": flow_8,
                "flow_final": flow_8,
            }
            if corr_aux is not None:
                out_dict["coarse_sim"] = corr_aux["sim"]
                out_dict["coarse_hw"] = (corr_aux["h1"], corr_aux["w1"], corr_aux["h2"], corr_aux["w2"])
            return out_dict

        _, _, h2, w2 = feats1["2"].shape
        _, _, h4, w4 = feats1["4"].shape
        _, _, h8, w8 = feats1["8"].shape

        delta_theta_8, pred_flow_8 = self.fine_matcher_8(feats1["8"], feats2["8"], theta)
        delta_flow_8 = theta_to_flow_aligned(delta_theta_8, height=h8, width=w8)
        theta_updated_8 = compose_theta(theta, delta_theta_8)

        flow_4 = theta_to_flow_aligned(theta_updated_8, height=h1, width=w1)
        delta_theta_4, pred_flow_4 = self.fine_matcher_4(feats1["4"], feats2["4"], theta_updated_8)
        delta_flow_4 = theta_to_flow_aligned(delta_theta_4, height=h4, width=w4)
        theta_updated_4 = compose_theta(theta_updated_8, delta_theta_4)

        flow_2_low = theta_to_flow_aligned(theta_updated_4, height=h2, width=w2)
        delta_flow_2_low, cer2_low = self.fine_matcher_2(feats1["2"], feats2["2"], flow_2_low)
        computed_flow_2_low = delta_flow_2_low + flow_2_low

        flow_2 = F.interpolate(flow_2_low, size=(h1, w1), mode="bilinear", align_corners=False)
        delta_flow_2 = F.interpolate(delta_flow_2_low, size=(h1, w1), mode="bilinear", align_corners=False)
        computed_flow_2 = F.interpolate(computed_flow_2_low, size=(h1, w1), mode="bilinear", align_corners=False)
        cer2 = F.interpolate(cer2_low, size=(h1, w1), mode="bilinear", align_corners=False)

        delta_flow_1, cer1 = self.fine_matcher_1(feats1["1"], feats2["1"], computed_flow_2, logits=cer2)
        fine_flow = delta_flow_1 + computed_flow_2
        cer = cer2 + cer1

        out_dict = {
            "coarse_theta": theta,
            "coarse_theta_sim": theta_sim,
            "flow_8_pred": pred_flow_8,
            "flow_8_delta": delta_flow_8,
            "flow_4_pred": pred_flow_4,
            "flow_4_delta": delta_flow_4,
            "flow_2_delta": delta_flow_2,
            "flow_1_delta": delta_flow_1,
            "flow_final": fine_flow,
            "certainty": cer,
            "flow_8": flow_8,
            "flow_4": flow_4,
            "flow_2": flow_2,
            "flow_1": computed_flow_2,
        }
        if corr_aux is not None:
            out_dict["coarse_sim"] = corr_aux["sim"]
            out_dict["coarse_hw"] = (corr_aux["h1"], corr_aux["w1"], corr_aux["h2"], corr_aux["w2"])
        return out_dict


class DirASOMA(nn.Module):
    """Top-level Direction A SOMA model (teacher-free at inference)."""

    def __init__(
        self,
        use_student_vfm=True,
        use_rotscale_coarse=True,
        freeze_bn=True,
        student_hidden_dim=512,
        coarse_reduce_dim=512,
        corr_dim=256,
        corr_temperature=0.1,
        coarse_attn_layers=2,
        use_res_head=False,
    ):
        super().__init__()
        self.freeze_bn = bool(freeze_bn)
        self.encoder = DirAEncoder(
            use_student_vfm=use_student_vfm,
            student_hidden_dim=student_hidden_dim,
            freeze_bn=self.freeze_bn,
        )
        self.matcher = DirAGLAM(
            reduce_channels=coarse_reduce_dim,
            use_rotscale_coarse=use_rotscale_coarse,
            corr_dim=corr_dim,
            corr_temperature=corr_temperature,
            coarse_attn_layers=coarse_attn_layers,
            use_res_head=use_res_head,
        )

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self

    def load_soma_anchor_weights(self, ckpt_path):
        """Warm-start compatible ResNet50, FGE, Reducers, TFMatcher, and RefineMatcher from SOMA Ep.9."""
        if not ckpt_path or not os.path.isfile(ckpt_path):
            logger.warning("Anchor checkpoint not found: %s", ckpt_path)
            return None
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        enc_state = ckpt.get("encoder", {})
        mat_state = ckpt.get("matcher", {})

        # Filter out shape-mismatched coarse_matcher keys when RotScaleCoarseMatcher is active
        filtered_enc = {k: v for k, v in enc_state.items() if not k.startswith("dino_model.")}
        own_mat = self.matcher.state_dict()
        filtered_mat = {
            k: v for k, v in mat_state.items()
            if k in own_mat and own_mat[k].shape == v.shape
        }

        enc_msg = self.encoder.load_state_dict(filtered_enc, strict=False)
        mat_msg = self.matcher.load_state_dict(filtered_mat, strict=False)
        logger.info(
            "Warm-started from SOMA anchor %s | enc loaded=%d (missing=%d) | mat loaded=%d (missing=%d)",
            ckpt_path,
            len(filtered_enc),
            len(enc_msg.missing_keys),
            len(filtered_mat),
            len(mat_msg.missing_keys),
        )
        return {"encoder": enc_msg, "matcher": mat_msg}

    def forward(self, sar, opt, return_distill=False, coarse_only=False):
        want_teacher = bool(return_distill and self.encoder.has_teacher)
        feats_sar = self.encoder(sar, "sar", return_teacher=want_teacher)["sar"]
        feats_opt = self.encoder(opt, "opt", return_teacher=want_teacher)["opt"]
        if coarse_only:
            feats_sar_m = dict(feats_sar)
            feats_sar_m["16"] = feats_sar["16"].detach()
            feats_opt_m = dict(feats_opt)
            feats_opt_m["16"] = feats_opt["16"].detach()
            out = self.matcher(feats_sar_m, feats_opt_m, coarse_only=True)
        else:
            out = self.matcher(feats_sar, feats_opt, coarse_only=False)
        if want_teacher:
            out["student_16_sar"] = feats_sar["16"]
            out["teacher_16_sar"] = feats_sar["teacher_16"]
            out["student_16_opt"] = feats_opt["16"]
            out["teacher_16_opt"] = feats_opt["teacher_16"]
        return out
