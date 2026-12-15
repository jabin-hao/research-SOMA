"""
================================================================================
Direction A 联合损失函数与工厂模块（安全开方 + VFM 蒸馏 + 显式仿射监督）
================================================================================
包含：
  1. SOMA 基础 5 项配准损失（全程带 eps=1e-8 安全开方，杜绝梯度 NaN）：
     warp_loss (Charbonnier) + 0.5*tf_loss + 0.1*uni_loss + 0.1*delta_supervision + 0.1*certainty_loss；
  2. VFM 特征对齐蒸馏损失（Cosine + 归一化 MSE）：对齐 ResNet50 Student Adapter 与冻结 DINOv2；
  3. 粗尺度仿射几何监督损失（Smooth-L1）：直接约束 Procrustes 与残差头输出的 2x3 仿射矩阵。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

def rb_loss(pred, target, alpha=0.5, eps=1e-6):
    """Robust Charbonnier loss."""
    diff = pred - target
    return torch.pow(diff * diff + eps * eps, alpha).mean()


def safe_flow_loss(pred_flow, gt_flow, certainty=None, eps=1e-8):
    """Numerically safe pixel RMSE + optional certainty supervision (no zero-grad NaN)."""
    epe_sq = (pred_flow - gt_flow).pow(2).sum(dim=1)
    rmse = torch.sqrt(epe_sq.mean() + eps)
    res = {"rmse": rmse}
    if certainty is not None:
        epe = torch.sqrt(epe_sq + eps).unsqueeze(1)
        gt_target = torch.exp(-epe)
        res["certainty_loss"] = F.mse_loss(torch.sigmoid(certainty), gt_target)
    return res


def safe_uni_loss(flow_pred, flow_gt, num_patches=4, eps=1e-8):
    """Patch-wise uniformity loss with safe sqrt."""
    b, _, h, w = flow_pred.shape
    ph = h // num_patches
    pw = w // num_patches
    losses = []
    for bi in range(b):
        patch_rmses = []
        for i in range(num_patches):
            for j in range(num_patches):
                p_pred = flow_pred[bi, :, i * ph:(i + 1) * ph, j * pw:(j + 1) * pw]
                p_gt = flow_gt[bi, :, i * ph:(i + 1) * ph, j * pw:(j + 1) * pw]
                err = torch.sqrt((p_pred - p_gt).pow(2).sum(dim=0) + eps)
                patch_rmses.append(err.mean())
        losses.append(torch.std(torch.stack(patch_rmses), unbiased=False))
    return torch.stack(losses).mean()


class DirACombinedLoss(nn.Module):
    """Combined multi-scale registration, VFM distillation, and coarse similarity loss."""

    def __init__(
        self,
        warp_weight=1.0,
        tf_weight=0.5,
        uni_weight=0.1,
        delta_weight=0.1,
        certainty_weight=0.1,
        distill_weight=0.5,
        coarse_theta_weight=0.5,
        distill_l2_weight=0.1,
    ):
        super().__init__()
        self.warp_weight = float(warp_weight)
        self.tf_weight = float(tf_weight)
        self.uni_weight = float(uni_weight)
        self.delta_weight = float(delta_weight)
        self.certainty_weight = float(certainty_weight)
        self.distill_weight = float(distill_weight)
        self.coarse_theta_weight = float(coarse_theta_weight)
        self.distill_l2_weight = float(distill_l2_weight)

    @staticmethod
    def _feature_distill_loss(student_feat, teacher_feat, l2_weight=0.1):
        s_norm = F.normalize(student_feat.float(), dim=1)
        t_norm = F.normalize(teacher_feat.float().detach(), dim=1)
        cos_loss = (1.0 - F.cosine_similarity(s_norm, t_norm, dim=1)).mean()
        mse_loss = F.mse_loss(s_norm, t_norm)
        return cos_loss + l2_weight * mse_loss

    def forward(self, output, gt_flow, theta_gt=None):
        gt_flow = gt_flow.float()
        h_full, w_full = gt_flow.shape[2:]

        pred_flow = output["flow_final"].float()
        cer = output["certainty"].float()
        flow_1 = output["flow_1"].float()
        flow_2 = output["flow_2"].float()
        flow_4 = output["flow_4"].float()
        flow_8 = output["flow_8"].float()

        tf_loss_8 = safe_flow_loss(output["flow_8_pred"].float(), output["flow_8_delta"].float())["rmse"]
        tf_loss_4 = safe_flow_loss(output["flow_4_pred"].float(), output["flow_4_delta"].float())["rmse"]
        tf_loss = tf_loss_8 + tf_loss_4

        loss_dict = safe_flow_loss(pred_flow, gt_flow, certainty=cer)
        warp_rmse = loss_dict["rmse"]
        certainty_loss = loss_dict["certainty_loss"]

        delta_8 = F.interpolate(output["flow_8_delta"].float(), size=(h_full, w_full), mode="bilinear", align_corners=False)
        delta_4 = F.interpolate(output["flow_4_delta"].float(), size=(h_full, w_full), mode="bilinear", align_corners=False)
        delta_2 = output["flow_2_delta"].float()
        delta_1 = output["flow_1_delta"].float()

        delta_sup = (
            0.125 * F.l1_loss(delta_8, gt_flow - flow_8)
            + 0.25 * F.l1_loss(delta_4, gt_flow - flow_4)
            + 0.5 * F.l1_loss(delta_2, gt_flow - flow_2)
            + F.l1_loss(delta_1, gt_flow - flow_1)
        )

        warp_loss = rb_loss(pred_flow, gt_flow)
        uni_val = safe_uni_loss(pred_flow, gt_flow)

        total = (
            self.warp_weight * warp_loss
            + self.tf_weight * tf_loss
            + self.uni_weight * uni_val
            + self.delta_weight * delta_sup
            + self.certainty_weight * certainty_loss
        )

        metrics = {
            "warp_rmse": warp_rmse.detach(),
            "warp_loss": warp_loss.detach(),
            "tf_loss": tf_loss.detach(),
            "uni_loss": uni_val.detach(),
        }

        if self.coarse_theta_weight > 0.0 and theta_gt is not None and "coarse_theta" in output:
            theta_gt_f = theta_gt.float()
            c_loss = F.smooth_l1_loss(output["coarse_theta"].float(), theta_gt_f, beta=0.05)
            if "coarse_theta_sim" in output:
                c_loss = c_loss + 0.5 * F.smooth_l1_loss(output["coarse_theta_sim"].float(), theta_gt_f, beta=0.05)
            total = total + self.coarse_theta_weight * c_loss
            metrics["coarse_theta_loss"] = c_loss.detach()

        if self.distill_weight > 0.0 and "student_16_sar" in output and "teacher_16_sar" in output:
            d_sar = self._feature_distill_loss(
                output["student_16_sar"], output["teacher_16_sar"], self.distill_l2_weight
            )
            d_opt = self._feature_distill_loss(
                output["student_16_opt"], output["teacher_16_opt"], self.distill_l2_weight
            )
            distill_loss = 0.5 * (d_sar + d_opt)
            total = total + self.distill_weight * distill_loss
            metrics["distill_loss"] = distill_loss.detach()

        metrics["total_loss"] = total.detach()
        return total, metrics


def loss_factory(loss_cfg):
    """Instantiate Direction A combined loss from Hydra loss config node."""
    return DirACombinedLoss(
        warp_weight=float(loss_cfg.get("warp_weight", 1.0)),
        tf_weight=float(loss_cfg.get("tf_weight", 0.5)),
        uni_weight=float(loss_cfg.get("uni_weight", 0.1)),
        delta_weight=float(loss_cfg.get("delta_weight", 0.1)),
        certainty_weight=float(loss_cfg.get("certainty_weight", 0.1)),
        distill_weight=float(loss_cfg.get("distill_weight", 0.5)),
        coarse_theta_weight=float(loss_cfg.get("coarse_theta_weight", 0.5)),
        distill_l2_weight=float(loss_cfg.get("distill_l2_weight", 0.1)),
    )
