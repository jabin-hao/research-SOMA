"""
================================================================================
SOMA 端到端训练损失函数模块
================================================================================
包含论文中用于监督稠密位移场与置信度图的各类损失项：
  - flow_loss()  ：计算位移场像素级 RMSE（L_warp）与置信度监督损失（L_cert）；
  - rb_loss()    ：鲁棒 Charbonnier 损失（多尺度残差监督可选）；
  - flow_lossv2()：按置信度概率加权的 RMSE 损失；
  - pncc()       ：多尺度局部零均值归一化互相关（ZNCC）辅助指标/损失；
  - uni_loss()   ：四象限分块误差标准差损失（L_uni），防止仿射变换引入局部空间偏置。
================================================================================
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def flow_loss(pred_flow, gt_flow, mask=None, certainty=None, threshold=2.0):
    """计算主位移场 RMSE 损失（L_warp）及可选的置信度校准损失（L_cert）。"""
    epe = torch.norm(pred_flow - gt_flow, dim=1)  # 逐像素欧氏终点误差 [B, H, W]
    epe_sq = epe ** 2

    if mask is not None:
        epe_sq = epe_sq * mask
        rmse = torch.sqrt(epe_sq.sum() / (mask.sum() + 1e-6))
    else:
        rmse = torch.sqrt(epe_sq.mean())

    result = {'rmse': rmse}

    # 若传入置信度 logits p̂，则监督 sigmoid(p̂) 逼近真实指数误差 exp(-epe)
    if certainty is not None:
        epe_ = epe.unsqueeze(1)
        gt_target = torch.exp(-epe_)
        loss_certainty = F.mse_loss(torch.sigmoid(certainty), gt_target)
        result['certainty_loss'] = loss_certainty

    return result


def rb_loss(pred, target, alpha=0.5, eps=1e-6, reduction='mean'):
    """鲁棒惩罚损失（广义 Charbonnier Loss），对离群误差更平滑。"""
    diff = pred - target
    loss = torch.pow((diff ** 2 + eps ** 2), alpha)

    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    else:
        return loss


def flow_lossv2(flow_pred, flow_gt, certainty_logits, eps=1e-6):
    """按预测置信度概率加权的位移场 RMSE 损失。"""
    flow_diff = torch.norm(flow_pred - flow_gt, dim=1)
    certainty_prob = torch.sigmoid(certainty_logits).squeeze(1)

    weighted_sq_error = (flow_diff ** 2) * certainty_prob
    loss = torch.sqrt(weighted_sq_error.sum() / (certainty_prob.sum() + eps))

    return loss


def pncc(feats1, feats2, window_size=5, eps=1e-5, scales=None):
    """多尺度局部零均值归一化互相关（Patch-wise ZNCC），衡量特征空间局部结构相关性。"""
    def zncc_map(x, y):
        mean_x = F.avg_pool2d(x, window_size, 1, window_size // 2)
        mean_y = F.avg_pool2d(y, window_size, 1, window_size // 2)
        x_centered = x - mean_x
        y_centered = y - mean_y
        std_x = torch.sqrt(F.avg_pool2d(x_centered**2, window_size, 1, window_size // 2) + eps)
        std_y = torch.sqrt(F.avg_pool2d(y_centered**2, window_size, 1, window_size // 2) + eps)
        zncc = (x_centered * y_centered) / (std_x * std_y + eps)
        return zncc.mean(dim=1, keepdim=True)  # 通道取均值 -> [B, 1, H, W]

    scores = []
    for key in scales:
        f1 = feats1[key]
        f2 = feats2[key]
        assert f1.shape == f2.shape, f"Feature shape mismatch at scale {key}"
        zncc = zncc_map(f1, f2).mean()
        scores.append(zncc)

    return torch.stack(scores).mean()


def uni_loss(flow_pred, flow_gt, num_patches=4):
    """分块均匀性损失（L_uni）：划分网格并最小化各子块 RMSE 的标准差，抑制局部空间漂移。"""
    B, C, H, W = flow_pred.shape
    patch_H = H // num_patches
    patch_W = W // num_patches

    losses = []
    for b in range(B):
        patch_rmses = []
        for i in range(num_patches):
            for j in range(num_patches):
                h_start = i * patch_H
                h_end = (i + 1) * patch_H
                w_start = j * patch_W
                w_end = (j + 1) * patch_W

                pred_patch = flow_pred[b, :, h_start:h_end, w_start:w_end]
                gt_patch = flow_gt[b, :, h_start:h_end, w_start:w_end]

                error = (pred_patch - gt_patch).pow(2).sum(dim=0).sqrt()
                rmse = error.mean()
                patch_rmses.append(rmse)

        patch_rmses = torch.stack(patch_rmses)  # [num_patches^2]
        std = torch.std(patch_rmses)            # 统计各分块误差的离散程度（标准差）
        losses.append(std)

    return torch.mean(torch.stack(losses))
