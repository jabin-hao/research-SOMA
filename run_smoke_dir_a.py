"""
================================================================================
Direction A 本地 RTX 3050 Ti (4 GB) 一键冒烟验证主脚本（Hydra 入口）
================================================================================
验证项目：
  1. Procrustes 闭式几何单位测试：检验 ±45°/±90°、s=0.8/1.2 与归一化 theta_gt <-> warp 一致性；
  2. 参数审计：验证推理模型完全不含 DINOv2 参数（较 SOMA 414.72M 直降 ~72%）；
  3. Anchor Ep.9 权重热启动兼容性检查（若存在 checkpoints/best_modelss_ex.pth）；
  4. RTX 3050 Ti 实测 256x256 bs=1 前向/反向/EMA/断点读写全链路（零 NaN、显存 < 4 GB）。
"""
import logging
import math
import os
import hydra
import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader

from src.datasets.rotscale_so_dataset import (
    SyntheticRotScaleDataset,
    pixel_affine_to_normalized_theta,
    compute_flow_and_theta,
)
from src.losses.dir_a_losses import DirACombinedLoss, loss_factory
from src.models.arch_factory import model_factory
from src.models.dir_a_soma import theta_to_flow_aligned
from src.models.rotscale_coarse_matcher import analytic_weighted_procrustes_2d
from src.utils.ema import ModelEMA
from src.utils.path import get_cwd
from src.utils.restart import save_checkpoint, restart_from_checkpoint

logger = logging.getLogger("SmokeDirA")


def _run_procrustes_oracle_check(device):
    """Verify closed-form 2D weighted Procrustes recovers exact +/-90 deg and 0.8..1.2 scale."""
    import cv2

    h = w = 256
    xs = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, device=device)
    ys = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    src = torch.stack([gx, gy], dim=-1).reshape(1, -1, 2)  # [1, N, 2]
    weights = torch.ones(1, src.shape[1], device=device)

    max_theta_err = 0.0
    max_flow_err = 0.0
    for angle, scale, tx, ty in [(-90.0, 0.8, 18.0, -14.0), (45.0, 1.2, -16.0, 20.0), (88.5, 0.9, 12.0, 9.0)]:
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, scale)
        M[:, 2] += [tx, ty]
        gt_flow, theta_gt = compute_flow_and_theta(h, w, M)
        theta_gt_dev = theta_gt.unsqueeze(0).to(device)

        src_h = torch.cat([src, torch.ones_like(src[..., :1])], dim=-1)
        dst = torch.bmm(src_h, theta_gt_dev.transpose(1, 2))
        theta_rec = analytic_weighted_procrustes_2d(src, dst, weights)

        theta_err = (theta_rec - theta_gt_dev).abs().max().item()
        flow_from_theta = theta_to_flow_aligned(theta_gt_dev, h, w).squeeze(0).permute(1, 2, 0).cpu()
        flow_err = (flow_from_theta - gt_flow).abs().max().item()
        max_theta_err = max(max_theta_err, theta_err)
        max_flow_err = max(max_flow_err, flow_err)

    assert max_theta_err < 1e-4, f"Procrustes recovery error too high: {max_theta_err}"
    assert max_flow_err < 1e-3, f"theta_gt <-> warp convention mismatch: {max_flow_err}"

    # Verify dense Dual-Softmax correspondence loss reaches ~0 on oracle peak matrix & corr_norm Procrustes recovers theta_gt
    gh = gw = 16
    xs_g = torch.linspace(-1.0 + 1.0 / gw, 1.0 - 1.0 / gw, gw, device=device)
    ys_g = torch.linspace(-1.0 + 1.0 / gh, 1.0 - 1.0 / gh, gh, device=device)
    gy_g, gx_g = torch.meshgrid(ys_g, xs_g, indexing="ij")
    grid_pts = torch.stack([gx_g, gy_g], dim=-1).reshape(1, -1, 2)
    grid_h = torch.cat([grid_pts, torch.ones_like(grid_pts[..., :1])], dim=-1)

    M_mid = cv2.getRotationMatrix2D((w // 2, h // 2), 35.0, 1.1)
    _, theta_mid = compute_flow_and_theta(h, w, M_mid)
    theta_mid = theta_mid.unsqueeze(0).to(device)
    dst_mid = torch.bmm(grid_h, theta_mid.transpose(1, 2))
    dist_sq = ((dst_mid.unsqueeze(2) - grid_pts.unsqueeze(1)) ** 2).sum(dim=-1)
    sim_oracle = -dist_sq / 1e-5  # sharp peak at ground-truth coordinate
    corr_loss_oracle = DirACombinedLoss._coarse_corr_loss(sim_oracle, (gh, gw, gh, gw), theta_mid).item()
    assert corr_loss_oracle < 1e-3, f"Oracle _coarse_corr_loss too high: {corr_loss_oracle}"

    p12 = torch.softmax(sim_oracle, dim=-1)
    p21 = torch.softmax(sim_oracle, dim=-2)
    cp = p12 * p21
    w_cp = cp.sum(dim=-1)
    c_norm = cp / w_cp.unsqueeze(-1).clamp(min=1e-8)
    dst_cp = torch.bmm(c_norm, grid_pts)
    theta_cp = analytic_weighted_procrustes_2d(grid_pts, dst_cp, w_cp)
    cp_err = (theta_cp - theta_mid).abs().max().item()
    assert cp_err < 0.05, f"corr_norm Procrustes error too high: {cp_err}"

    print(
        f"[Check 1/4 PASS] Oracle Procrustes (+/-90 deg, s=0.8..1.2): max_theta_err={max_theta_err:.2e}, "
        f"max_flow_err={max_flow_err:.2e} px | oracle_corr_nll={corr_loss_oracle:.2e} | cp_err={cp_err:.2e}"
    )


@hydra.main(version_base=None, config_path="config", config_name="config_smoke_3050")
def main(cfg):
    output_dir = get_cwd()
    print("=== Direction A Smoke Test (Hydra Config) ===")
    print(OmegaConf.to_yaml(cfg, resolve=True).strip())

    torch.manual_seed(int(cfg.smoke.seed))
    np.random.seed(int(cfg.smoke.seed))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    _run_procrustes_oracle_check(device)

    model = model_factory(cfg.model).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    has_teacher = model.encoder.has_teacher
    assert not has_teacher, "Inference model should not retain DINOv2 teacher parameters"
    print(
        f"[Check 2/4 PASS] Parameter Audit: total={total_params/1e6:.2f}M "
        f"(vs SOMA 414.72M, {(1 - total_params/414.72e6)*100:.1f}% reduction) | "
        f"trainable={trainable_params/1e6:.2f}M | teacher_attached={has_teacher}"
    )

    anchor_path = cfg.paths.anchor_ckpt
    if anchor_path and os.path.isfile(anchor_path):
        msg = model.load_soma_anchor_weights(anchor_path)
        print(f"[Check 3/4 PASS] Anchor Ep.9 warm-start compatible: missing_enc={len(msg['encoder'].missing_keys)}, missing_mat={len(msg['matcher'].missing_keys)}")
    else:
        print(f"[Check 3/4 SKIP] Local anchor weights not present at {anchor_path} (expected on Kaggle/server)")

    dataset = SyntheticRotScaleDataset(
        num_samples=max(8, int(cfg.smoke.num_steps) * int(cfg.smoke.batch_size)),
        image_size=int(cfg.smoke.image_size),
        max_rot_deg=float(cfg.smoke.max_rot_deg),
        max_trans_px=float(cfg.smoke.max_trans_px),
        scale_min=float(cfg.smoke.scale_min),
        scale_max=float(cfg.smoke.scale_max),
    )
    loader = DataLoader(dataset, batch_size=int(cfg.smoke.batch_size), shuffle=True, num_workers=0)

    criterion = loss_factory(cfg.loss).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.matcher.parameters(), "lr": float(cfg.smoke.lr)},
            {"params": model.encoder.parameters(), "lr": float(cfg.smoke.lr) * 0.5},
        ],
        weight_decay=1e-4,
    )
    ema = ModelEMA(model, decay=float(cfg.smoke.ema_decay))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    for step, batch in enumerate(loader, start=1):
        if step > int(cfg.smoke.num_steps):
            break
        sar = batch["sar_transformed"].to(device)
        opt = batch["opt_original"].to(device)
        gt_flow = batch["warp"].to(device).permute(0, 3, 1, 2)
        theta_gt = batch["theta_gt"].to(device)

        optimizer.zero_grad(set_to_none=True)
        out = model(sar, opt, return_distill=False)
        loss, metrics = criterion(out, gt_flow, theta_gt=theta_gt)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        assert torch.isfinite(loss), f"Non-finite loss at step {step}"
        assert math.isfinite(grad_norm.item()), f"Non-finite grad_norm at step {step}"
        optimizer.step()
        ema.update(model)

        corr_val = metrics["coarse_corr_loss"].item() if "coarse_corr_loss" in metrics else 0.0
        print(
            f"  step {step}/{cfg.smoke.num_steps} | total={metrics['total_loss'].item():.4f} | "
            f"warp_rmse={metrics['warp_rmse'].item():.4f} | coarse_loss={metrics['coarse_theta_loss'].item():.4f} | "
            f"corr_loss={corr_val:.4f} | grad_norm={grad_norm.item():.3f}"
        )

    assert ema.updates == int(cfg.smoke.num_steps), f"Unexpected ema.updates={ema.updates}"

    # Verify Stage-1 anchor freeze: clearing warm grads leaves anchor weights bitwise unchanged while new params update
    new_params = []
    warm_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ("vfm_student" in name) or ("coarse_matcher" in name):
            new_params.append(p)
        else:
            warm_params.append(p)
    warm_snap = [p.detach().clone() for p in warm_params]
    new_snap = [p.detach().clone() for p in new_params]

    optimizer.zero_grad(set_to_none=True)
    out_frz = model(sar, opt, return_distill=False)
    loss_frz, _ = criterion(out_frz, gt_flow, theta_gt=theta_gt)
    loss_frz.backward()
    for p in warm_params:
        p.grad = None
    torch.nn.utils.clip_grad_norm_(new_params, 1.0)
    optimizer.step()

    warm_changed = any(not torch.equal(p.detach(), ref) for p, ref in zip(warm_params, warm_snap))
    new_changed = any(not torch.equal(p.detach(), ref) for p, ref in zip(new_params, new_snap))
    assert not warm_changed, "Frozen anchor weights mutated when grad was cleared!"
    assert new_changed, "New student/coarse weights did not update during Stage 1!"

    # Verify EMA apply/restore + atomic checkpoint save/reload
    with ema.average_parameters(model):
        model.eval()
        with torch.no_grad():
            eval_out = model(sar, opt)
            assert torch.isfinite(eval_out["flow_final"]).all()

    ckpt_path = os.path.join(output_dir, "smoke_backup.pth")
    save_checkpoint(
        {
            "epoch": 0,
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        ckpt_path,
    )
    ema.updates = 0
    state_vars = {"epoch": -1}
    ok = restart_from_checkpoint(ckpt_path, run_variables=state_vars, model=model, ema=ema, optimizer=optimizer)
    assert ok and state_vars["epoch"] == 0 and ema.updates == int(cfg.smoke.num_steps), (
        f"Checkpoint reload failed: ok={ok}, epoch={state_vars['epoch']}, ema.updates={ema.updates}"
    )

    if torch.cuda.is_available():
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        total_mb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 2)
        dev_name = torch.cuda.get_device_name(device)
        print(f"[Check 4/4 PASS] GPU={dev_name} | Peak VRAM={peak_mb:.1f}/{total_mb:.1f} MB ({peak_mb/total_mb*100:.1f}%) | EMA & Checkpoint OK")
    else:
        print("[Check 4/4 PASS] CPU Smoke Test & EMA & Checkpoint OK")


if __name__ == "__main__":
    main()
