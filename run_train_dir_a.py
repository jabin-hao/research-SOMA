"""
================================================================================
Direction A 完整训练主脚本（Hydra + DDP + VFM 蒸馏 + EMA + 断点续训）
================================================================================
示例：
  - 单卡：python -u run_train_dir_a.py paths.data_root=/tmp/sodata paths.dino_dir=/tmp/dinov2
  - 双卡 DDP：torchrun --nproc_per_node=2 run_train_dir_a.py paths.data_root=/tmp/sodata paths.dino_dir=/tmp/dinov2
"""
import contextlib
import json
import logging
import math
import os
import random
import shutil
import time

import hydra
import numpy as np
from omegaconf import OmegaConf
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from src.datasets.rotscale_so_dataset import RotScaleSODataset
from src.losses.dir_a_losses import loss_factory
from src.models.arch_factory import model_factory
from src.utils.ema import ModelEMA
from src.utils.path import get_cwd
from src.utils.restart import save_checkpoint, restart_from_checkpoint

logger = logging.getLogger("TrainDirA")


def _init_dist():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
    return world_size, rank, local_rank, device


@torch.no_grad()
def _evaluate(model, val_loader, device, world_size, amp_dtype):
    model.eval()
    total_rmse = 0.0
    total_cmr1 = 0.0
    count = 0
    for batch in val_loader:
        sar = batch["sar_transformed"].to(device, non_blocking=True)
        opt = batch["opt_original"].to(device, non_blocking=True)
        gt_flow = batch["warp"].to(device, non_blocking=True).permute(0, 3, 1, 2).float()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
            out = model(sar, opt, return_distill=False)
        pred_flow = out["flow_final"].float()
        epe = torch.norm(pred_flow - gt_flow, dim=1)
        per_sample_rmse = torch.sqrt((epe ** 2).mean(dim=(1, 2)) + 1e-8)
        total_rmse += per_sample_rmse.sum().item()
        total_cmr1 += (per_sample_rmse < 1.0).float().sum().item()
        count += sar.shape[0]

    stats = torch.tensor([total_rmse, total_cmr1, float(count)], dtype=torch.float64, device=device)
    if world_size > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    denom = max(stats[2].item(), 1.0)
    return stats[0].item() / denom, 100.0 * stats[1].item() / denom


@hydra.main(version_base=None, config_path="config", config_name="config_train_dir_a")
def main(cfg):
    output_dir = get_cwd()
    world_size, rank, local_rank, device = _init_dist()
    is_main = rank == 0

    if is_main:
        logger.info("Output dir: %s", output_dir)
        logger.info("Config:\n%s", json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))

    seed = int(cfg.data.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    amp_name = str(cfg.optim.amp_dtype)
    amp_dtype = torch.float32 if amp_name == "fp32" else (torch.bfloat16 if amp_name == "bf16" else torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_name == "fp16"))

    base_model = model_factory(cfg.model).to(device)
    if cfg.model.use_teacher_distill:
        base_model.encoder.attach_teacher(cfg.paths.dino_dir, device=device)
        if is_main:
            logger.info("Attached frozen DINOv2 teacher for training-time distillation.")

    checkpoint_path = os.path.join(output_dir, "backup.pth")
    best_ckpt_path = os.path.join(output_dir, "best_model.pth")
    if not os.path.isfile(checkpoint_path) and cfg.paths.anchor_ckpt and os.path.isfile(cfg.paths.anchor_ckpt):
        base_model.load_soma_anchor_weights(cfg.paths.anchor_ckpt)

    model = (
        DDP(base_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
        if world_size > 1 else base_model
    )
    raw_model = model.module if world_size > 1 else base_model

    optimizer = torch.optim.AdamW(
        [
            {"params": raw_model.matcher.parameters(), "lr": float(cfg.optim.lr)},
            {"params": raw_model.encoder.parameters(), "lr": float(cfg.optim.lr) * float(cfg.optim.encoder_lr_scale)},
        ],
        weight_decay=float(cfg.optim.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=int(cfg.optim.lr_patience)
    )
    ema = ModelEMA(raw_model, decay=float(cfg.optim.ema_decay))
    base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    run_vars = {"epoch": -1, "best_val_loss": float("inf"), "best_cmr1": -1.0, "patience": 0}
    resumed = restart_from_checkpoint(
        checkpoint_path,
        run_variables=run_vars,
        map_location=device,
        model=raw_model,
        ema=ema,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler if scaler.is_enabled() else None,
    )
    start_epoch = run_vars["epoch"] + 1 if resumed else 0
    best_val_loss = float(run_vars["best_val_loss"])
    best_cmr1 = float(run_vars["best_cmr1"])
    patience = int(run_vars["patience"])

    train_set = RotScaleSODataset(
        root=cfg.paths.data_root,
        split="train",
        dataset_folder=list(cfg.paths.train_datasets),
        image_size=int(cfg.data.image_size),
        apply_transform=True,
        max_rot_deg=float(cfg.data.max_rot_deg),
        max_trans_px=float(cfg.data.max_trans_px),
        scale_min=float(cfg.data.scale_min),
        scale_max=float(cfg.data.scale_max),
    )
    val_set = RotScaleSODataset(
        root=cfg.paths.data_root,
        split="val",
        dataset_folder=list(cfg.paths.val_datasets),
        image_size=int(cfg.data.image_size),
        apply_transform=True,
        max_rot_deg=float(cfg.data.val_max_rot_deg),
        max_trans_px=float(cfg.data.val_max_trans_px),
        scale_min=float(cfg.data.val_scale_min),
        scale_max=float(cfg.data.val_scale_max),
    )

    train_sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    val_sampler = DistributedSampler(val_set, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None

    train_loader = DataLoader(
        train_set, batch_size=int(cfg.data.batch_size), shuffle=(train_sampler is None),
        sampler=train_sampler, num_workers=int(cfg.data.num_workers), pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=int(cfg.data.batch_size), shuffle=False,
        sampler=val_sampler, num_workers=max(0, int(cfg.data.num_workers) // 2), pin_memory=True, drop_last=False,
    )

    criterion = loss_factory(cfg.loss).to(device)
    writer = SummaryWriter(log_dir=os.path.join(output_dir, "tb")) if is_main else None

    total_steps = len(train_loader)
    accum_steps = max(1, int(cfg.data.grad_accum))

    for epoch in range(start_epoch, int(cfg.optim.epochs)):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        if epoch < int(cfg.optim.warmup_epochs):
            factor = float(epoch + 1) / max(1, int(cfg.optim.warmup_epochs))
            for b_lr, pg in zip(base_lrs, optimizer.param_groups):
                pg["lr"] = b_lr * factor

        model.train()
        optimizer.zero_grad(set_to_none=True)
        accum_count = 0
        running_loss = 0.0
        valid_steps = 0
        t0 = time.time()

        for step_idx, batch in enumerate(train_loader, start=1):
            sar = batch["sar_transformed"].to(device, non_blocking=True)
            opt = batch["opt_original"].to(device, non_blocking=True)
            gt_flow = batch["warp"].to(device, non_blocking=True).permute(0, 3, 1, 2)
            theta_gt = batch["theta_gt"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                out = model(sar, opt, return_distill=cfg.model.use_teacher_distill)
            loss, metrics = criterion(out, gt_flow, theta_gt=theta_gt)

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                continue

            accum_count += 1
            should_step = (accum_count >= accum_steps) or (step_idx == total_steps)
            sync_ctx = model.no_sync() if (world_size > 1 and not should_step) else contextlib.nullcontext()
            with sync_ctx:
                scaler.scale(loss / accum_steps).backward()

            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), float(cfg.optim.grad_clip))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema.update(raw_model)
                accum_count = 0

            running_loss += loss.item()
            valid_steps += 1
            if is_main and (step_idx == 1 or step_idx % int(cfg.optim.log_interval) == 0 or step_idx == total_steps):
                sec_it = (time.time() - t0) / step_idx
                eta_m = sec_it * (total_steps - step_idx) / 60.0
                print(
                    f"Epoch {epoch} [{step_idx}/{total_steps}] ({sec_it:.2f}s/it, ETA {eta_m:.1f}m) "
                    f"warp={metrics['warp_rmse'].item():.4f} total={loss.item():.4f}",
                    flush=True,
                )

        avg_train = running_loss / max(valid_steps, 1)
        with ema.average_parameters(raw_model):
            val_loss, val_cmr1 = _evaluate(model, val_loader, device, world_size, amp_dtype)

        scheduler.step(val_loss)
        if is_main:
            ep_min = (time.time() - t0) / 60.0
            print(
                f"Epoch {epoch} finished in {ep_min:.1f}m | Train={avg_train:.4f} | "
                f"Val RMSE={val_loss:.4f} | Val CMR@1px={val_cmr1:.2f}%",
                flush=True,
            )
            if writer is not None:
                writer.add_scalar("train/loss", avg_train, epoch)
                writer.add_scalar("val/rmse", val_loss, epoch)
                writer.add_scalar("val/cmr1", val_cmr1, epoch)

            if val_cmr1 > best_cmr1:
                best_cmr1 = val_cmr1
                with ema.average_parameters(raw_model):
                    save_checkpoint({"model": raw_model.state_dict(), "epoch": epoch, "val_cmr1": best_cmr1}, os.path.join(output_dir, "best_cmr1.pth"))
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience = 0
                with ema.average_parameters(raw_model):
                    save_checkpoint({"model": raw_model.state_dict(), "epoch": epoch, "val_loss": best_val_loss}, best_ckpt_path)
            else:
                patience += 1

            save_checkpoint(
                {
                    "epoch": epoch,
                    "model": raw_model.state_dict(),
                    "ema": ema.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict() if scaler.is_enabled() else {},
                    "best_val_loss": best_val_loss,
                    "best_cmr1": best_cmr1,
                    "patience": patience,
                },
                checkpoint_path,
            )
            if (epoch + 1) % int(cfg.optim.checkpoint_freq) == 0:
                shutil.copyfile(checkpoint_path, os.path.join(output_dir, f"backup_ep{epoch}.pth"))

    if writer is not None:
        writer.close()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
