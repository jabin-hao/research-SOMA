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
    total_final_rmse = 0.0
    total_coarse_rmse = 0.0
    cmr1 = 0.0
    cmr2 = 0.0
    cmr3 = 0.0
    cmr5 = 0.0
    count = 0
    for batch in val_loader:
        sar = batch["sar_transformed"].to(device, non_blocking=True)
        opt = batch["opt_original"].to(device, non_blocking=True)
        gt_flow = batch["warp"].to(device, non_blocking=True).permute(0, 3, 1, 2).float()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
            out = model(sar, opt, return_distill=False, coarse_only=False)
        pred_flow = out["flow_final"].float()
        epe_final = torch.norm(pred_flow - gt_flow, dim=1)
        sample_rmse = torch.sqrt((epe_final ** 2).mean(dim=(1, 2)) + 1e-8)

        coarse_flow = out["flow_8"].float()
        epe_coarse = torch.norm(coarse_flow - gt_flow, dim=1)
        sample_coarse_rmse = torch.sqrt((epe_coarse ** 2).mean(dim=(1, 2)) + 1e-8)

        total_final_rmse += sample_rmse.sum().item()
        total_coarse_rmse += sample_coarse_rmse.sum().item()
        cmr1 += (sample_rmse < 1.0).float().sum().item()
        cmr2 += (sample_rmse < 2.0).float().sum().item()
        cmr3 += (sample_rmse < 3.0).float().sum().item()
        cmr5 += (sample_rmse < 5.0).float().sum().item()
        count += sar.shape[0]

    stats = torch.tensor(
        [total_final_rmse, total_coarse_rmse, cmr1, cmr2, cmr3, cmr5, float(count)],
        dtype=torch.float64,
        device=device,
    )
    if world_size > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    denom = max(stats[6].item(), 1.0)
    return {
        "rmse": stats[0].item() / denom,
        "coarse_rmse": stats[1].item() / denom,
        "cmr1": 100.0 * stats[2].item() / denom,
        "cmr2": 100.0 * stats[3].item() / denom,
        "cmr3": 100.0 * stats[4].item() / denom,
        "cmr5": 100.0 * stats[5].item() / denom,
    }


def _partition_params(raw_model, cfg):
    """Split trainable parameters into newly initialized modules vs warm-started anchor weights."""
    new_params, warm_matcher_params, warm_encoder_params = [], [], []
    use_student = bool(getattr(raw_model.encoder, "use_student_vfm", cfg.model.use_student_vfm))
    use_rotscale = bool(getattr(raw_model.matcher, "use_rotscale_coarse", cfg.model.use_rotscale_coarse))
    for name, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if (use_student and "vfm_student" in name) or (use_rotscale and "coarse_matcher" in name):
            new_params.append(p)
        elif name.startswith("matcher."):
            warm_matcher_params.append(p)
        else:
            warm_encoder_params.append(p)
    return new_params, warm_matcher_params, warm_encoder_params


def _set_stage_lrs(optimizer, target_lrs, ramp=1.0):
    for pg in optimizer.param_groups:
        name = pg.get("name", "")
        pg["lr"] = float(target_lrs.get(name, 0.0)) * float(ramp)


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
    anchor_loaded = False
    if not os.path.isfile(checkpoint_path) and cfg.paths.anchor_ckpt and os.path.isfile(cfg.paths.anchor_ckpt):
        base_model.load_soma_anchor_weights(cfg.paths.anchor_ckpt)
        anchor_loaded = True

    model = (
        DDP(base_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
        if world_size > 1 else base_model
    )
    raw_model = model.module if world_size > 1 else base_model

    new_params, warm_matcher_params, warm_encoder_params = _partition_params(raw_model, cfg)
    has_student = bool(getattr(raw_model.encoder, "use_student_vfm", cfg.model.use_student_vfm))
    has_rotscale = bool(getattr(raw_model.matcher, "use_rotscale_coarse", cfg.model.use_rotscale_coarse))
    student_params = [
        p for n, p in raw_model.named_parameters()
        if p.requires_grad and has_student and ("vfm_student" in n)
    ]
    coarse_params = [
        p for n, p in raw_model.named_parameters()
        if p.requires_grad and has_rotscale and ("coarse_matcher" in n)
    ]
    stage2_targets = {
        "new": float(cfg.optim.lr),
        "warm_matcher": float(cfg.optim.get("warm_matcher_lr", 1.0e-5)),
        "warm_encoder": float(cfg.optim.get("warm_encoder_lr", 5.0e-6)),
    }
    param_groups = []
    if new_params:
        param_groups.append({"name": "new", "params": new_params, "lr": stage2_targets["new"]})
    if warm_matcher_params:
        param_groups.append({"name": "warm_matcher", "params": warm_matcher_params, "lr": stage2_targets["warm_matcher"]})
    if warm_encoder_params:
        param_groups.append({"name": "warm_encoder", "params": warm_encoder_params, "lr": stage2_targets["warm_encoder"]})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=float(cfg.optim.weight_decay))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=int(cfg.optim.lr_patience)
    )
    ema = ModelEMA(raw_model, decay=float(cfg.optim.ema_decay))

    run_vars = {
        "epoch": -1,
        "best_val_loss": float("inf"),
        "best_cmr1": -1.0,
        "patience": 0,
        "opt_step": 0,
        "anchor_loaded": anchor_loaded,
    }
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
    opt_step = int(run_vars["opt_step"])
    anchor_loaded = bool(run_vars["anchor_loaded"] or (cfg.paths.anchor_ckpt and os.path.isfile(cfg.paths.anchor_ckpt)))

    freeze_anchor_epochs = int(cfg.optim.get("freeze_anchor_epochs", 2))
    use_stage1 = anchor_loaded and (len(new_params) > 0) and (freeze_anchor_epochs > 0)
    new_lr_stage1 = float(cfg.optim.get("new_lr_stage1", 2.0e-4))
    warmup_steps = int(cfg.optim.get("warmup_steps", 100))
    if is_main:
        logger.info(
            "Param groups | new=%d warm_matcher=%d warm_encoder=%d | use_stage1=%s (freeze_epochs=%d, stage1_lr=%.1e)",
            len(new_params), len(warm_matcher_params), len(warm_encoder_params),
            use_stage1, freeze_anchor_epochs, new_lr_stage1,
        )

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
        border_mode=str(cfg.data.get("train_border_mode", "reflect")),
        easy_mix_prob=float(cfg.data.get("easy_mix_prob", 0.5)),
        easy_max_rot_deg=float(cfg.data.get("easy_max_rot_deg", 20.0)),
        easy_max_trans_px=float(cfg.data.get("easy_max_trans_px", 50.0)),
        easy_scale_min=float(cfg.data.get("easy_scale_min", 1.0)),
        easy_scale_max=float(cfg.data.get("easy_scale_max", 1.0)),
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
        border_mode="constant",
        easy_mix_prob=0.0,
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

    stage1_targets = {"new": new_lr_stage1, "warm_matcher": 0.0, "warm_encoder": 0.0}
    transition_epoch = freeze_anchor_epochs if use_stage1 else 0

    stage2_aux_scales = {
        "theta": float(cfg.loss.get("stage2_theta_scale", 0.4)),
        "corr": float(cfg.loss.get("stage2_corr_scale", 0.25)),
        "distill": float(cfg.loss.get("stage2_distill_scale", 0.3)),
    }

    for epoch in range(start_epoch, int(cfg.optim.epochs)):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        freeze_now = use_stage1 and (epoch < freeze_anchor_epochs)
        is_stage2_transition = (epoch == transition_epoch)
        aux_scales = None if freeze_now else stage2_aux_scales
        if is_main:
            mode_tag = "STAGE1(freeze anchor, coarse+distill only)" if freeze_now else "STAGE2(joint fine-tune)"
            print(f"=== Epoch {epoch} | {mode_tag} ===", flush=True)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        accum_count = 0
        ep_opt_steps = 0
        running_loss = 0.0
        valid_steps = 0
        t0 = time.time()

        for step_idx, batch in enumerate(train_loader, start=1):
            sar = batch["sar_transformed"].to(device, non_blocking=True)
            opt = batch["opt_original"].to(device, non_blocking=True)
            gt_flow = batch["warp"].to(device, non_blocking=True).permute(0, 3, 1, 2)
            theta_gt = batch["theta_gt"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                out = model(sar, opt, return_distill=cfg.model.use_teacher_distill, coarse_only=freeze_now)
            loss, metrics = criterion(
                out, gt_flow, theta_gt=theta_gt, coarse_only=freeze_now, aux_scales=aux_scales
            )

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
                opt_step += 1
                ep_opt_steps += 1
                if freeze_now:
                    ramp = min(1.0, float(opt_step) / max(1, warmup_steps)) if warmup_steps > 0 else 1.0
                    _set_stage_lrs(optimizer, stage1_targets, ramp=ramp)
                    for p in warm_matcher_params:
                        p.grad = None
                    for p in warm_encoder_params:
                        p.grad = None
                elif is_stage2_transition and (warmup_steps <= 0 or ep_opt_steps <= warmup_steps):
                    ramp = min(1.0, float(ep_opt_steps) / max(1, warmup_steps)) if warmup_steps > 0 else 1.0
                    _set_stage_lrs(optimizer, stage2_targets, ramp=ramp)

                scaler.unscale_(optimizer)
                if freeze_now:
                    if student_params:
                        torch.nn.utils.clip_grad_norm_(student_params, float(cfg.optim.grad_clip))
                    if coarse_params:
                        torch.nn.utils.clip_grad_norm_(coarse_params, float(cfg.optim.grad_clip))
                else:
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
                rmse_lbl = "coarse_rmse" if freeze_now else "warp"
                parts = [f"{rmse_lbl}={metrics['warp_rmse'].item():.4f}"]
                if "coarse_theta_loss" in metrics:
                    parts.append(f"coarse={metrics['coarse_theta_loss'].item():.4f}")
                if "coarse_corr_loss" in metrics:
                    parts.append(f"corr={metrics['coarse_corr_loss'].item():.4f}")
                if "distill_loss" in metrics:
                    parts.append(f"distill={metrics['distill_loss'].item():.4f}")
                parts.append(f"total={loss.item():.4f}")
                print(
                    f"Epoch {epoch} [{step_idx}/{total_steps}] ({sec_it:.2f}s/it, ETA {eta_m:.1f}m) " + " ".join(parts),
                    flush=True,
                )

        avg_train = running_loss / max(valid_steps, 1)
        live_val = _evaluate(model, val_loader, device, world_size, amp_dtype)
        with ema.average_parameters(raw_model):
            ema_val = _evaluate(model, val_loader, device, world_size, amp_dtype)

        live_rmse, live_cmr1 = live_val["rmse"], live_val["cmr1"]
        ema_rmse, ema_cmr1 = ema_val["rmse"], ema_val["cmr1"]
        use_ema_rmse = ema_rmse <= live_rmse
        use_ema_cmr1 = ema_cmr1 >= live_cmr1
        eval_rmse = ema_rmse if use_ema_rmse else live_rmse
        eval_cmr1 = ema_cmr1 if use_ema_cmr1 else live_cmr1

        if not freeze_now:
            scheduler.step(eval_rmse)

        improved_cmr1 = eval_cmr1 > best_cmr1
        if improved_cmr1:
            best_cmr1 = eval_cmr1

        improved_rmse = eval_rmse < best_val_loss
        if improved_rmse:
            best_val_loss = eval_rmse
            patience = 0
        elif not freeze_now:
            patience += 1

        if is_main:
            ep_min = (time.time() - t0) / 60.0
            print(
                f"Epoch {epoch} finished in {ep_min:.1f}m | Train={avg_train:.4f}\n"
                f"  Live Val: Coarse={live_val['coarse_rmse']:.4f} | Final RMSE={live_val['rmse']:.4f} | "
                f"CMR@1/2/3/5={live_val['cmr1']:.2f}/{live_val['cmr2']:.2f}/{live_val['cmr3']:.2f}/{live_val['cmr5']:.2f}%\n"
                f"  EMA  Val: Coarse={ema_val['coarse_rmse']:.4f} | Final RMSE={ema_val['rmse']:.4f} | "
                f"CMR@1/2/3/5={ema_val['cmr1']:.2f}/{ema_val['cmr2']:.2f}/{ema_val['cmr3']:.2f}/{ema_val['cmr5']:.2f}%",
                flush=True,
            )
            if writer is not None:
                writer.add_scalar("train/loss", avg_train, epoch)
                for tag, stats_dict in (("live", live_val), ("ema", ema_val)):
                    writer.add_scalar(f"val/{tag}_coarse_rmse", stats_dict["coarse_rmse"], epoch)
                    writer.add_scalar(f"val/{tag}_rmse", stats_dict["rmse"], epoch)
                    writer.add_scalar(f"val/{tag}_cmr1", stats_dict["cmr1"], epoch)
                    writer.add_scalar(f"val/{tag}_cmr2", stats_dict["cmr2"], epoch)
                    writer.add_scalar(f"val/{tag}_cmr3", stats_dict["cmr3"], epoch)
                    writer.add_scalar(f"val/{tag}_cmr5", stats_dict["cmr5"], epoch)

            if improved_cmr1:
                cmr1_src = "ema" if use_ema_cmr1 else "live"
                ctx = ema.average_parameters(raw_model) if use_ema_cmr1 else contextlib.nullcontext()
                with ctx:
                    save_checkpoint(
                        {"model": raw_model.state_dict(), "epoch": epoch, "val_cmr1": best_cmr1, "source": cmr1_src},
                        os.path.join(output_dir, "best_cmr1.pth"),
                    )
            if improved_rmse:
                rmse_src = "ema" if use_ema_rmse else "live"
                ctx = ema.average_parameters(raw_model) if use_ema_rmse else contextlib.nullcontext()
                with ctx:
                    save_checkpoint(
                        {"model": raw_model.state_dict(), "epoch": epoch, "val_loss": best_val_loss, "source": rmse_src},
                        best_ckpt_path,
                    )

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
                    "opt_step": opt_step,
                    "anchor_loaded": anchor_loaded,
                },
                checkpoint_path,
            )
            if (epoch + 1) % int(cfg.optim.checkpoint_freq) == 0:
                shutil.copyfile(checkpoint_path, os.path.join(output_dir, f"backup_ep{epoch}.pth"))

        if (not freeze_now) and patience >= int(cfg.optim.early_stop):
            if is_main:
                print(f"[EarlyStop] No RMSE improvement for {patience} Stage-2 epochs. Stopping.", flush=True)
            break

    if writer is not None:
        writer.close()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
