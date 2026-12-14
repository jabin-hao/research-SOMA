"""Zero-source-edit DDP dual-GPU training launcher for SOMA on an isolated server."""
import argparse
import contextlib
import importlib.util
import math
import os
import random
import sys
import time


def _default_base_dir():
    for key in ("BASE", "SOMA_BASE"):
        if os.environ.get(key):
            return os.environ[key]
    if os.path.isdir("/media/ubuntu/data4t/syx"):
        return "/media/ubuntu/data4t/syx"
    if os.path.isdir("/content"):
        return "/content/soma_cache"
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(repo_dir, ".soma_cache")


def _default_work_dir():
    base = _default_base_dir()
    return os.environ.get("WORK", os.environ.get("SOMA_WORK", os.path.join(base, "soma_work")))


def parse_args():
    work = _default_work_dir()
    parser = argparse.ArgumentParser(description="Run SOMA DDP training without modifying upstream source files.")
    parser.add_argument("--per-gpu-batch-size", type=int, default=2)
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=1,
        help="Gradient accumulation steps (e.g. --per-gpu-batch-size 1 --grad-accum 4 on single-GPU Colab T4).",
    )
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--early-stop", type=int, default=15)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers (2 or 0 recommended for Colab 12.7GB RAM).")
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--data-root", type=str, default=os.path.join(work, "sodata"))
    parser.add_argument("--dino-dir", type=str, default=os.path.join(work, "facebookresearch_dinov2_main"))
    parser.add_argument("--init-weights", type=str, default="")
    parser.add_argument("--amp-dtype", type=str, choices=["fp16", "bf16", "fp32"], default="fp16")
    parser.add_argument("--safe-loss", action="store_true")
    parser.add_argument(
        "--freeze-bn",
        action="store_true",
        help="Keep all BatchNorm layers in eval() mode during training to preserve running stats for small-batch fine-tuning.",
    )
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--val-log", type=str, default="val_loss.txt")
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument(
        "--max-skip-ratio",
        type=float,
        default=0.05,
        help="If more than this fraction of steps in an epoch are skipped (non-finite loss) or val is non-finite, "
        "exit with code 3 WITHOUT overwriting backup.pth so the launcher can resume from the last good epoch.",
    )
    return parser.parse_args()


def _configure_env():
    base = _default_base_dir()
    work = _default_work_dir()
    torch_home = os.environ.setdefault("TORCH_HOME", os.path.join(work, "torch_hub"))
    if os.environ.get("SOMA_GPU_ID"):
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ["SOMA_GPU_ID"])
    elif os.path.isdir("/media/ubuntu/data4t/syx"):
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1")
    os.environ.setdefault("CUDA_CACHE_PATH", os.path.join(torch_home, "cuda_cache"))
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", os.path.join(torch_home, "torch_extensions"))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(torch_home, "inductor_cache"))
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(torch_home, "triton_cache"))
    os.environ.setdefault("XDG_CACHE_HOME", os.path.join(base, ".cache"))
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("WANDB_DIR", os.path.join(base, ".cache", "wandb"))
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(base, ".cache", "matplotlib"))
    tmp_dir = os.path.join(base, "tmp")
    os.environ.setdefault("TMPDIR", tmp_dir)
    os.environ.setdefault("TEMP", tmp_dir)
    os.environ.setdefault("TMP", tmp_dir)
    if os.path.isdir("/media/ubuntu/data4t/syx"):
        os.environ.setdefault("PYTHONNOUSERSITE", "1")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    for key in (
        "TORCH_HOME",
        "CUDA_CACHE_PATH",
        "TORCH_EXTENSIONS_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "XDG_CACHE_HOME",
        "WANDB_DIR",
        "MPLCONFIGDIR",
        "TMPDIR",
    ):
        os.makedirs(os.environ[key], exist_ok=True)


def _patch_dinov2_loader(dino_dir):
    import models.encoder as enc_mod

    orig_hub_load = enc_mod.load

    def patched_hub_load(repo_or_dir, model, *args, **kwargs):
        if "facebookresearch_dinov2_main" in str(repo_or_dir):
            repo_or_dir = dino_dir
        return orig_hub_load(repo_or_dir, model, *args, **kwargs)

    enc_mod.load = patched_hub_load


def _init_distributed():
    import torch
    import torch.distributed as dist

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


def _safe_flow_loss(pred_flow, gt_flow, certainty=None, eps=1e-8):
    import torch
    import torch.nn.functional as F

    epe_sq = (pred_flow - gt_flow).pow(2).sum(dim=1)
    rmse = torch.sqrt(epe_sq.mean() + eps)
    result = {"rmse": rmse}
    if certainty is not None:
        epe = torch.sqrt(epe_sq + eps).unsqueeze(1)
        gt_target = torch.exp(-epe)
        result["certainty_loss"] = F.mse_loss(torch.sigmoid(certainty), gt_target)
    return result


def _safe_uni_loss(flow_pred, flow_gt, num_patches=4, eps=1e-8):
    import torch

    bsz, _, height, width = flow_pred.shape
    patch_h = height // num_patches
    patch_w = width // num_patches
    losses = []
    for b in range(bsz):
        patch_rmses = []
        for i in range(num_patches):
            for j in range(num_patches):
                pred_patch = flow_pred[b, :, i * patch_h : (i + 1) * patch_h, j * patch_w : (j + 1) * patch_w]
                gt_patch = flow_gt[b, :, i * patch_h : (i + 1) * patch_h, j * patch_w : (j + 1) * patch_w]
                error = torch.sqrt((pred_patch - gt_patch).pow(2).sum(dim=0) + eps)
                patch_rmses.append(error.mean())
        stacked = torch.stack(patch_rmses)
        losses.append(torch.sqrt(stacked.var(unbiased=True) + eps))
    return torch.mean(torch.stack(losses))


def _evaluate(ddp_model, val_loader, device, world_size, amp_dtype):
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    ddp_model.eval()
    total_loss = 0.0
    num_batches = 0
    total_imgs = 0
    cmr1_imgs = 0
    with torch.no_grad():
        for batch in val_loader:
            sar = batch["sar_transformed"].to(device, non_blocking=True)
            opt = batch["opt_original"].to(device, non_blocking=True)
            gt_flow = batch["warp"].to(device, non_blocking=True).permute(0, 3, 1, 2)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                output = ddp_model(sar, opt)
            pred_flow_up = F.interpolate(
                output["flow_final"].float(), size=gt_flow.shape[2:], mode="bilinear", align_corners=False
            )
            sq_err = (pred_flow_up - gt_flow.float()).pow(2).sum(dim=1)
            batch_rmse = torch.sqrt(sq_err.mean() + 1e-8)
            img_rmses = torch.sqrt(sq_err.view(sq_err.size(0), -1).mean(dim=1) + 1e-8)

            total_loss += batch_rmse.item()
            num_batches += 1
            total_imgs += sq_err.size(0)
            cmr1_imgs += int((img_rmses < 1.0).sum().item())

    if world_size > 1:
        stats = torch.tensor(
            [total_loss, float(num_batches), float(cmr1_imgs), float(total_imgs)],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        val_rmse = (stats[0] / stats[1]).item()
        val_cmr1 = 100.0 * (stats[2] / max(stats[3], 1.0)).item()
        return val_rmse, val_cmr1
    return total_loss / max(num_batches, 1), 100.0 * cmr1_imgs / max(total_imgs, 1)


def main():
    args = parse_args()
    _configure_env()

    try:
        import cv2

        cv2.setNumThreads(0)
        cv2.ocl.setUseOpenCL(False)
    except ImportError:
        pass

    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if sys.path[0] != repo_dir:
        sys.path.insert(0, repo_dir)
    os.chdir(repo_dir)
    os.makedirs(args.save_dir, exist_ok=True)
    val_log_dir = os.path.dirname(os.path.abspath(args.val_log))
    if val_log_dir:
        os.makedirs(val_log_dir, exist_ok=True)

    import torch
    import torch.distributed as dist
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler
    from torchvision import transforms

    _patch_dinov2_loader(args.dino_dir)
    try:
        from datasets.dataloader import SODataset
    except Exception:
        dl_spec = importlib.util.spec_from_file_location(
            "soma_local_dataloader", os.path.join(repo_dir, "datasets", "dataloader.py")
        )
        dl_mod = importlib.util.module_from_spec(dl_spec)
        dl_spec.loader.exec_module(dl_mod)
        SODataset = dl_mod.SODataset
    from models.encoder import Encoder
    from models.loss import flow_loss, rb_loss, uni_loss
    from models.matcher import GLAM

    if args.amp_dtype == "fp32":
        amp_dtype = torch.float32
    elif args.amp_dtype == "bf16":
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16
    use_scaler = args.amp_dtype == "fp16"
    flow_loss_fn = _safe_flow_loss if args.safe_loss else flow_loss
    uni_loss_fn = _safe_uni_loss if args.safe_loss else uni_loss

    world_size, rank, local_rank, device = _init_distributed()
    is_main = rank == 0

    # Same seed on all ranks => identical random init of Encoder/GLAM (DDP also broadcasts rank-0 weights).
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    class _SOMADDPModel(nn.Module):
        def __init__(self, encoder, matcher):
            super().__init__()
            self.encoder = encoder
            self.matcher = matcher

        def forward(self, sar, opt):
            feats_sar = self.encoder(sar, "sar")["sar"]
            feats_opt = self.encoder(opt, "opt")["opt"]
            return self.matcher(feats_sar, feats_opt)

    base_model = _SOMADDPModel(Encoder(), GLAM()).to(device)
    if world_size > 1:
        model = DDP(
            base_model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
        )
        raw_model = model.module
    else:
        model = base_model
        raw_model = base_model

    if is_main:
        gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        accum_steps = max(1, args.grad_accum)
        effective_bs = args.per_gpu_batch_size * world_size * accum_steps
        print(
            f"DDP initialized | world_size={world_size} | per_gpu_bs={args.per_gpu_batch_size} "
            f"| grad_accum={accum_steps} | effective_bs={effective_bs} | amp={args.amp_dtype} "
            f"| safe_loss={args.safe_loss} | freeze_bn={args.freeze_bn} | save_dir={args.save_dir} | GPUs={gpu_names}",
            flush=True,
        )
        print(
            f"Using TF32: {torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32} "
            f"| CUDNN Benchmark: {torch.backends.cudnn.benchmark}",
            flush=True,
        )

    optimizer = torch.optim.AdamW(
        [
            {"params": raw_model.matcher.parameters(), "lr": args.lr},
            {"params": raw_model.encoder.parameters(), "lr": args.lr * 0.5},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    start_epoch = 0
    best_val_loss = float("inf")
    best_cmr1 = -1.0
    patience = 0
    checkpoint_path = os.path.join(args.save_dir, "backup.pth")
    best_ckpt_path = os.path.join(args.save_dir, "best_modelss_ex.pth")
    loaded_init_weights = False

    if os.path.exists(checkpoint_path):
        if is_main:
            print(f"Loading checkpoint from {checkpoint_path}...", flush=True)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        raw_model.encoder.load_state_dict(checkpoint["encoder"])
        raw_model.matcher.load_state_dict(checkpoint["matcher"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if use_scaler and "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint.get("best_val_loss", best_val_loss)
        best_cmr1 = checkpoint.get("best_cmr1", best_cmr1)
        patience = checkpoint.get("patience", 0)
        if is_main:
            print(f"Resumed from epoch {start_epoch} (best_val_loss={best_val_loss:.4f})", flush=True)
    elif args.init_weights:
        init_path = args.init_weights if os.path.isabs(args.init_weights) else os.path.join(repo_dir, args.init_weights)
        if not os.path.exists(init_path):
            raise FileNotFoundError(f"Initial weights not found: {init_path}")
        if is_main:
            print(f"Initializing model weights from {init_path}...", flush=True)
        init_ckpt = torch.load(init_path, map_location=device)
        raw_model.encoder.load_state_dict(init_ckpt["encoder"])
        raw_model.matcher.load_state_dict(init_ckpt["matcher"])
        loaded_init_weights = True

    transform = transforms.Compose([transforms.ToTensor()])
    train_set = SODataset(
        root=args.data_root,
        split="train",
        transform=transform,
        apply_transform=True,
        dataset_folder=["SEN1-2"],
    )
    val_set = SODataset(
        root=args.data_root,
        split="val",
        transform=transform,
        apply_transform=True,
        dataset_folder=["SEN1-2"],
    )

    if world_size > 1:
        train_sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank, shuffle=True)
        val_sampler = DistributedSampler(val_set, num_replicas=world_size, rank=rank, shuffle=False)
    else:
        train_sampler = None
        val_sampler = None

    train_loader = DataLoader(
        train_set,
        batch_size=args.per_gpu_batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_workers = 0 if args.num_workers <= 0 else max(1, args.num_workers // 2)
    val_loader = DataLoader(
        val_set,
        batch_size=args.per_gpu_batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=val_workers,
        pin_memory=True,
        drop_last=True,
    )

    total_steps = len(train_loader)

    if loaded_init_weights and start_epoch == 0:
        init_val_loss, init_cmr1 = _evaluate(model, val_loader, device, world_size, amp_dtype)
        best_val_loss = init_val_loss
        best_cmr1 = init_cmr1
        if is_main:
            with open(args.val_log, "a", encoding="utf-8") as f:
                f.write(f"Init Baseline | Val Loss: {init_val_loss:.4f} | Val CMR@1px: {init_cmr1:.2f}%\n")
            torch.save(
                {
                    "encoder": raw_model.encoder.state_dict(),
                    "matcher": raw_model.matcher.state_dict(),
                },
                best_ckpt_path,
            )
            print(
                f"Initial baseline before fine-tuning | Val Loss: {init_val_loss:.4f} "
                f"| Val CMR@1px: {init_cmr1:.2f}% -> copied to {best_ckpt_path}",
                flush=True,
            )

    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        if epoch < args.warmup_epochs:
            factor = float(epoch + 1) / args.warmup_epochs
            for base_lr, pg in zip(base_lrs, optimizer.param_groups):
                pg["lr"] = base_lr * factor

        if is_main:
            lrs = [pg["lr"] for pg in optimizer.param_groups]
            print(f"Epoch {epoch} — LR groups: {lrs} | steps/gpu={total_steps}", flush=True)

        model.train()
        if args.freeze_bn:
            for m in raw_model.modules():
                if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                    m.eval()
        total_loss = 0.0
        valid_steps = 0
        skipped_steps = 0
        accum_steps = max(1, args.grad_accum)
        accum_count = 0
        epoch_t0 = time.time()
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader, start=1):
            sar = batch["sar_transformed"].to(device, non_blocking=True)
            opt = batch["opt_original"].to(device, non_blocking=True)
            gt_flow = batch["warp"].to(device, non_blocking=True).permute(0, 3, 1, 2)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                output = model(sar, opt)

            pred_flow = output["flow_final"].float()
            cer = output["certainty"].float()
            flow_1 = output["flow_1"].float()
            flow_2 = output["flow_2"].float()
            flow_4 = output["flow_4"].float()
            flow_8 = output["flow_8"].float()
            pred_flow_4 = output["flow_4_pred"].float()
            delta_flow_4 = output["flow_4_delta"].float()
            pred_flow_8 = output["flow_8_pred"].float()
            delta_flow_8 = output["flow_8_delta"].float()
            delta_flow_2 = output["flow_2_delta"].float()
            delta_flow_1 = output["flow_1_delta"].float()

            tf_loss_8 = flow_loss_fn(pred_flow_8, delta_flow_8)
            tf_loss_4 = flow_loss_fn(pred_flow_4, delta_flow_4)
            tf_loss = tf_loss_4["rmse"] + tf_loss_8["rmse"]

            loss_dict = flow_loss_fn(pred_flow, gt_flow, certainty=cer)

            delta_flow_8 = F.interpolate(delta_flow_8, size=(512, 512), mode="bilinear", align_corners=False)
            delta_flow_4 = F.interpolate(delta_flow_4, size=(512, 512), mode="bilinear", align_corners=False)

            delta_supervision_8 = F.l1_loss(delta_flow_8, gt_flow - flow_8)
            delta_supervision_4 = F.l1_loss(delta_flow_4, gt_flow - flow_4)
            delta_supervision_2 = F.l1_loss(delta_flow_2, gt_flow - flow_2)
            delta_supervision_1 = F.l1_loss(delta_flow_1, gt_flow - flow_1)
            delta_supervision = (
                0.125 * delta_supervision_8
                + 0.25 * delta_supervision_4
                + 0.5 * delta_supervision_2
                + delta_supervision_1
            )

            warp_rmse = loss_dict["rmse"]
            warp_loss = rb_loss(pred_flow, gt_flow)
            uni_loss_val = uni_loss_fn(pred_flow, gt_flow)
            certainty_loss = loss_dict["certainty_loss"]

            loss = (
                warp_loss
                + 0.5 * tf_loss
                + 0.1 * uni_loss_val
                + 0.1 * delta_supervision
                + 0.1 * certainty_loss
            )

            is_bad = 0 if torch.isfinite(loss) else 1
            if world_size > 1:
                bad_tensor = torch.tensor(is_bad, dtype=torch.int32, device=device)
                dist.all_reduce(bad_tensor, op=dist.ReduceOp.MAX)
                is_bad = int(bad_tensor.item())

            if is_bad:
                skipped_steps += 1
                if is_main:
                    print(f"[Warning] Epoch {epoch} step {step_idx}: non-finite loss detected, skipping step.", flush=True)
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
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0

            total_loss += loss.item()
            valid_steps += 1
            if is_main and (step_idx == 1 or step_idx % args.log_interval == 0 or step_idx == total_steps):
                elapsed = time.time() - epoch_t0
                sec_per_it = elapsed / step_idx
                eta_min = sec_per_it * (total_steps - step_idx) / 60.0
                print(
                    f"Epoch {epoch} [{step_idx}/{total_steps}] "
                    f"({sec_per_it:.2f}s/it, ETA {eta_min:.1f}m) "
                    f"warp={warp_rmse.item():.4f} total={loss.item():.4f}",
                    flush=True,
                )

        if world_size > 1:
            train_stats = torch.tensor([total_loss, float(valid_steps)], dtype=torch.float64, device=device)
            dist.all_reduce(train_stats, op=dist.ReduceOp.SUM)
            avg_train_loss = (train_stats[0] / max(train_stats[1], 1.0)).item()
        else:
            avg_train_loss = total_loss / max(valid_steps, 1)

        val_loss, val_cmr1 = _evaluate(model, val_loader, device, world_size, amp_dtype)

        # Guard: never persist a diverged epoch. Exit 3 => launcher resumes from the previous good backup.pth.
        bad_epoch = (not math.isfinite(val_loss)) or (skipped_steps > args.max_skip_ratio * max(total_steps, 1))
        if world_size > 1:
            bad_t = torch.tensor(1 if bad_epoch else 0, dtype=torch.int32, device=device)
            dist.all_reduce(bad_t, op=dist.ReduceOp.MAX)
            bad_epoch = bool(bad_t.item())
        if bad_epoch:
            if is_main:
                print(
                    f"[FATAL] Epoch {epoch}: diverged (val_loss={val_loss}, skipped={skipped_steps}/{total_steps}). "
                    f"backup.pth NOT overwritten; exiting with code 3 for resume.",
                    flush=True,
                )
            if world_size > 1:
                dist.destroy_process_group()
            sys.exit(3)

        scheduler.step(val_loss)

        stop_flag = False
        if is_main:
            with open(args.val_log, "a", encoding="utf-8") as f:
                f.write(f"Epoch {epoch} | Val Loss: {val_loss:.4f} | Val CMR@1px: {val_cmr1:.2f}%\n")

            epoch_min = (time.time() - epoch_t0) / 60.0
            print(
                f"Epoch {epoch} finished in {epoch_min:.1f}m | Train Loss: {avg_train_loss:.4f} "
                f"| Val Loss: {val_loss:.4f} | Val CMR@1px: {val_cmr1:.2f}% (skipped={skipped_steps})",
                flush=True,
            )

            if val_cmr1 > best_cmr1:
                best_cmr1 = val_cmr1
                torch.save(
                    {
                        "encoder": raw_model.encoder.state_dict(),
                        "matcher": raw_model.matcher.state_dict(),
                    },
                    os.path.join(args.save_dir, "best_cmr1.pth"),
                )
                print(f"New best Val CMR@1px={best_cmr1:.2f}% saved to best_cmr1.pth.", flush=True)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience = 0
                torch.save(
                    {
                        "encoder": raw_model.encoder.state_dict(),
                        "matcher": raw_model.matcher.state_dict(),
                    },
                    best_ckpt_path,
                )
                print(f"New best model saved to {best_ckpt_path}.", flush=True)
            else:
                patience += 1
                # --early-stop 0 (or negative) disables early stopping: always train to --epochs.
                if args.early_stop > 0 and patience >= args.early_stop:
                    print("Early stopping triggered.", flush=True)
                    stop_flag = True

            # Save resume state LAST so best_val_loss/best_cmr1/patience are up to date; write atomically.
            tmp_path = checkpoint_path + ".tmp"
            torch.save(
                {
                    "epoch": epoch,
                    "encoder": raw_model.encoder.state_dict(),
                    "matcher": raw_model.matcher.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best_val_loss": best_val_loss,
                    "best_cmr1": best_cmr1,
                    "patience": patience,
                },
                tmp_path,
            )
            os.replace(tmp_path, checkpoint_path)

        if world_size > 1:
            stop_tensor = torch.tensor(1 if stop_flag else 0, dtype=torch.int32, device=device)
            dist.broadcast(stop_tensor, src=0)
            stop_flag = bool(stop_tensor.item())

        if stop_flag:
            break

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
