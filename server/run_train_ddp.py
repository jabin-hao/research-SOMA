"""Zero-source-edit DDP dual-GPU training launcher for SOMA on an isolated server."""
import argparse
import os
import sys
import time


def _default_work_dir():
    base = os.environ.get("BASE", os.environ.get("SOMA_BASE", "/media/ubuntu/data4t/syx"))
    return os.environ.get("WORK", os.environ.get("SOMA_WORK", os.path.join(base, "soma_work")))


def parse_args():
    work = _default_work_dir()
    parser = argparse.ArgumentParser(description="Run SOMA DDP training without modifying upstream source files.")
    parser.add_argument("--per-gpu-batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--early-stop", type=int, default=15)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--data-root", type=str, default=os.path.join(work, "sodata"))
    parser.add_argument("--dino-dir", type=str, default=os.path.join(work, "facebookresearch_dinov2_main"))
    return parser.parse_args()


def _configure_env():
    base = os.environ.get("BASE", os.environ.get("SOMA_BASE", "/media/ubuntu/data4t/syx"))
    work = _default_work_dir()
    torch_home = os.environ.setdefault("TORCH_HOME", os.path.join(work, "torch_hub"))
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("SOMA_GPU_ID", "0,1"))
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


def _evaluate(ddp_model, val_loader, device, world_size):
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from models.loss import flow_loss

    ddp_model.eval()
    total_loss = 0.0
    num_batches = 0
    with torch.no_grad():
        for batch in val_loader:
            sar = batch["sar_transformed"].to(device, non_blocking=True)
            opt = batch["opt_original"].to(device, non_blocking=True)
            gt_flow = batch["warp"].to(device, non_blocking=True).permute(0, 3, 1, 2)

            output = ddp_model(sar, opt)
            pred_flow_up = F.interpolate(
                output["flow_final"], size=gt_flow.shape[2:], mode="bilinear", align_corners=False
            )
            loss = flow_loss(pred_flow_up, gt_flow)["rmse"]
            total_loss += loss.item()
            num_batches += 1

    if world_size > 1:
        stats = torch.tensor([total_loss, float(num_batches)], dtype=torch.float64, device=device)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        return (stats[0] / stats[1]).item()
    return total_loss / max(num_batches, 1)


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
    os.makedirs("checkpoints", exist_ok=True)

    import torch
    import torch.distributed as dist
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler
    from torchvision import transforms

    _patch_dinov2_loader(args.dino_dir)
    from datasets.dataloader import SODataset
    from models.encoder import Encoder
    from models.loss import flow_loss, rb_loss, uni_loss
    from models.matcher import GLAM

    world_size, rank, local_rank, device = _init_distributed()
    is_main = rank == 0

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
        print(
            f"DDP initialized | world_size={world_size} | per_gpu_bs={args.per_gpu_batch_size} "
            f"| global_bs={args.per_gpu_batch_size * world_size} | GPUs={gpu_names}",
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
        optimizer, mode="min", factor=0.5, patience=5
    )
    scaler = torch.amp.GradScaler("cuda")
    base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    start_epoch = 0
    best_val_loss = float("inf")
    patience = 0
    checkpoint_path = "checkpoints/backup.pth"

    if os.path.exists(checkpoint_path):
        if is_main:
            print(f"Loading checkpoint from {checkpoint_path}...", flush=True)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        raw_model.encoder.load_state_dict(checkpoint["encoder"])
        raw_model.matcher.load_state_dict(checkpoint["matcher"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint.get("best_val_loss", best_val_loss)
        patience = checkpoint.get("patience", 0)
        if is_main:
            print(f"Resumed from epoch {start_epoch} (best_val_loss={best_val_loss:.4f})", flush=True)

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
    val_loader = DataLoader(
        val_set,
        batch_size=args.per_gpu_batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=max(1, args.num_workers // 2),
        pin_memory=True,
        drop_last=True,
    )

    total_steps = len(train_loader)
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
        total_loss = 0.0
        epoch_t0 = time.time()

        for step_idx, batch in enumerate(train_loader, start=1):
            sar = batch["sar_transformed"].to(device, non_blocking=True)
            opt = batch["opt_original"].to(device, non_blocking=True)
            gt_flow = batch["warp"].to(device, non_blocking=True).permute(0, 3, 1, 2)

            optimizer.zero_grad()

            with torch.amp.autocast("cuda"):
                output = model(sar, opt)
                pred_flow = output["flow_final"]
                cer = output["certainty"]
                flow_1 = output["flow_1"]
                flow_2 = output["flow_2"]
                flow_4 = output["flow_4"]
                flow_8 = output["flow_8"]
                pred_flow_4 = output["flow_4_pred"]
                delta_flow_4 = output["flow_4_delta"]
                pred_flow_8 = output["flow_8_pred"]
                delta_flow_8 = output["flow_8_delta"]
                delta_flow_2 = output["flow_2_delta"]
                delta_flow_1 = output["flow_1_delta"]

                tf_loss_8 = flow_loss(pred_flow_8, delta_flow_8)
                tf_loss_4 = flow_loss(pred_flow_4, delta_flow_4)
                tf_loss = tf_loss_4["rmse"] + tf_loss_8["rmse"]

                loss_dict = flow_loss(pred_flow, gt_flow, certainty=cer)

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
                uni_loss_val = uni_loss(pred_flow, gt_flow)
                certainty_loss = loss_dict["certainty_loss"]

                loss = (
                    warp_loss
                    + 0.5 * tf_loss
                    + 0.1 * uni_loss_val
                    + 0.1 * delta_supervision
                    + 0.1 * certainty_loss
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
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
            train_stats = torch.tensor([total_loss, float(total_steps)], dtype=torch.float64, device=device)
            dist.all_reduce(train_stats, op=dist.ReduceOp.SUM)
            avg_train_loss = (train_stats[0] / train_stats[1]).item()
        else:
            avg_train_loss = total_loss / max(total_steps, 1)

        val_loss = _evaluate(model, val_loader, device, world_size)
        scheduler.step(val_loss)

        stop_flag = False
        if is_main:
            with open("val_loss.txt", "a", encoding="utf-8") as f:
                f.write(f"Epoch {epoch} | Val Loss: {val_loss:.4f}\n")

            epoch_min = (time.time() - epoch_t0) / 60.0
            print(
                f"Epoch {epoch} finished in {epoch_min:.1f}m | "
                f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f}",
                flush=True,
            )

            torch.save(
                {
                    "epoch": epoch,
                    "encoder": raw_model.encoder.state_dict(),
                    "matcher": raw_model.matcher.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best_val_loss": best_val_loss,
                    "patience": patience,
                },
                checkpoint_path,
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience = 0
                torch.save(
                    {
                        "encoder": raw_model.encoder.state_dict(),
                        "matcher": raw_model.matcher.state_dict(),
                    },
                    "checkpoints/best_modelss_ex.pth",
                )
                print("New best model saved.", flush=True)
            else:
                patience += 1
                if patience >= args.early_stop:
                    print("Early stopping triggered.", flush=True)
                    stop_flag = True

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
