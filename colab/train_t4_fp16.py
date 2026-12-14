"""Single-GPU Colab Free T4 fp16 + safe_loss resume fine-tuning launcher (auto-resumes from Drive backup.pth)."""
import argparse
import os
import shutil
import subprocess
import sys


def parse_args():
    parser = argparse.ArgumentParser(
        description="Resume SOMA Ep.38 weights on Colab Free T4 with fp16 + safe_loss and Drive checkpointing."
    )
    parser.add_argument("--data-root", type=str, default="/content/sodata")
    parser.add_argument("--dino-dir", type=str, default="/content/dinov2")
    parser.add_argument("--init-weights", type=str, default="/content/drive/MyDrive/paper/SOMA_workspace/colab_t4/best_epoch38_rmse0.9030.pth")
    parser.add_argument("--save-dir", type=str, default="/content/drive/MyDrive/paper/SOMA_workspace/colab_t4/ckpt_ft1px_fp16")
    parser.add_argument("--val-log", type=str, default="/content/drive/MyDrive/paper/SOMA_workspace/colab_t4/val_loss_ft1px_fp16.txt")
    parser.add_argument("--per-gpu-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4, help="Default 1x4=4 effective batch size.")
    parser.add_argument("--num-workers", type=int, default=2, help="Use 2 or 0 to stay inside Colab 12.7 GB RAM.")
    parser.add_argument(
        "--amp-dtype",
        type=str,
        choices=["fp32", "fp16"],
        default="fp32",
        help="Default fp32 avoids fp16 backward overflow and bf16 7-bit quantization on T4.",
    )
    parser.add_argument("--lr", type=float, default=1.25e-5)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--early-stop", type=int, default=0, help="0 disables early stopping.")
    parser.add_argument("--lr-patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--log-interval", type=int, default=50)
    return parser.parse_args()


def _stage_init_to_local(init_weights):
    """Copy Drive init checkpoint to /content local SSD once for faster load; leave backup.pth on Drive."""
    if not init_weights or not os.path.isfile(init_weights):
        return init_weights
    if init_weights.startswith("/content/drive/") and os.path.isdir("/content"):
        local_dir = "/content/soma_cache"
        os.makedirs(local_dir, exist_ok=True)
        local_path = os.path.join(local_dir, os.path.basename(init_weights))
        if not os.path.isfile(local_path) or os.path.getsize(local_path) != os.path.getsize(init_weights):
            print(f"[Stage] Copying {init_weights} -> {local_path} for fast SSD load...", flush=True)
            shutil.copy2(init_weights, local_path)
        return local_path
    return init_weights


def main():
    args = parse_args()
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ddp_script = os.path.join(repo_dir, "server", "run_train_ddp.py")
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.val_log)), exist_ok=True)

    backup_ckpt = os.path.join(args.save_dir, "backup.pth")
    if os.path.isfile(backup_ckpt):
        print(f"[Resume] Found existing Drive checkpoint: {backup_ckpt} (auto-resuming).", flush=True)
        staged_init = args.init_weights
    else:
        if not os.path.isfile(args.init_weights):
            raise FileNotFoundError(f"Initial Ep.38 weights not found: {args.init_weights}")
        staged_init = _stage_init_to_local(args.init_weights)
        print(f"[Init] Starting fp16+safe_loss fine-tuning from Ep.38 weights: {staged_init}", flush=True)

    eff_bs = args.per_gpu_batch_size * max(1, args.grad_accum)
    print(
        f"[Config] amp={args.amp_dtype} + safe_loss (bf16 forbidden on T4) | bs={args.per_gpu_batch_size} x accum={args.grad_accum} "
        f"(effective_bs={eff_bs}) | workers={args.num_workers} | lr={args.lr} | epochs={args.epochs}",
        flush=True,
    )

    env = os.environ.copy()
    if os.path.isdir("/content"):
        env.setdefault("SOMA_BASE", "/content/soma_cache")
    env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    env.setdefault("WANDB_MODE", "disabled")

    cmd = [
        sys.executable,
        "-u",
        ddp_script,
        "--data-root", args.data_root,
        "--dino-dir", args.dino_dir,
        "--init-weights", staged_init,
        "--per-gpu-batch-size", str(args.per_gpu_batch_size),
        "--grad-accum", str(args.grad_accum),
        "--num-workers", str(args.num_workers),
        "--amp-dtype", args.amp_dtype,
        "--safe-loss",
        "--lr", str(args.lr),
        "--warmup-epochs", str(args.warmup_epochs),
        "--epochs", str(args.epochs),
        "--early-stop", str(args.early_stop),
        "--lr-patience", str(args.lr_patience),
        "--seed", str(args.seed),
        "--log-interval", str(args.log_interval),
        "--save-dir", args.save_dir,
        "--val-log", args.val_log,
    ]
    raise SystemExit(subprocess.run(cmd, env=env).returncode)


if __name__ == "__main__":
    main()
