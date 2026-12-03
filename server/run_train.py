"""Zero-source-edit training launcher for SOMA on an isolated dual-GPU (0,1) server."""
import argparse
import os
import sys


def _default_work_dir():
    base = os.environ.get("BASE", os.environ.get("SOMA_BASE", "/media/ubuntu/data4t/syx"))
    return os.environ.get("WORK", os.environ.get("SOMA_WORK", os.path.join(base, "soma_work")))


def parse_args():
    work = _default_work_dir()
    parser = argparse.ArgumentParser(description="Run SOMA training without modifying upstream source files.")
    parser.add_argument("--gpu", type=str, default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--early-stop", type=int, default=15)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--data-root", type=str, default=os.path.join(work, "sodata"))
    parser.add_argument("--dino-dir", type=str, default=os.path.join(work, "facebookresearch_dinov2_main"))
    return parser.parse_args()


def _configure_env(gpu_id):
    base = os.environ.get("BASE", os.environ.get("SOMA_BASE", "/media/ubuntu/data4t/syx"))
    work = _default_work_dir()
    torch_home = os.environ.setdefault("TORCH_HOME", os.path.join(work, "torch_hub"))
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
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


def _patch_runtime(dino_dir):
    import torch

    # PyTorch 2.6+ removed the verbose argument from ReduceLROnPlateau
    orig_rlr_init = torch.optim.lr_scheduler.ReduceLROnPlateau.__init__

    def patched_rlr_init(self, *args, **kwargs):
        kwargs.pop("verbose", None)
        return orig_rlr_init(self, *args, **kwargs)

    torch.optim.lr_scheduler.ReduceLROnPlateau.__init__ = patched_rlr_init

    # Redirect hardcoded /home/F/.../facebookresearch_dinov2_main without modifying models/encoder.py
    import models.encoder as enc_mod

    orig_hub_load = enc_mod.load

    def patched_hub_load(repo_or_dir, model, *args, **kwargs):
        if "facebookresearch_dinov2_main" in str(repo_or_dir):
            repo_or_dir = dino_dir
        return orig_hub_load(repo_or_dir, model, *args, **kwargs)

    enc_mod.load = patched_hub_load


def main():
    args = parse_args()
    _configure_env(args.gpu)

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

    _patch_runtime(args.dino_dir)
    import train

    config = {
        "data_root": args.data_root,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "epochs": args.epochs,
        "early_stop": args.early_stop,
        "grad_clip": args.grad_clip,
        "warmup_epochs": args.warmup_epochs,
    }
    gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("Active GPU count:", torch.cuda.device_count(), "| Names:", gpu_names)
    print("Training config:", config)
    train.train(config)


if __name__ == "__main__":
    main()
