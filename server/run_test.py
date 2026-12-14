"""Zero-source-edit evaluation launcher for SOMA on an isolated dual-GPU (0,1) server."""
import argparse
import importlib.util
import os
import random
import sys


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
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="Run SOMA evaluation without modifying upstream source files.")
    parser.add_argument("--gpu", type=str, default=os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    parser.add_argument("--checkpoint", type=str, default=os.path.join(repo_dir, "checkpoints", "best_modelss_ex.pth"))
    parser.add_argument("--data-root", type=str, default=os.path.join(work, "sodata"))
    parser.add_argument("--dino-dir", type=str, default=os.path.join(work, "facebookresearch_dinov2_main"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers (2 or 0 recommended for Colab).")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument(
        "--per-dataset",
        action="store_true",
        help="Evaluate SEN1-2, WHU-SEN-City, and OSdataset separately with the same seed.",
    )
    return parser.parse_args()


def _configure_env(gpu_id):
    base = _default_base_dir()
    work = _default_work_dir()
    torch_home = os.environ.setdefault("TORCH_HOME", os.path.join(work, "torch_hub"))
    if str(gpu_id).strip():
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id).strip()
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


def _set_seed(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _patch_dinov2_loader(dino_dir):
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

    ckpt_path = args.checkpoint if os.path.isabs(args.checkpoint) else os.path.join(repo_dir, args.checkpoint)

    import torch
    from torch.utils.data import DataLoader
    from torchvision import transforms

    _patch_dinov2_loader(args.dino_dir)
    import test as soma_test

    if not args.per_dataset:
        _set_seed(args.seed)
        test_args = argparse.Namespace(
            data_root=args.data_root,
            batch_size=args.batch_size,
            checkpoint=ckpt_path,
        )
        soma_test.main(test_args)
        return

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
    from models.matcher import GLAM

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    encoder = Encoder().to(device)
    matcher = GLAM().to(device)

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    encoder.load_state_dict(ckpt["encoder"])
    matcher.load_state_dict(ckpt["matcher"])
    print(f"Loaded checkpoint from {ckpt_path}")

    transform = transforms.Compose([transforms.ToTensor()])
    results = {}
    for ds_name in ("SEN1-2", "WHU-SEN-City", "OSdataset"):
        print(f"\n===== Evaluating {ds_name} =====")
        _set_seed(args.seed)
        ds = SODataset(
            root=args.data_root,
            split="test",
            transform=transform,
            apply_transform=True,
            dataset_folder=[ds_name],
        )
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=max(0, args.num_workers))
        results[ds_name] = soma_test.test_model(encoder, matcher, loader, device)

    print("\n===== Per-dataset Average RMSE Summary =====")
    for ds_name, avg_rmse in results.items():
        print(f"  {ds_name:14s}: {avg_rmse:.4f}")


if __name__ == "__main__":
    main()
