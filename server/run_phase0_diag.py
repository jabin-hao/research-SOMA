"""Zero-source-edit Phase 0 boundary diagnostic runner for SOMA (Colab T4 & lab server)."""
import argparse
import csv
import importlib.util
import json
import os
import random
import sys
import time


def _default_work_dir():
    base = os.environ.get("BASE", os.environ.get("SOMA_BASE", "/media/ubuntu/data4t/syx"))
    return os.environ.get("WORK", os.environ.get("SOMA_WORK", os.path.join(base, "soma_work")))


def parse_args():
    work = _default_work_dir()
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(
        description="Run SOMA Phase 0 compute bill, failure-boundary sweeps (rotation/scale/speckle), and checkerboard vis."
    )
    parser.add_argument("--checkpoint", type=str, default=os.path.join(repo_dir, "checkpoints", "best_modelss_ex.pth"))
    parser.add_argument("--data-root", type=str, default=os.path.join(work, "sodata"))
    parser.add_argument("--dino-dir", type=str, default=os.path.join(work, "facebookresearch_dinov2_main"))
    parser.add_argument("--out-dir", type=str, default=os.path.join(repo_dir, "phase0_diag"))
    parser.add_argument("--gpu", type=str, default="", help="Optional CUDA_VISIBLE_DEVICES override (e.g. '0').")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size for inference (2 is safe on Colab T4 16GB).")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap per sweep (0 = full dataset).")
    parser.add_argument("--skip-baseline", action="store_true", help="Skip 3-dataset baseline sweep and run SEN1-2 boundary sweeps only.")
    parser.add_argument("--vis-count", type=int, default=3, help="Number of success/failure checkerboard figures per selected sweep.")
    return parser.parse_args()


def _configure_env(out_dir, gpu):
    if gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    default_base = "/media/ubuntu/data4t/syx"
    if not os.path.isdir(default_base):
        fallback_base = os.path.join(os.path.dirname(os.path.abspath(out_dir)), ".soma_cache")
        base = os.environ.setdefault("SOMA_BASE", fallback_base)
    else:
        base = os.environ.get("BASE", os.environ.get("SOMA_BASE", default_base))
    work = os.environ.get("WORK", os.environ.get("SOMA_WORK", os.path.join(base, "soma_work")))
    torch_home = os.environ.setdefault("TORCH_HOME", os.path.join(work, "torch_hub"))
    os.environ.setdefault("CUDA_CACHE_PATH", os.path.join(torch_home, "cuda_cache"))
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", os.path.join(torch_home, "torch_extensions"))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(torch_home, "inductor_cache"))
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(torch_home, "triton_cache"))
    os.environ.setdefault("XDG_CACHE_HOME", os.path.join(base, ".cache"))
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(base, ".cache", "matplotlib"))
    tmp_dir = os.path.join(base, "tmp")
    os.environ.setdefault("TMPDIR", tmp_dir)
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    for key in ("TORCH_HOME", "CUDA_CACHE_PATH", "TORCH_EXTENSIONS_DIR", "XDG_CACHE_HOME", "MPLCONFIGDIR", "TMPDIR"):
        os.makedirs(os.environ[key], exist_ok=True)


def _set_seed(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _load_so_dataset_cls(repo_dir):
    """Load local datasets/dataloader.py even if HuggingFace `datasets` shadows the package."""
    try:
        from datasets.dataloader import SODataset
        return SODataset
    except Exception:
        dl_path = os.path.join(repo_dir, "datasets", "dataloader.py")
        spec = importlib.util.spec_from_file_location("soma_local_dataloader", dl_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.SODataset


def _patch_dinov2_loader(dino_dir):
    import models.encoder as enc_mod

    orig_load = enc_mod.load

    def patched_load(repo_or_dir, model, *args, **kwargs):
        if "facebookresearch_dinov2_main" in str(repo_or_dir):
            repo_or_dir = dino_dir
        return orig_load(repo_or_dir, model, *args, **kwargs)

    enc_mod.load = patched_load


def _patch_dataset_transform(SODataset, angle_range, trans_range, scale_range):
    import cv2
    import numpy as np
    from PIL import Image

    def apply_geometric_transform(self, img):
        img_np = np.array(img)
        h, w, _ = img_np.shape
        angle = np.random.uniform(*angle_range)
        tx = np.random.uniform(*trans_range)
        ty = np.random.uniform(*trans_range)
        scale = np.random.uniform(*scale_range)
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, scale)
        M[:, 2] += [tx, ty]
        flow = self.compute_flow_map(h, w, M)
        transformed_img = cv2.warpAffine(img_np, M, (w, h), flags=cv2.INTER_LINEAR)
        return Image.fromarray(transformed_img), flow, M

    SODataset.apply_geometric_transform = apply_geometric_transform


def _profile_compute(encoder, matcher, device):
    import torch

    total_params = sum(p.numel() for p in encoder.parameters()) + sum(p.numel() for p in matcher.parameters())
    trainable_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad) + sum(
        p.numel() for p in matcher.parameters() if p.requires_grad
    )
    frozen_params = total_params - trainable_params

    encoder.eval()
    matcher.eval()
    dummy_sar = torch.randn(1, 3, 512, 512, device=device)
    dummy_opt = torch.randn(1, 3, 512, 512, device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for _ in range(5):
            fs = encoder(dummy_sar, label="sar")["sar"]
            fo = encoder(dummy_opt, label="opt")["opt"]
            _ = matcher(fs, fo)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        n_runs = 20
        for _ in range(n_runs):
            fs = encoder(dummy_sar, label="sar")["sar"]
            fo = encoder(dummy_opt, label="opt")["opt"]
            _ = matcher(fs, fo)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    return {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "total_params_m": round(total_params / 1e6, 2),
        "trainable_params_m": round(trainable_params / 1e6, 2),
        "frozen_dinov2_params_m": round(frozen_params / 1e6, 2),
        "peak_vram_mb_bs1_512": round(peak_mb, 1),
        "latency_ms_per_pair_512": round(dt_ms, 2),
    }


def _save_checkerboard_panel(sar_t, warped_opt_t, err_map_t, rmse_val, out_path, title_prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    sar_np = sar_t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    wopt_np = warped_opt_t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    err_np = err_map_t.detach().cpu().numpy()

    H, W, _ = sar_np.shape
    tile = max(H // 8, 1)
    yy, xx = np.meshgrid(np.arange(H) // tile, np.arange(W) // tile, indexing="ij")
    mask = ((yy + xx) % 2 == 0)[..., None]
    checker = np.where(mask, sar_np, wopt_np)

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.0), dpi=180)
    axes[0].imshow(sar_np)
    axes[0].set_title("SAR Input (Transformed)", fontsize=10)
    axes[1].imshow(wopt_np)
    axes[1].set_title("Pred Warped Optical", fontsize=10)
    axes[2].imshow(checker)
    axes[2].set_title("8x8 Checkerboard", fontsize=10)
    im = axes[3].imshow(err_np, cmap="inferno", vmin=0.0, vmax=max(5.0, float(np.percentile(err_np, 98))))
    axes[3].set_title(f"Error Map (RMSE={rmse_val:.2f}px)", fontsize=10)
    fig.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title_prefix, fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _eval_sweep(
    encoder,
    matcher,
    SODataset,
    warp_image_fn,
    device,
    data_root,
    ds_name,
    angle_range,
    trans_range,
    scale_range,
    speckle_sigma=0.0,
    batch_size=2,
    seed=2025,
    max_samples=0,
    vis_mode=None,
    vis_dir="",
    vis_count=0,
    sweep_tag="",
):
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Subset
    from torchvision import transforms

    ds_dir = os.path.join(data_root, ds_name)
    if not os.path.isdir(ds_dir):
        print(f"[Skip] {ds_name} not found under {data_root}", flush=True)
        return None

    _patch_dataset_transform(SODataset, angle_range, trans_range, scale_range)
    _set_seed(seed)
    ds = SODataset(
        root=data_root,
        split="test",
        transform=transforms.Compose([transforms.ToTensor()]),
        apply_transform=True,
        dataset_folder=[ds_name],
    )
    if max_samples > 0 and max_samples < len(ds):
        ds = Subset(ds, list(range(max_samples)))

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    noise_gen = torch.Generator(device="cpu").manual_seed(seed + 999)

    encoder.eval()
    matcher.eval()
    whole_rmses, valid_rmses, valid_ratios = [], [], []
    vis_candidates = []
    seen = 0
    t0 = time.time()

    with torch.no_grad():
        for batch in loader:
            sar = batch["sar_transformed"].to(device)
            if speckle_sigma > 0.0:
                noise = torch.randn(sar.shape, generator=noise_gen, dtype=sar.dtype).to(device)
                sar = torch.clamp(sar * (1.0 + speckle_sigma * noise), 0.0, 1.0)
            opt = batch["opt_original"].to(device)
            gt_flow = batch["warp"].permute(0, 3, 1, 2).to(device)
            M_batch = batch["M"].numpy()

            feats_sar = encoder(sar, label="sar")["sar"]
            feats_opt = encoder(opt, label="opt")["opt"]
            pred_flow = matcher(feats_sar, feats_opt)["flow_final"]
            pred_flow_up = F.interpolate(pred_flow, size=gt_flow.shape[2:], mode="bilinear", align_corners=False)

            H, W = gt_flow.shape[2], gt_flow.shape[3]
            for i in range(sar.size(0)):
                diff = pred_flow_up[i] - gt_flow[i]
                err2 = torch.sum(diff ** 2, dim=0)
                w_rmse = float(torch.sqrt(err2.mean()).item())
                whole_rmses.append(w_rmse)

                vmask_np = (
                    cv2.warpAffine(np.ones((H, W), dtype=np.float32), M_batch[i].astype(np.float64), (W, H), flags=cv2.INTER_LINEAR)
                    > 0.99
                )
                vmask = torch.from_numpy(vmask_np).to(device)
                valid_ratios.append(float(vmask.float().mean().item()))
                v_rmse = float(torch.sqrt(err2[vmask].mean()).item()) if vmask.any() else w_rmse
                valid_rmses.append(v_rmse)

                if vis_mode and vis_count > 0:
                    wopt = warp_image_fn(opt[i : i + 1], pred_flow_up[i : i + 1])[0]
                    emap = torch.sqrt(err2)
                    entry = (w_rmse, seen, sar[i].cpu(), wopt.cpu(), emap.cpu())
                    vis_candidates.append(entry)
                    reverse = vis_mode == "worst"
                    vis_candidates.sort(key=lambda x: x[0], reverse=reverse)
                    if len(vis_candidates) > vis_count:
                        vis_candidates.pop()
                seen += 1

    if vis_candidates and vis_dir:
        os.makedirs(vis_dir, exist_ok=True)
        for rank, (rmse_v, idx_v, s_t, wo_t, em_t) in enumerate(vis_candidates, start=1):
            fname = f"{sweep_tag}_{vis_mode}{rank}_idx{idx_v}_rmse{rmse_v:.2f}.png"
            _save_checkerboard_panel(s_t, wo_t, em_t, rmse_v, os.path.join(vis_dir, fname), f"{sweep_tag} | sample #{idx_v}")

    dt = time.time() - t0
    w_arr = np.array(whole_rmses, dtype=np.float64)
    v_arr = np.array(valid_rmses, dtype=np.float64)

    def _stats(arr):
        return {
            "avg_rmse": round(float(arr.mean()), 4),
            "lt5_avg_rmse": round(float(arr[arr < 5].mean()), 4) if np.any(arr < 5) else None,
            "cmr1": round(float((arr < 1).mean() * 100.0), 2),
            "cmr2": round(float((arr < 2).mean() * 100.0), 2),
            "cmr3": round(float((arr < 3).mean() * 100.0), 2),
            "cmr5": round(float((arr < 5).mean() * 100.0), 2),
        }

    return {
        "sweep": sweep_tag,
        "dataset": ds_name,
        "n": int(len(w_arr)),
        "sec": round(dt, 1),
        "valid_area_pct": round(float(np.mean(valid_ratios) * 100.0), 1),
        "whole": _stats(w_arr),
        "valid": _stats(v_arr),
    }


def _plot_boundary_curves(results, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = [
        ("Rotation Sweep (±32px, s=1.0)", "rot_", [r"±5°", r"±20°", r"±45°", r"±90°"]),
        ("Scale Sweep (±5°, ±32px)", "scale_", ["s=1.0", "[0.95,1.05]", "[0.9,1.1]", "[0.8,1.2]"]),
        ("SAR Speckle Sweep (±20°, ±50px)", "speckle_", [r"$\sigma$=0", r"$\sigma$=0.1", r"$\sigma$=0.2", r"$\sigma$=0.35"]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=220)
    for ax, (title, prefix, xlabels) in zip(axes, groups):
        sub = [r for r in results if r and r["sweep"].startswith(prefix)]
        if not sub:
            ax.set_visible(False)
            continue
        xs = list(range(len(sub)))
        cmr1 = [r["whole"]["cmr1"] for r in sub]
        cmr5 = [r["whole"]["cmr5"] for r in sub]
        rmse = [r["whole"]["avg_rmse"] for r in sub]

        l1 = ax.plot(xs, cmr1, marker="o", lw=2.0, color="#1f77b4", label="CMR@1px (%)")
        l2 = ax.plot(xs, cmr5, marker="s", lw=2.0, color="#2ca02c", label="CMR@5px (%)")
        ax.set_ylim(-4, 106)
        ax.set_ylabel("CMR (%)", fontsize=10)
        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels[: len(xs)], fontsize=9)
        ax.grid(alpha=0.3, linestyle="--")
        ax.set_title(title, fontsize=10.5, fontweight="bold")

        ax2 = ax.twinx()
        l3 = ax2.plot(xs, rmse, marker="^", lw=1.8, linestyle="--", color="#d62728", label="Avg RMSE (px)")
        ax2.set_ylabel("Avg RMSE (px)", fontsize=10, color="#d62728")
        ax2.tick_params(axis="y", colors="#d62728")

        lines = l1 + l2 + l3
        ax.legend(lines, [ln.get_label() for ln in lines], loc="lower left", fontsize=8.2, frameon=True)

    plt.tight_layout()
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved boundary curve plot: {out_png}", flush=True)


def main():
    args = parse_args()
    _configure_env(args.out_dir, args.gpu)
    os.makedirs(args.out_dir, exist_ok=True)
    vis_dir = os.path.join(args.out_dir, "vis")

    import cv2
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)

    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if sys.path[0] != repo_dir:
        sys.path.insert(0, repo_dir)
    os.chdir(repo_dir)

    import torch
    _patch_dinov2_loader(args.dino_dir)
    SODataset = _load_so_dataset_cls(repo_dir)
    from models.encoder import Encoder
    from models.matcher import GLAM, warp_image

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    encoder = Encoder().to(device)
    matcher = GLAM().to(device)

    ckpt_path = args.checkpoint if os.path.isabs(args.checkpoint) else os.path.join(repo_dir, args.checkpoint)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    encoder.load_state_dict(ckpt["encoder"])
    matcher.load_state_dict(ckpt["matcher"])
    print(f"Loaded checkpoint: {ckpt_path}", flush=True)

    profile = _profile_compute(encoder, matcher, device)
    print("=== Module 1: Compute & Memory Bill ===", flush=True)
    print(json.dumps(profile, indent=2), flush=True)

    sweeps = []
    if not args.skip_baseline:
        sweeps.extend([
            ("base_sen12", "SEN1-2", (-20, 20), (-50, 50), (1.0, 1.0), 0.0, "best"),
            ("base_whu", "WHU-SEN-City", (-20, 20), (-50, 50), (1.0, 1.0), 0.0, None),
            ("base_os", "OSdataset", (-20, 20), (-50, 50), (1.0, 1.0), 0.0, None),
        ])

    sweeps.extend([
        ("rot_05", "SEN1-2", (-5, 5), (-32, 32), (1.0, 1.0), 0.0, None),
        ("rot_20", "SEN1-2", (-20, 20), (-32, 32), (1.0, 1.0), 0.0, None),
        ("rot_45", "SEN1-2", (-45, 45), (-32, 32), (1.0, 1.0), 0.0, "worst"),
        ("rot_90", "SEN1-2", (-90, 90), (-32, 32), (1.0, 1.0), 0.0, "worst"),
        ("scale_100", "SEN1-2", (-5, 5), (-32, 32), (1.0, 1.0), 0.0, None),
        ("scale_05", "SEN1-2", (-5, 5), (-32, 32), (0.95, 1.05), 0.0, None),
        ("scale_10", "SEN1-2", (-5, 5), (-32, 32), (0.9, 1.1), 0.0, None),
        ("scale_20", "SEN1-2", (-5, 5), (-32, 32), (0.8, 1.2), 0.0, "worst"),
        ("speckle_00", "SEN1-2", (-20, 20), (-50, 50), (1.0, 1.0), 0.0, None),
        ("speckle_10", "SEN1-2", (-20, 20), (-50, 50), (1.0, 1.0), 0.10, None),
        ("speckle_20", "SEN1-2", (-20, 20), (-50, 50), (1.0, 1.0), 0.20, None),
        ("speckle_35", "SEN1-2", (-20, 20), (-50, 50), (1.0, 1.0), 0.35, None),
    ])

    results = []
    for tag, ds_name, ar, tr, sr, sigma, vis_mode in sweeps:
        res = _eval_sweep(
            encoder,
            matcher,
            SODataset,
            warp_image,
            device,
            args.data_root,
            ds_name,
            ar,
            tr,
            sr,
            speckle_sigma=sigma,
            batch_size=args.batch_size,
            seed=args.seed,
            max_samples=args.max_samples,
            vis_mode=vis_mode,
            vis_dir=vis_dir,
            vis_count=args.vis_count,
            sweep_tag=tag,
        )
        if res is not None:
            results.append(res)
            w, v = res["whole"], res["valid"]
            print(
                f"{tag:12s} | {ds_name:12s} | N={res['n']:3d} ({res['sec']:4.1f}s) | "
                f"WHOLE: avg={w['avg_rmse']:.4f} @1/3/5={w['cmr1']:.2f}/{w['cmr3']:.2f}/{w['cmr5']:.2f}% | "
                f"VALID: avg={v['avg_rmse']:.4f} @1/3/5={v['cmr1']:.2f}/{v['cmr3']:.2f}/{v['cmr5']:.2f}%",
                flush=True,
            )

    summary = {"checkpoint": ckpt_path, "seed": args.seed, "profile": profile, "results": results}
    json_path = os.path.join(args.out_dir, "phase0_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    csv_path = os.path.join(args.out_dir, "phase0_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sweep", "dataset", "n", "sec", "valid_area_pct", "whole_avg", "whole_cmr1", "whole_cmr3", "whole_cmr5", "valid_avg", "valid_cmr1", "valid_cmr5"])
        for r in results:
            w, v = r["whole"], r["valid"]
            writer.writerow([r["sweep"], r["dataset"], r["n"], r["sec"], r["valid_area_pct"], w["avg_rmse"], w["cmr1"], w["cmr3"], w["cmr5"], v["avg_rmse"], v["cmr1"], v["cmr5"]])

    _plot_boundary_curves(results, os.path.join(args.out_dir, "phase0_boundary_curves.png"))
    print(f"All Phase 0 diagnostics saved to: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
