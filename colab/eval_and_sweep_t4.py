"""Zero-source-edit strict-Whole evaluation + rotation/scale boundary sweep for Colab Free T4."""
import argparse
import csv
import importlib.util
import json
import os
import random
import sys
import time


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run strict Whole-image evaluation + rotation/scale boundary sweeps on Colab T4."
    )
    parser.add_argument("--checkpoint", type=str, default="/content/drive/MyDrive/paper/SOMA_workspace/colab_t4/best_epoch38_rmse0.9030.pth")
    parser.add_argument("--data-root", type=str, default="/content/sodata")
    parser.add_argument("--dino-dir", type=str, default="/content/dinov2")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/paper/SOMA_workspace/colab_t4/eval_t4")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2, help="2 or 0 recommended for Colab 12.7 GB RAM.")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--max-samples", type=int, default=0, help="0 = full test split; >0 for quick subset preview.")
    parser.add_argument("--skip-baseline", action="store_true", help="Skip 3-dataset Whole baseline evaluation.")
    parser.add_argument("--skip-sweeps", action="store_true", help="Skip rotation/scale boundary sweeps.")
    parser.add_argument("--vis-count", type=int, default=3, help="Checkerboard panels per selected sweep.")
    return parser.parse_args()


def _configure_env(out_dir):
    base = os.environ.get("SOMA_BASE", "/content/soma_cache" if os.path.isdir("/content") else os.path.join(os.path.dirname(os.path.abspath(out_dir)), ".soma_cache"))
    torch_home = os.environ.setdefault("TORCH_HOME", os.path.join(base, "torch_hub"))
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(base, ".cache", "matplotlib"))
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    for k in ("TORCH_HOME", "MPLCONFIGDIR"):
        os.makedirs(os.environ[k], exist_ok=True)


def _load_so_dataset(repo_dir):
    try:
        from datasets.dataloader import SODataset
        return SODataset
    except Exception:
        spec = importlib.util.spec_from_file_location(
            "soma_local_dataloader", os.path.join(repo_dir, "datasets", "dataloader.py")
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.SODataset


def _set_seed(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _patch_transform(SODataset, angle_range, trans_range, scale_range):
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


def _profile_inference(encoder, matcher, device):
    import torch

    total_params = sum(p.numel() for p in encoder.parameters()) + sum(p.numel() for p in matcher.parameters())
    trainable_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad) + sum(
        p.numel() for p in matcher.parameters() if p.requires_grad
    )
    encoder.eval()
    matcher.eval()
    sar = torch.randn(1, 3, 512, 512, device=device)
    opt = torch.randn(1, 3, 512, 512, device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for _ in range(5):
            _ = matcher(encoder(sar, label="sar")["sar"], encoder(opt, label="opt")["opt"])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        n_runs = 20
        for _ in range(n_runs):
            _ = matcher(encoder(sar, label="sar")["sar"], encoder(opt, label="opt")["opt"])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latency_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    return {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "total_params_m": round(total_params / 1e6, 2),
        "trainable_params_m": round(trainable_params / 1e6, 2),
        "peak_vram_mb_bs1_512": round(peak_mb, 1),
        "latency_ms_per_pair_512": round(latency_ms, 2),
    }


def _save_checkerboard(sar_t, warped_opt_t, err_map_t, rmse_val, out_path, title):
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
    checker = np.where(((yy + xx) % 2 == 0)[..., None], sar_np, wopt_np)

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
    fig.suptitle(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _worker_init_fn(worker_id):
    import numpy as np
    import torch

    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def _run_eval(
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
    batch_size,
    num_workers,
    seed,
    max_samples,
    tag,
    vis_mode=None,
    vis_dir="",
    vis_count=0,
):
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Subset
    from torchvision import transforms

    ds_dir = os.path.join(data_root, ds_name)
    if not os.path.isdir(ds_dir):
        print(f"[Skip] {ds_name} folder missing under {data_root}", flush=True)
        return None

    _patch_transform(SODataset, angle_range, trans_range, scale_range)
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

    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=max(0, num_workers),
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
        generator=g,
    )

    encoder.eval()
    matcher.eval()
    whole_rmses, valid_rmses, valid_ratios = [], [], []
    vis_items = []
    seen = 0
    t0 = time.time()

    with torch.no_grad():
        for batch in loader:
            sar = batch["sar_transformed"].to(device)
            opt = batch["opt_original"].to(device)
            gt_flow = batch["warp"].permute(0, 3, 1, 2).to(device)
            M_batch = batch["M"].numpy()

            pred_flow = matcher(encoder(sar, label="sar")["sar"], encoder(opt, label="opt")["opt"])["flow_final"]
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
                    vis_items.append((w_rmse, seen, sar[i].cpu(), wopt.cpu(), torch.sqrt(err2).cpu()))
                    vis_items.sort(key=lambda x: x[0], reverse=(vis_mode == "worst"))
                    if len(vis_items) > vis_count:
                        vis_items.pop()
                seen += 1

    if vis_items and vis_dir:
        os.makedirs(vis_dir, exist_ok=True)
        for rk, (rv, idx_v, s_t, wo_t, em_t) in enumerate(vis_items, start=1):
            out_png = os.path.join(vis_dir, f"{tag}_{vis_mode}{rk}_idx{idx_v}_rmse{rv:.2f}.png")
            _save_checkerboard(s_t, wo_t, em_t, rv, out_png, f"{tag} | sample #{idx_v}")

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
        "tag": tag,
        "dataset": ds_name,
        "n": int(len(w_arr)),
        "sec": round(dt, 1),
        "valid_area_pct": round(float(np.mean(valid_ratios) * 100.0), 1),
        "whole": _stats(w_arr),
        "valid_diag": _stats(v_arr),
    }


def _plot_sweeps(results, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = [
        ("Rotation Failure Boundary (Whole, ±32px, s=1.0)", "rot_", [r"±5°", r"±20°", r"±45°", r"±90°"]),
        ("Scale Failure Boundary (Whole, ±5°, ±32px)", "scale_", ["s=1.0", "s∈[0.9,1.1]", "s∈[0.8,1.2]"]),
    ]
    sub_all = [r for r in results if r["tag"].startswith(("rot_", "scale_"))]
    if not sub_all:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=220)
    for ax, (title, prefix, labels) in zip(axes, groups):
        sub = [r for r in results if r["tag"].startswith(prefix)]
        if not sub:
            ax.set_visible(False)
            continue
        xs = list(range(len(sub)))
        l1 = ax.plot(xs, [r["whole"]["cmr1"] for r in sub], marker="o", lw=2.0, color="#1f77b4", label="Whole CMR@1px (%)")
        l2 = ax.plot(xs, [r["whole"]["cmr5"] for r in sub], marker="s", lw=2.0, color="#2ca02c", label="Whole CMR@5px (%)")
        ax.set_ylim(-4, 106)
        ax.set_ylabel("CMR (%)", fontsize=10)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels[: len(xs)], fontsize=9.5)
        ax.grid(alpha=0.3, linestyle="--")
        ax.set_title(title, fontsize=10.5, fontweight="bold")

        ax2 = ax.twinx()
        l3 = ax2.plot(xs, [r["whole"]["avg_rmse"] for r in sub], marker="^", lw=1.8, ls="--", color="#d62728", label="Whole Avg RMSE (px)")
        ax2.set_ylabel("Whole Avg RMSE (px)", fontsize=10, color="#d62728")
        ax2.tick_params(axis="y", colors="#d62728")

        lines = l1 + l2 + l3
        ax.legend(lines, [ln.get_label() for ln in lines], loc="lower left", fontsize=8.5, frameon=True)

    plt.tight_layout()
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved sweep plot: {out_png}", flush=True)


def main():
    args = parse_args()
    _configure_env(args.out_dir)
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
    from server.run_train_ddp import _patch_dinov2_loader

    _patch_dinov2_loader(args.dino_dir)
    SODataset = _load_so_dataset(repo_dir)
    from models.encoder import Encoder
    from models.matcher import GLAM, warp_image

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    encoder = Encoder().to(device)
    matcher = GLAM().to(device)

    ckpt_path = args.checkpoint if os.path.isabs(args.checkpoint) else os.path.join(repo_dir, args.checkpoint)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    encoder.load_state_dict(ckpt["encoder"])
    matcher.load_state_dict(ckpt["matcher"])
    print(f"Loaded checkpoint: {ckpt_path}", flush=True)

    profile = _profile_inference(encoder, matcher, device)
    print("=== T4 Inference Bill ===", flush=True)
    print(json.dumps(profile, indent=2), flush=True)

    jobs = []
    if not args.skip_baseline:
        jobs.extend([
            ("whole_sen12", "SEN1-2", (-20, 20), (-50, 50), (1.0, 1.0), "best"),
            ("whole_whu", "WHU-SEN-City", (-20, 20), (-50, 50), (1.0, 1.0), None),
            ("whole_os", "OSdataset", (-20, 20), (-50, 50), (1.0, 1.0), None),
            ("table1_sen12", "SEN1-2", (-5, 5), (-32, 32), (1.0, 1.0), None),
        ])
    if not args.skip_sweeps:
        jobs.extend([
            ("rot_05", "SEN1-2", (-5, 5), (-32, 32), (1.0, 1.0), None),
            ("rot_20", "SEN1-2", (-20, 20), (-32, 32), (1.0, 1.0), None),
            ("rot_45", "SEN1-2", (-45, 45), (-32, 32), (1.0, 1.0), "worst"),
            ("rot_90", "SEN1-2", (-90, 90), (-32, 32), (1.0, 1.0), "worst"),
            ("scale_100", "SEN1-2", (-5, 5), (-32, 32), (1.0, 1.0), None),
            ("scale_10", "SEN1-2", (-5, 5), (-32, 32), (0.9, 1.1), None),
            ("scale_20", "SEN1-2", (-5, 5), (-32, 32), (0.8, 1.2), "worst"),
        ])

    results = []
    report_lines = [
        f"Checkpoint: {ckpt_path}",
        f"Seed: {args.seed} | Batch size: {args.batch_size} | num_workers: {args.num_workers}",
        f"Profile: {json.dumps(profile)}",
        "",
        "Primary metric = STRICT WHOLE IMAGE (matching SOMA paper & test.py); Valid (no-border) shown in brackets for diagnostics.",
        "",
    ]

    for tag, ds_name, ar, tr, sr, vis_mode in jobs:
        res = _run_eval(
            encoder, matcher, SODataset, warp_image, device, args.data_root,
            ds_name, ar, tr, sr, args.batch_size, args.num_workers, args.seed,
            args.max_samples, tag, vis_mode=vis_mode, vis_dir=vis_dir, vis_count=args.vis_count,
        )
        if res is not None:
            results.append(res)
            w, v = res["whole"], res["valid_diag"]
            line = (
                f"{tag:14s} | {ds_name:12s} | N={res['n']:3d} ({res['sec']:5.1f}s) | "
                f"WHOLE: RMSE={w['avg_rmse']:.4f} CMR@1/2/3/5={w['cmr1']:.2f}/{w['cmr2']:.2f}/{w['cmr3']:.2f}/{w['cmr5']:.2f}% | "
                f"[Valid {res['valid_area_pct']:.1f}%: RMSE={v['avg_rmse']:.4f} @1px={v['cmr1']:.2f}%]"
            )
            print(line, flush=True)
            report_lines.append(line)

    with open(os.path.join(args.out_dir, "eval_sweep_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"checkpoint": ckpt_path, "seed": args.seed, "profile": profile, "results": results}, f, indent=2)

    with open(os.path.join(args.out_dir, "eval_sweep_summary.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["tag", "dataset", "n", "sec", "whole_avg_rmse", "whole_lt5_rmse", "whole_cmr1", "whole_cmr2", "whole_cmr3", "whole_cmr5", "valid_avg_rmse", "valid_cmr1", "valid_cmr5"])
        for r in results:
            w, v = r["whole"], r["valid_diag"]
            wr.writerow([r["tag"], r["dataset"], r["n"], r["sec"], w["avg_rmse"], w["lt5_avg_rmse"], w["cmr1"], w["cmr2"], w["cmr3"], w["cmr5"], v["avg_rmse"], v["cmr1"], v["cmr5"]])

    with open(os.path.join(args.out_dir, "eval_sweep_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")

    _plot_sweeps(results, os.path.join(args.out_dir, "boundary_curves_t4.png"))
    print(f"Saved all outputs to: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
