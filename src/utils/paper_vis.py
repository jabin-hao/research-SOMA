"""
================================================================================
IEEE / Top-Venue Minimal Paper Visualization Utilities (300 DPI PNG + Vector PDF)
================================================================================
Provides muted academic plotting for:
  1. Qualitative 4-panel strip: Optical | SAR | 8x8 Checkerboard | EPE Error (px)
  2. Quantitative boundary robustness curves: Rotation (±5..90 deg) & Scale (1.0..±20%)
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


SOMA_414M_REF_ROT = {
    "5": ("table1_sen12", 0.8809),
    "20": ("rot_20", 0.8050),
    "45": ("rot_45", 23.6862),
    "90": ("rot_90", 157.9781),
}

SOMA_414M_REF_SCALE = {
    "1.0": ("table1_sen12", 0.8809),
    "±10%": ("scale_10", 16.9736),
    "±20%": ("scale_20", 29.2748),
}


def _apply_paper_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#333333",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#D9D9D9",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _warp_optical_to_sar(opt_t, pred_flow):
    """Warp [3, H, W] optical tensor into SAR frame using [2, H, W] displacement field."""
    opt_b = opt_t.detach().float().unsqueeze(0)
    flow_b = pred_flow.detach().float().unsqueeze(0)
    _, _, h, w = opt_b.shape

    xs = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, device=opt_b.device, dtype=torch.float32)
    ys = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=opt_b.device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    base_grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)

    norm_flow = torch.stack(
        [flow_b[:, 0] / (w / 2.0), flow_b[:, 1] / (h / 2.0)],
        dim=-1,
    )
    warped = F.grid_sample(opt_b, base_grid + norm_flow, mode="bilinear", align_corners=False)
    return warped.squeeze(0).clamp(0.0, 1.0)


def _make_checkerboard(img_a, img_b, tiles=8):
    h, w, _ = img_a.shape
    ty = np.arange(h) * tiles // h
    tx = np.arange(w) * tiles // w
    mask = ((ty[:, None] + tx[None, :]) % 2 == 0)[..., None]
    return np.where(mask, img_a, img_b)


def save_qualitative_strip(opt_t, sar_t, pred_flow, gt_flow, rmse_val, out_stem):
    """Save a muted 4-panel IEEE qualitative registration strip (.png + .pdf)."""
    _apply_paper_style()
    os.makedirs(os.path.dirname(os.path.abspath(out_stem)), exist_ok=True)

    opt_3 = opt_t.detach().float().cpu().squeeze(0) if opt_t.ndim == 4 else opt_t.detach().float().cpu()
    sar_3 = sar_t.detach().float().cpu().squeeze(0) if sar_t.ndim == 4 else sar_t.detach().float().cpu()
    pf_2 = pred_flow.detach().float().cpu().squeeze(0) if pred_flow.ndim == 4 else pred_flow.detach().float().cpu()
    gf_2 = gt_flow.detach().float().cpu().squeeze(0) if gt_flow.ndim == 4 else gt_flow.detach().float().cpu()

    warped_opt = _warp_optical_to_sar(opt_3, pf_2)
    opt_np = opt_3.clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    sar_np = sar_3.clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    wopt_np = warped_opt.permute(1, 2, 0).numpy()
    checker_np = _make_checkerboard(sar_np, wopt_np, tiles=8)

    epe_np = torch.norm(pf_2 - gf_2, dim=0).numpy()

    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.0), gridspec_kw={"wspace": 0.06})
    titles = [
        "(a) Optical",
        "(b) SAR",
        "(c) Checkerboard",
        f"(d) EPE (RMSE={rmse_val:.2f} px)",
    ]
    panels = [opt_np, sar_np, checker_np]
    for ax, img, title in zip(axes[:3], panels, titles[:3]):
        ax.imshow(img)
        ax.set_title(title, pad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ("top", "right", "left", "bottom"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_linewidth(0.6)
            ax.spines[sp].set_color("#B0B0B0")

    im = axes[3].imshow(np.clip(epe_np, 0.0, 5.0), cmap="YlOrRd", vmin=0.0, vmax=5.0)
    axes[3].set_title(titles[3], pad=5)
    axes[3].set_xticks([])
    axes[3].set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        axes[3].spines[sp].set_linewidth(0.6)
        axes[3].spines[sp].set_color("#B0B0B0")

    cbar = fig.colorbar(im, ax=axes[3], fraction=0.044, pad=0.03)
    cbar.outline.set_linewidth(0.6)
    cbar.ax.tick_params(labelsize=8, length=2.5)
    cbar.set_label("px", fontsize=8.5, labelpad=2)

    fig.savefig(f"{out_stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def save_boundary_curves(results_list, out_stem, model_label="Ours (119M, Zero-DINOv2)"):
    """Plot minimal two-panel rotation & scale robustness comparison vs SOMA 414M (.png + .pdf)."""
    _apply_paper_style()
    os.makedirs(os.path.dirname(os.path.abspath(out_stem)), exist_ok=True)
    by_tag = {r["tag"]: r for r in results_list}

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), gridspec_kw={"wspace": 0.28})

    # (a) Rotation sweep
    rot_labels = ["±5°", "±20°", "±45°", "±90°"]
    rot_tags = ["table1_sen12", "rot_20", "rot_45", "rot_90"]
    rot_soma = [SOMA_414M_REF_ROT[k][1] for k in ("5", "20", "45", "90")]
    rot_ours_x, rot_ours_y = [], []
    for i, tag in enumerate(rot_tags):
        if tag in by_tag:
            rot_ours_x.append(i)
            rot_ours_y.append(by_tag[tag]["whole_rmse"])

    x_rot = np.arange(len(rot_labels))
    axes[0].plot(x_rot, rot_soma, color="#7A8288", linestyle="--", marker="s", markersize=5, linewidth=1.4, label="SOMA (414.7M)")
    if rot_ours_y:
        axes[0].plot(rot_ours_x, rot_ours_y, color="#2B5B84", linestyle="-", marker="o", markersize=5.5, linewidth=1.8, label=model_label)
    axes[0].set_xticks(x_rot)
    axes[0].set_xticklabels(rot_labels)
    axes[0].set_yscale("symlog", linthresh=2.0)
    axes[0].set_ylabel("Whole-Image RMSE (px)")
    axes[0].set_title("(a) Rotation Robustness (SEN1-2)")
    axes[0].grid(True, axis="y")
    axes[0].legend(frameon=False, loc="upper left")

    # (b) Scale sweep
    sc_labels = ["1.0×", "[0.9, 1.1]", "[0.8, 1.2]"]
    sc_tags = ["table1_sen12", "scale_10", "scale_20"]
    sc_soma = [SOMA_414M_REF_SCALE[k][1] for k in ("1.0", "±10%", "±20%")]
    sc_ours_x, sc_ours_y = [], []
    for i, tag in enumerate(sc_tags):
        if tag in by_tag:
            sc_ours_x.append(i)
            sc_ours_y.append(by_tag[tag]["whole_rmse"])

    x_sc = np.arange(len(sc_labels))
    axes[1].plot(x_sc, sc_soma, color="#7A8288", linestyle="--", marker="s", markersize=5, linewidth=1.4, label="SOMA (414.7M)")
    if sc_ours_y:
        axes[1].plot(sc_ours_x, sc_ours_y, color="#2B5B84", linestyle="-", marker="o", markersize=5.5, linewidth=1.8, label=model_label)
    axes[1].set_xticks(x_sc)
    axes[1].set_xticklabels(sc_labels)
    axes[1].set_yscale("symlog", linthresh=2.0)
    axes[1].set_ylabel("Whole-Image RMSE (px)")
    axes[1].set_title("(b) Scale Robustness (SEN1-2)")
    axes[1].grid(True, axis="y")
    axes[1].legend(frameon=False, loc="upper left")

    fig.savefig(f"{out_stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
