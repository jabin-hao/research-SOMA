"""
================================================================================
Direction A 严格全图评测 + 旋转/尺度失效边界扫频主脚本（Hydra 入口）
================================================================================
严格对齐 Phase 0/1 评测口径（WHOLE 全图 + Valid 去黑边诊断 + 固定 seed=2025），
并验证推理期零 DINOv2 参数量与延迟/峰值显存。
"""
import json
import os
import random
import time

import hydra
import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader

from src.datasets.rotscale_so_dataset import RotScaleSODataset
from src.models.arch_factory import model_factory
from src.utils.paper_vis import save_boundary_curves, save_qualitative_strip
from src.utils.path import get_cwd


def _eval_one_suite(model, data_root, suite_cfg, image_size, batch_size, num_workers, seed, device, vis_dir=None, vis_count=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    ds = RotScaleSODataset(
        root=data_root,
        split=str(suite_cfg.split),
        dataset_folder=[str(suite_cfg.dataset)],
        image_size=image_size,
        apply_transform=True,
        max_rot_deg=float(suite_cfg.max_rot_deg),
        max_trans_px=float(suite_cfg.max_trans_px),
        scale_min=float(suite_cfg.scale_min),
        scale_max=float(suite_cfg.scale_max),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    whole_rmses = []
    valid_rmses = []
    valid_ratios = []
    saved_vis = 0
    t0 = time.time()

    model.eval()
    with torch.no_grad():
        for batch in loader:
            sar = batch["sar_transformed"].to(device, non_blocking=True)
            opt = batch["opt_original"].to(device, non_blocking=True)
            gt_flow = batch["warp"].to(device, non_blocking=True).permute(0, 3, 1, 2).float()
            out = model(sar, opt, return_distill=False)
            pred_flow = out["flow_final"].float()
            epe_sq = (pred_flow - gt_flow).pow(2).sum(dim=1)
            mask = (sar.sum(dim=1) > 1e-4)

            for i in range(sar.shape[0]):
                sample_rmse = torch.sqrt(epe_sq[i].mean() + 1e-8).item()
                whole_rmses.append(sample_rmse)
                m = mask[i]
                valid_ratios.append(m.float().mean().item())
                if m.any():
                    valid_rmses.append(torch.sqrt(epe_sq[i][m].mean() + 1e-8).item())
                else:
                    valid_rmses.append(sample_rmse)
                if vis_dir is not None and saved_vis < int(vis_count):
                    stem = os.path.join(vis_dir, f"{suite_cfg.tag}_sample{saved_vis}")
                    save_qualitative_strip(opt[i], sar[i], pred_flow[i], gt_flow[i], sample_rmse, stem)
                    saved_vis += 1

    elapsed = time.time() - t0
    w_arr = np.asarray(whole_rmses, dtype=np.float64)
    v_arr = np.asarray(valid_rmses, dtype=np.float64)
    res = {
        "tag": str(suite_cfg.tag),
        "dataset": str(suite_cfg.dataset),
        "n": len(w_arr),
        "elapsed_s": round(elapsed, 1),
        "whole_rmse": float(w_arr.mean()),
        "cmr1": float((w_arr < 1.0).mean() * 100.0),
        "cmr2": float((w_arr < 2.0).mean() * 100.0),
        "cmr3": float((w_arr < 3.0).mean() * 100.0),
        "cmr5": float((w_arr < 5.0).mean() * 100.0),
        "valid_pct": float(np.mean(valid_ratios) * 100.0),
        "valid_rmse": float(v_arr.mean()),
        "valid_cmr1": float((v_arr < 1.0).mean() * 100.0),
    }
    print(
        f"{res['tag']:14s} | {res['dataset']:12s} | N={res['n']} ({res['elapsed_s']}s) | "
        f"WHOLE: RMSE={res['whole_rmse']:.4f} CMR@1/2/3/5={res['cmr1']:.2f}/{res['cmr2']:.2f}/{res['cmr3']:.2f}/{res['cmr5']:.2f}% | "
        f"[Valid {res['valid_pct']:.1f}%: RMSE={res['valid_rmse']:.4f} @1px={res['valid_cmr1']:.2f}%]",
        flush=True,
    )
    return res


@hydra.main(version_base=None, config_path="config", config_name="config_eval_dir_a")
def main(cfg):
    output_dir = get_cwd()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = model_factory(cfg.model).to(device)
    ckpt_path = cfg.paths.checkpoint
    if ckpt_path and os.path.isfile(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = ckpt.get("model", ckpt)
        model.load_state_dict(state, strict=False)
        print(f"Loaded checkpoint: {ckpt_path}")

    total_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Inference params: {total_m:.2f}M (teacher_attached={model.encoder.has_teacher})")

    vis_dir = os.path.join(output_dir, "vis")
    vis_count = int(cfg.eval.get("vis_count", 2))
    all_results = []
    for suite in cfg.eval.suites:
        all_results.append(
            _eval_one_suite(
                model, cfg.paths.data_root, suite,
                int(cfg.eval.image_size), int(cfg.eval.batch_size),
                int(cfg.eval.num_workers), int(cfg.eval.seed), device,
                vis_dir=vis_dir, vis_count=vis_count,
            )
        )
    if not cfg.eval.skip_sweeps:
        for suite in cfg.eval.sweeps:
            all_results.append(
                _eval_one_suite(
                    model, cfg.paths.data_root, suite,
                    int(cfg.eval.image_size), int(cfg.eval.batch_size),
                    int(cfg.eval.num_workers), int(cfg.eval.seed), device,
                    vis_dir=vis_dir, vis_count=vis_count,
                )
            )

    summary_path = os.path.join(output_dir, "eval_dir_a_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    if any(r["tag"] in ("rot_20", "rot_45", "scale_10", "scale_20") for r in all_results):
        save_boundary_curves(
            all_results,
            os.path.join(output_dir, "boundary_curves"),
            model_label=f"Dir-A ({total_m:.1f}M, Zero-DINOv2)",
        )
    print(f"Saved summary & minimal paper figures to {output_dir}")


if __name__ == "__main__":
    main()
