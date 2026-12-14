"""<1 min Colab Free T4 smoke test: checks VRAM (bs=1/2), system RAM, fp16+safe_loss finite grads, and Drive persistence."""
import argparse
import gc
import importlib.util
import os
import random
import sys
import time


def parse_args():
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="1-minute smoke test for SOMA on Colab Free T4 (16 GB VRAM / ~12.7 GB RAM).")
    parser.add_argument("--checkpoint", type=str, default="/content/drive/MyDrive/paper/SOMA_workspace/colab_t4/best_epoch38_rmse0.9030.pth")
    parser.add_argument("--data-root", type=str, default="/content/sodata")
    parser.add_argument("--dino-dir", type=str, default="/content/dinov2")
    parser.add_argument("--save-dir", type=str, default="/content/drive/MyDrive/paper/SOMA_workspace/colab_t4/ckpt_ft1px_fp16")
    parser.add_argument(
        "--modes",
        type=str,
        default="fp32:1,fp16:1",
        help="Comma-separated dtype:bs probes (e.g. fp32:1,fp16:1 or fp32:1,fp32:2).",
    )
    parser.add_argument("--batch-sizes", type=str, default="", help="Optional legacy override (adds fp16 probes).")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers to probe (2 or 0 recommended on Colab).")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--repo-dir", type=str, default=repo_dir)
    return parser.parse_args()


def _ram_gb():
    try:
        import psutil
        vm = psutil.virtual_memory()
        return vm.used / (1024 ** 3), vm.total / (1024 ** 3), vm.percent
    except Exception:
        pass
    mem = {}
    if os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    val = parts[1].strip().split()[0]
                    if val.isdigit():
                        mem[parts[0]] = int(val) * 1024
    total = mem.get("MemTotal", 0) / (1024 ** 3)
    avail = mem.get("MemAvailable", 0) / (1024 ** 3)
    used = max(0.0, total - avail)
    pct = (100.0 * used / total) if total > 0 else 0.0
    return used, total, pct


def _probe_drive_dir(save_dir):
    os.makedirs(save_dir, exist_ok=True)
    probe_file = os.path.join(save_dir, ".soma_write_probe.tmp")
    payload = b"soma-t4-smoke-ok"
    with open(probe_file, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    with open(probe_file, "rb") as f:
        readback = f.read()
    os.remove(probe_file)
    if readback != payload:
        raise RuntimeError(f"Drive readback mismatch in {save_dir}")
    backup_exists = os.path.isfile(os.path.join(save_dir, "backup.pth"))
    print(f"[Drive Check] Writable OK: {save_dir} | backup.pth exists={backup_exists}", flush=True)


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


def main():
    args = parse_args()
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    os.environ.setdefault("WANDB_MODE", "disabled")

    import cv2
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)

    repo_dir = os.path.abspath(args.repo_dir)
    if sys.path[0] != repo_dir:
        sys.path.insert(0, repo_dir)
    os.chdir(repo_dir)

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from torchvision import transforms

    # Reuse validated helpers from server/run_train_ddp.py (zero duplication).
    from server.run_train_ddp import _patch_dinov2_loader, _safe_flow_loss, _safe_uni_loss

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected. Switch Colab runtime to T4 GPU first.")

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    total_vram_gb = props.total_memory / (1024 ** 3)
    ram_used, ram_total, ram_pct = _ram_gb()
    print(
        f"[Env] GPU={props.name} ({total_vram_gb:.2f} GB VRAM) | "
        f"System RAM={ram_used:.2f}/{ram_total:.2f} GB ({ram_pct:.1f}%) | num_workers={args.num_workers}",
        flush=True,
    )
    _probe_drive_dir(args.save_dir)

    _patch_dinov2_loader(args.dino_dir)
    from models.encoder import Encoder
    from models.loss import rb_loss
    from models.matcher import GLAM

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    model = nn.Module()
    model.encoder = Encoder().to(device)
    model.matcher = GLAM().to(device)

    if args.checkpoint and os.path.isfile(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.encoder.load_state_dict(ckpt["encoder"])
        model.matcher.load_state_dict(ckpt["matcher"])
        print(f"[Weights] Loaded {args.checkpoint}", flush=True)
    else:
        print(f"[Weights] WARNING: checkpoint not found ({args.checkpoint}), testing random init weights.", flush=True)
        ckpt_dir = os.path.dirname(args.checkpoint) if args.checkpoint else ""
        if ckpt_dir and os.path.isdir(ckpt_dir):
            print(f"[Weights] Files in {ckpt_dir}: {sorted(os.listdir(ckpt_dir))}", flush=True)

    SODataset = _load_so_dataset(repo_dir)
    sen_dir = os.path.join(args.data_root, "SEN1-2")
    real_ds = None
    if os.path.isdir(sen_dir):
        real_ds = SODataset(
            root=args.data_root,
            split="train",
            transform=transforms.Compose([transforms.ToTensor()]),
            apply_transform=True,
            dataset_folder=["SEN1-2"],
        )
        print(f"[Data] Using real SEN1-2 train split ({len(real_ds)} pairs)", flush=True)
    else:
        print(f"[Data] WARNING: {sen_dir} not found, falling back to synthetic 512x512 tensors.", flush=True)

    if args.batch_sizes.strip():
        probes = [("fp32", 1)] + [("fp16", int(x.strip())) for x in args.batch_sizes.split(",") if x.strip()]
    else:
        probes = []
        for item in args.modes.split(","):
            item = item.strip()
            if not item:
                continue
            dt_s, bs_s = item.split(":")
            probes.append((dt_s.strip().lower(), int(bs_s.strip())))

    safe_configs = []

    for mode_dtype, bs in probes:
        print(f"\n--- Probing {mode_dtype} per_gpu_batch_size={bs} (safe_loss) ---", flush=True)
        optimizer = torch.optim.AdamW(
            [
                {"params": model.matcher.parameters(), "lr": 1.25e-5},
                {"params": model.encoder.parameters(), "lr": 6.25e-6},
            ],
            weight_decay=1e-4,
        )
        use_amp = mode_dtype == "fp16"
        use_scaler = mode_dtype == "fp16"
        scaler = torch.amp.GradScaler("cuda", init_scale=1.0, enabled=use_scaler)
        model.train()
        max_micro = 3 if use_scaler else 1

        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            if real_ds is not None:
                loader = DataLoader(
                    real_ds,
                    batch_size=bs,
                    shuffle=False,
                    num_workers=max(0, args.num_workers),
                    pin_memory=True,
                )
                it = iter(loader)
            else:
                loader = None
                it = None

            passed_step = False
            last_bad_params = []
            dt = 0.0
            last_rmse = 0.0
            last_loss = 0.0
            last_grad_norm = float("nan")

            for micro in range(1, max_micro + 1):
                t0 = time.perf_counter()
                if it is not None:
                    try:
                        batch = next(it)
                    except StopIteration:
                        it = iter(loader)
                        batch = next(it)
                    sar = batch["sar_transformed"].to(device, non_blocking=True)
                    opt = batch["opt_original"].to(device, non_blocking=True)
                    gt_flow = batch["warp"].to(device, non_blocking=True).permute(0, 3, 1, 2)
                else:
                    sar = torch.rand(bs, 3, 512, 512, device=device)
                    opt = torch.rand(bs, 3, 512, 512, device=device)
                    gt_flow = torch.randn(bs, 2, 512, 512, device=device) * 4.0

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    feats_sar = model.encoder(sar, "sar")["sar"]
                    feats_opt = model.encoder(opt, "opt")["opt"]
                    output = model.matcher(feats_sar, feats_opt)

                pred_flow = output["flow_final"].float()
                cer = output["certainty"].float()
                flow_1, flow_2, flow_4, flow_8 = (
                    output["flow_1"].float(),
                    output["flow_2"].float(),
                    output["flow_4"].float(),
                    output["flow_8"].float(),
                )
                tf_loss = (
                    _safe_flow_loss(output["flow_4_pred"].float(), output["flow_4_delta"].float())["rmse"]
                    + _safe_flow_loss(output["flow_8_pred"].float(), output["flow_8_delta"].float())["rmse"]
                )
                loss_dict = _safe_flow_loss(pred_flow, gt_flow, certainty=cer)
                d8 = F.interpolate(output["flow_8_delta"].float(), size=(512, 512), mode="bilinear", align_corners=False)
                d4 = F.interpolate(output["flow_4_delta"].float(), size=(512, 512), mode="bilinear", align_corners=False)
                delta_sup = (
                    0.125 * F.l1_loss(d8, gt_flow - flow_8)
                    + 0.25 * F.l1_loss(d4, gt_flow - flow_4)
                    + 0.5 * F.l1_loss(output["flow_2_delta"].float(), gt_flow - flow_2)
                    + F.l1_loss(output["flow_1_delta"].float(), gt_flow - flow_1)
                )
                loss = (
                    rb_loss(pred_flow, gt_flow)
                    + 0.5 * tf_loss
                    + 0.1 * _safe_uni_loss(pred_flow, gt_flow)
                    + 0.1 * delta_sup
                    + 0.1 * loss_dict["certainty_loss"]
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss: {loss.item()}")

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                scale_after = scaler.get_scale()
                torch.cuda.synchronize(device)

                dt = time.perf_counter() - t0
                last_rmse = loss_dict["rmse"].item()
                last_loss = loss.item()
                last_grad_norm = grad_norm.item()

                if torch.isfinite(grad_norm) and scale_after >= scale_before:
                    passed_step = True
                    break

                last_bad_params = [
                    n for n, p in model.named_parameters()
                    if p.grad is not None and not torch.isfinite(p.grad).all()
                ][:5]
                print(
                    f"[Backoff] step {micro}: grad_norm={last_grad_norm}, "
                    f"GradScaler {scale_before:g} -> {scale_after:g} (bad_params={last_bad_params})",
                    flush=True,
                )

            if loader is not None:
                del loader

            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            r_used, r_tot, r_pct = _ram_gb()
            if passed_step:
                print(
                    f"[PASS] {mode_dtype} bs={bs} | step={dt:.2f}s | warp_rmse={last_rmse:.4f} | "
                    f"loss={last_loss:.4f} | grad_norm={last_grad_norm:.3f} (finite, scale={scaler.get_scale():g}) | "
                    f"Peak VRAM={peak_gb:.2f}/{total_vram_gb:.2f} GB ({100*peak_gb/total_vram_gb:.1f}%) | "
                    f"RAM={r_used:.2f}/{r_tot:.2f} GB ({r_pct:.1f}%)",
                    flush=True,
                )
                safe_configs.append((mode_dtype, bs, peak_gb))
            else:
                print(
                    f"[FAIL] {mode_dtype} bs={bs} | grads stayed non-finite after {max_micro} step(s) | "
                    f"sample bad_params={last_bad_params} | Peak VRAM={peak_gb:.2f}/{total_vram_gb:.2f} GB",
                    flush=True,
                )
        except torch.cuda.OutOfMemoryError:
            print(f"[OOM] {mode_dtype} bs={bs} exceeded T4 VRAM ({total_vram_gb:.2f} GB). Skip.", flush=True)
        finally:
            optimizer.zero_grad(set_to_none=True)
            del optimizer, scaler
            gc.collect()
            torch.cuda.empty_cache()

    print("\n=== Smoke Test Summary ===", flush=True)
    if any(m == "fp32" and b == 1 for m, b, _ in safe_configs):
        print("RECOMMENDED for effective global_bs=4 (zero fp16 overflow / zero bf16 quantization): --amp-dtype fp32 --per-gpu-batch-size 1 --grad-accum 4", flush=True)
    elif any(m == "fp16" and b == 2 and v < total_vram_gb - 1.2 for m, b, v in safe_configs):
        print("RECOMMENDED for effective global_bs=4: --amp-dtype fp16 --per-gpu-batch-size 2 --grad-accum 2", flush=True)
    elif any(m == "fp16" and b == 1 for m, b, _ in safe_configs):
        print("RECOMMENDED for effective global_bs=4: --amp-dtype fp16 --per-gpu-batch-size 1 --grad-accum 4", flush=True)
    else:
        raise RuntimeError("No probed mode passed smoke test.")


if __name__ == "__main__":
    main()
