"""Atomic checkpoint save & resume utilities (LTFormer-style interface)."""
import logging
import os
import torch

logger = logging.getLogger(__name__)


def save_checkpoint(state, filepath):
    """Atomically write checkpoint dictionary via .tmp + os.replace to prevent corruption."""
    parent = os.path.dirname(os.path.abspath(filepath))
    os.makedirs(parent, exist_ok=True)
    tmp_path = filepath + ".tmp"
    torch.save(state, tmp_path)
    os.replace(tmp_path, filepath)


def restart_from_checkpoint(ckp_paths, run_variables=None, map_location="cpu", **kwargs):
    """Resume model, optimizer, scheduler, EMA, and scalar counters from checkpoint."""
    if isinstance(ckp_paths, (list, tuple)):
        ckp_path = next((p for p in ckp_paths if p and os.path.isfile(p)), "")
    else:
        ckp_path = ckp_paths

    if not ckp_path or not os.path.isfile(ckp_path):
        return False

    logger.info("Found checkpoint at %s", ckp_path)
    checkpoint = torch.load(ckp_path, map_location=map_location, weights_only=False)

    for key, target in kwargs.items():
        if key in checkpoint and target is not None:
            try:
                msg = target.load_state_dict(checkpoint[key], strict=False)
                logger.info("Loaded '%s' from '%s' (%s)", key, ckp_path, msg)
            except TypeError:
                target.load_state_dict(checkpoint[key])
                logger.info("Loaded '%s' from '%s'", key, ckp_path)
        else:
            logger.warning("Skipped loading '%s' from '%s'", key, ckp_path)

    if run_variables is not None:
        for var_name in run_variables:
            if var_name in checkpoint:
                run_variables[var_name] = checkpoint[var_name]
    return True
