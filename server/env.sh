# Source this file before running SOMA setup, training, or evaluation on the shared server:
#   source server/env.sh

export BASE="${SOMA_BASE:-/media/ubuntu/data4t/syx}"
export WORK="${SOMA_WORK:-$BASE/soma_work}"
export CONDA_ENV_PATH="${SOMA_CONDA_ENV:-$BASE/conda_envs/soma}"

# Restrict PyTorch strictly to physical GPU 1 by default
export CUDA_VISIBLE_DEVICES="${SOMA_GPU_ID:-1}"

# Keep all conda, pip, torch, modelscope, matplotlib, wandb, and temp files under $BASE
export CONDA_PKGS_DIRS="$BASE/.cache/conda_pkgs"
export PIP_CACHE_DIR="$BASE/.cache/pip"
export XDG_CACHE_HOME="$BASE/.cache"
export TORCH_HOME="$WORK/torch_hub"
export MODELSCOPE_CACHE="$BASE/.cache/modelscope"
export HF_HOME="$BASE/.cache/huggingface"
export MPLCONFIGDIR="$BASE/.cache/matplotlib"
export WANDB_DIR="$BASE/.cache/wandb"
export WANDB_MODE=disabled
export TMPDIR="$BASE/tmp"
export PYTHONNOUSERSITE=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

mkdir -p \
    "$BASE/conda_envs" \
    "$WORK" \
    "$TORCH_HOME/hub/checkpoints" \
    "$TMPDIR" \
    "$CONDA_PKGS_DIRS" \
    "$PIP_CACHE_DIR" \
    "$MODELSCOPE_CACHE" \
    "$HF_HOME" \
    "$MPLCONFIGDIR" \
    "$WANDB_DIR"
