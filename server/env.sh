# Source this file before running SOMA setup, training, or evaluation on the shared server:
#   source server/env.sh

export BASE="${SOMA_BASE:-/media/ubuntu/data4t/syx}"
export WORK="${SOMA_WORK:-$BASE/soma_work}"
export CONDA_ENV_PATH="${SOMA_CONDA_ENV:-$BASE/conda_envs/soma}"

# Use dual GPUs 0,1 by default (override via SOMA_GPU_ID, e.g. export SOMA_GPU_ID=1)
export CUDA_VISIBLE_DEVICES="${SOMA_GPU_ID:-0,1}"

# Bind single-node DDP communication strictly to IPv4 loopback (avoid unreachable IPv6 timeouts)
export GLOO_SOCKET_IFNAME=lo
export NCCL_SOCKET_IFNAME=lo
export MASTER_ADDR=127.0.0.1

# Keep all conda, pip, torch, CUDA/Triton/inductor, huggingface, matplotlib, wandb, and temp files under $BASE
export CONDA_ENVS_DIRS="$BASE/conda_envs"
export CONDA_PKGS_DIRS="$BASE/.cache/conda_pkgs"
export PIP_CACHE_DIR="$BASE/.cache/pip"
export PYTHONUSERBASE="$BASE/.local"
export XDG_CACHE_HOME="$BASE/.cache"
export XDG_CONFIG_HOME="$BASE/.config"
export XDG_DATA_HOME="$BASE/.local/share"
export TORCH_HOME="$WORK/torch_hub"
export CUDA_CACHE_PATH="$TORCH_HOME/cuda_cache"
export TORCH_EXTENSIONS_DIR="$TORCH_HOME/torch_extensions"
export TORCHINDUCTOR_CACHE_DIR="$TORCH_HOME/inductor_cache"
export TRITON_CACHE_DIR="$TORCH_HOME/triton_cache"
export HF_HOME="$BASE/.cache/huggingface"
export MPLCONFIGDIR="$BASE/.cache/matplotlib"
export WANDB_DIR="$BASE/.cache/wandb"
export WANDB_MODE=disabled
export TMPDIR="$BASE/tmp"
export TEMP="$BASE/tmp"
export TMP="$BASE/tmp"
export PYTHONNOUSERSITE=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

mkdir -p \
    "$CONDA_ENVS_DIRS" \
    "$WORK" \
    "$TORCH_HOME/hub/checkpoints" \
    "$CUDA_CACHE_PATH" \
    "$TORCH_EXTENSIONS_DIR" \
    "$TORCHINDUCTOR_CACHE_DIR" \
    "$TRITON_CACHE_DIR" \
    "$TMPDIR" \
    "$CONDA_PKGS_DIRS" \
    "$PIP_CACHE_DIR" \
    "$PYTHONUSERBASE" \
    "$XDG_CONFIG_HOME" \
    "$XDG_DATA_HOME" \
    "$HF_HOME" \
    "$MPLCONFIGDIR" \
    "$WANDB_DIR"
