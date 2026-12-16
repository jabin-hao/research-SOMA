#!/usr/bin/env bash
# ==============================================================================
# Lab Dual-GPU Server Launcher for SOMA Direction A
# Strictly isolated under /media/ubuntu/data4t/syx/ (never touches other paths).
# Usage:
#   WAIT_IDLE_MIN=10 bash server_run_dir_a.sh         # wait 10min idle then run
#   WAIT_IDLE_MIN=0  bash server_run_dir_a.sh         # launch immediately
# ==============================================================================
set -euo pipefail

BASE="/media/ubuntu/data4t/syx"
WORK="${BASE}/soma_work"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_BIN="${BASE}/conda_envs/soma/bin"

EXP_NAME="${EXP_NAME:-dir_a_v2}"
MODEL_NAME="${MODEL_NAME:-dir_a_full}"
DATA_ROOT="${DATA_ROOT:-${WORK}/sodata}"
DINO_DIR="${DINO_DIR:-${WORK}/facebookresearch_dinov2_main}"
ANCHOR_CKPT="${ANCHOR_CKPT:-${WORK}/best_epoch38_rmse0.9030.pth}"
OUT_DIR="${OUT_DIR:-${WORK}/dir_a_runs/${EXP_NAME}_$(date +%Y%m%d_%H%M%S)}"
WAIT_IDLE_MIN="${WAIT_IDLE_MIN:-10}"
MAX_ROT_DEG="${MAX_ROT_DEG:-45.0}"
SCALE_MIN="${SCALE_MIN:-0.8}"
SCALE_MAX="${SCALE_MAX:-1.2}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export TORCH_HOME="${WORK}/torch_hub"
export CUDA_CACHE_PATH="${TORCH_HOME}/cuda_cache"
export TORCH_EXTENSIONS_DIR="${TORCH_HOME}/torch_extensions"
export TMPDIR="${WORK}/tmp"
export TEMP="${TMPDIR}"
export TMP="${TMPDIR}"
export PYTHONUNBUFFERED=1

mkdir -p "${OUT_DIR}" "${TORCH_HOME}" "${CUDA_CACHE_PATH}" "${TMPDIR}"

wait_for_two_idle_gpus() {
  local need_min="$1"
  if [ "${need_min}" -le 0 ]; then
    return 0
  fi
  local needed_checks=$(( need_min * 2 ))
  local streak=0
  echo "[Wait] Waiting for GPUs 0 & 1 idle (<2000 MiB, <10% util) for ${need_min} min..."
  while true; do
    local busy=0
    while IFS=',' read -r mem util; do
      mem="${mem// /}"
      util="${util// /}"
      if [ "${mem}" -ge 2000 ] || [ "${util}" -ge 10 ]; then
        busy=1
        break
      fi
    done < <(nvidia-smi -i 0,1 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)

    if [ "${busy}" -eq 0 ]; then
      streak=$(( streak + 1 ))
      echo "[Wait] Both GPUs idle (${streak}/${needed_checks})..."
      if [ "${streak}" -ge "${needed_checks}" ]; then
        echo "[Wait] GPUs confirmed idle! Starting Direction A DDP training."
        return 0
      fi
    else
      if [ "${streak}" -gt 0 ]; then
        echo "[Wait] GPU activity detected; resetting idle streak."
      fi
      streak=0
    fi
    sleep 30
  done
}

wait_for_two_idle_gpus "${WAIT_IDLE_MIN}"

cd "${REPO_DIR}"
"${CONDA_BIN}/torchrun" \
  --master_addr=127.0.0.1 \
  --master_port="${MASTER_PORT:-29510}" \
  --nproc_per_node=2 \
  run_train_dir_a.py \
  hydra.run.dir="${OUT_DIR}" \
  model.name="${MODEL_NAME}" \
  paths.data_root="${DATA_ROOT}" \
  paths.dino_dir="${DINO_DIR}" \
  paths.anchor_ckpt="${ANCHOR_CKPT}" \
  data.image_size=512 \
  data.batch_size=2 \
  data.grad_accum=1 \
  data.num_workers=4 \
  data.max_rot_deg="${MAX_ROT_DEG}" \
  data.scale_min="${SCALE_MIN}" \
  data.scale_max="${SCALE_MAX}" \
  optim.amp_dtype=fp32 \
  model.freeze_bn=true \
  2>&1 | tee -a "${OUT_DIR}/train.log"

BEST_CKPT="${OUT_DIR}/best_cmr1.pth"
if [ ! -f "${BEST_CKPT}" ]; then
  BEST_CKPT="${OUT_DIR}/best_model.pth"
fi

if [ -f "${BEST_CKPT}" ]; then
  echo "[Eval] Running full WHOLE + rot/scale sweeps on ${BEST_CKPT}..."
  CUDA_VISIBLE_DEVICES=0 "${CONDA_BIN}/python" -u run_eval_dir_a.py \
    hydra.run.dir="${OUT_DIR}/eval" \
    model.name="${MODEL_NAME}" \
    paths.data_root="${DATA_ROOT}" \
    paths.checkpoint="${BEST_CKPT}" \
    eval.batch_size=4 \
    eval.num_workers=4 \
    eval.skip_sweeps=false \
    2>&1 | tee -a "${OUT_DIR}/eval.log"
fi
