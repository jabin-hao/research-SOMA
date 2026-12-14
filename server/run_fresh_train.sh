#!/usr/bin/env bash
# Run 2: from-scratch SOMA training (upstream default distribution: +-20deg, +-50px, scale=1.0),
# fp32 + safe-loss, full 100 epochs, NO early stopping, auto-resume on divergence/crash.
# Waits until ALL GPUs have had no heavy compute for IDLE_SECONDS (default 600s = 10 min) before launching.
# Everything stays under /media/ubuntu/data4t/syx (see env.sh). Upstream source files are NOT modified.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

source "$SCRIPT_DIR/env.sh"

if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
    # shellcheck source=/dev/null
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV_PATH"
fi
export PATH="$CONDA_ENV_PATH/bin:$PATH"

POLL_INTERVAL="${POLL_INTERVAL:-30}"
IDLE_SECONDS="${IDLE_SECONDS:-600}"          # 10 minutes of continuous "no heavy compute"
MAX_UTIL_PCT="${MAX_UTIL_PCT:-15}"           # every GPU util must be <= this ...
MAX_USED_MEM_MIB="${MAX_USED_MEM_MIB:-2000}" # ... and used memory <= this
MASTER_PORT="${MASTER_PORT:-29502}"
SAVE_DIR="${SAVE_DIR:-checkpoints_run2}"
VAL_LOG="${VAL_LOG:-val_loss_run2.txt}"
TRAIN_LOG="${TRAIN_LOG:-$WORK/train_run2.log}"
TEST_LOG="${TEST_LOG:-$WORK/test_run2.log}"
MAX_RETRIES="${MAX_RETRIES:-8}"
EPOCHS="${EPOCHS:-100}"
REQUIRED_IDLE_CHECKS=$(( (IDLE_SECONDS + POLL_INTERVAL - 1) / POLL_INTERVAL ))

log() { echo "[$(date '+%F %T')] $*"; }

gpus_are_idle() {
    local util mem
    while IFS=',' read -r util mem; do
        util="${util//[^0-9]/}"; mem="${mem//[^0-9]/}"
        [ -z "$util" ] && return 1
        if [ "$util" -gt "$MAX_UTIL_PCT" ] || [ "$mem" -gt "$MAX_USED_MEM_MIB" ]; then
            return 1
        fi
    done < <(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)
    return 0
}

log "Run 2 launcher | amp=fp32+safe_loss | save_dir=$REPO_DIR/$SAVE_DIR | epochs=$EPOCHS | early-stop=OFF"
log "Binaries: python=$(command -v python) | torchrun=$(command -v torchrun)"
log "Idle rule: all GPUs util<=${MAX_UTIL_PCT}% and mem<=${MAX_USED_MEM_MIB}MiB for ${IDLE_SECONDS}s (${REQUIRED_IDLE_CHECKS} polls x ${POLL_INTERVAL}s)"
if [ -f "$REPO_DIR/$SAVE_DIR/backup.pth" ]; then
    log "NOTE: $SAVE_DIR/backup.pth exists -> training will RESUME from it (delete the dir for a fresh start)."
fi

idle_streak=0
while true; do
    if gpus_are_idle; then
        idle_streak=$((idle_streak + 1))
        log "GPUs quiet (${idle_streak}/${REQUIRED_IDLE_CHECKS})"
        [ "$idle_streak" -ge "$REQUIRED_IDLE_CHECKS" ] && break
    else
        if [ "$idle_streak" -gt 0 ]; then
            log "GPUs busy again ($(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | paste -sd ';' -)); streak reset"
        fi
        idle_streak=0
    fi
    sleep "$POLL_INTERVAL"
done

log "GPUs quiet for ${IDLE_SECONDS}s -> launching from-scratch DDP training"
attempt=0
rc=1
while [ "$attempt" -le "$MAX_RETRIES" ]; do
    attempt=$((attempt + 1))
    log "torchrun attempt ${attempt}/$((MAX_RETRIES + 1))"
    torchrun \
        --master_addr=127.0.0.1 \
        --master_port="$MASTER_PORT" \
        --nproc_per_node=2 \
        "$SCRIPT_DIR/run_train_ddp.py" \
        --amp-dtype fp32 \
        --safe-loss \
        --lr 5e-5 \
        --warmup-epochs 5 \
        --epochs "$EPOCHS" \
        --early-stop 0 \
        --lr-patience 5 \
        --per-gpu-batch-size 2 \
        --seed 2025 \
        --save-dir "$SAVE_DIR" \
        --val-log "$VAL_LOG" \
        2>&1 | tee -a "$TRAIN_LOG"
    rc=${PIPESTATUS[0]}
    if [ "$rc" -eq 0 ]; then
        log "Training finished normally."
        break
    fi
    log "Training exited with code $rc; resuming from last good backup.pth in 60s..."
    sleep 60
    MASTER_PORT=$((MASTER_PORT + 1))
done

if [ "$rc" -ne 0 ]; then
    log "ERROR: training did not finish after $attempt attempts (rc=$rc). Check $TRAIN_LOG"
    exit "$rc"
fi

for CKPT_NAME in best_modelss_ex.pth best_cmr1.pth; do
    CKPT="$REPO_DIR/$SAVE_DIR/$CKPT_NAME"
    [ -f "$CKPT" ] || { log "skip missing $CKPT"; continue; }
    log "Evaluating 3 datasets with $CKPT_NAME"
    python -u "$SCRIPT_DIR/run_test.py" \
        --gpu 0 \
        --batch-size 2 \
        --checkpoint "$CKPT" \
        --per-dataset \
        2>&1 | tee -a "${TEST_LOG%.log}_${CKPT_NAME%.pth}.log"
done
log "All done. Logs: $TRAIN_LOG | $WORK/test_run2_*.log | $REPO_DIR/$VAL_LOG"
