#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

source "$SCRIPT_DIR/env.sh"

CONDA_BASE="$(conda info --base)"
# shellcheck source=/dev/null
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV_PATH"

POLL_INTERVAL="${POLL_INTERVAL:-30}"
REQUIRED_IDLE_CHECKS="${REQUIRED_IDLE_CHECKS:-3}"
MAX_USED_MEM_MIB="${MAX_USED_MEM_MIB:-500}"
MASTER_PORT="${MASTER_PORT:-29501}"
SAVE_DIR="${SAVE_DIR:-checkpoints_ft1px}"
VAL_LOG="${VAL_LOG:-val_loss_ft1px.txt}"
TRAIN_LOG="${TRAIN_LOG:-$WORK/train_ft1px.log}"
TEST_LOG="${TEST_LOG:-$WORK/test_ft1px.log}"

# Ensure Epoch 38 best checkpoint is safely backed up before fine-tuning
BACKUP_CKPT="$WORK/best_epoch38_rmse0.9030.pth"
if [ ! -f "$BACKUP_CKPT" ] && [ -f "$REPO_DIR/checkpoints/best_modelss_ex.pth" ]; then
    cp "$REPO_DIR/checkpoints/best_modelss_ex.pth" "$BACKUP_CKPT"
    echo "[$(date '+%F %T')] Backed up checkpoints/best_modelss_ex.pth -> $BACKUP_CKPT"
fi

if [ -n "${INIT_WEIGHTS:-}" ]; then
    SELECTED_INIT="$INIT_WEIGHTS"
elif [ -f "$BACKUP_CKPT" ]; then
    SELECTED_INIT="$BACKUP_CKPT"
else
    SELECTED_INIT="$REPO_DIR/checkpoints/best_modelss_ex.pth"
fi

if [ ! -f "$SELECTED_INIT" ]; then
    echo "[$(date '+%F %T')] ERROR: Initial weights not found at $SELECTED_INIT" >&2
    exit 1
fi

gpus_are_idle() {
    local apps mem
    apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]')"
    if [ -n "$apps" ]; then
        return 1
    fi
    while IFS= read -r mem; do
        mem="${mem// /}"
        if [ -n "$mem" ] && [ "$mem" -ge "$MAX_USED_MEM_MIB" ]; then
            return 1
        fi
    done < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    return 0
}

echo "[$(date '+%F %T')] Waiting for ALL GPUs to become idle (poll=${POLL_INTERVAL}s, consecutive=${REQUIRED_IDLE_CHECKS}, mem<${MAX_USED_MEM_MIB}MiB)..."
echo "[$(date '+%F %T')] Init weights : $SELECTED_INIT"
echo "[$(date '+%F %T')] Save dir     : $REPO_DIR/$SAVE_DIR"
echo "[$(date '+%F %T')] Train log    : $TRAIN_LOG"
echo "[$(date '+%F %T')] Test log     : $TEST_LOG"

idle_streak=0
check_count=0
while true; do
    check_count=$((check_count + 1))
    if gpus_are_idle; then
        idle_streak=$((idle_streak + 1))
        echo "[$(date '+%F %T')] GPUs idle (${idle_streak}/${REQUIRED_IDLE_CHECKS})..."
        if [ "$idle_streak" -ge "$REQUIRED_IDLE_CHECKS" ]; then
            break
        fi
    else
        if [ "$idle_streak" -gt 0 ] || [ $((check_count % 10)) -eq 1 ]; then
            busy_summary="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | paste -sd ';' -)"
            echo "[$(date '+%F %T')] GPUs busy (${busy_summary}), waiting..."
        fi
        idle_streak=0
    fi
    sleep "$POLL_INTERVAL"
done

echo "[$(date '+%F %T')] GPUs confirmed idle! Launching dual-GPU DDP bf16 1px fine-tuning..."
torchrun \
    --master_addr=127.0.0.1 \
    --master_port="$MASTER_PORT" \
    --nproc_per_node=2 \
    "$SCRIPT_DIR/run_train_ddp.py" \
    --init-weights "$SELECTED_INIT" \
    --amp-dtype bf16 \
    --safe-loss \
    --lr 1.25e-5 \
    --warmup-epochs 2 \
    --epochs 35 \
    --early-stop 12 \
    --lr-patience 4 \
    --save-dir "$SAVE_DIR" \
    --val-log "$VAL_LOG" \
    2>&1 | tee -a "$TRAIN_LOG"

BEST_FT_CKPT="$REPO_DIR/$SAVE_DIR/best_modelss_ex.pth"
if [ ! -f "$BEST_FT_CKPT" ]; then
    echo "[$(date '+%F %T')] ERROR: Fine-tuned checkpoint missing at $BEST_FT_CKPT" >&2
    exit 1
fi

echo "[$(date '+%F %T')] Fine-tuning finished! Launching 3-dataset evaluation on $BEST_FT_CKPT..."
python -u "$SCRIPT_DIR/run_test.py" \
    --gpu 0 \
    --batch-size 2 \
    --checkpoint "$BEST_FT_CKPT" \
    --per-dataset \
    2>&1 | tee "$TEST_LOG"

echo "[$(date '+%F %T')] All done! Check $TEST_LOG and $REPO_DIR/$VAL_LOG."
