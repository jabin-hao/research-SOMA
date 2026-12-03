#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

# Initialize conda in non-interactive shells
CONDA_BASE="$(conda info --base)"
# shellcheck source=/dev/null
source "$CONDA_BASE/etc/profile.d/conda.sh"

if [ ! -d "$CONDA_ENV_PATH" ]; then
    echo ">>> Creating conda environment at $CONDA_ENV_PATH (python=3.11)..."
    conda create -p "$CONDA_ENV_PATH" python=3.11 -y
else
    echo ">>> Reusing existing conda environment at $CONDA_ENV_PATH"
fi

conda activate "$CONDA_ENV_PATH"

# Install CUDA 12.8 PyTorch (required for Blackwell / sm_120) if not already ready
if ! python -c "import torch; assert torch.version.cuda and torch.version.cuda.startswith('12.8') and torch.cuda.is_available()" 2>/dev/null; then
    echo ">>> Installing PyTorch + torchvision (cu128)..."
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
else
    echo ">>> PyTorch cu128 already installed and CUDA is available."
fi

echo ">>> Installing SOMA and ModelScope dependencies..."
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
    opencv-python-headless tqdm matplotlib kornia wandb torchsummary modelscope

echo ">>> Verifying isolated GPU visibility and Blackwell CUDA computation..."
python - << 'EOF'
import os
import torch

print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA is not available!"
assert torch.cuda.device_count() == 1, f"Expected 1 visible GPU, got {torch.cuda.device_count()}"
print("Visible GPU 0:", torch.cuda.get_device_name(0))
x = torch.randn(2, 3, 16, 16, device="cuda")
y = x @ x.transpose(-1, -2)
print("Blackwell CUDA compute OK:", tuple(y.shape))
EOF

DINO_DIR="$WORK/facebookresearch_dinov2_main"
if [ ! -f "$DINO_DIR/hubconf.py" ]; then
    echo ">>> Cloning facebookresearch/dinov2 into $DINO_DIR..."
    if ! git clone --depth 1 https://github.com/facebookresearch/dinov2.git "$DINO_DIR"; then
        rm -rf "$DINO_DIR"
        git clone --depth 1 https://ghfast.top/https://github.com/facebookresearch/dinov2.git "$DINO_DIR"
    fi
else
    echo ">>> DINOv2 repository already present at $DINO_DIR"
fi

DINO_CKPT="$TORCH_HOME/hub/checkpoints/dinov2_vitl14_reg4_pretrain.pth"
MIN_CKPT_BYTES=1100000000
CKPT_SIZE=0
if [ -f "$DINO_CKPT" ]; then
    CKPT_SIZE="$(wc -c < "$DINO_CKPT")"
fi

if [ "$CKPT_SIZE" -le "$MIN_CKPT_BYTES" ]; then
    echo ">>> Downloading dinov2_vitl14_reg4_pretrain.pth into $DINO_CKPT..."
    TMP_CKPT="${DINO_CKPT}.tmp"
    rm -f "$DINO_CKPT" "$TMP_CKPT"
    DOWNLOADED=0
    for URL in \
        "https://hf-mirror.com/facebook/ShapeR/resolve/main/dinov2_vitl14_reg4_pretrain.pth" \
        "https://hf-mirror.com/Rayonapp/dinov2/resolve/main/dinov2_vitl14_reg4_pretrain.pth" \
        "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth"
    do
        echo "    Trying $URL"
        if curl -L --fail --connect-timeout 15 -o "$TMP_CKPT" "$URL"; then
            TMP_SIZE="$(wc -c < "$TMP_CKPT")"
            if [ "$TMP_SIZE" -gt "$MIN_CKPT_BYTES" ]; then
                mv -f "$TMP_CKPT" "$DINO_CKPT"
                DOWNLOADED=1
                break
            fi
        fi
        rm -f "$TMP_CKPT"
    done
    if [ "$DOWNLOADED" -ne 1 ]; then
        echo "ERROR: Failed to download dinov2_vitl14_reg4_pretrain.pth from all mirrors." >&2
        exit 1
    fi
else
    echo ">>> DINOv2 weights already cached at $DINO_CKPT"
fi

if [ -n "${MODELSCOPE_TOKEN:-}" ]; then
    echo ">>> Logging into ModelScope using MODELSCOPE_TOKEN..."
    modelscope login --token "$MODELSCOPE_TOKEN"
fi

mkdir -p "$WORK/sopatch_zips" "$WORK/sodata"

echo ">>> Downloading and extracting SOPatch datasets from ModelScope (EmotionalBug/soma-data)..."
python - << 'EOF'
import os
import shutil
import zipfile
from modelscope.hub.snapshot_download import dataset_snapshot_download

work = os.environ["WORK"]
zip_dir = os.path.join(work, "sopatch_zips")
data_dir = os.path.join(work, "sodata")
zips = ["SEN1-2.zip", "OSdataset.zip", "WHU-SEN-City.zip"]

missing_zips = [z for z in zips if not os.path.isfile(os.path.join(zip_dir, z))]
if missing_zips:
    print(f"Downloading missing archives: {missing_zips}")
    dl_dir = dataset_snapshot_download(
        "EmotionalBug/soma-data",
        allow_file_pattern=missing_zips,
        local_dir=zip_dir,
    )
    for z in missing_zips:
        dst = os.path.join(zip_dir, z)
        if not os.path.isfile(dst):
            for root, _, files in os.walk(dl_dir):
                if z in files:
                    shutil.move(os.path.join(root, z), dst)
                    break
        assert os.path.isfile(dst), f"Archive not found after download: {dst}"
else:
    print("All SOPatch zip archives already cached.")

for z in zips:
    ds = os.path.splitext(z)[0]
    sar_train = os.path.join(data_dir, ds, "train", "sar")
    if os.path.isdir(sar_train) and os.listdir(sar_train):
        print(f"Skipping extraction for {ds} (already extracted)")
        continue
    zp = os.path.join(zip_dir, z)
    print(f"Extracting {zp} -> {data_dir} ...")
    with zipfile.ZipFile(zp, "r") as zf:
        zf.extractall(data_dir)

print("SOPatch dataset pair counts:")
for ds in ["SEN1-2", "OSdataset", "WHU-SEN-City"]:
    for sp in ["train", "val", "test"]:
        p = os.path.join(data_dir, ds, sp, "sar")
        if os.path.isdir(p):
            print(f"  {ds:14s} {sp:5s}: {len(os.listdir(p))} pairs")
EOF

echo ">>> Setup complete!"
