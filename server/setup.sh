#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

# Initialize conda in non-interactive shells
CONDA_BASE="$(conda info --base)"
# shellcheck source=/dev/null
source "$CONDA_BASE/etc/profile.d/conda.sh"

if [ ! -x "$CONDA_ENV_PATH/bin/python" ]; then
    if [ -d "$CONDA_ENV_PATH" ]; then
        echo ">>> Removing incomplete conda environment at $CONDA_ENV_PATH..."
        rm -rf "$CONDA_ENV_PATH"
    fi
    echo ">>> Creating conda environment at $CONDA_ENV_PATH (python=3.11)..."
    if ! conda create -p "$CONDA_ENV_PATH" python=3.11 -y \
        --override-channels \
        -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main \
        -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r
    then
        echo ">>> Tsinghua conda mirror failed, trying BFSU mirror..."
        rm -rf "$CONDA_ENV_PATH"
        conda create -p "$CONDA_ENV_PATH" python=3.11 -y \
            --override-channels \
            -c https://mirrors.bfsu.edu.cn/anaconda/pkgs/main \
            -c https://mirrors.bfsu.edu.cn/anaconda/pkgs/r
    fi
else
    echo ">>> Reusing existing conda environment at $CONDA_ENV_PATH"
fi

conda activate "$CONDA_ENV_PATH"

ENV_PY="$CONDA_ENV_PATH/bin/python"
if [ ! -x "$ENV_PY" ]; then
    echo "ERROR: Expected python inside $CONDA_ENV_PATH/bin/python" >&2
    exit 1
fi
RESOLVED_PY="$(command -v python)"
if [[ "$RESOLVED_PY" != "$CONDA_ENV_PATH"* ]]; then
    echo "ERROR: Active python ($RESOLVED_PY) is outside $CONDA_ENV_PATH" >&2
    exit 1
fi

# Install CUDA 12.8 PyTorch (required for Blackwell / sm_120) if not already ready
if ! "$ENV_PY" -c "import torch; assert torch.version.cuda and torch.version.cuda.startswith('12.8') and torch.cuda.is_available()" 2>/dev/null; then
    echo ">>> Installing PyTorch + torchvision (cu128) into $CONDA_ENV_PATH..."
    "$ENV_PY" -m pip uninstall -y torch torchvision torchaudio || true
    "$ENV_PY" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
        filelock typing-extensions sympy networkx jinja2 fsspec pillow numpy
    PT_OK=0
    for PT_IDX in \
        "https://mirrors.aliyun.com/pytorch-wheels/cu128" \
        "https://mirror.nju.edu.cn/pytorch/whl/cu128" \
        "https://download.pytorch.org/whl/cu128"
    do
        echo "    Trying PyTorch cu128 index: $PT_IDX"
        if "$ENV_PY" -m pip install --retries 5 --timeout 60 \
            --index-url "$PT_IDX" torch torchvision \
            && "$ENV_PY" -c "import torch; assert torch.version.cuda and torch.version.cuda.startswith('12.8') and torch.cuda.is_available()"
        then
            PT_OK=1
            break
        fi
    done
    if [ "$PT_OK" -ne 1 ]; then
        echo "ERROR: Failed to install working PyTorch cu128 from all indexes." >&2
        exit 1
    fi
else
    echo ">>> PyTorch cu128 already installed and CUDA is available."
fi

TORCH_CONSTRAINTS="$TMPDIR/torch_constraint.txt"
"$ENV_PY" - << 'EOF' > "$TORCH_CONSTRAINTS"
import torch, torchvision
print(f"torch=={torch.__version__}")
print(f"torchvision=={torchvision.__version__}")
EOF
echo ">>> Pinning PyTorch versions for remaining installs:"
cat "$TORCH_CONSTRAINTS"

echo ">>> Installing SOMA dependencies into $CONDA_ENV_PATH..."
"$ENV_PY" -m pip install -c "$TORCH_CONSTRAINTS" -i https://pypi.tuna.tsinghua.edu.cn/simple \
    opencv-python-headless tqdm matplotlib kornia wandb torchsummary

echo ">>> Verifying strict $BASE isolation, GPU visibility, and Blackwell CUDA computation..."
"$ENV_PY" - << 'EOF'
import os
import sys
import torch

base_real = os.path.realpath(os.environ["BASE"])
checks = {
    "sys.executable": sys.executable,
    "torch.__file__": torch.__file__,
    "TORCH_HOME": os.environ["TORCH_HOME"],
    "CUDA_CACHE_PATH": os.environ["CUDA_CACHE_PATH"],
    "TORCH_EXTENSIONS_DIR": os.environ["TORCH_EXTENSIONS_DIR"],
    "TORCHINDUCTOR_CACHE_DIR": os.environ["TORCHINDUCTOR_CACHE_DIR"],
    "TRITON_CACHE_DIR": os.environ["TRITON_CACHE_DIR"],
    "CONDA_PKGS_DIRS": os.environ["CONDA_PKGS_DIRS"],
    "PIP_CACHE_DIR": os.environ["PIP_CACHE_DIR"],
    "TMPDIR": os.environ["TMPDIR"],
}
for name, path in checks.items():
    real_p = os.path.realpath(path)
    assert real_p.startswith(base_real + os.sep) or real_p == base_real, f"{name} ({real_p}) escapes {base_real}!"
    print(f"  {name:24s} = {real_p}")

try:
    import nvidia
    nv_paths = [os.path.realpath(p) for p in getattr(nvidia, "__path__", [])]
    print(f"  {'nvidia_cuda_libs':24s} = {nv_paths}")
except ImportError:
    pass

print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA is not available!"
gpu_count = torch.cuda.device_count()
assert gpu_count >= 1, "No visible CUDA GPUs!"
for idx in range(gpu_count):
    print(f"Visible GPU {idx}:", torch.cuda.get_device_name(idx))
    x = torch.randn(2, 3, 16, 16, device=f"cuda:{idx}")
    y = x @ x.transpose(-1, -2)
    print(f"Blackwell CUDA compute OK (cuda:{idx}):", tuple(y.shape))
EOF

DINO_DIR="$WORK/facebookresearch_dinov2_main"
if [ ! -f "$DINO_DIR/hubconf.py" ]; then
    echo ">>> Cloning facebookresearch/dinov2 into $DINO_DIR..."
    DINO_OK=0
    for DINO_URL in \
        "https://ghfast.top/https://github.com/facebookresearch/dinov2.git" \
        "https://gh-proxy.com/https://github.com/facebookresearch/dinov2.git" \
        "https://github.com/facebookresearch/dinov2.git"
    do
        rm -rf "$DINO_DIR"
        echo "    Trying $DINO_URL"
        if git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=15 clone --depth 1 "$DINO_URL" "$DINO_DIR"; then
            DINO_OK=1
            break
        fi
    done
    if [ "$DINO_OK" -ne 1 ]; then
        rm -rf "$DINO_DIR"
        echo "ERROR: Failed to clone facebookresearch/dinov2 from all mirrors." >&2
        exit 1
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

mkdir -p "$WORK/sopatch_zips" "$WORK/sodata"

echo ">>> Checking and extracting manually uploaded SOPatch datasets..."
python - << 'EOF'
import os
import zipfile

work = os.environ["WORK"]
zip_dir = os.path.join(work, "sopatch_zips")
data_dir = os.path.join(work, "sodata")
zips = ["SEN1-2.zip", "OSdataset.zip", "WHU-SEN-City.zip"]

missing = []
for z in zips:
    ds = os.path.splitext(z)[0]
    sar_train = os.path.join(data_dir, ds, "train", "sar")
    if os.path.isdir(sar_train) and os.listdir(sar_train):
        print(f"Dataset ready: {ds} ({sar_train})")
        continue

    zp = os.path.join(zip_dir, z)
    if not os.path.isfile(zp):
        alt_zp = os.path.join(data_dir, z)
        if os.path.isfile(alt_zp):
            zp = alt_zp

    if os.path.isfile(zp):
        print(f"Extracting {zp} -> {data_dir} ...")
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(data_dir)
    else:
        missing.append(ds)

print("SOPatch dataset pair counts:")
for ds in ["SEN1-2", "OSdataset", "WHU-SEN-City"]:
    ds_root = os.path.join(data_dir, ds)
    if not os.path.isdir(ds_root):
        print(f"  {ds:14s}: NOT FOUND")
        continue
    for sp in ["train", "val", "test"]:
        p = os.path.join(ds_root, sp, "sar")
        if os.path.isdir(p):
            print(f"  {ds:14s} {sp:5s}: {len(os.listdir(p))} pairs")

if missing:
    print("\nMissing datasets:", ", ".join(missing))
    print(f"Please upload <dataset>.zip to {zip_dir}/ (then re-run 'bash server/setup.sh')")
    print(f"or upload extracted <dataset>/ folders directly to {data_dir}/")
EOF

echo ">>> Setup complete!"
