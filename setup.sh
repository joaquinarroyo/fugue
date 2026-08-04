#!/bin/bash
# Install system + Python dependencies for the Tesina benchmark project.

set -e

echo "Installing dependencies..."

# ── Python 3.13 + venv ──────────────────────────────────────────────────────
if ! command -v python3.13 &> /dev/null; then
    echo "📦 Installing Python 3.13..."
    sudo apt-get update -qq
    sudo add-apt-repository ppa:deadsnakes/ppa -y
    sudo apt-get update -qq
    sudo apt-get install -y -qq python3.13 python3.13-venv python3.13-dev
    echo "✅ Python 3.13 installed"
fi

VENV_DIR="$(dirname "$0")/venv"
VENV_PYTHON="$VENV_DIR/bin/python"
# Recreate venv if it doesn't exist or its python isn't 3.13
if [ ! -f "$VENV_PYTHON" ] || ! "$VENV_PYTHON" --version 2>&1 | grep -q "^Python 3\.13"; then
    echo "📦 Creating venv with Python 3.13..."
    python3.13 -m venv "$VENV_DIR" --clear
    echo "✅ venv created"
fi

# ── APT system packages ─────────────────────────────────────────────────────
APT_PACKAGES=(
    git
    openssh-client
    nvtop
)

sudo apt-get update -qq
echo "📦 Installing APT packages: ${APT_PACKAGES[*]}"
sudo apt-get install -y -qq "${APT_PACKAGES[@]}"
echo "✅ System dependencies installed"

echo ""

# ── Detect CUDA version from driver ─────────────────────────────────────────
# The driver advertises the max CUDA version it supports. We use this to:
#   1. Pick the closest PyTorch wheel tag (cu118/cu121/cu124/cu126/cu128).
#   2. Install the matching cuda-toolkit so system libs and bundled libs agree.
CUDA_DRIVER_VER=""
if command -v nvidia-smi &> /dev/null; then
    # Driver >=580 (CUDA 13) renamed the header field "CUDA Version:" to
    # "CUDA UMD Version:", so match both spellings.
    CUDA_DRIVER_VER=$(nvidia-smi 2>/dev/null \
        | grep -oP "CUDA (UMD )?Version:\s*\K[0-9]+\.[0-9]+" | head -n1 || true)
fi

# Map driver CUDA version → PyTorch wheel tag (pick highest supported ≤ driver)
TORCH_CUDA="cu126"  # safe default
if [ -n "$CUDA_DRIVER_VER" ]; then
    CUDA_MAJOR=$(echo "$CUDA_DRIVER_VER" | cut -d. -f1)
    CUDA_MINOR=$(echo "$CUDA_DRIVER_VER" | cut -d. -f2)
    if [ "$CUDA_MAJOR" -ge 13 ]; then
        TORCH_CUDA="cu130"
    elif [ "$CUDA_MAJOR" -eq 12 ]; then
        if   [ "$CUDA_MINOR" -ge 8 ]; then TORCH_CUDA="cu128"
        elif [ "$CUDA_MINOR" -ge 6 ]; then TORCH_CUDA="cu126"
        elif [ "$CUDA_MINOR" -ge 4 ]; then TORCH_CUDA="cu124"
        elif [ "$CUDA_MINOR" -ge 1 ]; then TORCH_CUDA="cu121"
        else                               TORCH_CUDA="cu118"
        fi
    elif [ "$CUDA_MAJOR" -eq 11 ]; then
        TORCH_CUDA="cu118"
    fi
    echo "ℹ️  Driver CUDA: $CUDA_DRIVER_VER → PyTorch wheel: $TORCH_CUDA"
else
    echo "ℹ️  No GPU detected — using default PyTorch wheel: $TORCH_CUDA"
fi

# ── Python packages (from pyproject.toml) ───────────────────────────────────
echo "📦 Installing Python packages from pyproject.toml (torch wheel: $TORCH_CUDA)..."
"$VENV_DIR/bin/pip" install \
    --extra-index-url "https://download.pytorch.org/whl/${TORCH_CUDA}" \
    -e .
echo "✅ Python dependencies installed"

echo ""
echo "🔍 Verifying NVIDIA drivers and CUDA..."

# Verify nvidia-smi
if ! command -v nvidia-smi &> /dev/null; then
    echo "⚠️  WARNING: nvidia-smi not found — NVIDIA drivers are not installed."
    echo ""
    echo "   Installing via CUDA deb repo (works on GCP and bare-metal Ubuntu/Debian):"
    echo "     wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb"
    echo "     sudo dpkg -i cuda-keyring_1.1-1_all.deb"
    echo "     sudo apt-get update && sudo apt-get install -y cuda-drivers"
    echo "     sudo reboot"
else
    gpu_output=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>&1) && gpu_ok=true || gpu_ok=false
    if $gpu_ok && ! echo "$gpu_output" | grep -qi "failed\|error"; then
        echo "✅ GPU detected: $gpu_output"
    else
        echo "⚠️  nvidia-smi cannot communicate with the NVIDIA driver"
        # Try to repair: rebuild DKMS for the current kernel
        KVER=$(uname -r)
        DKMS_MOD=$(dkms status 2>/dev/null | grep -i nvidia | head -n1 | awk -F'[,/ ]' '{print $1 "/" $2}') || true
        if [ -n "$DKMS_MOD" ]; then
            echo "🔧 DKMS module found: $DKMS_MOD"
            echo "🔧 Current kernel: $KVER"
            # Install kernel headers if missing
            if [ ! -d "/lib/modules/$KVER/build" ]; then
                echo "📦 Installing linux-headers-$KVER..."
                sudo apt-get install -y -qq "linux-headers-$KVER"
            fi
            # Rebuild + install NVIDIA module for current kernel
            echo "🔧 Rebuilding NVIDIA module for kernel $KVER..."
            sudo dkms install "$DKMS_MOD" -k "$KVER"
            # Load the module
            echo "🔧 Loading NVIDIA module..."
            sudo modprobe nvidia
            # Re-check
            gpu_output=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>&1) && gpu_ok=true || gpu_ok=false
            if $gpu_ok && ! echo "$gpu_output" | grep -qi "failed\|error"; then
                echo "✅ GPU detected (repaired): $gpu_output"
            else
                echo "❌ Could not auto-repair NVIDIA driver"
            fi
        else
            echo "❌ No NVIDIA module found in DKMS"
            echo "   Install the NVIDIA driver manually"
        fi
    fi
fi

# nvcc / CUDA toolkit is NOT required by default — PyTorch wheels (cu126) bundle
# their own CUDA runtime and Triton bundles its own ptxas. We still report status
# so you know whether tools like cuda-gdb / nsys are available.
if ! command -v nvcc &> /dev/null; then
    echo "ℹ️  nvcc not found — CUDA toolkit not installed (this is OK for normal use)."
    echo "   Only install if torch.compile fails with nvcc/cpp_extension errors,"
    echo "   if you need cuda-gdb/nsys, or if you'll build CUDA C++ extensions."
    echo "   Install instructions: see 'CUDA Toolkit' section in README.md."
else
    echo "✅ CUDA toolkit detected: $(nvcc --version | grep 'release' | awk '{print $5}')"
fi

# nvidia-cuda-mps-control ships with the NVIDIA driver — no separate package needed.
if ! command -v nvidia-cuda-mps-control &> /dev/null; then
    echo "⚠️  nvidia-cuda-mps-control not found — MPS executor (--exec mp) will not work."
    echo "   It is bundled with the NVIDIA driver; install the driver first (see above)."
else
    echo "✅ CUDA MPS available"
fi

echo ""
echo "🎉 Setup complete!"
echo ""
