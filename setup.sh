#!/bin/bash
# Install system + Python dependencies for the Tesina benchmark project.

set -e

echo "Installing dependencies..."

# ── APT system packages ─────────────────────────────────────────────────────
APT_PACKAGES=(
    git
    openssh-client
    nvtop
    lsb-release
    wget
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
    CUDA_DRIVER_VER=$(nvidia-smi 2>/dev/null \
        | grep -oP "CUDA Version: \K[0-9]+\.[0-9]+" || true)
fi

# Map driver CUDA version → PyTorch wheel tag (pick highest supported ≤ driver)
TORCH_CUDA="cu126"  # safe default
if [ -n "$CUDA_DRIVER_VER" ]; then
    CUDA_MAJOR=$(echo "$CUDA_DRIVER_VER" | cut -d. -f1)
    CUDA_MINOR=$(echo "$CUDA_DRIVER_VER" | cut -d. -f2)
    if [ "$CUDA_MAJOR" -ge 13 ]; then
        TORCH_CUDA="cu128"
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

    # Install the matching cuda-toolkit so system libs match the bundled ones.
    # Add the NVIDIA CUDA APT repo if the toolkit package isn't available yet.
    TOOLKIT_PKG="cuda-toolkit-$(echo "$CUDA_DRIVER_VER" | tr '.' '-')"
    if dpkg -l "$TOOLKIT_PKG" &>/dev/null 2>&1; then
        echo "✅ $TOOLKIT_PKG already installed"
    else
        # Ensure NVIDIA repo is configured
        if ! apt-cache show cuda-keyring &>/dev/null 2>&1; then
            echo "📦 Adding NVIDIA CUDA APT repository..."
            UBUNTU_VER=$(lsb_release -rs 2>/dev/null | tr -d '.' || echo "2404")
            KEYRING_DEB="cuda-keyring_1.1-1_all.deb"
            KEYRING_URL="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${UBUNTU_VER}/x86_64/${KEYRING_DEB}"
            wget -q "$KEYRING_URL" -O "/tmp/${KEYRING_DEB}" \
                && sudo dpkg -i "/tmp/${KEYRING_DEB}" \
                && sudo apt-get update -qq \
                || echo "⚠️  Could not add NVIDIA repo — skipping toolkit install."
        fi
        echo "📦 Installing $TOOLKIT_PKG to match driver..."
        if ! sudo apt-get install -y -qq "$TOOLKIT_PKG" 2>/dev/null; then
            echo "⚠️  $TOOLKIT_PKG not available yet (CUDA $CUDA_DRIVER_VER may be too new)."
            echo "   The profiler will use bundled PyTorch libs as fallback."
        fi
    fi
else
    echo "ℹ️  No GPU detected — using default PyTorch wheel: $TORCH_CUDA"
fi

# ── Python packages (from pyproject.toml) ───────────────────────────────────
echo "📦 Installing Python packages from pyproject.toml (torch wheel: $TORCH_CUDA)..."
pip install \
    --extra-index-url "https://download.pytorch.org/whl/${TORCH_CUDA}" \
    -e .
echo "✅ Python dependencies installed"

echo ""
echo "🔍 Verifying NVIDIA drivers and CUDA..."

# Verify nvidia-smi
if ! command -v nvidia-smi &> /dev/null; then
    echo "⚠️  WARNING: nvidia-smi not found — NVIDIA drivers are not installed."
    echo ""
    echo "   To install (Ubuntu/Debian, recommended driver auto-detected):"
    echo "     sudo apt-get install -y ubuntu-drivers-common"
    echo "     sudo ubuntu-drivers autoinstall"
    echo "     sudo reboot"
    echo ""
    echo "   Or pin a specific version (e.g. 550 for the T4):"
    echo "     sudo apt-get install -y nvidia-driver-550"
    echo ""
    echo "   On GCP/cloud images use the vendor's installer instead:"
    echo "     https://cloud.google.com/compute/docs/gpus/install-drivers-gpu"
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

# Install CUDA MPS if missing
if ! command -v nvidia-cuda-mps-control &> /dev/null; then
    echo "📦 Installing NVIDIA CUDA MPS..."
    sudo apt-get install -y -qq nvidia-cuda-mps
    echo "✅ CUDA MPS installed"
else
    echo "✅ CUDA MPS already installed"
fi

echo ""
echo "🎉 Setup complete!"
echo ""
