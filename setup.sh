#!/bin/bash
# Install system + Python dependencies for the Tesina benchmark project.

set -e

echo "Installing dependencies..."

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

# ── Python packages (from pyproject.toml) ───────────────────────────────────
# torch+torchvision require the CUDA 12.6 wheels; the extra index URL cannot
# be expressed inside pyproject.toml so we pass it here.
echo "📦 Installing Python packages from pyproject.toml..."
pip install \
    --extra-index-url https://download.pytorch.org/whl/cu126 \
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
