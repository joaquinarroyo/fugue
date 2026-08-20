#!/usr/bin/env bash
# Install system + Python dependencies for the Tesina benchmark project.
#
# Works on Debian/Ubuntu (the GCP benchmark VMs), on other Linux distributions,
# and on macOS for development. It used to assume all three at once: it invoked
# `sudo apt-get` and `add-apt-repository` unconditionally and demanded exactly
# Python 3.13, so it could not run anywhere but an Ubuntu box.
#
# What it does NOT do is install an NVIDIA driver — that needs a reboot and is
# specific to the host. It detects and reports instead.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$REPO_DIR/venv"
# Keep in sync with requires-python in pyproject.toml.
MIN_PY_MINOR=12
MAX_PY_MINOR=13

echo "Installing dependencies..."
echo ""

# ── Locate a suitable interpreter ────────────────────────────────────────────
# Oldest supported first, NOT newest. The dependencies are pinned to exact
# versions, and the newest interpreter is the one most likely to have no wheel
# for them: on a machine with 3.14 present, picking it got as far as resolving
# and then failed with `ray==2.53.0 not found` — ray publishes cp310..cp313
# only. The declared floor is the version everything is known to support;
# anything newer is a fallback, not a preference.
find_python() {
    local candidate
    for candidate in python3.12 python3.13 python3; do
        if command -v "$candidate" &>/dev/null; then
            if "$candidate" - <<PYEOF 2>/dev/null
import sys
lo, hi = (3, $MIN_PY_MINOR), (3, $MAX_PY_MINOR)
sys.exit(0 if lo <= sys.version_info[:2] <= hi else 1)
PYEOF
            then
                command -v "$candidate"
                return 0
            fi
        fi
    done
    return 1
}

# Ubuntu is the platform this actually has to work on — the benchmark VMs run
# it, macOS is only for development. So on apt systems we install a suitable
# Python instead of printing instructions: 24.04 has 3.12 in its own repos,
# 22.04 (the campaign's image, which ships 3.10) needs deadsnakes.
install_python_apt() {
    local want="python3.$MIN_PY_MINOR"
    echo "📦 No suitable Python — installing $want ..."
    sudo apt-get update -qq || true
    if sudo apt-get install -y -qq "$want" "$want-venv" "$want-dev" 2>/dev/null; then
        return 0
    fi
    echo "📦 Not in the distro repos — adding the deadsnakes PPA ..."
    sudo apt-get install -y -qq software-properties-common || true
    sudo add-apt-repository -y ppa:deadsnakes/ppa >/dev/null 2>&1 || true
    sudo apt-get update -qq || true
    sudo apt-get install -y -qq "$want" "$want-venv" "$want-dev" || return 1
}

if ! PYTHON=$(find_python); then
    if command -v apt-get &>/dev/null && command -v sudo &>/dev/null; then
        install_python_apt || true
        PYTHON=$(find_python) || true
    fi
fi

if [ -z "${PYTHON:-}" ]; then
    echo "❌ No Python between 3.$MIN_PY_MINOR and 3.$MAX_PY_MINOR found."
    echo "   Newer versions are rejected on purpose: the pinned dependencies"
    echo "   (ray, torch) do not publish wheels for them yet."
    if command -v brew &>/dev/null; then
        echo "   Install one with: brew install python@3.$MIN_PY_MINOR"
    else
        echo "   Install one from your package manager or https://www.python.org/downloads/"
    fi
    exit 1
fi
echo "🐍 Using $($PYTHON --version) at $PYTHON"

# ── ensurepip ────────────────────────────────────────────────────────────────
# Debian and Ubuntu strip ensurepip out of the base interpreter and ship it in a
# separate `pythonX.Y-venv` package, so `python -m venv` fails there on an
# otherwise perfectly good Python. It is not a missing interpreter — the error
# ("ensurepip is not available") names a package, not a version, and appears
# only after the venv directory has been half-created.
PY_MINOR=$("$PYTHON" -c "import sys; print(sys.version_info[1])")
if ! "$PYTHON" -c "import ensurepip" 2>/dev/null; then
    if command -v apt-get &>/dev/null && command -v sudo &>/dev/null; then
        echo "📦 ensurepip missing — installing python3.$PY_MINOR-venv ..."
        sudo apt-get update -qq || true
        sudo apt-get install -y -qq "python3.$PY_MINOR-venv" || true
    fi
fi
if ! "$PYTHON" -c "import ensurepip" 2>/dev/null; then
    echo "❌ $PYTHON cannot create virtual environments (no ensurepip)."
    echo "   On Debian/Ubuntu: sudo apt-get install -y python3.$PY_MINOR-venv"
    exit 1
fi

# ── venv ─────────────────────────────────────────────────────────────────────
VENV_PYTHON="$VENV_DIR/bin/python"
# Recreate when the existing venv is too old: reusing one built on 3.11 would
# get as far as `pip install -e .` and then fail on requires-python, after this
# script had already located a suitable interpreter and declined to use it.
venv_is_current() {
    [ -x "$VENV_PYTHON" ] && "$VENV_PYTHON" -c \
        "import sys; sys.exit(0 if sys.version_info >= (3, $MIN_PY_MINOR) else 1)" 2>/dev/null
}
if venv_is_current; then
    echo "✅ Reusing existing venv ($("$VENV_PYTHON" --version))"
else
    if [ -e "$VENV_DIR" ]; then
        echo "📦 Existing venv is older than 3.$MIN_PY_MINOR — recreating ..."
    else
        echo "📦 Creating venv at $VENV_DIR ..."
    fi
    "$PYTHON" -m venv "$VENV_DIR" --clear
    echo "✅ venv ready"
fi

# ── Optional system packages (Debian/Ubuntu only) ────────────────────────────
# Convenience tools, not requirements. A failure here must not abort setup:
# on a locked-down or non-Debian host the Python install below still works.
if command -v apt-get &>/dev/null && command -v sudo &>/dev/null; then
    APT_PACKAGES=(git openssh-client nvtop)
    echo "📦 Installing APT packages: ${APT_PACKAGES[*]}"
    sudo apt-get update -qq || true
    sudo apt-get install -y -qq "${APT_PACKAGES[@]}" || \
        echo "⚠️  Some APT packages failed to install — continuing."
else
    echo "ℹ️  No apt-get — skipping system packages (install git/nvtop yourself if needed)."
fi
echo ""

# ── Pick the PyTorch wheel index from the driver's CUDA version ──────────────
# The driver advertises the maximum CUDA version it supports; choose the
# highest wheel tag at or below it.
CUDA_DRIVER_VER=""
if command -v nvidia-smi &>/dev/null; then
    # Driver >=580 (CUDA 13) renamed the header field "CUDA Version:" to
    # "CUDA UMD Version:", so match both spellings. grep -P is GNU-only, so
    # use sed for portability to macOS/BSD.
    CUDA_DRIVER_VER=$(nvidia-smi 2>/dev/null \
        | sed -n 's/.*CUDA \(UMD \)\?Version: *\([0-9]\+\.[0-9]\+\).*/\2/p' | head -n1 || true)
fi

TORCH_INDEX=""
if [ -n "$CUDA_DRIVER_VER" ]; then
    CUDA_MAJOR=${CUDA_DRIVER_VER%%.*}
    CUDA_MINOR=${CUDA_DRIVER_VER##*.}
    if   [ "$CUDA_MAJOR" -ge 13 ]; then TORCH_CUDA="cu130"
    elif [ "$CUDA_MAJOR" -eq 12 ]; then
        if   [ "$CUDA_MINOR" -ge 8 ]; then TORCH_CUDA="cu128"
        elif [ "$CUDA_MINOR" -ge 6 ]; then TORCH_CUDA="cu126"
        elif [ "$CUDA_MINOR" -ge 4 ]; then TORCH_CUDA="cu124"
        elif [ "$CUDA_MINOR" -ge 1 ]; then TORCH_CUDA="cu121"
        else                               TORCH_CUDA="cu118"
        fi
    else TORCH_CUDA="cu118"
    fi
    TORCH_INDEX="https://download.pytorch.org/whl/${TORCH_CUDA}"
    echo "ℹ️  Driver CUDA $CUDA_DRIVER_VER → PyTorch wheel: $TORCH_CUDA"
elif [ "$(uname -s)" = "Darwin" ]; then
    echo "ℹ️  macOS — installing default (CPU/MPS) PyTorch wheels."
    echo "    Benchmarks need an NVIDIA GPU; this is a development install."
else
    TORCH_INDEX="https://download.pytorch.org/whl/cpu"
    echo "ℹ️  No NVIDIA GPU detected — installing CPU PyTorch wheels."
fi

# ── Python packages ──────────────────────────────────────────────────────────
echo "📦 Installing Python packages from pyproject.toml ..."
"$VENV_DIR/bin/pip" install --upgrade -q pip
if [ -n "$TORCH_INDEX" ]; then
    # The extra index URL cannot be expressed in PEP 621 metadata, which is the
    # only reason this script is needed for a plain `pip install -e .`.
    "$VENV_DIR/bin/pip" install --extra-index-url "$TORCH_INDEX" -e "$REPO_DIR"
else
    "$VENV_DIR/bin/pip" install -e "$REPO_DIR"
fi
echo "✅ Python dependencies installed"
echo ""

# ── Report GPU tooling ───────────────────────────────────────────────────────
echo "🔍 Verifying NVIDIA drivers and CUDA..."
if ! command -v nvidia-smi &>/dev/null; then
    if [ "$(uname -s)" = "Darwin" ]; then
        echo "ℹ️  macOS has no NVIDIA driver — experiments must run on a GPU host."
    else
        echo "⚠️  nvidia-smi not found — NVIDIA drivers are not installed."
        echo "   On Ubuntu/Debian (incl. GCP):"
        echo "     wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb"
        echo "     sudo dpkg -i cuda-keyring_1.1-1_all.deb"
        echo "     sudo apt-get update && sudo apt-get install -y cuda-drivers && sudo reboot"
    fi
else
    if gpu_output=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>&1) \
       && ! echo "$gpu_output" | grep -qi "failed\|error"; then
        echo "✅ GPU detected: $gpu_output"
    else
        echo "⚠️  nvidia-smi cannot talk to the driver — usually a kernel module"
        echo "   built for a different kernel than the one now running."
        echo "   On Debian/Ubuntu, rebuild it with:"
        echo "     sudo dkms install \$(dkms status | grep -i nvidia | head -n1 | awk -F'[,/ ]' '{print \$1\"/\"\$2}') -k \$(uname -r)"
        echo "     sudo modprobe nvidia"
    fi

    # nvcc is NOT required: the PyTorch wheels bundle their own CUDA runtime and
    # Triton bundles ptxas. Reported only so you know if cuda-gdb/nsys exist.
    if command -v nvcc &>/dev/null; then
        echo "✅ CUDA toolkit: $(nvcc --version | grep release | awk '{print $5}')"
    else
        echo "ℹ️  nvcc not found — fine for normal use (wheels bundle the runtime)."
    fi

    # Ships with the driver; no separate package.
    if command -v nvidia-cuda-mps-control &>/dev/null; then
        echo "✅ CUDA MPS available"
    else
        echo "⚠️  nvidia-cuda-mps-control missing — the MPS executor (--exec mp) will not work."
    fi
fi

# ── Report the LaTeX engine ──────────────────────────────────────────────────
# Reported, not installed, for the same reason as the driver: it is a large
# host-specific dependency. And it is not needed to *generate* a table — the
# .tex fragment is the artifact, produced by string formatting. tectonic only
# renders the standalone preview PDF beside it.
echo ""
echo "🔍 Verifying the LaTeX engine (for table previews)..."
if command -v tectonic &>/dev/null || [ -x /opt/homebrew/bin/tectonic ]; then
    echo '✅ tectonic available — fugue tables will render preview PDFs' 
else
    echo 'ℹ️  tectonic not found. fugue tables still writes every .tex, which' 
    echo "   is what the thesis includes; only the preview PDFs are skipped."
    echo "   To get them:"
    echo "     macOS:  brew install tectonic"
    echo "     Linux:  curl -fsSL https://drop-sh.fullyjustified.net | sh"
fi

echo ""
echo "🎉 Setup complete."
echo ""
echo "   source venv/bin/activate"
echo "   fugue --help                    # every sub-command"
echo "   fugue list                      # experiments"
echo "   fugue validate                  # check every experiment resolves"
echo "   fugue run --exp E01 --exec mp   # run one"
echo ""
echo "   Optional overrides:"
echo "     FUGUE_DATA_DIR   reuse datasets already on disk (default: ./data)"
echo "     FUGUE_RUNS_DIR   where results are written      (default: ./runs)"
echo "     FUGUE_OFFLINE=1  never download a dataset"
echo "     FUGUE_PLUGINS    modules registering extra models/datasets"
echo ""
