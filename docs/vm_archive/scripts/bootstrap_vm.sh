#!/usr/bin/env bash
# Bootstrap de la VM de experimentos. Idempotente: se puede re-correr tras una
# preempción sin romper nada. Ver docs/vm_bootstrap.md.
set -uo pipefail
LOG=~/bootstrap.log
exec > >(tee -a "$LOG") 2>&1
echo "=== bootstrap $(date -u) ==="

step() { echo ""; echo ">>> $*"; }

step "1/5 gcc-12 (el kernel gcp fue compilado con gcc-12; sin esto falla DKMS)"
if ! command -v gcc-12 >/dev/null; then
    sudo apt-get update -qq
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq gcc-12 build-essential
    sudo update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-12 100
fi
gcc --version | head -1

step "2/5 driver NVIDIA"
if ! nvidia-smi >/dev/null 2>&1; then
    cd /tmp
    wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
    sudo dpkg -i cuda-keyring_1.1-1_all.deb
    sudo apt-get update -qq
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cuda-drivers
fi
nvidia-smi | head -12 || echo "AVISO: nvidia-smi sigue fallando; puede requerir reboot"

step "3/5 dependencias de sistema"
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv python3-dev git tmux

step "4/5 clave ssh para GitHub"
if [[ ! -f ~/.ssh/id_ed25519 ]]; then
    ssh-keygen -t ed25519 -N "" -C "tesina-vm" -f ~/.ssh/id_ed25519
fi
ssh-keyscan -H github.com >> ~/.ssh/known_hosts 2>/dev/null
echo "PUBKEY_INICIO"
cat ~/.ssh/id_ed25519.pub
echo "PUBKEY_FIN"

step "5/5 estado"
echo "listo para clonar el repo una vez agregada la deploy key"
echo "=== fin $(date -u) ==="
