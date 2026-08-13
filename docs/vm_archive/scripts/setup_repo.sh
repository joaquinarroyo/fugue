#!/usr/bin/env bash
# Etapa 2 del bootstrap: clonar el repo, montar el entorno y prefetchear datos.
# Idempotente. Ver docs/vm_bootstrap.md.
set -uo pipefail
LOG=~/setup_repo.log
exec > >(tee -a "$LOG") 2>&1
echo "=== setup_repo $(date -u) ==="

step() { echo ""; echo ">>> $*"; }

step "1/4 clone"
if [[ ! -d ~/Tesina/.git ]]; then
    GIT_SSH_COMMAND="ssh -i ~/.ssh/id_ed25519 -o StrictHostKeyChecking=accept-new" \
        git clone git@github.com:joaquinarroyo/Tesina.git ~/Tesina || {
        echo "FALLO EL CLONE — revisar que la deploy key este cargada"; exit 1; }
fi
cd ~/Tesina
git config core.sshCommand "ssh -i ~/.ssh/id_ed25519"
git config user.email "tesina-vm@local"
git config user.name "tesina vm"
git log --oneline -1

step "2/4 setup.sh (venv + torch cu130)"
if [[ ! -d ~/Tesina/venv ]]; then
    bash setup.sh
fi

step "3/4 verificacion de stack"
source ~/Tesina/venv/bin/activate
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda :", torch.version.cuda)
print("gpu  :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO DISPONIBLE")
assert torch.cuda.is_available(), "CUDA no disponible"
x = torch.randn(2000, 2000, device="cuda")
print("matmul:", bool((x @ x).sum().isfinite()))
PY

step "4/4 prefetch de datasets (CIFAR baja lento del mirror de Toronto)"
python scripts/prefetch_datasets.py 2>&1 | tail -5

echo "=== fin $(date -u) ==="
