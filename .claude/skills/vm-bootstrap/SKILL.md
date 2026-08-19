---
name: vm-bootstrap
description: Levantar desde cero la VM de GCP con GPU donde corren los experimentos, y operarla durante una campaña. Usar cuando el usuario quiera crear/reconstruir la VM, hable de "levantar la VM", "bootstrap", "instancia nueva", "conseguir una T4/L4", falle el driver NVIDIA o DKMS, haya que sincronizar resultados desde la VM, o pregunte por costos y cuota de GCP. Cada punto acá es algo que ya costó tiempo descubrir una vez.
---

# Levantar la VM de experimentos desde cero

Notas del bootstrap de `tesina-t4-rerun` (agosto 2026), escritas al borrar esa
instancia. No es una guía genérica de GCP: es lo que salió mal.

## 0. Presupuesto, antes que nada

Los créditos de prueba gratuita **vencen a los 90 días**, se hayan usado o no.
En la cuenta anterior vencieron USD 516.82 sin gastar y todo lo posterior se
pagó de verdad.

- Anotar la fecha de vencimiento apenas se crea la cuenta.
- Configurar la alerta de presupuesto de entrada, no después:

```bash
gcloud billing budgets create \
  --billing-account=<ACCOUNT_ID> \
  --display-name="tesina" \
  --budget-amount=50USD \
  --threshold-rule=percent=0.5 \
  --threshold-rule=percent=0.9
```

## 1. Conseguir la GPU

Las T4 sufren stockout global seguido; la vez anterior hubo que barrer las 51
zonas con T4 hasta encontrar capacidad. La consecuencia práctica importa más que
el dato: **una vez que la instancia arranca, pararla es un riesgo** — puede no
haber capacidad al re-encenderla. Presupuestar el cómputo de corrido.

Perfil que funcionó: `n1-standard-8` + 1× Tesla T4, Ubuntu 22.04, disco 100 GB,
STANDARD (no spot), ~USD 0.73/hr.

Para reproducir los workloads del paper UnifiedNN hace falta L4: E17 pica ~14 GB
de VRAM. E16 entra en T4 (pico 1.3 GB).

## 2. Driver NVIDIA

La imagen de Ubuntu 22.04 **viene sin driver**. Al instalar `cuda-drivers` el
build de DKMS falla hasta instalar **gcc-12**: el kernel `6.8.0-1064-gcp` se
compiló con gcc-12 y la imagen trae gcc-11.

```bash
sudo apt-get install -y gcc-12
sudo apt-get install -y cuda-drivers      # -> driver 610.57.04 / CUDA 13.3
```

Los drivers ≥580 renombraron el campo de `nvidia-smi` a `CUDA UMD Version:`.
`setup.sh` contempla las dos formas.

## 3. Repo y entorno

Agregar la deploy key de la VM (`~/.ssh/id_ed25519.pub`) al repo, clonar, y
correr `setup.sh` — detecta el CUDA del driver y elige el wheel. Verificar que
torch quedó en `+cu130` antes de correr nada.

**Gotcha de despliegue:** los `git pull` en la VM fallaban por un conflicto
local en `setup.sh`. Desplegar con `git checkout origin/main -- <archivos>` en
vez de `pull`, preservando `runs/master_*.csv`.

Después del setup, antes de lanzar nada:

```bash
fugue --validate     # modelo, dataset y perfil RAM/VRAM de cada experimento
```

## 4. Datasets

CIFAR baja del mirror de Toronto a ~100 kB/s: **~1 hora** antes de la primera
unidad. Prefetchear antes de lanzar la campaña, y nunca dejar que una descarga
caiga dentro de una medición.

```bash
python -m scripts.prefetch_datasets
```

Si ya hay una copia en la VM (o en un disco montado), apuntar `$FUGUE_DATA_DIR`
ahí y saltear la descarga; `$FUGUE_OFFLINE=1` la prohíbe del todo y hace que
cada loader falle nombrando la ruta que esperaba.

El root es absoluto por diseño. Cuando era relativo, Ray Tune hacía chdir por
trial, el cache no se encontraba y CIFAR se re-descargaba **dentro** de
`T_group`, inflándolo 12×.

## 5. Sincronizar resultados — LO MÁS IMPORTANTE

La campaña de agosto subió **solo los CSV maestros**; los directorios por
corrida nunca volvieron al repo. Al limpiar la VM se perdieron 498 directorios
que sólo se pudieron recuperar de los blobs colgados de `.git/objects`, porque
la accuracy vivía únicamente en sus `metrics.json`.

Eso ya no puede volver a pasar: `runs/` son dos CSV y **la accuracy es una
columna** (`final_train/val_acc`, `final_train/val_loss`). Sincronizar los dos
archivos alcanza para no perder nada.

Al terminar cada pasada, desde la VM:

```bash
git add -A runs/ && git commit -m "add: resultados pasada N" && git push
```

Y nunca encadenar `git add -A` con `git reset --hard`: el `add` mete los
archivos sin trackear en el índice y el `reset` los borra del disco sin que
queden en ningún commit.

## 6. Cache de Inductor

`core/cli.py` fija `TORCHINDUCTOR_CACHE_DIR` **al tope del módulo, antes de
importar torch** (inductor memoiza el dir en el import) y hace `rmtree` antes de
cada corrida con compile. Sin eso, las pasadas 2 y 3 reusaban kernels de la 1 y
saltaban el warmup, contaminando las mediciones de `--compile`.

## 7. Durante la campaña

Sólo lecturas de log/CSV y `nvidia-smi`. **Ningún otro workload en la VM
mientras corre la campaña**: contamina las mediciones.
