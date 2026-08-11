# Runbook — levantar la VM de experimentos desde cero

Notas acumuladas del bootstrap de `tesina-t4-rerun` (agosto 2026), escritas al
borrar esa instancia. Cada punto es algo que costó tiempo descubrir.

## 0. Antes que nada: presupuesto

Los créditos de prueba gratuita **vencen a los 90 días**, se hayan usado o no.
En la cuenta anterior vencieron USD 516.82 sin gastar y todo lo posterior se
pagó de verdad.

- Anotar la fecha de vencimiento apenas se crea la cuenta.
- Configurar alerta de presupuesto de entrada:

```bash
gcloud billing budgets create \
  --billing-account=<ACCOUNT_ID> \
  --display-name="tesina" \
  --budget-amount=50USD \
  --threshold-rule=percent=0.5 \
  --threshold-rule=percent=0.9
```

## 1. Conseguir la GPU

Las T4 sufren stockout global seguido. La vez anterior hubo que barrer las 51
zonas con T4 hasta encontrar capacidad. Consecuencia práctica: **una vez que la
instancia arranca, pararla es un riesgo** — puede no volver a haber capacidad al
re-encenderla. Presupuestar el tiempo de cómputo de corrido.

Perfil que funcionó: `n1-standard-8` + 1× Tesla T4, Ubuntu 22.04, disco 100 GB,
STANDARD (no spot), ~USD 0.73/hr. Para reproducir UnifiedNN hace falta L4
(E17 pico ~14 GB de VRAM); E16 entra en T4 (pico 1.3 GB).

## 2. Driver NVIDIA

La imagen de Ubuntu 22.04 **viene sin driver**. Al instalar `cuda-drivers`, el
build de DKMS falla hasta instalar **gcc-12**: el kernel `6.8.0-1064-gcp` fue
compilado con gcc-12 y la imagen trae gcc-11.

```bash
sudo apt-get install -y gcc-12
sudo apt-get install -y cuda-drivers      # -> driver 610.57.04 / CUDA 13.3
```

Los drivers ≥580 renombraron el campo de `nvidia-smi` a `CUDA UMD Version:`;
`setup.sh` ya contempla las dos formas.

## 3. Repo y entorno

Deploy key de la VM (`~/.ssh/id_ed25519.pub`) agregada al repo, clonar, y
`setup.sh` (venv py3.13, wheel cu130 automático). Verificar que torch quedó en
`+cu130` antes de correr nada.

**Gotcha de despliegue:** los `git pull` en la VM fallaban por un conflicto
local en `setup.sh`. Desplegar cambios con
`git checkout origin/main -- <archivos>` en vez de `pull`, preservando
`runs/master_*.csv`.

## 4. Datasets

CIFAR baja del mirror de Toronto a ~100 kB/s: **~1 hora** antes de la primera
unidad. Prefetchear antes de lanzar la campaña, y nunca dejar que una descarga
caiga dentro de una medición.

Ya está resuelto en código: `get_dataset` usa root absoluto
(`Path(__file__).parent.parent/"data"`). Antes, Ray Tune hacía chdir por trial,
el root relativo no encontraba el cache y CIFAR se re-descargaba **dentro** de
`T_group`, inflándolo 12×.

## 5. Sincronizar resultados — LO MÁS IMPORTANTE

La campaña de agosto subió **solo los CSV maestros**; los directorios por
corrida nunca volvieron al repo. Al limpiar la VM se perdieron 498 directorios
que solo se pudieron recuperar de los blobs colgados de `.git/objects`.

`master_individual.csv` **no tiene columnas de accuracy**: si no se sincronizan
los `metrics.json`, ese dato se pierde entero.

Al terminar cada pasada, desde la VM:

```bash
git add -A runs/ && git commit -m "add: resultados pasada N" && git push
```

Y nunca encadenar `git add -A` con `git reset --hard`: el `add` mete los
archivos sin trackear en el índice y el `reset` los borra del disco.

## 6. Cache de Inductor

`core/cli.py` fija `TORCHINDUCTOR_CACHE_DIR` **al tope del módulo, antes de
importar torch** (inductor memoiza el dir en el import) y hace `rmtree` antes de
cada corrida con compile. Sin eso, las pasadas 2 y 3 reusaban kernels de la 1 y
saltaban el warmup, contaminando las mediciones de `--compile`.

## 7. Monitoreo durante la campaña

Solo lecturas de log/CSV y `nvidia-smi`. **Ningún workload en la VM mientras
corre la campaña**, contamina las mediciones.
