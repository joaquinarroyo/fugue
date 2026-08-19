# Desarrollo de Estrategias para el Entrenamiento Paralelo de Modelos Neuronales en GPUs Individuales

[![CI](https://github.com/joaquinarroyo/Tesina/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/joaquinarroyo/Tesina/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

## Requisitos del Sistema

### Hardware recomendado
- GPU NVIDIA con soporte CUDA (Compute Capability ≥ 3.5)
- CPU con 8 cores y 16GB RAM
- 30GB espacio en disco

### Software Base
- Ubuntu 20.04+ (o distribución basada en Debian)
- Python 3.12 (requerido por `pyproject.toml`)
- NVIDIA Drivers ≥ 550.0

> **CUDA Toolkit no es necesario.** Las wheels de PyTorch (`torch==2.11.0`) bundlean su propio runtime CUDA (`libcudart`, `cuBLAS`, `cuDNN`, `cuFFT`, `NCCL`). Solo hace falta el driver NVIDIA. El toolkit completo solo se requiere si compilás kernels CUDA propios o extensiones C++/CUDA from-source (no es el caso de este proyecto).

## Instalación

### 1. Preparar Entorno Python

```bash
# Clonar repositorio
git clone <repo-url>
cd Tesina

# Crear y activar entorno virtual
python3 -m venv venv
source venv/bin/activate

# Ejecutar script de instalación (requiere sudo para paquetes del sistema)
chmod +x setup.sh
./setup.sh
```

El script instalará automáticamente:
- Dependencias del sistema (git, openssh-client, nvtop) listadas inline en `setup.sh`
- Dependencias de Python desde `pyproject.toml` (modo editable, `pip install -e .`) — incluye PyTorch 2.11.0 con la wheel CUDA que corresponda al driver, torchvision, nvidia-ml-py, pandas, ruff, mypy, pytest, etc.
- Verificación de NVIDIA drivers y CUDA toolkit (deben estar preinstalados)

> El `--extra-index-url https://download.pytorch.org/whl/cuXXX` no se puede expresar en `pyproject.toml` (limitación de PEP 621), y esa es la única razón por la que `setup.sh` existe: detecta la versión de CUDA que reporta el driver y elige la wheel (cu118 … cu130). Sin GPU instala las wheels de CPU. La campaña de agosto corrió sobre `2.11.0+cu130`.

Después de instalar quedan tres comandos disponibles:

```bash
fugue --list                     # experimentos disponibles
fugue --validate                 # verifica que cada experimento resuelva, antes de gastar GPU
fugue --exp E01 --exec mp        # correr uno
fugue-profile --filter resnet18__cifar10
fugue-plots                      # todas las figuras y tablas
```

Las formas `python -m core.cli`, `python -m registry.profile_resources` y
`python -m figs.gen_all_plots` siguen funcionando igual.

### 2. Instalar NVIDIA Drivers (si no están instalados)

Los **drivers NVIDIA** permiten al sistema operativo comunicarse con la GPU.

```bash
# Verificar si ya tienes drivers
nvidia-smi

# Si falla, instalar drivers (ejemplo con driver 550)
sudo apt update
sudo apt install -y nvidia-driver-550

# IMPORTANTE: Reiniciar el sistema después de instalar drivers
# En servidores remotos (GCP, AWS, etc.), usar la consola web para reiniciar
# En sistemas locales: sudo reboot
```

Después del reinicio, `nvidia-smi` debe mostrar información de tu GPU:
```
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 550.163.01             Driver Version: 550.163.01     CUDA Version: 12.6     |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
...
```

### 3. Verificar Instalación Completa

```bash
# 1. Verificar drivers NVIDIA
nvidia-smi

# 2. Verificar PyTorch con CUDA (debe estar en venv activado)
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA disponible: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

**Salida esperada:**
```
PyTorch: 2.11.0+cu130
CUDA disponible: True
GPU: Tesla T4 (o tu GPU)
```

Si todo muestra correctamente, la instalación está completa y lista para ejecutar experimentos.

## Arquitectura

### Módulos Principales

```
helpers/
├── registries.py    # ModelSpec + Registries (experimentos, perfiles, lookups)
├── extensions.py    # @register_model / @register_dataset + carga de plugins externos
├── models.py        # Arquitecturas y sus registros
├── datasets.py      # Loaders de datasets y sus registros (con soporte offline)
├── paths.py         # Directorios data/runs/registry/figs, todos overrideables por entorno
├── hardware.py      # Monitoreo GPU (GPUMonitor) y estimador de concurrencia
├── training.py      # Lógica de entrenamiento (JobSpec, train_one)
├── artifacts.py     # Persistencia de resultados (CSV, con migración de esquema)
├── splitting.py     # Estrategias de partición (CV folds, holdout)
└── utils.py         # Utilidades (seeds, device, mkdir)

core/
├── cli.py           # Interfaz de línea de comandos (--compile, --scheduler, --validate)
├── executors/       # SequentialExecutor, MPSExecutor (+MPSManager), RayExecutor (+TrainActor, HpoTrainable), UnifiedNNExecutor
├── workloads.py     # EnsembleWorkload, CVWorkload, HPOWorkload, MultiModelWorkload
├── unifiednn.py     # Backend de UnifiedNN: MultiModel + UnifiedTrainer
└── stacked_optim.py # Optimizadores sobre params apilados, con hiperparámetros por sub-modelo

registry/
├── experiments.json       # Definiciones E01–E17 (dataset, model, type, size, ...)
├── ram_profiles.json      # VRAM/RAM empíricos, anidados por GPU → (model, dataset)
├── profile_resources.py   # Profiler — escribe bajo la key de GPU activa
└── sim_layouts.py         # Simula impacto de cambios de perfil en cluster layout

figs/
├── plotter.py        # Funciones de plotting (lee master CSVs)
├── gen_tables.py     # Generadores de tablas LaTeX
├── gen_all_plots.py  # Master script: 4 comparaciones → figs/{timestamp}/{approach}/
└── i18n.py           # Strings ES/EN (set_lang)
```

### ModelSpec

`ModelSpec` envuelve a `nn.Module` y lleva el **perfil de recursos** que cada executor consulta para estimar concurrencia. Los valores se cargan desde `ram_profiles.json` y son específicos por executor (porque cada uno paga distinto overhead de RAM):

```python
from helpers.registries import Registries

model = Registries.get_model("resnet18", n_classes=10, in_shape=(3, 32, 32), dataset="cifar10")
model(x)                           # funciona como nn.Module normal
model.vram_mb                      # VRAM peak medida en GPU
model.ram_mb                       # RAM "cold" (1ra instancia, page-cache vacía)
model.ram_mb_marginal              # RAM "warm" (instancias subsiguientes)
```

| Campo                          | Quién lo usa     | Significado                                                            |
|--------------------------------|------------------|------------------------------------------------------------------------|
| `vram_mb`                      | todos            | VRAM peak medida con NVML durante un epoch                             |
| `ram_mb`                       | MPS              | RAM del 1er subproceso (cold page-cache, libs no cargadas)             |
| `ram_mb_marginal`              | MPS              | RAM marginal del N-ésimo subproceso (warm page-cache)                  |
| `ram_mb_compiled`              | MPS + compile    | Como `ram_mb` pero con `torch.compile` (incluye spike de inductor)     |
| `ram_mb_marginal_compiled`     | MPS + compile    | Marginal compilado                                                     |
| `ram_mb_ray`                   | Ray              | RAM del 1er actor (incluye object store + gRPC + CUDA context)         |
| `ram_mb_ray_marginal`          | Ray              | RAM marginal del N-ésimo actor                                         |
| `ram_mb_ray_compiled`          | Ray + compile    | Per-actor RAM compilada (Ray fuerza modelo uniforme cuando compila)    |
| `ram_mb_ray_marginal_compiled` | (no usado)       | Reservado; siempre `None` en práctica                                  |

### Estimador de Concurrencia

`optimize_cluster_layout()` en `hardware.py` decide jointly **cuántos jobs paralelos y cuántos `num_workers` por DataLoader** usar. Itera sobre todos los `num_workers` factibles, llama a `estimate_max_parallel()` en cada paso, y elige la configuración que maximiza primero `jobs` y como tiebreaker `num_workers`.

`estimate_max_parallel()` toma el mínimo de tres límites:

1. **CPU cores** — `floor((cpus × 2) / (0.5 + 2·workers·0.25))`. Pesa main thread (GPU-bound, 0.5) y DataLoader workers (I/O-bound, 0.25), con 2× oversubscription.
2. **RAM disponible** — modelo de RAM:
   - **Uniforme:** `usable / (ram_mb + worker_overhead)` cuando solo hay `ram_mb`
   - **Two-value:** `1 + floor((usable − first) / marginal)` cuando existe `ram_marginal_mb < ram_mb`. La 1ra instancia paga cold page-cache; las siguientes solo el costo privado.
3. **VRAM libre** — `usable / (vram_mb + ctx_overhead)`. `ctx_overhead` solo aplica a Ray (cada actor crea su propio CUDA context, ~250 MB; MPS comparte uno).

`MPSExecutor` hace **un único pass** porque todos los subprocesos comparten contexto. `RayExecutor` hace **dos passes**: primero estima head overhead (~400 MB para `ray.init()` + dashboard), después con ese descuento estima per-worker. El número final se persiste en `master_groups.csv` como `max_parallel` y los jobs se ejecutan en batches de ese tamaño cuando `K > max_parallel`.

### CUDA MPS

La ejecución paralela con `mp` activa automáticamente **CUDA Multi-Process Service (MPS)** vía `core/executors/mps.py` (clase `MPSManager`), que permite a múltiples procesos compartir la GPU mediante time-slicing eficiente sin el overhead de contextos CUDA separados. El daemon se levanta al inicio del grupo y se detiene al final (también en caso de error o `Ctrl+C`).

Si un run anterior dejó MPS huérfano:
```bash
sudo pkill -f nvidia-cuda-mps   # mata daemon + server
sudo rm -rf /tmp/mps_pipe /tmp/mps_log
```

### Profiling de recursos

Los valores de `ram_profiles.json` son mediciones empíricas y dependen del hardware: el archivo se indexa por **slug de GPU** (`HardwareInfo.get_gpu_key()` deriva `nvidia-t4`, `nvidia-l4`, `nvidia-a100-...`, etc. desde `torch.cuda.get_device_name()`) y dentro de cada bucket por `model__dataset`. Cambiar de GPU **no** invalida los perfiles existentes — simplemente se escriben en un bucket nuevo.

```json
{
  "nvidia-t4": { "resnet18__cifar10": { "vram_mb": 229, "ram_mb": 1333, ... } },
  "nvidia-l4": { "vgg16_cbam__imagenette": { "vram_mb": 5335, ... } }
}
```

`Registries.PROFILES` resuelve dinámicamente al bucket de la GPU activa; `Registries.ALL_PROFILES` expone el dict completo. En entornos sin CUDA (CI, dev local) cae al primer bucket para que tests/static-analysis sigan cargando.

Re-perfilar es necesario al **estrenar una GPU nueva** (escribe un bucket nuevo), agregar un modelo, o cambiar batch sizes máximos en `experiments.json`.

```bash
# Re-perfilar todo en la GPU activa (tarda ~30-60 min)
python -m registry.profile_resources --gpu 0

# Solo un margen de seguridad distinto
python -m registry.profile_resources --margin 1.15

# Output personalizado (no toca registry/ram_profiles.json)
python -m registry.profile_resources --output /tmp/profiles_l4.json
```

El profiler corre cada `(modelo, dataset)` en subprocess fresco (subprocess para MPS, Ray actor para Ray) y registra `ram_mb` + `ram_mb_marginal` + variantes compiladas, mergeando bajo la key de GPU detectada (no sobrescribe los buckets de otras GPUs). Drop de page cache antes del baseline para que la medición "cold" sea real.

**Validar cambios sin re-correr experimentos:**
```bash
# Simula cuántos jobs paralelos saldrían con perfiles nuevos vs actuales
python -m registry.sim_layouts
```

`sim_layouts.py` aplica `optimize_cluster_layout` a perfiles current vs future y muestra diff de `(jobs, workers)` por (executor, modelo, compile). Útil para detectar regresiones de capacidad antes de commitear nuevos perfiles.

## Configuración por entorno

Todo tiene default funcional; estas variables existen para correr el framework
fuera de la VM original sin tocar código.

| Variable | Default | Para qué |
|----------|---------|----------|
| `FUGUE_DATA_DIR` | `<repo>/data` | Reusar datasets ya descargados |
| `FUGUE_RUNS_DIR` | `<repo>/runs` | Dónde se escriben resultados y CSV maestros |
| `FUGUE_REGISTRY_DIR` | `<repo>/registry` | Dónde viven `experiments.json` y `ram_profiles.json` — permite definir experimentos propios sin editar el checkout |
| `FUGUE_FIGS_DIR` | `<repo>/figs` | Raíz donde se crea el directorio timestamped de cada render |
| `FUGUE_OFFLINE` | sin definir | Si es truthy no se descarga nada; cada loader falla nombrando la ruta que esperaba |
| `FUGUE_PLUGINS` | sin definir | Módulos o archivos `.py` que registran modelos/datasets extra |

```bash
# Apuntar a una copia existente de los datasets, sin red
FUGUE_DATA_DIR=/mnt/datasets FUGUE_OFFLINE=1 fugue --exp E01 --exec mp
```

## Extender: modelos y datasets propios

Modelos y datasets son tablas nombre → factory (`helpers/extensions.py`). Los
built-in se registran en `helpers/models.py` y `helpers/datasets.py`; el código
externo usa los mismos decoradores y nunca importa el core.

```python
# my_lab/extras.py
from helpers.extensions import DatasetBundle, register_model, register_dataset

@register_model("my_net")
def build(n_classes, in_shape):
    ...                                   # -> nn.Module

@register_dataset("my_data")
def load(root, download):
    ...                                   # -> DatasetBundle(train, test, n_classes, in_shape)
```

```bash
FUGUE_PLUGINS=my_lab.extras fugue --validate
FUGUE_PLUGINS=/ruta/a/extras.py fugue --list
```

Un paquete instalado puede declarar un entry point `fugue.plugins` en lugar de
usar la variable. Todo par (modelo, dataset) nuevo necesita un perfil antes de
poder agendarse:

```bash
python -m registry.profile_resources --filter my_net__my_data
```

### Validar antes de quemar GPU

```bash
fugue --validate
```

Recorre los experimentos y verifica que modelo, dataset y perfil RAM/VRAM
resuelven. No entrena ni carga datasets; sí consulta NVML para identificar la
placa activa y elegir el bucket de perfiles, así que es seguro correrlo con una
campaña en curso pero no es literalmente GPU-free. Un typo en `experiments.json`
se veía antes recién a mitad de la generación de jobs, con la GPU ya reservada.

## Experimentos

### Taxonomía de Tipos

| Tipo | Motivación paralela | K = | Size | Ejemplo |
|------|---------------------|-----|------|---------|
| `ensemble` | N miembros del comité entrenados independientemente con distintos seeds | `committee_size` | small–large | E01-E06 |
| `cv` | K folds independientes de validación cruzada | `folds` | small–large | E07-E11 |
| `hpo` | Trials independientes de búsqueda de hiperparámetros | $\prod_i \|H_i\|$ | small–large | E12-E15 |
| `multi_model` | Workload heterogéneo (modelos/datasets/epochs distintos) — replica grupos del paper UnifiedNN | `len(models)` | mixed | E16-E17 |

### Catálogo (E01–E17)

#### Ensemble (E01-E06)

| ID  | Dataset      | Modelo   | Size   | N  | Epochs | BS  | LR    | Optimizer   | Notas                          |
|-----|--------------|----------|--------|----|--------|-----|-------|-------------|--------------------------------|
| E01 | CIFAR-10     | ResNet18 | medium | 3  | 10     | 128 | 0.01  | SGD(m=0.9)  | Liviano, committee chico       |
| E02 | CIFAR-10     | ResNet18 | medium | 7  | 10     | 128 | 0.01  | SGD(m=0.9)  | Liviano, committee grande      |
| E03 | CIFAR-100    | ResNet50 | large  | 2  | 15     | 64  | 0.01  | SGD(m=0.9)  | Medio, VRAM tight con N=2      |
| E04 | CIFAR-100    | ResNet50 | large  | 5  | 15     | 64  | 0.01  | SGD(m=0.9)  | Medio, saturación VRAM con N=5 |
| E05 | CalHousing   | MLP      | small  | 5  | 20     | 256 | 0.001 | Adam        | Mínimo, overhead scheduling    |
| E06 | CalHousing   | MLP      | small  | 15 | 20     | 256 | 0.001 | Adam        | Mínimo, concurrencias extremas |

#### Cross-Validation (E07-E11)

| ID  | Dataset    | Modelo           | Size   | Folds | Notas                                |
|-----|------------|------------------|--------|-------|--------------------------------------|
| E07 | CIFAR-10   | MobileNetV3-Small| small  | 3     | CV liviano y rápido                  |
| E08 | CIFAR-100  | ResNet18         | medium | 3     | CV realista (más clases)             |
| E09 | CIFAR-100  | MobileNetV3-Small| small  | 5     | CV 5-fold, modelo liviano, bs=64     |
| E10 | CIFAR-10   | ResNet18         | medium | 5     | CV 5-fold, ResNet18, bs=32           |
| E11 | CIFAR-100  | ResNet50         | large  | 5     | CV 5-fold, modelo grande, bs=16      |

#### HPO (E12-E15)

| ID  | Dataset    | Modelo           | Size   | Trials | Notas                                |
|-----|------------|------------------|--------|--------|--------------------------------------|
| E12 | CIFAR-10   | ResNet18         | medium | 6      | HPO pipeline-bound, ResNet18         |
| E13 | CIFAR-10   | ResNet50         | large  | 6      | HPO pesado, ResNet50 + batch chico   |
| E14 | CIFAR-10   | SimpleCNN        | small  | 8      | HPO mínimo, SimpleCNN, trials baratos|
| E15 | CIFAR-100  | MobileNetV3-Small| small  | 9      | HPO liviano, epochs largos           |

#### Multi-Modelo (E16-E17) — replica del paper UnifiedNN (Taki et al. 2024)

| ID  | Modelos                                                | Datasets                          | Notas                                                       |
|-----|--------------------------------------------------------|-----------------------------------|-------------------------------------------------------------|
| E16 | LeNet + ResNet18 + ResNet50                            | MNIST + CIFAR-10 + CIFAR-100      | Grupo A del paper. Requiere ≥16 GB VRAM                     |
| E17 | Transformer + XLM-RoBERTa + VGG16+CBAM                 | WikiText + SST-2 + Imagenette     | Grupo B (NLP+CV). Requiere ≥24 GB VRAM. **No factible en T4** |

> Los perfiles VRAM/RAM de E17 fueron tomados en una **NVIDIA L4** (Ada Lovelace, 24 GB), que comparte arquitectura y VRAM con la **RTX 4090** usada en el paper UnifiedNN (Taki et al. 2024) — más representativa que la T4 (Turing, 16 GB) para reproducir esos workloads.

#### Tipo

- __ensemble__: N miembros de un comité (ensemble / QBC) entrenados independientemente con distintos seeds.
- __cv__: K folds de validación cruzada (ej. 5-fold CV).
- __hpo__: K configuraciones distintas para optimización de hiperparámetros (ej. combinaciones de batch_size, epochs, lr).
- __multi_model__: K modelos heterogéneos (arquitecturas, datasets y epochs distintos) ejecutados como un grupo. Usado en E16/E17 para replicar los grupos del paper UnifiedNN.

#### Size

Clasifica el experimento según la VRAM que consume un único job, medida empíricamente en `ram_profiles.json` con el batch size máximo del experimento:

| Valor    | Modelos                                          | VRAM/job (medido)        |
|----------|--------------------------------------------------|--------------------------|
| `small`  | MLP, SimpleCNN, MobileNetV3-Small                | 20–100 MB                |
| `medium` | ResNet18                                         | ~230 MB                  |
| `large`  | ResNet50                                         | ~445 MB                  |
| `mixed`  | Workloads heterogéneos del paper UnifiedNN (E16/E17) — incluyen VGG16+CBAM (~5.3 GB) y XLM-RoBERTa (~4.6 GB) | hasta ~5 GB por sub-modelo |

Cada categoría expone un comportamiento distinto frente a la concurrencia: los jobs `small` están dominados por el overhead de scheduling, los `medium` se benefician directamente del paralelismo, y los `large` revelan los límites de saturación de VRAM. Los `mixed` (E16/E17) son los únicos que efectivamente saturan la T4 — y de hecho E17 no entra (requiere ≥24 GB).

#### K (committee_size / folds / trials)

- __committee_size__ se usa para experimentos de tipo 'ensemble', es el número de miembros del comité de ensemble.
- __folds__ se usa para experimentos de tipo 'cv', es el número de particiones del dataset para validación cruzada (ej. 5-fold CV).
- __trials__ se usa para experimentos de tipo 'hpo', es el número de configuraciones distintas que se entrenan para optimización de hiperparámetros. Se obtiene a partir de un espacio de búsqueda definido en cada experimento de tipo `hpo` (ej. combinaciones de batch_size, epochs, lr).

### Ejecución

#### Secuencial (Baseline)

Establece T_seq para el cálculo de speedup. Un job a la vez.

```bash
./scripts/run_baseline.sh           # E01-E15 completo
./scripts/run_baseline.sh 8 10      # Solo E08-E10
./scripts/run_baseline.sh 8         # E08 en adelante
```

#### Paralelo (Multiprocessing + MPS)

Múltiples jobs simultáneos en la misma GPU con CUDA MPS.
La concurrencia se estima automáticamente según los recursos disponibles.

```bash
./scripts/run_parallel.sh           # E01-E15 completo
./scripts/run_parallel.sh 8 10      # Solo E08-E10
./scripts/run_parallel.sh 8         # E08 en adelante
```

#### Ray

Ejecución paralela usando Ray como scheduler de tareas distribuidas.
Soporta `--scheduler asha` para HPO con early stopping.

```bash
./scripts/run_ray.sh                # E01-E15 completo
./scripts/run_ray.sh 8 10           # Solo E08-E10
./scripts/run_ray.sh 8              # E08 en adelante

# HPO con sweep de schedulers + compile flags
./scripts/run_hpo_ray.sh
```

#### UnifiedNN

Modelo unificado que entrena todos los jobs dentro de un único proceso PyTorch (comparte CUDA context y datasets entre sub-modelos). Implementa 3 extensiones sobre el diseño paper-equivalente de Taki et al. 2024 (toggleables para ablation studies):

| Flag             | Activado por                     | Qué hace                                                                          |
|------------------|----------------------------------|-----------------------------------------------------------------------------------|
| `vectorized_fwd` | `--enable-vectorized-fwd` (ON)   | `torch.vmap` + `functional_call` → un único kernel batched intra-bucket para K>1. |
| `streams`        | `--enable-streams` (ON)          | Ambient stream por bucket para overlap inter-bucket. Auto-deshabilitado si `--compile` (incompatible con CUDA Graphs). |
| `fused_loss`     | `--enable-fused-loss` (ON)       | Un único kernel CE/MSE sobre `(K·B, C)` en vez de K separadas; prerequisito para `--compile` (estabilidad de shape para CUDA Graph). |

```bash
./scripts/run_unifiednn.sh

# Default: full (todas ON) + compile
python -m core.cli --exp E12 --exec unifiednn --compile

# Baseline paper-equivalente (todas OFF)
python -m core.cli --exp E12 --exec unifiednn --unifiednn-baseline

# Toggle individual sobre baseline
python -m core.cli --exp E16 --exec unifiednn --unifiednn-baseline --enable-streams
```

Los flags activos se persisten en `master_groups.csv` columna `unn_features` (ej. `vf:1,s:1,fl:0`).

#### Ablation study (UnifiedNN, E01/E06/E12/E15/E16/E17)

`scripts/run_ablation.sh` ejecuta 6 configuraciones por experimento en un ladder bifurcado: `A → B → C` (rama streams) y `B → D → D+FL` (rama compile). C y D/D+FL son terminales mutuamente excluyentes (compile auto-desactiva streams). Cubre heterogéneos (E16/E17), homogéneos estructurales con `batch_size` variable en HPO (E12/E15) y homogéneos puros (E01/E06).

```bash
./scripts/run_ablation.sh        # 6 experimentos (36 runs)
./scripts/run_ablation.sh A      # E16 (heterogéneo, 6 runs)
./scripts/run_ablation.sh B      # E17 (heterogéneo, 6 runs — requiere ≥24 GB VRAM)
./scripts/run_ablation.sh C      # E06 (homogéneo puro, 6 runs)
./scripts/run_ablation.sh D      # E01 (homogéneo puro, 6 runs)
./scripts/run_ablation.sh E      # E12 (homogéneo estructural, 6 runs)
./scripts/run_ablation.sh F      # E15 (homogéneo estructural, 6 runs)
./scripts/run_ablation.sh A,B    # solo heterogéneos (12 runs)
./scripts/run_ablation.sh E,F    # solo homogéneos estructurales (12 runs)
./scripts/run_ablation.sh C,D    # solo homogéneos puros (12 runs)
```

Para analizar resultados: filtrar `master_groups.csv` por `exp_id IN ('E01','E06','E12','E15','E16','E17') AND executor='unifiednn'` y leer `unn_features` para identificar cada run.

#### Compile

Cualquier ejecutor admite `--compile` para envolver el modelo en `torch.compile`
antes del entrenamiento.

```bash
python -m core.cli --exp E01 --exec mp --compile
```

### Pre-descargar datasets

Para evitar descargas lazy durante runs largos (especialmente útil en VMs con red lenta o cuotas):

```bash
python -m scripts.prefetch_datasets         # mnist + cifar10 + cifar100 + cal_housing (~350 MB)
python -m scripts.prefetch_datasets --all   # incluye flowers102 (no usado por E01–E17 pero registrado)
```

Los datasets quedan cacheados en `./data/` y se reusan vía `Registries.get_dataset()`.

> WikiText, SST-2 e Imagenette (E17) se descargan via HuggingFace `datasets` la primera vez que se construye el dataset; el script no los precarga.

### Monitorear GPU Durante Experimentos

```bash
# Terminal 1: Ejecutar experimentos
./scripts/run_parallel.sh

# Terminal 2: Monitoreo continuo
nvidia-smi dmon -s pucvmet -c 100

# O usar monitor interactivo
nvtop
```

### Generar Gráficos y Tablas

Después de ejecutar los experimentos, generar análisis comparativo:

```bash
# Master script: 4 comparaciones (base/HPO × compile/no-compile) + tablas LaTeX
python -m figs.gen_all_plots
python -m figs.gen_all_plots --lang en        # Strings en inglés (default: es)
python -m figs.gen_all_plots --comparisons base   # Solo base (omitir HPO)

# Plotter manual y flexible
python -m figs.plotter -e seq mp ray
python -m figs.plotter -e seq mp ray unifiednn -x E01 E03 E05 E07
python -m figs.plotter --group-by executor compile
python -m figs.plotter --filter scheduler=asha --group-by executor scheduler
```

Output en `figs/{YYYY-MM-DD_HH-MM-SS}/{approach}/`:
- `speedup.png` — Speedup relativo al baseline secuencial
- `wallclock.png` — Tiempo wall-clock total por experimento
- `energy.png` — Consumo energético (J)
- `energy_efficiency.png` — Eficiencia energética (samples/J)
- `gpu_util.png`, `vram_peak.png` — Utilización y pico de memoria
- `scatter_util_vs_time.png` — GPU util vs tiempo (punto ideal: abajo-derecha)
- `tabla_*.tex` — Tablas LaTeX con booktabs (compilables con `tectonic`)

## Estructura de Resultados

### Directorios

Un resultado es **una fila**, no un directorio.

```
runs/
├── master_individual.csv          # Una fila por job    (27 columnas)
├── master_groups.csv              # Una fila por grupo  (26 columnas)
└── samples/                       # Opcional: sólo si hubo muestreo de GPU
    └── <group_id>__<job_id>.csv   # Serie temporal (el único dato multi-fila)

figs/                              # Plots y tablas generados (per-render)
└── 2026-05-09_15-40-21/
    ├── base_compile/              # Comparación: ejecutores con compile
    ├── base_nocompile/            # Comparación: ejecutores sin compile
    ├── hpo_compile/               # HPO con compile + sweep de schedulers
    ├── hpo_nocompile/             # HPO sin compile
    └── ablation/                  # Ablación UnifiedNN
```

Antes existía además un árbol `<exp>/<timestamp>/<job>/` con un `config.json` y
un `metrics.json` por job y un `group_summary.json` por grupo: **4573 archivos**
para la campaña de 504 corridas. Todos sus campos son hoy columnas, y la
conversión se verificó lossless antes de borrarlo:

- `metrics.json` era 100 % redundante con `master_individual.csv`
- `group_summary.json` lo era salvo su `env`, que pasó a seis columnas de `master_groups.csv`
- `config.json` guardaba hiperparámetros reconstruibles desde `experiments.json` y el `job_id` — verificado contra los 990 archivos supervivientes, 990/990

El árbol no sólo costaba caro: cuando se destruyó la VM de la campaña se llevó
las accuracies, de las que era el único portador. Ahora viven en el CSV.

La conversión de los datos existentes se hizo una sola vez, con un script que ya
no está en el repo; sigue en el historial de git por si hiciera falta rehacerla
sobre otra copia con el layout viejo.

### Campos en master_individual.csv

| Campo          | Descripción                                                                      |
|----------------|----------------------------------------------------------------------------------|
| group_id       | ID único del grupo de ejecución                                                  |
| job_id         | ID del job individual                                                            |
| exp_id         | Experimento (E01-E17)                                                            |
| dataset        | Dataset usado                                                                    |
| model          | Modelo entrenado                                                                 |
| executor       | `seq`, `mp`, `ray`, `unifiednn`                                                  |
| compile        | Si se usó `torch.compile` (`True`/`False`)                                       |
| num_workers    | DataLoader workers usados                                                        |
| total_time_s   | Tiempo de entrenamiento (segundos)                                               |
| total_samples  | Muestras procesadas (train_size × epochs)                                        |
| throughput_sps | Throughput (samples/segundo)                                                     |
| gpu_util_mean  | Utilización GPU promedio (%) — vacío en `mp`/`ray`/`unifiednn` ¹                |
| gpu_util_max   | Utilización GPU máxima (%) — vacío en `mp`/`ray`/`unifiednn` ¹                  |
| vram_peak_mb   | Pico de memoria VRAM (MB) — vacío en `mp`/`ray`/`unifiednn` ¹                   |
| energy_j       | Energía consumida (Joules)                                                       |
| early_stopped  | Si el trial fue interrumpido por el scheduler (`True`/`False`)                   |
| epochs_run     | Epochs efectivamente ejecutados (< epochs configurados si early_stopped)         |
| gpu_name       | GPU en la que corrió el job                                                      |
| final_train_loss | Loss de entrenamiento final ²                                                  |
| final_train_acc | Accuracy de entrenamiento final (R² en workloads de regresión) ²                |
| final_val_loss | Loss de validación final ²                                                       |
| final_val_acc  | Accuracy de validación final (R² en workloads de regresión) ²                    |

> ¹ En executors paralelos el monitoreo GPU se realiza a nivel de grupo (dispositivo completo), no por job individual. Ver `gpu_util_mean/max` y `vram_peak_mb` en `master_groups.csv`.
>
> ² Estas cuatro vivían sólo en el `metrics.json` de cada job. Al borrar la VM de la campaña se fueron con ella y hubo que recuperarlas de blobs colgados de `.git/objects`; ahora el CSV se basta solo y el árbol de JSON queda como archivo. Un CSV escrito antes de que existieran estas columnas se migra solo (con backup `.pre-schema-upgrade.bak`) la próxima vez que se le agrega una fila.

### Campos en master_groups.csv

| Campo            | Descripción                                                                  |
|------------------|------------------------------------------------------------------------------|
| group_id         | ID único del grupo de ejecución                                              |
| exp_id           | Experimento (E01-E17)                                                        |
| executor         | `seq`, `mp`, `ray`, `unifiednn`                                              |
| compile          | Si se usó `torch.compile` (`True`/`False`)                                   |
| mode             | `ensemble`, `cv`, `hpo`, `multi_model`                                       |
| size             | Categoría de tamaño del job: `small`, `medium`, `large`                      |
| K                | Número de jobs en el grupo                                                   |
| max_parallel     | Concurrencia efectiva usada — vacío en `seq`                                 |
| num_workers      | DataLoader workers por job — vacío en `seq`                                  |
| scheduler        | Scheduler Ray Tune usado en HPO+ray (`asha`, `fifo`, etc.) — vacío si no aplica |
| T_group          | **Makespan**: tiempo wall-clock del grupo                                    |
| total_samples    | Total de muestras procesadas                                                 |
| throughput_group | **total_samples / T_group** (samples/s)                                      |
| energy_group     | Suma de energía de todos los jobs (J)                                        |
| gpu_util_mean    | Utilización GPU promedio del grupo (%) — vacío en `seq` ²                    |
| gpu_util_max     | Utilización GPU máxima del grupo (%) — vacío en `seq` ²                      |
| vram_peak_mb     | Pico de VRAM del dispositivo durante el grupo (MB) — vacío en `seq` ²        |
| timestamp        | Fecha/hora de ejecución                                                      |
| unn_features     | Feature flags activos en UnifiedNN (`vf:1,s:1,fl:1`); vacío para otros executors |
| gpu_name         | GPU en la que corrió el grupo                                                |
| torch_version    | Versión de torch, con el tag de CUDA (`2.11.0+cu130`) ³                      |
| cuda_version     | Versión de CUDA del runtime ³                                                |
| nv_driver_version | Versión del driver NVIDIA ³                                                 |
| gpu_vram_total_mb | VRAM total de la placa (MB)                                                 |
| cpu_model        | Modelo de CPU del host                                                       |
| cpu_cores        | Núcleos del host                                                             |

> ² En `seq` el monitoreo GPU se realiza por job individual (ver `master_individual.csv`). No hay monitor de grupo porque los jobs corren uno a la vez.
>
> ³ El entorno de ejecución vivía sólo dentro del `env` de `group_summary.json`. Es la procedencia que cita la tesis —qué stack de CUDA, qué driver—, así que ahora acompaña a los números que califica en vez de vivir en un archivo que puede separarse de ellos. Está desnormalizado a propósito: una sola lectura, sin join, y `groupby("torch_version")` funciona directo sobre el archivo de resultados.

### Métricas Derivadas (post-proceso)

- **Speedup** = T_group_seq / T_group_X — calculado en `figs/plotter.py` usando `seq` como baseline
- **Eficiencia de paralelismo** = Speedup / K — fracción del speedup ideal logrado

## Desarrollo

### Quality gates (lint, types, tests)

El proyecto usa `ruff` (lint + format), `mypy` (type check) y `pytest` (tests). Configuración en `pyproject.toml`.

```bash
# Setup local — instalar el hook de pre-commit (una sola vez)
pre-commit install

# Correr todos los checks manualmente
pre-commit run --all-files       # ruff + mypy + checks varios
ruff check .                     # solo lint
ruff format .                    # auto-format
mypy                             # type check (lee paths desde pyproject.toml)
pytest tests/                    # tests unitarios
```

### CI

`.github/workflows/ci.yml` corre tres jobs en paralelo en cada PR y en push a `main`:

| Job         | Comando                                    | Notas                                  |
|-------------|--------------------------------------------|----------------------------------------|
| `ruff`      | `ruff check .` + `ruff format --check .`   | Lint + format                          |
| `typecheck` | `mypy`                                     | Caché entre runs                       |
| `tests`     | `pytest tests/ --cov`                      | Torch CPU (no GPU disponible en CI)    |

**Cobertura.** El job de tests falla si baja del 40 % (`[tool.coverage.report]`
en `pyproject.toml`), y publica el detalle en el resumen del run. Es un
**ratchet, no un objetivo**: buena parte del código no puede ejecutarse sin GPU
—kernels vmap, actores de Ray, los entrenamientos reales del profiler— y otra
parte es dibujo de matplotlib, que no se testea por unidad. El techo está muy
por debajo del 100 % por construcción; el piso existe para que un cambio que
borre tests falle el build, no para empujar el número hacia arriba.

CI instala a propósito un subconjunto mínimo: sin `ray`, `sklearn`,
`transformers` ni `datasets`. Todos los módulos que los usan los importan
dentro de la función que los necesita, así que la suite corre igual.

CI saltea cambios solo de docs (`docs/`, `*.md`, `*.pdf`, `*.png`, `*.tex`, `figs/2026-*`, `runs/`) y cancela runs en curso cuando llega un commit nuevo al mismo ref.

> Si `pre-commit install` falla con `Cowardly refusing to install hooks with core.hooksPath set`, correr `git config --unset-all core.hooksPath` y reintentar.

## Troubleshooting

### nvidia-smi falla tras actualización del kernel

**Síntoma:**
```
NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.
Make sure that the latest NVIDIA driver is installed and running.
```

**Causa:** El kernel se actualizó automáticamente pero DKMS no recompiló los módulos NVIDIA para la nueva versión. Esto ocurre porque los módulos del kernel son específicos de cada versión.

**Diagnóstico:**
```bash
# Verificar kernel actual
uname -r
# Ejemplo: 6.12.73+deb13-cloud-amd64

# Verificar para qué kernels están compilados los módulos NVIDIA
/usr/sbin/dkms status
# Ejemplo de salida con el problema:
#   nvidia-current/550.163.01, 6.12.63+deb13-cloud-amd64: installed
#   nvidia-current/550.163.01, 6.12.69+deb13-cloud-amd64: installed
# → Si el kernel actual (6.12.73) no aparece, hay que recompilar.

# Verificar que los módulos no están cargados
lsmod | grep nvidia   # → Sin output = problema confirmado
ls /dev/nvidia*       # → "No such file or directory" = problema confirmado
```

**Solución:**
```bash
# 1. Instalar los headers del kernel actual (necesarios para compilar módulos)
sudo apt-get install -y linux-headers-$(uname -r)

# 2. Recompilar el módulo NVIDIA para el kernel actual
sudo /usr/sbin/dkms install nvidia-current/550.163.01 -k $(uname -r)
# Salida esperada: Building module(s)... done. / Installing ... done.

# 3. Cargar el módulo en el kernel (sin reiniciar)
sudo modprobe nvidia

# 4. Verificar
nvidia-smi
```

**Nota:** Este paso se repite cada vez que el kernel sea actualizado en el sistema. Para evitarlo en el futuro, se puede configurar DKMS para recompilar automáticamente, o anclar la versión del kernel (`apt-mark hold linux-image-$(uname -r)`).

### Ray OOM (workers killed)

**Síntoma:** Ray mata workers con mensaje tipo `Worker killed due to memory pressure`.

**Causas frecuentes:**
1. Perfiles RAM desactualizados o el bucket de GPU activa no fue perfilado (ver `Registries.GPU_KEY` vs keys en `ram_profiles.json`).
2. `ram_mb_ray_marginal` no medido (cae al modelo uniforme, sobreestima capacidad).
3. `RAY_memory_usage_threshold` muy alto.

**Diagnóstico:**
```bash
python -m registry.sim_layouts        # compara current vs future profiles
```

**Solución:** re-perfilar (`python -m registry.profile_resources`) y commitear el `ram_profiles.json` actualizado.

### MPS no inicia o queda zombie

```bash
# Limpiar daemon huérfano antes de un nuevo run
sudo pkill -f nvidia-cuda-mps
sudo rm -rf /tmp/mps_pipe /tmp/mps_log

# Verificar que el daemon levante OK manualmente
nvidia-cuda-mps-control -d
echo quit | nvidia-cuda-mps-control
```

Si el paquete no está instalado: `sudo apt-get install -y nvidia-cuda-mps`.

### `torch.compile` falla

- **Error de `nvcc`/`cpp_extension`** → instalar el CUDA Toolkit (ver sección abajo).
- **Error de Triton (`ptxas` no encontrado)** → reinstalar torch con su wheel oficial: `pip install --force-reinstall --extra-index-url https://download.pytorch.org/whl/cu126 torch==2.11.0`. El wheel trae su propio `ptxas`.
- **Spike de RAM durante `compile`** → `ram_mb_compiled` debería estar populado en `ram_profiles.json`. Si no, re-perfilar con `--compile` activo.

### CUDA Toolkit (instalar solo si lo necesitás)

Por defecto **no hace falta**: las wheels de PyTorch (`cu126`) bundlean su runtime CUDA y Triton bundlea su propio `ptxas`. Solo instalar el toolkit completo si:

- `torch.compile` falla con error de `nvcc`/`cpp_extension` no encontrado
- Vas a compilar extensiones C++/CUDA from-source (apex, flash-attention, kernels propios)
- Necesitás herramientas de profiling/debug (`cuda-gdb`, `nsys`, `nvprof`)

```bash
cd ~/Tesina

# Descargar CUDA 12.6.3
wget https://developer.download.nvidia.com/compute/cuda/12.6.3/local_installers/cuda_12.6.3_560.35.05_linux.run

# Instalar SOLO toolkit (--toolkit mantiene los drivers existentes)
sudo sh cuda_12.6.3_560.35.05_linux.run --silent --toolkit --override

# Agregar CUDA al PATH del sistema
echo 'export PATH=/usr/local/cuda-12.6/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc

# Verificar
nvcc --version

# Opcional: liberar ~4GB
rm cuda_12.6.3_560.35.05_linux.run
```

**Nota:** `--override` permite instalar CUDA en sistemas con gcc 14+ (CUDA 12.6 soporta oficialmente hasta gcc 12).
