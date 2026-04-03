# Desarrollo de Estrategias para el Entrenamiento Paralelo de Modelos Neuronales en GPUs Individuales

## Requisitos del Sistema

### Hardware recomendado
- GPU NVIDIA con soporte CUDA (Compute Capability ≥ 3.5)
- CPU con 8 cores y 16GB RAM
- 30GB espacio en disco

### Software Base
- Ubuntu 20.04+ (o distribución basada en Debian)
- Python 3.10+
- NVIDIA Drivers ≥ 550.0
- CUDA Toolkit 12.6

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
- Dependencias del sistema (git, openssh-client, nvtop)
- Dependencias de Python (PyTorch 2.10.0, torchvision, nvidia-ml-py, pandas)
- Verificación de NVIDIA drivers y CUDA toolkit (deben estar preinstalados)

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

### 3. Instalar CUDA Toolkit (si no está instalado)

**CUDA Toolkit** contiene:
- **nvcc**: Compilador CUDA (compila código GPU)
- **cuDNN**: Bibliotecas optimizadas para deep learning
- **cuBLAS, cuFFT**: Bibliotecas matemáticas para GPU
- Headers y herramientas de desarrollo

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

# Verificar instalación
nvcc --version

# Opcional: Eliminar instalador (libera ~4GB de espacio)
rm cuda_12.6.3_560.35.05_linux.run
```

**Salida esperada:**
```
Cuda compilation tools, release 12.6, V12.6.85
```

**Nota:** `--override` permite instalar CUDA en sistemas con gcc 14+ (CUDA 12.6 soporta oficialmente hasta gcc 12).

### 4. Verificar Instalación Completa

```bash
# 1. Verificar drivers NVIDIA
nvidia-smi

# 2. Verificar CUDA toolkit
nvcc --version

# 3. Verificar PyTorch con CUDA (debe estar en venv activado)
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA disponible: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

**Salida esperada del test de PyTorch:**
```
PyTorch: 2.10.0+cu126
CUDA disponible: True
CUDA version: 12.6
GPU: Tesla T4 (o tu GPU)
```

Si todo muestra correctamente, la instalación está completa y lista para ejecutar experimentos.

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

## Arquitectura

### Módulos Principales

```
helpers/
├── registries.py    # Registro de experimentos, modelos 
y datasets
├── hardware.py      # Monitoreo GPU (GPUMonitor) y estimador de concurrencia
├── training.py      # Lógica de entrenamiento (JobSpec, train_one)
├── artifacts.py     # Persistencia de resultados (JSON, CSV)
├── splitting.py     # Estrategias de partición (CV folds, holdout)
├── mps.py           # Gestión del servicio CUDA MPS
└── utils.py         # Utilidades (seeds, device, mkdir)

experiments/
├── cli.py           # Interfaz de línea de comandos
├── executors.py     # Estrategias de ejecución (seq, mp, ray)
└── workloads.py     # Generadores de jobs (ensemble, cv, hpo)

plots/
└── compare.py       # Generación de gráficos comparativos entre executors
```

### ModelSpec

`ModelSpec` es un wrapper de `nn.Module` que además lleva el perfil de recursos
del modelo (VRAM y RAM estimados). Esto permite que el estimador de concurrencia
tome decisiones informadas sin depender de valores hardcodeados externos:

```python
from helpers.registries import Registries

model = Registries.get_model("resnet18", n_classes=10, in_shape=(3, 32, 32))
model.vram_mb  # → 700   (VRAM estimada por job)
model.ram_mb   # → 550   (RAM base estimada por job)
model(x)       # funciona como nn.Module normal
```

### Estimador de Concurrencia

`estimate_max_parallel()` en `hardware.py` evalúa dinámicamente cuántos
procesos de entrenamiento pueden correr en paralelo sin OOM, considerando
tres bottlenecks:

1. **CPU cores** — con pesos por tipo de thread (main=0.5, DataLoader worker=0.25) y 2× oversubscription
2. **RAM disponible** — proceso base + overhead de DataLoader workers
3. **VRAM libre** — según perfil del modelo (de `ModelSpec`)

Retorna el mínimo de los tres límites. Los jobs se ejecutan en batches de
ese tamaño cuando K > max_parallel.

### CUDA MPS

La ejecución paralela siempre activa **CUDA Multi-Process Service (MPS)**,
que permite a múltiples procesos compartir la GPU mediante time-slicing eficiente
sin el overhead de contextos CUDA separados. MPS se gestiona automáticamente
al inicio y fin de cada grupo de ejecución paralela.

## Experimentos

### Taxonomía de Tipos

| Tipo | Motivación paralela | K = | Size | Ejemplo |
|------|---------------------|-----|------|---------|
| `ensemble` | N miembros del comité entrenados independientemente con distintos seeds | `committee_size` | small–large | E01-E06 |
| `cv` | K folds independientes de validación cruzada | `folds` | small–large | E07-E11 |
| `hpo` | Trials independientes de búsqueda de hiperparámetros | $\prod_i \|H_i\|$ | small–large | E12-E15 |

### Catálogo (E01-E15)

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

#### Tipo

- __ensemble__: N miembros de un comité (ensemble / QBC) entrenados independientemente con distintos seeds.
- __cv__: K folds de validación cruzada (ej. 5-fold CV).
- __hpo__: K configuraciones distintas para optimización de hiperparámetros (ej. combinaciones de batch_size, epochs, lr).

#### Size

Clasifica el experimento según la VRAM que consume un único job:

| Valor    | Modelos                                | VRAM/job aprox. |
|----------|----------------------------------------|-----------------|
| `small`  | MLP, SimpleCNN, MobileNetV3-Small      | < 500 MB        |
| `medium` | ResNet18                               | ~2 GB           |
| `large`  | ResNet50                               | ~5 GB           |

Cada categoría expone un comportamiento distinto frente a la concurrencia: los jobs `small` están dominados por el overhead de scheduling, los `medium` se benefician directamente del paralelismo, y los `large` revelan los límites de saturación de VRAM.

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

#### Ray _(WIP)_

Ejecución paralela usando Ray como scheduler de tareas distribuidas.

```bash
./scripts/run_ray.sh                # E01-E15 completo
./scripts/run_ray.sh 8 10           # Solo E08-E10
./scripts/run_ray.sh 8              # E08 en adelante
```

#### UnifiedNN _(WIP — no implementado)_

Enfoque de modelo unificado que entrena todos los jobs dentro de un único proceso PyTorch.

```bash
./scripts/run_unifiednn.sh
```

### Monitorear GPU Durante Experimentos

```bash
# Terminal 1: Ejecutar experimentos
./scripts/run_parallel.sh

# Terminal 2: Monitoreo continuo
nvidia-smi dmon -s pucvmet -c 100

# O usar monitor interactivo
nvtop
```

### Generar Gráficos de Comparación

Después de ejecutar los experimentos, generar análisis comparativo:

```bash
# Comparar todos los experimentos entre seq y mp
python -m plots.compare -e seq mp

# Incluir ray y/o unifiednn cuando estén disponibles
python -m plots.compare -e seq mp ray -x E01 E03 E05 E07
python -m plots.compare -e seq mp ray unifiednn

# Output personalizado
python -m plots.compare -e seq mp --output runs/plots/custom
```

Genera en `runs/plots/`:
- `speedup.png` — Speedup relativo al baseline secuencial
- `wallclock.png` — Tiempo wall-clock total por experimento
- `energy.png` — Consumo energético por experimento (J)
- `energy_efficiency.png` — Eficiencia energética (samples/J)
- `gpu_util.png` — Utilización GPU promedio por experimento
- `vram_peak.png` — Pico de VRAM por experimento
- `accuracy_strip.png` — Accuracy final por job (verifica reproducibilidad entre executors)
- `scatter_util_vs_time.png` — GPU util vs tiempo total; punto ideal abajo-derecha; color=executor, forma=tamaño del job

## Estructura de Resultados

### Directorios

```
runs/
├── master_individual.csv          # Métricas de cada job individual
├── master_groups.csv              # Métricas agregadas por grupo
├── plots/                         # Gráficos generados
├── E01/
│   └── 20260207_203110/           # Timestamp de ejecución
│       ├── group_summary.json     # Resumen del grupo
│       ├── E01_al_s0/             # Job individual (committee member 0)
│       │   ├── config.json        # Configuración del job
│       │   ├── metrics.json       # Métricas de benchmark y validación
│       │   └── gpu_samples.csv    # Serie temporal GPU
│       ├── E01_al_s1/
│       └── E01_al_s2/
├── E02/
│   └── ...
```

### Campos en master_individual.csv

| Campo          | Descripción                                                                      |
|----------------|----------------------------------------------------------------------------------|
| group_id       | ID único del grupo de ejecución                                                  |
| job_id         | ID del job individual                                                            |
| exp_id         | Experimento (E01-E15)                                                            |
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

> ¹ En executors paralelos el monitoreo GPU se realiza a nivel de grupo (dispositivo completo), no por job individual. Ver `gpu_util_mean/max` y `vram_peak_mb` en `master_groups.csv`.

### Campos en master_groups.csv

| Campo            | Descripción                                                                  |
|------------------|------------------------------------------------------------------------------|
| group_id         | ID único del grupo de ejecución                                              |
| exp_id           | Experimento (E01-E15)                                                        |
| executor         | `seq`, `mp`, `ray`, `unifiednn`                                              |
| compile          | Si se usó `torch.compile` (`True`/`False`)                                   |
| mode             | `ensemble`, `cv`, `hpo`                                                      |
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

> ² En `seq` el monitoreo GPU se realiza por job individual (ver `master_individual.csv`). No hay monitor de grupo porque los jobs corren uno a la vez.

### Métricas Derivadas (post-proceso)

- **Speedup** = T_group_seq / T_group_X — calculado en `plots/compare.py` usando `seq` como baseline
- **Eficiencia de paralelismo** = Speedup / K — fracción del speedup ideal logrado