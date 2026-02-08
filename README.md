# Desarrollo de Estrategias para el Entrenamiento Paralelo de Modelos Neuronales en GPUs Individuales

## Requisitos del Sistema

### Hardware
- GPU NVIDIA con soporte CUDA (Compute Capability ≥ 3.5)
- Mínimo 8GB RAM
- 20GB espacio en disco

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

## Arquitectura

### Módulos Principales

```
helpers/
├── registries.py    # Registro de experimentos, modelos (ModelSpec) y datasets
├── hardware.py      # Monitoreo GPU (GPUMonitor) y estimador de concurrencia
├── train_core.py    # Lógica de entrenamiento (JobSpec, train_one)
├── artifacts.py     # Persistencia de resultados (JSON, CSV)
├── splitting.py     # Estrategias de partición (CV folds, holdout)
├── mps.py           # Gestión del servicio CUDA MPS
└── utils.py         # Utilidades (seeds, device, mkdir)

experiments/
├── cli.py           # Interfaz de línea de comandos
├── executors.py     # Estrategias de ejecución (seq, mp)
└── workloads.py     # Generadores de jobs (training, cv, hpo)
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

### Catálogo (E01-E12)

| ID  | Dataset    | Modelo           | Tipo     | Descripción                          |
|-----|------------|------------------|----------|--------------------------------------|
| E01 | MNIST      | SimpleCNN        | training | Sanity check (modelo pequeño)        |
| E02 | CIFAR-10   | MobileNetV3-Small| cv       | CV liviano y rápido                  |
| E03 | CIFAR-10   | ResNet18         | training | Baseline representativo              |
| E04 | CIFAR-100  | ResNet18         | cv       | CV realista (más clases)             |
| E05 | CIFAR-10   | ResNet18         | hpo      | HPO con pipeline-bound               |
| E06 | CIFAR-10   | ResNet50         | hpo      | HPO pesado (saturación GPU)          |
| E07 | Flowers102 | ResNet50         | training | Caso límite (compute-bound)          |
| E08 | CIFAR-100  | MobileNetV3-Small| cv       | CV 5-fold, modelo liviano, bs=64     |
| E09 | CIFAR-10   | SimpleCNN        | hpo      | HPO 6 trials, modelo mínimo, bs=32   |
| E10 | CIFAR-10   | ResNet18         | cv       | CV 5-fold, ResNet18, bs=32           |
| E11 | CIFAR-100  | MobileNetV3-Small| hpo      | HPO 4 trials, epochs largos          |
| E12 | CIFAR-100  | ResNet50         | cv       | CV 5-fold, modelo grande, bs=16      |

**E01-E07** usan K=3 (3 repeats/folds/trials). Con valores bajos de K,
el comportamiento depende de si K ≤ max_parallel (todos los jobs corren a la
vez) o K > max_parallel (se requiere batching).

**E08-E12** usan K=4-6 (valores más altos de K). Están diseñados para
escenarios donde es más probable que K > max_parallel, lo que activa el
batching y muestra beneficios reales del paralelismo, especialmente en modelos
pesados con baja utilización GPU individual.

> **Nota:** `max_parallel` depende del hardware disponible (CPU cores, RAM, VRAM)
> y se calcula dinámicamente por el estimador. En nuestro entorno de pruebas
> (Tesla T4, 4 vCPUs, ~12.5 GB RAM) el estimador determinó max_parallel=3 para
> todos los experimentos; con ese valor, E01-E07 (K=3) corrieron en un solo
> batch, mientras que E08-E12 (K=4-6) requirieron al menos 2 batches.
> En hardware con más recursos, max_parallel podría ser mayor y el
> comportamiento de cada grupo cambiaría acorde.

### Ejecución

#### Secuencial (Baseline)

Establece T_seq para el cálculo de speedup. Un job a la vez.

```bash
./scripts/run_baseline.sh           # E01-E12 completo
./scripts/run_baseline.sh 8 10      # Solo E08-E10
./scripts/run_baseline.sh 8         # E08 en adelante
```

#### Paralelo (Multiprocessing + MPS)

Múltiples jobs simultáneos en la misma GPU con CUDA MPS.
La concurrencia se estima automáticamente según los recursos disponibles.

```bash
./scripts/run_parallel.sh           # E01-E12 completo
./scripts/run_parallel.sh 8 10      # Solo E08-E10
./scripts/run_parallel.sh 8         # E08 en adelante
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
python scripts/plot_results.py
```

Genera en `runs/plots/`:
- `speedup.png` — Speedup vs baseline secuencial
- `throughput.png` — Throughput de grupo por experimento
- `wallclock.png` — Tiempo wall-clock por experimento
- `energy.png` — Consumo energético por experimento
- `energy_efficiency.png` — Eficiencia energética (samples/J)
- `gpu_utilization.png` — Distribución de utilización GPU (boxplot)
- `vram_peak.png` — Pico de VRAM por experimento
- `individual_throughput.png` — Throughput por job individual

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
│       ├── E01_train_r0/          # Job individual
│       │   ├── config.json        # Configuración del job
│       │   ├── metrics.json       # Métricas de benchmark y validación
│       │   └── gpu_samples.csv    # Serie temporal GPU
│       ├── E01_train_r1/
│       └── E01_train_r2/
├── E02/
│   └── ...
```

### Campos en master_individual.csv

| Campo          | Descripción                               |
|----------------|-------------------------------------------|
| group_id       | ID único del grupo de ejecución           |
| job_id         | ID del job individual                     |
| exp_id         | Experimento (E01-E12)                     |
| dataset        | Dataset usado                             |
| model          | Modelo entrenado                          |
| executor       | `seq`, `mp`                               |
| total_time_s   | Tiempo de entrenamiento (segundos)        |
| total_samples  | Muestras procesadas (train_size × epochs) |
| throughput_sps | Throughput (samples/segundo)              |
| gpu_util_mean  | Utilización GPU promedio (%)              |
| gpu_util_max   | Utilización GPU máxima (%)                |
| vram_peak_mb   | Pico de memoria VRAM (MB)                 |
| energy_j       | Energía consumida (Joules)                |

### Campos en master_groups.csv

| Campo            | Descripción                                |
|------------------|--------------------------------------------|
| group_id         | ID único del grupo de ejecución            |
| exp_id           | Experimento (E01-E12)                      |
| executor         | `seq`, `mp`                                |
| mode             | `training`, `cv`, `hpo`                    |
| K                | Número de jobs en el grupo                 |
| max_parallel     | Concurrencia efectiva (estimada)           |
| T_group          | **Makespan**: tiempo wall-clock del grupo  |
| total_samples    | Total de muestras procesadas               |
| throughput_group | **total_samples / T_group** (samples/s)    |
| energy_group     | Suma de energía de todos los jobs (J)      |
| timestamp        | Fecha/hora de ejecución                    |

### Métricas Derivadas (post-proceso)

- **Speedup** = T_group_seq / T_group_mp (calculado en `plot_results.py`)
- **Eficiencia** = Speedup / K (qué fracción del paralelismo ideal se logra)
- **Eficiencia energética** = total_samples / energy_group (samples/J)