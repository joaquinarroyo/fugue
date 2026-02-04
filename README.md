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

## Ejecución de Experimentos

### Ver Experimentos Disponibles

```bash
python -m experiments.cli --list
```

Esto mostrará todos los experimentos configurados (E01-E07) con sus parámetros:

| ID  | Dataset    | Model            | Tipo     | Descripción                     |
|-----|------------|------------------|----------|---------------------------------|
| E01 | MNIST      | SimpleCNN        | training | Sanity check (modelo pequeño)   |
| E02 | CIFAR-10   | MobileNetV3-Small| cv       | CV liviano y rápido             |
| E03 | CIFAR-10   | ResNet18         | training | Baseline representativo         |
| E04 | CIFAR-100  | ResNet18         | cv       | CV realista (más clases)        |
| E05 | CIFAR-10   | ResNet18         | hpo      | HPO con pipeline-bound          |
| E06 | CIFAR-10   | ResNet50         | hpo      | HPO pesado (saturación GPU)     |
| E07 | Flowers102 | ResNet50         | training | Caso límite (compute-bound)     |

### Plan de Ejecución de Experimentos

#### Ejecución Secuencial (Baseline)

Ejecuta los experimentos de forma secuencial en la GPU, estableciendo la línea base para el cálculo de speedup.

```bash
./scripts/run_baseline.sh
```

Características:
- Un proceso a la vez
- Utilización GPU sin contención
- Referencia para cálculo de speedup

#### Ejecución Paralela (Multiprocessing)

Múltiples procesos ejecutándose simultáneamente en la misma GPU.

```bash
./scripts/run_parallel.sh        # Sin MPS
./scripts/run_parallel.sh --mps  # Con CUDA MPS
```

Características:
- **Sin MPS:**
    - Múltiples procesos simultáneos
    - Contexto CUDA separado por proceso (mayor overhead)
    - Permite medir contención de recursos
- **Con MPS (Multi-Process Service):**
    - Múltiples procesos simultáneos
    - Contexto CUDA compartido (menor overhead)
    - Mejor utilización de recursos GPU
    - Gestión automática del servicio MPS

#### Ray Distributed (en desarrollo)

```bash
./scripts/run_ray.sh
```

#### UnifiedNN (en desarrollo)

```bash
./scripts/run_unifiednn.sh
```

### Monitorear GPU Durante Experimentos

```bash
# Terminal 1: Ejecutar experimentos
./scripts/run_<experiment_type>.sh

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

Esto genera en `runs/plots/`:
- `speedup.png` - Speedup vs baseline secuencial
- `throughput.png` - Throughput por experimento
- `energy_efficiency.png` - Eficiencia energética (samples/J)
- `gpu_utilization.png` - Distribución de utilización GPU

## Estructura de Resultados

### Estructura de Directorios

```
runs/
├── master_individual.csv          # Métricas de cada job individual
├── master_groups.csv              # Métricas agregadas por grupo de ejecución
├── plots/                         # Gráficos de comparación (generados)
│   ├── speedup.png
│   ├── throughput.png
│   ├── energy_efficiency.png
│   └── gpu_utilization.png
├── E01/
│   └── 20260204_123456/           # Timestamp de ejecución
│       ├── group_summary.json     # Resumen del grupo (T_group, throughput)
│       ├── E01_train_r0/          # Job individual
│       │   ├── config.json        # Configuración del job
│       │   ├── metrics.json       # Métricas de benchmark y validación
│       │   └── gpu_samples.csv    # Serie temporal GPU (opcional)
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
| exp_id         | Experimento (E01-E07)                     |
| dataset        | Dataset usado                             |
| model          | Modelo entrenado                          |
| executor       | `seq`, `mp`, `ray`, `unifiednn`           |
| use_mps        | Si MPS estaba habilitado                  |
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
| exp_id           | Experimento (E01-E07)                      |
| executor         | `seq`, `mp`, `ray`, `unifiednn`            |
| use_mps          | Si MPS estaba habilitado                   |
| mode             | `training`, `cv`, `hpo`                    |
| K                | Número de jobs en el grupo                 |
| T_group          | **Makespan**: tiempo wall-clock del grupo  |
| total_samples    | Total de muestras procesadas               |
| throughput_group | **total_samples / T_group** (samples/s)    |
| energy_group     | Suma de energía de todos los jobs (J)      |
| timestamp        | Fecha/hora de ejecución                    |

### Métricas Derivadas (post-proceso)

- **Speedup** = T_group_seq / T_group_parallel (calculado en `plot_results.py`)
- **Eficiencia energética** = total_samples / energy_group (samples/J)