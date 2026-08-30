# fugue

[![CI](https://github.com/joaquinarroyo/fugue/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/joaquinarroyo/fugue/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

**fugue** entrena muchos modelos neuronales en una sola GPU y mide qué se gana
según cómo se los ejecute. Se le declara una carga de trabajo —un ensemble, una
validación cruzada, una búsqueda de hiperparámetros, un conjunto heterogéneo de
modelos—, se elige una estrategia de concurrencia, y deja en un CSV el tiempo,
la energía, la utilización de GPU y el pico de memoria de esa corrida.

_El nombre viene de la fuga musical: varias voces independientes entran con el
mismo tema y suenan a la vez, cada una completa, sobre un único instrumento._

## Marco

fugue es la herramienta experimental de la **Tesina de Grado** _Desarrollo de
estrategias para el entrenamiento paralelo de modelos neuronales en GPUs
individuales_ — [Licenciatura en Ciencias de la
Computación](https://dcc.fceia.unr.edu.ar), Facultad de Ciencias Exactas,
Ingeniería y Agrimensura, UNR.

- Autor: Joaquín Arroyo
- Director: Dr. Matías Gerard · Codirector: Dr. Leandro Vignolo

El documento —metodología, resultados, análisis y conclusiones— vive en un repo
aparte: [thesis](https://github.com/joaquinarroyo/thesis). Este README cubre
únicamente cómo usar la herramienta.

## Por qué

El caso frecuente en un laboratorio no es un modelo enorme sino **muchos
modelos chicos**: cinco folds, diez semillas, veinte configuraciones de
hiperparámetros. Ninguno llena la GPU por sí solo. Correrlos de a uno
desperdicia la placa; correrlos todos juntos a veces la satura y termina siendo
peor. Cuál de las dos cosas pasa depende del modelo, del batch size, de la RAM
del host y de la GPU concreta — no se deduce, se mide.

fugue existe para medirlo en tu hardware, con las cuatro estrategias corriendo
la misma carga bajo las mismas condiciones.

Sirve si tenés **una** GPU y muchos entrenamientos independientes que lanzar. No
sirve para repartir **un** modelo grande entre varias GPUs: eso es DDP/FSDP y es
otro problema.

## Objetivo

Comparar, sobre la misma medición, cuatro formas de ocupar una GPU individual:

| `--exec` | Cómo reparte la GPU | Dónde suele convenir |
|----------|---------------------|----------------------|
| `seq` | Un job por vez | Baseline contra el que se calcula el speedup |
| `mp` | Procesos que comparten SMs vía CUDA MPS | Jobs medianos que no saturan la VRAM |
| `ray` | Procesos multiplexados en el tiempo, con planificador | HPO con early stopping |
| `unified_model` | Un solo proceso, un solo contexto CUDA | Muchos jobs chicos, donde domina el overhead por proceso |

La comparación se sostiene sobre invariantes de medición: misma GPU, mismo
entorno de software, mismos datos y mismas semillas para todas las estrategias.
El entorno de ejecución (versiones de torch, CUDA, driver, CPU) queda guardado
en cada fila de resultados, junto a los números que califica.

## Ejecutores built-in

Cada ejecutor es una forma distinta de repartir la GPU entre los jobs de una
carga. Corren la misma carga y escriben las mismas métricas, así que la
comparación entre ellos es directa. Lo que sigue es lo mínimo para elegir uno y
saber qué esperar; el desarrollo completo —qué mide cada mecanismo, cómo se
comportan y por qué— está en la tesina (trabajo en curso).

### `seq` — Secuencial

Corre un job por vez, en el mismo proceso, hasta terminarlos todos. No hay
concurrencia: es el denominador contra el que se calcula el speedup de las
otras tres. Cada job recibe su propia semilla derivada de `--seed`.

### `mp` — Procesos concurrentes con CUDA MPS

Lanza los jobs como procesos independientes (`spawn`) que comparten la GPU a
través de **CUDA MPS**: sus kernels conviven en distintos SMs en lugar de
turnarse. El ejecutor levanta y baja el daemon `nvidia-cuda-mps-control` por su
cuenta, y le asigna a cada cliente una fracción de SMs vía
`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`, repartida en partes iguales entre los
procesos concurrentes.

El costo es que cada proceso paga su propio contexto CUDA, su propia copia del
dataset y, con `--compile`, su propia compilación.

Requiere que `nvidia-cuda-mps-control` esté instalado y alcanzable en el `PATH`
(en varias distros vive en `/usr/sbin`). `setup.sh` avisa si falta.

### `ray` — Ray Tune

Lanza los jobs como actores de Ray, o como *trials* de Ray Tune cuando la carga
es una búsqueda de hiperparámetros. **No usa MPS**: cada worker abre su propio
contexto CUDA y el driver los multiplexa en el tiempo, alternando contextos en
lugar de repartir SMs.

Lo que aporta no es el mecanismo de compartición sino el planificador:
`--scheduler` acepta `fifo`, `asha`, `median` y `hyperband`, y los tres últimos
cortan temprano los trials que van peor. En HPO eso suele pesar más que
cualquier ganancia por concurrencia; fuera de HPO —ensambles, validación
cruzada— no hay nada que podar y solo queda el overhead del coordinador.

### `unified_model` — Modelo Unificado

`--exec unified_model` entrena todos los jobs dentro de un único proceso
PyTorch, compartiendo el contexto CUDA y una sola copia de cada dataset. Es una
implementación propia inspirada en el paper UnifiedNN (Taki et al. 2024), con
tres extensiones que se pueden apagar de a una para estudios de ablación:

| Flag | Qué hace |
|------|----------|
| `--enable-vectorized-fwd` | `torch.vmap` + `functional_call`: un único kernel batched para K sub-modelos homogéneos |
| `--enable-streams` | Un stream CUDA por bucket, para solapar buckets distintos (se desactiva solo con `--compile`) |
| `--enable-fused-loss` | Una sola loss sobre `(K·B, C)` en vez de K separadas |

Vienen las tres activadas. `--unified-model-baseline` las apaga —configuración
equivalente al paper— y después se reactivan de a una. La combinación efectiva
queda persistida en la columna `features` (p. ej. `vf:1,s:1,fl:0`).

Para medirlas de a una, `--sweep ablation` corre las seis configuraciones
canónicas (baseline → vmap → dos ramas terminales, streams y compile, cada una
con y sin fused loss) en vez de una sola. Las flags y la escalera las declara el
ejecutor, no la CLI: un ejecutor nuevo con perillas propias las publica en su
`FeatureSet` y aparecen solas en `fugue run --help`.

## Instalación

Python 3.12 o 3.13, y ~30 GB de disco. Dos escenarios soportados, y sólo dos:

| | Para qué | Qué hace falta |
| --- | --- | --- |
| **Linux** (Debian/Ubuntu y otras) | Correr benchmarks. Es el único donde los números significan algo. | GPU NVIDIA con driver ≥ 550 |
| **macOS** (Apple Silicon o Intel) | Desarrollo: escribir código, correr los tests, generar figuras desde CSV ya medidos. | Nada especial |

**No hace falta el CUDA Toolkit**: las wheels de PyTorch traen su propio runtime
CUDA. `setup.sh` detecta el sistema y resuelve las dos rutas — `apt-get` en
Linux, `brew` en macOS — y en macOS instala el stack CPU y saltea todo lo de
NVIDIA en vez de fallar.

Windows no está soportado y no está previsto que lo esté.

```bash
git clone https://github.com/joaquinarroyo/fugue.git
cd fugue
python3 -m venv venv && source venv/bin/activate
./setup.sh
```

`setup.sh` detecta la versión de CUDA que reporta el driver, elige la wheel de
PyTorch que corresponde (cu118 … cu130, o CPU si no hay GPU) e instala el
proyecto en modo editable. Existe sólo por eso: ese índice extra no se puede
declarar en `pyproject.toml`.

Verificar que quedó todo:

```bash
nvidia-smi                                                    # driver vivo
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
fugue validate                                                # cada experimento resuelve
```

## Uso

La instalación deja **un solo comando**, `fugue`, y todo lo demás cuelga de él
como subcomando. `fugue --help` los lista; `fugue <subcomando> --help` muestra
las opciones de cada uno.

| Subcomando | Para qué |
|------------|----------|
| `fugue run` | Correr experimentos: uno, un rango, o una matriz entera |
| `fugue list` | Listar los experimentos disponibles |
| `fugue validate` | Chequear que cada experimento resuelva, sin entrenar |
| `fugue profile` | Medir VRAM/RAM por par (modelo, dataset) — una vez por GPU nueva |
| `fugue simulate` | Ver qué layout dan los perfiles de hoy, y qué cambiaría con unos nuevos |
| `fugue prefetch` | Descargar los datasets antes de medir |
| `fugue plots` | Generar todas las figuras y tablas LaTeX |
| `fugue plotter` | Graficar a mano: elegir ejecutores, experimentos, agrupación |
| `fugue tables` | Generar sólo las tablas LaTeX |

Flujo típico:

```bash
fugue list                         # qué experimentos hay
fugue validate                     # que resuelvan modelos, datasets y perfiles
fugue profile                      # opcional: perfilar la GPU (~30-60 min, una sola vez)

fugue run --exp E01 --exec seq     # baseline
fugue run --exp E01 --exec mp      # MPS
fugue run --exp E01 --exec ray --scheduler asha
fugue run --exp E01 --exec unified_model --compile

fugue plots                        # figuras + tablas de todo lo corrido
```

Flags principales de `fugue run`:

| Flag | Default | Qué hace |
|------|---------|----------|
| `--exp E01` | obligatorio | Experimentos: ids, rangos (`E08:E10`), listas (`1,4,5`) o `all` |
| `--task` | `classification` | Qué aprende el modelo: decide la loss y qué mide "accuracy" (sólo ad-hoc) |
| `--exec` | `seq` | Estrategias: `seq`, `mp`, `ray`, `unified_model` (acepta varias) |
| `--compile` | off | `off`, `on` o `both` (corre cada celda sin y con `torch.compile`) |
| `--scheduler` | `fifo` | Schedulers de Ray Tune (acepta varios; sólo aplica a `--exec ray`) |
| `--seed` / `--split-seed` | 42 / 0 | Semilla de entrenamiento y de partición |
| `--gpu` | 0 | Índice de GPU |
| `--max-parallel` | estimado | Cuántos jobs a la vez (sub-modelos en `unified_model`) |
| `--num-workers` | estimado | Workers de DataLoader por job |

### Concurrencia: estimada, o a mano

Cuántos jobs corren a la vez y con cuántos workers de DataLoader se estima a
partir de los perfiles de VRAM/RAM medidos y de los cores del host, y queda
registrado en la columna `max_parallel` del CSV de grupos.

**El perfil es opcional.** Si no hay uno para ese par (modelo, dataset) —GPU
recién estrenada, modelo propio— no hay nada por qué dividir la memoria, así que
fugue avisa y lanza todos los jobs juntos. Puede entrar, o puede dar OOM: no hay
chequeo posible sin haber medido antes. Ahí entra `--max-parallel`, que fija el
tamaño del grupo a mano y permite ir bajándolo hasta que entre:

```bash
fugue run --exp E02 --exec mp                    # los 7 juntos, sin red de seguridad
fugue run --exp E02 --exec mp --max-parallel 3   # de a 3
```

`fugue profile` sigue siendo lo que convierte esa prueba y error en una
estimación: una vez medido el par, la concurrencia sale sola y `--max-parallel`
pasa a ser innecesario.

### Campañas

`fugue run` acepta varios experimentos y varias configuraciones a la vez: el
producto de lo que le pases es la matriz de corridas.

```bash
fugue run --exp E01:E15 --exec seq                   # baseline completo
fugue run --exp E08:E10 --exec mp --compile          # sólo E08–E10, compilado
fugue run --exp 1,4,5 --exec seq mp ray              # tres ejecutores, tres experimentos
fugue run --exp E12:E15 --exec ray --scheduler fifo asha --compile both
fugue run --exp all --exec unified_model --sweep ablation --passes 3 --resume
```

- La selección de experimentos son ids (`E01 E03`), rangos inclusivos (`E08:E10`,
  `E08:`, `:E05`), listas (`1,4,5`) o `all`.
- `--compile both` corre cada celda sin y con `torch.compile`; `--scheduler` sólo
  se expande para Ray, así que barrerlo no duplica corridas de los otros.
- `--passes N` repite la matriz entera; `--resume` saltea las celdas que ya
  figuran en `master_groups.csv` (con `--since TIMESTAMP` para ignorar campañas
  viejas), y `--retries N` reintenta una celda que falla.

Cada celda corre en su propio proceso, como hacían los scripts de bash que esto
reemplazó. No es un detalle de implementación: la caché de TorchInductor se
limpia al arrancar el proceso, así que el warmup de `--compile` se mide en frío,
el contexto CUDA arranca limpio y el allocator no llega fragmentado de la corrida
anterior. Además, es lo que permite matar y reintentar una celda colgada —hay un
watchdog que la da por muerta si deja de consumir CPU **y** GPU.

### Configuración por entorno

Todo tiene default funcional; estas variables existen para correr fugue fuera de
la máquina original sin tocar código.

| Variable | Default | Para qué |
|----------|---------|----------|
| `FUGUE_DATA_DIR` | `<repo>/data` | Reusar datasets ya descargados |
| `FUGUE_RUNS_DIR` | `<repo>/runs` | Dónde se escriben los CSV de resultados |
| `FUGUE_REGISTRY_DIR` | `<repo>/registry` | Dónde se guarda lo que *vos* definís y medís. Arranca vacía; apuntala a otro lado y el tool lee y escribe ahí, empezando de cero |
| `FUGUE_FIGS_DIR` | `<repo>/figs` | Raíz de los renders de figuras |
| `FUGUE_OFFLINE` | sin definir | Si es truthy no se descarga nada: cada loader falla nombrando la ruta que esperaba |
| `FUGUE_PLUGINS` | sin definir | Módulos o archivos `.py` que registran modelos/datasets extra |

```bash
FUGUE_DATA_DIR=/mnt/datasets FUGUE_OFFLINE=1 fugue run --exp E01 --exec mp
```

## Qué produce

Un resultado es **una fila**, no un directorio:

```
runs/
├── master_individual.csv   # una fila por job:   tiempo, throughput, energía, accuracy final
├── master_groups.csv       # una fila por grupo: makespan, energía total, VRAM pico, entorno
└── samples/                # opcional: series temporales de GPU, si hubo muestreo

figs/2026-08-19_15-40-21/   # un directorio por render
├── base_compile/ …         # speedup, wall-clock, energía, utilización, VRAM
└── table_*.tex             # tablas LaTeX (booktabs)
```

Las columnas que más se usan: `executor`, `compile`, `exp_id`, `T_group`
(makespan del grupo), `throughput_group`, `energy_group`, `vram_peak_mb`,
`max_parallel`. El esquema completo de ambos CSV está en [AGENTS.md](AGENTS.md).

El speedup no se guarda: se deriva al graficar, como el `T_group` de `seq` sobre
el de la estrategia comparada.

### Figuras y tablas

`fugue plots` dibuja lo que hay en los CSV: una comparación para las cargas que
no son HPO y otra para HPO, sobre los experimentos que efectivamente aparezcan
—no sobre una lista fija en el código—. `fugue tables` genera sólo las tablas y
`fugue plotter` deja elegir a mano ejecutores, experimentos y agrupación.

```bash
fugue plots                                    # todo lo que haya
fugue plots --comparison base --lang en
fugue plots --experiments E01 E02 E03          # sólo estos
fugue plots --comparison ablation              # estudio de extensiones (opt-in)
fugue plots --comparison quality               # paridad de accuracy (opt-in)
```

Las dos últimas responden preguntas propias de esta tesina —cuánto aporta cada
extensión del Modelo Unificado, y si la accuracy se mantiene—, así que hay que
pedirlas por nombre: no aparecen en el render por defecto.

## Experimentos

17 experimentos vienen con la herramienta (`helpers/experiments.py`), en cuatro familias:

| Familia | IDs | Qué paraleliza | K |
|---------|-----|----------------|---|
| `ensemble` | E01–E06 | Miembros de un comité: mismo modelo, distintas semillas | 3–15 |
| `cv` | E07–E11 | Folds de validación cruzada | 3–5 |
| `hpo` | E12–E15 | Configuraciones de hiperparámetros | 6–9 |
| `multi_model` | E16–E17 | Modelos, datasets y epochs heterogéneos a la vez | 3 |

Van de cargas mínimas —un MLP sobre CalHousing, donde manda el overhead de
scheduling— a cargas que saturan la placa: E16 y E17 replican los grupos del
paper UnifiedNN, y E17 necesita ≥ 24 GB de VRAM (no entra en una T4).

`fugue list` los imprime con sus hiperparámetros.

### Correr algo que no está en el registro

No hace falta definir un experimento para probar uno: `fugue run` acepta la
descripción directa, arma la definición en memoria y corre.

```bash
fugue run --model resnet18 --dataset cifar10 --k 5 --epochs 10 --exec mp
fugue run --model mlp --dataset cal_housing --task regression --type cv --k 5
fugue run --model resnet18 --dataset cifar10 --type hpo \
          --search-space lr=0.1,0.01 batch_size=64,128 --exec ray
fugue run --type multi_model --model lenet resnet18 --dataset mnist cifar10
```

El id que queda registrado en los CSV es `adhoc` salvo que pases `--name`. Los
resultados son filas como cualquier otra: mismo esquema, mismas figuras. Para
que algo quede fijo sí conviene escribirlo en `registry/experiments.json`, que
se fusiona sobre el catálogo built-in —o apuntar `FUGUE_REGISTRY_DIR` a una
copia propia—.

Antes de una corrida larga conviene precargar los datasets:

```bash
fugue prefetch   # los siete datasets del catálogo, incluidos wikitext, sst2 e imagenette
```

## Extender

Todo lo que la herramienta conoce vive en un registro y se declara con un
decorador: modelos, datasets, tipos de workload y ejecutores. El código externo
usa los mismos decoradores que los built-in y nunca importa el core.

### Modelos y datasets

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
FUGUE_PLUGINS=my_lab.extras fugue validate
fugue profile --filter my_net__my_data   # opcional: sin esto no se estima la concurrencia
```

Un paquete instalado puede declarar un entry point `fugue.plugins` en lugar de
usar la variable de entorno.

### Ejecutores y tipos de workload

Un ejecutor se declara una vez, con su slug, y el resto pregunta: el slug es lo
que acepta `--exec`, lo que se guarda en la columna `executor` del CSV, y de
dónde salen el color y la etiqueta de las figuras y tablas.

```python
from core.executors import ExecutionStrategy, register_executor

@register_executor("mine", label="Mío", color="#8172B2")
class MyExecutor(ExecutionStrategy):
    def execute(self, jobs, gpu_index, seed):
        ...                               # -> (results, group_metrics)
```

Un tipo de workload —cómo se expande un experimento en jobs— se registra igual,
bajo el valor que después lleva el campo `type` del experimento:

```python
from core.workloads import WorkloadStrategy, register_workload

@register_workload("my_sweep")
class MySweep(WorkloadStrategy):
    def generate_jobs(self, exp_id, **kwargs):
        ...                               # -> [JobSpec, ...]
```

Los flags declarativos de un ejecutor (`baseline`, `group_gpu_metrics`,
`supports_scheduler`, `features_target`, `records`, `options`) son lo que evita
el `if executor == "ray"` repartido por el código. Las escaleras de ablación no
son un flag aparte: salen de las `sweeps` del `FeatureSet` que declara
`features_target`.

### Tasks y optimizadores

Una task define su loss, cómo se le da forma a la salida antes de esa loss, y
qué número reporta como "accuracy" —una tasa de aciertos, un R², una accuracy
por token—:

```python
from helpers.tasks import TaskSpec, register_task

register_task(TaskSpec(
    slug="my_task",
    criterion=MyLoss,
    prepare=lambda out, y: (out, y),
    evaluate=lambda model, loader, device: {"loss": ..., "acc": ...},
))
```

Un optimizador se registra con sus **dos** implementaciones, porque el proyecto
lo construye dos veces: una por job (torch común) y otra apilada sobre K
sub-modelos en el Modelo Unificado. Registrarlas juntas es lo que impide que
exista para tres ejecutores y falte en el cuarto:

```python
from helpers.optimizers import OptimizerSpec, register_optimizer

register_optimizer(OptimizerSpec(
    slug="lion",
    build=lambda params, lr, **kw: Lion(params, lr=lr, **kw),
    stacked_target="my_lab.stacked:build_stacked_lion",   # opcional
))
```

Sin `stacked_target`, el Modelo Unificado rechaza ese optimizador por nombre en
vez de adivinar. Lo mismo con una task sin kernel vectorizado.

## Desarrollo

```bash
pre-commit install           # una vez
pre-commit run --all-files   # ruff + mypy + checks varios
pytest tests/                # 600+ tests, corren en CPU
```

CI corre `ruff`, `mypy` y `pytest` en cada PR, sobre torch CPU y con un
subconjunto mínimo de dependencias (sin `ray`, `sklearn`, `transformers`): todo
módulo que las use tiene que importarlas dentro de la función que las necesita.
El job de tests falla si la cobertura baja del 40 %, como ratchet y no como
objetivo — buena parte del código necesita una GPU real para ejecutarse.

Convenciones de código y detalles de arquitectura: [AGENTS.md](AGENTS.md).

### Trabajo parado

El barrido de saturación y el análisis de límite teórico —techo analítico por
VRAM y CPU, `detect_knee()` sobre la curva de throughput, `mem_bw_util_pct` del
monitor— se exploraron y quedaron afuera; la tesina los lista como trabajo
futuro. No están en `main`, están en el tag `archive/theoretical-limit`:

```bash
git checkout -b saturation archive/theoretical-limit
```

Tag y no rama a propósito: son ~1000 líneas que andan pero que nadie está
llevando adelante, y una rama parada sugiere lo contrario.

## Problemas frecuentes

**`nvidia-smi` falla después de un update de kernel.** DKMS no recompiló los
módulos NVIDIA para el kernel nuevo; `dkms status` muestra para cuáles están
compilados.

```bash
sudo apt-get install -y linux-headers-$(uname -r)
sudo /usr/sbin/dkms install nvidia-current/550.163.01 -k $(uname -r)
sudo modprobe nvidia
```

**Ray mata workers por memoria.** Los perfiles de RAM quedaron desactualizados,
o la GPU actual nunca se perfiló. Comparar con `fugue simulate`
y re-perfilar con `fugue profile`.

**MPS no arranca o quedó zombie.** Un run anterior dejó el daemon colgado:

```bash
sudo pkill -f nvidia-cuda-mps && sudo rm -rf /tmp/mps_pipe /tmp/mps_log
```

**`torch.compile` falla.** Si el error menciona `ptxas` o Triton, reinstalar
torch con su wheel oficial, que trae su propio `ptxas`. Si menciona `nvcc` o
`cpp_extension`, ahí sí hace falta el CUDA Toolkit completo. Si es un pico de
RAM al compilar, re-perfilar con `--compile` para que `ram_mb_compiled` quede
medido.

## Licencia

MIT — ver [LICENSE](LICENSE).
