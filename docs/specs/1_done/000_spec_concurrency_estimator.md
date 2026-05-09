# **Análisis Exhaustivo de Estrategias de Estimación de Concurrencia y Optimización de Memoria en Entornos HPC con PyTorch y Ray**

## **Introducción y Contexto del Desafío de Concurrencia en GPU**

La orquestación de cargas de trabajo de aprendizaje profundo (Deep Learning) en clústeres de computación de alto rendimiento (HPC) exige una administración algorítmica de los recursos físicos para garantizar una utilización del 100% de la Unidad de Procesamiento Gráfico (GPU). En arquitecturas de investigación y producción donde se busca empaquetar múltiples experimentos concurrentes en un único acelerador —como ocurre sistemáticamente en la optimización de hiperparámetros (HPO), la validación cruzada (CV) o el entrenamiento de ensambles—, la saturación eficiente de los núcleos de procesamiento y del ancho de banda de la memoria se convierte en un problema de optimización combinatoria compleja. Históricamente, la ejecución de múltiples procesos independientes apoyados en el Servicio de Multiprocesamiento (MPS) de NVIDIA ha permitido una compartición de contexto concurrente, mitigando en cierta medida los cuellos de botella del cambio de contexto y mejorando el rendimiento global.1 La evolución natural de estas arquitecturas ha llevado a la adopción de bibliotecas de orquestación distribuida, como Ray Core y Ray Tune, las cuales facilitan la gestión de experimentos de HPO a gran escala mediante la asignación de recursos lógicos a actores distribuidos.3 De manera análoga, las estrategias de unificación de modelos en un único proceso de PyTorch han buscado consolidar el cálculo minimizando el sobrecosto de las comunicaciones interprocesos.
Bajo el paradigma de ejecución tradicional de PyTorch, conocido como modo *Eager*, la estimación de la memoria de video (VRAM) y de la memoria del sistema (RAM) requerida por una combinación específica de modelo y conjunto de datos resulta predecible. Un perfilado estático inicial suele ser suficiente para determinar la huella de memoria base. Esto permite a un planificador o estimador de recursos calcular matemáticamente, a través de una heurística de un proceso base más un multiplicador lineal de procesos de trabajo (workers), cuántos experimentos paralelos pueden coexistir en la misma GPU sin provocar un colapso por falta de memoria (Out-Of-Memory, u OOM). Este enfoque clásico suele arrojar mejoras tangibles en el rendimiento (throughput) y la utilización de la GPU cuando se emplea MPS o las abstracciones básicas de Ray.
Sin embargo, la introducción de estrategias modernas de optimización de grafos computacionales, específicamente la directiva torch.compile (introducida como el estándar de optimización en PyTorch 2.0), altera de forma drástica y no lineal la topología del consumo de recursos.5 El uso de un compilador Just-In-Time (JIT) genera una disparidad crítica entre las proyecciones teóricas de un perfilador estático tradicional y el comportamiento empírico de la memoria en tiempo de ejecución. Esta divergencia culmina en fallos catastróficos en la estimación de concurrencia y excepciones de OOM, incluso cuando se ha intentado realizar un re-perfilado (reprofiling) utilizando el modelo compilado de forma aislada.
El presente documento ofrece un análisis detallado sobre las causas fundamentales subyacentes a esta discrepancia métrica, explorando la intersección entre TorchDynamo, TorchInductor, el modelo de memoria de Ray y el asignador de caché de CUDA. Asimismo, se evalúan las herramientas nativas y los estudios académicos aplicables a este dominio, resolviendo el debate metodológico entre la estimación dinámica (on-the-fly) versus el perfilado estático, para culminar con una propuesta de diseño para un estimador de concurrencia avanzado adaptado a flujos de trabajo en entornos Ray con compilación activa.

## **Dinámicas de Asignación de Memoria y la Intervención del Compilador**

Para comprender el fracaso del estimador de concurrencia al invocar la bandera \--compile, es imperativo diseccionar primero el funcionamiento interno del compilador de PyTorch y su efecto divergente sobre el asignador de memoria, en contraposición al modo *Eager*.

### **El Comportamiento en Modo Eager**

En el modo *Eager*, PyTorch ejecuta las operaciones matemáticas de forma interpretada, línea por línea. La gestión de la memoria se delega a un asignador de caché (Caching Allocator) propio de PyTorch, el cual solicita grandes bloques de memoria virtual al controlador de la GPU mediante la interfaz nativa cudaMalloc y, posteriormente, subdivide y gestiona internamente estos bloques para los tensores de la aplicación.7 Cuando un tensor queda fuera de alcance (out of scope) o es eliminado, la memoria que ocupaba no se devuelve de inmediato a la GPU a través de cudaFree; en cambio, el bloque se marca como disponible en el almacén de PyTorch, permitiendo una reasignación instantánea para operaciones posteriores y minimizando la sobrecarga a nivel del sistema operativo.9
Bajo este esquema, el consumo de memoria sigue una trayectoria predecible basada en tres componentes primarios: el almacenamiento de los parámetros del modelo (pesos), la memoria requerida por los estados del optimizador (que típicamente duplica o triplica el tamaño de los parámetros en optimizadores como AdamW), y la memoria temporal utilizada para almacenar las activaciones necesarias para el cálculo de los gradientes durante el paso hacia atrás (backward pass).10

### **Transformación Topológica mediante torch.compile**

La activación de torch.compile invoca un ecosistema subyacente compuesto por TorchDynamo y TorchInductor. TorchDynamo actúa como un compilador a nivel de Python que intercepta la ejecución para capturar el grafo computacional mediante la evaluación de marcos (evalframe API).6 Posteriormente, AOTAutograd rastrea las operaciones hacia atrás, y TorchInductor (el compilador de backend predeterminado) transforma estas representaciones intermedias en núcleos altamente optimizados de Triton para GPU o C++ para CPU.5
Esta cadena de transformaciones introduce sobrecargas (overheads) masivas en la memoria que no existen en el modo interpretado. El fenómeno más crítico y destructivo para la estimación de concurrencia es el concepto de "fase de calentamiento" o "warmup phase".13 Durante la primera ejecución de un modelo compilado (y a menudo durante las primeras iteraciones sucesivas), el uso de la memoria pico de la GPU experimenta picos abruptos que siempre superan a la huella de memoria del estado estacionario (steady state).13
Estos deltas de memoria transitorios provienen de múltiples fuentes generadas por el compilador:

1. **Búferes de Espacio de Trabajo (Workspace Buffers):** Durante la captura del grafo y la compilación JIT de los núcleos, el compilador requiere alojar matrices temporales masivas y representaciones abstractas de sintaxis en la VRAM para analizar fusiones algebraicas y evaluar estrategias de mosaico (tiling) de memoria estática (SRAM) para los núcleos de Triton.13
2. **Artefactos de Autotuning:** Si el compilador está utilizando algoritmos de autotuning para seleccionar la mejor implementación geométrica, instanciará temporalmente múltiples variantes de la misma operación en la memoria del dispositivo para medir su rendimiento y seleccionar la óptima, inflando artificialmente el requisito de VRAM momentáneo.16
3. **Preservación Expandida de Tensores (AOTAutograd):** El particionamiento de los grafos hacia adelante (forward) y hacia atrás (backward) que realiza AOTAutograd puede derivar en la preservación de estados y variables intermedias diferentes a las que se retendrían en el modo *Eager*, alterando de facto el perfil matemático de la memoria de activaciones.12

Un estimador que se base en la memoria capturada durante una sola pasada teórica a menudo falla porque subestima la voracidad de estas asignaciones dinámicas y temporales en la fase de calentamiento, las cuales colapsan el Caching Allocator si múltiples procesos de Ray intentan calentar sus grafos simultáneamente.13

### **Rupturas de Grafo (Graph Breaks) y Recompilaciones Dinámicas**

Otra variable de incertidumbre introducida por \--compile es la intolerancia a las estructuras dinámicas. Cuando TorchDynamo procesa una pieza de código Python que no puede traducir a operaciones tensoriales puras —como flujos de control dependientes de los datos, llamadas explícitas a .item(), conversiones de tipos no soportados o el uso de bibliotecas científicas externas— se produce una "ruptura de grafo" (graph break).5
En lugar de fallar, el compilador divide la ejecución: compila el segmento anterior, ejecuta la porción problemática de manera secuencial en Python, y comienza a capturar un nuevo grafo posterior.5 Esto fragmenta enormemente la eficiencia, pero lo más grave para la estimación de memoria es que puede originar recompilaciones en tiempo de ejecución. Si durante el experimento de validación cruzada (CV) o HPO el tamaño de las secuencias de entrada, las dimensiones del lote (batch size), o ciertas máscaras causales varían (dynamic shapes), el compilador interpretará que las guardias de especialización han fallado.5 Como resultado, abandonará el grafo en caché e iniciará una recompilación completa del nuevo subgrafo en plena ejecución, repitiendo el pico masivo de memoria del warmup.12 Un modelo de estimación que se calculó sobre la base de un grafo continuo y contiguo (capturado en un perfilado de control) colapsará estrepitosamente frente a la realidad de la fragmentación de grafos durante un bucle de HPO asíncrono.

### **El Impacto Oculto de los Grafos CUDA (CUDA Graphs)**

Uno de los descubrimientos más pertinentes para resolver el fallo de estimación del entorno HPC descrito radica en la interacción entre torch.compile y la infraestructura de Grafos CUDA. La directiva de compilación incluye modos operativos como reduce-overhead y max-autotune que intentan eludir la sobrecarga de despacho del procesador encapsulando series completas de lanzamientos de núcleos (kernel launches) en un único Grafo CUDA ejecutable.16
Aunque beneficioso para la latencia en lotes pequeños, el uso de Grafos CUDA destruye el comportamiento estándar del asignador de memoria. Por mandato arquitectónico de NVIDIA y PyTorch, la captura de un Grafo CUDA requiere que las direcciones de memoria de los tensores de entrada y salida permanezcan absolutamente invariables entre ejecuciones.24 Para satisfacer esta restricción de inmutabilidad física, el asignador de caché de PyTorch genera un **pool de memoria privado y segregado** exclusivamente para las asignaciones que ocurren dentro del alcance del Grafo CUDA.9

| Dinámica de Asignación | Comportamiento en Modo Eager | Comportamiento en Modo Compilado (reduce-overhead) |
| :---- | :---- | :---- |
| **Pool de Memoria** | Unificado global (Global Pool). | Fragmentado: Pool Global \+ Pools Privados por Grafo.26 |
| **Reciclaje Transitorio** | Los tensores intermedios liberados se reciclan inmediatamente para otras operaciones del modelo.9 | Los tensores retenidos en el Grafo no pueden ser compartidos ni reutilizados por operaciones fuera del Grafo o en otros flujos de control.9 |
| **Penalización Multi-Proceso** | Lineal. La memoria escalable se alinea estrechamente con el tamaño del lote dictado. | Geométrica. Cada proceso compila y reclama su propia región de memoria estática que no se desasigna.9 |

Por lo tanto, la estimación lineal falla porque la memoria no es compartida a través de la frontera de los grafos. "Utilizar un pool de memoria separado entre las asignaciones eager y las asignaciones del Grafo CUDA puede incrementar sustancialmente la memoria de su programa si se asigna un volumen significativo a ambas instancias".25 En experimentos complejos, los tensores temporales que en la teoría del perfilado estático eran descartados y no sumaban a la huella máxima de VRAM concurrente, bajo el entorno compilado, permanecen enclavados en pools privados, provocando picos invisibles pero fatales de uso de memoria.

## **Arquitectura de Ray y la Contención Multiproceso**

El segundo pilar de la problemática reside en cómo el orquestador (Ray Core / Ray Tune) interactúa con la GPU cuando convergen múltiples experimentos. A diferencia de una estrategia de unificación en un solo proceso (donde el contexto CUDA es inicializado una única vez y el compilador opera sobre un árbol de operaciones continuo), Ray basa su diseño arquitectónico en Actores (Actors) y Tareas (Tasks) que se instancian como procesos del sistema operativo totalmente independientes.27

### **Duplicación del Contexto CUDA**

En los flujos de multiprocesamiento nativo (torch.multiprocessing), en ciertos esquemas, los descriptores de archivo de memoria compartida permiten una comunicación paralela eficiente. Sin embargo, la asignación fraccional de Ray (e.g., asignar un actor con num\_gpus=0.25 para empaquetar cuatro tareas en un acelerador físico) no impone un límite rígido (hard limit) sobre el controlador subyacente.29 Más importante aún, cada trabajador de Ray que solicita acceso a la GPU a través de PyTorch obliga al tiempo de ejecución a generar un contexto CUDA nuevo.31
La creación del contexto CUDA implica la carga del controlador, los núcleos binarios y las bibliotecas vinculadas, lo que incurre en una penalidad fija en VRAM que varía según la generación de hardware, oscilando entre los 600 MB y 1 GB por proceso aislado.32 El estimador debe comprender que esta "sobrecarga constante de Ray" no es estrictamente de Ray, sino de la semántica de aislamiento de CUDA.

### **Contención Extrema en Memoria RAM durante la Compilación**

Un vector crítico de fallo que frecuentemente se enmascara como un OOM de VRAM es, en realidad, el agotamiento extremo de la RAM del sistema (Host Memory) originado por la compilación distribuida.34 Cuando un nodo HPC orquesta mediante Ray Tune docenas de trabajadores para una validación cruzada y se inicializa la función train\_func, todos los trabajadores alcanzan la instrucción torch.compile de forma cuasi simultánea.
La generación del código Triton y la compilación mediante C++ en el espacio de usuario (backend de Inductor) es una tarea exorbitantemente costosa a nivel computacional y espacial.6 Se han documentado escenarios donde las ramificaciones y subprocesos del compilador exigieron decenas o cientos de gigabytes de RAM puramente para compilar las instrucciones.35 En un entorno multi-worker, esta demanda se multiplica por la cantidad de procesos concurrentes. Como mecanismo de defensa, el monitor de memoria intrínseco de Ray (OOM Monitor), diseñado para prevenir que el "OOM killer" del kernel de Linux desestabilice el clúster, detecta el colapso del "heap" y aniquila (vía SIGKILL) preventivamente a los trabajadores.34 El desarrollador percibe una interrupción que parece emanar del estimador de GPU, pero que tiene sus raíces en la contención de memoria principal durante la ráfaga de compilación JIT.

### **Aislamiento de la Caché de Compilación**

Esta tormenta perfecta de compilación multi-proceso ocurre por una configuración silente. Por defecto, las rutinas de compilación en PyTorch almacenan los artefactos compilados (grafos FX, código autograd, núcleos binarios) de manera asilada en el directorio temporal del sistema por proceso, no implementando un mecanismo universal de compartición para despliegues distribuidos que no sean nativamente agrupados (como DDP).38
En la infraestructura de Ray, esto implica que si cuatro experimentos paralelos ejecutan la misma arquitectura sobre el mismo tipo de datos, el sistema no rehusará las compilaciones. Los cuatro procesos ejecutarán redundante e independientemente el trazado de grafos, invocarán a TorchInductor, ejecutarán el autotuning, y padecerán el pico transitorio de memoria máxima de compilación.39 Esto no solo erosiona el tiempo de ejecución, sino que invalida estadísticamente cualquier proyección lineal de consumo.

## **Evaluación Crítica de Modelos de Estimación y Herramientas Nativas**

Frente a esta volatilidad sistémica y estructural, surge el cuestionamiento de si existen estudios metodológicos o herramientas nativas en el ecosistema actual que permitan analizar con rigor estas anomalías y proponer estimaciones sólidas.

### **Ineficacia de los Modelos Analíticos Teóricos**

La literatura ha propuesto históricamente estimadores analíticos como DNNMem, los cuales descomponen un modelo de Deep Learning mediante un análisis topológico.40 Un analizador estático evalúa el grafo computacional antes de la ejecución y suma algebraicamente la memoria base (parámetros), la memoria de los estados del optimizador, y, crucialmente, proyecta la retención de memoria temporal (activaciones) simulando el paso hacia adelante y el paso hacia atrás según una planificación lineal teórica.40
La validación empírica reciente y las investigaciones académicas enfocadas en el rendimiento demuestran que estos modelos deterministas fallan categóricamente al aplicarse sobre arquitecturas habilitadas con compiladores JIT (como TorchInductor o XLA).41 La justificación es doble:

1. **Fusión de Operadores (Operator Fusion):** Un estimador topológico asumirá que la secuencia "Multiplicación de Matrices $\\rightarrow$ Normalización $\\rightarrow$ ReLU" generará tres activaciones que deben residir en la VRAM global (DRAM) para el cálculo del gradiente. Por el contrario, el backend de torch.compile (mediante Triton) aplicará una fusión horizontal y vertical agresiva, unificando los núcleos matemáticos para que la transformación ocurra completamente en la memoria caché hiperrápida (SRAM) del multiprocesador de flujo (SM) sin materializar nunca los tensores intermedios en la VRAM global.14 Esta optimización invalida el cálculo aditivo de las activaciones pre-calculadas por el estimador analítico.
2. **Ignorancia de las Formas Dinámicas y los Buffers de Compilación:** Como se estableció previamente, los estimadores estáticos no pueden prever el comportamiento del "Cudagraph Trees integration" ni la fragmentación de la caché provocada por la necesidad empírica de reservar sub-pools de memoria.9 Los estudios coinciden en que "los modelos analíticos carecen de generalización y no reflejan de manera precisa los ahorros por optimización de memoria ni los costos transitorios de las compilaciones, lo que limita su viabilidad frente a arquitecturas diversas y configuraciones no convencionales".41

### **Herramientas Nativas: PyTorch Profiler y Mosaic**

Dada la invalidez del análisis estático, el ecosistema provee herramientas nativas introspectivas para un diagnóstico granular posterior (post-mortem). El PyTorch Profiler (torch.profiler) ofrece un rastreo integral de las actividades de CPU y CUDA, y permite exportar cronogramas detallados de la memoria (export\_memory\_timeline).43 Utilizando marcadores contextuales (como profile\_memory=True), el analizador revela las trazas de pila (stack traces) precisas que originan picos de asignación, demostrando de forma transparente dónde ocurren las rupturas de grafo y dónde los tensores compilados asumen direcciones estáticas inamovibles.44
Para investigaciones forenses de alta fidelidad vinculadas a problemas de OOM bajo entrenamiento distribuido de HPC, PyTorch ha implementado recientemente herramientas avanzadas como Mosaic y las utilidades de Memory Snapshot (torch.cuda.memory.\_record\_memory\_history()).46 Estas herramientas permiten volcar (dump) un estado cristalizado de la caché en el momento preciso en que ocurre la saturación.47 El visualizador algorítmico discrimina el uso total en categorías (Activaciones, Gradientes, Estados del Optimizador, Parámetros) pero fundamentalmente, distingue entre "Memoria Asignada" (Allocated) y "Memoria Reservada/Inactiva" (Reserved/Inactive).8

| Característica | PyTorch Memory Snapshot (Mosaic) | Modelos Predictivos (Ej. DNNMem) |
| :---- | :---- | :---- |
| **Naturaleza** | Inspección Empírica en Tiempo de Ejecución. | Extrapolación Matemática Pre-Ejecución. |
| **Resolución de Grafos Compilados** | Captura la huella real de los núcleos Triton generados y los Pools de Cudagraphs. | Falla al asumir retenciones de activaciones que serán fusionadas por el compilador. |
| **Detección de Fragmentación** | Permite visualizar los "huecos" (gaps) de memoria en el Caching Allocator y fallos causados por "OOM fantasmas". | Ignora los mecanismos del Caching Allocator; asume desfragmentación perfecta y liberación secuencial continua. |
| **Adecuación para Ray HPO** | Ideal para perfilar "on-the-fly" en el bucle inicial y ajustar cuotas. | Inoperante ante los sobrecostos de contexto CUDA y concurrencia de compilación. |

## **Análisis Comparativo: Perfilado Estático Aislado vs. Estimación "On-the-Fly"**

Una de las preguntas fundamentales formuladas es si resulta preferible calcular la estimación "sobre la marcha" (on-the-fly) y almacenar este valor o sostener un enfoque de perfilado aislado. La respuesta, soportada por la fisiología misma del compilador de PyTorch, es inequívocamente a favor de la metodología **on-the-fly adaptativa**.

### **La Falacia del Perfilado Aislado (Offline Profiling)**

El perfilado offline o específico —como el descrito en el planteamiento, donde se ejecutó un pase con el par modelo+dataset compilado— fracasa porque abstrae las externalidades del sistema. Al compilar un modelo aislado, el compilador traza las operaciones en un ecosistema determinista y prístino. Construye su grafo sin intromisiones, alcanza el estado estacionario rápidamente, y la memoria observada es óptima.
Sin embargo, al instanciar este mismo modelo dentro de la arquitectura de Ray Tune o Ray Train bajo HPO, las condiciones de contorno mutan drásticamente:

* El contexto asíncrono y las lógicas intrincadas de las métricas (callbacks, telemetría) insertadas por Ray pueden precipitar evaluaciones condicionales temporales (if tensor.item() \> X: o verificaciones del progreso del proceso) que no existían en el perfilado aislado.20 Estas condicionales provocan "graph breaks" que fuerzan transiciones de GPU a CPU, desencadenando la creación de nuevos tensores intermedios.5
* Si los hiperparámetros explorados involucran longitudes dinámicas de decodificación o padding variable no previsto en el perfilado estático, las dimensiones de los tensores de entrada se alteran.13 El sistema de caché de código de TorchDynamo (que tiene un límite empírico por defecto de 8 especializaciones) entrará en un ciclo de "fuego rápido" (thrashing) de recompilaciones completas, inflando irremediablemente la VRAM real frente a la expectativa estática calculada.12

### **La Superioridad de la Estimación "On-the-Fly"**

Ejecutar un estimador empírico *on-the-fly* (en las iteraciones germinales del propio trabajador orquestado por Ray) elude inherentemente las limitaciones teóricas. La justificación de este enfoque se cimenta en los siguientes ejes operativos:

1. **Captura del Comportamiento Real de la Red:** Dado que torch.compile de cualquier manera debe pagar la penalización computacional de la primera fase de "warmup" (que a menudo involucra pasadas ficticias integradas para medir rutinas como CuBlas y Triton) 14, utilizar estas iteraciones exactas para registrar la marca más alta del uso de memoria (Peak Memory Usage) nos garantiza obtener la cota superior del modelo operando bajo el marco de Ray.
2. **Internalización de Costos Arquitectónicos:** El cálculo *on-the-fly* integra orgánicamente los 600 MB a 1 GB del costo del contexto de CUDA subyacente asignado por el proceso actor de Ray, así como el bloque reservado estáticamente para los CUDA Graphs, si estuvieran activos.26
3. **Almacenamiento Reutilizable Transversal:** En lugar de ejecutar el perfilado perpetuamente, la estrategia moderna consiste en ejecutar este calibrado "on-the-fly" exclusivamente en la primera prueba (trial) del HPO. Una vez estabilizado y perfilado el consumo pico mediante torch.cuda.max\_memory\_allocated() en las primeras etapas, se puede inyectar este valor empírico validado de vuelta a un objeto persistente de configuración. Este metadato actuará como un oráculo de recursos, permitiendo que el objeto Tuner o ScalingConfig de Ray ajuste dinámicamente las fracciones de GPU asignadas a las réplicas subsiguientes.29

## **Ingeniería de una Estrategia Resolutiva para el Estimador de Concurrencia**

Para superar las deficiencias experimentales y potenciar la concurrencia a la utilización límite de la GPU (100%) bajo compilación extrema, el diseño del estimador debe reconstruirse. La transición involucra reformular el cálculo analítico y adoptar intervenciones pragmáticas de bajo nivel sobre la pila de ejecución.

### **Formulación Matemática Empírico-Adaptativa**

El modelo ingenuo de base teórica (donde la demanda se estima linealmente por un multiplicador de trabajadores) debe sustituirse por una función de costo que interiorice las externalidades del JIT.
El requerimiento de VRAM por prueba individual (Trial) puede formularse probabilísticamente como:

$$VRAM\_{Trial} \= C\_{CUDA} \+ \\max(VRAM\_{Warmup\\\_Pico}, VRAM\_{Estacionario}) \+ \\Sigma\_{Frag\\\_Cache}$$
Donde:

* $C\_{CUDA}$ es la inicialización del contexto del proceso instanciado por Ray (típicamente constante en una misma arquitectura de GPU).32
* $VRAM\_{Warmup\\\_Pico}$ engloba los "workspace buffers", la instanciación de núcleos Triton y el consumo de las representaciones temporales de autograd durante la primera pasada compilada.13
* $VRAM\_{Estacionario}$ refleja los pesos, estados del optimizador (ej. los momentos hiperparamétricos de Adam) y las activaciones elididas una vez que el árbol compilado es reutilizado fluidamente.9
* $\\Sigma\_{Frag\\\_Cache}$ es el coeficiente de fragmentación introducido por el Caching Allocator cuando se imponen límites de Grafos CUDA u orquestación agresiva.7

Bajo esta modelización empírica, las siguientes recomendaciones operativas componen la solución integral.

### **1\. Intervención en el Nivel del Asignador de Memoria (PYTORCH\_CUDA\_ALLOC\_CONF)**

Gran parte de la "falla en la estimación" subyacente deriva de excepciones de falta de memoria provocadas por la alta fragmentación en lugar de una ocupación total real. Si los requerimientos de compilación han inflado el $\\Sigma\_{Frag\\\_Cache}$, la memoria libre permanece fragmentada e indisponible para la instanciación de nuevos tensores contiguos masivos. La corrección más inmediata e imperativa radica en la alteración de la variable ambiental PYTORCH\_CUDA\_ALLOC\_CONF.7
Se debe configurar globalmente antes de la inicialización de los trabajadores Ray:

Bash

export PYTORCH\_CUDA\_ALLOC\_CONF="expandable\_segments:True,max\_split\_size\_mb:128"

* expandable\_segments:True permite al asignador de caché de PyTorch interactuar de manera experimental y dinámica con las llamadas a la memoria virtual subyacente del controlador CUDA (cuMemMap, cuMemCreate). Esto reconfigura de forma subyacente el comportamiento de la memoria caché permitiendo agrupar bloques más inteligentemente y mitigar fragmentaciones críticas entre pools cruzados.7
* max\_split\_size\_mb:128 restringe activamente la fisión excesiva de grandes bloques continuos, impidiendo la fragmentación crónica producida por las secuencias de longitudes variables o picos de warmup en HPO.7

### **2\. Establecimiento de Caché de Compilación Global y Distribuida**

La anomalía que paraliza las iteraciones de Ray con torch.compile a nivel de memoria de CPU (RAM) y VRAM, debido a la instanciación repetitiva de AOTAutograd, puede eliminarse induciendo una caché compartida multi-proceso. Dado que los diferentes actores en un clúster Ray no comunican por defecto su progreso de compilación cruzado, cada uno repite el proceso asumiendo un estado en blanco (cold start).38 Al exportar y fijar la configuración del compilador hacia un directorio persistente y homogéneo, el sistema Inductor identificará si un grafo computacional análogo ya ha sido compilado por otro trabajador paralelo, y, de ser así, deserializará directamente los artefactos elidiendo completamente la fase de warmup $VRAM\_{Warmup\\\_Pico}$.38
En la definición de los procesos Ray:

Bash

export TORCHINDUCTOR\_FX\_GRAPH\_CACHE=1
export TORCHINDUCTOR\_CACHE\_DIR=/ruta/compartida/global
\# Alternativamente, para arquitecturas densas en red, desplegar una instancia REDIS compartida:
export TORCHINDUCTOR\_FX\_GRAPH\_REMOTE\_CACHE=1

En situaciones críticas donde los cuellos de botella del disco exacerban la contención o el compartimiento falla provocando corrupción cruzada, un recurso alternativo extremo sugerido en infraestructuras análogas de inferencia es deshabilitar transitoriamente la caché mediante estrategias de evasión de conflictos (VLLM\_DISABLE\_COMPILE\_CACHE=1), aunque un repositorio sincronizado sigue siendo el estándar primario de alto rendimiento.50

### **3\. Restricción Consciente y Dinámica de la Sobrecarga (CUDA Graphs)**

Al compilar los experimentos bajo la bandera mode="reduce-overhead", el programador asume los riesgos implícitos de la tecnología de Grafos CUDA, particularmente el almacenamiento estático de los pools de memoria de ejecución, lo cual bloquea irrevocablemente cualquier elasticidad entre variables y operaciones y precipita OOMs en hardware de recursos ajustados.26
Es imperioso auditar la arquitectura empleando TORCH\_LOGS="graph\_breaks,perf\_hints" durante la fase inicial.5 Si las trazas indican que la codificación insertada presenta flujos de control dependientes o se producen bifurcaciones estructurales, la técnica fragmenta el flujo y crea de manera recurrente pequeños Grafos CUDA, proliferando los pools estáticos de manera parasitaria.20 Frente a tal panorama, la recomendación técnica ineludible es regresar explícitamente a la configuración estándar de compilación (mode="default"). El modo por defecto de torch.compile logra la abrumadora mayoría de los ahorros de tiempo por optimización al fusionar lógicamente las operaciones matemáticas y anular el despachador de Python, preservando el uso dinámico del asignador estándar de la VRAM, lo cual resulta drásticamente más amigable y predictivo en una topología concurrente multiplexada.16

### **4\. Orquestación de Limites de Hardware Fraccionales Sensibles**

Las proyecciones optimizadas para HPO o ensamblajes con Ray requieren transitar del cálculo manual del modelo a un régimen de restricciones orgánicas configuradas nativamente en la biblioteca de experimentación. En lugar de sobrecargar la red, la orquestación fraccional de GPU asume una colocación estricta y segura. Una vez resuelto el cálculo de $VRAM\_{Trial}$ a través de los perfiles on-the-fly estabilizados (y sumando un colchón lógico del 5-10% para la sobrecarga sistémica latente del marco analítico), el estimador debe comunicar esta restricción matemática a Ray a través de su interfaz de configuración de ajuste.29
Si la evaluación on-the-fly constata que el modelo consume (en pico estabilizado tras purgar la inicialización y el warmup) un $35\\%$ de la memoria real de una GPU de 24 GB, la asignación de Ray no debe recaer en aproximaciones "naive", sino en una reserva de colocación estricta (Placement Group Fractional):

Python

from ray.train import ScalingConfig
\# Asegurando que nunca superaremos el límite físico a causa de ráfagas transitorias:
limite\_fraccional \= (VRAM\_Trial\_Pico\_MB / VRAM\_Total\_GPU\_MB) \+ 0.05
scaling\_config \= ScalingConfig(
    num\_workers=4,
    use\_gpu=True,
    resources\_per\_worker={"GPU": limite\_fraccional}
)

La abstracción implícita es que al forzar un requerimiento de colocación de recursos fraccional calibrado, Ray y su planificador interno evitarán algorítmicamente programar iteraciones simultáneas más allá de las capacidades físicas que conducen al infame asesino de procesos OOM Linux.34 Si un pico exige un umbral del 40%, Ray automáticamente restringirá la concurrencia a un máximo de $2$ procesos simultáneos, protegiendo invariablemente al clúster de HPC de violaciones por desbordamiento.52

## **Síntesis y Conclusiones Prácticas**

La búsqueda inflexible de la saturación (100%) en las unidades de procesamiento gráfico para arquitecturas HPC empleando marcos paralelizados de alto nivel como Ray y compiladores nativos dinámicos como torch.compile, requiere abandonar paradigmas de cuantificación estáticos puramente analíticos. La evidencia concluyente demuestra que la discordancia experimental y el posterior fracaso de los perfilados precalculados se fundamentan en una incomprensión de las externalidades subyacentes.
Los incrementos de consumo en el modo compilado no se basan en ineficiencias topológicas persistentes ni en fugas endémicas (memory leaks). Son el resultado algorítmico directo de la inicialización de contextos lógicos CUDA replicados por actores independientes, la expansión transitoria pero masiva de memoria caché y búferes requeridos durante el rastreo del grafo JIT en la fase de "warmup", la proliferación parasitaria de pools privados exigida por arquitecturas avanzadas como los Grafos CUDA, y la agónica fragmentación inducida en el "Caching Allocator" tras fallas repetitivas en las guardias de especialización dinámica.
El consenso metodológico y empírico favorece irrefutablemente la **estimación on-the-fly** por sobre el escaneo estático fuera del clúster (offline profiling). Solo al permitir que la arquitectura de Ray inicialice el flujo y absorba el comportamiento del entorno interactivo bajo las variables del HPO real, se puede cristalizar una métrica válida de pico máximo que incluya todos los gastos generales (overheads) ocultos del sistema.
Las recomendaciones accionales se condensan en tres vectores rectores para robustecer el estimador y optimizar la convergencia:

1. Activar pragmáticamente las mitigaciones de fragmentación de PyTorch a nivel global empleando PYTORCH\_CUDA\_ALLOC\_CONF="expandable\_segments:True".
2. Eliminar la competencia asíncrona de C++ y los colapsos de RAM y VRAM forzando la integración de una **caché compartida del compilador** (Inductor y FX Graph Cache) persistente entre todos los trabajadores paralelos de Ray.
3. Imponer una política disciplinada frente a la compilación asíncrona: auditar implacablemente las "rupturas de grafo", utilizar el nivel fundamental de compilación (mode="default") para evitar las penalizaciones inelásticas de pools estáticos en memoria, y delegar la restricción final a una fracción de recursos algorítmicos controlada bajo la supervisión matemática precisa del marco de gestión nativa de Ray. Con estas adaptaciones analíticas y estructurales, las simulaciones proyectivas garantizarán operaciones tolerantes y expansivas, aprovechando el hardware acelerado hacia su máxima expresión sin el temible fantasma de los desbordamientos sistémicos.

#### **Obras citadas**

1. Collocation and Memory Estimation for Efficient GPU Resource Management in Deep Learning Training, fecha de acceso: abril 6, 2026, [https://pure.itu.dk/ws/portalfiles/portal/112699894/PhD\_Thesis\_Ehsan.pdf](https://pure.itu.dk/ws/portalfiles/portal/112699894/PhD_Thesis_Ehsan.pdf)
2. Multiprocessing vs. Nvidia MPS for parallel training on a single GPU \- PyTorch Forums, fecha de acceso: abril 6, 2026, [https://discuss.pytorch.org/t/multiprocessing-vs-nvidia-mps-for-parallel-training-on-a-single-gpu/99877](https://discuss.pytorch.org/t/multiprocessing-vs-nvidia-mps-for-parallel-training-on-a-single-gpu/99877)
3. Distributed training at scale with PyTorch and Ray Train, fecha de acceso: abril 6, 2026, [https://docs.pytorch.org/tutorials/beginner/distributed\_training\_with\_ray\_tutorial.html](https://docs.pytorch.org/tutorials/beginner/distributed_training_with_ray_tutorial.html)
4. Ray Tune: Hyperparameter Tuning — Ray 2.54.1 \- Ray Docs, fecha de acceso: abril 6, 2026, [https://docs.ray.io/en/latest/tune/index.html](https://docs.ray.io/en/latest/tune/index.html)
5. Introduction to torch.compile — PyTorch Tutorials 2.11.0+cu130 documentation, fecha de acceso: abril 6, 2026, [https://docs.pytorch.org/tutorials/intermediate/torch\_compile\_tutorial.html](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html)
6. PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation, fecha de acceso: abril 6, 2026, [https://docs.pytorch.org/assets/pytorch2-2.pdf](https://docs.pytorch.org/assets/pytorch2-2.pdf)
7. Pytorch cuda alloc conf setting \- CodeGive, fecha de acceso: abril 6, 2026, [https://codegive.com/blog/pytorch\_cuda\_alloc\_conf\_setting.php](https://codegive.com/blog/pytorch_cuda_alloc_conf_setting.php)
8. CUDA semantics \- PyTorch documentation, fecha de acceso: abril 6, 2026, [https://docs.pytorch.org/docs/stable/notes/cuda.html](https://docs.pytorch.org/docs/stable/notes/cuda.html)
9. Memory Issues — CUDA Graph Best Practice for PyTorch \- NVIDIA Documentation, fecha de acceso: abril 6, 2026, [https://docs.nvidia.com/dl-cuda-graph/troubleshooting/memory-issues.html](https://docs.nvidia.com/dl-cuda-graph/troubleshooting/memory-issues.html)
10. \[D\] How to calculate the memory needed to train your model on GPU \- Reddit, fecha de acceso: abril 6, 2026, [https://www.reddit.com/r/MachineLearning/comments/1m8ll1d/d\_how\_to\_calculate\_the\_memory\_needed\_to\_train/](https://www.reddit.com/r/MachineLearning/comments/1m8ll1d/d_how_to_calculate_the_memory_needed_to_train/)
11. How To Calculate GPU VRAM Requirements for an Large-Language Model, fecha de acceso: abril 6, 2026, [https://apxml.com/posts/how-to-calculate-vram-requirements-for-an-llm](https://apxml.com/posts/how-to-calculate-vram-requirements-for-an-llm)
12. Frequently Asked Questions — PyTorch 2.11 documentation, fecha de acceso: abril 6, 2026, [https://docs.pytorch.org/docs/stable/user\_guide/torch\_compiler/torch.compiler\_faq.html](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_faq.html)
13. Higher Peak Memory on First Run with torch.compile and Inductor Backend, fecha de acceso: abril 6, 2026, [https://discuss.pytorch.org/t/higher-peak-memory-on-first-run-with-torch-compile-and-inductor-backend/219291](https://discuss.pytorch.org/t/higher-peak-memory-on-first-run-with-torch-compile-and-inductor-backend/219291)
14. How torch.compile() Actually Works: From Python Bytecode to Fused Triton Kernels | by Jimin Lee | Feb, 2026 | Medium, fecha de acceso: abril 6, 2026, [https://medium.com/@jiminlee-ai/how-torch-compile-actually-works-from-python-bytecode-to-fused-triton-kernels-1c78721c3331](https://medium.com/@jiminlee-ai/how-torch-compile-actually-works-from-python-bytecode-to-fused-triton-kernels-1c78721c3331)
15. Maximizing AI/ML Model Performance with PyTorch Compilation | by Chaim Rand \- Medium, fecha de acceso: abril 6, 2026, [https://chaimrand.medium.com/maximizing-ai-ml-model-performance-with-pytorch-compilation-7cdf840202e6](https://chaimrand.medium.com/maximizing-ai-ml-model-performance-with-pytorch-compilation-7cdf840202e6)
16. torch.compile — PyTorch 2.11 documentation, fecha de acceso: abril 6, 2026, [https://docs.pytorch.org/docs/stable/generated/torch.compile.html](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)
17. Performance Tuning Guide — PyTorch Tutorials 2.11.0+cu130 documentation, fecha de acceso: abril 6, 2026, [https://docs.pytorch.org/tutorials/recipes/recipes/tuning\_guide.html](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
18. TorchInductor: a PyTorch-native Compiler with Define-by-Run IR and Symbolic Shapes, fecha de acceso: abril 6, 2026, [https://dev-discuss.pytorch.org/t/torchinductor-a-pytorch-native-compiler-with-define-by-run-ir-and-symbolic-shapes/747](https://dev-discuss.pytorch.org/t/torchinductor-a-pytorch-native-compiler-with-define-by-run-ir-and-symbolic-shapes/747)
19. GPU memory spikes with FSDP and torch.compile \- PyTorch Forums, fecha de acceso: abril 6, 2026, [https://discuss.pytorch.org/t/gpu-memory-spikes-with-fsdp-and-torch-compile/179088](https://discuss.pytorch.org/t/gpu-memory-spikes-with-fsdp-and-torch-compile/179088)
20. Performance Issues — CUDA Graph Best Practice for PyTorch, fecha de acceso: abril 6, 2026, [https://docs.nvidia.com/dl-cuda-graph/troubleshooting/performance-issues.html](https://docs.nvidia.com/dl-cuda-graph/troubleshooting/performance-issues.html)
21. Does warming up the torch.compile necessarily trigger all cases? \- PyTorch Forums, fecha de acceso: abril 6, 2026, [https://discuss.pytorch.org/t/does-warming-up-the-torch-compile-necessarily-trigger-all-cases/215146](https://discuss.pytorch.org/t/does-warming-up-the-torch-compile-necessarily-trigger-all-cases/215146)
22. PyTorch CUDA Graph Integration \- NVIDIA Documentation, fecha de acceso: abril 6, 2026, [https://docs.nvidia.com/dl-cuda-graph/torch-cuda-graph/torch-integration.html](https://docs.nvidia.com/dl-cuda-graph/torch-cuda-graph/torch-integration.html)
23. Everything You Need to Know About PyTorch Compile | by LambdaFlux | Medium, fecha de acceso: abril 6, 2026, [https://medium.com/@lambdafluxofficial/everything-you-need-to-know-about-pytorch-compile-3d7fd94ce701](https://medium.com/@lambdafluxofficial/everything-you-need-to-know-about-pytorch-compile-3d7fd94ce701)
24. How CUDA Graph Works in torch.compile \- GPU Notes, fecha de acceso: abril 6, 2026, [https://fkong.tech/posts/2025-12-23-cuda-graph-in-torch-compile/](https://fkong.tech/posts/2025-12-23-cuda-graph-in-torch-compile/)
25. CUDAGraphs in Pytorch 2.0 \- compiler, fecha de acceso: abril 6, 2026, [https://dev-discuss.pytorch.org/t/cudagraphs-in-pytorch-2-0/1428](https://dev-discuss.pytorch.org/t/cudagraphs-in-pytorch-2-0/1428)
26. CUDAGraph Trees — PyTorch 2.11 documentation, fecha de acceso: abril 6, 2026, [https://docs.pytorch.org/docs/stable/user\_guide/torch\_compiler/torch.compiler\_cudagraph\_trees.html](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_cudagraph_trees.html)
27. Serialization — Ray 2.54.1 \- Ray Docs \- Ray.io, fecha de acceso: abril 6, 2026, [https://docs.ray.io/en/latest/ray-core/objects/serialization.html](https://docs.ray.io/en/latest/ray-core/objects/serialization.html)
28. Key Concepts of Ray Tune — Ray 2.54.1 \- Ray Docs, fecha de acceso: abril 6, 2026, [https://docs.ray.io/en/latest/tune/key-concepts.html](https://docs.ray.io/en/latest/tune/key-concepts.html)
29. Resources — Ray 2.54.1 \- Ray Docs, fecha de acceso: abril 6, 2026, [https://docs.ray.io/en/latest/ray-core/scheduling/resources.html](https://docs.ray.io/en/latest/ray-core/scheduling/resources.html)
30. Ray Tune FAQ — Ray 2.54.1, fecha de acceso: abril 6, 2026, [https://docs.ray.io/en/latest/tune/faq.html](https://docs.ray.io/en/latest/tune/faq.html)
31. How to calculate the GPU memory that a model uses? \- PyTorch Forums, fecha de acceso: abril 6, 2026, [https://discuss.pytorch.org/t/how-to-calculate-the-gpu-memory-that-a-model-uses/157486](https://discuss.pytorch.org/t/how-to-calculate-the-gpu-memory-that-a-model-uses/157486)
32. How to reduce GPU memory consumption overhead of actor workers \- Ray Core, fecha de acceso: abril 6, 2026, [https://discuss.ray.io/t/how-to-reduce-gpu-memory-consumption-overhead-of-actor-workers/2303](https://discuss.ray.io/t/how-to-reduce-gpu-memory-consumption-overhead-of-actor-workers/2303)
33. GPU memory estimation given a network \- PyTorch Forums, fecha de acceso: abril 6, 2026, [https://discuss.pytorch.org/t/gpu-memory-estimation-given-a-network/1713](https://discuss.pytorch.org/t/gpu-memory-estimation-given-a-network/1713)
34. Out-Of-Memory Prevention — Ray 2.54.1, fecha de acceso: abril 6, 2026, [https://docs.ray.io/en/latest/ray-core/scheduling/ray-oom-prevention.html](https://docs.ray.io/en/latest/ray-core/scheduling/ray-oom-prevention.html)
35. Too many compile workers and huge RAM consumption \- PyTorch Forums, fecha de acceso: abril 6, 2026, [https://discuss.pytorch.org/t/too-many-compile-workers-and-huge-ram-consumption/216645](https://discuss.pytorch.org/t/too-many-compile-workers-and-huge-ram-consumption/216645)
36. Should compiling from source take a terabyte of memory? : r/pytorch \- Reddit, fecha de acceso: abril 6, 2026, [https://www.reddit.com/r/pytorch/comments/1l3uwk2/should\_compiling\_from\_source\_take\_a\_terabyte\_of/](https://www.reddit.com/r/pytorch/comments/1l3uwk2/should_compiling_from_source_take_a_terabyte_of/)
37. Slashing torch.compile Warmup & LoRA Swapping Times with Pruna \- Hugging Face, fecha de acceso: abril 6, 2026, [https://huggingface.co/blog/PrunaAI/torch-compile-zero-warmup](https://huggingface.co/blog/PrunaAI/torch-compile-zero-warmup)
38. Compile Time Caching Configuration — PyTorch Tutorials 2.11.0+cu130 documentation, fecha de acceso: abril 6, 2026, [https://docs.pytorch.org/tutorials/recipes/torch\_compile\_caching\_configuration\_tutorial.html](https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_configuration_tutorial.html)
39. Torch compile cache sharing across different GPUs \- PyTorch Forums, fecha de acceso: abril 6, 2026, [https://discuss.pytorch.org/t/torch-compile-cache-sharing-across-different-gpus/223964](https://discuss.pytorch.org/t/torch-compile-cache-sharing-across-different-gpus/223964)
40. Estimating GPU Memory Consumption of Deep Learning Models \- Microsoft, fecha de acceso: abril 6, 2026, [https://www.microsoft.com/en-us/research/wp-content/uploads/2020/09/dnnmem.pdf](https://www.microsoft.com/en-us/research/wp-content/uploads/2020/09/dnnmem.pdf)
41. GPU Memory and Utilization Estimation for Training-Aware Resource Management: Opportunities and Limitations \- arXiv, fecha de acceso: abril 6, 2026, [https://arxiv.org/html/2602.17817v2](https://arxiv.org/html/2602.17817v2)
42. PyTorch torch.compile: Kernel Optimization Deep Dive | Abhik Sarkar, fecha de acceso: abril 6, 2026, [https://www.abhik.ai/articles/compiling-pytorch-kernel](https://www.abhik.ai/articles/compiling-pytorch-kernel)
43. torch.profiler — PyTorch 2.11 documentation, fecha de acceso: abril 6, 2026, [https://docs.pytorch.org/docs/stable/profiler.html](https://docs.pytorch.org/docs/stable/profiler.html)
44. Profiling your PyTorch Module — PyTorch Tutorials 2.11.0+cu130 documentation, fecha de acceso: abril 6, 2026, [https://docs.pytorch.org/tutorials/beginner/profiler.html](https://docs.pytorch.org/tutorials/beginner/profiler.html)
45. Mastering Memory Profiling in PyTorch | by Hey Amit | Biased-Algorithms \- Medium, fecha de acceso: abril 6, 2026, [https://medium.com/biased-algorithms/mastering-memory-profiling-in-pytorch-40007ced2e46](https://medium.com/biased-algorithms/mastering-memory-profiling-in-pytorch-40007ced2e46)
46. Mosaic: Memory Profiling for PyTorch — PyTorch Tutorials 2.11.0+cu130 documentation, fecha de acceso: abril 6, 2026, [https://docs.pytorch.org/tutorials/beginner/mosaic\_memory\_profiling\_tutorial.html](https://docs.pytorch.org/tutorials/beginner/mosaic_memory_profiling_tutorial.html)
47. Understanding CUDA Memory Usage \- PyTorch documentation, fecha de acceso: abril 6, 2026, [https://docs.pytorch.org/docs/stable/torch\_cuda\_memory.html](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)
48. How to use \`torch.compile\` with CUDA graphs when using gradient activation checkpointing, fecha de acceso: abril 6, 2026, [https://discuss.pytorch.org/t/how-to-use-torch-compile-with-cuda-graphs-when-using-gradient-activation-checkpointing/179466](https://discuss.pytorch.org/t/how-to-use-torch-compile-with-cuda-graphs-when-using-gradient-activation-checkpointing/179466)
49. torch.cuda.memory.memory\_stats — PyTorch 2.11 documentation, fecha de acceso: abril 6, 2026, [https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.memory\_stats.html](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.memory_stats.html)
50. Fractional GPU serving — Ray 2.54.1, fecha de acceso: abril 6, 2026, [https://docs.ray.io/en/latest/serve/llm/user-guides/fractional-gpu.html](https://docs.ray.io/en/latest/serve/llm/user-guides/fractional-gpu.html)
51. torch.compile integration \- vLLM, fecha de acceso: abril 6, 2026, [https://docs.vllm.ai/en/latest/design/torch\_compile/](https://docs.vllm.ai/en/latest/design/torch_compile/)
52. Pattern: Using resources to limit the number of concurrently running tasks \- Ray Docs, fecha de acceso: abril 6, 2026, [https://docs.ray.io/en/latest/ray-core/patterns/limit-running-tasks.html](https://docs.ray.io/en/latest/ray-core/patterns/limit-running-tasks.html)
53. A Guide To Parallelism and Resources for Ray Tune \- Ray Docs, fecha de acceso: abril 6, 2026, [https://docs.ray.io/en/latest/tune/tutorials/tune-resources.html](https://docs.ray.io/en/latest/tune/tutorials/tune-resources.html)
