# Spec — `chorus`: el Modelo Unificado como paquete instalable

> **Estado:** borrador de diseño. **Fuera del alcance de la tesina.** Este documento
> recoge decisiones discutidas durante la revisión del documento (agosto 2026) para no
> re-derivarlas cuando se encare la implementación.

> **Sobre el nombre:** `chorus` viene de una conversación anterior que no quedó
> registrada en el repo ni en la auto-memoria — no pude recuperarla, así que figura como
> candidato según el recuerdo del autor, no como decisión cerrada. Si hubo otros
> candidatos o razones, se perdieron. La metáfora funciona: varias voces distintas
> cantando a la vez, coordinadas, en un mismo espacio.

## Contexto y motivación

El Modelo Unificado desarrollado en la tesina es una implementación funcional del
enfoque de UnifiedNN (Taki et al.), cuyos autores **no publicaron código**. Hoy vive en
`core/unifiednn.py` acoplado al banco de experimentos: se lo invoca a través de
`registry/experiments.json` y del `ExperimentRunner`, no como biblioteca.

Extraerlo tiene dos justificaciones independientes:

1. **Reproducibilidad.** La tesina le reprocha al trabajo original la ausencia de código.
   Publicar el nuestro cierra ese círculo.
2. **Rinde.** La ablación mide ganancias reales, y en los dos regímenes por razones
   distintas (ver *Los dos rendimientos*).

## Inversión de la jerarquía respecto del banco actual

Hoy el usuario declara un experimento en JSON y el `WorkloadStrategy` lo expande a
`JobSpec`s. En la biblioteca, la primitiva debe ser **apilar modelos arbitrarios**, y las
cargas conocidas (CV, ensamble, HPO) envoltorios finos encima.

```python
t = chorus.Trainer()
t.add(model_a, dataset_a, epochs=10, batch_size=64)
t.add(model_b, dataset_b, epochs=5,  batch_size=16, optimizer="adam")
t.add(model_c, dataset_c, epochs=10, batch_size=64)
report = t.run()
```

Azúcar encima de esa primitiva:

```python
chorus.cross_validate(model_fn, dataset, k=5, epochs=E)
chorus.ensemble(model_fn, dataset, n=10, seeds=[...])
chorus.hpo(model_fn, dataset, grid)
```

**Los métodos de azúcar reciben una fábrica (`model_fn`), no una instancia**, porque
`vmap` necesita K conjuntos de parámetros de estructura idéntica y la biblioteca tiene
que instanciarlos ella. `add()` sí recibe instancias.

Esta forma general es un superconjunto de lo que propone UnifiedNN —modelos arbitrarios
enviados por usuarios— más el camino rápido homogéneo que aporta esta tesina.

## Bucketing: la decisión de diseño central

El banco actual agrupa por la clave `(dataset, model, batch_size, task, amp, optimizer)`
(`core/unifiednn.py`, docstring del módulo), donde `model` es un **nombre del registro**.
En una biblioteca que acepta modelos definidos por el usuario ese nombre no existe: la
clave hay que derivarla del objeto.

**La respuesta obvia no alcanza y falla en silencio.** Agrupar por firma de formas de
parámetros (el `state_dict` ordenado) es insuficiente: `vmap` + `functional_call` aplica
*una* función forward a K conjuntos de parámetros apilados. Dos modelos con formas
idénticas pero forward distinto —mismo stack convolucional con otra activación, u otro
cableado residual— se entrenarían ambos con la lógica del primero. No lanza excepción:
devuelve pesos entrenados incorrectos.

Clave mínima propuesta:

```
(type(model), firma_de_formas, batch_size, task/loss, tipo_de_optimizador, amp)
```

Misma clase **y** mismas formas. Distinta clase → buckets distintos aunque las formas
coincidan.

**Hueco residual y salvaguarda.** La misma clase puede tener forwards distintos por
atributos que no son parámetros (`use_residual=False`, otro `p` de dropout): no aparecen
ni en la clase ni en las formas. Antes de comprometerse con la ruta vectorizada, correr
**un batch** con K forwards eager y compararlo contra el forward de `vmap`; si no
coinciden dentro de tolerancia, el bucket cae a eager. Convierte un riesgo de resultado
silenciosamente incorrecto en un costo de arranque de una iteración.

## Los dos rendimientos

La biblioteca rinde por mecanismos distintos según lo que se le apile, y conviene
documentarlo así porque determina qué esperar:

| Régimen | Mecanismo | Medido en la tesina |
|---|---|---|
| **Heterogéneo** (buckets unitarios) | un stream CUDA por bucket | **1.47×** y **−33 % de energía** en E17 |
| **Homogéneo** (buckets de tamaño K) | `vmap` + `torch.compile` | **1.58×** (vmap) en E06, **2.25×** (compile) en E15; fused loss sin efecto medible |

Consecuencia importante para el pitch: **apilar modelos completamente distintos ya vale
la pena por sí solo**, sin que ningún bucket se vectorice. Y las cargas mixtas —p. ej.
3 ResNet18 con semillas distintas más un Transformer— activan los dos caminos a la vez:
un bucket de 3 vectorizado más uno de 1 en su propio stream. Es la configuración
`vf:1,s:1` de `figs/gen_ablation.py`.

Matiz medido que conviene no olvidar: los streams rinden en E17 (utilización temporal
88 %, ocupación espacial baja por batches de 10–16) y **no** en E16 (utilización temporal
30 %, cuello de botella en la carga de datos). Solapar kernels no arregla un cuello de
botella fuera de la GPU.

## Transparencia en vez de degradación silenciosa

La API no necesita preguntarle al usuario qué tipo de carga tiene, pero **sí tiene que
reportar qué encontró**:

```
4 modelos → 2 buckets
  bucket A: 3 modelos, vectorizado (vmap, K=3)
  bucket B: 1 modelo, stream propio
```

Sin eso, un usuario que hace HPO variando el ancho de capa obtiene buckets unitarios y
una corrida silenciosamente lenta, sin ninguna señal de por qué. Regla a documentar: los
hiperparámetros que **preservan la forma** de los parámetros (learning rate, weight
decay, semilla, fold) mantienen un solo bucket; los que cambian la topología (ancho,
profundidad) producen buckets unitarios.

Eso también fija el alcance honesto del paquete: es un acelerador de CV, ensambles y HPO
sobre hiperparámetros escalares, más apilado heterogéneo — no un entrenador multi-modelo
general que vectorice cualquier cosa.

## Pendientes de implementación

1. **Desacoplar de `registry/`**: hoy `core/unifiednn.py` depende del registro de modelos
   y datasets. La biblioteca debe aceptar `nn.Module` y `Dataset` cualesquiera.
2. **Clave de bucketing derivada del objeto** + verificación de equivalencia por un batch.
3. **Offload de pesos a CPU** (Model Separator). No implementado en la tesina, y para
   cargas homogéneas es casi inútil porque todos los sub-modelos de un bucket terminan
   juntos. Se vuelve necesario en el escenario multi-inquilino, donde la memoria liberada
   admite trabajos entrantes.
4. **Schedulers adicionales**: la tesina implementa solo round-robin; el paper original
   define cuatro (FCFS, Prioridad, Shortest Job First, Round Robin).
5. **Poda de trials para HPO** (ASHA, Hyperband, median stopping). Es la brecha más
   grande que dejó la evaluación: Ray gana los cuatro experimentos de HPO —1.51× a 2.83×
   sobre secuencial contra 1.06× a 1.23× de UnifiedNN, sin compilación— y no por ejecutar más rápido sino
   por **ejecutar menos**. Dentro del propio Ray, en E12, ASHA tarda 134 s contra 190 s
   de FIFO: la poda vale un 30 %, más que toda la diferencia entre estrategias.

   Es ortogonal a la fusión y se combinaría bien con ella: el `epoch_mask` ya existe
   para congelar sub-modelos que terminaron antes, así que podar un trial es marcarlo
   como terminado en el paso que decida el scheduler. El bucket sigue corriendo
   vectorizado con los que quedan vivos. La ganancia esperada es multiplicativa, no
   aditiva: fusión sobre los trials que sobreviven a la poda.
6. **Reporte de bucketing** (sección anterior).
7. **Empaquetado**: versionado, interfaz estable, documentación, y que no arrastre el
   banco de experimentos.

## Preguntas abiertas

- ¿`add()` acepta también un `DataLoader` ya construido, o siempre un `Dataset`? El
  DataLoader compartido intra-bucket es una de las optimizaciones actuales y se perdería
  si el usuario trae el suyo.
- ¿Cómo se expone la exclusión mutua entre streams y `torch.compile`? Es una restricción
  de PyTorch (la captura del CUDA Graph no tolera streams ambientes dinámicos), no una
  decisión de diseño; la biblioteca debería elegir por el usuario y avisar.
- ¿Vale la pena un modo "solo streams" para quien apila modelos heterogéneos y no quiere
  saber nada de vectorización?
