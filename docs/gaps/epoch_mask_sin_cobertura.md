# Gap: la máscara de época no tiene cobertura experimental

> **Estado:** el arreglo de código está en curso (sesión aparte). Lo que no se
> va a hacer es la verificación experimental, porque requiere GPU y la VM de
> GCP no se vuelve a encender. Borrar este documento una vez aplicado el
> arreglo. Detectado el 18/08/2026 revisando el capítulo 4 con el PDF anotado.
> No afecta a ningún resultado publicado en la tesina, porque el mecanismo
> nunca llega a ejecutarse en las 504 corridas.

## Qué es la máscara de época

Cuando un bucket agrupa `K` sub-modelos y uno de ellos agota su presupuesto de
épocas antes que los demás, `_finish_sub(i)` en `core/unifiednn.py` pone
`epoch_mask[i] = 0` y decrementa `active_count`. El sub-modelo terminado sigue
consumiendo batches —para que la forma del tensor despachado no cambie— pero
deja de contribuir a la pérdida.

Cinco hechos que conviene no volver a derivar:

1. **No depende de `fused_loss`.** La máscara se calcula antes de la
   bifurcación (`mask = None if s.active_count == K else s.epoch_mask`) y se
   pasa tanto a `_vectorized_loss` como a `_unfused_loss`.
2. **No es una extensión que se pueda encender o apagar.** `UnifiedNNFeatures`
   tiene tres flags: `vectorized_fwd`, `streams` y `fused_loss`. La máscara es
   parte del diseño base.
3. **Vive dentro del bucket.** El bucket es la unidad de todo: apilado de
   parámetros, optimizador fusionado, compilación (`torch.compile` se aplica a
   `multi.forward_per_sub` de cada bucket) y máscara. Entre buckets no hay
   tensor compartido que enmascarar.
4. **Solo se activa con presupuestos de época distintos dentro de un mismo
   bucket.** La clave de bucketing es
   `(dataset, model, batch_size, task, amp, optimizer)`: `epochs` queda
   deliberadamente afuera para no fragmentar, y la máscara es la contracara de
   esa decisión.
5. **Nunca se activa en el banco actual.** E01/E06 y los cuatro HPO fijan las
   épocas para todos los miembros; E16/E17 tienen épocas distintas pero sus
   buckets son unitarios. Además el backend no implementa early stopping
   (`"early_stopped": False` está fijo), que era la otra vía posible.

## El problema a revisar

En `_finish_sub` el congelamiento del learning rate se aplica **solo en el
camino eager**:

```python
def _finish_sub(i: int) -> None:
    s.finish_times[i] = time.time() - t0
    s.epoch_mask[i] = 0.0
    # K==1 eager path only: vmap uses epoch_mask to zero gradient contribution.
    if not s.multi._use_vmap:
        s.opt_fused.param_groups[i]["lr"] = 0.0
    s.active_count -= 1
```

En el camino de `vmap` ---que es exactamente el que se usa con `K > 1`, o sea
el único donde la máscara importa--- el lr no se congela. La corrección
descansa enteramente en que la máscara anule el gradiente.

**Eso no alcanza con optimizadores con estado.** Con SGD y momentum 0.9
(E01--E04 lo usan) el buffer de velocidad arrastra las actualizaciones previas
y sigue moviendo los pesos varias decenas de pasos después de que el gradiente
se hace cero, decayendo como `0.9^n`. Con Adam ocurre lo mismo por los
promedios móviles. Un sub-modelo "terminado" seguiría derivando.

Es una sospecha derivada de leer el código, no un defecto observado: en el
banco actual no puede manifestarse porque la máscara nunca dispara.

## Cómo cerrarlo

El punto 3 es el que se está aplicando; los otros dos quedan como
verificación futura si alguna vez hay GPU disponible.

1. **Ejercitarlo.** Cambiar `"epochs": [5]` por `"epochs": [5, 10]` en E12
   (`registry/experiments.json`) da 12 trials en 2 buckets de 6, con miembros
   que terminan en momentos distintos. Es una línea.
2. **Verificar por accuracy, no por tiempo.** El síntoma sería que el
   sub-modelo que termina primero tenga peor accuracy que su equivalente
   entrenado solo. En tiempo, throughput o energía no se vería nada ---es la
   misma firma que los tres defectos encontrados durante el desarrollo.
3. **Arreglo probable**, si se confirma: mover el `lr = 0.0` fuera del `if`,
   o poner a cero el estado del optimizador (`momentum_buffer`, `exp_avg`,
   `exp_avg_sq`) de la porción del sub-modelo terminado.

## Por qué importa más adelante

La poda de configuraciones en HPO ---identificada en la evaluación como la
extensión de mayor retorno del Modelo Unificado--- se implementaría
exactamente sobre este mecanismo: podar un trial es marcarlo como terminado en
el paso que decida el planificador. Si el enmascarado deja derivar los pesos,
la poda heredaría el problema.
