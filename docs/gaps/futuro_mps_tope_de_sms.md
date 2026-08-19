# Análisis futuro: el tope de SMs por cliente MPS contra la configuración por omisión

> **Estado:** análisis futuro, no una tarea pendiente. Requiere GPU y la VM de
> GCP no se vuelve a encender, así que no bloquea nada. La limitación ya está
> declarada en la tesina ---`method.tex` y las limitaciones de
> `conclusions.tex`---, de modo que este documento existe para que quien
> retome el trabajo sepa exactamente qué correr y qué esperar, no como deuda
> abierta. Detectado el 18/08/2026 revisando el capítulo 4.

## Qué hace la implementación

`core/executors/mps.py` fija, dentro de cada proceso hijo y antes de
inicializar CUDA:

```python
os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(100 // eff_parallel)
```

Por omisión NVIDIA **no impone ningún tope**: cada cliente puede solicitar la
totalidad de los SMs y el planificador reparte de forma dinámica. La
implementación se aparta de ese comportamiento.

## Por qué es un problema

No hay justificación registrada en el repositorio ---ni comentario en el
código, ni entrada en `CHANGELOG.md`, ni nota de diseño---. La razón
defendible, que es la que quedó escrita en la tesina, es que el tope hace
explícito y uniforme el nivel de concurrencia y evita que un cliente
monopolice los SMs estirando el tiempo de completitud del grupo. Pero:

1. **Es un tope y no una reserva.** La capacidad que un cliente no usa no se
   redistribuye entre los demás; queda ociosa.
2. **Se vuelve estrecho al crecer `k*`.** El reparto por experimento:

   | Experimento | `k*` | tope por cliente | techo agregado |
   |---|---:|---:|---:|
   | E03 | 2 | 50 % | 100 % |
   | E01, E07, E08 | 3 | 33 % | 99 % |
   | E04, E05, E09--E11 | 5 | 20 % | 100 % |
   | E12, E13 | 6 | 16 % | 96 % |
   | E02 | 7 | 14 % | 98 % |
   | E14 | 8 | 12 % | 96 % |
   | E15 | 9 | 11 % | 99 % |
   | **E06** | **15** | **6 %** | 90 % |

3. **No se puede saber si llegó a ser restrictivo** con las métricas
   relevadas: `gpu_util` de NVML es utilización *temporal*, no ocupación de
   SMs, así que no distingue "el cliente no necesitaba más" de "el cliente
   quería más y el tope se lo impidió".

El riesgo concreto es un **sesgo pesimista contra MPS**, concentrado en los
experimentos de mayor concurrencia ---que son justamente aquellos donde peor
le va frente al Modelo Unificado, E06 el primero de todos---.

## Cómo se cerraría

Correr E06 con MPS dos veces: una como está y otra comentando la línea del
`ACTIVE_THREAD_PERCENTAGE`, para que rija el reparto dinámico por omisión.
Son unos veinte minutos de GPU. Si el tiempo del grupo mejora
apreciablemente sin tope, el speedup de MPS reportado para los experimentos
de `k*` alto está subestimado y habría que revisar la comparación en ese
régimen.

Conviene incluir también E15 (`k*=9`, tope 11 %) y E02 (`k*=7`, tope 14 %)
para ver si el efecto escala con `k*`, y contrastar contra E03 (`k*=2`, tope
50 %), donde el tope casi no puede estar limitando y debería servir de
control.

## Cómo quedó declarado en la tesina

- `method.tex`, sección de MPS: se explicita que la configuración por omisión
  no impone tope, se da la razón de haberlo fijado y se declara que los
  resultados de MPS son una cota inferior en alta concurrencia.
- `conclusions.tex`, limitaciones: la misma salvedad, en corto.
