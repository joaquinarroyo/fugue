# Archivo de las VMs de agosto 2026

Material que vivía en las VMs de GCP (`tesina-od` en T4 y `tesina-l4` en L4) y no
estaba versionado. Se rescató antes de borrar las instancias y sus discos, el
13/08/2026. Nada de esto hace falta para reproducir los resultados —los datos
están en `runs/`— pero documenta cómo se corrieron las campañas y qué pasó
durante ellas.

## `logs/`

| archivo | qué es |
|---|---|
| `campana.log` | rerun de UnifiedNN E01–E15 en T4, 3 pasadas, cu130 (11–12/08). 90 celdas, 0 fallos. |
| `ablacion.log` | ablación de 6 configs × 6 experimentos × 2 pasadas en L4 (12–13/08). 72 celdas. |
| `smoke_C.log` | smoke test del grupo C (E06) en L4, previo a lanzar la ablación. |
| `ab_e07.log` | A/B de E07 entre el código con y sin el arreglo de BatchNorm. |
| `varianza.log` | repeticiones de una misma celda para medir dispersión entre corridas. |
| `bootstrap.log`, `setup_repo.log` | provisión de la VM: drivers, CUDA, entorno. |

`ablacion.log` registra además el cuelgue del 13/08: una celda de E15 quedó 2 h 18
sin consumir CPU. UnifiedNN crea un DataLoader por bucket dentro del mismo
proceso, y al forkear los workers del bucket siguiente el hijo puede heredar
tomados los locks de los hilos del DataLoader anterior (`pin_memory`,
`QueueFeeder`); el padre espera datos y los workers esperan índices. Reintentar
no alcanzó: se destrabó recién al reiniciar la VM.

## `scripts/`

Scripts de provisión y depuración escritos sobre la marcha en la VM, fuera del
repo. `bootstrap_vm.sh` y `setup_repo.sh` levantan una VM desde cero;
`fix_cifar10.sh` reparaba una descarga corrupta de CIFAR-10; `ab_e07.sh` corría
el A/B de E07.

## `stash/filas_smoke_11ago.txt`

Cinco filas de grupo (E01, E02) y sus 23 filas individuales, de los smoke tests
del 11/08 entre las 14:55 y las 15:21 UTC — validaciones de los arreglos de
BatchNorm y streams, corridas antes de que empezara la campaña a las 19:48.

**No se mezclaron en `runs/master_*.csv` a propósito.** Sus timestamps caen
dentro del filtro que selecciona la campaña (`timestamp >= 20260811`), así que
incorporarlas la inflaría de 90 a 95 filas con corridas de otro host y de una
sesión de depuración. Se conservan sueltas por si alguna vez hacen falta.
