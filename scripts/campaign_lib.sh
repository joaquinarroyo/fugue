#!/usr/bin/env bash
# Utilidades compartidas por las campañas del Modelo Unificado (rerun y ablación).
#
# POR QUÉ EXISTE cell_done_count. El resume de las campañas contaba filas de
# `runs/master_groups.csv` con `awk -F,`, pero `unn_features` se escribe
# entrecomillado y contiene comas ("vf:1,s:0,fl:0"): awk lo parte en tres
# campos y `$19` termina valiendo `"vf:1`. La comparación nunca daba verdadera,
# así que el contador devolvía 0 siempre y el resume jamás salteaba una celda.
# Pasó inadvertido porque el modo de falla es correr de más, no de menos.
# Acá se parsea con el módulo `csv`, que respeta las comillas.

# Cuenta las corridas ya registradas para una celda de la campaña.
#   $1 exp_id            p. ej. E16
#   $2 compile           "True" | "False"  (tal cual lo escribe el CSV)
#   $3 unn_features      p. ej. vf:1,s:0,fl:0
#   $4 cutoff            timestamp mínimo; deja fuera campañas anteriores
#   $5 csv               ruta a master_groups.csv
cell_done_count() {
    python3 - "$@" <<'PY'
import csv
import sys

exp, comp, feat, cut, path = sys.argv[1:6]
n = 0
try:
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if (
                row["exp_id"] == exp
                and row["executor"] == "unified_model"
                and row["compile"] == comp
                and row["timestamp"] >= cut
                and row.get("unn_features", "") == feat
            ):
                n += 1
except (FileNotFoundError, KeyError):
    pass
print(n)
PY
}
