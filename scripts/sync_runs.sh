#!/usr/bin/env bash
# Sincroniza los artefactos de runs/ al remoto. Pensado para llamarse al final
# de cada pasada de una campaña, desde la VM.
#
# POR QUÉ EXISTE. La campaña de agosto de 2026 subió únicamente los dos CSV
# maestros: los directorios por corrida nunca volvieron al repo. Como
# `master_individual.csv` no tiene columnas de accuracy, ese dato quedó solo en
# los `metrics.json` de la VM y se perdió entero al limpiarla; hubo que
# recuperarlo de los blobs colgados de `.git/objects`. Sincronizar por pasada
# evita depender de un paso manual al final.
#
# NUNCA combinar un `git add` con `git reset --hard`: el add mete los archivos
# sin trackear en el índice y el reset los borra del disco sin que queden en
# ningún commit.
#
# Uso:
#   source scripts/sync_runs.sh
#   sync_runs "unified_model pasada 2/3"

sync_runs() {
    local label="${1:-sync}"
    local branch
    branch="$(git rev-parse --abbrev-ref HEAD)"

    git add -A runs/ || return 1

    if git diff --cached --quiet; then
        echo "[sync] nada nuevo para subir (${label})"
        return 0
    fi

    local n_files
    n_files="$(git diff --cached --name-only | wc -l | tr -d ' ')"
    git commit -q -m "add(runs): ${label}" || return 1
    echo "[sync] commit con ${n_files} archivos: ${label}"

    local attempt
    for attempt in 1 2 3; do
        if git push -q origin "$branch"; then
            echo "[sync] pusheado a origin/${branch}"
            return 0
        fi
        echo "[sync] push falló (intento ${attempt}/3); rebase y reintento"
        git pull -q --rebase origin "$branch" || {
            echo "[sync] ERROR: el rebase falló; resolver a mano" >&2
            return 1
        }
    done

    echo "[sync] ERROR: no se pudo pushear '${label}' tras 3 intentos" >&2
    return 1
}
