#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python3}"
mkdir -p "$HERE/logs"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -u "$HERE/fit.py" --workers 8 > "$HERE/logs/first_level.log" 2>&1
"$PY" -u "$HERE/group.py" > "$HERE/logs/group.log" 2>&1
printf '0\n' > "$HERE/logs/fit_group.exit"
