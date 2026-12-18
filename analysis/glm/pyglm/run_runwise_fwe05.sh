#!/usr/bin/env bash
# Run via Luna. Resume from validated manifests; fail closed on errors.
set -Eeuo pipefail
ROOT=/media/dipper/12Tb/article/glm/target_spm_glm
OUT="$ROOT/derivatives/python_runwise_fwe05_v2"
PY="${PYTHON:-python3}"
mkdir -p "$OUT/code" "$ROOT/logs"
exec 9>"$OUT/pipeline.lock"
flock -n 9 || { echo 'A runwise FWE05 pipeline is already running'; exit 1; }
RUN_LOG="$ROOT/logs/runwise_fwe05_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$RUN_LOG") 2>&1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 GLM_BLAS_THREADS=2
export PYTHONUNBUFFERED=1
cd "$ROOT"
stage=initializing
trap 'rc=$?; printf "FAILED stage=%s exit=%s time=%s\n" "$stage" "$rc" "$(date -Is)" > "$OUT/pipeline_state.txt"; exit "$rc"' ERR
printf 'RUNNING pid=%s log=%s\n' "$$" "$RUN_LOG" > "$OUT/pipeline_state.txt"
echo "PIPELINE_STARTED $(date -Is) pid=$$ log=$RUN_LOG"
# Snapshot the exact scripts used for the run. Existing snapshot is immutable.
for file in runwise_fwe05.py; do
    src="$ROOT/scripts/pyglm/$file"
    if [[ -e "$OUT/code/$file" ]]; then cmp "$src" "$OUT/code/$file"; else cp "$src" "$OUT/code/$file"; fi
done
sha256sum "$OUT"/code/* > "$OUT/code_sha256.txt"
"$PY" - <<'PY' > "$OUT/software_versions.json"
import importlib.metadata as m, json, platform
print(json.dumps({'python':platform.python_version(), **{x:m.version(x) for x in ['nilearn','nibabel','numpy','scipy','pandas','matplotlib']}},indent=2))
PY
stage=preflight
"$PY" "$OUT/code/runwise_fwe05.py" preflight
stage=firstlevel
printf 'RUNNING stage=%s pid=%s log=%s\n' "$stage" "$$" "$RUN_LOG" > "$OUT/pipeline_state.txt"
"$PY" "$OUT/code/runwise_fwe05.py" firstlevel --workers "${GLM_WORKERS:-2}"
stage=group
printf 'RUNNING stage=%s pid=%s log=%s\n' "$stage" "$$" "$RUN_LOG" > "$OUT/pipeline_state.txt"
"$PY" "$OUT/code/runwise_fwe05.py" group --batch 64 --threads 8
"$PY" "$OUT/code/runwise_fwe05.py" status
printf 'COMPUTE_COMPLETE_NEEDS_VISUAL_QA time=%s log=%s\n' "$(date -Is)" "$RUN_LOG" > "$OUT/pipeline_state.txt"
echo "PIPELINE_COMPUTE_COMPLETE $(date -Is)"
