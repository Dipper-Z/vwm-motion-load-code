#!/bin/bash
# Python first-level for all 55 subjects (3 workers). Idempotent via DONE marker.
cd /media/dipper/12Tb/article/glm/target_spm_glm || exit 1
PY="${PYTHON:-python3}"
cut -f1 derivatives/cohort_60sl.tsv | tail -n +2 | grep -v '^$' > /tmp/py_subs.txt
cat /tmp/py_subs.txt | OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 xargs -P 3 -I SUB \
  $PY scripts/pyglm/first_level.py SUB >> logs/pyfirstlevel.log 2>&1
n=$(ls derivatives/pyfirstlevel/*/DONE 2>/dev/null | wc -l)
echo "PYFIRSTLEVEL_FINISHED n=$n/55" >> logs/pyfirstlevel.log
