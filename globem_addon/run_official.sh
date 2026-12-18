#!/bin/bash
# Run GLOBEM's official traditional-ML algorithms plus the history-only baseline on the full data,
# then compare them. Run from the GLOBEM repository root, with the .venv active.
# Usage:  caffeinate -i bash globem_addon/run_official.sh
# Logs go to logs/<config>.txt. Finished algorithms are skipped on a rerun.

set -u
export PYTHONWARNINGS=ignore
cd "$(dirname "$0")/.."
mkdir -p logs
PY="${PY:-python}"
OUT=evaluation_output/evaluation_single_dataset_within_user/dep_weekly

# fastest first; ml_chikersal is by far the slowest
CONFIGS="${CONFIGS:-ml_history_rate ml_history_last ml_saeb ml_canzian ml_farhan ml_lu ml_wang ml_wahle ml_xu_interpretable ml_xu_personalized ml_chikersal}"

for c in $CONFIGS; do
  if [ -f "$OUT/$c.pkl" ]; then echo "skip $c (already done)"; continue; fi
  echo "[$(date '+%H:%M')] start $c"
  if "$PY" evaluation/model_train_eval.py --config_name=$c --pred_target=dep_weekly \
       --eval_task=single_within_user --verbose=0 > logs/$c.txt 2>&1; then
    echo "[$(date '+%H:%M')] done  $c"
  else
    echo "[$(date '+%H:%M')] FAILED $c (see logs/$c.txt)"
  fi
done

"$PY" globem_addon/compare_official.py
