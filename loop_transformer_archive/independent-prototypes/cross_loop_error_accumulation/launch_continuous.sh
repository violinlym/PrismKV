#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
pids=()
for worker in {0..7}; do
 CUDA_VISIBLE_DEVICES=$worker ../.venv-gpu/bin/python -u run_continuous.py --workers 8 --worker "$worker" > "logs/continuous_$worker.log" 2>&1 &
 pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if ((failed)); then exit 1; fi
../.venv-gpu/bin/python summarize_followup.py continuous_all_steps
