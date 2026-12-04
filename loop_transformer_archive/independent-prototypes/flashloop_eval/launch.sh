#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/upstream"
runner=../.venv-gpu/bin/python
mkdir -p logs
pids=()
for worker in {0..15}; do
 CUDA_VISIBLE_DEVICES=$((worker % 8)) "$runner" -u run.py --worker "$worker" --workers 16 > "logs/worker_$worker.log" 2>&1 &
 pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
 wait "$pid" || failed=1
done
if ((failed)); then exit 1; fi
"$runner" -u score.py
