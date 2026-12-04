#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
pids=()
for gpu in {0..7}; do
 (
  export CUDA_VISIBLE_DEVICES=$gpu
  ../.venv-gpu/bin/python -u run_kl.py --worker "$gpu" --workers 8
  ../.venv-gpu/bin/python -u run_continuous.py --worker "$gpu" --workers 8
 ) > "logs/worker_$gpu.log" 2>&1 &
 pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if ((failed)); then exit 1; fi
../.venv-gpu/bin/python summarize.py
