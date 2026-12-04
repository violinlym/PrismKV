#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 ../.venv-gpu/bin/python -u run_endpoints.py --smoke
pids=()
for worker in {0..7}; do
 CUDA_VISIBLE_DEVICES=$worker ../.venv-gpu/bin/python -u run_endpoints.py --worker "$worker" --workers 8 > "logs/endpoint_$worker.log" 2>&1 &
 pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if ((failed)); then exit 1; fi
../.venv-gpu/bin/python summarize_endpoints.py
