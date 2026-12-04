#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/upstream"
runner=../.venv-gpu/bin/python
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 "$runner" -u run_kl_independent.py --smoke
pids=()
for gpu in {0..7}; do
 CUDA_VISIBLE_DEVICES=$gpu "$runner" -u run_kl_independent.py --workers 8 --worker "$gpu" > "logs/kl_independent_$gpu.log" 2>&1 &
 pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if ((failed)); then exit 1; fi
"$runner" -u score_kl_independent.py
