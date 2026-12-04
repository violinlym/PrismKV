#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/upstream"
runner=../.venv-gpu/bin/python
mkdir -p logs
pids=()
for worker in {0..7}; do
 CUDA_VISIBLE_DEVICES=$worker "$runner" -u tail_audit.py --worker "$worker" --workers 8 > "logs/tail_$worker.log" 2>&1 &
 pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
 wait "$pid" || failed=1
done
if ((failed)); then exit 1; fi
"$runner" -u score_tail.py
while [[ ! -s REPORT.json ]] && pgrep -f '^bash launch.sh$' >/dev/null; do sleep 20; done
"$runner" -u score_tail.py
