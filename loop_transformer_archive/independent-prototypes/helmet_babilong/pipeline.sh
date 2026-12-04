#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
runner=../.venv-gpu/bin/python
run_benchmark() {
 local name="$1"
 local paths=("manifests/${name}_16k.json" "manifests/${name}_32k.json")
 "$runner" -u prepare.py "$name"
 "$runner" -u launch.py "${paths[@]}"
 "$runner" -u score.py "${paths[@]}"
}
deadline=$((SECONDS + 1200))
until "$runner" -u prepare.py babilong > prepare_babi.log 2>&1; do
 if ((SECONDS >= deadline)); then cat prepare_babi.log; exit 1; fi
 sleep 15
done
"$runner" -u launch.py manifests/babilong_16k.json manifests/babilong_32k.json
"$runner" -u score.py manifests/babilong_16k.json manifests/babilong_32k.json
until test -s upstream/data/json_kv/test_k220_dep6.jsonl && test -s upstream/data/json_kv/test_k440_dep6.jsonl; do
 if ! pgrep -f '^bash fetch_helmet.sh$' >/dev/null; then
  echo 'HELMET download/extraction stopped before both files were ready'
  exit 1
 fi
 sleep 30
done
run_benchmark helmet
