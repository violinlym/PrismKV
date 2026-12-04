#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
runner="../../../independent-prototypes/.venv-gpu/bin/python"
mkdir -p results/logs
python - <<'PY'
from pathlib import Path
import json
docs=json.loads(Path('manifest2197.json').read_text())
output=Path('results/formal')
pending=[]
for i,d in enumerate(docs):
 if d['task'] in ('gsm8k','math500'):
  count=sum(not (output/f'{i:04d}_tau{t}.json').exists() for t in range(95,101))
  if count: pending.append((count*(2 if d['task']=='math500' else 1),i,count))
shards=[[] for _ in range(16)]
loads=[0]*16
for weight,index,_ in sorted(pending,reverse=True):
 worker=min(range(16),key=loads.__getitem__)
 shards[worker].append(index)
 loads[worker]+=weight
Path('tail_shards.json').write_text(json.dumps(shards))
print('pending outputs',sum(x[2] for x in pending),'pending questions',len(pending),'shard sizes',list(map(len,shards)),flush=True)
PY
pids=()
for worker in {0..15}; do
 CUDA_VISIBLE_DEVICES=$((worker%8)) "$runner" -u run_tail.py --workers 16 --worker "$worker" --tail-shards tail_shards.json > "results/logs/rebalance_$worker.log" 2>&1 &
 pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if ((failed)); then exit 1; fi
"$runner" -u score_sweep.py
cd ../adaptive_a1_flashloop_per_request
CUDA_VISIBLE_DEVICES=0 "$runner" -u run_full.py --smoke >> launcher.log 2>&1
exec "$runner" -u launch_all.py >> launcher.log 2>&1
