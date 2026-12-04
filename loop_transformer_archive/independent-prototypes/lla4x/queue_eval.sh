#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
while kill -0 "$1" 2>/dev/null; do sleep 30; done
grep -q '^validation 3000 ' train.log
test -s best.pt
../.venv-gpu/bin/python -m torch.distributed.run --standalone --nproc-per-node=8 evaluate.py
python - <<'PY'
from pathlib import Path
import json,collections
stats=collections.defaultdict(list)
for path in Path('evaluation').glob('*.json'):
    row=json.loads(path.read_text())
    stats[row['task']].append(row['correct'])
assert {k:len(v) for k,v in stats.items()}=={'gsm8k':1319,'math500':500}
Path('scores.json').write_text(json.dumps({k:{'correct':sum(v),'total':len(v)} for k,v in stats.items()},indent=2))
PY
