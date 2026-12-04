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
