"""Compare FlashLoop and Anchor Route at paired written-KV byte caps."""
import json
from pathlib import Path
import numpy as np
SLOT = 16 * 128 * 2

ROOT = Path(__file__).resolve().parent
rng = np.random.default_rng(20261124)
report = {}
for task in ('gsm8k','math500'):
    items = [json.loads(p.read_text()) for p in sorted((ROOT/'results/formal').glob(f'{task}_*.json'))]
    assert len(items) == len({x['doc_id'] for x in items}) == 96
    report[task] = {}
    for mode in ('independent','continuous'):
        prompts = [[s[mode] for s in row['records']] for row in items]
        steps = [s for row in prompts for s in row]
        assert all(0 < s['payload_bytes'] <= s['cap_bytes'] for s in steps)
        pairs = np.array([[np.mean([s[k] for s in row]) for k in ('kl','flash_kl')] for row in prompts])
        diff = pairs[:,0]-pairs[:,1]
        boot = diff[rng.integers(0,len(diff),(10000,len(diff)))].mean(axis=1)
        report[task][mode] = dict(
            prompts=len(items), positions=len(steps),
            anchor_mean_kl=float(pairs[:,0].mean()), flashloop_mean_kl=float(pairs[:,1].mean()),
            paired_anchor_minus_flashloop_ci95=np.quantile(boot,[.025,.975]).tolist(),
            anchor_mean_payload=float(np.mean([s['payload_bytes']/s['full_bytes'] for s in steps])),
            flashloop_mean_payload=float(np.mean([s['cap_bytes']/s['full_bytes'] for s in steps])),
            anchor_mean_root_coverage=float(np.mean([s['root_coverage'] for s in steps])),
            exact_match=sum(s['payload_bytes']==s['cap_bytes'] for s in steps),
            within_one_slot=sum(s['cap_bytes']-s['payload_bytes']<SLOT for s in steps),
            max_underfill_fraction=max((s['cap_bytes']-s['payload_bytes'])/s['full_bytes'] for s in steps))
(ROOT/'REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
