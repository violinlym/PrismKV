"""Paired estimates for replay and continuous decode."""
import json
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parent
mode = sys.argv[1]
paths = sorted((root/'results'/mode).glob('*.json'))
assert len(paths) == 32
rows = [json.loads(p.read_text()) for p in paths]
assert len({row['index'] for row in rows}) == 32
if mode == 'continuous_all_steps':
    assert all(len(row['records']) == len(row['generated_ids']) for row in rows)
methods = ('quest_eviction', 'fts')
keys = ('kl', 'top1_matches_full')
array = np.array([[[np.mean([step[m][k] for step in row['records']]) for k in keys]
                  for m in methods] for row in rows])
rng = np.random.default_rng(20261124)
idx = rng.integers(0, len(rows), (10000, len(rows)))
gap = array[:,0] - array[:,1]
report = dict(mode=mode, prompts=len(rows), positions=sum(len(row['records']) for row in rows),
              means={m: dict(zip(keys, array[:,i].mean(axis=0).tolist()))
                     for i, m in enumerate(methods)},
              paired_quest_minus_fts={key: {'mean': float(gap[:,i].mean()),
                  'ci95': np.quantile(gap[idx,i].mean(axis=1), [.025,.975]).tolist()}
                  for i,key in enumerate(keys)})
if mode.startswith('continuous'):
    report['stepwise_mean_kl'] = {
        m: [float(np.mean([row['records'][i][m]['kl'] for row in rows
                          if len(row['records']) > i]))
            for i in range(max(len(row['records']) for row in rows))]
        for m in methods
    }
    endpoints = np.array([[row['records'][-1][m]['kl'] -
                           row['records'][0][m]['kl'] for m in methods] for row in rows])
    report['last_minus_first_kl'] = {
        m: {'mean': float(endpoints[:,j].mean()),
            'ci95': np.quantile(endpoints[idx,j].mean(axis=1), [.025,.975]).tolist()}
        for j, m in enumerate(methods)
    }
(root/f'{mode.upper()}_REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
