"""Aggregate token errors within each prompt, then bootstrap paired prompts."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
METHODS = ('quest_eviction', 'fts')
rows = [json.loads(p.read_text()) for p in sorted((ROOT/'results/formal').glob('*.json'))]
assert len(rows) == len({row['index'] for row in rows}) == 32
assert len({row['manifest_sha256'] for row in rows}) == 1
assert all(0 < len(row['records']) <= 16 for row in rows)
prompt_errors = np.array([[np.mean([record[m]['error'] for record in row['records']], axis=0)
                           for m in METHODS] for row in rows]) * 100
rng = np.random.default_rng(20261124)
samples = prompt_errors[rng.integers(0, len(rows), (10000, len(rows)))].mean(axis=1)

def stats(observed, bootstrap):
    return dict(mean=float(np.mean(observed)), ci95=np.quantile(bootstrap, [.025, .975]).tolist())

means = []
for m, method in enumerate(METHODS):
    for loop in range(4):
        summary = stats(prompt_errors[:,m,loop], samples[:,m,loop])
        means.append(dict(method=method, loop=loop+1, mean_error_pct=summary['mean'],
                          ci95_low=summary['ci95'][0], ci95_high=summary['ci95'][1]))
with (ROOT/'aggregate.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(means[0]))
    writer.writeheader()
    writer.writerows(means)
gap = prompt_errors[:,0] - prompt_errors[:,1]
boot_gap = samples[:,0] - samples[:,1]
report = dict(prompts=len(rows), positions=sum(len(row['records']) for row in rows),
              maximum_fts_loop1_error=max(r['fts']['error'][0] for row in rows for r in row['records']),
              averages=means,
              paired_eviction_minus_fts_pct_points=[
                  stats(gap[:,i], boot_gap[:,i]) for i in range(4)],
              eviction_loop4_minus_loop1_pct_points=stats(prompt_errors[:,0,3]-prompt_errors[:,0,0],
                                                         samples[:,0,3]-samples[:,0,0]),
              gap_loop4_minus_loop1_pct_points=stats(gap[:,3]-gap[:,0], boot_gap[:,3]-boot_gap[:,0]))
(ROOT/'REPORT.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report, indent=2))
