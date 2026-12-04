"""Summarize paired KL and compare with the completed Quest and FTS probes."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
refs = {'gsm8k':'cross_loop_error_expanded'}
modes = {'independent':'kl', 'continuous':'continuous_all_steps'}
methods = ('quest_eviction','fts','adaptive99_75')
rng = np.random.default_rng(20261124)
report = {}
per_prompt = []
for task, folder in refs.items():
    anchors = sorted((ROOT/'results/formal').glob(f'{task}_*.json'))
    assert len(anchors) == 96
    report[task] = {}
    for mode, subdir in modes.items():
        n_steps = 0
        vals = []
        payload_fractions, coverages = [], []
        for path in anchors:
            anchor = json.loads(path.read_text())
            ref = json.loads((ROOT.parent/folder/'results'/subdir/f"{anchor['index']:04d}.json").read_text())
            assert anchor['doc_id'] == ref['doc_id']
            per_step = []
            for a,b in zip(anchor['records'],ref['records'],strict=True):
                assert (a['token'],a['position'],a['step']) == (b['token'],b['position'],b['step'])
                assert a[mode]['payload_bytes'] * 2 <= b['fts']['payload_bytes']
                payload_fractions.append(a[mode]['payload_bytes'] / b['full_bytes'])
                coverages.append(a[mode]['roots'] / (24 * a['position']))
                per_step.append([b[m]['kl'] for m in methods[:2]]+[a[mode]['kl']])
            n_steps += len(per_step)
            vals.append(np.mean(per_step,axis=0))
            per_prompt.append(dict(task=task, mode=mode, doc_id=anchor['doc_id'],
                                   steps=len(per_step), **dict(zip(methods, vals[-1]))))
        values = np.asarray(vals)
        avg = values.mean(axis=0)
        samples = values[rng.integers(0,len(values),size=(10000,len(values)))].mean(axis=1)
        ratios = {}
        for j in (0,1):
            r = samples[:,2]/samples[:,j]
            ratios['anchor_over_'+methods[j]] = dict(ratio=float(avg[2]/avg[j]),
                                                       ci95=np.quantile(r,[.025,.975]).tolist())
        report[task][mode] = dict(prompts=len(values), positions=n_steps,
                                  mean_kl=dict(zip(methods,avg.tolist())),
                                  mean_payload_fraction=float(np.mean(payload_fractions)),
                                  max_payload_fraction=max(payload_fractions),
                                  mean_root_coverage=float(np.mean(coverages)), **ratios)
with (ROOT/'per_prompt.csv').open('w',newline='') as stream:
    writer = csv.DictWriter(stream,fieldnames=list(per_prompt[0]))
    writer.writeheader()
    writer.writerows(per_prompt)
(ROOT/'REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
