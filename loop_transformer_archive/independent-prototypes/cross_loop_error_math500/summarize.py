"""Summarize matched all-step KL ratios across prompts."""
import csv
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
modes = ('kl', 'continuous_all_steps')
methods = ('quest_eviction', 'fts')
records = [{row['index']: row for row in
            (json.loads(p.read_text()) for p in (root/'results'/mode).glob('*.json'))}
           for mode in modes]
assert records[0].keys() == records[1].keys() and len(records[0]) == 96
indices = sorted(records[0])
scores = np.empty((2, len(indices), 2))
per_prompt = []
for i, index in enumerate(indices):
    pair = [r[index] for r in records]
    assert pair[0]['doc_id'] == pair[1]['doc_id']
    assert pair[0]['manifest_sha256'] == pair[1]['manifest_sha256']
    assert pair[0]['generated_ids'] == pair[1]['generated_ids']
    assert len(pair[0]['records']) == len(pair[1]['records']) == len(pair[0]['generated_ids'])
    for k, (a, b) in enumerate(zip(pair[0]['records'], pair[1]['records'], strict=True)):
        assert (a['token'], a['step'], a['position']) == (b['token'], b['step'], b['position'])
        for m in methods:
            assert a[m]['payload_bytes'] == b[m]['payload_bytes']
    for j, row in enumerate(pair):
        scores[j,i] = [np.mean([step[m]['kl'] for step in row['records']]) for m in methods]
        q, f = scores[j,i]
        per_prompt.append(dict(mode=modes[j], index=index, doc_id=row['doc_id'],
                               positions=len(row['records']), quest_kl=q, fts_kl=f,
                               ratio=q / f if f > 0 else ''))
rng = np.random.default_rng(20261124)
sample = rng.integers(0, len(indices), size=(10000, len(indices)))
boot = scores[:,sample,:].mean(axis=2)
ratios = boot[:,:,0] / boot[:,:,1]
report = {}
for j, mode in enumerate(modes):
    values = scores[j]
    assert np.all(values[:,1] > 0)
    prompt_ratios = values[:,0] / values[:,1]
    q, f = values.mean(0)
    report[mode] = dict(prompts=len(indices), positions=sum(r['positions'] for r in per_prompt if r['mode']==mode),
                        quest_kl=q, fts_kl=f, ratio=q/f,
                        paired_bootstrap_ci95=np.quantile(ratios[j], [.025,.975]).tolist(),
                        prompt_ratio_quantiles=dict(zip(('min','p05','p25','median','p75','p95','max'),
                            np.quantile(prompt_ratios, [0,.05,.25,.5,.75,.95,1]).tolist())),
                        prompt_quest_higher=int((prompt_ratios>1).sum()))
report['continuous_minus_independent_ratio_ci95'] = np.quantile(ratios[1]-ratios[0], [.025,.975]).tolist()
with (root/'per_prompt.csv').open('w', newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(per_prompt[0]))
    writer.writeheader()
    writer.writerows(per_prompt)
(root/'REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
