"""Summarize the matched FlashLoop KL probe and its actual KV payload."""
import json
from statistics import mean
import numpy as np
from run_kl import ROOT, BASE, REFS

report = {}
rng = np.random.default_rng(20261124)
for task, folder in REFS.items():
    paths = sorted((ROOT/'results/kl_continuous').glob(f'{task}_*.json'))
    assert len(paths) == 96
    pairs = []
    history_fractions = []
    max_fractions = []
    top1 = []
    positions = 0
    anchor_count = 0
    for path in paths:
        a = json.loads(path.read_text())
        b = json.loads((BASE/folder/'results/continuous_all_steps'/f"{a['index']:04d}.json").read_text())
        anchor_file = BASE/'cross_loop_error_anchor50/results/formal'/path.name
        anchor = json.loads(anchor_file.read_text()) if anchor_file.exists() else None
        assert a['doc_id'] == b['doc_id']
        if anchor:
            assert a['doc_id'] == anchor['doc_id']
            assert len(a['records']) == len(anchor['records'])
            anchor_count += 1
        trace = []
        for i,(x,y) in enumerate(zip(a['records'],b['records'],strict=True)):
            fields = ('token','position','step')
            assert all(x[k]==y[k] for k in fields)
            data = [x['kl'],y['quest_eviction']['kl'],y['fts']['kl']]
            if anchor:
                z = anchor['records'][i]
                assert all(x[k]==z[k] for k in fields)
                data.append(z['continuous']['kl'])
            else:
                data.append(float('nan'))
            trace.append(data)
        pairs.append(np.mean(trace,axis=0))
        positions += len(trace)
        history = [s['history']['payload_bytes']/s['history']['full_bytes'] for s in a['records']]
        after = [s['after']['payload_bytes']/s['after']['full_bytes'] for s in a['records']]
        history_fractions.append(mean(history))
        max_fractions.append(max(history+after))
        top1.append(mean(s['top1'] for s in a['records']))
    values = np.asarray(pairs)
    names = ('flashloop','quest_eviction','fts','anchor_route50')
    report[task] = dict(prompts=96, positions=positions,
        mean_kl={name:float(values[:,i].mean()) for i,name in enumerate(names) if np.isfinite(values[:,i]).all()},
        flashloop_top1_agreement=mean(top1), flashloop_mean_history_payload=mean(history_fractions),
        flashloop_mean_max_payload_fraction=mean(max_fractions), anchor_prompts_available=anchor_count)
    for i,name in enumerate(names[1:],1):
        paired = values[np.isfinite(values[:,i])]
        if len(paired) != 96:
            continue
        diffs = paired[:,0]-paired[:,i]
        boot = diffs[rng.integers(0,len(diffs),(10000,len(diffs)))].mean(axis=1)
        report[task]['flashloop_minus_'+name] = dict(mean=float(diffs.mean()),
                    ci95=np.quantile(boot,[.025,.975]).tolist())
(ROOT/'KL_REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
