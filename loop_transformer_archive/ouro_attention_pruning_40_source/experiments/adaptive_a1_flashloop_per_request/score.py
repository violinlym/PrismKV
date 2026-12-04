"""Score free generation and audit per-request FlashLoop payload alignment."""
import csv
import json
from statistics import mean
import sys

from run_full import HERE, FLASH, TASK_METHODS, F, SLOT
from flash_trace import logical_trace
sys.path.insert(0,str(HERE.parent/'adaptive_a1_tau90_full'))
from score_full import correct

docs = json.loads((HERE/'manifest2197.json').read_text())
groups = {task: [] for task in TASK_METHODS}
for i,doc in enumerate(docs):
    task = doc['task']
    if task not in groups:
        continue
    method = TASK_METHODS[task]
    raw = json.loads((HERE/'results/formal'/f'{i:04d}_{method}.json').read_text())
    ref = json.loads((FLASH/f'{i:04d}.json').read_text())
    assert (raw['manifest_index'],raw['doc_id'],raw['task'],raw['method']) == (i,doc['doc_id'],task,method)
    assert ref['doc_id'] == doc['doc_id']
    steps = raw['written_payload_and_cap_trace']
    target = list(logical_trace(ref))
    final_ratio = target[-1]['payload_bytes']/target[-1]['full_bytes']
    for j,(used,cap) in enumerate(steps):
        assert 0 < used <= cap
        n = raw['prompt_tokens'] + j
        expected = target[0]['payload_bytes'] if j==0 else target[-1]['payload_bytes'] * F*n // target[-1]['full_bytes']
        assert cap==expected
    assert raw['initial']['payload_bytes']==steps[0][0]
    assert raw['final']['payload_bytes']==steps[-1][0]
    assert raw['final_full_bytes']==F*(raw['prompt_tokens']+len(steps)-1)
    groups[task].append(dict(
        doc_id=doc['doc_id'], anchor_correct=bool(correct(task,raw['text'],doc['gold'],doc)[1]),
        flashloop_correct=bool(correct(task,ref['text'],doc['gold'],doc)[1]),
        prefill_exact=steps[0][0]==steps[0][1],
        prefill_anchor=raw['initial']['payload_fraction'],
        prefill_flashloop=target[0]['payload_bytes']/target[0]['full_bytes'],
        decode_steps=len(steps)-1,
        decode_within_one_slot=sum(c-u<SLOT for u,c in steps[1:]),
        end_within_one_slot=abs(steps[-1][0]-final_ratio*raw['final_full_bytes']) < SLOT,
        no_cache_decode_steps=len(steps)==1,
        final_anchor=raw['final']['payload_fraction'],
        final_anchor_cap=steps[-1][1]/raw['final_full_bytes'],
        final_flashloop=final_ratio))
report = {}
for task, rows in groups.items():
    assert len(rows) == len({r['doc_id'] for r in rows}) == {'gsm8k':1319,'math500':500}[task]
    with (HERE/f'{task}_per_sample.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report[task] = dict(total=len(rows),
        **{k:sum(r[k] for r in rows) for k in ('anchor_correct','flashloop_correct','prefill_exact',
            'decode_steps','decode_within_one_slot','end_within_one_slot','no_cache_decode_steps')},
        **{f'mean_{k}':mean(r[k] for r in rows) for k in ('prefill_anchor','prefill_flashloop',
            'final_anchor','final_anchor_cap','final_flashloop')})
(HERE/'REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)
