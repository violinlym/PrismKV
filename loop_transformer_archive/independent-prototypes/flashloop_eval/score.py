"""Score with the existing comparator and audit the per-step KV budget."""
import json
from statistics import mean, median
import hashlib
import sys

from run import ROOT, MANIFEST, EXPERIMENTS, TASKS
sys.path.insert(0, str(EXPERIMENTS / 'adaptive_a1_tau90_full'))
from score_full import correct

def logical_trace(row):
    """Reconstruct spare BF16 tail slots for records from existing workers."""
    prompt = row['prompt_tokens']
    tail = prompt - max(0, (prompt - 64) // 64 * 64)
    capacity = tail
    dense_per_token = row['kv_trace'][0]['full_bytes'] // prompt
    for step, record in enumerate(row['kv_trace']):
        if step:
            tail += 1
            if tail > capacity:
                capacity = min(128, max(tail, capacity + 16))
            if tail >= 128:
                tail -= 64
                capacity = min(capacity, tail + 16)
        spare = (capacity - tail) * dense_per_token
        if 'reserved_payload_bytes' in record:
            assert record['reserved_payload_bytes'] == spare
            yield record
        else:
            assert record['payload_bytes'] >= spare
            yield dict(record, payload_bytes=record['payload_bytes'] - spare,
                       reserved_payload_bytes=spare)


docs = json.loads(MANIFEST.read_text())
digest = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
report = {}
for task in TASKS:
    items = []
    for i, doc in enumerate(docs):
        if doc['task'] != task:
            continue
        row = json.loads((ROOT/'results/formal'/f'{i:04d}.json').read_text())
        assert (row['manifest_index'], row['doc_id'], row['manifest_sha256']) == (i, doc['doc_id'], digest)
        _, passed = correct(task, row['text'], doc['gold'], doc)
        trace = list(logical_trace(row))
        payload_fractions = [x['payload_bytes']/x['full_bytes'] for x in trace]
        total_fractions = [x['total_bytes']/x['full_bytes'] for x in trace]
        items.append(dict(correct=bool(passed), prefill_payload=payload_fractions[0],
                          final_payload=payload_fractions[-1], max_payload_fraction=max(payload_fractions),
                          peak_total_vs_peak_full=max(x['total_bytes'] for x in trace)/trace[-1]['full_bytes'],
                          prefill_total=total_fractions[0], final_total=total_fractions[-1],
                          peak_reserved_payload_bytes=max(x['reserved_payload_bytes'] for x in trace)))
    report[task] = dict(total=len(items), correct=sum(x['correct'] for x in items),
                        accuracy=mean(x['correct'] for x in items),
                        prompts_within_25pct_payload_at_all_steps=sum(x['max_payload_fraction']<=.25 for x in items),
                        median={k:median(x[k] for x in items) for k in items[0] if k!='correct'})
(ROOT/'REPORT.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report, indent=2))
