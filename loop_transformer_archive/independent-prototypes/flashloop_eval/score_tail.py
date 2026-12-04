"""Summarize written and deduplicated KV capacity separately."""
import ast
from bisect import bisect_left
import json
from statistics import median
import time
from run import ROOT, MANIFEST, TASKS

# Use the same reserved-capacity reconstruction as the accuracy report.
tree = ast.parse((ROOT/'score.py').read_text())
fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'logical_trace')
scope = {}
exec(compile(ast.Module(body=[fn], type_ignores=[]), 'score.py', 'exec'), scope)
logical_trace = scope['logical_trace']

docs = json.loads(MANIFEST.read_text())
groups = {task: [] for task in TASKS}
for i, doc in enumerate(docs):
    if doc['task'] not in groups:
        continue
    name = f'{i:04d}.json'
    row = json.loads((ROOT/'results/tail_audit'/name).read_text())
    assert row['doc_id'] == doc['doc_id']
    n = len(doc['context_ids'])
    full = n * 786432
    group = dict(prefill_written=row['prefill_written_bytes']/full,
                 prefill_unique=row['prefill_unique_bytes']/full)
    path = ROOT/'results/formal'/name
    if path.exists():
        gen = json.loads(path.read_text())
        assert (gen['doc_id'], gen['manifest_sha256']) == (row['doc_id'], row['manifest_sha256'])
        trace = list(logical_trace(gen))
        assert trace[0]['payload_bytes'] == row['prefill_written_bytes']
        unique = []
        for step, point in enumerate(trace):
            length = n + step
            packed = max(0, (length - 64) // 64 * 64)
            skipped = len(row['skipped_positions']) - bisect_left(row['skipped_positions'], packed)
            unique.append((point['payload_bytes'] - skipped * (786432 // 4)) / point['full_bytes'])
        group.update(final_unique=unique[-1], max_unique=max(unique))
    groups[doc['task']].append(group)

report = {}
for task, rows in groups.items():
    report[task] = {'samples': len(rows)}
    for metric in ('prefill_written','prefill_unique','final_unique','max_unique'):
        vals = [row[metric] for row in rows if metric in row]
        if vals:
            report[task][metric] = dict(count=len(vals), median_fraction=median(vals),
                                        min_fraction=min(vals), max_fraction=max(vals),
                                        within_25pct=sum(x <= .25 for x in vals))
dest = ROOT/'TAIL_REPORT.json'
temp = dest.with_suffix('.tmp')
temp.write_text(json.dumps(report, indent=2)+'\n')
temp.replace(dest)
print(json.dumps(report, indent=2))
