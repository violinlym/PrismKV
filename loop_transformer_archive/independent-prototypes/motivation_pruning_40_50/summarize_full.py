"""Strict scoring and independent payload audit for completed bound runs."""
import json
import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

from scorer_v2 import equivalent, extract_answer

P = Path(__file__).resolve().parent
F = 24 * 4 * 2 * 16 * 128 * 2
docs = json.loads((P / 'manifest.json').read_text())
groups = [f'{method}_bound_c{compression}'
          for method in ('h2o', 'snapkv_d', 'triattention', 'rkv')
          for compression in (40, 50)]


def gsm_score(doc, text):
    matches = re.findall(doc['filter']['filter'][0]['regex_pattern'], text)
    answer = matches[0] if matches else '[invalid]'
    def norm(value):
        if doc['metric_kwargs'].get('ignore_case'):
            value = value.lower()
        for pattern in doc['metric_kwargs']['regexes_to_ignore']:
            value = re.sub(pattern, '', value)
        return value
    strict = norm(answer) == norm(str(doc['gold']))
    truncated = text.split('\nQ:')[0]
    explicit = re.findall(r'(?:[Tt]he answer is|####)\s*\$?\s*(-?[\d,]+(?:\.\d+)?)', truncated)
    found = explicit or re.findall(r'-?\d[\d,]*(?:\.\d+)?', truncated)
    answer2 = found[-1].replace(',', '') if found else None
    try:
        diagnostic = answer2 is not None and Decimal(answer2) == Decimal(str(doc['gold']))
    except InvalidOperation:
        diagnostic = False
    return strict, diagnostic


report = {'planned_per_group': len(docs), 'groups': {}, 'errors': []}
for group in groups:
    compression = int(group.rsplit('_c', 1)[1])
    folder = P / 'results/full' / group
    counts = defaultdict(lambda: defaultdict(int))
    payload_sum = payload_full = 0
    max_ratio = 0.0
    for path in sorted(folder.glob('*.json')):
        try:
            index = int(path.stem)
            doc = docs[index]
            record = json.loads(path.read_text())
            assert (record['task'], record['doc_id'], record.get('gold')) == (
                doc['task'], doc['doc_id'], doc.get('gold'))
            assert record['manifest_index'] == index
            assert record['compression_fraction'] == compression / 100
            assert record['loop_policy'] == 'bound'
            for memory in (record['prefill_cache'], record['final_cache']):
                n = memory['logical_tokens']
                assert memory['full_payload_bytes'] == F * n
                assert memory['payload_bytes'] == F * (n * (100 - compression) // 100)
                max_ratio = max(max_ratio, memory['payload_ratio'])
            for n, payload, full in record['byte_history']:
                assert full == F * n
                assert payload == F * (n * (100 - compression) // 100)
                max_ratio = max(max_ratio, payload / full)
            if doc['task'] == 'gsm8k':
                correct, diagnostic = gsm_score(doc, record['text'])
            else:
                correct = diagnostic = equivalent(extract_answer(record['text']), str(doc['gold']))
            counts[doc['task']]['done'] += 1
            counts[doc['task']]['correct'] += int(correct)
            counts[doc['task']]['diagnostic_correct'] += int(diagnostic)
            payload_sum += record['final_cache']['payload_bytes']
            payload_full += record['final_cache']['full_payload_bytes']
        except Exception as exc:
            report['errors'].append({'group': group, 'file': str(path), 'error': repr(exc)})
    report['groups'][group] = {
        'done': sum(row['done'] for row in counts.values()),
        'tasks': {task: dict(counts[task]) for task in ('gsm8k', 'math500')},
        'final_payload_fraction': payload_sum / payload_full if payload_full else None,
        'max_observed_payload_fraction': max_ratio,
    }

(P / 'results/progress_summary.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
