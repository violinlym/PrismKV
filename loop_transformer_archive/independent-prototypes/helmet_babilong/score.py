"""Score the matched pilot with each benchmark's official answer rule."""
import ast
import json
from pathlib import Path
import re
import string
import sys
from collections import defaultdict

from babi_official.metrics import TASK_LABELS, compare_answers

ROOT = Path(__file__).resolve().parent
names = {'normalize_answer', 'substring_exact_match_score',
         'drqa_metric_max_over_ground_truths', 'parse_output'}
source = ast.parse((ROOT / 'HELMET/utils.py').read_text())
functions = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name in names]
helmet = {'re': re, 'string': string}
exec(compile(ast.Module(body=functions, type_ignores=[]), 'official HELMET utils', 'exec'), helmet)

for filename in sys.argv[1:]:
    path = Path(filename)
    docs = json.loads(path.read_text())
    report = {}
    for method in ('full', 'fts_exact', 'anchor50'):
        tasks = defaultdict(list)
        for i, doc in enumerate(docs):
            result = json.loads((ROOT / 'results' / path.stem / f'{i:04d}_{method}.json').read_text())
            assert result['doc_id'] == doc['doc_id'] and result['method'] == method
            output = result['text']
            if doc['task'] == 'babilong':
                correct = compare_answers(doc['answers'], output, doc['question'], TASK_LABELS[doc['subtask']])
            else:
                parse = helmet['parse_output'](output, 'corresponding value:')
                metric = helmet['substring_exact_match_score']
                reduce = helmet['drqa_metric_max_over_ground_truths']
                correct = any(reduce(metric, prediction, doc['answers']) for prediction in (output, parse or ''))
            tasks[doc['subtask']].append(bool(correct))
        report[method] = {task: {'correct': sum(v), 'total': len(v), 'accuracy': sum(v) / len(v)}
                          for task, v in tasks.items()}
        report[method]['macro_accuracy'] = sum(sum(v) / len(v) for v in tasks.values()) / len(tasks)
    (ROOT / 'results' / path.stem / 'REPORT.json').write_text(json.dumps(report, indent=2) + '\n')
    print(path.stem, report, flush=True)
