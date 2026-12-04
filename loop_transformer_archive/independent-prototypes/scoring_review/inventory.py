import hashlib
import json
from collections import Counter
from pathlib import Path
from datasets import Dataset
from transformers import AutoTokenizer
from evalplus.sanitize import sanitize

P = Path(__file__).resolve().parent
B = P.parent
manifest = json.loads((B/'marginal_gain50/manifest64.json').read_text())
targets = json.loads((B/'marginal_gain50/code_targets.json').read_text())
math = [json.loads(s) for s in (P/'math500_source.jsonl').read_text().splitlines()]
gsm = Dataset.from_file(str(next(Path('/home/manager/.cache/huggingface/datasets/openai___gsm8k').rglob('*test*.arrow'))))
raw_code = {}
for name in ['HumanEvalPlus-v0.1.10.jsonl','MbppPlus-v0.2.0.jsonl']:
    for line in (Path('/home/manager/.cache/evalplus')/name).read_text().splitlines():
        d = json.loads(line); raw_code[d['task_id']] = d
issues = []
def check(condition, kind, **details):
    if not condition: issues.append(dict(kind=kind, **details))

tokenizer = AutoTokenizer.from_pretrained(B/'model', trust_remote_code=True, local_files_only=True)
for i, d in enumerate(manifest):
    check(tokenizer.encode(d['context'], add_special_tokens=False)==d['context_ids'], 'prompt_token_mismatch', index=i)
    if d['task']=='math500':
        original = math[d['doc_id']]
        check(d['gold']==original['answer'] and original['problem'] in d['context'], 'math_source_mismatch', index=i)
    elif d['task']=='gsm8k':
        original = gsm[d['doc_id']]
        check(d['gold']==original['answer'].split('####')[-1].strip().replace(',', '') and original['question'] in d['context'], 'gsm_source_mismatch', index=i)
    else:
        original = raw_code[d['doc_id']]
        check(targets[d['doc_id']]==original, 'code_target_mismatch', index=i)
        check(d['context']==original['prompt'], 'code_prompt_mismatch', index=i)

sources = [('marginal_gain50','native_pilot'), ('native_anchor64','slots_pilot'),
           ('attention_bundles','slots_pilot'), ('independent_gain50','slots_pilot'),
           ('marginal_gain50','slots_pilot')]
records = []
for directory, folder in sources:
    local_manifest = json.loads((B/directory/'manifest64.json').read_text())
    check(local_manifest==manifest, 'different_manifest', directory=directory)
    for f in sorted((B/directory/'results'/folder).glob('*.json')):
        d = json.loads(f.read_text()); i=d['manifest_index']; expected=manifest[i]
        digest=hashlib.sha256(f.read_bytes()).hexdigest()
        check(d['task']==expected['task'] and d['doc_id']==expected['doc_id'], 'output_identity', file=str(f))
        check(d.get('gold')==expected.get('gold'), 'output_gold', file=str(f))
        check(tokenizer.decode(d['generated_ids'],skip_special_tokens=True)==d['text'], 'output_text_decode', file=str(f))
        check(len(d['generated_ids'])<=expected['generation_kwargs']['max_gen_toks'], 'generation_limit', file=str(f))
        if 'reuse_record' in d:
            r=d['reuse_record']; source=Path(r['source_path'])
            check(source.exists() and hashlib.sha256(source.read_bytes()).hexdigest()==r['source_sha256'], 'reuse_hash', file=str(f))
        row=dict(method=d['method'], task=d['task'], doc_id=d['doc_id'], index=i,
                 source=str(f), source_sha256=digest, directory=directory, folder=folder)
        if d['task'] in ('mbpp_plus','humaneval'):
            score_path=B/directory/'results/code_scores'/(folder+'_'+f.name)
            check(score_path.exists(), 'missing_code_score', file=str(f))
            if score_path.exists():
                score=json.loads(score_path.read_text())
                check(score['source_sha256']==digest and score['method']==d['method'] and score['task']==d['doc_id'], 'score_provenance', file=str(f))
                solution=sanitize(targets[d['doc_id']]['prompt']+d['text'],entrypoint=targets[d['doc_id']]['entry_point'])
                check(solution==score['solution'], 'sanitized_solution', file=str(f))
                expected_correct=score['base']=='pass' and (d['task']=='humaneval' or score['plus']=='pass')
                check(score['correct']==expected_correct, 'code_boolean', file=str(f))
                row.update(score_path=str(score_path), old_correct=score['correct'])
        records.append(row)
counts=Counter((r['method'],r['task']) for r in records)
for key, count in counts.items():check(count==64, 'method_task_count', key=key, count=count)
check(len({(r['method'],r['index']) for r in records})==len(records), 'duplicate_case')
report=dict(records=records, counts={str(k):v for k,v in counts.items()}, issues=issues,
            source_checks='Official pinned MATH-500, cached GSM8K test and EvalPlus raw data; token decoding; score hashes and sanitization')
(P/'inventory.json').write_text(json.dumps(report,indent=2))
print(json.dumps(dict(records=len(records), counts=dict(Counter(r['method'] for r in records)), issues=issues),indent=2))
