"""Extended benchmark loaders, frozen manifest builders, and official deterministic scorers:
  1. aime24            :   30 items (HuggingFaceH4/aime_2024, MATH500 prompt, score_full exact math)
  2. aime25            :   30 items (math-ai/aime25, MATH500 prompt, score_full exact math)
  3. arc_c             : 1172 items (allenai/ai2_arc ARC-Challenge test, 5-shot CoT)
  4. bbh               : 6511 items (lukaemon/bbh all 27 subtasks, official 3-shot CoT, 27-task macro)
  5. longbench_v2      :  all items <=64K (THUDM/LongBench-v2, official 4-way MC)
  6. longbench_v1_full : 4709 items <=64K (local frozen LongBench v1 data.zip all 21 tasks, official scorer)
"""
import collections
import hashlib
import importlib.util
import json
import os
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path('/home/manager/A_liyanmin/Project/Loop transformer')
IP = ROOT / 'independent-prototypes'
EXP = ROOT / 'ouro_attention_pruning_40_source/experiments'
MODEL_DIR = IP / 'model'
HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / 'data_cache'
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_ROOT = HERE / 'results'
RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EXP / 'adaptive_a1_tau90_full'))
from score_full import correct as score_math_gsm_correct

ARC_C_5SHOT_COT = """Question: George wants to warm his hands quickly by rubbing them. Which skin surface will produce the most heat?
A. dry palms
B. wet palms
C. palms covered with oil
D. palms covered with lotion
Answer: Let's think step by step. Rubbing hands produces heat through friction. Wet palms, oil, and lotion all act as lubricants that reduce friction, whereas dry palms have the highest friction and therefore produce the most heat. So the answer is A.

Question: Which of the following statements best explains why magnets usually stick to a refrigerator door?
A. The refrigerator door is smooth.
B. The refrigerator door contains iron.
C. The refrigerator door is a good conductor.
D. The refrigerator door has electric wires in it.
Answer: Let's think step by step. Magnets are attracted to ferromagnetic materials such as iron, nickel, and cobalt. A refrigerator door is made of steel, which contains iron. So the answer is B.

Question: A fold observed in layers of sedimentary rock most likely resulted from the
A. cooling of flowing magma.
B. converging of crustal plates.
C. deposition of river sediments.
D. solution of carbonate minerals.
Answer: Let's think step by step. Sedimentary rock layers are originally deposited horizontally. When tectonic crustal plates converge, compressional forces push and bend the rock layers into folds. So the answer is B.

Question: Which of these do scientists offer as the most recent explanation as to why many plants and animals died out at the end of the Mesozoic era?
A. worldwide disease
B. global mountain building
C. rise of mammals that preyed upon plants and animals
D. impact of an asteroid created dust that blocked the sunlight
Answer: Let's think step by step. The end of the Mesozoic era marks the Cretaceous-Paleogene mass extinction, widely explained by a large asteroid impact that threw dust into the atmosphere and blocked sunlight, disrupting photosynthesis and food chains. So the answer is D.

Question: A boat is acted on by a river current flowing north and by wind blowing on its sails. The boat travels northeast. In which direction is the wind most likely applying force to the sails of the boat?
A. west
B. east
C. north
D. south
Answer: Let's think step by step. The river current pushes the boat north. Since the boat travels northeast (north plus east), the wind must be applying an eastward force. So the answer is B."""

LB2_TMPL_COT = (
    "Please read the following text and answer the question below.\n\n"
    "<text>\n{context}\n</text>\n\n"
    "What is the correct answer to this question: {question}\n"
    "Choices:\n"
    "(A) {A}\n(B) {B}\n(C) {C}\n(D) {D}\n\n"
    "Let's think step by step and then conclude with \"The correct answer is (X)\" where X is A, B, C, or D.\n"
    "Answer: Let's think step by step."
)

LB2_TMPL_DIRECT = (
    "Please read the following text and answer the question below.\n\n"
    "<text>\n{context}\n</text>\n\n"
    "What is the correct answer to this question: {question}\n"
    "Choices:\n"
    "(A) {A}\n(B) {B}\n(C) {C}\n(D) {D}\n\n"
    "The correct answer is ("
)

LB2_TMPL_CHAT = (
    "Please read the following text and answer the question below.\n\n"
    "<text>\n{context}\n</text>\n\n"
    "What is the correct answer to this question: {question}\n"
    "Choices:\n"
    "(A) {A}\n(B) {B}\n(C) {C}\n(D) {D}\n\n"
    "Format your response as follows: \"The correct answer is (insert answer here)\". Answer directly without explanation."
)

LB1_TASKS = [
    'narrativeqa', 'qasper', 'multifieldqa_en', 'multifieldqa_zh',
    'hotpotqa', '2wikimqa', 'musique', 'dureader',
    'gov_report', 'qmsum', 'multi_news', 'vcsum',
    'trec', 'triviaqa', 'samsum', 'lsht',
    'passage_count', 'passage_retrieval_en', 'passage_retrieval_zh',
    'lcc', 'repobench-p',
]


def _import_hf_datasets():
    """Import HuggingFace `datasets` without colliding with local `paper_eval/datasets.py`."""
    here_str = str(HERE)
    saved = [p for p in sys.path if os.path.abspath(p or '.') == os.path.abspath(here_str)]
    sys.path = [p for p in sys.path if os.path.abspath(p or '.') != os.path.abspath(here_str)]
    try:
        if 'datasets' in sys.modules and getattr(sys.modules['datasets'], '__file__', '').startswith(here_str):
            del sys.modules['datasets']
        import datasets as hf_datasets
        return hf_datasets
    finally:
        for p in reversed(saved):
            sys.path.insert(0, p)


def _get_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)


def build_manifest(name: str, force: bool = False, lb2_mode: str = 'cot') -> Path:
    """Build (if missing) and return path to frozen tokenized manifest JSON for an extended benchmark."""
    if name == 'longbench_v2':
        mpath = CACHE_DIR / f'manifest_longbench_v2_{lb2_mode}_64k.json'
    else:
        mpath = CACHE_DIR / f'manifest_{name}.json'
    if mpath.exists() and not force:
        return mpath

    tok = _get_tokenizer()
    items = []

    if name == 'aime24':
        hf_ds = _import_hf_datasets()
        ds = hf_ds.load_dataset('HuggingFaceH4/aime_2024', split='train')
        for i, ex in enumerate(ds):
            pr = (
                "Solve the following mathematics problem step by step. "
                "Put your final answer inside \\boxed{}.\n\n"
                f"Problem: {ex['problem']}\nSolution:"
            )
            ids = tok.encode(pr, add_special_tokens=False)
            items.append(dict(
                idx=i, doc_id=f"aime24_{ex['id']}", task='aime24', subtask='aime24',
                context_ids=ids, max_gen=4096, until=['\nProblem:', '\nQuestion:', '<|im_end|>'],
                gold=str(ex['answer']).strip(),
            ))

    elif name == 'aime25':
        hf_ds = _import_hf_datasets()
        ds = hf_ds.load_dataset('math-ai/aime25', split='test')
        for i, ex in enumerate(ds):
            pr = (
                "Solve the following mathematics problem step by step. "
                "Put your final answer inside \\boxed{}.\n\n"
                f"Problem: {ex['problem']}\nSolution:"
            )
            ids = tok.encode(pr, add_special_tokens=False)
            items.append(dict(
                idx=i, doc_id=f"aime25_{ex['id']}", task='aime25', subtask='aime25',
                context_ids=ids, max_gen=4096, until=['\nProblem:', '\nQuestion:', '<|im_end|>'],
                gold=str(ex['answer']).strip(),
            ))

    elif name == 'arc_c':
        hf_ds = _import_hf_datasets()
        ds = hf_ds.load_dataset('allenai/ai2_arc', 'ARC-Challenge', split='test')
        for i, ex in enumerate(ds):
            labels = list(ex['choices']['label'])
            texts = list(ex['choices']['text'])
            ch = '\n'.join(f'{l}. {t}' for l, t in zip(labels, texts))
            pr = f"{ARC_C_5SHOT_COT}\n\nQuestion: {ex['question']}\n{ch}\nAnswer: Let's think step by step."
            ids = tok.encode(pr, add_special_tokens=False)
            items.append(dict(
                idx=i, doc_id=str(ex['id']), task='arc_c', subtask='arc_c',
                context_ids=ids, max_gen=256, until=['\nQuestion:', '\n\nQuestion:', '<|im_end|>'],
                gold=str(ex['answerKey']).strip(), labels=labels,
            ))

    elif name == 'bbh':
        hf_ds = _import_hf_datasets()
        bbh_dir = CACHE_DIR / 'bbh_cot_prompts'
        cfgs = sorted(hf_ds.get_dataset_config_names('lukaemon/bbh'))
        assert len(cfgs) == 27, f'Expected 27 BBH configs, got {len(cfgs)}'
        idx = 0
        for c in cfgs:
            raw_txt = (bbh_dir / f'{c}.txt').read_text()
            body = raw_txt.split('-----\n', 1)[1].strip() if '-----\n' in raw_txt else raw_txt.strip()
            ds = hf_ds.load_dataset('lukaemon/bbh', c, split='test')
            for j, ex in enumerate(ds):
                pr = f"{body}\n\nQ: {ex['input']}\nA: Let's think step by step."
                ids = tok.encode(pr, add_special_tokens=False)
                items.append(dict(
                    idx=idx, doc_id=f'{c}_{j}', task='bbh', subtask=c,
                    context_ids=ids, max_gen=512, until=['\nQ:', '\n\nQ:', '<|im_end|>'],
                    gold=str(ex['target']).strip(),
                ))
                idx += 1

    elif name == 'longbench_v2':
        rows = json.loads((CACHE_DIR / 'longbench_v2_data.json').read_text())
        idx = 0
        for orig_i, r in enumerate(rows):
            if len(r['context']) > 500_000:
                continue
            if lb2_mode == 'chat_tail':
                u_msg = LB2_TMPL_CHAT.format(
                    context=r['context'], question=r['question'],
                    A=r['choice_A'], B=r['choice_B'], C=r['choice_C'], D=r['choice_D'],
                )
                pr = tok.apply_chat_template(
                    [{'role': 'user', 'content': u_msg}], tokenize=False, add_generation_prompt=True
                ) + "The correct answer is ("
                max_gen = 8
                tail_k = 2
            elif lb2_mode == 'direct_tail':
                pr = LB2_TMPL_DIRECT.format(
                    context=r['context'], question=r['question'],
                    A=r['choice_A'], B=r['choice_B'], C=r['choice_C'], D=r['choice_D'],
                )
                max_gen = 8
                tail_k = 2
            else:
                pr = LB2_TMPL_COT.format(
                    context=r['context'], question=r['question'],
                    A=r['choice_A'], B=r['choice_B'], C=r['choice_C'], D=r['choice_D'],
                )
                max_gen = 256
                tail_k = 0
            all_ids = tok.encode(pr, add_special_tokens=False)
            if len(all_ids) + max_gen <= 65536:
                ctx_ids = all_ids[:-tail_k] if tail_k > 0 else all_ids
                t_ids = all_ids[-tail_k:] if tail_k > 0 else []
                items.append(dict(
                    idx=idx, doc_id=str(r['_id']), orig_index=orig_i,
                    task='longbench_v2', subtask=r['domain'],
                    sub_domain=r['sub_domain'], difficulty=r['difficulty'], length_bucket=r['length'],
                    context_ids=ctx_ids, tail_ids=t_ids, max_gen=max_gen, until=['<|im_end|>'],
                    gold=str(r['answer']).strip().upper(),
                ))
                idx += 1

    elif name == 'longbench_v1_full':
        lb_root = IP / 'longbench'
        code = lb_root / 'upstream/LongBench'
        prompts = json.loads((code / 'config/dataset2prompt.json').read_text())
        limits = json.loads((code / 'config/dataset2maxlen.json').read_text())
        z = zipfile.ZipFile(lb_root / 'data.zip')
        idx = 0
        for task in LB1_TASKS:
            names = [n for n in z.namelist() if n.endswith('/' + task + '.jsonl') or n == task + '.jsonl']
            assert len(names) == 1, names
            rows = [json.loads(ln) for ln in z.read(names[0]).decode('utf-8').splitlines() if ln.strip()]
            mg = int(limits[task])
            for src_i, d in enumerate(rows):
                pr = prompts[task].format(**d)
                ids = tok.encode(pr, add_special_tokens=False)
                if len(ids) + mg <= 65536:
                    items.append(dict(
                        idx=idx, doc_id=str(d['_id']), source_index=src_i,
                        task='longbench_v1_full', subtask=task,
                        context_ids=ids, max_gen=mg, until=[],
                        answers=d['answers'], all_classes=d['all_classes'],
                    ))
                    idx += 1
    elif name == 'math_level5':
        hf_ds = _import_hf_datasets()
        from scorer_v2 import extract_answer
        cfgs = sorted(hf_ds.get_dataset_config_names('EleutherAI/hendrycks_math'))
        idx = 0
        for c in cfgs:
            ds = hf_ds.load_dataset('EleutherAI/hendrycks_math', c, split='test')
            for j, ex in enumerate(ds):
                if str(ex.get('level', '')).strip() not in ('Level 5', '5'):
                    continue
                gold = extract_answer(ex['solution'])
                assert gold is not None, f'Failed to extract boxed gold on {c}_{j}'
                pr = (
                    "Solve the following mathematics problem step by step. "
                    "Put your final answer inside \\boxed{}.\n\n"
                    f"Problem: {ex['problem']}\nSolution:"
                )
                ids = tok.encode(pr, add_special_tokens=False)
                items.append(dict(
                    idx=idx, doc_id=f'{c}_{j}', task='math_level5', subtask=ex.get('type', c),
                    context_ids=ids, max_gen=2048, until=['\nProblem:', '\nQuestion:', '<|im_end|>'],
                    gold=str(gold).strip(),
                ))
                idx += 1

    elif name in ('ruler16k_full', 'ruler32k_full'):
        band = '16k' if name == 'ruler16k_full' else '32k'
        docs = json.loads((IP / f'ruler/full{band}/manifest_full{band}.json').read_text())
        for i, d in enumerate(docs):
            items.append(dict(
                idx=i, doc_id=d['doc_id'], task=name, subtask=d['subtask'],
                context_ids=d['context_ids'],
                max_gen=int(d['generation_kwargs']['max_gen_toks']),
                until=list(d['generation_kwargs'].get('until', [])),
                answers=d['answers'],
            ))

    else:
        raise ValueError(f'Unknown extended dataset: {name}')

    tmp = mpath.with_suffix('.tmp')
    tmp.write_text(json.dumps(items, ensure_ascii=False))
    tmp.replace(mpath)
    return mpath


def load_extended_dataset(name: str, lb2_mode: str = 'cot') -> list[dict]:
    mpath = build_manifest(name, force=False, lb2_mode=lb2_mode)
    return json.loads(mpath.read_text())


def extract_arc_letter(text: str, valid_labels: list[str]) -> str | None:
    t = text.split('\nQuestion:', 1)[0]
    m = re.findall(r'(?:the answer is|answer\s*:)\s*\(?([A-E1-5])\)?', t, re.I)
    if m:
        c = m[-1].upper()
        if c in valid_labels:
            return c
    m2 = re.findall(r'\b([A-E1-5])\b', t)
    for c in reversed(m2):
        if c.upper() in valid_labels:
            return c.upper()
    return None


def extract_bbh_answer(subtask: str, text: str, target: str) -> str | None:
    t = text.split('\nQ:', 1)[0].strip()
    if not t:
        return None
    # Locate the answer clause after "(So )the answer is"
    m_all = list(re.finditer(r'(?:so\s+)?the\s+answer\s+is\s*:?\s*', t, re.I))
    clause = t[m_all[-1].end():].strip() if m_all else t.splitlines()[-1].strip()
    # Keep only first line of clause
    clause_line = clause.splitlines()[0].strip() if clause else ''

    # Category 1: Multiple-choice targets like "(A)", "(B)", ..., "(R)"
    if re.fullmatch(r'\([A-Z]\)', target):
        m = re.search(r'\(([A-Z])\)', clause_line)
        if m:
            return f'({m.group(1)})'
        m2 = re.match(r'^([A-Z])\b', clause_line)
        if m2:
            return f'({m2.group(1)})'
        m3 = re.findall(r'\(([A-Z])\)', t)
        if m3:
            return f'({m3[-1]})'
        return None

    # Category 2: Dyck languages (preserve bracket chars; strip only trailing period/quotes)
    if subtask == 'dyck_languages':
        ans = clause_line.rstrip('.').strip().strip('"\'`')
        # Normalize single spaces between bracket tokens
        brackets = re.findall(r'[\)\]\}\>]', ans)
        return ' '.join(brackets) if brackets else ans

    # Category 3: Integers (multistep_arithmetic_two, object_counting)
    if subtask in ('multistep_arithmetic_two', 'object_counting'):
        m = re.search(r'([+-]?\d[\d,]*)', clause_line)
        if not m:
            m_list = re.findall(r'([+-]?\d[\d,]*)', t)
            return m_list[-1].replace(',', '') if m_list else None
        return m.group(1).replace(',', '')

    # Category 4: Binary / categorical (True/False, Yes/No, valid/invalid)
    if target.lower() in ('true', 'false', 'yes', 'no', 'valid', 'invalid'):
        m = re.search(r'\b(true|false|yes|no|valid|invalid)\b', clause_line, re.I)
        if m:
            return m.group(1).lower()
        m_list = re.findall(r'\b(true|false|yes|no|valid|invalid)\b', t, re.I)
        return m_list[-1].lower() if m_list else None

    # Category 5: word_sorting (space-separated sequence of words)
    ans = clause_line.rstrip('.').strip()
    return ' '.join(ans.lower().split())


def bbh_is_correct(subtask: str, text: str, target: str) -> tuple[str | None, bool]:
    pred = extract_bbh_answer(subtask, text, target)
    if pred is None:
        return None, False
    if subtask in ('multistep_arithmetic_two', 'object_counting'):
        try:
            return pred, int(pred) == int(target)
        except ValueError:
            return pred, False
    if subtask == 'dyck_languages':
        return pred, ' '.join(pred.split()) == ' '.join(target.split())
    return pred, pred.strip().lower() == target.strip().lower()


def extract_lb2_answer(text: str) -> str | None:
    for pat in (
        r'The correct answer is\s*\(?([ABCD])\)?',
        r'the answer is\s*\(?([ABCD])\)?',
        r'correct answer\s*(?:is|:)\s*\(?([ABCD])\)?',
        r'Answer\s*:\s*\(?([ABCD])\)?',
        r'^\s*\(?([ABCD])\)?',
        r'\(([ABCD])\)',
        r'\b([ABCD])\b',
    ):
        m = re.findall(pat, text, re.I)
        if m:
            return m[-1].upper()
    return None


_LB_EVAL_MOD = None


def _get_longbench_eval():
    global _LB_EVAL_MOD
    if _LB_EVAL_MOD is None:
        lc = IP / 'long_context'
        lb = IP / 'longbench/upstream/LongBench'
        if str(lc / 'vendor') not in sys.path:
            sys.path.insert(0, str(lc / 'vendor'))
        if str(lb) not in sys.path:
            sys.path.insert(0, str(lb))
        spec = importlib.util.spec_from_file_location('official_longbench_eval', lb / 'eval.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _LB_EVAL_MOD = mod
    return _LB_EVAL_MOD


def score_extended_records(dataset_name: str, items: list[dict], records_by_idx: dict[int, dict]) -> dict:
    done = len(records_by_idx)
    total = len(items)
    if done == 0:
        return dict(done=0, total=total, score=None)

    if dataset_name in ('aime24', 'aime25', 'math_level5'):
        c = 0
        by_sub = collections.defaultdict(list)
        for it in items:
            rec = records_by_idx.get(it['idx'])
            if rec is None:
                continue
            _, ok = score_math_gsm_correct('math500', rec['text'], it['gold'])
            c += int(ok)
            by_sub[it['subtask']].append(int(ok))
        out = dict(done=done, total=total, correct=c, score=100.0 * c / done)
        if dataset_name == 'math_level5':
            out['subjects'] = {k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_sub.items())}
        return out

    if dataset_name == 'arc_c':
        c = 0
        for it in items:
            rec = records_by_idx.get(it['idx'])
            if rec is None:
                continue
            pred = extract_arc_letter(rec['text'], it['labels'])
            c += int(pred == it['gold'])
        return dict(done=done, total=total, correct=c, score=100.0 * c / done)

    if dataset_name == 'bbh':
        by_task = collections.defaultdict(list)
        tot_c = 0
        for it in items:
            rec = records_by_idx.get(it['idx'])
            if rec is None:
                continue
            _, ok = bbh_is_correct(it['subtask'], rec['text'], it['gold'])
            by_task[it['subtask']].append(int(ok))
            tot_c += int(ok)
        t_scores = {st: round(100.0 * sum(v) / len(v), 2) for st, v in sorted(by_task.items())}
        macro = sum(t_scores.values()) / len(t_scores) if t_scores else None
        micro = 100.0 * tot_c / done
        return dict(done=done, total=total, correct=tot_c, score=macro, micro_score=micro, tasks=t_scores)

    if dataset_name == 'longbench_v2':
        c = 0
        by_diff = collections.defaultdict(list)
        by_len = collections.defaultdict(list)
        by_dom = collections.defaultdict(list)
        for it in items:
            rec = records_by_idx.get(it['idx'])
            if rec is None:
                continue
            pred = extract_lb2_answer(rec['text'])
            ok = int(pred == it['gold'])
            c += ok
            by_diff[it['difficulty']].append(ok)
            by_len[it['length_bucket']].append(ok)
            by_dom[it['subtask']].append(ok)
        return dict(
            done=done, total=total, correct=c, score=100.0 * c / done,
            by_difficulty={k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_diff.items())},
            by_length={k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_len.items())},
            by_domain={k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_dom.items())},
        )

    if dataset_name == 'longbench_v1_full':
        le = _get_longbench_eval()
        by_task = collections.defaultdict(list)
        for it in items:
            rec = records_by_idx.get(it['idx'])
            if rec is None:
                continue
            st = it['subtask']
            pred = rec['text']
            if st in ('trec', 'triviaqa', 'samsum', 'lsht'):
                pred = pred.lstrip('\n').split('\n')[0]
            sc = max(le.dataset2metric[st](pred, g, all_classes=it['all_classes']) for g in it['answers']) * 100.0
            by_task[st].append(sc)
        t_scores = {st: round(sum(v) / len(v), 2) for st, v in sorted(by_task.items())}
        macro = sum(t_scores.values()) / len(t_scores) if t_scores else None
        return dict(done=done, total=total, score=macro, tasks=t_scores)

    if dataset_name in ('ruler16k_full', 'ruler32k_full'):
        import ast
        import yaml
        rdir = IP / 'ruler'
        config = yaml.safe_load((rdir / 'upstream/scripts/synthetic.yaml').read_text())
        spec = importlib.util.spec_from_file_location(
            'ruler_metrics', rdir / 'upstream/scripts/eval/synthetic/constants.py')
        metrics = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(metrics)
        tree = ast.parse((rdir / 'upstream/scripts/eval/evaluate.py').read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'postprocess_pred')
        ns = {'re': re}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), '<official RULER postprocess>', 'exec'), ns)
        postprocess = ns['postprocess_pred']
        by_task = collections.defaultdict(list)
        for it in items:
            rec = records_by_idx.get(it['idx'])
            if rec is None:
                continue
            st = it['subtask']
            pred = postprocess(rec['text'], config[st])
            by_task[st].append((pred, it['answers']))
        t_scores = {}
        for st in sorted(config):
            if by_task[st]:
                mfn = metrics.TASKS[config[st]['task']]['metric_fn']
                t_scores[st] = round(float(mfn([x[0] for x in by_task[st]], [x[1] for x in by_task[st]])), 2)
        macro = sum(t_scores.values()) / len(t_scores) if t_scores else None
        return dict(done=done, total=total, score=macro, tasks=t_scores)

    raise ValueError(dataset_name)
