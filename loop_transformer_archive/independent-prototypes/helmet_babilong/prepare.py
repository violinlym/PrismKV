"""Build matched 16K and 32K manifests without dropping evidence."""
import json
from pathlib import Path
import random
import sys

from transformers import AutoTokenizer
from babi_official.prompts import DEFAULT_PROMPTS, get_formatted_input

ROOT = Path(__file__).resolve().parent
tokenizer = AutoTokenizer.from_pretrained(ROOT.parent / 'model', local_files_only=True,
                                          trust_remote_code=True)

def record(dataset, task, index, band, prompt, answers, max_tokens, **extra):
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if not (band * .7 <= len(ids) <= band * 1.3):
        return None
    return dict(task=dataset, subtask=task, doc_id=f'{task}-{index}', length_band=band,
                context=prompt, context_ids=ids, answers=answers, **extra,
                generation_kwargs=dict(max_gen_toks=max_tokens, until=[]))

def downloaded_rows(source):
    """Read complete rows from the official JSON array as it downloads."""
    text = source.read_bytes().decode('utf-8', errors='ignore')
    if not text.startswith('['):
        raise ValueError(f'{source}: expected JSON array')
    decoder = json.JSONDecoder()
    offset = 1
    while offset < len(text):
        while offset < len(text) and text[offset] in ', \t\r\n':
            offset += 1
        if offset == len(text) or text[offset] == ']':
            return
        try:
            row, offset = decoder.raw_decode(text, offset)
        except json.JSONDecodeError:
            return
        yield row

def babilong(band):
    rows = []
    for number in range(1, 6):
        task = f'qa{number}'
        source = ROOT / 'upstream' / f'{task}_{band//1024}k.json'
        selected = []
        for i, item in enumerate(downloaded_rows(source)):
            question = item['question']
            prompt = get_formatted_input(item['input'], question, **DEFAULT_PROMPTS[task])
            row = record('babilong', task, i, band, prompt, item['target'], 32, question=question)
            if row:
                selected.append(row)
            if len(selected) == 10:
                break
        if len(selected) != 10:
            raise ValueError(f'{source}: only {len(selected)} examples near target length')
        rows.extend(selected)
    return rows

def helmet(band):
    count = {16384: 220, 32768: 440}[band]
    source = ROOT / 'upstream' / 'data' / 'json_kv' / f'test_k{count}_dep6.jsonl'
    examples = [json.loads(line) for line in source.read_text().splitlines() if line]
    order = list(range(len(examples)))
    random.Random(42).shuffle(order)
    rows = []
    for i in order:
        item = examples[i]
        demos = '\n\n'.join(f'Key: {key}\nCorresponding value: {value}'
                            for key, value in item['demos'][:2])
        prompt = (f'{item["context"]}\n\nExtract the value corresponding to the specified key '
                  f'in the JSON object below.\n\n{demos}\n\nKey: {item["question"]}'
                  '\nCorresponding value:')
        row = record('helmet', 'json_kv', i, band, prompt, item['answer'], 100)
        if row:
            rows.append(row)
        if len(rows) == 32:
            break
    if len(rows) != 32:
        raise ValueError(f'{source}: only {len(rows)} examples near target length')
    return rows

name = sys.argv[1]
prepare = {'helmet': helmet, 'babilong': babilong}[name]
for band in (16384, 32768):
    rows = prepare(band)
    path = ROOT / 'manifests' / f'{name}_{band//1024}k.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(rows, ensure_ascii=False))
    temp.replace(path)
    lengths = [len(row['context_ids']) for row in rows]
    print(name, band, len(rows), min(lengths), max(lengths), flush=True)
