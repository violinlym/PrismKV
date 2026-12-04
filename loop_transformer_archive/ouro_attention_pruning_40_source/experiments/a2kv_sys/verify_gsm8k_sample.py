"""Fast GSM8K accuracy regression check: A2KV-50% (W=32) & A2KV-75% (W=32) vs saved prototype answers."""
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from a2kv_engine import A2KVOuroEngine

ROOT = Path('/home/manager/A_liyanmin/Project/Loop transformer')
MODEL = ROOT / 'independent-prototypes/model'
EXP50 = ROOT / 'ouro_attention_pruning_40_source/experiments/anchor_route50_payload_full'
sys.path.insert(0, str(ROOT / 'ouro_attention_pruning_40_source/experiments/adaptive_a1_tau90_full'))
from score_full import correct


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa'
    ).cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True, local_files_only=True)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    docs = json.loads((EXP50 / 'manifest2197.json').read_text())
    gsm_indices = [i for i, d in enumerate(docs) if d['task'] == 'gsm8k'][:32]
    proto_per = json.loads((EXP50 / 'per_sample.json').read_text())['gsm8k']
    proto_by_id = {r['doc_id']: r['correct'] for r in proto_per}

    proto_ok = 0
    a2_50_ok = 0
    a2_75_ok = 0
    total_toks = 0
    t_start = time.perf_counter()

    for idx in gsm_indices:
        doc = docs[idx]
        proto_ok += int(proto_by_id[doc['doc_id']])
        ids = torch.tensor([doc['context_ids']], device='cuda')
        max_gen = doc['generation_kwargs']['max_gen_toks']
        until = doc['generation_kwargs']['until']

        for mode in ('50', '75'):
            eng = A2KVOuroEngine(
                model, batch_size=1, max_len=ids.shape[1] + max_gen + 4,
                budget_ratio=0.50 if mode == '50' else 0.25,
                adaptive_tau=None if mode == '50' else 0.95,
                compress_interval=32, use_cuda_graph=True,
            )
            lg = eng.prefill(ids)
            tok = lg[:, -1].argmax(-1, keepdim=True)
            gen = []
            for step in range(max_gen):
                tid = int(tok.item())
                gen.append(tid)
                if tid in eos:
                    break
                txt = tokenizer.decode(gen, skip_special_tokens=False)
                if any(u in txt for u in until):
                    break
                if step + 1 < max_gen:
                    lg = eng.decode_step(tok)
                    tok = lg[:, -1].argmax(-1, keepdim=True)
            total_toks += len(gen)
            text = tokenizer.decode(gen, skip_special_tokens=True)
            _, passed = correct('gsm8k', text, doc['gold'], doc)
            if mode == '50':
                a2_50_ok += int(bool(passed))
            else:
                a2_75_ok += int(bool(passed))
            del eng

    elapsed = time.perf_counter() - t_start
    print(f'GSM8K 32-item Regression (elapsed={elapsed:.1f}s, {total_toks/elapsed:.1f} avg tok/s incl prefill+graph):', flush=True)
    print(f'  Proto Anchor50 (saved official): {proto_ok}/32 ({proto_ok/32*100:.1f}%)', flush=True)
    print(f'  A2KV-50% Opt (W=32, Graph):      {a2_50_ok}/32 ({a2_50_ok/32*100:.1f}%)', flush=True)
    print(f'  A2KV-75% Opt (W=32, Graph):      {a2_75_ok}/32 ({a2_75_ok/32*100:.1f}%)', flush=True)


if __name__ == '__main__':
    main()
