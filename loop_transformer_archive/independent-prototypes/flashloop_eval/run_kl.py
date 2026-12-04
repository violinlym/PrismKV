"""Official FlashLoop continuous decode KL on matched Full KV trajectories."""
import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache, DynamicLayer

from run import ROOT, MANIFEST, FlashLoopConfig, FlashLoopEngine, measure

BASE = ROOT.parent
REFS = {'gsm8k':'cross_loop_error_expanded', 'math500':'cross_loop_error_math500'}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    model_path = BASE/'model'
    full = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True,
        local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation='eager').cuda().eval()
    engine = FlashLoopEngine.from_pretrained(str(model_path), config=FlashLoopConfig(kv_reader_backend='triton_row'))
    cfg = full.config
    dense = cfg.total_ut_steps * cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * cfg.head_dim * 2
    docs = json.loads(MANIFEST.read_text())
    out = ROOT/'results'/('kl_smoke' if args.smoke else 'kl_continuous')
    out.mkdir(parents=True, exist_ok=True)

    def full_forward(ids, cache, position=None):
        kwargs = {} if position is None else dict(cache_position=position,
                    position_ids=position[None], attention_mask={'full_attention':None})
        return full(ids, past_key_values=cache, use_cache=True, exit_at_step=3,
                    use_weighted_exit=False, logits_to_keep=1, **kwargs).logits[0,-1].float()

    with torch.inference_mode():
        for task, folder in REFS.items():
            paths = sorted((BASE/folder/'results/continuous_all_steps').glob('*.json'))
            assert len(paths)==96
            for order,path in enumerate(paths[:1] if args.smoke else paths):
                if order % args.workers != args.worker:
                    continue
                dest = out/f'{task}_{path.name}'
                if dest.exists():
                    continue
                reference = json.loads(path.read_text())
                doc = docs[reference['index']]
                assert (doc['task'],doc['doc_id']) == (task,reference['doc_id'])
                ids = torch.tensor([doc['context_ids']],device='cuda')
                native = DynamicCache()
                native.layers = [DynamicLayer() for _ in range(cfg.total_ut_steps*cfg.num_hidden_layers)]
                full_logits = full_forward(ids,native)
                engine.reset()
                engine.prefill(ids)
                initial = measure(engine.state,dense)
                rows = []
                positions = reference['records'][:3] if args.smoke else reference['records']
                for step in positions:
                    token, position = step['token'], step['position']
                    assert token == int(full_logits.argmax())
                    assert native.get_seq_length() == engine.state.next_position == position
                    history = measure(engine.state,dense)
                    token_ids = torch.tensor([[token]],device='cuda')
                    pos = torch.tensor([position],device='cuda')
                    full_logits = full_forward(token_ids,native,pos)
                    flash_logits = engine.decode(token_ids).logits.reshape(-1).float()
                    p = F.log_softmax(full_logits,dim=-1)
                    q = F.log_softmax(flash_logits,dim=-1)
                    kl = F.kl_div(q,p,log_target=True,reduction='sum')
                    assert torch.isfinite(kl) and float(kl)>=-1e-6
                    rows.append(dict(position=position, token=token, step=step['step'],
                                     kl=float(kl.clamp_min(0)), top1=bool(p.argmax()==q.argmax()),
                                     history=history, after=measure(engine.state,dense)))
                tmp = dest.with_suffix('.tmp')
                tmp.write_text(json.dumps(dict(task=task,index=reference['index'],
                     doc_id=doc['doc_id'],prefill=initial,records=rows)))
                tmp.replace(dest)
                print(task,reference['index'],len(rows),flush=True)
                engine.reset()

if __name__=='__main__':
    main()
