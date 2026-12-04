"""Counterfactual independent FlashLoop probe from native Full KV history."""
import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache, DynamicLayer

from run import ROOT, MANIFEST, FlashLoopConfig, FlashLoopEngine, measure

from flashloop.cache import CrossLoopKVCache, CrossLoopKVLayerBuilder
from flashloop.engine import EngineState, _hidden_delta_score
from flashloop.selection import select_prefill_tokens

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
    out = ROOT/'results'/('kl_independent_smoke' if args.smoke else 'kl_independent')
    out.mkdir(parents=True, exist_ok=True)

    def full_forward(ids, cache, position=None):
        kwargs = {} if position is None else dict(cache_position=position,
                    position_ids=position[None], attention_mask={'full_attention':None})
        return full(ids, past_key_values=cache, use_cache=True, exit_at_step=3,
                    use_weighted_exit=False, logits_to_keep=1, **kwargs).logits[0,-1].float()

    def rebuild(native, prompt_masks, position):
        prompt_length = prompt_masks[0].shape[-1]
        suffix = torch.ones((1, position-prompt_length), device='cuda', dtype=torch.bool)
        masks = tuple(torch.cat((mask, suffix), dim=1) for mask in prompt_masks)
        indices = tuple(torch.nonzero(mask[0], as_tuple=False).flatten() for mask in masks)
        physical = CrossLoopKVCache(num_layers=cfg.num_hidden_layers)
        for l in range(cfg.num_hidden_layers):
            a,b,c,d = [native.layers[r*cfg.num_hidden_layers+l] for r in range(4)]
            builder = CrossLoopKVLayerBuilder.from_loop1(a.keys,a.values,
                group_size=engine.config.group_size, residual_length=engine.config.residual_length,
                reader_backend=engine.config.kv_reader_backend)
            builder.add_loop2(b.keys,b.values)
            i3,i4 = indices
            physical.set_layer(l,builder.finalize(
                loop3_positions=i3.to(torch.int32),loop3_keys=c.keys.index_select(2,i3),
                loop3_values=c.values.index_select(2,i3),
                loop4_positions=i4.to(torch.int32),loop4_keys=d.keys.index_select(2,i4),
                loop4_values=d.values.index_select(2,i4)))
        engine._state = EngineState(cache=physical,next_position=position,
            mask_loop3=masks[0],mask_loop4=masks[1],prefill_receipts=())

    with torch.inference_mode():
        for task, folder in REFS.items():
            paths = sorted((BASE/folder/'results/kl').glob('*.json'))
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
                h = []
                hook = full.model.norm.register_forward_hook(lambda _m,_x,y: h.append(y.detach()))
                try:
                    full_logits = full_forward(ids,native)
                finally:
                    hook.remove()
                assert len(h) == 4
                fraction3,fraction4 = engine.config.effective_prefill_fractions
                mask3 = select_prefill_tokens(_hidden_delta_score(h[1],h[0]),fraction=fraction3)
                mask4 = select_prefill_tokens(_hidden_delta_score(h[2],h[1]),fraction=fraction4,eligible=mask3)
                del h
                rows = []
                positions = reference['records'][:3] if args.smoke else reference['records']
                for step in positions:
                    token, position = step['token'], step['position']
                    assert token == int(full_logits.argmax())
                    assert native.get_seq_length() == position
                    engine.reset()
                    rebuild(native, (mask3, mask4), position)
                    assert engine.state.next_position == position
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
                     doc_id=doc['doc_id'],records=rows)))
                tmp.replace(dest)
                print(task,reference['index'],len(rows),flush=True)
                engine.reset()

if __name__=='__main__':
    main()
