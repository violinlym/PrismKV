"""Paired Anchor Route KL at the same teacher-forced positions as Quest and FTS."""
import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache, DynamicLayer

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
EXPERIMENTS = BASE.parent / 'ouro_attention_pruning_40_source/experiments'
MANIFEST = EXPERIMENTS / 'anchor_route50_payload_full/manifest2197.json'
sys.path.insert(0, str(EXPERIMENTS/'anchor_route50_payload_full'))
from sparse_cache import F as FULL_BYTES_PER_TOKEN
from matched_cache import MatchedCache

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(BASE/'model', trust_remote_code=True,
        local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation='eager').cuda().eval()
    module = sys.modules[type(model).__module__]
    eager = module.eager_attention_forward
    docs = json.loads(MANIFEST.read_text())
    out = ROOT/'results'/('endpoint_smoke' if args.smoke else 'endpoint_formal')
    out.mkdir(parents=True, exist_ok=True)

    def forward(ids, cache, pos=None, attention=None):
        kwargs = {} if pos is None else dict(cache_position=pos, position_ids=pos[None],
                                             attention_mask={'full_attention':None})
        module.eager_attention_forward = attention or eager
        try:
            return model(ids, past_key_values=cache, use_cache=True, exit_at_step=3,
                         use_weighted_exit=False, logits_to_keep=1, **kwargs).logits
        finally:
            module.eager_attention_forward = eager

    def check(cache, length):
        assert cache.n == length
        assert cache.nbytes() <= cache.payload_cap

    with torch.inference_mode():
        for task, directory in [('gsm8k','cross_loop_error_expanded'),
                                ('math500','cross_loop_error_math500')]:
            paths = sorted((BASE/directory/'results/kl').glob('*.json'))
            assert len(paths) == 96
            for order, path in enumerate(paths[:1] if args.smoke else paths):
                if order % args.workers != args.worker:
                    continue
                dest = out/f'{task}_{path.name}'
                if dest.exists():
                    continue
                ref = json.loads(path.read_text())
                doc = docs[ref['index']]
                assert doc['task'] == task and doc['doc_id'] == ref['doc_id']
                flash = {}
                for mode in ('independent','continuous'):
                    source = BASE/'flashloop_eval/results'/f'kl_{mode}'/f'{task}_{path.name}'
                    flash[mode] = json.loads(source.read_text())
                    assert flash[mode]['doc_id'] == ref['doc_id']
                    for a,b in zip(flash[mode]['records'], ref['records'], strict=True):
                        assert all(a[k] == b[k] for k in ('token','position','step'))
                ids = doc['context_ids']
                n = len(ids)
                native = DynamicCache()
                native.layers = [DynamicLayer() for _ in range(96)]
                peak, mass = [], []
                def prefill(m,q,k,v,mask,*a,**kw):
                    output, weights = eager(m,q,k,v,mask,*a,**kw)
                    peak.append(weights.amax((0,1,2)))
                    mass.append(weights.sum(0).sum(1).float()/n)
                    return output, weights
                logits = forward(torch.tensor([ids],device='cuda'), native, attention=prefill)
                assert len(peak) == len(mass) == 96

                def build(length, cap):
                    stats = {divmod(i,24):{'mass':mass[i]*length,'peak':peak[i]}
                             for i in range(96)}
                    cache = MatchedCache(native, model, stats, cap)
                    check(cache, length)
                    return cache

                continuous = build(n, flash["continuous"]["records"][0]["history"]["payload_bytes"])
                rows = []
                steps = ref['records'][:3] if args.smoke else ref['records']
                for step in steps:
                    token, length = step['token'], step['position']
                    assert length == native.get_seq_length()
                    assert int(logits[0,-1].argmax()) == token
                    current = torch.tensor([[token]],device='cuda')
                    pos = torch.tensor([length],device='cuda')
                    independent = build(length, flash["independent"]["records"][step["step"]]["history"]["payload_bytes"])
                    observed = []
                    def observe(m,q,k,v,mask,*a,**kw):
                        output, weights = eager(m,q,k,v,mask,*a,**kw)
                        observed.append(weights[0,:,0].float())
                        return output, weights
                    logits = forward(current,native,pos,observe)
                    assert len(observed) == 96
                    base = F.log_softmax(logits[0,-1].float(),dim=-1)
                    row = dict(step=step['step'], token=token, position=length)
                    for mode, cache in [('independent',independent),('continuous',continuous)]:
                        check(cache,length)
                        comparator = flash[mode]['records'][step['step']]
                        assert cache.payload_cap == comparator['history']['payload_bytes']
                        output = forward(current,cache,pos,lambda *a,**kw:cache.attention(eager,*a,**kw))
                        logp = F.log_softmax(output[0,-1].float(),dim=-1)
                        kl = F.kl_div(logp,base,reduction='sum',log_target=True)
                        assert torch.isfinite(kl) and float(kl) >= -1e-6
                        row[mode] = dict(kl=float(kl.clamp_min(0)), flash_kl=comparator['kl'],
                            payload_bytes=cache.nbytes(), cap_bytes=cache.payload_cap,
                            full_bytes=comparator['history']['full_bytes'],
                            root_coverage=sum(cache.distribution()['roots_by_layer'])/(24*length))
                    for mode, cache in [('independent',independent),('continuous',continuous)]:
                        if mode == 'independent' and step is not steps[-1]:
                            continue
                        cap = flash[mode]['records'][step['step']]['after']['payload_bytes']
                        cache.payload_cap = cap
                        cache.finish()
                        check(cache,length+1)
                        if step is steps[-1]:
                            row[mode]['e2e'] = dict(payload_bytes=cache.nbytes(),
                                cap_bytes=cap, full_bytes=FULL_BYTES_PER_TOKEN*(length+1))
                    for i,a in enumerate(observed):
                        mass[i] = torch.cat((mass[i],mass[i].new_zeros((mass[i].shape[0],1))),dim=-1)+a
                        peak[i] = torch.maximum(torch.cat((peak[i],peak[i].new_zeros(1))),a.amax(0))
                    rows.append(row)
                    del independent
                tmp = dest.with_suffix('.tmp')
                tmp.write_text(json.dumps(dict(task=task,index=ref['index'],doc_id=ref['doc_id'],records=rows)))
                tmp.replace(dest)
                print(task, ref['index'], len(rows), flush=True)

if __name__ == '__main__':
    main()
