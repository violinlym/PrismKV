"""Full GSM8K/MATH500/MBPP+ generation at 50% payload with new A1 thresholds."""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache, DynamicLayer

from adaptive_cache import AdaptiveCache
from flash_trace import logical_trace
from sparse_cache import SparseCache as FixedCache, F, SLOT


HERE = Path(__file__).resolve().parent
MODEL = Path('/home/manager/A_liyanmin/Project/Loop transformer/independent-prototypes/model')
SEED = 20261119
FLASH = HERE.parent.parent.parent / 'independent-prototypes/flashloop_eval/results/formal'
TASK_METHODS = {'gsm8k': 'tau99', 'math500': 'tau100'}
METHODS = {
    'tau99': type('AdaptiveTau99', (AdaptiveCache,), {'tau': 0.99}),
    'tau100': type('AdaptiveTau100', (AdaptiveCache,), {'tau': 1.0}),
}


def root_counts(cache):
    return [int(((m[0] & 8) != 0).sum().item()) for m in cache.mask]


def attention_coverage(cache, mass):
    return [float((mass[l][(cache.mask[l][0] & 8) != 0].sum() / mass[l].sum()).item())
            for l in range(24)]


def allocation(cache):
    roots = root_counts(cache)
    payload = cache.nbytes()
    total_slots = payload // SLOT
    extra = total_slots - 2 * sum(roots)
    if extra < 0 or total_slots * SLOT != payload:
        raise AssertionError('Invalid K/V slot accounting')
    by_kind = cache.distribution()['versions_by_layer_kind']
    extra_by_layer_kind = [[int(by_kind[l][k]-roots[l]) for k in range(2)] for l in range(24)]
    if sum(sum(x) for x in extra_by_layer_kind) != extra:
        raise AssertionError('A2 slot accounting mismatch')
    return dict(roots_by_layer=roots, root_slots=sum(roots), extra_kv_version_slots=extra,
                extra_by_layer_kind=extra_by_layer_kind, payload_bytes=payload,
                payload_fraction=payload/(F*cache.n), metadata_bytes=cache.metadata_bytes())


@torch.inference_mode()
def run_method(model, tokenizer, module, original, native, prefill_logits,
               stats, doc, index, method, smoke=False):
    klass = METHODS[method]
    ref = json.loads((FLASH/f'{index:04d}.json').read_text())
    assert (ref['manifest_index'], ref['task'], ref['doc_id']) == (index, doc['task'], doc['doc_id'])
    assert ref['prompt_tokens'] == len(doc['context_ids'])
    trace = list(logical_trace(ref))
    assert all(point['full_bytes'] == F * (ref['prompt_tokens'] + step)
               for step,point in enumerate(trace))
    flash_endpoints = (trace[0]['payload_bytes'], trace[-1]['payload_bytes'], trace[-1]['full_bytes'])
    cache = klass(native, model, {}, dict(stats), {}, method, flash_endpoints)
    n = len(doc['context_ids'])
    mass = [sum(stats[r,l]['coverage_mass'].double() for r in range(4)) for l in range(24)]
    before = allocation(cache)
    before['historical_attention_mass_coverage_by_layer'] = attention_coverage(cache,mass)
    budget_trace = [[cache.nbytes(), cache.payload_cap(cache.n)]]
    generated = []
    logits = prefill_logits
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos,list) else [eos])
    limit = 6 if smoke else doc['generation_kwargs']['max_gen_toks']
    reason = 'length'
    start = time.monotonic()
    try:
        module.eager_attention_forward = lambda *args,**kw: cache.attention(original,*args,**kw)
        for step in range(limit):
            token = int(logits[0,-1].argmax())
            generated.append(token)
            if token in eos:
                reason = 'eos'
                break
            text = tokenizer.decode(generated,skip_special_tokens=False)
            if any(stop in text for stop in doc['generation_kwargs']['until']):
                reason = 'stop'
                break
            if step+1 < limit:
                logits = model(torch.tensor([[token]],device='cuda'),past_key_values=cache,
                               use_cache=True,exit_at_step=3,use_weighted_exit=False,
                               logits_to_keep=1).logits
                if smoke:
                    for layer in range(24):
                        dead = (cache.mask[layer][0]&8)==0
                        for loop in range(4):
                            if bool((cache.observed[loop,layer][:,:cache.n][:,dead]!=0).any()):
                                raise AssertionError('Deleted token received attention')
                cache.finish()
                budget_trace.append([cache.nbytes(), cache.payload_cap(cache.n)])
                if smoke:
                    recent = __import__('math').ceil(.2*cache.n)
                    for layer in range(24):
                        if not bool(((cache.mask[layer][0,-recent:]&8)!=0).all()):
                            raise AssertionError('Recent token not protected')
    finally:
        module.eager_attention_forward = original
    after = allocation(cache)
    target = cache.payload_cap(cache.n)
    if after['payload_bytes'] > target:
        raise AssertionError('Task-specific KV payload cap violated')
    record = dict(method=method,task=doc['task'],doc_id=doc['doc_id'],manifest_index=index,
                  generated_ids=generated,text=tokenizer.decode(generated,skip_special_tokens=True),
                  stop_reason=reason,generated_tokens=len(generated),decode_seconds=time.monotonic()-start,
                  prompt_tokens=n,initial=before,final=after,
                  initial_full_bytes=F*n,final_full_bytes=F*cache.n,
                  written_payload_and_cap_trace=budget_trace,
                  flashloop_final_full_bytes=trace[-1]['full_bytes'],
                  flashloop_final_payload_bytes=trace[-1]['payload_bytes'],
                  budget_violation_count=0,root_resurrection_count=getattr(cache,'root_resurrections',0),
                  coverage_violation_layer_steps=getattr(cache,'coverage_violations',None),
                  minimum_observed_coverage=getattr(cache,'coverage_min',None),
                  coverage_selection_steps=getattr(cache,'coverage_steps',None))
    del cache
    return record


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',type=Path,default=MODEL)
    parser.add_argument('--worker',type=int,default=0)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--task',choices=('all',*TASK_METHODS),default='all')
    args=parser.parse_args()
    if not (0<=args.worker<args.workers):parser.error('Invalid worker partition')
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    model=AutoModelForCausalLM.from_pretrained(args.model,trust_remote_code=True,local_files_only=True,
                                               torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval()
    tokenizer=AutoTokenizer.from_pretrained(args.model,trust_remote_code=True,local_files_only=True)
    docs=json.loads((HERE/'manifest2197.json').read_text())
    if len(docs)!=2197:
        raise AssertionError('Full manifest must contain 2197 prompts')
    module=sys.modules[type(model).__module__]
    original=module.eager_attention_forward
    out=HERE/'results'/('smoke' if args.smoke else 'formal')
    out.mkdir(parents=True,exist_ok=True)
    sources={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
             for name in ('base_cache.py','sparse_cache.py','route_gain.py','adaptive_cache.py','run_full.py','manifest2197.json','fast_route_gain.py','flash_trace.py','route_gain.cpp','libroute_gain.so')}
    indices=([next(i for i, doc in enumerate(docs) if doc['task']==task)
              for task in TASK_METHODS if args.task in ('all',task)]
             if args.smoke else list(range(len(docs))))
    if not args.smoke:
        random.Random(SEED).shuffle(indices)
    for index in indices:
        doc=docs[index]
        if doc['task'] not in TASK_METHODS or index%args.workers!=args.worker or (args.task!='all' and doc['task']!=args.task):continue
        methods = (TASK_METHODS[doc['task']],)
        needed = [method for method in methods if not (out/f'{index:04d}_{method}.json').exists()]
        if not needed:continue
        ids=doc['context_ids']
        if ids!=tokenizer.encode(doc['context'],add_special_tokens=False):
            raise AssertionError(f'Tokenizer mismatch at {index}')
        stats={}
        calls=[0]
        def observe(attn_module,query,key,value,mask,*aa,**kw):
            result,weights=original(attn_module,query,key,value,mask,*aa,**kw)
            loop,layer=divmod(calls[0],24)
            calls[0]+=1
            if loop>=4 or layer!=attn_module.layer_idx:raise AssertionError('Prefill call order')
            stats[loop,layer]={'peak':weights.amax((0,1,2)).detach().clone(),
                               'mass':weights.sum(0).sum(1).detach().clone(),
                               'coverage_mass':(weights.float().sum((0,1,2)) /
                                                (weights.shape[1]*weights.shape[2]*4)).detach().clone()}
            return result,weights
        native=DynamicCache()
        native.layers=[DynamicLayer() for _ in range(96)]
        try:
            module.eager_attention_forward=observe
            prefill_logits=model(torch.tensor([ids],device='cuda'),past_key_values=native,
                                 use_cache=True,exit_at_step=3,use_weighted_exit=False,
                                 logits_to_keep=1).logits
        finally:
            module.eager_attention_forward=original
        if calls[0]!=96 or any(layer.get_seq_length()!=len(ids) for layer in native.layers):
            raise AssertionError('Incomplete Full KV prefill')
        for method in needed:
            torch.cuda.reset_peak_memory_stats()
            record=run_method(model,tokenizer,module,original,native,prefill_logits,stats,doc,index,method,args.smoke)
            record['source_hashes']=sources
            record['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
            path=out/f'{index:04d}_{method}.json'
            temporary=path.with_suffix(f'.{os.getpid()}.tmp')
            temporary.write_text(json.dumps(record,ensure_ascii=False))
            temporary.replace(path)
            print(index,method,record['generated_tokens'],round(record['decode_seconds'],1),flush=True)
        del native,stats,prefill_logits
        torch.cuda.empty_cache()


if __name__=='__main__':main()
