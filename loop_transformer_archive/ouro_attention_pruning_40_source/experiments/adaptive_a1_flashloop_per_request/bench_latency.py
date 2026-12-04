"""Paired batch-one latency of the native and adaptive inference paths."""
import csv
import time
from run_full import (torch, sys, json, HERE, MODEL, FLASH, TASK_METHODS, METHODS,
                      AutoModelForCausalLM, DynamicCache, DynamicLayer, logical_trace)

def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    model = AutoModelForCausalLM.from_pretrained(MODEL, trust_remote_code=True,
        local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation='eager').cuda().eval()
    mod = sys.modules[type(model).__module__]
    orig = mod.eager_attention_forward
    docs = json.loads((HERE/'manifest2197.json').read_text())
    opts = dict(use_cache=True, exit_at_step=3, use_weighted_exit=False, logits_to_keep=1)
    with (HERE/'latency_bs1.csv').open('w') as file:
        writer = csv.writer(file)
        writer.writerow(['task','index','prompt','method','prefill_setup_s','decode16_s'])
        for task in TASK_METHODS:
            indices = [i for i,d in enumerate(docs) if d['task']==task]
            indices.sort(key=lambda i:len(docs[i]['context_ids']))
            for rep, frac in enumerate([.5,.25,.5,.75]):
                idx = indices[int(frac*len(indices))]
                ids = torch.tensor([docs[idx]['context_ids']], device='cuda')
                trace = list(logical_trace(json.loads((FLASH/f'{idx:04d}.json').read_text())))
                ep = (trace[0]['payload_bytes'],trace[-1]['payload_bytes'],trace[-1]['full_bytes'])
                for method in (['adaptive','full'] if rep%2 else ['full','adaptive']):
                    stats = {}
                    def observe(attn,q,k,v,mask,*a,**kw):
                        out,w = orig(attn,q,k,v,mask,*a,**kw)
                        stats[divmod(len(stats),24)] = dict(peak=w.amax((0,1,2)).detach().clone(),
                            mass=w.sum(0).sum(1).detach().clone(),
                            coverage_mass=(w.float().sum((0,1,2))/(w.shape[1]*w.shape[2]*4)).detach().clone())
                        return out,w
                    start = stamp()
                    cache = DynamicCache()
                    cache.layers = [DynamicLayer() for _ in range(96)]
                    mod.eager_attention_forward = observe if method=='adaptive' else orig
                    tok = model(ids,past_key_values=cache,**opts).logits[:,-1].argmax(-1,keepdim=True)
                    if method=='adaptive':
                        name = TASK_METHODS[task]
                        cache = METHODS[name](cache,model,{},stats,{},name,ep)
                        mod.eager_attention_forward = lambda *a,**kw:cache.attention(orig,*a,**kw)
                    middle = stamp()
                    for _ in range(16):
                        tok = model(tok,past_key_values=cache,**opts).logits[:,-1].argmax(-1,keepdim=True)
                        if method=='adaptive':
                            cache.finish()
                    end = stamp()
                    mod.eager_attention_forward = orig
                    if rep:
                        writer.writerow([task,idx,ids.shape[1],method,middle-start,end-middle])
                        file.flush()
                    del cache, stats
if __name__=='__main__':
    main()
