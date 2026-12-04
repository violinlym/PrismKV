"""Faithful two-pass accuracy evaluation. Expanded decoder workspace is not a capacity result."""
import sys,os,json
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from transformers.cache_utils import DynamicCache,DynamicLayer
here=Path(__file__).resolve().parent
exp=here.parents[1]/'ouro_attention_pruning_40_source/experiments/adaptive_a1_tau90_full'
sys.path.insert(0,str(exp))
from score_full import correct
rank=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
torch.set_num_threads(1)
docs=json.loads((exp/'manifest1819.json').read_text())
out=here/'evaluation'
out.mkdir(exist_ok=True)
model=AutoModelForCausalLM.from_pretrained(here.parent/'model',trust_remote_code=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval()
tok=AutoTokenizer.from_pretrained(here.parent/'model',trust_remote_code=True)
weights=torch.load(here/'best.pt',map_location='cuda',weights_only=True)
means={key:pair[0].cuda() for key,pair in torch.load(here/'svd.pt',weights_only=True).items()}
weights={key:w.bfloat16() for key,w in weights.items()}
capture={};forced=None
def hook(key):
    def grab(m,args,out):
        if forced is None:capture.setdefault(key,[]).append(out)
        else:return forced[key].pop(0)
    return grab
for l,layer in enumerate(model.model.layers):
    for k in ('k','v'):getattr(layer.self_attn,k+'_proj').register_forward_hook(hook((l,k)))
def cache():
    c=DynamicCache()
    c.layers=[DynamicLayer() for _ in range(96)]
    return c
@torch.inference_mode()
def predict(doc):
    global forced
    native,student=cache(),cache()
    x=torch.tensor([doc['context_ids']],device='cuda')
    generated=[]
    for step in range(doc['generation_kwargs']['max_gen_toks']):
        args=dict(use_cache=True,exit_at_step=3,use_weighted_exit=False,logits_to_keep=1)
        capture.clear();forced=None
        model(x,past_key_values=native,**args)
        forced={}
        for key,vs in capture.items():
            z=torch.stack(vs,-2).reshape(-1,4,16,128).permute(2,0,1,3).reshape(16,-1,512)
            name='%d%s'%key
            mu=means[key][:,None]
            enc=(z-mu).bfloat16()@weights[name+'down']
            assert enc.numel()==16*x.numel()*(96 if key[1]=='k' else 160)
            rec=(enc@weights[name+'up'].transpose(1,2)).float()+mu
            forced[key]=list(rec.bfloat16().reshape(16,-1,4,128).permute(2,1,0,3).reshape(4,1,-1,2048).unbind())
        x=model(x,past_key_values=student,**args).logits[:,-1].argmax(-1,keepdim=True)
        v=x.item();generated.append(v)
        text=tok.decode(generated,skip_special_tokens=False)
        eos=model.generation_config.eos_token_id
        if v in (eos if isinstance(eos,list) else [eos]) or any(s in text for s in doc['generation_kwargs']['until']):break
    return tok.decode(generated,skip_special_tokens=True)
for i in range(rank,len(docs),8):
    doc=docs[i];p=out/f'{i:04d}.json'
    if p.exists():continue
    text=predict(doc)
    answer,passed=correct(doc['task'],text,doc['gold'],doc)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(index=i,task=doc['task'],doc_id=doc['doc_id'],text=text,answer=str(answer),correct=bool(passed))))
    tmp.replace(p)
