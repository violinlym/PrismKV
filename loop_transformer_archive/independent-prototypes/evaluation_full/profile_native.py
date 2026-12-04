"""Native BF16 cross-loop substitutability; no quantization, no pruning."""
import json,sys,time,os,argparse
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from transformers.cache_utils import DynamicCache,DynamicLayer
P=Path(__file__).resolve().parent
@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int,required=True);a=ap.parse_args()
 torch.set_num_threads(2);torch.manual_seed(20261114)
 model=AutoModelForCausalLM.from_pretrained(P/'model',trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval()
 tok=AutoTokenizer.from_pretrained(P/'model',trust_remote_code=True,local_files_only=True)
 docs=json.loads((P/'pilot_manifest.json').read_text()); mod=sys.modules[type(model).__module__];original=mod.eager_attention_forward
 for i in range(a.worker,len(docs),8):
  out=P/'results/native_profiles'/f'{i:03d}.json';out.parent.mkdir(parents=True,exist_ok=True)
  if out.exists():continue
  obs={};calls=0
  def observe(module,q,k,v,mask,*args,**kwargs):
   nonlocal calls
   result=original(module,q,k,v,mask,*args,**kwargs)
   r,l=divmod(calls,24);calls+=1
   obs[r,l]=(q[0,:,-min(32,q.shape[-2]):].clone(), result[1][0,:,-min(32,q.shape[-2]):].float().clone())
   return result
  mod.eager_attention_forward=observe
  c=DynamicCache();c.layers=[DynamicLayer() for _ in range(96)]
  ids=tok.encode(docs[i]['context'],add_special_tokens=False);assert ids==docs[i]['context_ids']
  model(torch.tensor([ids],device='cuda'),past_key_values=c,use_cache=True,exit_at_step=3,use_weighted_exit=False,logits_to_keep=1)
  mod.eager_attention_forward=original;rows=[]
  for l in range(24):
   for name in ('keys','values'):
    x=torch.stack([getattr(c.layers[r*24+l],name)[0].float() for r in range(4)])
    # Pairwise version error per token. K uses actual sampled query projections;
    # V uses sampled attention mass. These are diagnostic proxies, not accuracy.
    cost=torch.zeros((4,4,x.shape[1],x.shape[2]),device='cuda')
    for r in range(4):
     q,p=obs[r,l];mass=p.mean(1)
     for s in range(4):
      delta=x[s]-x[r]
      if name=='keys':cost[r,s]=torch.einsum('hqd,hnd->hqn',q.float(),delta).square().mean(1)/128*mass
      else:cost[r,s]=delta.square().mean(-1)*mass
    shared=cost.sum(0)
    medoid=shared.argmin(0);best=shared.min(0).values
    last=shared[3]
    # Greedy second representative: token-local exact native version choice.
    first=cost.gather(1,medoid[None,None].expand(4,1,-1,-1)).squeeze(1)
    two=torch.stack([torch.minimum(first,cost[:,s]).sum(0) for s in range(4)]).min(0).values
    cosine=torch.nn.functional.cosine_similarity(x[:-1],x[-1:],dim=-1)
    rows.append(dict(layer=l,kind=name,last_cost=float(last.sum()),medoid_cost=float(best.sum()),second_gain=float((best-two).sum()),medoid_counts=torch.bincount(medoid.flatten(),minlength=4).tolist(),cosine_mean=float(cosine.mean()),cosine_p10=float(cosine.flatten().quantile(.1)),gain_quantiles=(best-two).flatten().quantile(torch.tensor([0.,.5,.9,.99,1.],device='cuda')).tolist()))
  out.write_text(json.dumps(dict(task=docs[i]['task'],doc_id=docs[i]['doc_id'],prompt_tokens=len(ids),rows=rows),indent=2));print(i,'done',flush=True)
  del c,obs;torch.cuda.empty_cache()
if __name__=='__main__':main()
