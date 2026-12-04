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
 for i in [a.worker//2]:
  out=P/'results/spectrum'/f'{i:03d}_{a.worker%2}.json';out.parent.mkdir(parents=True,exist_ok=True)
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
   name=['keys','values'][a.worker%2]
   x=torch.stack([getattr(c.layers[r*24+l],name)[0].float() for r in range(4)])
   for mode,z in [('all_versions',x),('loop_differences',x[:3]-x[3:])]:
    z=z.permute(1,0,2,3).flatten(1,2)
    z=z-z.mean(1,keepdim=True)
    cov=z.transpose(1,2)@z
    eig=torch.linalg.eigvalsh(cov).clamp_min(0).flip(-1)
    cumulative=eig.cumsum(-1)/(eig.sum(-1,keepdim=True)+1e-12)
    rows.append(dict(layer=l,kind=name,mode=mode,energy_rank16=float(cumulative[:,15].mean()),energy_rank32=float(cumulative[:,31].mean()),energy_rank64=float(cumulative[:,63].mean()),rank99=((cumulative<.99).sum(-1)+1).tolist()))
  out.write_text(json.dumps(dict(task=docs[i]['task'],doc_id=docs[i]['doc_id'],prompt_tokens=len(ids),rows=rows),indent=2));print(i,'done',flush=True)
  del c,obs;torch.cuda.empty_cache()
if __name__=='__main__':main()
