"""Native BF16 cross-loop substitutability; no quantization, no pruning."""
import json,sys,time,os,argparse
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from transformers.cache_utils import DynamicCache,DynamicLayer
P=Path(__file__).resolve().parent
@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int,required=True);a=ap.parse_args();worker=a.worker
 torch.set_num_threads(2);torch.manual_seed(20261114)
 model=AutoModelForCausalLM.from_pretrained(P/'model',trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval()
 tok=AutoTokenizer.from_pretrained(P/'model',trust_remote_code=True,local_files_only=True)
 docs=json.loads((P/'pilot_manifest.json').read_text()); mod=sys.modules[type(model).__module__];original=mod.eager_attention_forward
 for i in [worker//2]:
  out=P/'results/linear_transport'/f'{i:03d}_{worker%2}.json';out.parent.mkdir(parents=True,exist_ok=True)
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
   for name in [['keys','values'][worker%2]]:
    x=torch.stack([getattr(c.layers[r*24+l],name)[0].float() for r in range(4)])
    n=x.shape[2];cut=max(2,int(n*.75));base=x[3]
    for r in range(3):
     src=base[:,:cut];target=x[r,:,:cut]
     xm=src.mean(1);ym=target.mean(1)
     a=((src-xm[:,None])*(target-ym[:,None])).mean(1)/((src-xm[:,None]).square().mean(1)+1e-5)
     b=ym-a*xm
     xc=src-xm[:,None];yc=target-ym[:,None]
     covariance=xc.transpose(1,2)@xc
     ridge=covariance.diagonal(dim1=-2,dim2=-1).mean(-1)*.1
     transform=torch.linalg.solve(covariance+ridge[:,None,None]*torch.eye(128,device=x.device),xc.transpose(1,2)@yc)
     pred=(base-xm[:,None])@transform+ym[:,None]
     raw=(x[r,:,cut:]-base[:,cut:]).square().sum()
     err=(x[r,:,cut:]-pred[:,cut:]).square().sum()
     shift=base+(ym-xm)[:,None]
     shift_err=(x[r,:,cut:]-shift[:,cut:]).square().sum()
     rows.append(dict(layer=l,kind=name,target_loop=r,raw_error=float(raw),affine_error=float(err),shift_error=float(shift_err),fit_tokens=cut,test_tokens=n-cut))
  out.write_text(json.dumps(dict(task=docs[i]['task'],doc_id=docs[i]['doc_id'],prompt_tokens=len(ids),rows=rows),indent=2));print(i,'done',flush=True)
  del c,obs;torch.cuda.empty_cache()
if __name__=='__main__':main()
