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
  out=P/'results/repeated_token_profiles'/f'{i:03d}.json';out.parent.mkdir(parents=True,exist_ok=True)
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
  ids_tensor=torch.tensor(ids,device='cuda');unique,inverse,counts=ids_tensor.unique(return_inverse=True,return_counts=True)
  first=torch.full((len(unique),),len(ids),device='cuda',dtype=torch.long)
  first.scatter_reduce_(0,inverse,torch.arange(len(ids),device='cuda'),reduce='amin',include_self=True)
  representative=first[inverse];repeat=representative!=torch.arange(len(ids),device='cuda')
  cos,sin=model.model.rotary_emb(torch.empty((1,len(ids),2048),device='cuda',dtype=torch.bfloat16),torch.arange(len(ids),device='cuda')[None])
  def rotate(z):a,b=z.chunk(2,-1);return torch.cat((-b,a),-1)
  for l in range(24):
   for name in ('keys','values'):
    for r in [0,3]:
     x=getattr(c.layers[r*24+l],name)[0].float()
     if name=='keys':x=x*cos[0].float()-rotate(x)*sin[0].float()
     y=x[:,representative]
     cosine=torch.nn.functional.cosine_similarity(x,y,dim=-1)
     relative=(x-y).square().sum(-1)/(x.square().sum(-1)+1e-8)
     rows.append(dict(layer=l,kind=name,loop=r,unique_ratio=len(unique)/len(ids),repeat_fraction=float(repeat.float().mean()),repeat_cosine=float(cosine[:,repeat].mean()),repeat_relative_mse=float(relative[:,repeat].mean()),share_below_1percent=float(((relative<.01)&repeat[None]).float().mean()),share_below_5percent=float(((relative<.05)&repeat[None]).float().mean())))
  out.write_text(json.dumps(dict(task=docs[i]['task'],doc_id=docs[i]['doc_id'],prompt_tokens=len(ids),rows=rows),indent=2));print(i,'done',flush=True)
  del c,obs;torch.cuda.empty_cache()
if __name__=='__main__':main()
