import argparse,json,sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache,DynamicLayer
from slot_cache import SlotCache,load_codec
P=Path(__file__).resolve().parent
@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int,required=True);a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(20261119+a.worker);torch.backends.cuda.matmul.allow_tf32=False
 model=AutoModelForCausalLM.from_pretrained(P/'model',trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval();codec=load_codec(True);raw={}
 for l in range(24):
  for kind,name in enumerate(['k_proj','v_proj']):
   def hook(m,aa,out,l=l,kind=kind):raw.setdefault((l,kind),[]).append(out.detach())
   getattr(model.model.layers[l].self_attn,name).register_forward_hook(hook)
 def forward(ids,c):return model(torch.tensor([ids],device='cuda'),past_key_values=c,use_cache=True,exit_at_step=3,use_weighted_exit=False,logits_to_keep=1).logits[0,-1].float()
 stats={};calls=[0];mod=sys.modules[type(model).__module__];original=mod.eager_attention_forward
 def observe(m,q,k,v,mask,*aa,**kw):
  out,w=original(m,q,k,v,mask,*aa,**kw);r,l=divmod(calls[0],24);calls[0]+=1;ix=torch.linspace(max(0,q.shape[-2]-128),q.shape[-2]-1,min(8,q.shape[-2]),device='cuda').long()
  stats[r,l]={'q':q[0,:,ix].clone(),'a':w[0,:,ix].clone(),'o':out[0,ix].transpose(0,1).clone()};return out,w
 mod.eager_attention_forward=observe
 d=json.loads((P/'calibration/train_manifest.json').read_text())[16+a.worker];ids=d['ids'];n=len(ids);native=DynamicCache();native.layers=[DynamicLayer() for _ in range(96)];initial=forward(ids,native);savedraw={k:list(v) for k,v in raw.items()};savedstats=dict(stats)
 mod.eager_attention_forward=original;c=SlotCache(native,model,raw,stats,codec,'slots96');raw.update(savedraw);xs=c.raw_vectors();_,errors=c.encode(xs);raw.clear();stats.update(savedstats)
 positions=torch.arange(n,device='cuda');upper=c.coarse(xs,errors,positions);stride=2*16*n*16;rows=[]
 for l in range(24):
  for kind in range(2):
   ids=torch.arange(16*n*16,device='cuda')+l*stride+kind*16*n*16
   value=c.fine(ids,upper,xs,errors,positions)
   rows.append(dict(layer=l,kind=kind,fine_sum=float(value.sum()),coarse_sum=float(upper[l,kind].sum())))
 out=P/'results/proxy_normalizers';out.mkdir(exist_ok=True);(out/f'{a.worker}.json').write_text(json.dumps(dict(train_id=d['train_id'],rows=rows),indent=2));print('done',a.worker,flush=True)
if __name__=='__main__':main()
