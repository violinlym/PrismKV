"""Training-only diagnostic: residual interactions versus root/slot tradeoff."""
import argparse,json,sys,math
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache,DynamicLayer
from version_cache import load_codec,VersionCache,UniformVersionCache,FTSAdapter
P=Path(__file__).resolve().parent
from native_cache import NativeCache
class StrictFTS(NativeCache):
 def __init__(self,native,model,raw,stats,codec,method):
  self.raw=raw;self.stats=stats;self.audit={'policy':'fixed loop0+loop3 without odd-length latest-token exception'};super().__init__(native,'fts');raw.clear();stats.clear()
 def metadata_bytes(self):return 0
 def attention(self,original,*args,**kwargs):return original(*args,**kwargs)
 def finish(self):super().finish();self.raw.clear();self.stats.clear()
@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int,required=True);a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(20261119);torch.backends.cuda.matmul.allow_tf32=False
 model=AutoModelForCausalLM.from_pretrained(P/'model',trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval();codec=load_codec(True,True);raw={};stats={};calls=[0]
 for l in range(24):
  for kind,name in enumerate(['k_proj','v_proj']):
   def hook(m,aa,out,l=l,kind=kind):raw.setdefault((l,kind),[]).append(out.detach())
   getattr(model.model.layers[l].self_attn,name).register_forward_hook(hook)
 def forward(ids,c):return model(torch.tensor([ids],device='cuda'),past_key_values=c,use_cache=True,exit_at_step=3,use_weighted_exit=False,logits_to_keep=1).logits[0,-1].float()
 mod=sys.modules[type(model).__module__];original=mod.eager_attention_forward
 def observe(m,q,k,v,mask,*aa,**kw):
  out,w=original(m,q,k,v,mask,*aa,**kw);r,l=divmod(calls[0],24);calls[0]+=1;ix=torch.linspace(max(0,q.shape[-2]-128),q.shape[-2]-1,min(8,q.shape[-2]),device='cuda').long();stats[r,l]={'q':q[0,:,ix].clone(),'a':w[0,:,ix].clone(),'o':out[0,ix].transpose(0,1).clone()};return out,w
 docs=[d for d in json.loads((P/'calibration/train_manifest.json').read_text()) if d['split']=='profile'];rows=[]
 for j in range(a.worker,len(docs),8):
  d=docs[j];raw.clear();stats.clear();calls[0]=0;mod.eager_attention_forward=observe;native=DynamicCache();native.layers=[DynamicLayer() for _ in range(96)];initial=forward(d['ids'],native);savedraw={k:list(v) for k,v in raw.items()};savedstats=dict(stats);mod.eager_attention_forward=original
  token=int(initial.argmax());raw.clear();stats.clear();teacher_cache=DynamicCache();teacher_cache.layers=[DynamicLayer() for _ in range(96)]
  for i,layer in enumerate(native.layers):teacher_cache.update(layer.keys,layer.values,i)
  tokens=[];targets=[]
  for step in range(8):
   tokens.append(token);target=forward([token],teacher_cache).log_softmax(-1);targets.append(target);token=int(target.argmax());raw.clear()
  del teacher_cache;results={}
  for name,cls in [('fts_strict',StrictFTS)]:
   raw.clear();raw.update(savedraw);stats.clear();stats.update(savedstats);c=cls(native,model,raw,stats,codec,'slots96');mod.eager_attention_forward=lambda *aa,**kw:c.attention(original,*aa,**kw);kls=[];ratios=[]
   for token,target in zip(tokens,targets):
    logits=forward([token],c).log_softmax(-1);kls.append(float((target.exp()*(target-logits)).sum()));c.finish();ratio=(c.nbytes()+c.metadata_bytes())/(24*4*2*16*c.n*128*2);assert ratio<=(.5 if name!='fts_exact' else .51);ratios.append(ratio)
   results[name]=dict(kl_by_step=kls,max_cache_ratio=max(ratios),audit=c.audit);mod.eager_attention_forward=original;del c;raw.clear();stats.clear()
  rows.append(dict(index=j,source=d['source'],train_id=d['train_id'],results=results));del native,savedraw,savedstats;torch.cuda.empty_cache();print(j,{k:sum(v['kl_by_step'])/8 for k,v in results.items()},flush=True)
 (P/'results'/f'strict_diagnostic_{a.worker}.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
