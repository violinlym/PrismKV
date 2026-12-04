"""Training-only diagnostic: residual interactions versus root/slot tradeoff."""
import argparse,json,sys,math
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache,DynamicLayer
from slot_cache_exact import load_codec,rotate
from slot_cache_fast import SlotCache
P=Path(__file__).resolve().parent
class SignedCache(SlotCache):
 def gains(self,xs,errors,positions):
  # Full evaluation is diagnostic only: no coarse-screen acceleration claim.
  cos,sin=self.rope(positions);values=[]
  for l,x in enumerate(xs):
   n=x.shape[2];sc=torch.zeros(2,16,n,16,device='cuda');e=errors[l].float().reshape(2,16,n,4,128);base=x.float().reshape(2,16,n,4,128)-e
   for r in range(4):
    st=self.stats[r,l];q=st['q'].float();target=st['o'].float();k=base[0,:,:,r];v=base[1,:,:,r];kr=k*cos[None]+rotate(k)*sin[None]
    logits=q@kr.transpose(-1,-2)/math.sqrt(128);logits=logits.masked_fill(st['a']==0,-torch.inf);a=logits.softmax(-1);o=a@v;diff=target-o
    direction=v[:,None]-o[:,:,None];cross=(diff[:,:,None]*direction).sum(-1);norm=direction.square().sum(-1)
    qe=q[:,:,None]*cos[None,None]-rotate(q)[:,:,None]*sin[None,None]
    for b in range(4):
     sl=slice(b*32,(b+1)*32);ek=e[0,:,:,r,sl];ev=e[1,:,:,r,sl]
     coeff=a*(qe[...,sl]*ek[:,None]).sum(-1)/math.sqrt(128)
     gk=(2*coeff*cross-coeff.square()*norm).mean(1)
     gv=(2*a*(diff[:,:,None,sl]*ev[:,None]).sum(-1)-a.square()*ev.square().sum(-1)[:,None]).mean(1)
     prop=self.codec[l]['propagation'][r,:,None];sc[0,:,:,r*4+b]=gk*prop*self.codec[l]['axis'][0];sc[1,:,:,r*4+b]=gv*prop*self.codec[l]['axis'][1]
   values.append(sc)
  return torch.stack(values)
 def allocate(self,xs,errors,slots,positions):
  remaining=[e.clone() for e in errors];keep=torch.zeros(24,2,16,xs[0].shape[2],16,device='cuda',dtype=torch.bool)
  for stage in range(4):
   values=self.gains(xs,remaining,positions);values[keep]=-torch.inf;count=slots//4+(stage<slots%4);ids=values.flatten().topk(count).indices;keep.flatten()[ids]=True
   for l in range(24):remaining[l][keep[l]]=0
  return keep,dict(slot_count=slots,slots_by_kind=keep.sum((0,2,3,4)).tolist(),diagnostic='four batches; recompute compressed attention and single-block gain between batches')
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
  token=int(initial.argmax());raw.clear();stats.clear()
  # Use a separate native cache for teacher continuation: preserve prefix length for candidate construction.
  teacher_cache=DynamicCache();teacher_cache.layers=[DynamicLayer() for _ in range(96)]
  for i,layer in enumerate(native.layers):teacher_cache.update(layer.keys,layer.values,i)
  target=forward([token],teacher_cache).log_softmax(-1);del teacher_cache;raw.clear();stats.clear();results={}
  for name,cls,method in [('signed4',SignedCache,'slots96')]:
   raw.clear();raw.update(savedraw);stats.clear();stats.update(savedstats);c=cls(native,model,raw,stats,codec,method);logits=forward([token],c).log_softmax(-1);kl=float((target.exp()*(target-logits)).sum());ratio=(c.nbytes()+c.metadata_bytes())/c.full_initial;assert ratio<=.25
   results[name]=dict(kl=kl,cache_ratio=ratio,audit=c.audit);del c;raw.clear();stats.clear()
  rows.append(dict(index=j,source=d['source'],train_id=d['train_id'],results=results));del native,savedraw,savedstats;torch.cuda.empty_cache();print(j,{k:v['kl'] for k,v in results.items()},flush=True)
 (P/'results'/f'signed4_diagnostic_{a.worker}.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
