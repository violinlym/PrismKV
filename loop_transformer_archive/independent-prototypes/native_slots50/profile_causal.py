import argparse,json,sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache,DynamicLayer
from native_cache import ExactFTSCache
from version_cache import load_codec,rotate
P=Path(__file__).resolve().parent
class RestoreCache(ExactFTSCache):
 def __init__(self,native):super().__init__(native);self.native=native;self.restore=None
 def update(self,k,v,layer_idx,cache_kwargs=None):
  kk,vv=super().update(k,v,layer_idx,cache_kwargs);r,l=divmod(layer_idx,24)
  if self.restore is not None and l==self.restore[0] and r in (1,2):
   layer=self.native.layers[layer_idx]
   if self.restore[1]==0:kk=torch.cat((layer.keys,k),-2)
   else:vv=torch.cat((layer.values,v),-2)
  return kk,vv
@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int,required=True);args=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(20261119);torch.backends.cuda.matmul.allow_tf32=False
 model=AutoModelForCausalLM.from_pretrained(P/'model',trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval();codec=load_codec();raw={};stats={};calls=[0]
 for l in range(24):
  for kind,name in enumerate(['k_proj','v_proj']):
   def hook(m,a,out,l=l,kind=kind):raw.setdefault((l,kind),[]).append(out.detach())
   getattr(model.model.layers[l].self_attn,name).register_forward_hook(hook)
 def forward(ids,c):return model(torch.tensor([ids],device='cuda'),past_key_values=c,use_cache=True,exit_at_step=3,use_weighted_exit=False,logits_to_keep=1).logits[0,-1].float()
 mod=sys.modules[type(model).__module__];original=mod.eager_attention_forward
 def observe(m,q,k,v,mask,*a,**kw):
  out,w=original(m,q,k,v,mask,*a,**kw);r,l=divmod(calls[0],24);calls[0]+=1;ix=torch.linspace(max(0,q.shape[-2]-128),q.shape[-2]-1,min(8,q.shape[-2]),device='cuda').long();stats[r,l]={'q':q[0,:,ix].float(),'a':w[0,:,ix].float(),'o':out[0,ix].transpose(0,1).float()};return out,w
 docs=[d for d in json.loads((P/'calibration/train_manifest.json').read_text()) if d['split']=='profile'];results=[]
 for j in range(args.worker,len(docs),8):
  d=docs[j];n=len(d['ids']);native=DynamicCache();native.layers=[DynamicLayer() for _ in range(96)];raw.clear();stats.clear();calls[0]=0;mod.eager_attention_forward=observe;initial=forward(d['ids'],native);mod.eager_attention_forward=original
  xs=[torch.stack([torch.stack(raw[l,k])[:,0].reshape(4,n,16,128).permute(2,1,0,3) for k in range(2)]) for l in range(24)];raw.clear();proxy=[];cos,sin=model.model.rotary_emb(xs[0],torch.arange(n,device='cuda')[None]);cos=cos[0].float();sin=sin[0].float()
  for l,x in enumerate(xs):
   gains=torch.zeros(2,device='cuda')
   for r in [1,2]:
    st=stats[r,l];q,a,o=st['q'],st['a'],st['o'];qe=q[:,:,None]*cos[None,None]-rotate(q)[:,:,None]*sin[None,None];e=x[:,:,:,r].float()-x[:,:,:,3].float()
    if n%2:e[:,:,-1]=0
    energy=(x[1,:,:,r].float()[:,None]-o[:,:,None]).square().sum(-1);k=(a.square()*(qe*e[0][:,None]).sum(-1).square()*energy/128).mean(1);v=a.square().mean(1)*e[1].square().sum(-1);gains+=(torch.stack((k,v))*codec[l]['propagation'][r][None,:,None]).sum((1,2))
   proxy.append(gains.tolist())
  del xs;stats.clear();token=int(initial.argmax());teacher_cache=DynamicCache();teacher_cache.layers=[DynamicLayer() for _ in range(96)]
  for i,layer in enumerate(native.layers):teacher_cache.update(layer.keys,layer.values,i)
  target=forward([token],teacher_cache).log_softmax(-1);del teacher_cache;raw.clear();c=RestoreCache(native);base=forward([token],c).log_softmax(-1);basekl=float((target.exp()*(target-base)).sum());raw.clear();rows=[]
  for l in range(24):
   for k in range(2):
    c.restore=(l,k);student=forward([token],c).log_softmax(-1);kl=float((target.exp()*(target-student)).sum());rows.append(dict(layer=l,kind=k,proxy=proxy[l][k],gain=basekl-kl,kl=kl));raw.clear()
  results.append(dict(index=j,source=d['source'],baseline_kl=basekl,rows=rows));del c,native;print(j,basekl,flush=True)
 (P/'results'/f'causal_{args.worker}.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
