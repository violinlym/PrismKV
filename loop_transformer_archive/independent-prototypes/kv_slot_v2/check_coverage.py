"""Compare foundation fidelity on held-out TRAINING-domain sequences, not benchmark answers."""
import argparse,json,time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache,DynamicLayer
P=Path(__file__).resolve().parent;OLD=P.parent/'kv_slot_v1'
@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int,required=True);a=ap.parse_args();torch.cuda.set_device(0);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
 model=AutoModelForCausalLM.from_pretrained(P/'model',trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval();variants={}
 trained=torch.load(OLD/'calibration/codec_trained.pt',weights_only=True)
 for name,path in [('old_pca',OLD),('old_trained',None),('mixed_pca',P)]:
  variants[name]=[{k:c[k].cuda().bfloat16() for k in ['mean','basis','decoder'] if k in c} for c in [trained[l] if path is None else torch.load(path/'calibration'/f'layer_{l:02d}.pt',weights_only=True) for l in range(24)]]
 raw={};capture=[True]
 for l in range(24):
  for kind,name in enumerate(['k_proj','v_proj']):
   def hook(m,aa,out,l=l,kind=kind):
    if capture[0]:raw.setdefault((l,kind),[]).append(out.detach())
   getattr(model.model.layers[l].self_attn,name).register_forward_hook(hook)
 docs=[d for d in json.loads((P/'calibration/train_manifest.json').read_text()) if d['split']=='profile'];rows=[]
 for i in range(a.worker,len(docs),8):
  d=docs[i];ids=d['ids'];n=len(ids)-16;capture[0]=True;tokens=torch.tensor([ids],device='cuda');teacher=model(tokens,use_cache=False,exit_at_step=3,use_weighted_exit=False,logits_to_keep=16).logits.float();logp=teacher.log_softmax(-1);prob=logp.exp();xs=[]
  for l in range(24):xs.append(torch.cat([torch.stack(raw[l,k])[:,0,:n].reshape(4,n,16,128).permute(2,1,0,3).reshape(16,n,512) for k in range(2)]))
  capture[0]=False;raw.clear()
  for name,codec in variants.items():
   cache=DynamicCache();cache.layers=[DynamicLayer() for _ in range(96)];err=torch.zeros(2,device='cuda');den=torch.zeros(2,device='cuda');cos,sin=model.model.rotary_emb(xs[0],torch.arange(n,device='cuda')[None]);cos=cos[:,None];sin=sin[:,None]
   for l,x in enumerate(xs):
    c=codec[l];z=(x-c['mean'][:,None])@c['basis'];decoder=c.get('decoder',c['basis'].transpose(1,2));y=z@decoder+c['mean'][:,None]
    err+=(x-y).float().view(2,16,n,512).square().sum((1,2,3));den+=x.float().view(2,16,n,512).square().sum((1,2,3));y=y.view(2,16,n,4,128)
    for r in range(4):
     k=y[0,:,:,r][None];v=y[1,:,:,r][None];left,right=k.chunk(2,-1);k=k*cos+torch.cat((-right,left),-1)*sin;layer=cache.layers[r*24+l];layer.keys=k;layer.values=v;layer.is_initialized=True;layer.dtype=k.dtype;layer.device=k.device
   logits=model(tokens[:,-16:],past_key_values=cache,use_cache=True,exit_at_step=3,use_weighted_exit=False,logits_to_keep=16).logits.float();kl=(prob*(logp-logits.log_softmax(-1))).sum(-1)
   rows.append(dict(source=d['source'],train_id=d['train_id'],variant=name,relative_K_error=float(err[0]/den[0]),relative_V_error=float(err[1]/den[1]),mean_kl=float(kl.mean()),last_kl=float(kl[0,-1])));del cache,logits
  print('done',a.worker,i,flush=True)
 (P/'results'/f'coverage_{a.worker}.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
