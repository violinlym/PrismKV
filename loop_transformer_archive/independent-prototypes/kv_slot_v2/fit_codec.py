import argparse,json,time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
P=Path(__file__).resolve().parent
@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int,required=True);a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(20261117);torch.backends.cuda.matmul.allow_tf32=False
 layers=list(range(a.worker*3,(a.worker+1)*3));model=AutoModelForCausalLM.from_pretrained(P/'model',local_files_only=True,trust_remote_code=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval()
 captured={};hooks=[]
 for l in layers:
  for kind,name in enumerate(['k_proj','v_proj']):
   def hook(mod,args,out,l=l,kind=kind):captured.setdefault((l,kind),[]).append(out.detach())
   hooks.append(getattr(model.model.layers[l].self_attn,name).register_forward_hook(hook))
 count=0;sums={l:torch.zeros(32,512,device='cuda',dtype=torch.float64) for l in layers};cov={l:torch.zeros(32,512,512,device='cuda',dtype=torch.float64) for l in layers}
 docs=json.loads((P/'calibration/train_manifest.json').read_text())
 for idx,d in enumerate(docs):
  if d['split']!='fit':continue
  ids=torch.tensor([d['ids']],device='cuda');N=ids.shape[1]
  model(ids,use_cache=False,exit_at_step=3,use_weighted_exit=False,logits_to_keep=1)
  for l in layers:
   parts=[]
   for kind in range(2):
    assert len(captured[l,kind])==4
    x=torch.stack(captured[l,kind])[:,0].view(4,N,16,128).permute(2,1,0,3).reshape(16,N,512)
    parts.append(x)
   x=torch.cat(parts).double();sums[l]+=x.sum(1);cov[l]+=x.transpose(1,2)@x
  count+=N;captured.clear();print('sample',idx,'tokens',count,flush=True)
 for l in layers:
  mean=sums[l]/count;c=cov[l]/count-mean[:,:,None]*mean[:,None,:]
  eig,B=torch.linalg.eigh(c);B=B.flip(-1)[...,:128].float();eig=eig.flip(-1).clamp_min(0).float()
  out=dict(layer=l,mean=mean.float().cpu(),basis=B.cpu(),eigenvalues=eig.cpu(),tokens=count,source='GSM8K train 16 sequences; no eval answers')
  torch.save(out,P/'calibration'/f'layer_{l:02d}.pt');print('saved',l,flush=True)
if __name__=='__main__':main()
