"""Shard calibration sequences across 8 GPUs, reduce sufficient statistics once."""
import os,json,time
from pathlib import Path
import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM
P=Path(__file__).resolve().parent
@torch.inference_mode()
def main():
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dist.init_process_group('nccl');torch.set_num_threads(2);torch.manual_seed(20261122);torch.backends.cuda.matmul.allow_tf32=False
 model=AutoModelForCausalLM.from_pretrained(P/'model',trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval();raw={}
 for l in range(24):
  for k,name in enumerate(['k_proj','v_proj']):
   def hook(m,a,out,l=l,k=k):raw.setdefault((l,k),[]).append(out.detach())
   getattr(model.model.layers[l].self_attn,name).register_forward_hook(hook)
 sums=[torch.zeros(32,512,device='cuda',dtype=torch.float64) for _ in range(24)];cov=[torch.zeros(32,512,512,device='cuda',dtype=torch.float64) for _ in range(24)];count=0
 docs=[d for d in json.loads((P/'calibration/train_manifest.json').read_text()) if d['split']=='fit'];start=time.time()
 for idx in range(rank,len(docs),8):
  ids=docs[idx]['ids'];n=len(ids);model(torch.tensor([ids],device='cuda'),use_cache=False,exit_at_step=3,use_weighted_exit=False,logits_to_keep=1)
  for l in range(24):
   x=torch.cat([torch.stack(raw[l,k])[:,0].reshape(4,n,16,128).permute(2,1,0,3).reshape(16,n,512) for k in range(2)]).double();sums[l]+=x.sum(1);cov[l]+=x.transpose(1,2)@x
  count+=n;raw.clear()
  print('rank',rank,'sequence',idx,'seconds',round(time.time()-start,1),flush=True)
 total=torch.tensor(count,device='cuda',dtype=torch.int64);dist.all_reduce(total);count=int(total)
 for l in range(24):dist.reduce(sums[l],dst=l//3);dist.reduce(cov[l],dst=l//3)
 for l in range(rank*3,(rank+1)*3):
  mean=sums[l]/count;c=cov[l]/count-mean[:,:,None]*mean[:,None,:];eig,basis=torch.linalg.eigh(c);basis=basis.flip(-1)[...,:128].float();eig=eig.flip(-1).clamp_min(0).float()
  torch.save(dict(layer=l,mean=mean.float().cpu(),basis=basis.cpu(),eigenvalues=eig.cpu(),tokens=count,source='128 mixed-domain training sequences; no evaluation labels'),P/'calibration'/f'layer_{l:02d}.pt');print('saved',l,flush=True)
 dist.destroy_process_group()
if __name__=='__main__':main()
