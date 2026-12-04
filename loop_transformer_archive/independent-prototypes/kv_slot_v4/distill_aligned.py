"""Frozen-teacher, two-pass KV-codec distillation. No benchmark answers used."""
import os,json,time,sys,math
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache,DynamicLayer
P=Path(__file__).resolve().parent
class Codec(torch.nn.Module):
 def __init__(self):
  super().__init__();self.E=torch.nn.ParameterList();self.D=torch.nn.ParameterList()
  state=torch.load(P/'init_codec.pt',weights_only=True)
  for l in range(24):
   c=state[l];self.E.append(torch.nn.Parameter(c['basis'].clone()));self.D.append(torch.nn.Parameter(c['decoder'].clone()));self.register_buffer(f'mean{l}',c['mean'].clone())
  w=torch.stack([torch.load(P/'calibration'/f'propagation_{g}.pt',weights_only=True) for g in range(8)]).mean(0);w=w/(w.mean()+1e-30);self.register_buffer('propagation',w);self.register_buffer('axis',torch.tensor(json.loads((P/'calibration/axis_weights_exact.json').read_text())['weights']))
 def forward(self,xs,rank,stats,cos,sin):
  recon=[];errors=[];aux=0
  for l,x in enumerate(xs):
   mu=getattr(self,f'mean{l}')
   z=(x-mu[:,None])@self.E[l][...,:rank];y=z@self.D[l][:,:rank]+mu[:,None];y=y.to(torch.bfloat16)
   recon.append(y);err=x-y;errors.append(err);aux=aux+(err.float().square().mean()/(x.float().square().mean()+1e-6))/24
  if rank==96:
   n=xs[0].shape[1];scores=[]
   for l,err in enumerate(errors):
    e=err.detach().float().view(2,16,n,4,4,32);sc=torch.zeros(2,16,n,4,4,device='cuda');x=xs[l].float().view(2,16,n,4,128)
    for r in range(4):
     st=stats[r,l];query=st['q'];a=st['a'];o=st['o'];left,right=query.chunk(2,-1);rot=torch.cat((-right,left),-1);qe=query[:,:,None]*cos[None,None]-rot[:,:,None]*sin[None,None]
     dot=(qe.view(16,query.shape[1],n,4,32)*e[0,:,:,r][:,None]).sum(-1);energy=(x[1,:,:,r][:,None]-o[:,:,None]).square().sum(-1);prop=self.propagation[l,r,:,None,None]
     sc[0,:,:,r]=(a.square()[...,None]*dot.square()*energy[...,None]/128).mean(1)*prop*self.axis[l,0]
     sc[1,:,:,r]=a.square().mean(1)[...,None]*e[1,:,:,r].square().sum(-1)*prop*self.axis[l,1]
    sc[1]=sc[1].clamp_min(0)*1.00001+1e-20;scores.append(sc)
   score=torch.stack(scores);window=min(4,max(0,(n-1)//16));budget=(24*32*n*(256-rank*2-8))//64-(window*786432*3//4+8+63)//64
   keep=torch.zeros_like(score,dtype=torch.bool).flatten();keep[score.flatten().topk(budget).indices]=True;keep=keep.view_as(score)
   recon=[y+errors[l]*keep[l].reshape(32,n,16,1).expand(-1,-1,-1,32).reshape(32,n,512) for l,y in enumerate(recon)]
  return recon,aux

def main():
 local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local);dist.init_process_group('nccl');torch.set_num_threads(2);torch.manual_seed(20261121);torch.backends.cuda.matmul.allow_tf32=False
 model=AutoModelForCausalLM.from_pretrained(P/'model',trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval();model.requires_grad_(False)
 codec=DDP(Codec().cuda(),device_ids=[local]);opt=torch.optim.AdamW(codec.parameters(),lr=1e-4,weight_decay=0.)
 raw={};capture=[False]
 for l in range(24):
  for kind,name in enumerate(['k_proj','v_proj']):
   def hook(m,a,out,l=l,kind=kind):
    if capture[0]:raw.setdefault((l,kind),[]).append(out.detach())
   getattr(model.model.layers[l].self_attn,name).register_forward_hook(hook)
 stats={};calls=[0];mod=sys.modules[type(model).__module__];original=mod.eager_attention_forward
 def observe(m,q,k,v,mask,*aa,**kw):
  out,w=original(m,q,k,v,mask,*aa,**kw)
  if capture[0]:
   r,l=divmod(calls[0],24);calls[0]+=1;ix=torch.linspace(max(0,n-128),n-1,min(8,n),device='cuda').long();stats[r,l]={'q':q[0,:,ix].float().detach(),'a':w[0,:,ix,:n].float().detach(),'o':out[0,ix].transpose(0,1).float().detach()}
  return out,w
 mod.eager_attention_forward=observe
 docs=json.loads((P/'calibration/distill_manifest.json').read_text());start=time.time()
 for step in range(128):
  for group in opt.param_groups:group['lr']=2e-6+1.8e-5*(1+math.cos(math.pi*step/127))/2
  d=docs[(step*8+local)%len(docs)];ids=d['ids'];q=min(16,len(ids)//4);n=len(ids)-q;tokens=torch.tensor([ids],device='cuda')
  capture[0]=True;calls[0]=0;stats.clear()
  with torch.no_grad():
   teacher=model(tokens,use_cache=False,exit_at_step=3,use_weighted_exit=False,logits_to_keep=q).logits.float();logp=teacher.log_softmax(-1);prob=logp.exp();xs=[]
   for l in range(24):
    parts=[]
    for k in range(2):parts.append(torch.stack(raw[l,k])[:,0,:n].reshape(4,n,16,128).permute(2,1,0,3).reshape(16,n,512))
    xs.append(torch.cat(parts))
  capture[0]=False;raw.clear();rank=96;opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   cc,ss=model.model.rotary_emb(xs[0],torch.arange(n,device='cuda')[None]);ys,aux=codec(xs,rank,stats,cc[0].float(),ss[0].float());cache=DynamicCache();cache.layers=[DynamicLayer() for _ in range(96)]
   cos,sin=model.model.rotary_emb(ys[0],torch.arange(n,device='cuda')[None]);cos=cos[:,None];sin=sin[:,None]
   for l,y in enumerate(ys):
    y=y.view(2,16,n,4,128)
    for r in range(4):
     k=y[0,:,:,r][None];v=y[1,:,:,r][None];left,right=k.chunk(2,-1);k=k*cos+torch.cat((-right,left),-1)*sin
     layer=cache.layers[r*24+l];layer.keys=k;layer.values=v;layer.is_initialized=True;layer.dtype=k.dtype;layer.device=k.device
   student=model(tokens[:,-q:],past_key_values=cache,use_cache=True,exit_at_step=3,use_weighted_exit=False,logits_to_keep=q).logits.float()
   kl=(prob*(logp-student.log_softmax(-1))).sum(-1).mean();loss=kl+.1*aux
  loss.backward();torch.nn.utils.clip_grad_norm_(codec.parameters(),1.);opt.step()
  scalars=torch.tensor([float(kl.detach()),float(aux.detach())],device='cuda');dist.all_reduce(scalars);scalars/=8
  if local==0:print(json.dumps(dict(step=step,rank=rank,kl=float(scalars[0]),reconstruction=float(scalars[1]),seconds=time.time()-start)),flush=True)
  del cache,ys,xs,teacher,student,loss,kl,aux,prob,logp
  if (step+1)%128==0 and local==0:
   state={l:dict(mean=getattr(codec.module,f'mean{l}').detach().cpu(),basis=codec.module.E[l].detach().cpu(),decoder=codec.module.D[l].detach().cpu()) for l in range(24)}
   temp=P/'calibration/codec_trained.tmp';torch.save(state,temp);temp.replace(P/'calibration/codec_trained.pt')
 dist.destroy_process_group()
if __name__=='__main__':main()
