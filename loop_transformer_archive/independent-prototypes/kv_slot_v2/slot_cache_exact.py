"""Independent K/V loop residual slots. BF16 payloads, explicit byte accounting.
Shared cross-loop codec is prior art; selectable slots store literal loop/channel residuals.
"""
import math,json
from pathlib import Path
import torch
from transformers.cache_utils import DynamicCache,DynamicLayer
P=Path(__file__).resolve().parent
D=128;H=16;L=24;R=4;BLOCK=32

def rotate(x):
 a,b=x.chunk(2,-1);return torch.cat((-b,a),-1)

class SlotCache(DynamicCache):
 def __init__(self,native,model,raw,stats,codec,method='slots96'):
  super().__init__();self.layers=[DynamicLayer() for _ in range(96)];self.model=model;self.raw=raw;self.stats=stats;self.codec=codec;self.method=method;self.rank=128 if method=='codec128' else int(method[-2:]);self.n=native.get_seq_length();self.calls=0
  self.root=[];self.mask=[];self.ptr=[];self.delta=[]
  self.full_initial=L*R*2*H*self.n*D*2
  xs=self.raw_vectors();roots,errors=self.encode(xs)
  if method=='codec128':
   self.root=roots;self.audit={'context_coverage':1.,'slot_count':0,'rank':128,'kind':'uniform_codec_control'}
  else:
   budget=self.full_initial//4;fixed=sum(z.numel()*2 for z in roots)+L*2*H*self.n*8
   slots=(budget-fixed)//(BLOCK*2);keep,self.audit=self.allocate(xs,errors,slots,torch.arange(self.n,device='cuda'))
   self.append_storage(roots,errors,keep,initial=True)
  raw.clear();stats.clear();self.initial_bytes=self.nbytes();self.initial_metadata=self.metadata_bytes();assert self.nbytes()+self.metadata_bytes()<=self.full_initial//4
 def raw_vectors(self):
  out=[]
  for l in range(L):
   parts=[]
   for kind in range(2):
    seq=self.raw[l,kind];assert len(seq)==4
    n=seq[0].shape[1]
    parts.append(torch.stack(seq)[:,0].view(4,n,H,D).permute(2,1,0,3).reshape(H,n,512))
   out.append(torch.stack(parts))
  return out
 def encode(self,xs):
  roots=[];errors=[]
  for l,x in enumerate(xs):
   n=x.shape[2];z=x.reshape(32,n,512);c=self.codec[l];mean=c['mean'];b=c['basis'][...,:self.rank]
   root=(z-mean[:,None])@b;decoder=c['decoder'][:,:self.rank] if 'decoder' in c else b.transpose(1,2);recon=root@decoder+mean[:,None]
   roots.append(root.view(2,H,n,self.rank).contiguous());errors.append((z-recon).view(2,H,n,16,BLOCK))
  return roots,errors
 def rope(self,positions):
  dummy=self.root[0] if self.root else self.codec[0]['mean']
  cos,sin=self.model.model.rotary_emb(dummy,positions[None]);return cos[0].float(),sin[0].float()
 def coarse(self,xs,errors,positions):
  cos,sin=self.rope(positions);scores=[]
  for l,x in enumerate(xs):
   n=x.shape[2];sc=torch.zeros(2,H,n,16,device=x.device)
   for r in range(4):
    st=self.stats[r,l];q=st['q'].float();a=st['a'].float();o=st['o'].float();S=q.shape[1]
    if a.shape[-1]!=n:a=a[...,-n:]
    prop=self.codec[l]['propagation'][r,:,None]
    v=x[1,...,r*D:(r+1)*D].float()
    energy=(v[:,None]-o[:,:,None]).square().sum(-1)
    weight=a.square()*energy/D
    qe=q[:,:,None]*cos[None,None]-rotate(q)[:,:,None]*sin[None,None]
    qnorm=qe.view(H,S,n,4,BLOCK).square().sum(-1)
    e=errors[l][0,:,:,r*4:(r+1)*4].float().square().sum(-1)
    sc[0,:,:,r*4:(r+1)*4]=(weight[...,None]*qnorm).mean(1)*e*prop[...,None]
    ev=errors[l][1,:,:,r*4:(r+1)*4].float().square().sum(-1)
    sc[1,:,:,r*4:(r+1)*4]=a.square().mean(1)[...,None]*ev*prop[...,None]
   sc*=self.codec[l]['axis'][:,None,None,None]
   scores.append(sc)
  return torch.stack(scores).clamp_min(0)*1.00001+1e-20
 def fine(self,indices,upper,xs,errors,positions):
  # Only selected K candidates need query/residual dot products. V proxy is already exact.
  n=xs[0].shape[2];stride=2*H*n*16;out=upper.flatten()[indices].clone();cos,sin=self.rope(positions)
  ls=indices//stride;rest=indices%stride;ks=rest//(H*n*16);rest=rest%(H*n*16);hs=rest//(n*16);ts=(rest//16)%n;bs=rest%16
  for l in range(L):
   for r in range(4):
    ii=torch.where((ls==l)&(ks==0)&(bs//4==r))[0]
    if not ii.numel():continue
    st=self.stats[r,l];q=st['q'].float();a=st['a'].float();o=st['o'].float()
    if a.shape[-1]!=n:a=a[...,-n:]
    for chunk in ii.split(4096):
     h=hs[chunk];t=ts[chunk];b=bs[chunk];qb=q[h];qe=qb*cos[t,None]-rotate(qb)*sin[t,None]
     channel=(b%4)[:,None]*BLOCK+torch.arange(BLOCK,device='cuda')[None]
     qe=qe.gather(-1,channel[:,None].expand(-1,qe.shape[1],-1))
     e=errors[l][0,h,t,b].float();dot=(qe*e[:,None]).sum(-1)
     v=xs[l][1,h,t,r*D:(r+1)*D].float();energy=(v[:,None]-o[h]).square().sum(-1)
     gain=(a[h,:,t].square()*dot.square()*energy/D).mean(-1)*self.codec[l]['propagation'][r,h]
     out[chunk]=gain*self.codec[l]['axis'][0]
  return out.clamp_min(0)
 def allocate(self,xs,errors,slots,positions):
  upper=self.coarse(xs,errors,positions);flat=upper.flatten();n=flat.numel();assert 0<=slots<=n
  if not slots:return torch.zeros_like(upper,dtype=torch.bool),{'slot_count':0,'context_coverage':1.}
  # Stratified sampling: each layer and each K/V gets samples independent of scores.
  group=flat.numel()//(L*2);samples=[]
  gen=torch.Generator(device='cuda').manual_seed(20261119+int(positions[0]))
  for k in range(L*2):
   starts=torch.arange(0,group,32,device='cuda');offset=torch.randint(0,32,starts.shape,generator=gen,device='cuda');samples.append(k*group+(starts+offset).clamp_max(group-1))
  sample=torch.cat(samples);sv=self.fine(sample,upper,xs,errors,positions)
  quantile=max(0.,min(1.,1.-slots/n));threshold=torch.quantile(sv.float(),quantile)*.5
  candidate=flat>=threshold;candidate[sample]=True
  if int(candidate.sum())<slots:candidate[flat.topk(slots).indices]=True
  ids=torch.where(candidate)[0];values=torch.full_like(flat,-torch.inf);values[ids]=self.fine(ids,upper,xs,errors,positions)
  tau=values.topk(slots).values[-1];miss=(~candidate)&(flat>tau);extra=torch.where(miss)[0]
  if extra.numel():values[extra]=self.fine(extra,upper,xs,errors,positions)
  chosen=values.topk(slots).indices;keep=torch.zeros_like(flat,dtype=torch.bool);keep[chosen]=True;keep=keep.view_as(upper)
  audit=dict(context_coverage=1.,slot_count=slots,rank=self.rank,slots_by_kind=keep.sum((0,2,3,4)).tolist(),slots_by_layer_kind=keep.sum((2,3,4)).tolist(),slots_by_loop=keep.view(L,2,H,-1,4,4).sum((0,1,2,3,5)).tolist(),fine_fraction=float(ids.numel()+extra.numel())/n,sample_count=sample.numel(),threshold=float(threshold),bound_fallback_count=extra.numel(),selection='Exact top-k for fixed sampled-query first-order proxy, not a model-accuracy guarantee',retained_proxy_gain=float(values[chosen].sum()))
  return keep,audit
 def append_storage(self,roots,errors,keep,initial=False):
  for l in range(L):
   m=keep[l];mask=sum(m[...,b].int()*(1<<b) for b in range(16));counts=m.sum(-1).flatten();offset=counts.cumsum(0)-counts
   start=0 if initial else self.delta[l].shape[0]
   ptr=(offset+start).view_as(mask).int();data=errors[l][m].clone()
   if initial:self.root.append(roots[l]);self.mask.append(mask);self.ptr.append(ptr);self.delta.append(data)
   else:
    self.root[l]=torch.cat((self.root[l],roots[l]),2);self.mask[l]=torch.cat((self.mask[l],mask),2);self.ptr[l]=torch.cat((self.ptr[l],ptr),2);self.delta[l]=torch.cat((self.delta[l],data))
 def get_seq_length(self,layer_idx=0):return self.n
 def get_mask_sizes(self,cache_position,layer_idx=0):return self.n+cache_position.shape[0],0
 def get_max_cache_shape(self,layer_idx=0):return -1
 def reconstruct(self,l,r):
  root=self.root[l].reshape(32,self.n,self.rank);c=self.codec[l];basis=c['basis'][:,r*D:(r+1)*D,:self.rank]
  decoder=c['decoder'][:,:self.rank,r*D:(r+1)*D] if 'decoder' in c else basis.transpose(1,2)
  x=(root@decoder+c['mean'][:,None,r*D:(r+1)*D]).view(2,H,self.n,D)
  if self.method!='codec128' and self.delta[l].numel():
   mask=self.mask[l];ptr=self.ptr[l];pop=self.codec['popcount']
   for b in range(4):
    bit=r*4+b;live=(mask&(1<<bit))!=0;idx=ptr+pop[(mask&((1<<bit)-1)).long()].int();idx=idx.clamp_max(self.delta[l].shape[0]-1)
    delta=self.delta[l][idx.long()]*live[...,None]
    x[...,b*BLOCK:(b+1)*BLOCK]+=delta
  cos,sin=self.rope(torch.arange(self.n,device='cuda'));k=x[0]*cos[None].to(x.dtype)+rotate(x[0])*sin[None].to(x.dtype)
  return k[None],x[1][None]
 def update(self,k,v,layer_idx,cache_kwargs=None):
  r,l=divmod(layer_idx,L);oldk,oldv=self.reconstruct(l,r);return torch.cat((oldk,k),-2),torch.cat((oldv,v),-2)
 def attention(self,original,module,q,k,v,mask,*args,**kwargs):
  out,w=original(module,q,k,v,mask,*args,**kwargs);r=(self.calls//L)%4;l=module.layer_idx;self.calls+=1
  self.stats[r,l]={'q':q[0].detach(),'a':w[0,...,-1:].detach(),'o':out[0].transpose(0,1).detach()}
  return out,w
 def finish(self):
  xs=self.raw_vectors();roots,errors=self.encode(xs)
  if self.method=='codec128':
   for l in range(L):self.root[l]=torch.cat((self.root[l],roots[l]),2)
  else:
   budget=L*4*2*H*(self.n+1)*D*2//4
   fixed=self.nbytes()+self.metadata_bytes()+sum(z.numel()*2 for z in roots)+L*2*H*8
   slots=(budget-fixed)//(BLOCK*2);keep,audit=self.allocate(xs,errors,slots,torch.tensor([self.n],device='cuda'));self.append_storage(roots,errors,keep)
   self.audit.setdefault('decode_slots_by_kind',[0,0]);self.audit['decode_slots_by_kind']=[a+b for a,b in zip(self.audit['decode_slots_by_kind'],audit.get('slots_by_kind',[0,0]))]
  self.n+=1;self.raw.clear();self.stats.clear();assert self.nbytes()+self.metadata_bytes()<=L*4*2*H*self.n*D*2//4
 def nbytes(self):return sum(t.numel()*t.element_size() for t in self.root+self.delta)
 def metadata_bytes(self):return sum(t.numel()*t.element_size() for t in self.mask+self.ptr)

def load_codec(trained=False,axis=False):
 codec={}
 trained_state=torch.load(P/'calibration/codec_trained.pt',map_location='cpu',weights_only=True) if trained else None
 for l in range(L):
  c=trained_state[l] if trained else torch.load(P/'calibration'/f'layer_{l:02d}.pt',map_location='cpu',weights_only=True);codec[l]={k:c[k].cuda().to(torch.bfloat16) for k in (['mean','basis','decoder'] if trained else ['mean','basis'])}
 weights=torch.stack([torch.load(P/'calibration'/f'propagation_{g}.pt',weights_only=True) for g in range(8)]).mean(0).cuda();weights=weights/(weights.mean()+1e-30)
 axis_weights=json.loads((P/'calibration/axis_weights_exact.json').read_text())['weights'] if axis else [[1.,1.]]*24
 for l in range(L):
  codec[l]['propagation']=weights[l];codec[l]['axis']=torch.tensor(axis_weights[l],device='cuda')
 codec['popcount']=torch.tensor([int(i).bit_count() for i in range(65536)],dtype=torch.uint8,device='cuda')
 return codec
