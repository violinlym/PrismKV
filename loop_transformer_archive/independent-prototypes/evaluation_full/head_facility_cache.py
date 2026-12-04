"""Native-slot facility allocation reference. Persistent KV physically compact.
Initial allocation is global; online new tokens use directed medoid roots.
This first ablation does not yet rebalance old roots during decode.
"""
import torch
from transformers.cache_utils import DynamicCache,DynamicLayer
from slot_allocator import allocate_heads as allocate

class FacilityCache(DynamicCache):
 def __init__(self,native,stats,drop_fraction=.04):
  super().__init__();self.layers=[DynamicLayer() for _ in range(96)];self.n=native.get_seq_length();self.stats=stats
  xs=[];costs=[];drops=[]
  for l in range(24):
   x=torch.stack([torch.stack([getattr(native.layers[r*24+l],k)[0] for r in range(4)]) for k in ['keys','values']])
   xs.append(x);cost,drop=self.cost(x,l);costs.append(cost);drops.append(drop)
  self.full_initial=sum(x.numel()*x.element_size() for x in xs)
  selected,routes,self.audit=allocate(torch.stack(costs),torch.stack(drops),drop_fraction=drop_fraction)
  self.data=[];self.routes=[];self.pending={}
  for l,x in enumerate(xs):
   z=x.permute(0,2,3,1,4)
   keep=selected[l];ptr=torch.full(keep.shape,-1,device=x.device,dtype=torch.int32)
   ptr[keep]=torch.arange(int(keep.sum()),device=x.device,dtype=torch.int32)
   route=routes[l];self.routes.append(ptr.gather(-1,route.clamp_max(3)).masked_fill(route==4,-1))
   self.data.append(z[keep].clone())
  self.stats.clear();self.initial_bytes=self.nbytes();self.initial_metadata=self.metadata_bytes()
 def cost(self,x,l):
  # Common first-order attention-output units, using diagonal query covariance.
  _,R,H,N,D=x.shape;z=x.float().permute(0,2,3,1,4)
  delta=z[...,None,:]-z[...,None,:,:]
  qdiag=self.stats.get(('q',l),torch.ones((4,H,D),device=x.device)).float()
  mass=self.stats.get(('p',l),torch.ones((4,H,N),device=x.device)/N).float()
  # Online observation belongs to the newly forwarded token.
  if mass.shape[-1]!=N:mass=mass[...,-N:]
  value_energy=x[1].float().square().sum(-1).permute(1,2,0)
  ck=(delta[0].square()*qdiag.permute(1,0,2)[:,None,:,None,:]).sum(-1)/D
  ck=ck*value_energy[...,None]*mass.permute(1,2,0)[...,None].square()
  cv=delta[1].square().sum(-1)*mass.permute(1,2,0)[...,None].square()
  # Root removal proxy aggregates heads and loops; not a final error bound.
  drop=(mass.permute(1,2,0).square()*value_energy).sum(2)
  return torch.stack((ck,cv)),drop
 def get_seq_length(self,layer_idx=0):return self.n
 def get_mask_sizes(self,cache_position,layer_idx=0):return self.n+cache_position.shape[0],0
 def get_max_cache_shape(self,layer_idx=0):return -1
 def update(self,k,v,layer_idx,cache_kwargs=None):
  r,l=divmod(layer_idx,24);self.pending[r,l]=torch.stack((k[0],v[0]))
  idx=self.routes[l][...,r];old=self.data[l][idx.clamp_min(0).long()].masked_fill((idx<0)[...,None],0)
  out=torch.cat((old,self.pending[r,l]),-2)
  return out[0][None],out[1][None]
 def attention(self,original,module,q,k,v,mask,*args,**kw):
  r,l=divmod(self.attention_calls,24);l=module.layer_idx;r%=4
  live=self.routes[l][0,...,r]>=0;live=torch.cat((live,torch.ones_like(live[:,:1])),1)
  if mask is None:mask=torch.zeros((1,16,1,self.n+1),device=q.device,dtype=q.dtype)
  mask=mask.masked_fill(~live[None,:,None],torch.finfo(q.dtype).min)
  out,w=original(module,q,k,v,mask,*args,**kw)
  self.stats.setdefault(('q',l),torch.empty((4,16,128),device=q.device))[r]=q[0].float().square().mean(-2)
  self.stats.setdefault(('p',l),torch.empty((4,16,1),device=q.device))[r]=w[0,...,-1:].float().mean(-2)
  self.attention_calls+=1;return out,w
 attention_calls=0
 def finish(self):
  for l in range(24):
   x=torch.stack([self.pending[r,l] for r in range(4)],1);cost,_=self.cost(x,l)
   root=cost.sum(-2).argmin(-1);z=x.permute(0,2,3,1,4)
   value=z.gather(-2,root[...,None,None].expand(-1,-1,-1,1,128)).squeeze(-2).reshape(-1,128)
   offset=self.data[l].shape[0];ptr=torch.arange(offset,offset+value.shape[0],device=x.device,dtype=torch.int32).reshape(2,16,1,1).expand(-1,-1,-1,4)
   self.data[l]=torch.cat((self.data[l],value));self.routes[l]=torch.cat((self.routes[l],ptr),-2)
  self.pending.clear();self.stats.clear();self.n+=1
 def nbytes(self):return sum(x.numel()*x.element_size() for x in self.data)
 def metadata_bytes(self):return sum(x.numel()*x.element_size() for x in self.routes)
