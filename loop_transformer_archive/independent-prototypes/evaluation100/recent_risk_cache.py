"""Budgeted full-version recent window plus risk-weighted native version pool."""
import json
from pathlib import Path
import torch
from transformers.cache_utils import DynamicCache,DynamicLayer
from risk_facility_cache import RiskFacilityCache
from compact_directory import CompactLayer,append_compact
from byte_slot_allocator import allocate_heads
class RecentRiskCache(RiskFacilityCache):
 def __init__(self,native,stats,drop_fraction=.16):
  DynamicCache.__init__(self);self.layers=[DynamicLayer() for _ in range(96)]
  self.weights=json.loads((Path(__file__).parent/'risk_calibration.json').read_text())['weights']
  self.fraction=drop_fraction;self.stats=stats;self.pending={};self.attention_calls=0;self.n=native.get_seq_length()
  self.window=min(8,max(1,self.n//50));prefix=self.n-self.window
  xs=[];costs=[];drops=[]
  for l in range(24):
   x=torch.stack([torch.stack([getattr(native.layers[r*24+l],k)[0] for r in range(4)]) for k in ['keys','values']]);xs.append(x)
   c,d=self.cost(x,l);costs.append(c);drops.append(d)
  cost=torch.stack(costs);drop=torch.stack(drops);self.full_initial=sum(x.numel()*x.element_size() for x in xs)
  # A recent token stores full KV plus a future eviction plan (bool mask, uint8 route).
  self.tail=[];self.plans=[]
  for t in range(prefix,self.n):
   keep,route,_=allocate_heads(cost[:,:,:,t:t+1],drop[:,:,t:t+1],drop_fraction=self.fraction,recent_fraction=0.,slot_limit=762)
   self.tail.append(torch.stack([x[:,:,:,t:t+1].clone() for x in xs]))
   self.plans.append((keep,route.to(torch.uint8)))
  tailbytes=sum(t.numel()*t.element_size() for t in self.tail)
  planbytes=sum(a.numel()+b.numel() for a,b in self.plans)
  target=(self.full_initial//4-tailbytes-planbytes-24*2*16*prefix*2-192)//256
  keep,route,self.audit=allocate_heads(cost[:,:,:,:prefix],drop[:,:,:prefix],drop_fraction=self.fraction,recent_fraction=0.,slot_limit=target)
  self.sparse=[CompactLayer(x[:,:,:,:prefix],keep[l],route[l]) for l,x in enumerate(xs)]
  self.audit.update(recent_window=self.window,scope='Prefix allocation; recent window retains all four versions')
  self.stats.clear();self.initial_bytes=self.nbytes();self.initial_metadata=self.metadata_bytes()
  assert self.initial_bytes+self.initial_metadata<=self.full_initial//4
 def update(self,k,v,layer_idx,cache_kwargs=None):
  r,l=divmod(layer_idx,24);self.pending[r,l]=torch.stack((k[0],v[0]))
  out=torch.cat([self.sparse[l].read(r)]+[t[l,:,r] for t in self.tail]+[self.pending[r,l]],-2)
  return out[0][None],out[1][None]
 def attention(self,original,module,q,k,v,mask,*args,**kw):
  l=module.layer_idx;r=(self.attention_calls//24)%4
  live=self.sparse[l].count[0]>0
  live=torch.cat((live,torch.ones((16,self.window+1),device=q.device,dtype=torch.bool)),1)
  if mask is None:mask=torch.zeros((1,16,1,self.n+1),device=q.device,dtype=q.dtype)
  mask=mask.masked_fill(~live[None,:,None],torch.finfo(q.dtype).min)
  out,w=original(module,q,k,v,mask,*args,**kw)
  self.stats.setdefault(('q',l),torch.empty((4,16,128),device=q.device))[r]=q[0].float().square().mean(-2)
  self.stats.setdefault(('p',l),torch.empty((4,16,1),device=q.device))[r]=w[0,...,-1:].float().mean(-2)
  self.attention_calls+=1;return out,w
 def finish(self):
  xs=[];costs=[];drops=[]
  for l in range(24):
   x=torch.stack([self.pending[r,l] for r in range(4)],1);xs.append(x)
   c,d=self.cost(x,l);costs.append(c);drops.append(d)
  keep,route,_=allocate_heads(torch.stack(costs),torch.stack(drops),drop_fraction=self.fraction,recent_fraction=0.,slot_limit=762)
  old=self.tail.pop(0);oldkeep,oldroute=self.plans.pop(0)
  for l in range(24):append_compact(self.sparse[l],CompactLayer(old[l],oldkeep[l],oldroute[l].long()))
  self.tail.append(torch.stack(xs));self.plans.append((keep,route.to(torch.uint8)))
  self.pending.clear();self.stats.clear();self.n+=1
  assert self.nbytes()+self.metadata_bytes()<=24*2*4*16*self.n*128*2//4
 def nbytes(self):return super().nbytes()+sum(t.numel()*t.element_size() for t in self.tail)
 def metadata_bytes(self):return super().metadata_bytes()+sum(a.numel()+b.numel() for a,b in self.plans)
