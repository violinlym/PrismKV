"""Native-version allocation with payload AND packed-directory budget <=25%."""
import torch
import json
from pathlib import Path
from transformers.cache_utils import DynamicCache,DynamicLayer
from head_facility_cache import FacilityCache as Parent
from compact_directory import CompactLayer,append_compact
from byte_slot_allocator import allocate_heads
class RiskFacilityCache(Parent):
 def __init__(self,native,stats,drop_fraction=.16):
  DynamicCache.__init__(self);self.layers=[DynamicLayer() for _ in range(96)]
  self.weights=json.loads((Path(__file__).parent/"risk_calibration.json").read_text())["weights"];self.fraction=drop_fraction
  self.n=native.get_seq_length();self.stats=stats;self.pending={};self.attention_calls=0
  xs=[];costs=[];drops=[]
  for l in range(24):
   x=torch.stack([torch.stack([getattr(native.layers[r*24+l],k)[0] for r in range(4)]) for k in ['keys','values']]);xs.append(x)
   cost,drop=self.cost(x,l);costs.append(cost);drops.append(drop)
  self.full_initial=sum(x.numel()*x.element_size() for x in xs)
  metadata=24*2*16*self.n*2
  target=(self.full_initial//4-metadata-192)//256
  selected,routes,self.audit=allocate_heads(torch.stack(costs),torch.stack(drops),drop_fraction=drop_fraction,slot_limit=target)
  self.sparse=[CompactLayer(x,selected[l],routes[l]) for l,x in enumerate(xs)]
  self.stats.clear();self.initial_bytes=self.nbytes();self.initial_metadata=self.metadata_bytes()
  assert self.initial_bytes+self.initial_metadata<=self.full_initial//4
 def update(self,k,v,layer_idx,cache_kwargs=None):
  r,l=divmod(layer_idx,24);self.pending[r,l]=torch.stack((k[0],v[0]))
  out=torch.cat((self.sparse[l].read(r),self.pending[r,l]),-2)
  return out[0][None],out[1][None]
 def attention(self,original,module,q,k,v,mask,*args,**kw):
  l=module.layer_idx;r=(self.attention_calls//24)%4
  live=self.sparse[l].count[0]>0;live=torch.cat((live,torch.ones_like(live[:,:1])),1)
  if mask is None:mask=torch.zeros((1,16,1,self.n+1),device=q.device,dtype=q.dtype)
  mask=mask.masked_fill(~live[None,:,None],torch.finfo(q.dtype).min)
  out,w=original(module,q,k,v,mask,*args,**kw)
  self.stats.setdefault(('q',l),torch.empty((4,16,128),device=q.device))[r]=q[0].float().square().mean(-2)
  self.stats.setdefault(('p',l),torch.empty((4,16,1),device=q.device))[r]=w[0,...,-1:].float().mean(-2)
  self.attention_calls+=1;return out,w
 def cost(self,x,l):
  cost,drop=super().cost(x,l)
  w=torch.tensor(self.weights[l],device=x.device,dtype=torch.float32)
  return cost*w[:,None,None,None,None],drop*max(self.weights[l])
 def finish(self):
  xs=[];costs=[];drops=[]
  for l in range(24):
   x=torch.stack([self.pending[r,l] for r in range(4)],1);xs.append(x)
   cost,drop=self.cost(x,l);costs.append(cost);drops.append(drop)
  selected,routes,_=allocate_heads(torch.stack(costs),torch.stack(drops),drop_fraction=self.fraction,recent_fraction=0.,slot_limit=762)
  for l in range(24):append_compact(self.sparse[l],CompactLayer(xs[l],selected[l],routes[l]))
  self.pending.clear();self.stats.clear();self.n+=1
  full=24*2*4*16*self.n*128*2
  assert self.nbytes()+self.metadata_bytes()<=full//4
 def nbytes(self):return sum(s.payload_bytes() for s in self.sparse)
 def metadata_bytes(self):return 192+sum(s.metadata_bytes() for s in self.sparse)
