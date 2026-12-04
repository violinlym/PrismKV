"""Native-version allocation with payload AND packed-directory budget <=25%."""
import torch
from transformers.cache_utils import DynamicCache,DynamicLayer
from head_facility_cache import FacilityCache as Parent
from compact_directory import CompactLayer
from byte_slot_allocator import allocate_heads
class ByteFacilityCache(Parent):
 def __init__(self,native,stats,drop_fraction=.16):
  DynamicCache.__init__(self);self.layers=[DynamicLayer() for _ in range(96)]
  self.n=native.get_seq_length();self.stats=stats;self.pending={};self.attention_calls=0
  xs=[];costs=[];drops=[]
  for l in range(24):
   x=torch.stack([torch.stack([getattr(native.layers[r*24+l],k)[0] for r in range(4)]) for k in ['keys','values']]);xs.append(x)
   cost,drop=self.cost(x,l);costs.append(cost);drops.append(drop)
  self.full_initial=sum(x.numel()*x.element_size() for x in xs)
  metadata=24*2*16*self.n*2
  target=(self.full_initial//4-metadata)//256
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
 def finish(self):
  roots=[];risks=[]
  for l in range(24):
   x=torch.stack([self.pending[r,l] for r in range(4)],1);cost,drop=self.cost(x,l)
   root=cost.sum(-2).argmin(-1);z=x.permute(0,2,3,1,4)
   roots.append(z.gather(-2,root[...,None,None].expand(-1,-1,-1,1,128)).squeeze(-2));risks.append(drop)
  # Per new token: 768 roots *256 bytes, 1536 directory bytes.
  # Drop 3 K/V head pairs (6 roots) to pay metadata exactly.
  risk=torch.stack(risks);alive=torch.ones_like(risk,dtype=torch.bool)
  alive.flatten()[risk.flatten().argsort(stable=True)[:3]]=False
  for l in range(24):self.sparse[l].append_root(roots[l],alive[l])
  self.pending.clear();self.stats.clear();self.n+=1
  full=24*2*4*16*self.n*128*2
  assert self.nbytes()+self.metadata_bytes()<=full//4
 def nbytes(self):return sum(s.payload_bytes() for s in self.sparse)
 def metadata_bytes(self):return sum(s.metadata_bytes() for s in self.sparse)
