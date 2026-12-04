"""Joint prefill root/slot allocation; fixed per-layer K/V root ranks during decode."""
import torch
from joint_root_diagnostic import AdaptiveCache
from slot_cache_fast import SlotCache as FastCache
class JointCache(AdaptiveCache):
 def encode(self,xs):
  if not hasattr(self,'root_ranks'):return super().encode(xs)
  roots=[];errors=[]
  for l,x in enumerate(xs):
   c=self.codec[l];n=x.shape[2];rr=[];ee=[]
   for k,rank in enumerate(self.root_ranks[l]):
    rows=slice(k*16,(k+1)*16);z=(x[k]-c['mean'][rows,None])@c['basis'][rows,:,:rank];recon=z@c['decoder'][rows,:rank]+c['mean'][rows,None];rr.append(z.reshape(-1));ee.append((x[k]-recon).reshape(16,n,16,32))
   roots.append(torch.cat(rr));errors.append(torch.stack(ee))
  return roots,errors
 def allocate(self,xs,errors,slots,positions):
  if hasattr(self,'selected_values'):
   keep,audit=super().allocate(xs,errors,slots,positions);del self.selected_values;return keep,audit
  return FastCache.allocate(self,xs,errors,slots,positions)
 def append_storage(self,roots,errors,keep,initial=False):
  if initial:return super().append_storage(roots,errors,keep,initial=True)
  for l in range(24):
   parts=[];offset=0;new_offset=0
   for rank in self.root_ranks[l]:
    size=16*self.n*rank;new_size=16*rank;old=self.root[l][offset:offset+size].view(16,self.n,rank);new=roots[l][new_offset:new_offset+new_size].view(16,1,rank);parts.append(torch.cat((old,new),1).reshape(-1));offset+=size;new_offset+=new_size
   self.root[l]=torch.cat(parts);m=keep[l];mask=sum(m[...,b].int()*(1<<b) for b in range(16));counts=m.sum(-1).flatten();ptr=(counts.cumsum(0)-counts+self.delta[l].shape[0]).view_as(mask).int();self.mask[l]=torch.cat((self.mask[l],mask),2);self.ptr[l]=torch.cat((self.ptr[l],ptr),2);self.delta[l]=torch.cat((self.delta[l],errors[l][m]))
 def finish(self):return FastCache.finish(self)
