"""Vectorized execution of the frozen slot algorithm; parity required before rollout."""
import torch
from slot_cache_exact import SlotCache as ReferenceCache,rotate,L,H,D,BLOCK
class SlotCache(ReferenceCache):
 def reconstruct(self,l,r):
  root=self.root[l].reshape(32,self.n,self.rank);c=self.codec[l];basis=c['basis'][:,r*D:(r+1)*D,:self.rank]
  decoder=c['decoder'][:,:self.rank,r*D:(r+1)*D] if 'decoder' in c else basis.transpose(1,2)
  x=(root@decoder+c['mean'][:,None,r*D:(r+1)*D]).view(2,H,self.n,D)
  if self.method!='codec128' and self.delta[l].numel():
   mask=self.mask[l][...,None];ptr=self.ptr[l][...,None];bits=torch.arange(r*4,r*4+4,device=mask.device);powers=1<<bits
   live=(mask&powers)!=0;idx=ptr+self.codec['popcount'][(mask&(powers-1)).long()].int();idx=idx.clamp_max(self.delta[l].shape[0]-1)
   correction=self.delta[l][idx.long()]*live[...,None]
   x+=correction.reshape(2,H,self.n,D)
  cos,sin=self.rope(torch.arange(self.n,device='cuda'));k=x[0]*cos[None].to(x.dtype)+rotate(x[0])*sin[None].to(x.dtype)
  return k[None],x[1][None]
 def allocate(self,xs,errors,slots,positions):
  if xs[0].shape[2]!=1:return super().allocate(xs,errors,slots,positions)
  q=torch.stack([torch.stack([self.stats[r,l]['q'][:,0].float() for r in range(4)]) for l in range(L)])
  a=torch.stack([torch.stack([self.stats[r,l]['a'][:,0,-1].float() for r in range(4)]) for l in range(L)])
  o=torch.stack([torch.stack([self.stats[r,l]['o'][:,0].float() for r in range(4)]) for l in range(L)])
  prop=torch.stack([self.codec[l]['propagation'] for l in range(L)])
  axis=torch.stack([self.codec[l]['axis'] for l in range(L)])
  x=torch.stack(xs);e=torch.stack(errors).float();cos,sin=self.rope(positions)
  qe=(q*cos[0]-rotate(q)*sin[0]).permute(0,2,1,3).reshape(L,H,4,4,32)
  dot=(qe*e[:,0,:,0].view(L,H,4,4,32)).sum(-1)
  v=x[:,1,:,0].float().view(L,H,4,128).permute(0,2,1,3)
  energy=(v-o).square().sum(-1).permute(0,2,1)
  aa=a.permute(0,2,1).square()[...,None];pp=prop.permute(0,2,1)[...,None]
  k=(aa*dot.square()*energy[...,None]/128)*pp*axis[:,0,None,None,None]
  ev=e[:,1,:,0].view(L,H,4,4,32).square().sum(-1)
  vv=(aa*ev*pp)*axis[:,1,None,None,None];vv=vv.clamp_min(0)*1.00001+1e-20
  values=torch.stack((k,vv),1).reshape(L,2,H,1,16).clamp_min(0)
  top=values.flatten().topk(slots)
  if bool(top.values[-1]<=0):return super().allocate(xs,errors,slots,positions)
  selected=top.indices;keep=torch.zeros_like(values,dtype=torch.bool).flatten();keep[selected]=True;keep=keep.view_as(values)
  return keep,dict(context_coverage=1.,slot_count=slots,slots_by_kind=keep.sum((0,2,3,4)).tolist(),decode_execution='vectorized full proxy; same top-k objective',retained_proxy_gain=float(values.flatten()[selected].sum()))
