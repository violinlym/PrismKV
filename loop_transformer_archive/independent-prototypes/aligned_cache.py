"""Affine-aligned shared roots. BF16 values and parameters; no quantization.
A limited native baseline to test whether version alignment, not similarity alone,
can improve substitutability. All parameters and compact routing are charged.
"""
import torch
from transformers.cache_utils import DynamicCache,DynamicLayer
from compact_directory import CompactLayer
from byte_facility_cache import ByteFacilityCache
class AlignedCache(ByteFacilityCache):
 def __init__(self,native,stats,drop_fraction=.0):
  DynamicCache.__init__(self);self.layers=[DynamicLayer() for _ in range(96)];self.n=native.get_seq_length();self.stats=stats;self.pending={};self.attention_calls=0
  xs=[];risks=[];self.affine=[]
  for l in range(24):
   x=torch.stack([torch.stack([getattr(native.layers[r*24+l],k)[0] for r in range(4)]) for k in ['keys','values']]);xs.append(x)
   src=x[:,3:4].float();target=x.float();xm=src.mean(-2,keepdim=True);ym=target.mean(-2,keepdim=True)
   gain=((src-xm)*(target-ym)).mean(-2,keepdim=True)/((src-xm).square().mean(-2,keepdim=True)+1e-5)
   bias=ym-gain*xm;gain[:,3]=1.;bias[:,3]=0.
   self.affine.append(torch.stack((gain,bias)).to(torch.bfloat16))
   _,risk=super().cost(x,l);risks.append(risk)
  self.full_initial=sum(x.numel()*x.element_size() for x in xs)
  params=sum(t.numel()*t.element_size() for t in self.affine)
  metadata=24*2*16*self.n*2
  target=(self.full_initial//4-params-metadata)//256
  remove=(24*2*16*self.n-target+1)//2
  risk=torch.stack(risks);rank=risk.argsort(dim=1,stable=True).argsort(dim=1,stable=True);risk[rank>=8]=torch.inf
  assert remove<=int(torch.isfinite(risk).sum())
  alive=torch.ones_like(risk,dtype=torch.bool);alive.flatten()[risk.flatten().argsort(stable=True)[:remove]]=False
  self.sparse=[]
  for l,x in enumerate(xs):
   keep=torch.zeros((2,16,self.n,4),device=x.device,dtype=torch.bool);keep[...,3]=alive[l]
   routes=torch.full(keep.shape,3,device=x.device,dtype=torch.long)
   self.sparse.append(CompactLayer(x,keep,routes))
  self.stats.clear();self.audit=dict(root_coverage=float(alive.float().mean()),layer_token_coverage=float(alive.any(1).float().mean()),parameter_bytes=params,alignment='Prompt-fitted diagonal affine map from last-loop root')
  self.initial_bytes=self.nbytes();self.initial_metadata=self.metadata_bytes()
  assert self.initial_bytes+self.initial_metadata<=self.full_initial//4
 def update(self,k,v,layer_idx,cache_kwargs=None):
  r,l=divmod(layer_idx,24);self.pending[r,l]=torch.stack((k[0],v[0]))
  base=self.sparse[l].read(r);a,b=self.affine[l][:,:,r]
  old=(base.float()*a.float()+b.float()).to(base.dtype)
  out=torch.cat((old,self.pending[r,l]),-2);return out[0][None],out[1][None]
 def finish(self):
  risks=[];roots=[]
  for l in range(24):
   x=torch.stack([self.pending[r,l] for r in range(4)],1);roots.append(x[:,3])
   _,risk=super().cost(x,l);risks.append(risk)
  risk=torch.stack(risks);alive=torch.ones_like(risk,dtype=torch.bool);alive.flatten()[risk.flatten().argsort(stable=True)[:3]]=False
  for l in range(24):self.sparse[l].append_root(roots[l],alive[l])
  self.pending.clear();self.stats.clear();self.n+=1
  assert self.nbytes()+self.metadata_bytes()<=24*2*4*16*self.n*128*2//4
 def metadata_bytes(self):return sum(s.metadata_bytes() for s in self.sparse)+sum(a.numel()*a.element_size() for a in self.affine)
