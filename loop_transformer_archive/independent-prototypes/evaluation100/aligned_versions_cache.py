"""Aligned accessibility roots + globally allocated native exception versions."""
import json
from pathlib import Path
import torch
from aligned_cache import AlignedCache
from compact_directory import CompactLayer,append_compact
class AlignedVersionsCache(AlignedCache):
 def __init__(self,native,stats,drop_fraction=.08):
  saved={k:v.clone() for k,v in stats.items()}
  super().__init__(native,stats);self.stats=saved
  self.weights=json.loads((Path(__file__).parent/'risk_calibration.json').read_text())['weights']
  xs=[torch.stack([torch.stack([getattr(native.layers[r*24+l],k)[0] for r in range(4)]) for k in ['keys','values']]) for l in range(24)]
  target=(self.full_initial//4-self.metadata_bytes())//256
  self.sparse,self.audit=self.select(xs,target)
  self.stats.clear();self.initial_bytes=self.nbytes();self.initial_metadata=self.metadata_bytes()
  assert self.initial_bytes+self.initial_metadata<=self.full_initial//4
 def select(self,xs,target):
  N=xs[0].shape[-2];scores=[];risks=[]
  for l,x in enumerate(xs):
   a,b=self.affine[l];prediction=x[:,3:4].float()*a.float()+b.float();delta=x.float()-prediction
   q=self.stats[('q',l)];p=self.stats[('p',l)]
   if p.shape[-1]!=N:p=p[...,-N:]
   vk=x[1].float().square().sum(-1)
   sk=(delta[0].square()*q[:,:,None,:]).sum(-1)/128*vk*p.square()*self.weights[l][0]
   sv=delta[1].square().sum(-1)*p.square()*self.weights[l][1]
   score=torch.stack((sk,sv)).permute(0,2,3,1);score[...,3]=-torch.inf;scores.append(score)
   risks.append((p.square()*vk).sum(0)*max(self.weights[l]))
  risk=torch.stack(risks);base=24*2*16*N
  remove=max(int(24*16*N*.08),(base-target+1)//2)
  rank=risk.argsort(dim=1,stable=True).argsort(dim=1,stable=True);risk[rank>=8]=torch.inf
  assert remove<=int(torch.isfinite(risk).sum())
  alive=torch.ones_like(risk,dtype=torch.bool);alive.flatten()[risk.flatten().argsort(stable=True)[:remove]]=False
  keep=torch.zeros((24,2,16,N,4),device=risk.device,dtype=torch.bool);keep[...,3]=alive[:,None]
  extra=target-int(keep.sum());score=torch.stack(scores).masked_fill(~alive[:,None,:,:,None],-torch.inf)
  idx=score.flatten().argsort(descending=True,stable=True)[:extra];keep.flatten()[idx]=True
  assert int(keep.sum())==target
  route=torch.arange(4,device=risk.device).expand_as(keep).masked_fill(~keep,3)
  layers=[CompactLayer(x,keep[l],route[l]) for l,x in enumerate(xs)]
  return layers,dict(root_coverage=float(alive.float().mean()),layer_token_coverage=float(alive.any(1).float().mean()),extra_versions=extra,version_counts_by_layer=keep.sum((1,2,3,4)).tolist(),version_counts_by_kind=keep.sum((0,2,3,4)).tolist(),alignment='Affine base; native exceptions selected by calibrated output-error benefit')
 def update(self,k,v,layer_idx,cache_kwargs=None):
  r,l=divmod(layer_idx,24);self.pending[r,l]=torch.stack((k[0],v[0]));s=self.sparse[l]
  raw=s.read(r);a,b=self.affine[l][:,:,r]
  shared=((s.code>>(2*r))&3)==(s.count-1)
  transformed=(raw.float()*a.float()+b.float()).to(raw.dtype)
  old=torch.where(shared[...,None],transformed,raw)
  out=torch.cat((old,self.pending[r,l]),-2);return out[0][None],out[1][None]
 def finish(self):
  xs=[torch.stack([self.pending[r,l] for r in range(4)],1) for l in range(24)]
  added,_=self.select(xs,762)
  for old,new in zip(self.sparse,added):append_compact(old,new)
  self.pending.clear();self.stats.clear();self.n+=1
  assert self.nbytes()+self.metadata_bytes()<=24*2*4*16*self.n*128*2//4
 def metadata_bytes(self):return super().metadata_bytes()+(192 if hasattr(self,"weights") else 0)
