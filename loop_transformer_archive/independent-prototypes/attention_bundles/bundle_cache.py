"""Coherent token bundles: low {4}, high {1,2,4}; cumulative attention."""
import torch
from transformers.cache_utils import DynamicCache,DynamicLayer
from version_cache import load_codec,FTSAdapter
F=24*4*2*16*128*2;BASE=2*16*128*2;EXTRA=2*BASE
class BundleCache(DynamicCache):
 scope='global'
 def __init__(self,native,model,raw,stats,codec,method):
  super().__init__();self.layers=[DynamicLayer() for _ in range(96)];self.raw=raw;self.stats=stats;self.n=native.get_seq_length();self.calls=0;self.current={};self.observed={};self.root=[];self.extra=[];self.high=[];self.mass=[]
  source=[]
  for l in range(24):
   x=torch.stack([torch.stack([getattr(native.layers[r*24+l],name)[0] for r in range(4)]) for name in ['keys','values']]);source.append(x);self.mass.append(torch.stack([stats[r,l]['mass'] for r in range(4)]).float().mean((0,1)))
  keep=self.select(torch.ones(24,self.n,device='cuda',dtype=torch.bool))
  for l,x in enumerate(source):self.root.append(x[:,3].clone());self.extra.append(x[:,[0,1]][:,:,:,keep[l],:].permute(0,2,3,1,4).contiguous());self.high.append(keep[l].clone())
  self.audit=dict(policy='low {4}; high {1,2,4}; cumulative attention; K/V and heads tied within token/layer',scope=self.scope,prefill_high_by_layer=keep.sum(1).tolist());raw.clear();stats.clear();self.check();self.full_initial=F*self.n;self.initial_bytes=self.nbytes();self.initial_metadata=self.metadata_bytes()
 def select(self,eligible):
  capacity=(F*self.n//2-24*self.n*(BASE+5))//EXTRA;scores=torch.stack(self.mass).masked_fill(~eligible,-torch.inf);keep=torch.zeros_like(eligible)
  if self.scope=='global':
   keep.flatten()[scores.flatten().topk(capacity).indices]=True
  else:
   quotas=[capacity//24+int(l<capacity%24) for l in range(24)]
   for l,count in enumerate(quotas):
    assert count<=int(eligible[l].sum());keep[l,scores[l].topk(count).indices]=True
  assert bool(torch.isfinite(scores[keep]).all());return keep
 def get_seq_length(self,layer_idx=0):return self.n
 def get_mask_sizes(self,cache_position,layer_idx=0):return self.n+cache_position.shape[0],0
 def get_max_cache_shape(self,layer_idx=0):return -1
 def history(self,l,r):
  x=self.root[l]
  if r<2 and self.extra[l].shape[2]:
   idx=(self.high[l].long().cumsum(0)-1).clamp_min(0);value=self.extra[l][:,:,idx,r];x=torch.where(self.high[l][None,None,:,None],value,x)
  return x
 def update(self,k,v,layer_idx,cache_kwargs=None):
  r,l=divmod(layer_idx,24);self.current[r,l]=torch.stack((k[0],v[0]));x=self.history(l,r);return torch.cat((x[0][None],k),-2),torch.cat((x[1][None],v),-2)
 def attention(self,original,module,q,k,v,mask,*args,**kwargs):
  out,w=original(module,q,k,v,mask,*args,**kwargs);r,l=divmod(self.calls%96,24);self.calls+=1;self.observed[r,l]=w[0,:,0].float().mean(0);return out,w
 def finish(self):
  for l in range(24):self.mass[l]=torch.cat((self.mass[l],self.mass[l].new_zeros(1)))+torch.stack([self.observed[r,l] for r in range(4)]).mean(0)
  self.n+=1;eligible=torch.stack([torch.cat((h,torch.ones(1,device='cuda',dtype=torch.bool))) for h in self.high]);keep=self.select(eligible)
  for l in range(24):
   x=torch.stack([self.current[r,l] for r in range(4)],1);self.root[l]=torch.cat((self.root[l],x[:,3]),2);added=x[:,[0,1]].permute(0,2,3,1,4).contiguous();available=torch.cat((self.extra[l],added),2);self.extra[l]=available[:,:,keep[l,eligible[l]]].contiguous();self.high[l]=keep[l].clone()
  self.current.clear();self.observed.clear();self.raw.clear();self.stats.clear();self.check()
 def nbytes(self):return sum(t.numel()*t.element_size() for t in self.root+self.extra)
 def metadata_bytes(self):return sum(t.numel()*t.element_size() for t in self.mass+self.high)
 def check(self):assert self.nbytes()+self.metadata_bytes()<=F*self.n//2
class LocalBundleCache(BundleCache):scope='layer'
