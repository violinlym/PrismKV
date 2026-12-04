"""Query-conditioned native-precision shared roots. No model training/quantization.
Ridge constraints preserve sampled loop attention responses; accuracy hypothesis.
"""
import torch
from transformers.cache_utils import DynamicCache,DynamicLayer
class FunctionalCache(DynamicCache):
 def __init__(self,native,stats,drop_fraction=0):
  super().__init__();self.layers=[DynamicLayer() for _ in range(96)];self.n=native.get_seq_length();self.stats=stats;self.pending={};self.calls=0;self.data=[];self.audit={'root_coverage':1.,'construction':'sampled attention-response ridge coalescing'}
  self.full_initial=24*2*4*16*self.n*128*2
  for l in range(24):
   x=torch.stack([torch.stack([getattr(native.layers[r*24+l],k)[0] for r in range(4)]) for k in ['keys','values']]);self.data.append(self.coalesce(x,stats[l]))
  self.stats.clear();self.initial_bytes=self.nbytes();self.initial_metadata=0
 def coalesce(self,x,observation):
  # x [2,R,H,N,D]; observations list of (queries, target attention output).
  q=torch.stack([v[0] for v in observation]).float();out=torch.stack([v[1] for v in observation]).float()
  R,H,W,D=q.shape;N=x.shape[-2]
  Q=q.permute(1,0,2,3).reshape(H,R*W,D)
  target=torch.einsum('rhqd,rhnd->rhqn',q,x[0].float()).permute(1,0,2,3).reshape(H,R*W,N)
  def solve(A,B):
   gram=A@A.transpose(-1,-2);ridge=.05*gram.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-8)
   return torch.linalg.solve(gram+ridge[:,None,None]*torch.eye(gram.shape[-1],device=A.device),B)
  base=x[0,3].float();residual=target-Q@base.transpose(-1,-2)
  key=(base+(Q.transpose(-1,-2)@solve(Q,residual)).transpose(-1,-2)).to(x.dtype)
  scores=Q@key.float().transpose(-1,-2)/D**.5
  # Each loop samples the last W causal query positions.
  pos=torch.arange(N-W,N,device=x.device).repeat(R)
  scores.masked_fill_(torch.arange(N,device=x.device)[None,None,:]>pos[None,:,None],-torch.inf)
  p=scores.softmax(-1);desired=out.permute(1,0,2,3).reshape(H,R*W,D)
  value=x[1,3].float();value=(value+p.transpose(-1,-2)@solve(p,desired-p@value)).to(x.dtype)
  return torch.stack((key,value))
 def get_seq_length(self,layer_idx=0):return self.n
 def get_mask_sizes(self,cache_position,layer_idx=0):return self.n+cache_position.shape[0],0
 def get_max_cache_shape(self,layer_idx=0):return -1
 def update(self,k,v,layer_idx,cache_kwargs=None):
  r,l=divmod(layer_idx,24);self.pending[r,l]=torch.stack((k[0],v[0]));out=torch.cat((self.data[l],self.pending[r,l]),-2)
  return out[0][None],out[1][None]
 def attention(self,original,module,q,k,v,mask,*a,**kw):
  out,w=original(module,q,k,v,mask,*a,**kw)
  self.stats.setdefault(module.layer_idx,[]).append((q[0].clone(),out[0].transpose(0,1).clone()))
  return out,w
 def finish(self):
  for l in range(24):
   x=torch.stack([torch.cat((self.data[l],self.pending[r,l]),-2) for r in range(4)],1)
   self.data[l]=self.coalesce(x,self.stats[l])
  self.stats.clear();self.pending.clear();self.n+=1
  assert self.nbytes()==24*2*16*self.n*128*2
 def nbytes(self):return sum(x.numel()*x.element_size() for x in self.data)
 def metadata_bytes(self):return 0
