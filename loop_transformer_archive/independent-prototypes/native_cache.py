"""Native BF16 baselines and token-specific representative baseline."""
import torch
from transformers.cache_utils import DynamicCache,DynamicLayer
class NativeCache(DynamicCache):
 def __init__(self,native,method):
  super().__init__();self.layers=[DynamicLayer() for _ in range(96)];self.n=native.get_seq_length();self.method=method;self.data=[];self.pending={}
  for l in range(24):
   x=torch.stack([torch.stack([getattr(native.layers[r*24+l],k)[0] for r in range(4)]) for k in ['keys','values']])
   self.data.append(self.pack(x))
  self.full_initial=24*2*4*self.data[0].shape[2]*self.n*self.data[0].shape[-1]*2
  self.initial_bytes=self.nbytes()
 def pack(self,x):
  if self.method=='full':return x.clone()
  if self.method=='fts':return x[:,[0,3]].clone()
  if self.method=='single':return x[:,3:4].clone()
  if self.method=='medoid':
   z=x.float().permute(0,2,3,1,4)
   cost=(z[...,None,:]-z[...,None,:,:]).square().mean(-1).sum(-1)
   r=cost.argmin(-1)
   return x.gather(1,r[:,None,:,:,None].expand(-1,1,-1,-1,x.shape[-1])).clone()
  raise ValueError(self.method)
 def get_seq_length(self,layer_idx=0):return self.n
 def get_mask_sizes(self,cache_position,layer_idx=0):return self.n+cache_position.shape[0],0
 def get_max_cache_shape(self,layer_idx=0):return -1
 def update(self,k,v,layer_idx,cache_kwargs=None):
  r,l=divmod(layer_idx,24);x=torch.stack([k[0],v[0]]);self.pending[r,l]=x
  s=r if self.method=='full' else (0 if r==0 else 1) if self.method=='fts' else 0
  out=torch.cat((self.data[l][:,s],x),-2)
  return out[0][None],out[1][None]
 def finish(self):
  for l in range(24):
   x=torch.stack([self.pending[r,l] for r in range(4)],1)
   self.data[l]=torch.cat((self.data[l],self.pack(x)),-2)
  self.pending.clear();self.n+=1
 def nbytes(self):return sum(x.numel()*x.element_size() for x in self.data)

class ExactFTSCache(NativeCache):
 """Frozen upstream odd-N special case: latest token keeps all four loops."""
 def __init__(self,native):
  self.tails=[]
  super().__init__(native,'fts')
  for l in range(24):
   self.tails.append(torch.stack([torch.stack([getattr(native.layers[r*24+l],k)[0,:,-1:] for r in [1,2]]) for k in ['keys','values']]) if self.n%2 else None)
  self.initial_bytes=self.nbytes()
 def update(self,k,v,layer_idx,cache_kwargs=None):
  r,l=divmod(layer_idx,24);x=torch.stack([k[0],v[0]]);self.pending[r,l]=x
  old=self.data[l][:,0 if r==0 else 1]
  if self.n%2 and r in (1,2):old=torch.cat((old[...,:-1,:],self.tails[l][:,r-1]),-2)
  out=torch.cat((old,x),-2)
  return out[0][None],out[1][None]
 def finish(self):
  for l in range(24):
   x=torch.stack([self.pending[r,l] for r in range(4)],1)
   self.data[l]=torch.cat((self.data[l],x[:,[0,3]]),-2)
   self.tails[l]=x[:,[1,2]].clone() if (self.n+1)%2 else None
  self.pending.clear();self.n+=1
 def nbytes(self):return super().nbytes()+sum(x.numel()*x.element_size() for x in self.tails if x is not None)
