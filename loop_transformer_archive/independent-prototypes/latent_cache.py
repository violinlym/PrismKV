"""Store native BF16 pre-QKV states; rematerialize K/V by original projections.
Ouro MHA: one 2048-d state generates 2048-d K plus 2048-d V.
Two latent versions cost exactly one native KV round. No low-rank approximation.
"""
import torch
from transformers.cache_utils import DynamicCache,DynamicLayer
class LatentCache(DynamicCache):
 def __init__(self,native,model,hidden):
  super().__init__();self.layers=[DynamicLayer() for _ in range(96)];self.n=native.get_seq_length();self.model=model;self.hidden=hidden
  self.data=[torch.stack((hidden[0,l][0],hidden[3,l][0])).clone() for l in range(24)]
  hidden.clear();self.initial_bytes=self.nbytes();self.full_initial=24*2*4*16*self.n*128*2
  assert self.initial_bytes==self.full_initial//4
 def get_seq_length(self,layer_idx=0):return self.n
 def get_mask_sizes(self,cache_position,layer_idx=0):return self.n+cache_position.shape[0],0
 def get_max_cache_shape(self,layer_idx=0):return -1
 def project(self,l,r):
  h=self.data[l][0 if r==0 else 1][None];a=self.model.model.layers[l].self_attn
  k=a.k_proj(h).view(1,self.n,16,128).transpose(1,2)
  v=a.v_proj(h).view(1,self.n,16,128).transpose(1,2)
  cos,sin=self.model.model.rotary_emb(h,torch.arange(self.n,device=h.device)[None])
  left,right=k.chunk(2,-1);rotate=torch.cat((-right,left),-1)
  k=k*cos[:,None]+rotate*sin[:,None]
  return k,v
 def update(self,k,v,layer_idx,cache_kwargs=None):
  r,l=divmod(layer_idx,24);oldk,oldv=self.project(l,r)
  return torch.cat((oldk,k),-2),torch.cat((oldv,v),-2)
 def finish(self):
  for l in range(24):self.data[l]=torch.cat((self.data[l],torch.stack((self.hidden[0,l][0],self.hidden[3,l][0]))),1)
  self.hidden.clear();self.n+=1
  assert self.nbytes()==24*2*self.n*2048*2
 def nbytes(self):return sum(x.numel()*x.element_size() for x in self.data)
