"""Over-budget diagnostic only: compressed prefix, exact newly appended K/V."""
import torch
from slot_cache_fast import SlotCache
class ExactTailCache(SlotCache):
 def __init__(self,*args,**kwargs):
  self.tail={};self.tail_n=0;super().__init__(*args,**kwargs)
 def get_seq_length(self,layer_idx=0):return self.n+self.tail_n
 def get_mask_sizes(self,cache_position,layer_idx=0):return self.n+self.tail_n+cache_position.shape[0],0
 def update(self,k,v,layer_idx,cache_kwargs=None):
  r,l=divmod(layer_idx,24);oldk,oldv=self.reconstruct(l,r)
  if layer_idx in self.tail:
   tk,tv=self.tail[layer_idx];k=torch.cat((tk,k),-2);v=torch.cat((tv,v),-2)
  self.tail[layer_idx]=(k.clone(),v.clone());return torch.cat((oldk,k),-2),torch.cat((oldv,v),-2)
 def finish(self):self.tail_n+=1;self.raw.clear();self.stats.clear()
 def nbytes(self):return super().nbytes()+sum(t.numel()*t.element_size() for pair in self.tail.values() for t in pair)
