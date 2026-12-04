"""Diagnostic: regenerate high-risk early-loop versions from token IDs.
Only last-loop KV persists. Replay scratch/compute reported separately.
Token IDs add 4*N bytes beyond exactly one KV round; NOT strict 25% total yet.
"""
import torch,time
from transformers.cache_utils import DynamicCache,DynamicLayer
from native_cache import NativeCache
class ReplayCache(NativeCache):
 def __init__(self,native,model,ids,depth):
  super().__init__(native,'single');self.model=model;self.ids=torch.tensor(ids,dtype=torch.int32);self.depth=depth;self.replay=None;self.replay_seconds=0.;self.next_token=None
 def rebuild(self):
  start=time.perf_counter();ids=self.ids.long().to('cuda')[None];m=self.model.model;h=m.embed_tokens(ids);N=h.shape[1]
  pos=torch.arange(N,device=h.device);rot=m.rotary_emb(h,pos[None]);mask=torch.full((N,N),torch.finfo(h.dtype).min,device=h.device,dtype=h.dtype).triu(1)[None,None]
  c=DynamicCache();c.layers=[DynamicLayer() for _ in range(self.depth)]
  for layer in m.layers[:self.depth]:h=layer(h,attention_mask=mask,position_ids=pos[None],past_key_value=c,use_cache=True,cache_position=pos,position_embeddings=rot,current_ut=0)
  self.replay=c;torch.cuda.synchronize();self.replay_seconds+=time.perf_counter()-start
 def update(self,k,v,layer_idx,cache_kwargs=None):
  r,l=divmod(layer_idx,24);x=torch.stack((k[0],v[0]));self.pending[r,l]=x
  if r==0 and l<self.depth:
   state=self.replay.layers[l];old=torch.stack((state.keys[0],state.values[0]))
  else:old=self.data[l][:,0]
  out=torch.cat((old,x),-2)
  if r==0 and l==self.depth-1:self.replay=None
  return out[0][None],out[1][None]
 def finish(self):
  super().finish();self.ids=torch.cat((self.ids,torch.tensor([self.next_token],dtype=torch.int32)))
 def metadata_bytes(self):return self.ids.numel()*self.ids.element_size()
