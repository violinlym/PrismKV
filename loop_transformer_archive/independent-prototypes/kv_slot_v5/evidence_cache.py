"""Budget-sized recent window with decayed K/V-specific access evidence."""
import torch
from window_cache import WindowCache,FULL_TOKEN
from slot_cache_fast import SlotCache
MOMENT_TOKEN=24*2*16*4*4
class EvidenceCache(WindowCache):
 def __init__(self,*args,**kwargs):
  self.moments=None;self.pending_moments={};self.aged_moments=None;self.beta=.9
  # WindowCache initializes its own capacity; replace before its allocation pass.
  super().__init__(*args,**kwargs)
 def allocate(self,xs,errors,slots,positions):
  if self.initializing:
   n=xs[0].shape[2];available=n*FULL_TOKEN//4-n*24*2*16*(96*2+8)-8
   affordable=max(0,available//(FULL_TOKEN*3//4+MOMENT_TOKEN));self.window=min(32,max(1,n//32),affordable);self.header[0]=self.window
   reserve=(self.window*(FULL_TOKEN*3//4+MOMENT_TOKEN)+8+63)//64
   return SlotCache.allocate(self,xs,errors,slots-reserve,positions)
  if self.aged_moments is None:return SlotCache.allocate(self,xs,errors,slots,positions)
  # Full fixed-size decode candidate scoring; old-query evidence uses isotropic K approximation.
  upper=self.coarse(xs,errors,positions);ids=torch.arange(upper.numel(),device='cuda');current=self.fine(ids,upper,xs,errors,positions).reshape_as(upper)
  e=torch.stack(errors).float().reshape(24,2,16,1,4,4,32).square().sum(-1)
  axis=torch.stack([self.codec[l]['axis'] for l in range(24)])
  prop=torch.stack([self.codec[l]['propagation'].transpose(0,1) for l in range(24)])
  evidence=self.aged_moments/(1-self.beta**(self.window+1));historical=e*evidence[...,None]*prop[:,None,:,None,:,None]*axis[:,:,None,None,None,None]
  score=.5*current+.5*historical.reshape_as(current);keep=torch.zeros_like(score,dtype=torch.bool);keep.flatten()[score.flatten().topk(slots).indices]=True
  return keep,dict(slot_count=slots,slots_by_kind=keep.sum((0,2,3,4)).tolist(),selection='half current query proxy, half decayed K/V access evidence with isotropic K approximation')
 def attention(self,original,module,q,k,v,mask,*args,**kwargs):
  out,w=super().attention(original,module,q,k,v,mask,*args,**kwargs);r=((self.calls-1)//24)%4;l=module.layer_idx
  a=w[0,:,0,self.n:].float();values=v[0,:,self.n:].float();o=out[0,0].float();energy=(values-o[:,None]).square().sum(-1);qnorm=q[0,:,0].float().square().sum(-1)
  self.pending_moments[r,l]=torch.stack((a.square()*energy*qnorm[:,None]/(128*128),a.square()))
  return out,w
 def metadata_bytes(self):return super().metadata_bytes()+(self.moments.numel()*self.moments.element_size() if self.moments is not None else 0)
 def finish(self):
  values=torch.stack([torch.stack([self.pending_moments[r,l] for r in range(4)],-1) for l in range(24)])
  if self.moments is None:self.moments=torch.zeros_like(values)
  else:self.moments=torch.cat((self.moments,torch.zeros_like(values[:,:,:,:1])),3)
  self.moments=self.beta*self.moments+(1-self.beta)*values
  if values.shape[3]>self.window:
   self.aged_moments=self.moments[:,:,:,:1].clone();self.moments=self.moments[:,:,:,1:].contiguous()
  super().finish();self.pending_moments.clear();self.aged_moments=None
  assert self.nbytes()+self.metadata_bytes()<=FULL_TOKEN*self.get_seq_length()//4
