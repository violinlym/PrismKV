"""Budgeted exact recent window plus independent historical K/V residual slots."""
import torch
from slot_cache_fast import SlotCache
from slot_cache_exact import rotate
FULL_TOKEN=24*4*2*16*128*2
class WindowCache(SlotCache):
 def __init__(self,*args,**kwargs):
  self.tail=[];self.window=min(4,max(0,(args[0].get_seq_length()-1)//16));self.header=torch.tensor([self.window,0],device='cuda',dtype=torch.int32);self.initializing=True
  super().__init__(*args,**kwargs);self.initializing=False
 def allocate(self,xs,errors,slots,positions):
  if self.initializing:
   reserve=(self.window*FULL_TOKEN*3//4+8+63)//64;slots-=reserve
   if slots<0:raise ValueError('Prefix too short for this window and root rank')
  return super().allocate(xs,errors,slots,positions)
 def tail_length(self):return self.tail[0].shape[2] if self.tail else 0
 def get_seq_length(self,layer_idx=0):return self.n+self.tail_length()
 def get_mask_sizes(self,cache_position,layer_idx=0):return self.get_seq_length()+cache_position.shape[0],0
 def nbytes(self):return super().nbytes()+sum(t.numel()*t.element_size() for t in self.tail)
 def metadata_bytes(self):return super().metadata_bytes()+self.header.numel()*self.header.element_size()
 def update(self,k,v,layer_idx,cache_kwargs=None):
  r,l=divmod(layer_idx,24);oldk,oldv=self.reconstruct(l,r)
  if self.tail:
   t=self.tail[l][...,r*128:(r+1)*128];cos,sin=self.rope(torch.arange(self.n,self.get_seq_length(),device='cuda'));tk=t[0]*cos[None].to(t.dtype)+rotate(t[0])*sin[None].to(t.dtype);oldk=torch.cat((oldk,tk[None]),-2);oldv=torch.cat((oldv,t[1][None]),-2)
  return torch.cat((oldk,k),-2),torch.cat((oldv,v),-2)
 def attention(self,original,module,q,k,v,mask,*args,**kwargs):
  out,w=original(module,q,k,v,mask,*args,**kwargs);r=(self.calls//24)%4;l=module.layer_idx;self.calls+=1
  index=self.n if self.tail_length()==self.window else w.shape[-1]-1
  self.stats[r,l]={'q':q[0].detach(),'a':w[0,...,index:index+1].detach(),'o':out[0].transpose(0,1).detach()};return out,w
 def finish(self):
  current=self.raw_vectors()
  if not self.tail:self.tail=[x.clone() for x in current]
  else:self.tail=[torch.cat((old,x),2) for old,x in zip(self.tail,current)]
  if self.tail_length()>self.window:
   aged=[x[:,:,:1].clone() for x in self.tail];self.tail=[x[:,:,1:].contiguous() for x in self.tail];roots,errors=self.encode(aged)
   budget=FULL_TOKEN*(self.n+1+self.window)//4;fixed=self.nbytes()+self.metadata_bytes()+sum(z.numel()*2 for z in roots)+24*2*16*8;slots=(budget-fixed)//64;assert slots>=0
   keep,audit=self.allocate(aged,errors,slots,torch.tensor([self.n],device='cuda'));self.append_storage(roots,errors,keep);self.n+=1
   self.audit.setdefault('decode_slots_by_kind',[0,0]);self.audit['decode_slots_by_kind']=[a+b for a,b in zip(self.audit['decode_slots_by_kind'],audit.get('slots_by_kind',[0,0]))]
  self.header[1]=self.tail_length();self.raw.clear();self.stats.clear();assert self.nbytes()+self.metadata_bytes()<=FULL_TOKEN*self.get_seq_length()//4
