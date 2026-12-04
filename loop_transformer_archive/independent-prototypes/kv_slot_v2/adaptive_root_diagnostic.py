"""Prefill-only diagnostic; variable K/V/layer base ranks, constant byte budget."""
import torch
from slot_cache_fast import SlotCache
from slot_cache_exact import rotate
class AdaptiveCache(SlotCache):
 def encode(self,xs):
  roots128=[];allerrors=[];costs=[];n=xs[0].shape[2];positions=torch.arange(n,device='cuda')
  for l,x in enumerate(xs):
   c=self.codec[l];z=x.reshape(32,n,512);roots128.append((z-c['mean'][:,None])@c['basis'])
  for rank in [64,96,128]:
   errors=[]
   for l,x in enumerate(xs):
    c=self.codec[l];recon=roots128[l][...,:rank]@c['decoder'][:,:rank]+c['mean'][:,None];errors.append((x.reshape(32,n,512)-recon).view(2,16,n,16,32))
   upper=self.coarse(xs,errors,positions);sums=[];stride=2*16*n*16
   for l in range(24):
    idx=torch.arange(stride,device='cuda')+l*stride
    sums.append(self.fine(idx,upper,xs,errors,positions).reshape(2,-1).sum(-1))
   costs.append(torch.stack(sums).cpu());allerrors.append(errors)
  # Exact small multiple-choice DP: 48 groups; 48 increments, each 32 dimensions.
  cost=torch.stack(costs).reshape(3,48).double();dp={0:(0.,[])}
  for group in range(48):
   nxt={}
   for used,(value,path) in dp.items():
    for extra in range(3):
     if used+extra>48:continue
     score=value-float(cost[extra,group])
     if used+extra not in nxt or score>nxt[used+extra][0]:nxt[used+extra]=(score,path+[extra])
   dp=nxt
  choices=dp[48][1];self.root_ranks=[[64+32*choices[l*2+k] for k in range(2)] for l in range(24)];self.rank_header=torch.tensor(self.root_ranks,device='cuda',dtype=torch.uint8)
  roots=[];errors=[]
  for l in range(24):
   z=roots128[l].reshape(2,16,n,128);roots.append(torch.cat([z[k,:,:,:self.root_ranks[l][k]].reshape(-1) for k in range(2)]));errors.append(torch.stack([allerrors[choices[l*2+k]][l][k] for k in range(2)]))
  return roots,errors
 def allocate(self,xs,errors,slots,positions):
  keep,audit=super().allocate(xs,errors,slots-1,positions);audit['base_ranks']=self.root_ranks;audit['header_bytes']=48;return keep,audit
 def metadata_bytes(self):return super().metadata_bytes()+self.rank_header.numel()*self.rank_header.element_size()
 def reconstruct(self,l,r):
  c=self.codec[l];pieces=[];offset=0
  for k,rank in enumerate(self.root_ranks[l]):
   count=16*self.n*rank;root=self.root[l][offset:offset+count].view(16,self.n,rank);offset+=count;rows=slice(k*16,(k+1)*16)
   pieces.append(root@c['decoder'][rows,:rank,r*128:(r+1)*128]+c['mean'][rows,None,r*128:(r+1)*128])
  x=torch.stack(pieces)
  if self.delta[l].numel():
   mask=self.mask[l][...,None];ptr=self.ptr[l][...,None];bits=torch.arange(r*4,r*4+4,device='cuda');powers=1<<bits;live=(mask&powers)!=0;idx=ptr+self.codec['popcount'][(mask&(powers-1)).long()].int();idx=idx.clamp_max(self.delta[l].shape[0]-1);x+=(self.delta[l][idx.long()]*live[...,None]).reshape(2,16,self.n,128)
  cos,sin=self.rope(torch.arange(self.n,device='cuda'));k=x[0]*cos[None].to(x.dtype)+rotate(x[0])*sin[None].to(x.dtype);return k[None],x[1][None]
 def finish(self):raise NotImplementedError('Diagnostic only: no autoregressive allocation implementation yet')
