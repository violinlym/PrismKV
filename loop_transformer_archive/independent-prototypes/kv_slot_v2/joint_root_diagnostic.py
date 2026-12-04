"""Prefill-only diagnostic; variable K/V/layer base ranks, constant byte budget."""
import torch
from slot_cache_fast import SlotCache
from slot_cache_exact import rotate
class AdaptiveCache(SlotCache):
 def encode(self,xs):
  roots128=[];allerrors=[];costs=[];allvalues=[];n=xs[0].shape[2];positions=torch.arange(n,device='cuda')
  for l,x in enumerate(xs):
   c=self.codec[l];z=x.reshape(32,n,512);roots128.append((z-c['mean'][:,None])@c['basis'])
  for rank in [64,96,128]:
   errors=[]
   for l,x in enumerate(xs):
    c=self.codec[l];recon=roots128[l][...,:rank]@c['decoder'][:,:rank]+c['mean'][:,None];errors.append((x.reshape(32,n,512)-recon).view(2,16,n,16,32))
   upper=self.coarse(xs,errors,positions);sums=[];stride=2*16*n*16
   localvalues=[]
   for l in range(24):
    idx=torch.arange(stride,device='cuda')+l*stride
    fine=self.fine(idx,upper,xs,errors,positions).reshape(2,16,n,16);localvalues.append(fine);sums.append(fine.sum((1,2,3)))
   costs.append(torch.stack(sums).cpu());allerrors.append(errors);allvalues.append(torch.stack(localvalues))
  # Lagrangian joint selection of root rank and independently stored residuals.
  scores=torch.stack(allvalues).reshape(3,48,-1);rootbytes=torch.tensor([64,96,128],device='cuda')[:,None]*(16*n*2)
  available=self.full_initial//4-24*2*16*n*8-48
  def choose(price):
   objective=(scores.clamp_max(price*64)).sum(-1)+price*rootbytes
   choice=objective.argmin(0);groups=torch.arange(48,device='cuda');selected=scores[choice,groups]
   bytecost=rootbytes[:,0][choice].sum()+64*(selected>price*64).sum()
   return choice,int(bytecost)
  lo=0.;hi=float(scores.max())/64+1e-20
  for _ in range(28):
   mid=(lo+hi)/2;choices,cost=choose(mid)
   if cost>available:lo=mid
   else:hi=mid
  choices,cost=choose(hi);choices=choices.tolist()
  self.selected_values=torch.stack([allvalues[choices[l*2+k]][l,k] for l in range(24) for k in range(2)]).reshape(24,2,16,n,16)
  self.root_ranks=[[64+32*choices[l*2+k] for k in range(2)] for l in range(24)];self.rank_header=torch.tensor(self.root_ranks,device='cuda',dtype=torch.uint8)
  roots=[];errors=[]
  for l in range(24):
   z=roots128[l].reshape(2,16,n,128);roots.append(torch.cat([z[k,:,:,:self.root_ranks[l][k]].reshape(-1) for k in range(2)]));errors.append(torch.stack([allerrors[choices[l*2+k]][l][k] for k in range(2)]))
  return roots,errors
 def allocate(self,xs,errors,slots,positions):
  count=slots-1;keep=torch.zeros_like(self.selected_values,dtype=torch.bool);idx=self.selected_values.flatten().topk(count).indices;keep.flatten()[idx]=True
  return keep,dict(slot_count=count,slots_by_kind=keep.sum((0,2,3,4)).tolist(),base_ranks=self.root_ranks,header_bytes=48,diagnostic='joint root/residual proxy-byte optimization; full fine scoring')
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
