"""Diagnostic: exact sampled-head attention error, groupwise version allocation."""
import torch
from nonlinear_set_cache import FlexibleSetCache,load_codec,UniformVersionCache,FTSAdapter,rotate
class HeadSetCache(FlexibleSetCache):
 def allocate(self,xs,slots,positions):
  if xs[0].shape[2]==1:return super().allocate(xs,slots,positions)
  n=xs[0].shape[2];cos,sin=self.rope(positions);mapping=[]
  for mask in range(1,16):
   row=[]
   for r in range(4):
    selected=0
    for version in list(range(r))+list(range(3,r-1,-1)):
     if mask&(1<<version):selected=version
    row.append(selected)
   mapping.append(row)
  allcost=[]
  for l,x in enumerate(xs):
   pair={}
   for r in range(4):
    st=self.stats[r,l];q=st['q'].float();a=st['a'].float();o=st['o'].float();truthv=x[1,:,:,r].float();causal=a>0
    for source in range(4):
     if source==r:pair[r,source]=torch.zeros(2,16,device='cuda');continue
     k=x[0,:,:,source].float();kr=k*cos[None]+rotate(k)*sin[None];logits=q@kr.transpose(-1,-2)/(128**.5);changed=logits.masked_fill(~causal,-torch.inf).softmax(-1);ok=changed@truthv;ov=a@x[1,:,:,source].float();cost=torch.stack(((ok-o).square().sum(-1).mean(-1),(ov-o).square().sum(-1).mean(-1)));pair[r,source]=cost*self.codec[l]['propagation'][r][None]
   allcost.append(torch.stack([sum(pair[r,source] for r,source in enumerate(row)) for row in mapping]))
  costs=torch.stack(allcost,1).reshape(15,-1);counts=torch.tensor([m.bit_count()-1 for m in range(1,16)],device='cuda');best=[];bestmask=[]
  for count in range(4):
   options=torch.where(counts==count)[0];v,idx=costs[options].min(0);best.append(v);bestmask.append(options[idx]+1)
  best=torch.stack(best);bestmask=torch.stack(bestmask);groups=torch.arange(best.shape[1],device='cuda');units=torch.arange(4,device='cuda')[:,None];budget=slots//n;lo=0.;hi=float(best.max())+1e-20
  for _ in range(28):
   price=(lo+hi)/2;k=(best+price*units).argmin(0)
   if int(k.sum())>budget:lo=price
   else:hi=price
  k=(best+hi*units).argmin(0);remaining=budget-int(k.sum())
  while remaining:
   nxt=(k+1).clamp_max(3);gain=best[k,groups]-best[nxt,groups];gain[k==3]=-torch.inf;number=min(remaining,int((k<3).sum()));chosen=gain.topk(number).indices;k[chosen]+=1;remaining-=number
  mask=bestmask[k,groups].reshape(24,2,16,1).expand(-1,-1,-1,n);keep=torch.stack([(mask&(1<<r))!=0 for r in range(4)],-1)
  return keep,dict(slot_count=budget*n,slots_by_kind=(keep.sum((0,2,3,4))-24*16*n).tolist(),groups_by_extra_count=torch.bincount(k,minlength=4).tolist(),context_coverage=1.,policy='head/layer/KV exact sampled attention error; no token-specific allocation in this diagnostic')
