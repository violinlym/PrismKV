"""Budgeted version-set selection; original BF16 data and one-byte bitmaps."""
import torch
from version_cache_shared import VersionCache,rotate,load_codec,UniformVersionCache,FTSAdapter
class SetCache(VersionCache):
 def allocate(self,xs,slots,positions):
  cos,sin=self.rope(positions);allcost=[]
  mapping=[]
  for mask in range(8):
   row=[]
   for r in [1,2,3]:
    selected=0
    for version in {1:[3,2,1],2:[1,3,2],3:[1,2,3]}[r]:
     if mask&(1<<(version-1)):selected=version
    row.append(selected)
   mapping.append(row)
  for l,x in enumerate(xs):
   pair={}
   for r in [1,2,3]:
    st=self.stats[r,l];q=st['q'].float();a=st['a'].float();o=st['o'].float();qe=q[:,:,None]*cos[None,None]-rotate(q)[:,:,None]*sin[None,None];energy=(x[1,:,:,r].float()[:,None]-o[:,:,None]).square().sum(-1)
    for source in range(4):
     e=x[:,:,:,r].float()-x[:,:,:,source].float();dot=(qe*e[0][:,None]).sum(-1).square();k=(a.square()*dot*energy/128).mean(1);v=a.square().mean(1)*e[1].square().sum(-1);pair[r,source]=torch.stack((k,v))*self.codec[l]['propagation'][r][None,:,None]
   allcost.append(torch.stack([sum(pair[r,source] for r,source in zip([1,2,3],row)) for row in mapping]))
  # Arrange options x all K/V/layer/head/token groups.
  costs=torch.stack(allcost,1).reshape(8,-1);counts=torch.tensor([m.bit_count() for m in range(8)],device='cuda');best=[];bestmask=[]
  for count in range(4):
   options=torch.where(counts==count)[0];values,idx=costs[options].min(0);best.append(values);bestmask.append(options[idx])
  best=torch.stack(best);bestmask=torch.stack(bestmask);groups=torch.arange(best.shape[1],device='cuda');units=torch.arange(4,device='cuda')[:,None]
  lo=0.;hi=float(best.max())+1e-20
  for _ in range(28):
   price=(lo+hi)/2;k=(best+price*units).argmin(0)
   if int(k.sum())>slots:lo=price
   else:hi=price
  k=(best+hi*units).argmin(0);remaining=slots-int(k.sum())
  while remaining:
   nxt=(k+1).clamp_max(3);gain=best[k,groups]-best[nxt,groups];gain[k==3]=-torch.inf;number=min(remaining,int((k<3).sum()));assert number>0;selected=gain.topk(number).indices;k[selected]+=1;remaining-=number
  mask=bestmask[k,groups].reshape(24,2,16,xs[0].shape[2]);keep=torch.stack([(mask&(1<<r))!=0 for r in range(3)],-1);assert int(keep.sum())==slots
  return keep,dict(slot_count=slots,slots_by_kind=keep.sum((0,2,3,4)).tolist(),slots_by_layer_kind=keep.sum((2,3,4)).tolist(),slots_by_loop=keep.sum((0,1,2,3)).tolist(),groups_by_extra_count=torch.bincount(k,minlength=4).tolist(),context_coverage=1.,proxy_error=float(best[k,groups].sum()),selection='shared-version set error; Lagrangian allocation plus cardinality repair; not exact global optimum')
