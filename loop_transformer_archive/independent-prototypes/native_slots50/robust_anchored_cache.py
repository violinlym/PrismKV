"""Budgeted version-set selection; original BF16 data and one-byte bitmaps."""
import torch
from version_cache_shared import VersionCache,rotate,load_codec,UniformVersionCache,FTSAdapter
class FlexibleSetCache(VersionCache):
 def allocate(self,xs,slots,positions):
  cos,sin=self.rope(positions);allcost=[]
  mapping=[]
  for mask in range(1,16,2):
   row=[]
   for r in [0,1,2,3]:
    selected=0
    for version in list(range(r))+list(range(3,r-1,-1)):
     if mask&(1<<version):selected=version
    row.append(selected)
   mapping.append(row)
  for l,x in enumerate(xs):
   pair={}
   for r in [0,1,2,3]:
    st=self.stats[r,l];q=st['q'].float();a=st['a'].float();o=st['o'].float();qe=q[:,:,None]*cos[None,None]-rotate(q)[:,:,None]*sin[None,None];energy=(x[1,:,:,r].float()[:,None]-o[:,:,None]).square().sum(-1)
    for source in range(4):
     e=x[:,:,:,r].float()-x[:,:,:,source].float();delta=-(qe*e[0][:,None]).sum(-1)/(128**.5);safe=a.clamp(1e-12,1-1e-7);changed=torch.sigmoid(torch.logit(safe)+delta);beta=(changed-safe)/(1-safe);beta=torch.where(a>0,beta,torch.zeros_like(beta));k=(beta.square()*energy).amax(1);v=a.square().amax(1)*e[1].square().sum(-1);pair[r,source]=torch.stack((k,v))*self.codec[l]['propagation'][r][None,:,None]
   allcost.append(torch.stack([sum(pair[r,source] for r,source in zip([0,1,2,3],row)) for row in mapping]))
  # Arrange options x all K/V/layer/head/token groups.
  costs=torch.stack(allcost,1).reshape(8,-1);counts=torch.tensor([m.bit_count()-1 for m in range(1,16,2)],device='cuda');best=[];bestmask=[]
  for count in range(4):
   options=torch.where(counts==count)[0];values,idx=costs[options].min(0);best.append(values);bestmask.append(options[idx]*2+1)
  best=torch.stack(best);bestmask=torch.stack(bestmask);groups=torch.arange(best.shape[1],device='cuda');units=torch.arange(4,device='cuda')[:,None]
  lo=0.;hi=float(best.max())+1e-20
  for _ in range(28):
   price=(lo+hi)/2;k=(best+price*units).argmin(0)
   if int(k.sum())>slots:lo=price
   else:hi=price
  k=(best+hi*units).argmin(0);remaining=slots-int(k.sum())
  while remaining:
   nxt=(k+1).clamp_max(3);gain=best[k,groups]-best[nxt,groups];gain[k==3]=-torch.inf;number=min(remaining,int((k<3).sum()));assert number>0;selected=gain.topk(number).indices;k[selected]+=1;remaining-=number
  mask=bestmask[k,groups].reshape(24,2,16,xs[0].shape[2]);keep=torch.stack([(mask&(1<<r))!=0 for r in range(4)],-1);assert int(keep.sum())==slots+mask.numel()
  return keep,dict(slot_count=slots,slots_by_kind=(keep.sum((0,2,3,4))-24*16*xs[0].shape[2]).tolist(),versions_by_kind=keep.sum((0,2,3,4)).tolist(),slots_by_layer_kind=keep.sum((2,3,4)).tolist(),slots_by_loop=keep.sum((0,1,2,3)).tolist(),groups_by_extra_count=torch.bincount(k,minlength=4).tolist(),context_coverage=1.,proxy_error=float(best[k,groups].sum()),selection='shared-version set error; Lagrangian allocation plus cardinality repair; not exact global optimum')

 def store(self,xs,keep,initial=False):
  for l,x in enumerate(xs):
   m=keep[l].permute(2,0,1,3);mask=sum(m[...,r].to(torch.uint8)*(1<<r) for r in range(4));first=m.int().argmax(-1);extra_mask=m.clone();extra_mask.scatter_(-1,first[...,None],False)
   data=x.permute(2,0,1,3,4);root=data.gather(3,first[...,None,None].expand(-1,-1,-1,1,128)).squeeze(3).permute(1,2,0,3).contiguous();values=data[extra_mask].clone()
   if initial:self.root.append(root);self.mask.append(mask);self.extra.append(values)
   else:self.root[l]=torch.cat((self.root[l],root),2);self.mask[l]=torch.cat((self.mask[l],mask),0);self.extra[l]=torch.cat((self.extra[l],values))
 def reconstruct(self,l,r):
  m=self.mask[l].int();chosen=torch.zeros_like(m)
  for version in list(range(r))+list(range(3,r-1,-1)):chosen=torch.where((m&(1<<version))!=0,version,chosen)
  counts=sum((m>>b)&1 for b in range(4))-1;flat=counts.flatten();offset=(flat.cumsum(0)-flat).reshape_as(m);before=m&((1<<chosen)-1);ordinal=sum((before>>b)&1 for b in range(4));x=self.root[l]
  if self.extra[l].numel():
   idx=(offset+ordinal-1).clamp(0,self.extra[l].shape[0]-1);v=self.extra[l][idx.long()].permute(1,2,0,3);x=torch.where((ordinal>0).permute(1,2,0)[...,None],v,x)
  cos,sin=self.rope(torch.arange(self.n,device='cuda'));k=x[0]*cos[None].to(x.dtype)+rotate(x[0])*sin[None].to(x.dtype);return k[None],x[1][None]
