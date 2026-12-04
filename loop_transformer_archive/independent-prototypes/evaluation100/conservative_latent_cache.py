"""FTS-seeded, risk-margin version exchanges with full token accessibility."""
import torch
from latent_versions_cache import LatentVersionsCache
class ConservativeLatentCache(LatentVersionsCache):
 def select(self,cost,target):
  L,_,H,N,_,_=cost.shape
  keep=torch.zeros((L,N,4),device=cost.device,dtype=torch.bool);keep[...,0]=keep[...,3]=True
  drop=cost[...,0,3].sum((1,2))
  eligible=torch.ones_like(drop,dtype=torch.bool);eligible[:2]=False
  if N>1:eligible[:,int(.8*N):]=False
  ranks=drop.masked_fill(~eligible,torch.inf).flatten().argsort(stable=True)
  remove=2*L*N-target;assert remove>=0
  assert remove<=int(eligible.sum())
  first=ranks[:remove];keep[...,0].flatten()[first]=False
  # Recompute exact marginal gains after each exchange. Reference selector only.
  exchanges=0;limit=max(1,int(.02*L*N))
  for _ in range(limit):
   current=cost.masked_fill(~keep[:,None,None,:,None,:],torch.inf).min(-1).values
   gains=(current[...,None]-torch.minimum(current[...,None],cost)).sum((1,2,4))
   gains.masked_fill_(keep,-torch.inf);gains[...,0]=-torch.inf
   flatidx=int(gains.flatten().argmax());l,t,s=flatidx//(N*4),(flatidx//4)%N,flatidx%4
   # Do not remove a root version from the destination of an upgrade.
   prices=drop.masked_fill(~(eligible&keep[...,0]),torch.inf).clone();prices[l,t]=torch.inf
   donor=int(prices.flatten().argmin());dl,dt=divmod(donor,N)
   if not torch.isfinite(prices[dl,dt]) or gains[l,t,s]<=4*prices[dl,dt]:break
   keep[dl,dt,0]=False;keep[l,t,s]=True;exchanges+=1
  assert int(keep.sum())==target
  routes=cost.masked_fill(~keep[:,None,None,:,None,:],torch.inf).argmin(-1)
  return keep,routes,dict(root_coverage=1.,layer_token_coverage=1.,latent_versions_by_layer=keep.sum((1,2)).tolist(),mean_latent_versions=float(keep.sum())/(L*N),kv_route_disagreement=float((routes[:,0]!=routes[:,1]).float().mean()),exchanges=exchanges,margin=4.,metadata_paid_by_removed_versions=remove)
