"""Context-complete latent backing with nonuniform cross-loop versions.
K/V/head-specific routes share latent-state storage; all persistent tensors charged.
"""
import torch,json
from pathlib import Path
from transformers.cache_utils import DynamicCache,DynamicLayer
class LatentVersionsCache(DynamicCache):
 def __init__(self,native,model,hidden,stats):
  super().__init__();self.layers=[DynamicLayer() for _ in range(96)];self.n=native.get_seq_length();self.model=model;self.hidden=hidden;self.stats=stats;self.pending={};self.calls=0
  self.weights=json.loads((Path(__file__).parent/'risk_calibration.json').read_text())['weights']
  self.full_initial=24*2*4*16*self.n*128*2
  xs=[torch.stack([torch.stack([getattr(native.layers[r*24+l],k)[0] for r in range(4)]) for k in ['keys','values']]) for l in range(24)]
  cost=self.costs(xs)
  target=(self.full_initial//4-(24*self.n*33+192))//4096
  keep,routes,self.audit=self.select(cost,target)
  self.data=[];self.count=[];self.code=[]
  for l in range(24):
   h=torch.stack([hidden[r,l][0] for r in range(4)]).transpose(0,1)
   data,count,code=self.pack(h,keep[l],routes[l]);self.data.append(data);self.count.append(count);self.code.append(code)
  hidden.clear();stats.clear();self.initial_bytes=self.nbytes();self.initial_metadata=self.metadata_bytes()
  assert self.initial_bytes+self.initial_metadata<=self.full_initial//4
 # RiskFacilityCache.cost invokes its parent via super(), so implement directly below.
 def costs(self,xs):
  from head_facility_cache import FacilityCache
  out=[]
  for l,x in enumerate(xs):
   c,_=FacilityCache.cost(self,x,l);c*=torch.tensor(self.weights[l],device=x.device)[:,None,None,None,None]
   mask=torch.arange(4,device=x.device)[None,:]<torch.arange(4,device=x.device)[:,None]
   out.append(c.masked_fill(mask,torch.inf))
  return torch.stack(out)
 def select(self,cost,target):
  L,_,H,N,_,_=cost.shape
  current=cost[...,3];selected=torch.zeros((L,N,4),device=cost.device,dtype=torch.bool);selected[...,3]=True
  order=[];gains=[]
  for _ in range(3):
   reduction=(current[...,None]-torch.minimum(current[...,None],cost)).sum((1,2,4))
   reduction.masked_fill_(selected,-torch.inf)
   choice=reduction.argmax(-1);gain=reduction.gather(-1,choice[...,None]).squeeze(-1)
   order.append(choice);gains.append(gain);selected.scatter_(-1,choice[...,None],True)
   candidate=cost.gather(-1,choice[:,None,None,:,None,None].expand(-1,2,H,-1,4,1)).squeeze(-1)
   current=torch.minimum(current,candidate)
  gains=torch.stack(gains,-1);order=torch.stack(order,-1)
  budget=target-L*N;assert 0<=budget<=gains.numel()
  picked=torch.zeros_like(gains,dtype=torch.bool).flatten();picked[gains.flatten().argsort(descending=True,stable=True)[:budget]]=True;picked=picked.reshape_as(gains)
  assert not (picked[...,1:]&~picked[...,:-1]).any()
  keep=torch.zeros_like(selected);keep[...,3]=True
  for j in range(3):keep.scatter_(-1,order[...,j,None],picked[...,j,None])
  assert int(keep.sum())==target
  routes=cost.masked_fill(~keep[:,None,None,:,None,:],torch.inf).argmin(-1)
  return keep,routes,dict(root_coverage=1.,layer_token_coverage=1.,latent_versions_by_layer=keep.sum((1,2)).tolist(),mean_latent_versions=float(keep.sum())/(L*N),kv_route_disagreement=float((routes[:,0]!=routes[:,1]).float().mean()))
 def pack(self,h,keep,routes):
  count=keep.sum(-1).to(torch.uint8);local=(keep.int().cumsum(-1)-1).clamp_min(0)
  routed=local[None,None].expand(2,16,-1,-1).gather(-1,routes).to(torch.uint8)
  code=sum(routed[...,r]<<(2*r) for r in range(4)).to(torch.uint8)
  return h[keep].clone(),count,code
 def get_seq_length(self,layer_idx=0):return self.n
 def get_mask_sizes(self,cache_position,layer_idx=0):return self.n+cache_position.shape[0],0
 def get_max_cache_shape(self,layer_idx=0):return -1
 def project(self,l,r):
  h=self.data[l][None];a=self.model.model.layers[l].self_attn;M=h.shape[1]
  k=a.k_proj(h).view(M,16,128).transpose(0,1);v=a.v_proj(h).view(M,16,128).transpose(0,1)
  count=self.count[l].long();offset=count.cumsum(0)-count
  idx=offset[None,None]+((self.code[l]>>(2*r))&3).long()
  k=k.gather(1,idx[0,...,None].expand(-1,-1,128));v=v.gather(1,idx[1,...,None].expand(-1,-1,128))
  cos,sin=self.model.model.rotary_emb(h,torch.arange(self.n,device=h.device)[None]);left,right=k.chunk(2,-1)
  k=k*cos[0][None]+torch.cat((-right,left),-1)*sin[0][None]
  return k[None],v[None]
 def update(self,k,v,layer_idx,cache_kwargs=None):
  r,l=divmod(layer_idx,24);self.pending[r,l]=torch.stack((k[0],v[0]));oldk,oldv=self.project(l,r)
  return torch.cat((oldk,k),-2),torch.cat((oldv,v),-2)
 def attention(self,original,module,q,k,v,mask,*args,**kw):
  out,w=original(module,q,k,v,mask,*args,**kw);r=(self.calls//24)%4;l=module.layer_idx;self.calls+=1
  self.stats.setdefault(('q',l),torch.empty((4,16,128),device=q.device))[r]=q[0].float().square().mean(-2)
  self.stats.setdefault(('p',l),torch.empty((4,16,1),device=q.device))[r]=w[0,...,-1:].float().mean(-2)
  return out,w
 def finish(self):
  xs=[torch.stack([self.pending[r,l] for r in range(4)],1) for l in range(24)]
  full_next=24*2*4*16*(self.n+1)*128*2
  target=(full_next//4-self.nbytes()-self.metadata_bytes()-24*33)//4096
  keep,routes,_=self.select(self.costs(xs),target)
  for l in range(24):
   h=torch.stack([self.hidden[r,l][0] for r in range(4)]).transpose(0,1)
   data,count,code=self.pack(h,keep[l],routes[l]);self.data[l]=torch.cat((self.data[l],data));self.count[l]=torch.cat((self.count[l],count));self.code[l]=torch.cat((self.code[l],code),-1)
  self.hidden.clear();self.stats.clear();self.pending.clear();self.n+=1
  assert self.nbytes()+self.metadata_bytes()<=full_next//4
 def nbytes(self):return sum(x.numel()*x.element_size() for x in self.data)
 def metadata_bytes(self):return 192+sum(c.numel()+r.numel() for c,r in zip(self.count,self.code))
