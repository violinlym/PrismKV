"""Native BF16 versions: last-loop base + independent extra K/V versions."""
import torch
from transformers.cache_utils import DynamicCache,DynamicLayer
from pathlib import Path
P=Path(__file__).resolve().parent
F=24*4*2*16*128*2

def rotate(x):
 a,b=x.chunk(2,-1);return torch.cat((-b,a),-1)
def load_codec(*args):
 w=torch.stack([torch.load(P/'calibration'/f'propagation_{g}.pt',weights_only=True) for g in range(8)]).mean(0).cuda();w=w/(w.mean()+1e-30)
 return {l:{'propagation':w[l]} for l in range(24)}
class VersionCache(DynamicCache):
 def __init__(self,native,model,raw,stats,codec,method='adaptive'):
  super().__init__();self.layers=[DynamicLayer() for _ in range(96)];self.model=model;self.raw=raw;self.stats=stats;self.codec=codec;self.method=method;self.n=native.get_seq_length();self.calls=0;self.root=[];self.mask=[];self.ptr=[];self.extra=[];self.full_initial=F*self.n
  xs=self.raw_vectors();slots=(self.full_initial//2-24*2*16*self.n*(256+1))//256;keep,self.audit=self.allocate(xs,slots,torch.arange(self.n,device='cuda'));self.store(xs,keep,True);raw.clear();stats.clear();self.initial_bytes=self.nbytes();self.initial_metadata=self.metadata_bytes();assert self.nbytes()+self.metadata_bytes()<=self.full_initial//2
 def raw_vectors(self):
  return [torch.stack([torch.stack(self.raw[l,k])[:,0].reshape(4,-1,16,128).permute(2,1,0,3) for k in range(2)]) for l in range(24)]
 def rope(self,positions):
  cos,sin=self.model.model.rotary_emb(self.codec[0]['propagation'],positions[None]);return cos[0].float(),sin[0].float()
 def scores(self,xs,positions,coarse=False):
  cos,sin=self.rope(positions);values=[]
  for l,x in enumerate(xs):
   sc=[]
   for j in range(3):
    r=j+1
    st=self.stats[r,l];q=st['q'].float();a=st['a'].float();o=st['o'].float();e=x[:,:,:,r].float()-x[:,:,:,0].float();qe=q[:,:,None]*cos[None,None]-rotate(q)[:,:,None]*sin[None,None]
    energy=(x[1,:,:,r].float()[:,None]-o[:,:,None]).square().sum(-1)
    dot=qe.square().sum(-1)*e[0].square().sum(-1)[:,None] if coarse else (qe*e[0][:,None]).sum(-1).square()
    k=(a.square()*dot*energy/128).mean(1);v=a.square().mean(1)*e[1].square().sum(-1);sc.append(torch.stack((k,v))*self.codec[l]['propagation'][r][None,:,None])
   values.append(torch.stack(sc,-1))
  return torch.stack(values).clamp_min(0)
 def allocate(self,xs,slots,positions):
  # Diagnostic full fine scoring first; sampled upper-bound screening follows only if useful.
  scores=self.scores(xs,positions);keep=torch.zeros_like(scores,dtype=torch.bool);keep.flatten()[scores.flatten().topk(slots).indices]=True
  return keep,dict(slot_count=slots,slots_by_kind=keep.sum((0,2,3,4)).tolist(),slots_by_layer_kind=keep.sum((2,3,4)).tolist(),slots_by_loop=keep.sum((0,1,2,3)).tolist(),context_coverage=1.,proxy='sampled-query output perturbation; native versions; no codec')
 def store(self,xs,keep,initial=False):
  for l,x in enumerate(xs):
   m=keep[l].permute(2,0,1,3);mask=sum(m[...,r].to(torch.uint8)*(1<<r) for r in range(3));values=x[...,1:,:].permute(2,0,1,3,4)[m].clone();root=x[...,0,:].clone()
   if initial:self.root.append(root);self.mask.append(mask);self.extra.append(values)
   else:self.root[l]=torch.cat((self.root[l],root),2);self.mask[l]=torch.cat((self.mask[l],mask),0);self.extra[l]=torch.cat((self.extra[l],values))
 def reconstruct(self,l,r):
  x=self.root[l]
  if r>0 and self.extra[l].numel():
   m=self.mask[l].int();chosen=torch.zeros_like(m)
   # Prefer the exact loop, then the next available loop, then the nearest earlier loop.
   priority={1:[3,2,1],2:[1,3,2],3:[1,2,3]}[r]
   for version in priority:chosen=torch.where((m&(1<<(version-1)))!=0,version,chosen)
   live=chosen>0;bit=(chosen-1).clamp_min(0);counts=(m&1)+((m>>1)&1)+((m>>2)&1);flat=counts.flatten();offset=(flat.cumsum(0)-flat).reshape_as(m);before=m&((1<<bit)-1);pop=(before&1)+((before>>1)&1);idx=(offset+pop).clamp_max(self.extra[l].shape[0]-1);values=self.extra[l][idx.long()].permute(1,2,0,3);x=torch.where(live.permute(1,2,0)[...,None],values,x)

  cos,sin=self.rope(torch.arange(self.n,device='cuda'));k=x[0]*cos[None].to(x.dtype)+rotate(x[0])*sin[None].to(x.dtype);return k[None],x[1][None]
 def update(self,k,v,layer_idx,cache_kwargs=None):
  r,l=divmod(layer_idx,24);ok,ov=self.reconstruct(l,r);return torch.cat((ok,k),-2),torch.cat((ov,v),-2)
 def attention(self,original,module,q,k,v,mask,*args,**kwargs):
  out,w=original(module,q,k,v,mask,*args,**kwargs);r=(self.calls//24)%4;l=module.layer_idx;self.calls+=1;self.stats[r,l]={'q':q[0].detach(),'a':w[0,...,-1:].detach(),'o':out[0].transpose(0,1).detach()};return out,w
 def finish(self):
  xs=self.raw_vectors();fixed=self.nbytes()+self.metadata_bytes()+24*2*16*(256+1);slots=(F*(self.n+1)//2-fixed)//256;keep,audit=self.allocate(xs,slots,torch.tensor([self.n],device='cuda'));self.store(xs,keep);self.n+=1;self.raw.clear();self.stats.clear();self.audit.setdefault('decode_slots_by_kind',[0,0]);self.audit['decode_slots_by_kind']=[a+b for a,b in zip(self.audit['decode_slots_by_kind'],audit['slots_by_kind'])];assert self.nbytes()+self.metadata_bytes()<=F*self.n//2
 def get_seq_length(self,layer_idx=0):return self.n
 def get_mask_sizes(self,cache_position,layer_idx=0):return self.n+cache_position.shape[0],0
 def get_max_cache_shape(self,layer_idx=0):return -1
 def nbytes(self):return sum(t.numel()*t.element_size() for t in self.root+self.extra)
 def metadata_bytes(self):return sum(t.numel()*t.element_size() for t in self.mask)

class UniformVersionCache(VersionCache):
 def allocate(self,xs,slots,positions):
  shape=(24,2,16,xs[0].shape[2],3);keep=torch.zeros(shape,device='cuda',dtype=torch.bool);count=24*2*16*xs[0].shape[2]
  # Uniform final-loop additions; a deterministic unbiased subset pays bitmap bytes.
  gen=torch.Generator(device='cuda').manual_seed(20261119+int(positions[0]));ids=torch.randperm(count,device='cuda',generator=gen)[:slots]*3+2;keep.flatten()[ids]=True
  return keep,dict(slot_count=slots,slots_by_kind=keep.sum((0,2,3,4)).tolist(),context_coverage=1.,policy='fixed loop0+loop3; deterministic uniform omissions for bitmap bytes')
from native_cache import ExactFTSCache
class FTSAdapter(ExactFTSCache):
 def __init__(self,native,model,raw,stats,codec,method):
  self.raw=raw;self.stats=stats;self.audit={'policy':'upstream exact FTS including odd-length latest-token special case'};super().__init__(native);raw.clear();stats.clear()
 def metadata_bytes(self):return 0
 def attention(self,original,*args,**kwargs):return original(*args,**kwargs)
 def finish(self):super().finish();self.raw.clear();self.stats.clear()
