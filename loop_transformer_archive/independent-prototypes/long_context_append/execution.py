"""Accuracy-only long-context execution; CPU KV storage is not a speed baseline."""
import torch
from transformers.cache_utils import DynamicCache,DynamicLayer
class HostCache(DynamicCache):
 def __init__(self):
  super().__init__();self.storage_device='cpu';self.layers=[DynamicLayer() for _ in range(96)]
 def update(self,k,v,layer_idx,cache_kwargs=None):
  layer=self.layers[layer_idx];device=k.device
  if self.storage_device=='cpu':
   # Historical host KV is immutable. Transfer only new KV back to the host.
   nk=k.detach().cpu();nv=v.detach().cpu()
   if layer.keys is not None:
    layer.keys=torch.cat((layer.keys,nk),-2);layer.values=torch.cat((layer.values,nv),-2)
    k=layer.keys.to(device);v=layer.values.to(device)
   else:layer.keys=nk;layer.values=nv
  else:
   if layer.keys is not None:
    k=torch.cat((layer.keys,k),-2);v=torch.cat((layer.values,v),-2)
   layer.keys=k.detach();layer.values=v.detach()
  layer.is_initialized=True
  return k,v
 def nbytes(self):return sum(x.numel()*x.element_size() for l in self.layers for x in [l.keys,l.values] if x is not None)
class ChunkedPrefill:
 def __init__(self,original,chunk=128,observe=True):self.original=original;self.chunk=chunk;self.observe=observe;self.stats={};self.calls=0
 def __call__(self,module,q,k,v,mask,*args,**kwargs):
  r,l=divmod(self.calls%96,24);self.calls+=1;outs=[];mass=torch.zeros(k.shape[1],k.shape[-2],dtype=torch.float32,device='cpu');peak=torch.zeros(k.shape[-2],dtype=torch.float32,device='cpu')
  for st in range(0,q.shape[-2],self.chunk):
   end=min(q.shape[-2],st+self.chunk);prefix=k.shape[-2];cm=None if mask is None else mask[...,st:end,:prefix]
   out,w=self.original(module,q[:,:,st:end],k[:,:,:prefix],v[:,:,:prefix],cm,*args,**kwargs);outs.append(out)
   if self.observe:
    mass[:,:prefix]+=w[0].float().sum(1).cpu();peak[:prefix]=torch.maximum(peak[:prefix],w.amax((0,1,2)).float().cpu())
  if self.observe:self.stats[r,l]={'mass':mass,'peak':peak}
  return torch.cat(outs,1),None

def move_sparse_to_gpu(cache,device='cuda'):
 for name in ['peak','mass','residual','mask','routes']:setattr(cache,name,[x.to(device) for x in getattr(cache,name)])
 cache.pool=[[x.to(device) for x in pair] for pair in cache.pool];cache.check();return cache

def make_resident(cache,device='cuda'):
 if isinstance(cache,HostCache):
  cache.storage_device=device
  for layer in cache.layers:
   layer.keys=layer.keys.to(device);layer.values=layer.values.to(device)
 else:
  cache.storage_device=device
  cache.data=[x.to(device) for x in cache.data]
  cache.tails=[None if x is None else x.to(device) for x in cache.tails]
 return cache
