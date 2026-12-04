"""Bounded-byte mixed precision version/residual cache, accuracy reference only.
All tokens remain accessible. Dense decode operands are transient, not persistent.
"""
import torch
from transformers.cache_utils import DynamicCache, DynamicLayer
from quantization import PackedVectors

class MixedBlock:
    def __init__(self, x, budget, importance=None):
        self.shape=x.shape
        flat=x.reshape(-1,x.shape[-1]); n,d=flat.shape
        p2=PackedVectors(flat,2,128); p4=PackedVectors(flat,4,128)
        e2=(flat.float()-p2.decode().float()).square().mean(-1)
        e4=(flat.float()-p4.decode().float()).square().mean(-1)
        gain=e2-e4
        if importance is not None: gain=gain*importance.reshape(-1).float().clamp_min(1e-8)
        # int32 row IDs for both streams; no dense retained routing table.
        cost2=d//4+2; cost4=d//2+2
        count=max(0,min(n,(budget-n*(cost2+4))//(cost4-cost2)))
        if budget<n*(cost2+4): raise ValueError('Budget below minimum mixed representation')
        order=gain.argsort(descending=True,stable=True)
        self.i4=order[:count].to(torch.int32); self.i2=order[count:].to(torch.int32)
        self.p4=PackedVectors(flat[self.i4.long()],4,128)
        self.p2=PackedVectors(flat[self.i2.long()],2,128)
        assert self.nbytes()<=budget
    def decode(self):
        out=torch.empty((self.shape.numel()//self.shape[-1],self.shape[-1]),device=self.i4.device,dtype=self.p4.dtype)
        out[self.i4.long()]=self.p4.decode();out[self.i2.long()]=self.p2.decode()
        return out.reshape(self.shape)
    def nbytes(self): return self.p2.nbytes()+self.p4.nbytes()+4*(self.i2.numel()+self.i4.numel())

class Block:
    def __init__(self,x,method,importance=None):
        self.method=method; self.fullbytes=x.numel()*x.element_size()
        if method=='full':self.x=x.clone()
        elif method=='fts':self.x=x[:,[0,3]].clone()
        elif method=='single':self.x=x[:,3:4].clone()
        elif method=='mixed':self.m=MixedBlock(x,self.fullbytes//4,importance)
        elif method=='anchor':
            self.base=PackedVectors(x[:,3],4,128)
            residual=x[:,:3]-self.base.decode()[:,None]
            self.m=MixedBlock(residual,self.fullbytes//4-self.base.nbytes(),None if importance is None else importance[:,:3])
        else:raise ValueError(method)
    def decode(self,r):
        if self.method=='full':return self.x[:,r]
        if self.method=='fts':return self.x[:,0 if r==0 else 1]
        if self.method=='single':return self.x[:,0]
        if self.method=='mixed':return self.m.decode()[:,r]
        b=self.base.decode()
        return b if r==3 else b+self.m.decode()[:,r]
    def nbytes(self):
        if hasattr(self,'x'):return self.x.numel()*self.x.element_size()
        return self.m.nbytes()+(self.base.nbytes() if hasattr(self,'base') else 0)

class AdaptiveCache(DynamicCache):
    def __init__(self,native,method,L=24,R=4):
        super().__init__();self.layers=[DynamicLayer() for _ in range(L*R)]
        self.L=L;self.R=R;self.method=method;self.n=native.get_seq_length();self.chunks=[];self.pending={}
        for l in range(L):
            x=torch.stack([torch.stack([getattr(native.layers[r*L+l],name)[0] for r in range(R)]) for name in ('keys','values')])
            self.chunks.append([Block(x,method)])
        self.initial_bytes=self.nbytes();self.full_initial=sum(c[0].fullbytes for c in self.chunks)
    def get_seq_length(self,layer_idx=0):return self.n
    def get_mask_sizes(self,cache_position,layer_idx=0):return self.n+cache_position.shape[0],0
    def get_max_cache_shape(self,layer_idx=0):return -1
    def update(self,k,v,layer_idx,cache_kwargs=None):
        r,l=divmod(layer_idx,self.L)
        x=torch.stack([k[0],v[0]])
        self.pending[r,l]=x
        old=torch.cat([c.decode(r) for c in self.chunks[l]],dim=-2)
        out=torch.cat([old,x],dim=-2)
        return out[0][None],out[1][None]
    def finish(self):
        for l in range(self.L):
            x=torch.stack([self.pending[r,l] for r in range(self.R)],dim=1)
            append_block(self.chunks[l][0],Block(x,self.method))
        self.pending.clear();self.n+=1
    def nbytes(self):return sum(c.nbytes() for row in self.chunks for c in row)

def append_mixed(a,b):
    """Append packed streams without requantizing previously stored vectors."""
    na,nb=a.shape[-2],b.shape[-2]; n=na+nb
    for tag in ('2','4'):
        ia=getattr(a,'i'+tag);ib=getattr(b,'i'+tag)
        idx=torch.cat(((ia//na)*n+ia%na,(ib//nb)*n+na+ib%nb))
        setattr(a,'i'+tag,idx)
        pa,pb=getattr(a,'p'+tag),getattr(b,'p'+tag)
        pa.data=torch.cat((pa.data,pb.data),0);pa.scale=torch.cat((pa.scale,pb.scale),0)
        pa.shape=torch.Size((idx.numel(),a.shape[-1]))
    a.shape=torch.Size((*a.shape[:-2],n,a.shape[-1]))

def append_block(a,b):
    if hasattr(a,'x'): a.x=torch.cat((a.x,b.x),-2)
    else:
        append_mixed(a.m,b.m)
        if hasattr(a,'base'):
            a.base.data=torch.cat((a.base.data,b.base.data),-2)
            a.base.scale=torch.cat((a.base.scale,b.base.scale),-3)
            a.base.shape=torch.Size((*a.base.shape[:-2],a.base.shape[-2]+b.base.shape[-2],a.base.shape[-1]))
    a.fullbytes+=b.fullbytes
