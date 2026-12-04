"""Attention-only independent K/V allocation; all-token native final-loop root.

K uses mean attention, V uses RMS attention (head/query concentration).
Each kind is globally mean-normalized at allocation, without layer normalization.
Optional last ceil(20% N) tokens retain all four loops inside the same 50% budget.
No evicted version is reconstructed or promoted from a missing historical value.
"""
import math
import torch
from transformers.cache_utils import DynamicCache,DynamicLayer
F=24*4*2*16*128*2
BASE=16*128*2

def attention_scores(stats):
    a=torch.stack([s['a'].float() for s in stats]) # loop,head,query,token
    return torch.stack((a.mean((0,1,2)),a.square().mean((0,1,2)).sqrt()))

class AttentionCache(DynamicCache):
    def __init__(self,native,model,raw,stats,codec,method):
        super().__init__();self.layers=[DynamicLayer() for _ in range(96)]
        self.raw,self.stats=raw,stats;self.n=native.get_seq_length();self.calls=0
        self.window_fraction=.2 if method=='attention_kv_window20' else 0.
        self.current,self.observed={},{};self.root,self.extra,self.mask,self.score=[],[],[],[]
        source=[]
        for l in range(24):
            x=torch.stack([torch.stack([getattr(native.layers[r*24+l],name)[0] for r in range(4)]) for name in ['keys','values']]);source.append(x)
            self.score.append(attention_scores([stats[r,l] for r in range(4)]))
        masks=self.select(torch.full((24,2,self.n),7,dtype=torch.uint8,device=source[0].device))
        for l,x in enumerate(source):
            self.root.append(x[:,3].clone());self.mask.append(masks[l].clone())
            self.extra.append([x[k,:3].permute(1,2,0,3)[:,self.bits(masks[l,k])].contiguous() for k in range(2)])
        self.audit={'policy':'attention-only K mean / V RMS; kind-normalized global allocation; root {4}, high {1,2,4}, recent {1,2,3,4}', 'window_fraction':self.window_fraction,'prefill':self.distribution()}
        raw.clear();stats.clear();self.full_initial=F*self.n;self.initial_bytes=self.nbytes();self.initial_metadata=self.metadata_bytes();self.check()
    @staticmethod
    def bits(m):return (m[...,None] & (1 << torch.arange(3,device=m.device)))!=0
    def select(self,eligible):
        w=math.ceil(self.n*self.window_fraction)
        metadata=48*self.n*5 # FP32 scores + uint8 masks; offsets recomputed, not persistent
        budget=F*self.n//2;available=budget-48*self.n*BASE-metadata-48*w*3*BASE
        assert available>=0,(self.n,w,available)
        score=torch.stack(self.score);scale=score.mean((0,2),keepdim=True).clamp_min(1e-30);score=score/scale
        ok=(eligible & 3)==3
        if w:ok[:,:,-w:]=False
        count=min(available//(2*BASE),int(ok.sum()))
        result=torch.zeros_like(eligible)
        if count:
            chosen=score.masked_fill(~ok,-torch.inf).flatten().topk(count).indices;result.flatten()[chosen]=3
        if w:
            assert bool((eligible[:,:,-w:]==7).all());result[:,:,-w:]=7
        assert bool(((result & eligible)==result).all())
        return result
    def distribution(self):
        m=torch.stack(self.mask);return {'recent_tokens':math.ceil(self.n*self.window_fraction),'high_by_layer_kind':(m==3).sum(-1).tolist(),'window_by_layer_kind':(m==7).sum(-1).tolist(),'kv_decision_disagreements':int((m[:,0]!=m[:,1]).sum())}
    def history(self,l,r):
        result=[]
        for k in range(2):
            x=self.root[l][k];mask=self.mask[l][k]
            if r<3 and self.extra[l][k].shape[1]:
                bits=self.bits(mask);counts=bits.sum(-1);offset=counts.cumsum(0)-counts
                idx=(offset+bits[:,:r].sum(-1)).clamp_max(self.extra[l][k].shape[1]-1)
                x=torch.where(bits[:,r][None,:,None],self.extra[l][k][:,idx],x)
            result.append(x)
        return torch.stack(result)
    def get_seq_length(self,layer_idx=0):return self.n
    def get_mask_sizes(self,cache_position,layer_idx=0):return self.n+cache_position.shape[0],0
    def get_max_cache_shape(self,layer_idx=0):return -1
    def update(self,k,v,layer_idx,cache_kwargs=None):
        r,l=divmod(layer_idx,24);self.current[r,l]=torch.stack((k[0],v[0]));x=self.history(l,r)
        return torch.cat((x[0][None],k),-2),torch.cat((x[1][None],v),-2)
    def attention(self,original,module,q,k,v,mask,*args,**kwargs):
        out,w=original(module,q,k,v,mask,*args,**kwargs);r,l=divmod(self.calls%96,24);self.calls+=1;self.observed[r,l]={'a':w[0].detach()};return out,w
    def finish(self):
        new=[]
        for l in range(24):
            new.append(torch.stack([self.current[r,l] for r in range(4)],1))
            self.score[l]=torch.cat((self.score[l],self.score[l].new_zeros(2,1)),1)+attention_scores([self.observed[r,l] for r in range(4)])
        self.n+=1
        eligible=torch.stack([torch.cat((m,torch.full((2,1),7,dtype=torch.uint8,device=m.device)),1) for m in self.mask]);masks=self.select(eligible)
        for l,x in enumerate(new):
            self.root[l]=torch.cat((self.root[l],x[:,3]),2)
            for k in range(2):
                appended=x[k,:3,:,0].permute(1,0,2).contiguous();available=torch.cat((self.extra[l][k],appended),1)
                have=self.bits(eligible[l,k]);want=self.bits(masks[l,k]);self.extra[l][k]=available[:,want[have]].contiguous()
            self.mask[l]=masks[l].clone()
        self.audit['final']=self.distribution();self.current.clear();self.observed.clear();self.raw.clear();self.stats.clear();self.check()
    def nbytes(self):return sum(t.numel()*t.element_size() for t in self.root+[t for pair in self.extra for t in pair])
    def metadata_bytes(self):return sum(t.numel()*t.element_size() for t in self.score+self.mask)
    def check(self):assert self.nbytes()+self.metadata_bytes()<=F*self.n//2
