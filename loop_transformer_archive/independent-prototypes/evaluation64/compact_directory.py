"""Two bytes per K/V-head-token: count plus four packed 2-bit routes.
All vector values retain BF16. Prefix offsets exist only during reads/updates.
"""
import torch
class CompactLayer:
 def __init__(self,x,selected,routes):
  z=x.permute(0,2,3,1,4);self.values=z[selected].clone()
  self.count=selected.sum(-1).to(torch.uint8)
  local=(selected.to(torch.int32).cumsum(-1)-1).clamp_min(0)
  local=local.gather(-1,routes.clamp_max(3)).to(torch.uint8)
  self.code=sum((local[...,r]<<(2*r)) for r in range(4)).to(torch.uint8)
 def read(self,r):
  count=self.count.flatten().int();offset=count.cumsum(0)-count
  local=((self.code.flatten()>>(2*r))&3).long();idx=(offset+local).clamp_max(self.values.shape[0]-1)
  out=self.values[idx].reshape(*self.count.shape,-1)
  return out.masked_fill((self.count==0)[...,None],0)
 def append_root(self,value,alive):
  # value [2,H,1,D], alive [H,1]; at most one root version per new position.
  groups=self.count.shape[0]*self.count.shape[1]
  sizes=self.count.reshape(groups,-1).sum(-1).long()
  add=alive.expand(2,-1,-1).reshape(groups).long()
  shift=add.cumsum(0)-add
  old_group=torch.repeat_interleave(torch.arange(groups,device=value.device),sizes,output_size=self.values.shape[0])
  newvalues=torch.empty((self.values.shape[0]+int(add.sum()),self.values.shape[-1]),device=value.device,dtype=value.dtype)
  newvalues[torch.arange(self.values.shape[0],device=value.device)+shift[old_group]]=self.values
  end=sizes.cumsum(0)+add.cumsum(0)-1
  newvalues[end[add.bool()]]=value.reshape(groups,-1)[add.bool()]
  self.values=newvalues
  self.count=torch.cat((self.count,add.reshape(2,-1,1).to(torch.uint8)),-1)
  self.code=torch.cat((self.code,torch.zeros((2,self.count.shape[1],1),device=value.device,dtype=torch.uint8)),-1)
 def payload_bytes(self):return self.values.numel()*self.values.element_size()
 def metadata_bytes(self):return self.count.numel()+self.code.numel()

if __name__=='__main__':
 torch.manual_seed(3)
 x=torch.randn(2,4,16,9,128,dtype=torch.bfloat16)
 keep=torch.rand(2,16,9,4)>.5;keep[...,3]=True
 keep[:,:,0]=False
 routes=torch.arange(4).expand_as(keep).masked_fill(~keep,4).cummin(-1).values.clamp_max(3)
 # Choose an actually kept source for every nonempty row.
 routes=keep.float().argmax(-1)[...,None].expand_as(keep)
 c=CompactLayer(x,keep,routes)
 ref=x.permute(0,2,3,1,4).gather(-2,routes[...,None].expand(-1,-1,-1,-1,128))
 ref=ref.masked_fill((~keep.any(-1))[...,None,None],0)
 for r in range(4):assert torch.equal(c.read(r),ref[...,r,:])
 new=torch.randn(2,16,1,128,dtype=torch.bfloat16);alive=torch.rand(16,1)>.3
 before=[c.read(r) for r in range(4)];c.append_root(new,alive)
 for r in range(4):assert torch.equal(c.read(r),torch.cat((before[r],new.masked_fill(~alive[None,...,None],0)),-2))
 print('PASS: compact routes and online append exactly match native selected vectors')

def append_compact(a,b):
    """Append per-group variable version streams without changing any KV value."""
    groups=a.count.shape[0]*a.count.shape[1]
    old=a.count.reshape(groups,-1).sum(-1).long();new=b.count.reshape(groups,-1).sum(-1).long()
    go=torch.repeat_interleave(torch.arange(groups,device=a.values.device),old,output_size=a.values.shape[0])
    gn=torch.repeat_interleave(torch.arange(groups,device=a.values.device),new,output_size=b.values.shape[0])
    out=torch.empty((a.values.shape[0]+b.values.shape[0],a.values.shape[-1]),device=a.values.device,dtype=a.values.dtype)
    out[torch.arange(a.values.shape[0],device=a.values.device)+(new.cumsum(0)-new)[go]]=a.values
    out[torch.arange(b.values.shape[0],device=a.values.device)+old.cumsum(0)[gn]]=b.values
    a.values=out;a.count=torch.cat((a.count,b.count),-1);a.code=torch.cat((a.code,b.code),-1)
