"""Physically packed symmetric group quantization; scales charged as payload."""
import torch

class PackedVectors:
    def __init__(self, x, bits=4, group=32):
        assert bits in (2, 4, 8) and x.shape[-1] % group == 0
        self.shape, self.dtype, self.bits, self.group = x.shape, x.dtype, bits, group
        a = x.float().reshape(*x.shape[:-1], -1, group)
        qmax = (1 << (bits-1))-1
        # Store scale BEFORE quantizing so decoder uses exactly the same scale.
        self.scale = (a.abs().amax(-1, keepdim=True)/qmax).clamp_min(1e-7).to(torch.float16)
        q = (a/self.scale.float()).round().clamp(-qmax,qmax).to(torch.int16) + qmax
        q = q.reshape(*x.shape[:-1], -1).to(torch.uint8)
        per = 8//bits
        self.data = torch.zeros((*q.shape[:-1], q.shape[-1]//per),device=x.device,dtype=torch.uint8)
        for j in range(per): self.data |= q[...,j::per] << (j*bits)
    def decode(self):
        per = 8//self.bits
        q = torch.stack([(self.data >> (j*self.bits)) & ((1<<self.bits)-1) for j in range(per)],-1)
        q = q.reshape(*self.shape[:-1],-1,self.group).float()-((1<<(self.bits-1))-1)
        return (q*self.scale.float()).reshape(self.shape).to(self.dtype)
    def nbytes(self):
        return self.data.numel()*self.data.element_size()+self.scale.numel()*self.scale.element_size()

if __name__ == '__main__':
    for device in range(torch.cuda.device_count()):
        torch.manual_seed(17)
        x=torch.randn(2,4,16,37,128,device=f'cuda:{device}',dtype=torch.bfloat16)
        for b in (2,4,8):
            p=PackedVectors(x,b)
            y=p.decode()
            assert y.shape==x.shape and torch.isfinite(y).all()
            assert p.nbytes()==x.numel()*b//8+x.numel()//32*2
            print(device,b,p.nbytes(),float((x.float()-y.float()).square().mean()))
