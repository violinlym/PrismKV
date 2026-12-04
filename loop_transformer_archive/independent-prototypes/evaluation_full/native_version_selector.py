"""Native-version facility refinement oracle for algorithm diagnostics.
Four loop versions are facilities. Queries are the four target loops.
This uses exact costs to establish whether cheap approximations are worth pursuing.
"""
import torch

def build_refinements(cost):
    """cost [..., target_loop, source_loop]; returns root and marginal upgrades.
    Each upgrade is dependent on the preceding upgrades for the same position.
    No averaging, quantization or synthetic KV version is introduced.
    """
    assert cost.shape[-2:]==(4,4)
    root=cost.sum(-2).argmin(-1)
    selected=root[...,None]
    current=cost.gather(-1,root[...,None,None].expand(*root.shape,4,1)).squeeze(-1)
    gains=[];versions=[]
    for _ in range(3):
        gain=(current[...,None]-torch.minimum(current[...,None],cost)).sum(-2)
        gain.scatter_(-1,selected,-torch.inf)
        version=gain.argmax(-1);value=gain.gather(-1,version[...,None]).squeeze(-1)
        assert (value>=-1e-6).all()
        current=torch.minimum(current,cost.gather(-1,version[...,None,None].expand(*root.shape,4,1)).squeeze(-1))
        gains.append(value);versions.append(version)
        selected=torch.cat((selected,version[...,None]),-1)
    return root,torch.stack(versions,-1),torch.stack(gains,-1)

if __name__=='__main__':
    x=torch.randn(100,4,16)
    c=(x[:,:,None]-x[:,None]).square().sum(-1)
    root,versions,gain=build_refinements(c)
    assert torch.all(gain[:,1:]<=gain[:,:-1]+1e-4)
    total=c.sum(-2).gather(-1,root[:,None]).squeeze(-1)
    assert torch.allclose(gain.sum(-1),total,atol=1e-4)
    assert torch.equal(torch.cat((root[:,None],versions),-1).sort(-1).values,torch.arange(4).expand(100,4))
    print('PASS: refinement dependency, nonnegative diminishing gains, full recovery')
