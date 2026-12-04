"""Exact diagnostic allocator for native cross-loop version facilities.
Inputs use common attention-output error units. No quantization.
"""
import torch
from native_version_selector import build_refinements

@torch.no_grad()
def allocate(cost,drop_cost,drop_fraction=.04,max_layer_drops=2,recent_fraction=.2):
    # cost [L,2,H,N,4,4], drop_cost [L,N]. Cohesive K/V/head root removal.
    L,_,H,N,_,_=cost.shape
    root,versions,gains=build_refinements(cost)
    # Root deletion allowed only in a bounded number of nonadjacent layers
    # per token; recent tokens remain accessible in every layer.
    eligible=drop_cost.clone();eligible[:,int(N*(1-recent_fraction)):]=torch.inf
    eligible[:L//4]=torch.inf
    alive=torch.ones((L,N),device=cost.device,dtype=torch.bool)
    exposure=torch.zeros(N,device=cost.device,dtype=torch.int32)
    count=int(L*N*drop_fraction)
    # CPU ordering is the diagnostic reference, not a hardware implementation.
    order=eligible.flatten().argsort(stable=True).cpu().tolist()
    removed=0
    for index in order:
        if removed>=count:break
        l,t=divmod(index,N)
        if not torch.isfinite(eligible[l,t]):break
        if exposure[t]>=max_layer_drops:continue
        if (l>0 and not alive[l-1,t]) or (l+1<L and not alive[l+1,t]):continue
        alive[l,t]=False;exposure[t]+=1;removed+=1
    selected=torch.zeros((*root.shape,4),device=cost.device,dtype=torch.bool)
    selected.scatter_(-1,root[...,None],True)
    selected &= alive[:,None,None,:,None]
    # Freed slots purchase upgrades globally. Diminishing gains guarantee that
    # prefix selection is possible, but explicit rank handles equal-score ties.
    available=gains.masked_fill(~alive[:,None,None,:,None],-torch.inf)
    slots=removed*2*H
    flat=available.flatten()
    idx=flat.argsort(descending=True,stable=True)[:slots]
    choice=torch.zeros_like(available,dtype=torch.bool).flatten();choice[idx]=True
    choice=choice.reshape_as(available)
    assert not (choice[...,1:] & ~choice[...,:-1]).any(), 'Upgrade dependency violation'
    for j in range(3):
        selected.scatter_(-1,versions[...,j,None],selected.gather(-1,versions[...,j,None])|choice[...,j,None])
    assert int(selected.sum())==L*2*H*N
    routes=cost.masked_fill(~selected[...,None,:],torch.inf).argmin(-1)
    routes=routes.masked_fill(~alive[:,None,None,:,None],4)
    return selected,routes,dict(root_coverage=float(alive.float().mean()),removed_roots=removed,max_layer_exposure=int(exposure.max()),extra_versions=slots,version_counts_by_layer=selected.sum((1,2,3,4)).tolist(),version_counts_by_kind=selected.sum((0,2,3,4)).tolist(),budget_scope='native numerical slots; metadata separately charged',net_proxy_gain=float(available[choice].sum()-drop_cost[~alive].sum()))

if __name__=='__main__':
    torch.manual_seed(1)
    x=torch.randn(8,2,2,20,4,16)
    cost=(x[...,None,:]-x[...,None,:,:]).square().sum(-1)
    selected,routes,audit=allocate(cost,torch.rand(8,20))
    assert selected.sum()==8*2*2*20
    assert ((routes>=0)&(routes<=4)).all()
    print(audit)

@torch.no_grad()
def allocate_heads(cost,drop_cost,drop_fraction=.16,recent_fraction=.2):
    L,_,H,N,_,_=cost.shape
    root,versions,gains=build_refinements(cost)
    risk=drop_cost.clone() # [L,H,N] common output-error proxy
    # At least half the heads retain each token in every layer.
    rank=risk.argsort(dim=1,stable=True).argsort(dim=1,stable=True)
    risk[rank>=H//2]=torch.inf
    risk[:,:,int(N*(1-recent_fraction)):]=torch.inf
    count=min(int(L*H*N*drop_fraction),int(torch.isfinite(risk).sum()))
    dead=torch.zeros_like(risk,dtype=torch.bool).flatten()
    dead[risk.flatten().argsort(stable=True)[:count]]=True
    alive=~dead.reshape_as(risk)
    selected=torch.zeros((*root.shape,4),device=cost.device,dtype=torch.bool)
    selected.scatter_(-1,root[...,None],True);selected &= alive[:,None,:,:,None]
    available=gains.masked_fill(~alive[:,None,:,:,None],-torch.inf)
    slots=count*2
    choice=torch.zeros_like(available,dtype=torch.bool).flatten()
    choice[available.flatten().argsort(descending=True,stable=True)[:slots]]=True
    choice=choice.reshape_as(available)
    assert not (choice[...,1:]&~choice[...,:-1]).any()
    for j in range(3):
        v=versions[...,j,None];selected.scatter_(-1,v,selected.gather(-1,v)|choice[...,j,None])
    assert int(selected.sum())==L*2*H*N
    routes=cost.masked_fill(~selected[...,None,:],torch.inf).argmin(-1)
    routes=routes.masked_fill(~alive[:,None,:,:,None],4)
    return selected,routes,dict(root_coverage=float(alive.float().mean()),layer_token_coverage=float(alive.any(1).float().mean()),minimum_live_heads=int(alive.sum(1).min()),extra_versions=slots,version_counts_by_layer=selected.sum((1,2,3,4)).tolist(),version_counts_by_kind=selected.sum((0,2,3,4)).tolist(),budget_scope='numerical slots, metadata extra',net_proxy_gain=float(available[choice].sum()-drop_cost[~alive].sum()))
