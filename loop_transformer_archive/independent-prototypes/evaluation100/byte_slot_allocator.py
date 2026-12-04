import torch
from native_version_selector import build_refinements

@torch.no_grad()
def allocate_heads(cost,drop_cost,drop_fraction=.16,recent_fraction=.2,slot_limit=None):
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
    target=L*2*H*N if slot_limit is None else slot_limit
    slots=count*2-(L*2*H*N-target)
    assert slots>=0
    choice=torch.zeros_like(available,dtype=torch.bool).flatten()
    choice[available.flatten().argsort(descending=True,stable=True)[:slots]]=True
    choice=choice.reshape_as(available)
    assert not (choice[...,1:]&~choice[...,:-1]).any()
    for j in range(3):
        v=versions[...,j,None];selected.scatter_(-1,v,selected.gather(-1,v)|choice[...,j,None])
    assert int(selected.sum())==target
    routes=cost.masked_fill(~selected[...,None,:],torch.inf).argmin(-1)
    routes=routes.masked_fill(~alive[:,None,:,:,None],4)
    return selected,routes,dict(root_coverage=float(alive.float().mean()),layer_token_coverage=float(alive.any(1).float().mean()),minimum_live_heads=int(alive.sum(1).min()),extra_versions=slots,version_counts_by_layer=selected.sum((1,2,3,4)).tolist(),version_counts_by_kind=selected.sum((0,2,3,4)).tolist(),budget_scope='numerical slots, metadata extra',net_proxy_gain=float(available[choice].sum()-drop_cost[~alive].sum()))
