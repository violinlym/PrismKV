import os,time,statistics
from pathlib import Path
import torch
import torch.nn.functional as F
import torch.distributed as d
from safetensors import safe_open
r=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(r)
d.init_process_group('nccl',device_id=torch.device('cuda',r))
root=Path(__file__).resolve().parents[1]
with safe_open(root/'model/model.safetensors',framework='pt') as f:
    keys=f.keys()
    weights=[[f.get_tensor(next(k for k in keys if k.endswith(f'layers.{i}.mlp.{p}_proj.weight'))).to(device='cuda',dtype=torch.bfloat16) for p in ('gate','up','down')] for i in range(0 if r==0 else 12,24)]
def stage(x,ws):
    for g,u,v in ws:
        h=F.rms_norm(x,(2048,))
        x=x+F.linear(F.silu(F.linear(h,g))*F.linear(h,u),v)
    return x
torch.manual_seed(143)
xs=[torch.randn(1024,2048,device='cuda',dtype=torch.bfloat16) for _ in range(16)]
buf=torch.empty_like(xs[0])
for n in (1,4,16):
    timings={0:[],1:[]}
    for pp in [0,1]*5:
        d.barrier()
        torch.cuda.synchronize()
        start=time.perf_counter()
        for x in xs[:n]:
            if not pp and r==0: ref=stage(x,weights)
            if pp and r==0: d.send(stage(x,weights[:12]),1)
            if pp and r==1:
                d.recv(buf,0)
                out=stage(buf,weights)
        torch.cuda.synchronize()
        ms=torch.tensor((time.perf_counter()-start)*1000,device='cuda')
        d.all_reduce(ms,op=d.ReduceOp.MAX)
        timings[pp].append(ms.item())
        if pp:
            check=ref if r==0 else torch.empty_like(out)
            d.broadcast(check,0)
            if r: assert torch.equal(check,out) and torch.isfinite(out).all()
    if not r:
        a,b=[statistics.median(timings[p][1:]) for p in (0,1)]
        print(n,a,b,a/b,1024*n*1000/a,1024*n*1000/b,flush=True)
d.destroy_process_group()
