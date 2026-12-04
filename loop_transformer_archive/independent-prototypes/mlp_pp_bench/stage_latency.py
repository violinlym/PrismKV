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
x=xs[0]
rows=[]
for _ in range(60):
    events=[torch.cuda.Event(enable_timing=True) for i in range(4)]
    d.barrier()
    torch.cuda.synchronize()
    t=time.perf_counter()
    events[0].record()
    if r==0:
        h=stage(x,weights[:12])
        events[1].record()
        d.send(h,1)
    else:
        d.recv(buf,0)
        events[2].record()
        out=stage(buf,weights)
        events[3].record()
    torch.cuda.synchronize()
    total=(time.perf_counter()-t)*1000
    # Isolated send/recv with a ready payload; receiver times vary with arrival skew.
    d.barrier()
    torch.cuda.synchronize()
    start=time.perf_counter()
    if r==0: d.send(h,1)
    else: d.recv(buf,0)
    torch.cuda.synchronize()
    comm=(time.perf_counter()-start)*1000
    vals=torch.tensor([events[0].elapsed_time(events[1]) if not r else 0,events[2].elapsed_time(events[3]) if r else 0,comm,total],device='cuda')
    d.all_reduce(vals,op=d.ReduceOp.MAX)
    rows.append(vals.tolist())
if not r: print('median ms: front back isolated_transfer e2e',list(map(statistics.median,zip(*rows[10:]))),flush=True)
d.destroy_process_group()
