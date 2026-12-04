import os, time, statistics, json
from pathlib import Path
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open

root = Path(__file__).resolve().parents[1] / 'model'
rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
dist.init_process_group('nccl', device_id=torch.device('cuda', rank))
assert json.loads((root/'config.json').read_text())['hidden_act'] == 'silu'
with safe_open(root/'model.safetensors', framework='pt') as f:
    weights = [f.get_tensor(next(k for k in f.keys() if k.endswith('layers.0.mlp.'+p+'_proj.weight'))).cuda().bfloat16() for p in ['gate','up','down']]
shards = [w.chunk(2, dim)[rank].contiguous() for w,dim in zip(weights,[0,0,1])]
def forward(x, ws):
    g,u,d = ws
    return F.linear(F.silu(F.linear(x,g))*F.linear(x,u),d)
def step(x,tp):
    y = forward(x, shards if tp else weights)
    if tp:
        dist.all_reduce(y)
    return y
torch.manual_seed(110)
for n in [4096,8192,32768,65536]:
    x = torch.randn(n,weights[0].shape[1],device='cuda',dtype=torch.bfloat16)
    dist.broadcast(x,0)
    ref = forward(x,weights).float()
    err = ((step(x,True).float()-ref).norm()/ref.norm()).item()
    assert err < .01
    timings = {False:[], True:[]}
    for tp in [False,True,True,False,False,True]:
        dist.barrier()
        active = tp or rank == 0
        if active:
            for _ in range(8): step(x,tp)
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter()
        if active:
            for _ in range(50): step(x,tp)
            torch.cuda.synchronize()
        ms = (time.perf_counter()-start)*20 if active else 0
        value = torch.tensor(ms,device='cuda')
        dist.all_reduce(value,op=dist.ReduceOp.MAX)
        timings[tp].append(value.item())
    if not rank:
        a,b = [statistics.median(timings[t]) for t in [False,True]]
        print(n,a,b,a/b,err,flush=True)
dist.destroy_process_group()
