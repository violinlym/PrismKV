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
for n in [1,128]:
    x = torch.randn(n,weights[0].shape[1],device='cuda',dtype=torch.bfloat16)
    dist.broadcast(x,0)
    for tp in [False,True]:
        ws = shards if tp else weights
        rows = []
        for rep in range(7):
            events = [[torch.cuda.Event(enable_timing=True) for _ in range(6)] for _ in range(100)]
            dist.barrier()
            if tp or rank==0:
                for e in events:
                    e[0].record()
                    g = F.linear(x,ws[0])
                    e[1].record()
                    h = F.silu(g)
                    e[2].record()
                    u = F.linear(x,ws[1])
                    h = h*u
                    e[3].record()
                    y = F.linear(h,ws[2])
                    e[4].record()
                    if tp: dist.all_reduce(y)
                    e[5].record()
                torch.cuda.synchronize()
                if rank==0 and rep:
                    rows.append([sum(e[i].elapsed_time(e[i+1])*1000 for e in events)/100 for i in range(5)])
        if rank==0: print(n,tp,[round(statistics.median(z),1) for z in zip(*rows)],flush=True)
dist.destroy_process_group()
