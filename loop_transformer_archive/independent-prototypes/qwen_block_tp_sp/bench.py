import os,json,time,statistics
from pathlib import Path
import torch
import torch.nn.functional as F
import torch.distributed as d
from safetensors import safe_open
r=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(r)
d.init_process_group('nccl',device_id=torch.device('cuda',r))
root=next(Path.home().glob('.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/*/config.json')).parent
index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
full={}
for key,file in index.items():
    if key.startswith('model.layers.0.'):
        with safe_open(root/file,framework='pt') as f:
            full[key.removeprefix('model.layers.0.').removesuffix('.weight')]=f.get_tensor(key).cuda().bfloat16()
part={}
for k,v in full.items():
    if v.ndim==2:
        dim=1 if k.endswith(('down_proj','o_proj')) else 0
        v=v.chunk(2,dim)[r].contiguous()
    part[k]=v
def norm(x,w):
    y=x.float()
    return (y*torch.rsqrt(y.square().mean(-1,keepdim=True)+1e-6)).to(x.dtype)*w
def block(x,tp):
    w=part if tp else full
    def gather(y):
        if not tp:return y
        z=y.new_empty((2*y.shape[0],y.shape[1]))
        d.all_gather_into_tensor(z,y)
        return z
    def reduce(y):
        if not tp:return y
        z=torch.empty_like(x)
        d.reduce_scatter_tensor(z,y)
        return z
    z=gather(norm(x,w['input_layernorm']))
    def proj(name):
        return F.linear(z,w['self_attn.'+name+'_proj']).view(n,-1,128)
    def rotate(h):
        a,b=h.chunk(2,-1)
        return (h*cos+torch.cat((-b,a),-1)*sin).transpose(0,1).unsqueeze(0)
    q=rotate(norm(proj('q'),w['self_attn.q_norm']))
    k=rotate(norm(proj('k'),w['self_attn.k_norm']))
    v=proj('v').transpose(0,1).unsqueeze(0)
    h=F.scaled_dot_product_attention(q,k.repeat_interleave(2,dim=1),v.repeat_interleave(2,dim=1),is_causal=True)
    u=x+reduce(F.linear(h.squeeze(0).transpose(0,1).reshape(n,-1),w['self_attn.o_proj']))
    z=gather(norm(u,w['post_attention_layernorm']))
    h=F.silu(F.linear(z,w['mlp.gate_proj']))*F.linear(z,w['mlp.up_proj'])
    return u+reduce(F.linear(h,w['mlp.down_proj']))
torch.manual_seed(143)
for n in (128,1024,4096,8192):
    x=torch.randn(n,2048,device='cuda',dtype=torch.bfloat16)
    d.broadcast(x,0)
    phase=torch.outer(torch.arange(n,device='cuda').float(),1e6**(-torch.arange(0,128,2,device='cuda')/128)).repeat(1,2)[:,None,:]
    cos,sin=phase.cos().bfloat16(),phase.sin().bfloat16()
    local=x.chunk(2)[r]
    ref=block(x,False).chunk(2)[r].float()
    error=(block(local,True).float()-ref).norm()/ref.norm()
    d.all_reduce(error,op=d.ReduceOp.MAX)
    assert error.item()<.02
    times=[[],[]]
    for tp in [0,1,1,0,0,1]:
        active=tp or r==0
        inp=local if tp else x
        if active:
            for _ in range(6):block(inp,tp)
        torch.cuda.synchronize()
        d.barrier()
        torch.cuda.synchronize()
        t=time.perf_counter()
        if active:
            for _ in range(25):block(inp,tp)
            torch.cuda.synchronize()
        val=torch.tensor((time.perf_counter()-t)*40 if active else 0.,device='cuda')
        d.all_reduce(val,op=d.ReduceOp.MAX)
        times[tp].append(val.item())
    a,b=map(statistics.median,times)
    if not r:print(n,a,b,a/b,error.item(),flush=True)
d.destroy_process_group()
