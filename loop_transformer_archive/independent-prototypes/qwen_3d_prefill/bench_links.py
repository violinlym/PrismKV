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
world=d.get_world_size()
assert world in (1,8)
tp=world==8
stage=(r//2)%2 if tp else 0
replica=r//4
if tp:
    for first in range(0,8,2):
        group=d.new_group([first,first+1])
        if first<=r<first+2: team=group
    for left in (0,1,4,5):
        pair=d.new_group([left,left+2])
        if r in (left,left+2): pipe=pair
    dummy=torch.ones(1,device='cuda')
    d.all_reduce(dummy,group=team)
    d.all_reduce(dummy,group=pipe)
    torch.cuda.synchronize()
def load(key):
    with safe_open(root/index[key],framework='pt') as f:
        return f.get_tensor(key)
layers=[]
for i in (range(stage*14,stage*14+14) if tp else range(28)):
    prefix=f'model.layers.{i}.'
    w={}
    for key in index:
        if not key.startswith(prefix): continue
        name=key.removeprefix(prefix).removesuffix('.weight')
        v=load(key)
        if tp and v.ndim==2:
            dim=1 if name.endswith(('down_proj','o_proj')) else 0
            v=v.chunk(2,dim)[r%2]
        w[name]=v.contiguous().cuda().bfloat16()
    layers.append(w)
embed=load('model.embed_tokens.weight').cuda().bfloat16()
final=load('model.norm.weight').cuda().bfloat16()
def norm(x,w):
    y=x.float()
    return (y*torch.rsqrt(y.square().mean(-1,keepdim=True)+1e-6)).to(x.dtype)*w
def block(x,w):
    def reduce(y):
        if tp: d.all_reduce(y,group=team)
        return y
    z=norm(x,w['input_layernorm'])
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
    z=norm(u,w['post_attention_layernorm'])
    h=F.silu(F.linear(z,w['mlp.gate_proj']))*F.linear(z,w['mlp.up_proj'])
    return u+reduce(F.linear(h,w['mlp.down_proj']))

n=4096
phase=torch.outer(torch.arange(n,device='cuda').float(),1e6**(-torch.arange(0,128,2,device='cuda')/128)).repeat(1,2)[:,None,:]
cos,sin=phase.cos().bfloat16(),phase.sin().bfloat16()
torch.manual_seed(143)
ids=torch.randint(0,embed.size(0),(128,n),device='cpu').cuda()
box=embed.new_empty((n,2048))
def run(indices):
    logits=[]
    for i in indices:
        if stage==0:
            x=F.embedding(ids[i],embed)
        else:
            d.recv(box,r-2,group=pipe)
            x=box
        for w in layers: x=block(x,w)
        if tp and stage==0:
            d.send(x.contiguous(),r+2,group=pipe)
        else:
            logits.append(F.linear(norm(x[-1:],final),embed))
    return logits
indices=range(replica*64,(replica+1)*64) if tp else range(128)
print("ready",r,flush=True)
run(list(indices)[:3])
print("warm",r,flush=True)
torch.cuda.synchronize()
d.barrier()
torch.cuda.synchronize()
if r==0:
    import link_meter
    link_meter.start()
d.barrier()
torch.cuda.synchronize()
start=time.monotonic()
t=time.perf_counter()
outputs=run(indices)
torch.cuda.synchronize()
d.barrier()
torch.cuda.synchronize()
end=time.monotonic()
if r==0: link_meter.end(start,end)
d.barrier()
elapsed=torch.tensor(time.perf_counter()-t,device='cuda')
d.all_reduce(elapsed,op=d.ReduceOp.MAX)
dest=Path(__file__).resolve().parent
if outputs and (not tp or r%2==0):
    scores=torch.cat(outputs).float()
    if not tp: torch.save(scores.cpu(),dest/'single_logits.pt')
    else:
        ref=torch.load(dest/'single_logits.pt',map_location='cpu',weights_only=True)[indices.start:indices.stop].cuda()
        print('replica',replica,'relative_l2',((scores-ref).norm()/ref.norm()).item(),'top1_agree',(scores.argmax(-1)==ref.argmax(-1)).sum().item(),flush=True)
if r==0:print('world seconds tokens/s req/s',world,elapsed.item(),128*n/elapsed.item(),128/elapsed.item(),flush=True)
d.destroy_process_group()
