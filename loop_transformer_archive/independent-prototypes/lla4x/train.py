"""Ouro per-head LLA, rank 96/160. Run with eight torchrun ranks."""
import json,math,os,random
from pathlib import Path
import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer

here=Path(__file__).resolve().parent
model_dir=here.parent/'model'
rank=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
assert dist.get_world_size()==8
torch.set_num_threads(1)
torch.manual_seed(419)
model=AutoModelForCausalLM.from_pretrained(model_dir,trust_remote_code=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval().requires_grad_(False)
tok=AutoTokenizer.from_pretrained(model_dir,trust_remote_code=True)
docs=[json.loads(l) for l in (here/'gsm_train.jsonl').read_text().splitlines()]
assert len(docs)==7473
random.Random(419).shuffle(docs)
def encode(d):
    return tok.encode(d['question']+'\n'+d['answer'],add_special_tokens=False)+[tok.eos_token_id]
def pack(ds):
    tokens=[x for d in ds for x in encode(d)]
    return torch.tensor(tokens[:len(tokens)//512*512]).view(-1,512)
cal=[encode(d)[:512] for d in docs[:255]]
val=pack(docs[255:511])[:32]
assert len(val)==32
train=pack(docs[511:])
layers=model.model.layers
keys=[(l,k) for l in range(24) for k in ('k','v')]
saved={};target={};forced=None;errors=[]
def capture(l,k):
    def hook(m,args,out):
        if forced is None: saved.setdefault((l,k),[]).append(out.detach())
        else: return forced[l,k].pop(0)
    return hook
def observe(l):
    def hook(m,args,out):
        if forced is None: target.setdefault(l,[]).append(out.detach())
        else: errors.append(F.mse_loss(out.float(),target[l].pop(0).float()))
    return hook
for l,layer in enumerate(layers):
    for k in ('k','v'):getattr(layer.self_attn,k+'_proj').register_forward_hook(capture(l,k))
    layer.self_attn.o_proj.register_forward_hook(observe(l))
def forward(ids):
    return model(ids,use_cache=False,exit_at_step=3,use_weighted_exit=False).logits
def stack(xs):
    # heads, tokens, loop*head_dim
    return torch.stack(xs,dim=-2).reshape(-1,4,16,128).permute(2,0,1,3).reshape(16,-1,512)
def save(obj,name):
    tmp=here/(name+'.tmp')
    torch.save(obj,tmp);tmp.replace(here/name)
init_path=here/'svd.pt'
if not init_path.exists():
    sums={};grams={};count=0
    with torch.no_grad():
        for ids in cal[rank::8]:
            saved.clear();target.clear()
            forward(torch.tensor([ids],device='cuda'))
            count+=len(ids)
            for key in keys:
                z=stack(saved[key]).float()
                if key not in sums:
                    sums[key]=z.sum(1);grams[key]=z.transpose(1,2)@z
                else:
                    sums[key]+=z.sum(1);grams[key].baddbmm_(z.transpose(1,2),z)
    nt=torch.tensor(count,device='cuda');dist.all_reduce(nt)
    init={}
    for key in keys:
        dist.all_reduce(sums[key]);dist.all_reduce(grams[key])
        if rank==0:
            mu=sums[key]/nt
            cov=grams[key]/nt-mu[:,:,None]*mu[:,None,:]
            _,vec=torch.linalg.eigh(cov)
            n=96 if key[1]=='k' else 160
            init[key]=(mu.cpu(),vec[:,:,-n:].contiguous().cpu())
    if rank==0:save(init,'svd.pt')
    dist.barrier()
init=torch.load(init_path,map_location='cpu',weights_only=True)
params=torch.nn.ParameterDict()
mu={}
for key,(avg,vec) in init.items():
    name='%d%s'%key
    mu[key]=avg.cuda()
    for suffix in ('down','up'):params[name+suffix]=torch.nn.Parameter(vec.cuda().clone())
del init
opt=torch.optim.AdamW(params.parameters(),lr=.001)
def objective(sample):
    global forced
    ids=sample[None].cuda()
    saved.clear();target.clear();errors.clear()
    with torch.no_grad(): teacher=forward(ids).float().log_softmax(-1)
    forced={}
    for key in keys:
        name='%d%s'%key
        z=stack(saved.pop(key))
        enc=(z-mu[key][:,None]).bfloat16() @ params[name+'down'].bfloat16()
        rec=(enc @ params[name+'up'].bfloat16().transpose(1,2)).float()+mu[key][:,None]
        loops=rec.bfloat16().reshape(16,-1,4,128).permute(2,1,0,3).reshape(4,1,-1,2048)
        forced[key]=list(loops.unbind())
    pred=forward(ids).float().log_softmax(-1)
    forced=None
    kl=F.kl_div(pred,teacher,log_target=True,reduction='sum')/ids.numel()
    return kl,torch.stack(errors).mean()
steps=3000
start=0;best=float('inf')
if (here/'resume.pt').exists():
    state=torch.load(here/'resume.pt',map_location='cpu',weights_only=True)
    params.load_state_dict(state['codec']);opt.load_state_dict(state['optimizer'])
    start=state['step'];best=state['best'];del state
def validate(step):
    with torch.no_grad():
        v=sum(objective(row)[0] for row in val[rank::8])/32
        dist.all_reduce(v)
    if rank==0:print('validation',step,v.item(),flush=True)
    return v.item()
if start==0:validate(0)
for step in range(start+1,steps+1):
    idx=random.Random(419+step).sample(range(len(train)),8)[rank]
    lr=.001*(step/100 if step<=100 else .05+.95*(1+math.cos(math.pi*(step-100)/2900))/2)
    opt.param_groups[0]['lr']=lr
    opt.zero_grad(set_to_none=True)
    kl,att=objective(train[idx]);(kl+.5*att).backward()
    for layer in range(24):
        ps=[p for k,p in params.items() if k in [f'{layer}{axis}{direction}' for axis in ('k','v') for direction in ('up','down')]]
        flat=torch.cat([p.grad.flatten() for p in ps])
        dist.all_reduce(flat);flat.div_(8)
        for p,g in zip(ps,flat.split([p.numel() for p in ps])):p.grad.copy_(g.view_as(p))
    opt.step()
    if rank==0 and (step<=2 or step%50==0):print('step',step,'local_kl',kl.item(),'attention_mse',att.item(),flush=True)
    if step%200==0:
        score=validate(step)
        if rank==0:
            if score<best:best=score;save(params.state_dict(),'best.pt')
            save(dict(codec=params.state_dict(),optimizer=opt.state_dict(),step=step,best=best),'resume.pt')
        dist.barrier()
dist.destroy_process_group()
