"""Local intervention profiling; no benchmark accuracy or propagation claims."""
import json,sys,time,hashlib
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache,DynamicLayer
from scipy.stats import spearmanr
P=Path(__file__).resolve().parent;B=P.parent
@torch.inference_mode()
def main():
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
 docs=json.loads((B/'anchor_compete75/manifest64.json').read_text());selected=[]
 for task in sorted({d['task'] for d in docs}):selected.extend([i for i,d in enumerate(docs) if d['task']==task][2:4])
 m=AutoModelForCausalLM.from_pretrained(B/'model',local_files_only=True,trust_remote_code=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval();mod=sys.modules[type(m).__module__];orig=mod.eager_attention_forward;rows=[];max_identity=0.
 for index in selected:
  d=docs[index];stats={};calls=[0]
  def observe(module,q,k,v,mask,*args,**kwargs):
   out,w=orig(module,q,k,v,mask,*args,**kwargs);r,l=divmod(calls[0],24);calls[0]+=1;sel=torch.linspace(max(0,q.shape[-2]-32),q.shape[-2]-1,min(8,q.shape[-2]),device=q.device).long()
   stats[r,l]={'q':q[0,:,sel].float().clone(),'a':w[0,:,sel].float().clone(),'mass':w[0].float().mean((0,1))};return out,w
  native=DynamicCache();native.layers=[DynamicLayer() for _ in range(96)];mod.eager_attention_forward=observe
  m(torch.tensor([d['context_ids']],device='cuda'),past_key_values=native,use_cache=True,exit_at_step=3,use_weighted_exit=False,logits_to_keep=1);mod.eager_attention_forward=orig;n=len(d['context_ids']);tokens=torch.linspace(0,n-1,min(12,n),device='cuda').long()
  for l in range(24):
   mass=torch.stack([stats[r,l]['mass'] for r in range(4)]).mean(0)
   for r in range(3):
    st=stats[r,l];q=st['q'];a=st['a'];a=a/a.sum(-1,keepdim=True);k=native.layers[r*24+l].keys[0].float();v=native.layers[r*24+l].values[0].float();kr=native.layers[3*24+l].keys[0].float();vr=native.layers[3*24+l].values[0].float();o=a@v;energy=o.square().sum(-1).mean().clamp_min(1e-12)
    dk=(kr-k)[:,tokens];dv=(vr-v)[:,tokens];delta=torch.einsum('hqd,hbd->bhq',q,dk)/(q.shape[-1]**.5);ab=a[:,:,tokens].permute(2,0,1);logits=a.log()[None].expand(len(tokens),-1,-1,-1).clone()
    bi=torch.arange(len(tokens),device='cuda');logits[bi,:,:,tokens]+=delta;changed=logits.softmax(-1)@v;test_energy=o[:,4:].square().sum(-1).mean().clamp_min(1e-12);train_energy=o[:,:4].square().sum(-1).mean().clamp_min(1e-12);actual_k=(changed[:,:,4:]-o[None,:,4:]).square().sum(-1).mean((1,2))/test_energy
    factor=ab*torch.expm1(delta)/(1+ab*torch.expm1(delta));analytic=factor[:,:,:,None]*(v[:,tokens].permute(1,0,2)[:,:,None,:]-o[None]);pred_k=analytic[:,:,4:].square().sum(-1).mean((1,2))/test_energy;train_k=analytic[:,:,:4].square().sum(-1).mean((1,2))/train_energy;max_identity=max(max_identity,float((actual_k-pred_k).abs().max()))
    actual_v=(ab[:,:,4:,None]*dv.permute(1,0,2)[:,:,None,:]).square().sum(-1).mean((1,2))/test_energy
    train_v=(ab[:,:,:4,None]*dv.permute(1,0,2)[:,:,None,:]).square().sum(-1).mean((1,2))/train_energy
    scalar_v=ab[:,:,:4].square().mean((1,2))*dv.square().sum(-1).mean(0)/train_energy
    linear_v=ab[:,:,:4].mean((1,2))*dv.square().sum(-1).mean(0)/train_energy
    for kind,old,diff,actual in [('K',k,dk,actual_k),('V',v,dv,actual_v)]:
     den=old[:,tokens].square().sum((0,2)).clamp_min(old.square().sum((0,2)).mean()*1e-6+1e-12);res=diff.square().sum((0,2))/den;proxy=mass[tokens]*res
     for j,t in enumerate(tokens.tolist()):rows.append({'manifest_index':index,'task':d['task'],'layer':l,'loop':r,'kind':kind,'token':t,'relative_residual':float(res[j]),'mass':float(mass[t]),'proxy':float(proxy[j]),'sampled_residual_proxy':float(ab[j,:,:4].mean()*res[j]),'sampled_headaware_proxy':float(train_k[j] if kind=='K' else train_v[j]),'sampled_scalar_squared_proxy':None if kind=='K' else float(scalar_v[j]),'sampled_scalar_linear_proxy':None if kind=='K' else float(linear_v[j]),'local_normalized_output_error':float(actual[j])})
  del native,stats;torch.cuda.empty_cache();print('profiled',index,d['task'],flush=True)
 summary=[]
 for kind in ['K','V']:
  rr=[x for x in rows if x['kind']==kind];summary.append({'kind':kind,'n':len(rr),'spearman':float(spearmanr([x['proxy'] for x in rr],[x['local_normalized_output_error'] for x in rr]).statistic)})
 result={'scope':'Eight new prompts; first four probe queries predict final four held-out probe queries. Prefill only; one-token one-kind replacement with loop 4; local attention output error, not propagated final-logit error or generation accuracy. Query probes and token probes are deterministic, not selected by correctness.','indices':selected,'summary':summary,'max_K_analytic_vs_direct_absolute_difference':max_identity,'rows':rows,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()};(P/'proxy_holdout_profile.json').write_text(json.dumps(result,indent=2));print(summary,flush=True)
if __name__=='__main__':main()
