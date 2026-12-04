import sys,json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache,DynamicLayer
from head_facility_cache import FacilityCache
P=Path(__file__).resolve().parent
@torch.inference_mode()
def main():
 torch.set_num_threads(2);model=AutoModelForCausalLM.from_pretrained(P/'model',trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval()
 docs=json.loads((P/'pilot_manifest.json').read_text());module=sys.modules[type(model).__module__];original=module.eager_attention_forward;rows=[]
 for i in range(4):
  stats={};calls=[0]
  def observe(m,q,k,v,mask,*a,**kw):
   out,w=original(m,q,k,v,mask,*a,**kw);r,l=divmod(calls[0],24);calls[0]+=1
   stats.setdefault(('q',l),torch.empty((4,16,128),device=q.device))[r]=q[0].float().square().mean(-2)
   stats.setdefault(('p',l),torch.empty((4,16,k.shape[-2]),device=q.device))[r]=w[0].float().mean(-2)
   return out,w
  module.eager_attention_forward=observe;c=DynamicCache();c.layers=[DynamicLayer() for _ in range(96)]
  model(torch.tensor([docs[i]['context_ids']],device='cuda'),past_key_values=c,use_cache=True,exit_at_step=3,use_weighted_exit=False,logits_to_keep=1)
  module.eager_attention_forward=original
  fake=type('StatsHolder',(),{})();fake.stats=stats
  for l in range(24):
   x=torch.stack([torch.stack([getattr(c.layers[r*24+l],k)[0] for r in range(4)]) for k in ['keys','values']])
   cost,drop=FacilityCache.cost(fake,x,l)
   for kind in range(2):
    measured=json.loads((P/'results/sensitivity'/f'{i:03d}_{l:02d}_{kind}.json').read_text())
    rows.append(dict(index=i,layer=l,kind=kind,proxy=float(cost[kind,...,3].sum()),kl=sum(measured['kl'])/8))
  del c,stats
 weights=[]
 for l in range(24):
  weights.append([sum(r['kl'] for r in rows if r['layer']==l and r['kind']==k)/max(1e-12,sum(r['proxy'] for r in rows if r['layer']==l and r['kind']==k)) for k in range(2)])
 (P/'risk_calibration.json').write_text(json.dumps(dict(scope='Four development prompts; teacher-forced causal intervention KL divided by attention-output proxy; no gold labels',weights=weights,rows=rows),indent=2));print(weights,flush=True)
if __name__=='__main__':main()
