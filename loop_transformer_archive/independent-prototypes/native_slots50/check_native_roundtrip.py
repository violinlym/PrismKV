import json,torch
from pathlib import Path
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache,DynamicLayer
from nonlinear_set_cache import FlexibleSetCache,load_codec
P=Path(__file__).resolve().parent
class Fixed(FlexibleSetCache):
 def allocate(self,xs,slots,positions):
  keep=torch.zeros(24,2,16,xs[0].shape[2],4,device='cuda',dtype=torch.bool);keep[...,0]=True;keep[...,3]=True;return keep,{}
 def __init__(self,*a,**kw):
  try:super().__init__(*a,**kw)
  except AssertionError:
   assert self.nbytes()==self.full_initial//2 and self.metadata_bytes()==24*2*16*self.n
@torch.inference_mode()
def main():
 torch.set_num_threads(2);model=AutoModelForCausalLM.from_pretrained(P/'model',trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval();raw={}
 for l in range(24):
  for k,name in enumerate(['k_proj','v_proj']):
   def hook(m,a,o,l=l,k=k):raw.setdefault((l,k),[]).append(o.detach())
   getattr(model.model.layers[l].self_attn,name).register_forward_hook(hook)
 d=next(d for d in json.loads((P/'calibration/train_manifest.json').read_text()) if d['split']=='profile');native=DynamicCache();native.layers=[DynamicLayer() for _ in range(96)];model(torch.tensor([d['ids']],device='cuda'),past_key_values=native,use_cache=True,exit_at_step=3,use_weighted_exit=False,logits_to_keep=1);c=Fixed(native,model,raw,{},load_codec());rows=[]
 for l in range(24):
  for r in range(4):
   k,v=c.reconstruct(l,r);target=native.layers[(0 if r==0 else 3)*24+l];rows.append(dict(layer=l,loop=r,K_equal=torch.equal(k,target.keys),V_equal=torch.equal(v,target.values),K_max_error=float((k-target.keys).abs().max()),V_max_error=float((v-target.values).abs().max())))
 report=dict(scope='Roundtrip only, intentionally holds full two versions plus bitmap; NOT a budget-valid candidate',rows=rows);(P/'results/native_roundtrip.json').write_text(json.dumps(report,indent=2));print('K exact',sum(r['K_equal'] for r in rows),'V exact',sum(r['V_equal'] for r in rows),'maxK',max(r['K_max_error'] for r in rows))
main()
