from work_queue import claim
import argparse,hashlib,json,random,time,sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from transformers.cache_utils import DynamicCache,DynamicLayer
from conservative_latent_cache import ConservativeLatentCache as LatentVersionsCache
P=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def native_cache():
 c=DynamicCache();c.layers=[DynamicLayer() for _ in range(96)];return c

@torch.inference_mode()
def main():
 a=argparse.ArgumentParser();a.add_argument('--worker',type=int,default=0);a.add_argument('--workers',type=int,default=8);a.add_argument('--smoke',action='store_true');a.add_argument('--all-tasks',action='store_true');args=a.parse_args()
 torch.set_num_threads(2);torch.manual_seed(20261114);torch.backends.cuda.matmul.allow_tf32=False
 tok=AutoTokenizer.from_pretrained(P/'model',trust_remote_code=True,local_files_only=True)
 model=AutoModelForCausalLM.from_pretrained(P/'model',trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval()
 def forward(ids,c):return model(torch.tensor([ids],device='cuda'),past_key_values=c,use_cache=True,exit_at_step=3,use_weighted_exit=False,logits_to_keep=1).logits
 hidden={}
 def capture(module,args,kwargs):hidden[kwargs['current_ut'],module.layer_idx]=kwargs['hidden_states'].detach().clone()
 hooks=[layer.self_attn.register_forward_pre_hook(capture,with_kwargs=True) for layer in model.model.layers]
 docs=json.loads((P/'pilot_manifest.json').read_text())
 methods=['conservative']
 units=[(i,m) for i in range(len(docs) if args.all_tasks else 4) for m in methods]
 if args.smoke:units=[(0,'conservative')]
 random.Random(20261116).shuffle(units)
 for unit,(i,method) in enumerate(units):
  out=P/'results'/('conservative_smoke' if args.smoke else 'conservative_pilot')/f'{i:03d}_{method}.json';out.parent.mkdir(parents=True,exist_ok=True)
  if out.exists():continue
  lease=claim(out)
  if lease is None:continue
  d=docs[i];ids=tok.encode(d['context'],add_special_tokens=False);assert ids==d['context_ids']
  start=time.time();native=native_cache();stats={};calls=[0]
  module=sys.modules[type(model).__module__];original=module.eager_attention_forward
  def observe(m,q,k,v,mask,*aa,**kk):
   out,w=original(m,q,k,v,mask,*aa,**kk);r,l=divmod(calls[0],24);calls[0]+=1
   stats.setdefault(('q',l),torch.empty((4,16,128),device=q.device))[r]=q[0].float().square().mean(-2)
   stats.setdefault(('p',l),torch.empty((4,16,k.shape[-2]),device=q.device))[r]=w[0].float().mean(-2)
   return out,w
  module.eager_attention_forward=observe
  logits=forward(ids,native)
  module.eager_attention_forward=original
  c=LatentVersionsCache(native,model,hidden,stats)
  module.eager_attention_forward=lambda *aa,**kk:c.attention(original,*aa,**kk)
  if method=='full':
   token=int(logits[0,-1].argmax());expected=forward([token],native);actual=forward([token],c);c.finish()
   assert torch.equal(expected,actual),float((expected-actual).abs().max())
   del c,native
   native=native_cache();logits=forward(ids,native);c=AdaptiveCache(native,method)
  del native
  generated=[];limit=8 if args.smoke else d['generation_kwargs']['max_gen_toks'];reason='length'
  eos=model.generation_config.eos_token_id;eos=eos if isinstance(eos,list) else [eos]
  for step in range(limit):
   t=int(logits[0,-1].argmax());generated.append(t)
   if t in eos:reason='eos';break
   text=tok.decode(generated,skip_special_tokens=False)
   if any(s in text for s in d['generation_kwargs']['until']):reason='stop';break
   if step+1<limit:logits=forward([t],c);c.finish()
  fullbytes=c.full_initial*c.n//len(ids)
  if method in ['mixed','anchor']:assert c.nbytes()<=fullbytes//4
  result=dict(method=method,task=d['task'],doc_id=d['doc_id'],manifest_index=i,gold=d.get('gold'),generated_ids=generated,text=tok.decode(generated,skip_special_tokens=True),stop_reason=reason,seconds=time.time()-start,prompt_tokens=len(ids),initial_cache_bytes=c.initial_bytes,initial_full_bytes=c.full_initial,final_cache_bytes=c.nbytes(),final_full_bytes=fullbytes,context_coverage=c.audit['root_coverage'],allocation_audit=c.audit,initial_metadata=c.initial_metadata,final_metadata=c.metadata_bytes(),smoke=args.smoke,source_hashes={p.name:sha(p) for p in [P/'run_conservative_pilot.py',P/'conservative_latent_cache.py',P/'latent_versions_cache.py',P/'risk_calibration.json',P/'compact_directory.py',P/'byte_slot_allocator.py',P/'head_facility_cache.py',P/'native_version_selector.py',P/'pilot_manifest.json']})
  temp=out.with_suffix('.tmp');temp.write_text(json.dumps(result,ensure_ascii=False));temp.replace(out)
  print(i,method,len(generated),result['seconds'],flush=True)
  module.eager_attention_forward=original
  del c;torch.cuda.empty_cache()
if __name__=='__main__':main()
