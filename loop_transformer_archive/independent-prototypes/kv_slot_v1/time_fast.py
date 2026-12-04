import argparse,json,time,sys,hashlib,os,fcntl,random
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from transformers.cache_utils import DynamicCache,DynamicLayer
from slot_cache_exact import SlotCache as ReferenceCache,load_codec
from slot_cache_fast import SlotCache
P=Path(__file__).resolve().parent
@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--method',default='slots96');ap.add_argument('--smoke',action='store_true');ap.add_argument('--trained',action='store_true');ap.add_argument('--axis',action='store_true');ap.add_argument('--queue',action='store_true');ap.add_argument('--screen',action='store_true');ap.add_argument('--worker',type=int,default=0);ap.add_argument('--workers',type=int,default=1);a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(20261119);torch.backends.cuda.matmul.allow_tf32=False
 model=AutoModelForCausalLM.from_pretrained(P/'model',trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval();tok=AutoTokenizer.from_pretrained(P/'model',trust_remote_code=True,local_files_only=True);codec=load_codec(a.trained,a.axis);label=('exact_axis_' if a.axis else '')+('trained_' if a.trained else '')+a.method
 checkpoint_hash=hashlib.sha256((P/'calibration/codec_trained.pt').read_bytes()).hexdigest() if a.trained else 'PCA_layer_files';raw={};handles=[]
 for l in range(24):
  for kind,name in enumerate(['k_proj','v_proj']):
   def capture(mod,args,out,l=l,kind=kind):raw.setdefault((l,kind),[]).append(out.detach())
   handles.append(getattr(model.model.layers[l].self_attn,name).register_forward_hook(capture))
 def forward(ids,c):return model(torch.tensor([ids],device='cuda'),past_key_values=c,use_cache=True,exit_at_step=3,use_weighted_exit=False,logits_to_keep=1).logits
 docs=json.loads((P/'manifest32.json').read_text());indices=[0] if a.smoke else list(range(4)) if a.screen else list(range(len(docs)));random.Random(20261119).shuffle(indices)
 module=sys.modules[type(model).__module__];original=module.eager_attention_forward
 for unit,i in enumerate(indices):
  if not a.queue and unit%a.workers!=a.worker:continue
  dest=P/'results'/('fast_timing' if a.smoke else 'slots_pilot')/f'{i:03d}_{label}.json';dest.parent.mkdir(exist_ok=True)
  if dest.exists():continue
  lease=dest.with_suffix('.lock').open('a')
  try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:continue
  if dest.exists():continue
  d=docs[i];ids=d['context_ids'];assert ids==tok.encode(d['context'],add_special_tokens=False)
  stats={};calls=[0];start=time.time();torch.cuda.reset_peak_memory_stats()
  def observe(m,q,k,v,mask,*aa,**kw):
   out,w=original(m,q,k,v,mask,*aa,**kw);r,l=divmod(calls[0],24);calls[0]+=1
   idx=torch.linspace(max(0,q.shape[-2]-128),q.shape[-2]-1,min(8,q.shape[-2]),device='cuda').long()
   stats[r,l]={'q':q[0,:,idx].detach().clone(),'a':w[0,:,idx].detach().clone(),'o':out[0,idx].transpose(0,1).detach().clone()}
   return out,w
  module.eager_attention_forward=observe
  native=DynamicCache();native.layers=[DynamicLayer() for _ in range(96)];logits=forward(ids,native)
  module.eager_attention_forward=original
  c=SlotCache(native,model,raw,stats,codec,a.method);del native
  for l in range(24):
   for r in range(4):
    expected=ReferenceCache.reconstruct(c,l,r);actual=c.reconstruct(l,r)
    assert all(torch.equal(x,y) for x,y in zip(expected,actual)),('reconstruction',l,r)
  print('All96 cache reconstructions bitwise equal',flush=True)
  module.eager_attention_forward=lambda *aa,**kw:c.attention(original,*aa,**kw)
  generated=[];limit=6 if a.smoke else d['generation_kwargs']['max_gen_toks'];reason='length';eos=model.generation_config.eos_token_id;eos=eos if isinstance(eos,list) else [eos]
  for step in range(limit):
   t=int(logits[0,-1].argmax());generated.append(t)
   if t in eos:reason='eos';break
   text=tok.decode(generated,skip_special_tokens=False)
   if any(s in text for s in d['generation_kwargs']['until']):reason='stop';break
   if step+1<limit:
    raw.clear();stats.clear();c.calls=0;c.__class__=ReferenceCache;torch.cuda.synchronize();t0=time.perf_counter();expected=forward([t],c);torch.cuda.synchronize();old_forward=time.perf_counter()-t0
    raw.clear();stats.clear();c.calls=0;c.__class__=SlotCache;torch.cuda.synchronize();t0=time.perf_counter();actual=forward([t],c);torch.cuda.synchronize();new_forward=time.perf_counter()-t0;assert torch.equal(expected,actual),('logit mismatch',float((expected-actual).abs().max()))
    xs=c.raw_vectors();roots,errors=c.encode(xs);budget=24*4*2*16*(c.n+1)*128*2//4;fixed=c.nbytes()+c.metadata_bytes()+sum(z.numel()*2 for z in roots)+24*2*16*8;slots=(budget-fixed)//64;positions=torch.tensor([c.n],device='cuda')
    torch.cuda.synchronize();t0=time.perf_counter();oldmask,_=ReferenceCache.allocate(c,xs,errors,slots,positions);torch.cuda.synchronize();old_select=time.perf_counter()-t0;t0=time.perf_counter();newmask,_=c.allocate(xs,errors,slots,positions);torch.cuda.synchronize();new_select=time.perf_counter()-t0;print(json.dumps(dict(old_forward=old_forward,new_forward=new_forward,old_select=old_select,new_select=new_select)),flush=True);assert torch.equal(oldmask,newmask),('selection mismatch',int((oldmask!=newmask).sum()))
    logits=actual;c.finish();print('step',step,'logits and slot mask equal',flush=True)
  fullbytes=c.full_initial*c.n//len(ids);assert c.nbytes()+c.metadata_bytes()<=fullbytes//4
  result=dict(method=label,task=d['task'],doc_id=d['doc_id'],manifest_index=i,gold=d.get('gold'),generated_ids=generated,text=tok.decode(generated,skip_special_tokens=True),stop_reason=reason,seconds=time.time()-start,prompt_tokens=len(ids),initial_cache_bytes=c.initial_bytes,initial_full_bytes=c.full_initial,final_cache_bytes=c.nbytes(),final_full_bytes=fullbytes,initial_metadata=c.initial_metadata,final_metadata=c.metadata_bytes(),context_coverage=1.,allocation_audit=c.audit,peak_allocated_bytes=torch.cuda.max_memory_allocated(),shared_codec_bytes=sum(v[k].numel()*v[k].element_size() for l,v in codec.items() if isinstance(l,int) for k in ['mean','basis','decoder','propagation','axis'] if k in v),source_hashes={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in ['slot_cache_exact.py','run_slots_exact.py','manifest32.json','calibration/axis_weights_exact.json']},codec_checkpoint_sha256=checkpoint_hash)
  tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(result,ensure_ascii=False));tmp.replace(dest);print(i,label,len(generated),result['seconds'],flush=True)
  module.eager_attention_forward=original;raw.clear();stats.clear();del c;torch.cuda.empty_cache()
if __name__=='__main__':main()
