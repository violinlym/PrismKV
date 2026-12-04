import argparse,sys,json,time,fcntl,hashlib,random,os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from execution import HostCache,ChunkedPrefill,move_sparse_to_gpu,make_resident
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent/'anchor_compete75'));sys.path.insert(0,str(P.parent/'full_baselines_v2'))
from sparse_cache import SparseCache
from native_cache import ExactFTSCache
class HostFTS(ExactFTSCache):
 def update(self,k,v,layer_idx,cache_kwargs=None):
  device=k.device;a,b=super().update(k.to(getattr(self,'storage_device','cpu')),v.to(getattr(self,'storage_device','cpu')),layer_idx,cache_kwargs);return a.to(device),b.to(device)
@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--method',required=True);ap.add_argument('--smoke',action='store_true');a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(20261115);torch.backends.cuda.matmul.allow_tf32=False;a.output.mkdir(parents=True,exist_ok=True)
 model=AutoModelForCausalLM.from_pretrained(P.parent/'model',trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval();tok=AutoTokenizer.from_pretrained(P.parent/'model',trust_remote_code=True,local_files_only=True);module=sys.modules[type(model).__module__];original=module.eager_attention_forward;docs=json.loads(a.manifest.read_text());indices=list(range(len(docs)));random.Random(20261115).shuffle(indices)
 if a.smoke:indices=[min(indices,key=lambda i:len(docs[i]['context_ids']))]
 def forward(ids,c):return model(torch.tensor([ids],device='cuda'),past_key_values=c,use_cache=True,exit_at_step=3,use_weighted_exit=False,logits_to_keep=1).logits
 for i in indices:
  dest=a.output/f'{i:03d}_{a.method}.json'
  if dest.exists():continue
  lease=dest.with_suffix('.lock').open('a')
  try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:lease.close();continue
  if dest.exists():lease.close();continue
  d=docs[i];ids=d['context_ids'];assert ids==tok.encode(d['context'],add_special_tokens=False);assert len(ids)+d['generation_kwargs']['max_gen_toks']<=65536
  start=time.time();torch.cuda.reset_peak_memory_stats();native=HostCache();prefill=ChunkedPrefill(original,128,observe=a.method.startswith('anchor'));module.eager_attention_forward=prefill;logits=forward(ids,native);prefill_seconds=time.time()-start;module.eager_attention_forward=original
  if a.method=='full':c=native
  elif a.method=='fts_exact':c=HostFTS(native)
  else:c=move_sparse_to_gpu(SparseCache(native,model,{},prefill.stats,{},a.method))
  del native,prefill;torch.cuda.empty_cache()
  if a.method=='fts_exact' or (a.method=='full' and len(ids)+d['generation_kwargs']['max_gen_toks']<=32768):c=make_resident(c)
  initial=c.nbytes();initial_meta=c.metadata_bytes() if hasattr(c,'metadata_bytes') else 0
  if a.method.startswith('anchor'):module.eager_attention_forward=lambda *args,**kw:c.attention(original,*args,**kw)
  generated=[];reason='length';eos=model.generation_config.eos_token_id;eos=eos if isinstance(eos,list) else [eos];limit=3 if a.smoke else d['generation_kwargs']['max_gen_toks']
  for step in range(limit):
   t=int(logits[0,-1].argmax());generated.append(t)
   if t in eos:reason='eos';break
   text=tok.decode(generated,skip_special_tokens=False)
   if any(s in text for s in d['generation_kwargs']['until']):reason='stop';break
   if step+1<limit:
    logits=forward([t],c)
    if a.method!='full':c.finish()
  n=c.get_seq_length();meta=c.metadata_bytes() if hasattr(c,'metadata_bytes') else 0
  if a.method.startswith('anchor'):assert c.nbytes()+meta<=786432*n//4
  result=dict(method=a.method,manifest_index=i,task=d['task'],subtask=d.get('subtask'),doc_id=d['doc_id'],length_band=d.get('length_band'),answers=d['answers'],text=tok.decode(generated,skip_special_tokens=True),generated_ids=generated,prompt_tokens=len(ids),cache_tokens=n,stop_reason=reason,prefill_seconds=prefill_seconds,seconds=time.time()-start,initial_cache_bytes=initial,initial_metadata=initial_meta,initial_full_bytes=786432*len(ids),final_cache_bytes=c.nbytes(),final_metadata=meta,final_full_bytes=786432*n,context_coverage=c.coverage() if hasattr(c,'coverage') else 1.,allocation_audit=getattr(c,'audit',None),peak_gpu_allocated=torch.cuda.max_memory_allocated(),cache_device=getattr(c,'storage_device','cuda'),execution='BF16; identical chunked prefill; FTS and Full <=32K resident GPU, longer Full on CPU; accuracy-only execution',manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),source_hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [P/'run_long.py',P/'execution.py',P.parent/'anchor_compete75/sparse_cache.py',P.parent/'full_baselines_v2/native_cache.py']})
  tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(result,ensure_ascii=False));tmp.replace(dest);print(i,a.method,len(ids),len(generated),result['seconds'],flush=True);module.eager_attention_forward=original;del c;torch.cuda.empty_cache();lease.close()
if __name__=='__main__':main()
