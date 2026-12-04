import sys,copy,json,importlib.util,torch
from pathlib import Path
from transformers import AutoModelForCausalLM,AutoTokenizer
from execution import HostCache,ChunkedPrefill
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('old_execution',P.parent/'long_context_resident/execution.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
@torch.inference_mode()
def main():
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
 m=AutoModelForCausalLM.from_pretrained(P.parent/'model',local_files_only=True,trust_remote_code=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval();tok=AutoTokenizer.from_pretrained(P.parent/'model',local_files_only=True,trust_remote_code=True);mod=sys.modules[type(m).__module__];orig=mod.eager_attention_forward
 ids=tok.encode('The answer is 417. '*32,add_special_tokens=False)
 def fw(x,c):return m(x,past_key_values=c,use_cache=True,exit_at_step=3,use_weighted_exit=False,logits_to_keep=1).logits
 a=HostCache();mod.eager_attention_forward=ChunkedPrefill(orig,128,False);logits=fw(torch.tensor([ids],device='cuda'),a);mod.eager_attention_forward=orig;b=old.HostCache();b.layers=copy.deepcopy(a.layers);x=logits.argmax(-1);errors=[]
 for step in range(4):
  aa=fw(x,a);bb=fw(x,b);errors.append(float((aa.float()-bb.float()).abs().max()));assert torch.equal(aa,bb)
  assert all(torch.equal(u.keys,v.keys) and torch.equal(u.values,v.values) for u,v in zip(a.layers,b.layers));x=aa.argmax(-1)
 result={'decode_logit_max_abs_difference':errors,'native_cache_bitwise_equal':True,'scope':'Short same-query full-model equivalence; no accuracy or speedup claim'};(P/'append_test.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
