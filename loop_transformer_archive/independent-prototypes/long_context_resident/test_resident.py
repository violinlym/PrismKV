import sys,copy,json,torch
from pathlib import Path
from transformers import AutoModelForCausalLM,AutoTokenizer
from execution import HostCache,ChunkedPrefill,make_resident
from run_long import HostFTS
P=Path(__file__).resolve().parent
@torch.inference_mode()
def main():
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
 m=AutoModelForCausalLM.from_pretrained(P.parent/'model',local_files_only=True,trust_remote_code=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval();tok=AutoTokenizer.from_pretrained(P.parent/'model',local_files_only=True,trust_remote_code=True);mod=sys.modules[type(m).__module__];orig=mod.eager_attention_forward
 ids=tok.encode('Remember the number 417. '*32,add_special_tokens=False)
 def fw(x,c):return m(x,past_key_values=c,use_cache=True,exit_at_step=3,use_weighted_exit=False,logits_to_keep=1).logits
 native=HostCache();mod.eager_attention_forward=ChunkedPrefill(orig,128,False);logits=fw(torch.tensor([ids],device='cuda'),native);mod.eager_attention_forward=orig;result={}
 for kind in ['full','fts_exact']:
  host=copy.deepcopy(native) if kind=='full' else HostFTS(native);gpu=make_resident(copy.deepcopy(host));x=logits.argmax(-1);deltas=[]
  for step in range(4):
   a=fw(x,host);b=fw(x,gpu);deltas.append(float((a.float()-b.float()).abs().max()));assert torch.equal(a,b),(kind,step,deltas)
   if kind=='fts_exact':host.finish();gpu.finish()
   assert host.nbytes()==gpu.nbytes();x=a.argmax(-1)
  result[kind]=deltas
 (P/'resident_test.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
