import sys,json,torch
from pathlib import Path
from transformers import AutoModelForCausalLM,AutoTokenizer
from transformers.cache_utils import DynamicCache,DynamicLayer
from execution import HostCache,ChunkedPrefill
P=Path(__file__).resolve().parent
@torch.inference_mode()
def main():
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
 m=AutoModelForCausalLM.from_pretrained(P.parent/'model',trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval();tok=AutoTokenizer.from_pretrained(P.parent/'model',trust_remote_code=True,local_files_only=True);module=sys.modules[type(m).__module__];original=module.eager_attention_forward
 ids=tok.encode('The silver key opens the blue door. Remember this fact. '*32,add_special_tokens=False);x=torch.tensor([ids],device='cuda');ref=DynamicCache();ref.layers=[DynamicLayer() for _ in range(96)]
 def forward(x,c):return m(x,past_key_values=c,use_cache=True,exit_at_step=3,use_weighted_exit=False,logits_to_keep=1).logits.float()
 a=forward(x,ref);checkhost=HostCache();h=forward(x,checkhost);print('host_only_diff',float((a-h).abs().max()),flush=True);del checkhost;legacy=a;del ref;ref=DynamicCache();ref.layers=[DynamicLayer() for _ in range(96)];module.eager_attention_forward=ChunkedPrefill(original,chunk=128,observe=False);a=forward(x,ref);legacy_diff=float((legacy-a).abs().max());module.eager_attention_forward=ChunkedPrefill(original,chunk=128);host=HostCache();b=forward(x,host);delta=float((a-b).abs().max());kv_equal=all(torch.equal(ref.layers[i].keys.cpu(),host.layers[i].keys) and torch.equal(ref.layers[i].values.cpu(),host.layers[i].values) for i in range(96));module.eager_attention_forward=original
 decode=[]
 for _ in range(3):
  assert int(a.argmax())==int(b.argmax());x=a.argmax(-1).to('cuda');a=forward(x,ref);b=forward(x,host);decode.append(float((a-b).abs().max()))
 result={'prompt_tokens':len(ids),'legacy_dense_vs_chunked_logits_max_abs_diff':legacy_diff,'scope':'GPU vs CPU KV storage with identical chunked prefill; all long-context methods must use this same attention path','prefill_logits_max_abs_diff':delta,'all_native_kv_bitwise_equal':kv_equal,'decode_logits_max_abs_diff':decode,'host_cache_bytes':host.nbytes(),'note':'If chunked arithmetic differs, quantify before accepting; no assertion of full bitwise equivalence from short test alone.'};(P/'execution_test.json').write_text(json.dumps(result,indent=2));print(result)
 assert kv_equal and delta==0 and max(decode)==0
if __name__=='__main__':main()
