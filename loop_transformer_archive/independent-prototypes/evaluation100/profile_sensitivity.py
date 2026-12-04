"""Causal one-component intervention; prompt-only calibration, no gold answers."""
import argparse,json,time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache,DynamicLayer
from native_cache import NativeCache
P=Path(__file__).resolve().parent
@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int,required=True);a=ap.parse_args();torch.set_num_threads(2)
 model=AutoModelForCausalLM.from_pretrained(P/'model',trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval()
 docs=json.loads((P/'pilot_manifest.json').read_text());out=P/'results/sensitivity';out.mkdir(exist_ok=True)
 def forward(ids,c):return model(torch.tensor([ids],device='cuda'),past_key_values=c,use_cache=True,exit_at_step=3,use_weighted_exit=False,logits_to_keep=1).logits[0,-1].float()
 for i in range(4):
  native=DynamicCache();native.layers=[DynamicLayer() for _ in range(96)]
  initial=forward(docs[i]['context_ids'],native);reference=[];tokens=[];c=NativeCache(native,'full');logits=initial
  for step in range(8):
   t=int(logits.argmax());tokens.append(t);logits=forward([t],c);c.finish();reference.append(logits.log_softmax(-1))
  del c
  for unit in range(a.worker,48,8):
   l,kind=divmod(unit,2);dest=out/f'{i:03d}_{l:02d}_{kind}.json'
   if dest.exists():continue
   c=NativeCache(native,'full');x=c.data[l][kind];err=float((x.float()-x[3:].float()).square().mean())
   x.copy_(x[3:].expand_as(x).clone());kl=[];agreement=[]
   for step,t in enumerate(tokens):
    lp=forward([t],c).log_softmax(-1);c.finish();target=reference[step]
    kl.append(float((target.exp()*(target-lp)).sum()));agreement.append(int(lp.argmax()==target.argmax()))
   dest.write_text(json.dumps(dict(index=i,layer=l,kind=['K','V'][kind],local_mse=err,kl=kl,top1_agreement=agreement,scope='Only this layer/component prefill versions replaced by loop3; new decode KV full; 8 fixed Full-greedy tokens')))
   print(i,l,kind,sum(kl)/len(kl),flush=True);del c
if __name__=='__main__':main()
