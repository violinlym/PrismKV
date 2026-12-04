"""Teacher-forced stage ablation. Over-budget diagnostics, NOT task accuracy."""
import json,argparse,time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache,DynamicLayer
from native_cache import NativeCache
P=Path(__file__).resolve().parent
class StageCache(NativeCache):
 def __init__(self,native,initial,decode):
  super().__init__(native,initial);self.initial=initial;self.decode=decode;self.history=[None]*24
 def pick(self,x,r,method):return x[:,r if method=='full' else (0 if r==0 else 1) if method=='fts' else 0]
 def update(self,k,v,layer_idx,cache_kwargs=None):
  r,l=divmod(layer_idx,24);x=torch.stack((k[0],v[0]));self.pending[r,l]=x
  seq=[self.pick(self.data[l],r,self.initial)]
  if self.history[l] is not None:seq.append(self.pick(self.history[l],r,self.decode))
  seq.append(x);out=torch.cat(seq,-2);return out[0][None],out[1][None]
 def finish(self):
  for l in range(24):
   x=torch.stack([self.pending[r,l] for r in range(4)],1)
   self.method=self.decode;x=self.pack(x);self.method=self.initial
   self.history[l]=x if self.history[l] is None else torch.cat((self.history[l],x),-2)
  self.pending.clear();self.n+=1
@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--index',type=int,required=True);a=ap.parse_args();torch.set_num_threads(2)
 d=json.loads((P/'pilot_manifest.json').read_text())[a.index]
 ref=json.loads((P/'results/native_pilot'/f'{a.index:03d}_full.json').read_text())['generated_ids'][:32]
 model=AutoModelForCausalLM.from_pretrained(P/'model',trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval()
 def forward(ids,c):return model(torch.tensor([ids],device='cuda'),past_key_values=c,use_cache=True,exit_at_step=3,use_weighted_exit=False,logits_to_keep=1).logits[0,-1].float()
 native=DynamicCache();native.layers=[DynamicLayer() for _ in range(96)];forward(d['context_ids'],native)
 reference=[];rows=[]
 for initial,decode in [('full','full'),('single','full'),('full','single'),('single','single'),('fts','full'),('full','fts'),('fts','fts'),('medoid','full')]:
  c=StageCache(native,initial,decode);kl=[];match=[]
  for step,t in enumerate(ref[:-1]):
   logits=forward([t],c);c.finish();lp=logits.log_softmax(-1)
   if (initial,decode)==('full','full'):reference.append(lp.clone())
   target=reference[step];kl.append(float((target.exp()*(target-lp)).sum()));match.append(int(lp.argmax()==target.argmax()))
  rows.append(dict(prefill=initial,decode=decode,mean_kl=sum(kl)/len(kl),top1_agreement=sum(match)/len(match),kl=kl));print(rows[-1]['prefill'],decode,rows[-1]['mean_kl'],rows[-1]['top1_agreement'],flush=True)
  del c
 out=P/'results/stage_diagnostics';out.mkdir(exist_ok=True)
 (out/f'{a.index:03d}.json').write_text(json.dumps(dict(scope='teacher forced 31 transitions; not accuracy, not 25 percent budget',index=a.index,rows=rows),indent=2))
if __name__=='__main__':main()
