import argparse,json,sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
P=Path(__file__).resolve().parent

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int,required=True);a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(20261118+a.worker)
 model=AutoModelForCausalLM.from_pretrained(P/'model',trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval();model.requires_grad_(False)
 handle=model.model.embed_tokens.register_forward_hook(lambda m,aa,out:out.requires_grad_(True))
 mod=sys.modules[type(model).__module__];original=mod.eager_attention_forward;outputs=[]
 def observe(*args,**kwargs):
  out,w=original(*args,**kwargs);out.retain_grad();outputs.append(out);return out,w
 mod.eager_attention_forward=observe
 docs=json.loads((P/'calibration/propagation_manifest.json').read_text());ids=docs[a.worker]['ids'][-128:]
 logits=model(torch.tensor([ids],device='cuda'),use_cache=False,exit_at_step=3,use_weighted_exit=False,logits_to_keep=1).logits[0,-1].float();logp=logits.log_softmax(-1);sign=torch.randint(0,2,logp.shape,device='cuda').float()*2-1
 loss=(logp*logp.detach().exp().sqrt()*sign).sum();loss.backward()
 assert len(outputs)==96
 gains=torch.stack([o.grad[0].float().square().mean((0,2)) for o in outputs]).view(4,24,16).permute(1,0,2).cpu()
 torch.save(gains,P/'calibration'/f'propagation_{a.worker}.pt');print('saved',a.worker,float(gains.mean()),flush=True)
if __name__=='__main__':main()
