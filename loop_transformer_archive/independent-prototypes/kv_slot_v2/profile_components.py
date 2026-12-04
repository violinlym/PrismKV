import argparse,json,sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache,DynamicLayer
from slot_cache import SlotCache,load_codec
P=Path(__file__).resolve().parent
@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int,required=True);a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(20261119+a.worker);torch.backends.cuda.matmul.allow_tf32=False
 model=AutoModelForCausalLM.from_pretrained(P/'model',trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval();codec=load_codec(True);raw={}
 for l in range(24):
  for kind,name in enumerate(['k_proj','v_proj']):
   def hook(m,aa,out,l=l,kind=kind):raw.setdefault((l,kind),[]).append(out.detach())
   getattr(model.model.layers[l].self_attn,name).register_forward_hook(hook)
 def forward(ids,c):return model(torch.tensor([ids],device='cuda'),past_key_values=c,use_cache=True,exit_at_step=3,use_weighted_exit=False,logits_to_keep=1).logits[0,-1].float()
 stats={};calls=[0];mod=sys.modules[type(model).__module__];original=mod.eager_attention_forward
 def observe(m,q,k,v,mask,*aa,**kw):
  out,w=original(m,q,k,v,mask,*aa,**kw);r,l=divmod(calls[0],24);calls[0]+=1;ix=torch.linspace(max(0,q.shape[-2]-128),q.shape[-2]-1,min(8,q.shape[-2]),device='cuda').long()
  stats[r,l]={'q':q[0,:,ix].clone(),'a':w[0,:,ix].clone(),'o':out[0,ix].transpose(0,1).clone()};return out,w
 mod.eager_attention_forward=observe
 d=[d for d in json.loads((P/'calibration/train_manifest.json').read_text()) if d['split']=='profile'][a.worker//2];ids=d['ids'];n=len(ids);native=DynamicCache();native.layers=[DynamicLayer() for _ in range(96)];initial=forward(ids,native);savedraw={k:list(v) for k,v in raw.items()};savedstats=dict(stats)
 mod.eager_attention_forward=original;c=SlotCache(native,model,raw,stats,codec,'slots96');raw.update(savedraw);xs=c.raw_vectors();_,errors=c.encode(xs);raw.clear();stats.update(savedstats)
 positions=torch.arange(n,device='cuda');upper=c.coarse(xs,errors,positions);kind=a.worker%2;indices=[];stride=2*16*n*16
 for l in range(24):
  local=upper[l,kind].flatten();idx=torch.cat((local.topk(4).indices,torch.randint(0,local.numel(),(4,),device='cuda')));indices.append(l*stride+kind*16*n*16+idx)
 candidates=torch.cat(indices);fine=c.fine(candidates,upper,xs,errors,positions);assert bool((fine<=upper.flatten()[candidates]*(1+1e-4)+1e-20).all())
 order=fine.argsort();chosen=torch.cat((order[-4:],order[len(order)//2:len(order)//2+4],order[:4]));pred=fine[chosen];chosen=candidates[chosen]
 totals=[float(c.fine(torch.arange(16*n*16,device='cuda')+l*stride+kind*16*n*16,upper,xs,errors,positions).sum()) for l in range(24)]
 token=int(initial.argmax());raw.clear();stats.clear();teacher=forward([token],native);del native;raw.clear();stats.clear();teacherlog=teacher.log_softmax(-1);teacherp=teacherlog.exp()
 for l in range(24):c.mask[l].zero_();c.ptr[l].zero_();c.delta[l]=torch.empty((0,32),device='cuda',dtype=torch.bfloat16)
 base=forward([token],c);basekl=float((teacherp*(teacherlog-base.log_softmax(-1))).sum());raw.clear();stats.clear();rows=[]
 for l in range(24):
  c.mask[l][kind].fill_(65535);c.ptr[l][kind]=torch.arange(16*n,device='cuda').view(16,n)*16;c.delta[l]=errors[l][kind].reshape(-1,32).clone()
  logits=forward([token],c);kl=float((teacherp*(teacherlog-logits.log_softmax(-1))).sum());rows.append(dict(layer=l,kind=kind,proxy_sum=totals[l],base_kl=basekl,refined_kl=kl,actual_gain=basekl-kl))
  c.mask[l][kind].zero_();c.ptr[l][kind].zero_();c.delta[l]=torch.empty((0,32),device='cuda',dtype=torch.bfloat16);raw.clear();stats.clear()
 out=P/'results/component_profile';out.mkdir(exist_ok=True);(out/f'{a.worker}.json').write_text(json.dumps(dict(train_id=d['train_id'],kind=kind,rows=rows),indent=2));print('done',a.worker,basekl,flush=True)
if __name__=='__main__':main()
