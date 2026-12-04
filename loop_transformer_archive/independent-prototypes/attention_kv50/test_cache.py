import torch
from transformers.cache_utils import DynamicCache,DynamicLayer
from attention_cache import AttentionCache,F
# Independent value oracle tests packing, loop fallback and moving recent boundary.
torch.set_num_threads(2);torch.manual_seed(17)
for method in ['attention_kv_plain','attention_kv_window20']:
 truth=[torch.randn(2,4,16,17,128,dtype=torch.bfloat16) for _ in range(24)]
 native=DynamicCache();native.layers=[DynamicLayer() for _ in range(96)];stats={}
 for r in range(4):
  for l in range(24):
   native.update(truth[l][0,r][None],truth[l][1,r][None],r*24+l)
   stats[r,l]={'a':torch.rand(16,2,17).softmax(-1)}
 c=AttentionCache(native,None,{},stats,{},method)
 for step in range(9):
  for l in range(24):
   for r in range(4):
    got=c.history(l,r)
    for k in range(2):
     mask=(c.mask[l][k] & (1<<r))!=0 if r<3 else torch.ones(c.n,dtype=torch.bool)
     expected=torch.where(mask[None,:,None],truth[l][k,r],truth[l][k,3]);assert torch.equal(got[k],expected)
  assert c.nbytes()+c.metadata_bytes()<=F*c.n//2
  if step==8:break
  for l in range(24):
   x=torch.randn(2,4,16,1,128,dtype=torch.bfloat16);truth[l]=torch.cat((truth[l],x),3)
   for r in range(4):
    c.current[r,l]=x[:,r];c.observed[r,l]={'a':torch.rand(16,1,c.n+1).softmax(-1)}
  c.finish()
 print(method,'PASS: native values, 8 decode transitions, budget, recent protection',c.audit['final']['kv_decision_disagreements'])
