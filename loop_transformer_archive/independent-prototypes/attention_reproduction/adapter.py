import torch
from streaming_cache import StreamingCache,threshold_keep
from version_cache import load_codec,FTSAdapter
class AttentionAdapter(StreamingCache):
 def __init__(self,native,model,raw,stats,codec,method):
  self.raw=raw;self.stats=stats;source=dict(prompt_tokens=native.get_seq_length(),kv=[],scores=[])
  for l in range(24):
   source['kv'].append(torch.stack([torch.stack([getattr(native.layers[r*24+l],name)[0] for r in range(4)]) for name in ['keys','values']]))
   source['scores'].append(torch.stack([stats[r,l]['mass'] for r in range(4)]))
  super().__init__(source,dict(layers=24,loops=4,kv_heads=16,query_heads=16),'attention',.5);raw.clear();stats.clear();self.audit={'policy':'upstream cumulative attention, global online reallocation, last-loop root, deterministic ties'}
 def nbytes(self):return sum(s.values.numel()*s.values.element_size() for s in self.states)
 def metadata_bytes(self):return sum(sum(s.auxiliary().values()) for s in self.states)
 def finish(self):super().finish();self.raw.clear();self.stats.clear()
class StrictAttentionAdapter(AttentionAdapter):
 def allocate(self):
  full=24*2*4*16*self.n*128*2;mandatory=24*2*16*self.n;target=(full//2-self.metadata_bytes())//256;scores=torch.stack([s.optional_scores() for s in self.states]);optional=threshold_keep(scores,target-mandatory)
  for s,choice in zip(self.states,optional):s.compact(torch.cat((choice,torch.ones_like(choice[...,:1])),dim=-1))
  assert self.nbytes()+self.metadata_bytes()<=full//2
