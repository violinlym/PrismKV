import json
from pathlib import Path
import torch
from flashloop import FlashLoopEngine, FlashLoopConfig
root = Path(__file__).resolve().parent
manifest = root.parents[1] / 'ouro_attention_pruning_40_source/experiments/anchor_route50_payload_full/manifest2197.json'
docs = json.loads(manifest.read_text())
for task in ('gsm8k','math500'):
 lengths = [len(row['context_ids']) for row in docs if row['task'] == task]
 print(task, len(lengths), min(lengths), max(lengths), sum(n < 128 for n in lengths), flush=True)
engine = FlashLoopEngine.from_pretrained(str(root.parent/'model'), config=FlashLoopConfig(kv_reader_backend='triton_row'))
for task in ('gsm8k','math500'):
 doc = min((row for row in docs if row['task']==task),key=lambda row:len(row['context_ids']))
 ids = torch.tensor([doc['context_ids']],device='cuda')
 result = engine.prefill(ids)
 for step in range(3):
  cache = engine.state.cache
  full = 24*4*2*16*128*2*(ids.shape[1]+step)
  layer = cache.layers[0]
  print(task, step, ids.shape[1], cache.storage_bytes, full, cache.storage_bytes/full,
        'tail_tokens',layer.tail_tokens,flush=True)
  result = engine.decode(result.logits.argmax(-1,keepdim=True))
 engine.reset()
