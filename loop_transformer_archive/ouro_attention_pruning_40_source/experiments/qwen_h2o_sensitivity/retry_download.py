"""Resume the pinned Qwen snapshot after transient network disconnects."""
import os
import time
from pathlib import Path

os.environ['HF_HUB_DISABLE_XET'] = '1'
from huggingface_hub import snapshot_download

target = Path('/home/manager/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323/model.safetensors')
for attempt in range(1, 101):
    if target.is_file():
        print('model ready', target, flush=True)
        break
    try:
        path = snapshot_download('Qwen/Qwen2.5-1.5B', revision='8faed761d45a263340a0528343f099c05c9a4323')
        print('snapshot ready', path, flush=True)
    except Exception as exc:
        print('retry', attempt, type(exc).__name__, str(exc)[:300], flush=True)
        time.sleep(min(60, 5 + attempt))
else:
    raise RuntimeError('Qwen checkpoint download failed after 100 attempts')
