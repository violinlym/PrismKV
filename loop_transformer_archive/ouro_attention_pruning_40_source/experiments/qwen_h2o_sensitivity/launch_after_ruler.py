"""Wait for RULER and Qwen weights, then smoke-test and start GPUs 0-3."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RULER = Path('/home/manager/A_liyanmin/Project/Loop transformer/independent-prototypes/ruler/anchor_route_eval')
MODEL = Path('/home/manager/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323/model.safetensors')
PYTHON = '/home/manager/A_liyanmin/Project/Loop transformer/independent-prototypes/.venv-gpu/bin/python'
LOGS = HERE / 'results' / 'logs'
LOGS.mkdir(parents=True, exist_ok=True)


def ruler_complete():
    selection = json.loads((RULER / 'SELECTION_130.json').read_text())['bands']
    return all((RULER / 'results' / band / f'{i:04d}_{method}.json').exists()
               for band in ('16k', '32k')
               for i in selection[band]['indices']
               for method in ('full', 'fts_exact', 'anchor50', 'anchor75'))


while not (ruler_complete() and MODEL.is_file()):
    print('waiting: RULER', ruler_complete(), 'model', MODEL.is_file(), flush=True)
    time.sleep(30)
time.sleep(20)
with (LOGS / 'smoke.log').open('wb') as f:
    subprocess.run([PYTHON, 'run_qwen.py', '--smoke'], cwd=HERE,
                   env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0'},
                   stdout=f, stderr=subprocess.STDOUT, check=True)
print('smoke passed; launching 16 workers on GPUs 0-3', flush=True)
for worker in range(16):
    gpu = str(worker % 4)
    f = (LOGS / f'worker_{worker:02d}.log').open('ab', buffering=0)
    p = subprocess.Popen([PYTHON, 'run_qwen.py', '--worker', str(worker), '--workers', '16'],
                         cwd=HERE, env={**os.environ, 'CUDA_VISIBLE_DEVICES': gpu},
                         stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    print('worker', worker, 'gpu', gpu, 'pid', p.pid, flush=True)
    f.close()
formal = HERE / 'results' / 'formal'
while True:
    counts = [len(list(formal.glob(f'*_{m}.json'))) for m in ('full', 'h2o40', 'h2o50')]
    print('progress', counts, flush=True)
    if counts == [1819, 1819, 1819]:
        with (LOGS / 'score.log').open('wb') as f:
            subprocess.run([PYTHON, 'score_qwen.py'], cwd=HERE,
                           stdout=f, stderr=subprocess.STDOUT, check=True)
        print('scoring complete', flush=True)
        break
    time.sleep(120)
