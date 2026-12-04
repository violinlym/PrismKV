"""Queue Qwen3.5 on GPUs 0-3 after tau95 GSM8K and model setup finish."""
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAU95 = HERE.parent / 'adaptive_a1_tau95_gsm8k'
WEIGHT = Path('/home/manager/.cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc/model.safetensors-00001-of-00001.safetensors')
PYTHON = HERE / '.venv/bin/python'
LOGS = HERE / 'results/logs'
LOGS.mkdir(parents=True, exist_ok=True)

while not (WEIGHT.is_file() and (TAU95 / 'REPORT.json').is_file()):
    print('waiting weight', WEIGHT.is_file(), 'tau95 score', (TAU95 / 'REPORT.json').is_file(), flush=True)
    time.sleep(60)
time.sleep(30)
with (LOGS / 'smoke.log').open('wb') as f:
    subprocess.run([str(PYTHON), 'run_qwen35.py', '--smoke'], cwd=HERE,
                   env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0'},
                   stdout=f, stderr=subprocess.STDOUT, check=True)
print('smoke passed; launching 16 workers on GPUs 0-3', flush=True)
for worker in range(16):
    gpu = str(worker % 4)
    f = (LOGS / f'worker_{worker:02d}.log').open('ab', buffering=0)
    proc = subprocess.Popen([str(PYTHON), 'run_qwen35.py', '--worker', str(worker),
                             '--workers', '16'], cwd=HERE,
                            env={**os.environ, 'CUDA_VISIBLE_DEVICES': gpu},
                            stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True)
    print('worker', worker, 'gpu', gpu, 'pid', proc.pid, flush=True)
    f.close()
formal = HERE / 'results/formal'
while True:
    counts = [len(list(formal.glob(f'*_{m}.json'))) for m in ('full', 'h2o50')]
    print('progress', counts, flush=True)
    if counts == [1819, 1819]:
        with (LOGS / 'score.log').open('wb') as f:
            subprocess.run([str(PYTHON), 'score_qwen35.py'], cwd=HERE,
                           stdout=f, stderr=subprocess.STDOUT, check=True)
        print('scoring complete', flush=True)
        break
    time.sleep(120)
