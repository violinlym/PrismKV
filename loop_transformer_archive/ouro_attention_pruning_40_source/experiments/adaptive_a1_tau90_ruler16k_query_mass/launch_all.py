"""Run both frozen RULER bands with one worker per A100 and score them."""
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYTHON = '/home/manager/A_liyanmin/Project/Loop transformer/independent-prototypes/.venv-gpu/bin/python'
LOGS = HERE / 'results' / 'logs'
LOGS.mkdir(parents=True, exist_ok=True)

workers = []
for worker in range(8):
    gpu = worker
    stream = (LOGS / f'worker_{worker:02d}.log').open('ab', buffering=0)
    proc = subprocess.Popen([PYTHON, 'run_ruler.py', '--band', '16k',
                             '--method', 'both', '--worker', str(worker),
                             '--workers', '8'], cwd=HERE,
                            env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu),
                                 'OMP_NUM_THREADS': '2', 'TOKENIZERS_PARALLELISM': 'false'},
                            stdout=stream, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True)
    stream.close()
    workers.append(proc)
    print(f'worker={worker} gpu={gpu} pid={proc.pid}', flush=True)

statuses = [proc.wait() for proc in workers]
if any(status != 0 for status in statuses):
    raise RuntimeError(f'RULER worker exit codes: {statuses}')
with (LOGS / 'score.log').open('wb') as stream:
    subprocess.run([PYTHON, 'score_ruler.py'], cwd=HERE,
                   stdout=stream, stderr=subprocess.STDOUT, check=True)
print('RULER 16K τ=.90 strict 50% payload complete and scored', flush=True)
