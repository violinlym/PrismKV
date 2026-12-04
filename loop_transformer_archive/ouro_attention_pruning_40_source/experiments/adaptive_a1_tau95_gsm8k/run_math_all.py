"""Run the complete MATH500 τ=.95 evaluation on GPUs 0–7, then score."""
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYTHON = '/home/manager/A_liyanmin/Project/Loop transformer/independent-prototypes/.venv-gpu/bin/python'
LOGS = HERE / 'results' / 'math_logs'
LOGS.mkdir(parents=True, exist_ok=True)
workers = []
for worker in range(32):
    gpu = worker % 8
    stream = (LOGS / f'worker_{worker:02d}.log').open('ab', buffering=0)
    process = subprocess.Popen([PYTHON, 'run_full.py', '--task', 'math500',
                                '--worker', str(worker), '--workers', '32'],
                               cwd=HERE, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu)},
                               stdout=stream, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, start_new_session=True)
    stream.close()
    workers.append(process)
    print(f'worker={worker} gpu={gpu} pid={process.pid}', flush=True)

failures = [(worker, process.wait()) for worker, process in enumerate(workers)]
if any(status != 0 for _, status in failures):
    raise RuntimeError(f'Worker failures: {failures}')

with (LOGS / 'score.log').open('wb') as stream:
    subprocess.run([PYTHON, 'score_math.py'], cwd=HERE,
                   stdout=stream, stderr=subprocess.STDOUT, check=True)
print('MATH500 τ=.95 complete and scored', flush=True)
