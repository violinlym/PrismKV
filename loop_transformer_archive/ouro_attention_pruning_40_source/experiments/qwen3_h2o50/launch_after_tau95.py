"""After the Ouro τ=.95 run, evaluate paired Qwen3 Full KV and H2O50."""
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAU95 = HERE.parent / 'adaptive_a1_tau95_gsm8k' / 'REPORT.json'
MODEL = Path('/home/manager/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e')
PYTHON = '/home/manager/A_liyanmin/Project/Loop transformer/independent-prototypes/.venv-gpu/bin/python'
LOGS = HERE / 'results' / 'logs'
LOGS.mkdir(parents=True, exist_ok=True)
WEIGHTS = [MODEL / f'model-{i:05d}-of-00002.safetensors' for i in (1, 2)]


def run_logged(command, logfile, gpu=None):
    env = os.environ.copy()
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    with (LOGS / logfile).open('ab', buffering=0) as f:
        return subprocess.run(command, cwd=HERE, env=env, stdout=f,
                              stderr=subprocess.STDOUT, check=True)


while not (TAU95.is_file() and all(path.is_file() for path in WEIGHTS)):
    print('waiting: tau95', TAU95.is_file(), 'weights',
          [path.is_file() for path in WEIGHTS], flush=True)
    time.sleep(30)

run_logged([PYTHON, 'run_qwen.py', '--smoke'], 'smoke.log', 0)
print('smoke passed; launching 16 workers on GPUs 0–3', flush=True)
processes = []
for worker in range(16):
    gpu = worker % 4
    f = (LOGS / f'worker_{worker:02d}.log').open('ab', buffering=0)
    p = subprocess.Popen([PYTHON, 'run_qwen.py', '--worker', str(worker),
                          '--workers', '16'], cwd=HERE,
                         env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu)},
                         stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    f.close()
    processes.append(p)
    print('worker', worker, 'gpu', gpu, 'pid', p.pid, flush=True)

formal = HERE / 'results' / 'formal'
while True:
    counts = {method: len(list(formal.glob(f'*_{method}.json')))
              for method in ('full', 'h2o50')}
    print('progress', counts, flush=True)
    if all(value == 1819 for value in counts.values()):
        run_logged([PYTHON, 'score_qwen.py'], 'score.log')
        print('scoring complete', flush=True)
        break
    failed = [(i, p.returncode) for i, p in enumerate(processes)
              if p.poll() is not None and p.returncode != 0]
    if failed:
        raise RuntimeError(f'Workers failed: {failed}')
    time.sleep(120)
