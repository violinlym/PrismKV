"""Run 2,197 adaptive A1 examples on eight GPUs, then score all tasks."""
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYTHON = '/home/manager/A_liyanmin/Project/Loop transformer/independent-prototypes/.venv-gpu/bin/python'
LOGS = HERE / 'results' / 'logs'
LOGS.mkdir(parents=True, exist_ok=True)


def launch(command, name, gpu=None):
    stream = (LOGS / name).open('ab', buffering=0)
    env = os.environ.copy()
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    process = subprocess.Popen(command, cwd=HERE, env=env,
                               stdout=stream, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, start_new_session=True)
    stream.close()
    return process


def wait_all(processes):
    statuses = [(i, process.wait()) for i, process in enumerate(processes)]
    if any(code for _, code in statuses):
        raise RuntimeError(f'Worker failures: {statuses}')


generation = []
for worker in range(32):
    gpu = worker % 8
    process = launch([PYTHON, 'run_full.py', '--worker', str(worker),
                      '--workers', '32'], f'generate_{worker:02d}.log', gpu)
    generation.append(process)
    print('generation', worker, 'gpu', gpu, 'pid', process.pid, flush=True)
wait_all(generation)
print('All generation complete; scoring', flush=True)

score = launch([PYTHON, 'score_sweep.py'], 'score.log')
wait_all([score])
