"""Full paired 378-item MBPP+ run on GPUs 0–7, followed by EvalPlus."""
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYTHON = '/home/manager/A_liyanmin/Project/Loop transformer/independent-prototypes/.venv-gpu/bin/python'
LOGS = HERE / 'results' / 'logs'
LOGS.mkdir(parents=True, exist_ok=True)


def launch(command, logfile, gpu=None):
    stream = (LOGS / logfile).open('ab', buffering=0)
    env = os.environ.copy()
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    process = subprocess.Popen(command, cwd=HERE, env=env,
                               stdout=stream, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, start_new_session=True)
    stream.close()
    return process


def wait_all(processes):
    status = [(i, process.wait()) for i, process in enumerate(processes)]
    if any(code for _, code in status):
        raise RuntimeError(f'Worker failures: {status}')


generation = []
for worker in range(32):
    gpu = worker % 8
    process = launch([PYTHON, 'run_mbpp.py', '--worker', str(worker),
                      '--workers', '32'], f'generate_{worker:02d}.log', gpu)
    generation.append(process)
    print('generation', worker, 'gpu', gpu, 'pid', process.pid, flush=True)
wait_all(generation)
print('Generation complete; scoring MBPP+ with EvalPlus', flush=True)

scoring = []
for worker in range(16):
    process = launch([PYTHON, 'score_code.py', '--worker', str(worker),
                      '--workers', '16'], f'score_{worker:02d}.log')
    scoring.append(process)
    print('scoring', worker, 'pid', process.pid, flush=True)
wait_all(scoring)

with (LOGS / 'summary.log').open('wb') as stream:
    subprocess.run([PYTHON, 'score_code.py', '--summarize'], cwd=HERE,
                   stdout=stream, stderr=subprocess.STDOUT, check=True)
print('MBPP+ paired report complete', flush=True)
