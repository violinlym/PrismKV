"""Wait for the current three-task run, then smoke-test and launch RULER."""
import json
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'adaptive_a1_50_full'
PYTHON = '/home/manager/A_liyanmin/Project/Loop transformer/independent-prototypes/.venv-gpu/bin/python'
PREVIOUS_PID = 3725930


def previous_running():
    try:
        command = Path(f'/proc/{PREVIOUS_PID}/cmdline').read_bytes()
    except FileNotFoundError:
        return False
    return b'launch_all.py' in command


def previous_complete():
    report = PREVIOUS / 'REPORT.json'
    if not report.is_file():
        return False
    data = json.loads(report.read_text())
    expected = {'gsm8k': 1319, 'math500': 500, 'mbpp_plus': 378}
    return all(data['tasks'][task]['items'] == count for task, count in expected.items())


while not previous_complete():
    if not previous_running():
        raise RuntimeError('Previous benchmark stopped without a complete report; RULER was not started')
    time.sleep(30)

while previous_running():
    time.sleep(5)

environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': '0',
               'OMP_NUM_THREADS': '2', 'TOKENIZERS_PARALLELISM': 'false'}
for band in ('16k', '32k'):
    print('Smoke test', band, flush=True)
    subprocess.run([PYTHON, 'run_ruler.py', '--band', band,
                    '--method', 'both', '--smoke'], cwd=HERE,
                   env=environment, check=True)

print('Launching full RULER 16K and 32K, tau=0.99, both budgets', flush=True)
subprocess.run([PYTHON, 'launch_all.py'], cwd=HERE, check=True)
report = json.loads((HERE / 'SCORE.json').read_text())
assert all(report[band][method]['complete']
           for band in ('16k', '32k')
           for method in ('adaptive99_50', 'adaptive99_75'))
print('All 520 RULER outputs scored', flush=True)
