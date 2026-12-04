"""Score the GSM8K variant after all 1319 atomic records appear."""
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYTHON = '/home/manager/A_liyanmin/Project/Loop transformer/independent-prototypes/.venv-gpu/bin/python'
while True:
    n = len(list((HERE / 'results' / 'formal').glob('*_adaptive95.json')))
    print('adaptive95 GSM8K', n, '/1319', flush=True)
    if n == 1319:
        with (HERE / 'results' / 'score.log').open('wb') as f:
            subprocess.run([PYTHON, 'score_gsm.py'], cwd=HERE, stdout=f,
                           stderr=subprocess.STDOUT, check=True)
        print('scoring complete', flush=True)
        break
    time.sleep(120)
