"""Keep eight GPUs busy with independently leased evaluation rows."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
METHODS = ('full', 'fts_exact', 'anchor50')

def run(manifest):
    name = manifest.stem
    logs = ROOT / 'logs'
    logs.mkdir(exist_ok=True)
    for method in METHODS:
        processes = []
        for gpu in range(8):
            command = [sys.executable, str(ROOT / 'run_eval.py'), '--method', method,
                       '--manifest', str(manifest), '--output', str(ROOT / 'results' / name)]
            with (logs / f'{name}_{method}_{gpu}.log').open('ab') as log:
                processes.append(subprocess.Popen(command, stdout=log, stderr=log,
                    env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu)}))
        statuses = [process.wait() for process in processes]
        if any(statuses):
            raise RuntimeError(f'{name} {method}: {statuses}')
if __name__ == '__main__':
    for manifest in sys.argv[1:]:
        run(Path(manifest).resolve())
