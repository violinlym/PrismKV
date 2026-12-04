"""Complete and score the fixed 13-task x 10-item RULER pilot on four GPUs."""
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

P = Path(__file__).resolve().parent
PY = str(P.parents[1] / '.venv-gpu/bin/python')
SELECTION = json.loads((P / 'SELECTION_130.json').read_text())
METHODS = ('full', 'fts_exact', 'anchor50', 'anchor75')
BANDS = ('16k', '32k')


def count(band, method):
    return sum((P / 'results' / band / f'{i:04d}_{method}.json').exists()
               for i in SELECTION['bands'][band]['indices'])


def alive(pid):
    try:
        data = (Path('/proc') / str(pid) / 'cmdline').read_bytes()
        return b'run_ruler' in data or b'run_bands' in data
    except FileNotFoundError:
        return False


def write(state, **extra):
    path = P / 'PILOT130_SUPERVISOR_STATUS.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps({'state': state, 'updated': time.time(),
                               'gpu_limit': [0, 1, 2, 3], **extra}, indent=2))
    tmp.replace(path)


def launch(band, method, gpu, serial):
    manifest = P.parent / ('full16k/manifest_full16k.json' if band == '16k'
                           else 'full32k/manifest_full32k.json')
    runner = P / ('run_ruler_fast.py' if method.startswith('anchor') else 'run_ruler.py')
    log = P / 'logs' / f'pilot130_assist_{serial}_gpu{gpu}_{method}_{band}.log'
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1',
               OMP_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false')
    with log.open('a') as out:
        proc = subprocess.Popen([PY, str(runner), '--method', method,
                                 '--manifest', str(manifest),
                                 '--output', str(P / 'results' / band),
                                 '--selection-file', str(P / 'SELECTION_130.json')],
                                cwd=P, env=env, stdout=out, stderr=subprocess.STDOUT,
                                start_new_session=True)
    return {'gpu': gpu, 'band': band, 'method': method,
            'pid': proc.pid, 'log': str(log)}


def main():
    jobs = json.loads((P / 'PILOT130_STATUS.json').read_text())['jobs']
    serial = 0
    retries = {}
    while True:
        counts = {(band, method): count(band, method)
                  for band in BANDS for method in METHODS}
        jobs = [job for job in jobs if alive(job['pid'])]
        for gpu, baseline, target in ((0, 'full', 'anchor50'),
                                       (1, 'fts_exact', 'anchor75')):
            if not all(counts[band, baseline] == 130 for band in BANDS):
                if not any(job['gpu'] == gpu for job in jobs):
                    key = ('baseline', baseline)
                    retries[key] = retries.get(key, 0) + 1
                    if retries[key] > 2:
                        raise RuntimeError(f'{baseline} failed after two retries')
                    env = os.environ.copy()
                    env.update(CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1',
                               OMP_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false')
                    log = P / 'logs' / f'pilot130_retry_gpu{gpu}_{baseline}.log'
                    with log.open('a') as out:
                        proc = subprocess.Popen([PY, str(P / 'run_bands.py'),
                                                 '--method', baseline], cwd=P, env=env,
                                                stdout=out, stderr=subprocess.STDOUT,
                                                start_new_session=True)
                    jobs.append({'gpu': gpu, 'band': 'both', 'method': baseline,
                                 'pid': proc.pid, 'log': str(log)})
                continue
            if any(job['gpu'] == gpu for job in jobs):
                continue
            for band, method in (('32k', target), ('16k', target),
                                 ('32k', 'anchor75' if target == 'anchor50' else 'anchor50'),
                                 ('16k', 'anchor75' if target == 'anchor50' else 'anchor50')):
                if counts[band, method] < 130:
                    jobs.append(launch(band, method, gpu, serial))
                    serial += 1
                    break
        for method, gpu in (('anchor50', 2), ('anchor75', 3)):
            for band in BANDS:
                if counts[band, method] == 130:
                    continue
                if any(job['gpu'] == gpu and job['band'] == band and
                       job['method'] == method for job in jobs):
                    continue
                key = (band, method)
                retries[key] = retries.get(key, 0) + 1
                if retries[key] > 2:
                    raise RuntimeError(f'{key} failed after two retries')
                jobs.append(launch(band, method, gpu, serial))
                serial += 1
        write('running', counts={str(k): v for k, v in counts.items()}, jobs=jobs)
        if all(n == 130 for n in counts.values()):
            with (P / 'logs/pilot130_score_final.log').open('w') as out:
                subprocess.run([PY, str(P / 'score_ruler_130.py')],
                               cwd=P, stdout=out, stderr=subprocess.STDOUT, check=True)
            write('complete', counts={str(k): v for k, v in counts.items()},
                  score_file=str(P / 'SCORE_130.json'))
            return
        time.sleep(60)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        write('error', traceback=traceback.format_exc())
        raise
