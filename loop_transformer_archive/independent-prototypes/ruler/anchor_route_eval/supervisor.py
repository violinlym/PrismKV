"""Keep full RULER evaluation resumable on GPUs 0-3 only."""
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

P = Path(__file__).resolve().parent
RULER = P.parent
PY = str(RULER.parent / '.venv-gpu/bin/python')
GROUPS = [(band, method) for band in ('16k', '32k')
          for method in ('full', 'fts_exact', 'anchor50', 'anchor75')]
GPU = {
    ('16k', 'anchor50'): (0, 2), ('32k', 'anchor50'): (0,),
    ('16k', 'anchor75'): (1, 3), ('32k', 'anchor75'): (1, 3),
    ('16k', 'fts_exact'): (2,), ('32k', 'fts_exact'): (2,),
    ('16k', 'full'): (1, 3), ('32k', 'full'): (1, 3),
}


def count(band, method):
    return len(list((P / 'results' / band).glob(f'*_{method}.json')))


def alive(pid):
    path = Path('/proc') / str(pid) / 'cmdline'
    try:
        return b'run_ruler' in path.read_bytes()
    except FileNotFoundError:
        return False


def write(state, **kwargs):
    data = dict(state=state, updated=time.time(), gpu_limit=[0, 1, 2, 3], **kwargs)
    tmp = P / 'SUPERVISOR_STATUS.tmp'
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(P / 'SUPERVISOR_STATUS.json')


def launch(band, method, gpu, serial):
    manifest = RULER / ('full16k/manifest_full16k.json' if band == '16k'
                        else 'full32k/manifest_full32k.json')
    output = P / 'results' / band
    runner = P / ('run_ruler_fast.py' if method.startswith('anchor') else 'run_ruler.py')
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1',
               OMP_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false')
    log = P / 'logs' / f'supervisor_{serial}_gpu{gpu}_{band}_{method}.log'
    with log.open('a') as out:
        proc = subprocess.Popen([PY, str(runner), '--method', method,
                                 '--manifest', str(manifest), '--output', str(output)],
                                cwd=P, env=env, stdout=out, stderr=subprocess.STDOUT,
                                start_new_session=True)
    return dict(band=band, method=method, gpu=gpu, pid=proc.pid, log=str(log))


def main():
    original = json.loads((P / 'LAUNCH_STATUS.json').read_text())
    jobs = []
    for item in original.get('workers', []):
        if item['gpu'] < 4 and item['method'] == 'full':
            jobs.append(dict(band='16k', method='full', gpu=item['gpu'], pid=item['pid']))
    for item in original.get('fast_workers', []):
        if item['gpu'] < 4 and item.get('detached_child_pid'):
            jobs.append(dict(band='16k', method=item['method'], gpu=item['gpu'],
                             pid=item['detached_child_pid']))
        elif item['gpu'] < 4 and item['bands'] == ['32k']:
            jobs.append(dict(band='32k', method=item['method'], gpu=item['gpu'],
                             pid=item['pid']))
    for item in original.get('four_gpu_workers', []):
        jobs.append(dict(band=item['band'], method=item['method'], gpu=item['gpu'],
                         pid=item['pid']))
    serial = 0
    retries = {key: 0 for key in GROUPS}
    while True:
        counts = {key: count(*key) for key in GROUPS}
        jobs = [job for job in jobs if alive(job['pid'])]
        for key in GROUPS:
            band, method = key
            if counts[key] == 1300:
                continue
            if band == '32k' and method == 'anchor50' and not (
                counts['16k', 'anchor50'] == 1300 and counts['16k', 'fts_exact'] == 1300
                or original.get('fts16_gpu0_state') == 'paused_for_early_anchor50_32k'):
                continue
            if band == '32k' and method == 'fts_exact' and not (
                counts['16k', 'fts_exact'] == 1300 and counts['16k', 'anchor50'] == 1300):
                continue
            if band == '32k' and method == 'full' and not (
                counts['16k', 'full'] == 1300 and counts['16k', 'anchor75'] == 1300
                and counts['32k', 'anchor75'] == 1300):
                continue
            active = [job for job in jobs if (job['band'], job['method']) == key]
            if active:
                continue
            if retries[key] >= 3:
                write('error', counts={str(k): v for k, v in counts.items()},
                      jobs=jobs, reason=f'{key} exhausted three restart attempts')
                return
            for gpu in GPU[key]:
                jobs.append(launch(band, method, gpu, serial))
                serial += 1
            retries[key] += 1
        # Once one 32K method finishes, lend its GPU to the other method.
        for active_method, finished_method, free_gpu in (
            ('anchor50', 'fts_exact', 2), ('fts_exact', 'anchor50', 0)):
            active_key = ('32k', active_method)
            if counts[('32k', finished_method)] != 1300 or counts[active_key] == 1300:
                continue
            if any(job['gpu'] == free_gpu for job in jobs):
                continue
            jobs.append(launch('32k', active_method, free_gpu, serial))
            serial += 1
        write('running', counts={str(k): v for k, v in counts.items()}, jobs=jobs,
              retries={str(k): v for k, v in retries.items()})
        if all(value == 1300 for value in counts.values()):
            with (P / 'logs/score_final.log').open('w') as log:
                subprocess.run([PY, str(P / 'score_ruler.py')], cwd=P, check=True,
                               stdout=log, stderr=subprocess.STDOUT)
            write('complete', counts={str(k): v for k, v in counts.items()}, jobs=jobs,
                  score_file=str(P / 'SCORE_STATUS.json'))
            return
        time.sleep(60)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        write('error', traceback=traceback.format_exc())
        raise
