"""Resumable parallel HTTP Range download of the pinned official weight blob."""
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from huggingface_hub import hf_hub_url

REV = '15852e8c16360a2fea060d615a32b45270f8a8fc'
SHA = 'aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1'
SIZE = 4548221488
REPO = 'Qwen/Qwen3.5-2B'
WEIGHT = 'model.safetensors-00001-of-00001.safetensors'
CHUNK = 8 << 20
ROOT = Path('/home/manager/.cache/huggingface/hub/models--Qwen--Qwen3.5-2B')
BLOB = ROOT / 'blobs' / SHA
DEST = ROOT / 'snapshots' / REV / WEIGHT
PART = ROOT / 'blobs' / f'{SHA}.parallel'
MARK = ROOT / 'blobs' / f'{SHA}.segments'
MARK.parent.mkdir(parents=True, exist_ok=True)
MARK.mkdir(exist_ok=True)
if DEST.is_file(): raise SystemExit('Weight already complete')
url = hf_hub_url(REPO, WEIGHT, revision=REV)


def signed_url():
    r = requests.get(url, allow_redirects=False, timeout=30)
    r.raise_for_status()
    if r.status_code != 302: raise ValueError(f'Expected signed redirect: {r.status_code}')
    return r.headers['Location']


fd = os.open(PART, os.O_CREAT | os.O_RDWR, 0o644)
os.ftruncate(fd, SIZE)
segments = list(range((SIZE + CHUNK - 1) // CHUNK))


def fetch(index, signed):
    marker = MARK / str(index)
    if marker.exists(): return False
    begin = index * CHUNK
    end = min(SIZE - 1, begin + CHUNK - 1)
    for attempt in range(5):
        try:
            with requests.get(signed, headers={'Range': f'bytes={begin}-{end}'},
                              timeout=(30, 180), stream=True) as r:
                if r.status_code != 206 or r.headers.get('Content-Range') != f'bytes {begin}-{end}/{SIZE}':
                    raise ValueError(f'Range response {r.status_code} {r.headers.get("Content-Range")}')
                pos = begin
                for block in r.iter_content(1 << 20):
                    if block:
                        os.pwrite(fd, block, pos)
                        pos += len(block)
                if pos != end + 1: raise IOError(f'Short range {index}: {pos-begin}')
            marker.touch()
            return True
        except Exception as exc:
            print('retry segment', index, attempt + 1, repr(exc)[:150], flush=True)
            time.sleep(min(10, attempt + 1))
    raise RuntimeError(f'Segment {index} failed')


try:
    while True:
        missing = [i for i in segments if not (MARK / str(i)).exists()]
        if not missing: break
        signed = signed_url()
        print('remaining segments', len(missing), '/', len(segments), flush=True)
        with ThreadPoolExecutor(max_workers=32) as pool:
            futures = [pool.submit(fetch, i, signed) for i in missing[:64]]
            for done in as_completed(futures): done.result()
    os.fsync(fd)
finally:
    os.close(fd)
h = hashlib.sha256()
with PART.open('rb') as f:
    for block in iter(lambda: f.read(4 << 20), b''): h.update(block)
if h.hexdigest() != SHA: raise ValueError(f'Weight SHA256 mismatch: {h.hexdigest()}')
os.replace(PART, BLOB)
DEST.parent.mkdir(parents=True, exist_ok=True)
DEST.symlink_to(os.path.relpath(BLOB, DEST.parent))
print('verified weight ready', DEST, flush=True)
