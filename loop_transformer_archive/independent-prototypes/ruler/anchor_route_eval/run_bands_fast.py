"""Run the frozen 16K and 32K manifests in sequence; safe for two workers/method."""
import argparse
import subprocess
import sys
from pathlib import Path

P = Path(__file__).resolve().parent
RULER = P.parent

parser = argparse.ArgumentParser()
parser.add_argument('--method', choices=('full', 'fts_exact', 'anchor50', 'anchor75'), required=True)
args = parser.parse_args()
for label, manifest in (
    ('16k', RULER / 'full16k/manifest_full16k.json'),
    ('32k', RULER / 'full32k/manifest_full32k.json'),
):
    subprocess.run([sys.executable, str(P / 'run_ruler_fast.py'), '--method', args.method,
                    '--manifest', str(manifest), '--output', str(P / 'results' / label),
                    '--selection-file', str(P / 'SELECTION_130.json')],
                   check=True)
