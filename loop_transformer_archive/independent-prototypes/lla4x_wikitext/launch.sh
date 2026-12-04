#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
runner=../.venv-gpu/bin/python
"$runner" prepare.py
"$runner" -m torch.distributed.run --standalone --nproc-per-node=8 train.py >train.log 2>&1
"$runner" -m torch.distributed.run --standalone --nproc-per-node=8 evaluate.py >eval.log 2>&1
bash summarize.sh
