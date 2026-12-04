#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
for q in 1 2 3 4 5; do
 for band in 16k 32k; do
  (
    curl -fLsS --retry 4 --max-time 180 "https://huggingface.co/datasets/RMT-team/babilong/resolve/main/data/qa${q}/${band}.json" -o "upstream/qa${q}_${band}.json"
  ) &
 done
done
wait
