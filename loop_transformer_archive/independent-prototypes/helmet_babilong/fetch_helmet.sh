#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
curl --noproxy "*" --fail --location --retry 5 --continue-at - 'https://huggingface.co/datasets/princeton-nlp/HELMET/resolve/main/data.tar.gz' -o upstream/helmet-data.tar.gz
tar -xzf upstream/helmet-data.tar.gz -C upstream --wildcards '*/json_kv/test_k220_dep6.jsonl' '*/json_kv/test_k440_dep6.jsonl'
