# Adaptive A1 τ=0.95, full GSM8K and MATH500 tests

Independent variant of `../adaptive_a1_tau90_full/`. The A1 coverage threshold alone changes from 0.90 to 0.95. `base_cache.py`, `sparse_cache.py`, and `route_gain.py` are byte-identical to the τ=0.90 experiment. A2, rightward routing, 20% recent protection, and the 25% Full KV payload cap are unchanged.

The frozen prompt manifest contains 1,319 GSM8K and 500 MATH500 test items; its symlink points to the previous experiment's complete manifest. Native BF16 Ouro-1.4B, four loops, greedy decoding, original tokenizer and generation limits are retained. Results are atomic and resumable.

```bash
CUDA_VISIBLE_DEVICES=0 python run_full.py --smoke
for w in $(seq 0 15); do gpu=$((w % 4)); CUDA_VISIBLE_DEVICES=$gpu python run_full.py --worker $w --workers 16 --task gsm8k & done; wait
python score_gsm.py
```

`score_gsm.py` applies the same final-answer numeric scorer to Full KV, FTS, Fixed75, Adaptive90 and Adaptive95 on the identical 1,319 items, then reports paired differences and capacity audits.

The MATH500 run uses the same implementation, with 32 workers (four on each of eight GPUs):

```bash
CUDA_VISIBLE_DEVICES=0 python run_full.py --smoke --task math500
python run_math_all.py
```

`run_math_all.py` scores all 500 items with `score_math.py` after every worker finishes; the output is `MATH500_REPORT.json`. It reuses the exact Full KV, FTS, Fixed75, and Adaptive90 reference outputs and mathematical answer equivalence rule.
