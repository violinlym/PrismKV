# Adaptive A1 τ=0.97, MATH500 full test

Single change from the τ=0.95 variant: each physical layer selects Root tokens to cover at least 97% of historical attention mass, subject to the same recent protection and 25% Full KV payload cap. A2, rightward routing, model checkpoint, BF16 KV, 500 MATH500 prompts, greedy generation, and scoring rule are unchanged. Full KV, FTS, Fixed75, Adaptive90, and Adaptive95 reference outputs are reused after matching IDs.

The complete run uses 32 workers across GPUs 0–7. Atomic per-item records allow resumption. `score_math.py` writes the paired report after all workers finish.

```bash
CUDA_VISIBLE_DEVICES=0 python run_full.py --smoke --task math500
python run_math_all.py
```
