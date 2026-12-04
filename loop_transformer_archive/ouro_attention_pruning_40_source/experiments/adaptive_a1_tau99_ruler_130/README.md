# RULER adaptive A1 with τ=0.99

This run uses the same frozen official RULER sample as the previous τ=0.95 pilot: 13 tasks × 10 items at 16K and again at 32K. Full KV, FTS, and earlier Anchor Route results are matched references. Both new methods use 20% recent protection, the original A2 route-gain allocator, independent K/V version choices, and rightward routing. Only A1's attention-mass threshold changes to 0.99.

- `adaptive99_50`: KV payload ≤ 50% of Full KV.
- `adaptive99_75`: KV payload ≤ 25% of Full KV.

The initial 99% attention-mass constraint is checked for every layer. A dropped token cannot be restored during decoding; the runner records any later coverage violations rather than silently claiming continued 99% coverage. Both payload limits are checked at prefill and final decode. Metadata is measured separately.

The queued launcher waits for the current GSM8K/MATH500/MBPP+ run to finish and verifies its complete report. It then smoke-tests both RULER lengths and budgets, launches one GPU worker per card, and scores all 520 outputs with the official RULER metrics. Output JSON files are saved atomically and reused on restart. To rerun manually after the current benchmark:

```bash
python launch_all.py
```
