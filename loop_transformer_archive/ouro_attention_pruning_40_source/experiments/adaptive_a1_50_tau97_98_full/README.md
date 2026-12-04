# Adaptive A1 with τ=0.97/0.98 + original A2 at 50% KV payload

This experiment evaluates the original route-gain A2 with layer-specific A1 roots. A1 keeps the most recent 20% of tokens and adds tokens in descending historical attention-peak order until the retained historical mean attention mass reaches the task threshold. The threshold is 0.97 for GSM8K and MBPP+, and 0.98 for MATH500. Deleted tokens cannot later regain a root. The KV payload cap is exactly 50% of the corresponding Full KV cache throughout decoding; metadata is reported separately.

The frozen `manifest2197.json` contains the full GSM8K test set (1,319), full MATH500 (500), and full MBPP+ (378). It reuses the prompts, token IDs, generation settings, and answer rules of the earlier full-size experiments. GPU generation uses 32 workers (four on each of eight GPUs). The C++ route-gain allocator implements the same marginal-gain algorithm as the Python A2, with no change to its selection rule. Each output is saved atomically, and reruns skip matching outputs.

Run the complete experiment with the project GPU environment:

```bash
python launch_all.py
```

`launch_all.py` generates outputs, scores GSM8K and MATH500 using the frozen numeric and mathematical answer comparator, scores MBPP+ with EvalPlus 0.3.1, then produces `per_sample.csv` and `REPORT.json`. The report compares paired results with Full KV, FTS, fixed A1 at 75% compression, and adaptive A1 at 75% compression. The earlier τ=0.95/0.97 run at 50% remains in `adaptive_a1_50_full` for a direct threshold ablation. Source file hashes, payload, prefill coverage, and runtime routing invariants are checked before summarization. The results directory and generated score files are excluded from Git.
