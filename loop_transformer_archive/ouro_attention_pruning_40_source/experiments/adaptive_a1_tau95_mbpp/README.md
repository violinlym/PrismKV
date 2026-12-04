# Adaptive A1 τ=0.95: MBPP+ paired evaluation

Full 378-item MBPP+ test, using the same prompts, model checkpoint, tokenizer, native BF16 KV, greedy decoding, and generation limits as `full_baselines_v2`. The prompt manifest is copied from that frozen benchmark and scored with EvalPlus 0.3.1 base **and** plus tests. Full KV and FTS 50% outputs are reused only after matching each prompt and output hash.

`fixed75` and `adaptive95` are generated together from the same Full KV prefill. Their A2 code, rightward routing, 20% recent protection, and 25% Full KV payload limit match the GSM8K/MATH500 experiments. The only policy difference is A1 root selection.

```bash
CUDA_VISIBLE_DEVICES=0 python run_mbpp.py --smoke
python run_all.py
```

`run_all.py` uses 32 generation workers across eight GPUs, then 16 CPU EvalPlus workers. Outputs are atomic and resumable. The paired result is `REPORT.json`.
