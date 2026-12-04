# Qwen3-1.7B H2O sensitivity

Paired Full KV and bound H2O at 50% KV payload on the frozen GSM8K test (1,319) and MATH500 (500) manifest. Qwen3 weights are pinned to revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. The scoring rule is the same as the Ouro and Qwen2.5 evaluations.

The launcher waits for the Ouro adaptive A1 τ=0.95 GSM8K report before using GPUs 0–3. It runs one smoke item, then 16 resumable workers and writes paired per-sample and summary CSVs.

```
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY python parallel_download.py 1
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY python parallel_download.py 2
python launch_after_tau95.py
```
