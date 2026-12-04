# Standard vs looped Transformer: H2O sensitivity

Qwen/Qwen2.5-1.5B base, pinned revision `8faed761d45a263340a0528343f099c05c9a4323`, is evaluated with native BF16 KV on the same frozen GSM8K 1319 and MATH500 500 prompt texts and generation limits as Ouro. Qwen uses its own tokenizer. The copied Ouro H2O cache performs the same attention-score top selection and growing 40% or 50% KV-payload compression; Qwen's six query heads per KV head share one token decision. Full KV is run as Qwen's matched reference.

The primary comparison is **the accuracy drop relative to each model's own Full KV** at the same H2O pruning ratio. Absolute Qwen and Ouro accuracy are not the sensitivity measure. The final-answer scorer is shared with `../adaptive_a1_tau90_full/score_full.py`. Raw outputs are atomic and resumable.

The launch waits for RULER 16K/32K's frozen 130-item selection to finish before using GPUs 0–3. A GPU smoke test runs before the full workers.
On this machine, `retry_download.py` resumes the pinned Hugging Face checkpoint after network disconnects; `launch_after_ruler.py` waits for the complete weight file, runs smoke, launches 16 independent workers on GPUs 0–3, and scores only after all 1,819 items complete for each method.

```bash
python -m py_compile run_qwen.py h2o_cache.py score_qwen.py
CUDA_VISIBLE_DEVICES=0 python run_qwen.py --smoke
for w in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$w python run_qwen.py --worker $w --workers 4 & done; wait
python score_qwen.py
```
