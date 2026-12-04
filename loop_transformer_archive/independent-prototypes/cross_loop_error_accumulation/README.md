# Cross-loop hidden state error under an exact 50% history payload budget

Ouro-1.4B and the frozen GSM8K manifest, 32 prompts sampled with seed 20261124.
Full KV determines greedy tokens for at most 32 decode steps, with the same EOS and stop conditions as the frozen protocol. Only even-length history positions are evaluated so complete eviction and FTS can have exactly the same byte count. Odd positions continue ordinary Full KV generation. Position IDs remain the original positions even when the eviction cache is compacted. The current token is appended to each attention read in each loop and excluded from historical payload accounting.

Quest scores contiguous pages of 16 historical keys using post-RoPE Full KV queries. Scores are min–max normalized across pages per query head, then averaged across the heads, 24 physical layers, and four loops. The first four sink tokens and newest 20% (rounded up) are protected and charged to the budget. Remaining slots are filled in page score order. The final page can be trimmed to the exact budget using ascending position order; protected positions can already occupy part of a page.

FTS uses the existing native two-version implementation, routes the first loop to KV1 and later loops to KV4, and discards branch state after each forward. The last physical layer's output is captured by a hook before the loop normalization. The model runs in BF16; hidden state errors and Quest scores use FP32. Each prompt is averaged across measured tokens, then prompts are weighted equally. Confidence intervals resample paired prompts.

Run one smoke test with `CUDA_VISIBLE_DEVICES=0 ../.venv-gpu/bin/python run.py --smoke`, then run `bash launch.sh`. Raw paired results are in `results/formal`, and aggregate results in `aggregate.csv` and `REPORT.json`. The plot uses Calibri when installed, with Carlito as a compatible fallback.

## Follow-up prediction error probes

Experiment A: `bash launch_kl.sh` replays the same selected tokens and branches from the same Full KV history. The runner checks retained indices and hidden errors against the original experiment, saves the FP32 final logits in `results/kl/*.pt` (dimensions: measured positions × [Full KV, Quest eviction, FTS] × vocabulary), and records KL(Full KV || compressed) in nats. Top-1 agreement is measured against Full KV, without using gold answers.

Experiment B: `bash launch_continuous.sh` keeps each branch's actual history across decode. It teacher-forces the same Full KV token sequence. Quest uses the same offline per-step Full KV query and page score oracle, but can retain only previously surviving positions plus the newly appended position. Both branches commit their own newly generated KV states. No historical KV is restored following their initial packing. The compressed histories used in attention contain floor(history length / 2) tokens for Quest and two versions for FTS. Odd lengths are processed to propagate the continuous state, with Quest rounded down by half a token's worth of Full KV; only even lengths enter paired metrics so both methods are exactly matched. This test isolates cache-state propagation on fixed tokens; it does not evaluate free-running task accuracy.

The paired prompt bootstrap summaries are in `KL_REPORT.json` and `CONTINUOUS_REPORT.json`. Neither test changes the original hidden state error files.

Revised Experiment B includes every actual decode step in the mean. The execution and odd-length rounding above are unchanged. Run `bash launch_continuous.sh` for `results/continuous_all_steps` and `CONTINUOUS_ALL_STEPS_REPORT.json`. The original even-only records remain in `results/continuous`.
