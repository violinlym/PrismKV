# MATH500 τ=0.95 score audit

The 500-item paired score is `Fixed75 = 244/500`, `Adaptive95 = 206/500`. The gap is 38 items. Paired discordance is 78 Fixed-only correct versus 40 Adaptive-only correct; the paired bootstrap 95% interval for Adaptive minus Fixed is −11.8 to −3.4 percentage points.

Checks completed:

- Every method has exactly 500 MATH500 outputs with matching manifest index, task, document ID, and prompt source. Both use the same `score_full.correct('math500', ...)` mathematical equivalence function and the same frozen prompt manifest.
- In all 78 Fixed-only correct cases, Adaptive95 extracts a *different* final answer. The mismatch is therefore not caused by one method's correct answer receiving a different equivalence verdict. Examples include gold `9` versus Adaptive answer `8`, and gold `284` versus Adaptive answer `112`.
- Adaptive95 has one source hash per file across all 500 records; its cache implementation changes only the A1 threshold relative to Adaptive90. A2 and routing files are byte-identical. The GSM8K and MATH500 runners differ only in task selection and the coverage threshold assertion.
- No budget violations, root resurrection, or 95% historical attention-mass coverage violations were recorded. Initial and final KV payload are both exactly 25% of Full KV. The GPU smoke check verifies the recent protection and zero attention on deleted tokens.
- Fixed and Adaptive95 have the same first generated token on all 500 items, as expected from their common Full KV prefill. Their generated sequences first diverge at median token position 27 (zero based), which shows a real decode trajectory difference.

The allocation pattern is substantially different despite similar *average* root count. On MATH500, initial root coverage is 74.5% for Fixed and 75.1% for Adaptive95, but Adaptive95 gives layers 1–4 roughly 87–90% while layers 20–22 get roughly 57–58%. At the end of generation, layers 20 and 22 have about 48% root coverage. Fixed retains about 75% in every layer. Extra version slots are consequently also redistributed globally.

Conclusion: The score gap is reproducible and is not explained by the tested scoring, provenance, budget, or mask errors. The evidence is consistent with a task-dependent allocation failure: a 95% historical attention-mass target does not guarantee sufficient token or version coverage in every layer. This is a hypothesis about the cause, not a proven causal attribution; the paired MBPP+ run tests whether the effect extends to code tasks.
