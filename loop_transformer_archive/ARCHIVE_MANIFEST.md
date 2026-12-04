# Loop Transformer Workspace Archive

Archived from `/home/manager/A_liyanmin/Project/Loop transformer` on 2026-12-04 before server handoff.

- **Archived files**: `5,604` files (`247.4 MB` uncompressed)
- **Included**:
  - All source code (`.py`, `.cu`, `.c`, `.cpp`, `.h`, `.sh`, `.html`, `.css`, `.js`, `.tex`) across `ouro_attention_pruning_40_source/`, `independent-prototypes/`, `upstream/`, and `dashboard/`
  - All markdown docs, handoff notes (`ANTIGRAVITY_HANDOFF.md`), configs, CSVs, figures (`.png`, `.pdf`, `.svg`), and reference papers (`paper/`)
  - Calibrated LoopKV DP plans (`loopkv_calibrated_plans/loopkv_*plan*.json`)
  - All experiment summaries, reports, probes, and benchmark tables (`paper_eval_summaries/` + prototype reports)
- **Excluded (GitHub 100 MB limit / regenerable artifacts)**:
  - Model weights (`checkpoints/`, `model/`, `*.pt`, `*.safetensors`, `*.bin`) — ~31 GB
  - Python virtual environments (`.venv*`), compiled shared objects (`*.so`, `*.o`), `__pycache__`
  - Giant dataset caches & synthetic manifests (`data_cache/`, `full16k/`, `full32k/`, `HELMET/`, `RULER-*`, `data.zip`, `helmet-data.tar.gz`) — ~15 GB
  - Raw per-sample prediction dumps (`results*/item_*.json`, `*.log`, `*_shards/`) — ~2.5 GB (all aggregated scores/summaries are preserved in `results/` and `paper_eval_summaries/`)
  - Nested third-party `.git` directories (`third_party/`, `vendor/`, `flashloop_eval/upstream/`)
