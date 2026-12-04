"""Benchmark exact Quality-Matched Lossless Frontier PrismKV tiers (6.7x, 10x, 20x, 40x)
for Ouro-1.4B & Ouro-2.6B across RULER / LongBench-v1 / LongBench-v2 on Single A100-40GB.

Imports the exact multi-layer serving engine & pure-GPU profile extractor from `bench_hw_2model_3bench.py`
for 100% identical hardware harness.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bench_hw_2model_3bench import (
    MODEL_CONFIGS,
    PackedOuroBackbone,
    PinnedSpillPool,
    PrismKVMultiLayerServingEngine,
    cleanup,
    extract_real_prismkv_profiles_gpu,
    load_real_prompts_for_dataset,
    run_engine_bench,
    summarize_sweep,
    sweep_batches_and_bmax,
)

ALL_TIERS = {
    'prismkv_75':    0.2500,   # 4.0x
    'prismkv_825':   0.1750,   # 5.7x
    'prismkv_85':    0.1500,   # 6.7x
    'prismkv_875':   0.1250,   # 8.0x
    'prismkv_90':    0.1000,   # 10.0x
    'prismkv_9375':  0.0625,   # 16.0x
    'prismkv_95':    0.0500,   # 20.0x
    'prismkv_975':   0.0250,   # 40.0x
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, required=True, choices=list(MODEL_CONFIGS.keys()))
    ap.add_argument('--dataset', type=str, required=True, choices=['ruler', 'longbench_v1', 'longbench_v2'])
    ap.add_argument('--tiers', type=str, required=True, help='Comma-separated tier names from ALL_TIERS')
    ap.add_argument('--contexts', type=str, default='4096,8192,16384,32768,65000')
    ap.add_argument('--decode-steps', type=int, default=64)
    ap.add_argument('--omp-threads', type=int, default=8)
    ap.add_argument('--out', type=str, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False

    mcfg = MODEL_CONFIGS[args.model]
    contexts = [int(x.strip()) for x in args.contexts.split(',') if x.strip()]
    tier_names = [x.strip() for x in args.tiers.split(',') if x.strip()]
    tiers = {t: ALL_TIERS[t] for t in tier_names}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f'[frontier | {args.model} | {args.dataset} | {tier_names}] Loading model ...', flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        mcfg['path'], trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    prompts = load_real_prompts_for_dataset(args.dataset, contexts)
    spill_pool = PinnedSpillPool()

    out_data = dict(
        meta=dict(
            model=args.model,
            num_layers=int(packed.num_layers),
            num_loops=int(packed.num_loops),
            dataset=args.dataset,
            tiers=tier_names,
            gpu=torch.cuda.get_device_name(0),
            decode_steps=args.decode_steps,
            contexts=contexts,
        ),
        results={},
    )

    cands_ultra = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 320, 384]

    for ctx in contexts:
        ctx_key = '65536' if ctx >= 64000 else str(ctx)
        ids_list = prompts[ctx]
        N = len(ids_list)
        ids = torch.tensor([ids_list], device='cuda', dtype=torch.long)
        print(f'\n=== [frontier | {args.model} | {args.dataset}] ctx={ctx_key} (N={N}) ===', flush=True)

        profs = extract_real_prismkv_profiles_gpu(
            packed, ids, tiers, spill_pool=spill_pool, omp_threads=args.omp_threads,
        )
        if N >= 32768:
            spill_pool.clear()
        del ids
        cleanup()

        ctx_res = {'N': N}
        for tname, br in tiers.items():
            prof = profs[tname]
            print(f'  [profile] {tname:12s} | live={prof["avg_live_pct"]:5.2f}% | K={prof["k_pct"]:4.1f}% | '
                  f'req_vecs={prof["req_vecs"]:,} | max_nl={prof["max_nl"]}', flush=True)
            rows = sweep_batches_and_bmax(
                lambda b, _N=N, _br=br, _p=prof: run_engine_bench(
                    lambda bb: PrismKVMultiLayerServingEngine(packed, bb, _N, args.decode_steps, _br, _p),
                    b, args.decode_steps, live_pct=_p['avg_live_pct'], k_pct=_p['k_pct'],
                ),
                cands_ultra,
            )
            ctx_res[tname] = summarize_sweep(rows)
            s = ctx_res[tname]
            print(f'  {tname:12s} | B_max={s["b_max"]:3d} | peak={s["peak_tok_s"]:7.1f} tok/s (B={s["best_b"]:3d}) | '
                  f'B1={s["b1_tpot_ms"]}ms | live={s["avg_live_pct"]}%', flush=True)

        out_data['results'][ctx_key] = ctx_res
        out_path.write_text(json.dumps(out_data, indent=2))
        del profs
        cleanup()

    spill_pool.clear()
    out_path.write_text(json.dumps(out_data, indent=2))
    print(f'\n[DONE] [frontier | {args.model} | {args.dataset}] saved to {out_path}', flush=True)


if __name__ == '__main__':
    main()
