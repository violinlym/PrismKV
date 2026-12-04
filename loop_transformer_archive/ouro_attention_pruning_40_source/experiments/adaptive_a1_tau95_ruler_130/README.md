# Adaptive A1 τ=0.95 on RULER 16K and 32K

This evaluation reuses the frozen official RULER selection in `independent-prototypes/ruler/anchor_route_eval/SELECTION_130.json`: 13 tasks × first 10 generated items per task at each of 16K and 32K. Full KV, FTS, Anchor Route 50%, and Anchor Route 75% results from that run are the matched references.

Two new methods share the same Full KV prefill and A1 attention-mass threshold (`τ=0.95`), 20% recent protection, original A2 six directed replacement costs, and rightward routing:

- `adaptive95_50`: KV payload ≤ 50% of Full KV.
- `adaptive95_75`: KV payload ≤ 25% of Full KV.

Metadata is reported separately, following the agreed KV payload budget. The RULER runner uses the same native BF16 Ouro checkpoint, 128-query chunked prefill, greedy generation, stop rules, and official task metric. The C++ allocator is an exact local port of the original Python A2 heap allocator; `route_gain.cpp` and the wrapper are included. Build it and run:

```bash
g++ -O3 -std=c++17 -shared -fPIC route_gain.cpp -o libroute_gain.so
CUDA_VISIBLE_DEVICES=0 python run_ruler.py --band 16k --smoke
CUDA_VISIBLE_DEVICES=0 python run_ruler.py --band 32k --smoke
python launch_all.py
```

Each item is saved atomically and skipped on resumption. `score_ruler.py` writes `SCORE.json` after all 520 outputs are present.
