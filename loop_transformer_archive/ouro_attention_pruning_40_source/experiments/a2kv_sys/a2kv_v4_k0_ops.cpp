// Unified First-Principles Zero-Branch Joint Token+Loop+KV Asymmetric C++ OpenMP Kernels (Head-A2KV v4-Joint)
//
// ONE SINGLE Global Convex-Hull Marginal-Gain Optimization over:
//   (m_K, m_V) in {(0, 0)} U ({valid masks with a_K} x {valid masks with a_V})
// Simultaneously deciding:
//   1. Token Eviction vs Retention (s = 0 vs s >= 2) — ZERO `adaptive_tau`, ZERO `if N >= 1024`, ZERO `live_cap`!
//   2. Cross-Loop Multi-Slot Retention (s in {2..8}) — unrestricted independent anchors a_K, a_V in {0..R-1}!
//   3. Asymmetric K vs V Geometry & Budget Allocation (B_K != B_V):
//        - Key   (nonlinear Softmax+RoPE): strictly On-Manifold Medoid (k_centroid=0; k_centroid=1 for ablation only)
//        - Value (linear aggregation):     exact Huygens-Steiner Voronoi Weighted Centroid (v_centroid=1)
//
// Zero interference with liba2kv_centroid_ops.so or liba2kv_v4_ops.so!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <vector>

namespace {

static constexpr int8_t PAIR_IDX[4][4] = {
    {-1,  0,  1,  2},
    { 0, -1,  3,  4},
    { 1,  3, -1,  5},
    { 2,  4,  5, -1},
};

struct HullSegJ {
    float slope;
    uint8_t s_lo;
    uint8_t s_hi;
    uint8_t mk_hi;
    uint8_t mv_hi;
};

struct GroupHullJ {
    uint8_t base_s;
    uint8_t base_mk;
    uint8_t base_mv;
    uint8_t n_segs;
    HullSegJ segs[8];
};

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline float medoid_err(uint8_t m, const float* dt, const float* wt) {
    float err = 0.0f;
    for (int r = 0; r < 4; ++r) {
        if (m & (1u << r)) continue;
        float best = 1e38f;
        for (int j = 0; j < 4; ++j) {
            if (m & (1u << j)) {
                float dij = dt[PAIR_IDX[r][j]];
                if (dij < best) best = dij;
            }
        }
        err += wt[r] * best;
    }
    return err;
}

static inline float centroid_err(uint8_t m, const float* dt, const float* wt) {
    int owner[4];
    for (int r = 0; r < 4; ++r) {
        if (m & (1u << r)) {
            owner[r] = r;
        } else {
            int bj = -1;
            float best = 1e38f;
            for (int j = 0; j < 4; ++j) {
                if (m & (1u << j)) {
                    float dij = dt[PAIR_IDX[r][j]];
                    if (dij < best) { best = dij; bj = j; }
                }
            }
            owner[r] = bj;
        }
    }
    float err = 0.0f;
    for (int j = 0; j < 4; ++j) {
        if (!(m & (1u << j))) continue;
        int mem[4], nm = 0;
        float Wc = 0.0f;
        for (int r = 0; r < 4; ++r) {
            if (owner[r] == j) {
                mem[nm++] = r;
                Wc += wt[r];
            }
        }
        if (nm <= 1 || Wc <= 1e-18f) continue;
        float pair_sum = 0.0f;
        for (int a = 0; a < nm; ++a) {
            for (int b = a + 1; b < nm; ++b) {
                pair_sum += wt[mem[a]] * wt[mem[b]] * dt[PAIR_IDX[mem[a]][mem[b]]];
            }
        }
        err += pair_sum / Wc;
    }
    return err;
}

} // namespace

extern "C" {

// 1. Unrestricted Independent Per-Head Coherent Anchor Selection: a_K, a_V in {0, 1, 2, 3}!
void select_anchors_v4j_omp(
    const float* d6,            // [L, H, 2, N, 6]
    const float* wK_lhn4,       // [L, H, N, 4]
    const float* wV_lhn4,       // [L, H, N, 4]
    int L,
    int H,
    int64_t N,
    int restrict_23,
    uint8_t* out_anc,           // [L, H, 2]
    int num_threads
) {
    omp_set_num_threads(num_threads);
    #pragma omp parallel for schedule(static)
    for (int lhk = 0; lhk < L * H * 2; ++lhk) {
        const int l = lhk / (H * 2);
        const int rem = lhk % (H * 2);
        const int h = rem / 2;
        const int kind = rem % 2;

        int cands[4], nc = 0;
        if (restrict_23) {
            cands[0] = 2; cands[1] = 3; nc = 2;
        } else {
            cands[0] = 0; cands[1] = 1; cands[2] = 2; cands[3] = 3; nc = 4;
        }

        const float* d_base = d6 + static_cast<int64_t>(lhk) * N * 6;
        const float* w_base = (kind == 0 ? wK_lhn4 : wV_lhn4) + static_cast<int64_t>(l * H + h) * N * 4;

        double best_e = 1e300;
        uint8_t best_a = static_cast<uint8_t>(cands[nc - 1]);
        for (int ci = 0; ci < nc; ++ci) {
            const int a = cands[ci];
            double err = 0.0;
            for (int64_t t = 0; t < N; ++t) {
                const float* dt = d_base + t * 6;
                const float* wt = w_base + t * 4;
                for (int r = 0; r < 4; ++r) {
                    if (r == a) continue;
                    err += static_cast<double>(wt[r]) * static_cast<double>(dt[PAIR_IDX[r][a]]);
                }
            }
            if (err < best_e) {
                best_e = err;
                best_a = static_cast<uint8_t>(a);
            }
        }
        out_anc[lhk] = best_a;
    }
}

// 2. Unified Joint Token+Loop+KV Asymmetric Exact Global Convex-Hull Allocator!
//    For every eligible token (l, h, t):
//      - Computes optimal On-Manifold (or Centroid) Key error E_K[kK] for kK in {1..4}
//      - Computes optimal Voronoi Centroid (or On-Manifold) Value error E_V[kV] for kV in {1..4}
//      - Combines into joint live frontier E_live[s] = min_{kK+kV=s} (E_K[kK] + E_V[kV]) for s in {2..8}
//      - If prot_lh[l, h, t] == 0 (not sink/recent) AND allow_evict != 0:
//          Adds s = 0 (evicted: mK=0, mV=0) with exact physical eviction energy:
//            E[0] = E_live[s_min] + evict_cost_lh[l, h, t]
//          (or if evict_mode == 1: E[0] = max(E_live[s_min] + 1e-7f, evict_cost_lh[l, h, t]))
//      - Solves exact global Lagrange dual across ALL L*H*N tokens simultaneously!
int solve_v4_joint_k0_omp(
    const float* d6,            // [L, H, 2, N, 6]
    const float* scale_lhk,     // [L, H, 2]
    const float* wK_lhn4,       // [L, H, N, 4]
    const float* wV_lhn4,       // [L, H, N, 4]
    const float* evict_cost_lh, // [L, H, N] physical eviction energy delta (c_ev * sum_r w_ev[r] * ...)
    const uint8_t* avail,       // [L, H, 2, N]
    const uint8_t* eligible_lh, // [L, H, N] (1=currently alive / candidate, 0=already evicted)
    const uint8_t* prot_lh,     // [L, H, N] (1=protected sink/recent -> cannot drop to s=0)
    const uint8_t* anchor_lhk,  // [L, H, 2]
    int L,
    int H,
    int64_t N,
    int64_t total_budget_vecs,
    int k_centroid,             // 0 = On-Manifold K (default!), 1 = Centroid K (ablation only!)
    int v_centroid,             // 1 = Voronoi Weighted Centroid V (default!), 0 = On-Manifold V
    int allow_evict,            // 1 = enable unified s=0 eviction in hull; 0 = keep all eligible alive
    int evict_additive,         // 1 = E[0] = E_min_live + evict_cost (strictly monotone!); 0 = max(E_min_live, evict_cost)
    uint8_t* out_mask,          // [L, H, 2, N]
    int num_threads
) {
    static uint8_t LEGAL_1[4][8];
    static uint8_t MASK_POP[16];
    static bool init_done = false;
    if (!init_done) {
        for (int m = 0; m < 16; ++m) MASK_POP[m] = static_cast<uint8_t>(__builtin_popcount(m));
        for (int a = 0; a < 4; ++a) {
            int c1 = 0;
            for (int m = 1; m < 16; ++m) {
                if (m & (1 << a)) LEGAL_1[a][c1++] = static_cast<uint8_t>(m);
            }
        }
        init_done = true;
    }

    const int64_t M = static_cast<int64_t>(L) * H * N;
    std::vector<GroupHullJ> hulls(M);
    std::vector<uint8_t> win_mk(M, 0), win_mv(M, 0);
    float global_max_slope = 0.0f;
    int64_t max_possible_extra = 0;
    int64_t total_base_s = 0;

    omp_set_num_threads(num_threads);
    #pragma omp parallel for reduction(max:global_max_slope) reduction(+:max_possible_extra,total_base_s) schedule(static)
    for (int64_t idx = 0; idx < M; ++idx) {
        if (!eligible_lh[idx]) {
            hulls[idx].base_s = 0; hulls[idx].base_mk = 0; hulls[idx].base_mv = 0; hulls[idx].n_segs = 0;
            continue;
        }
        const int64_t lh = idx / N;
        const int64_t t = idx % N;
        const int aK = static_cast<int>(anchor_lhk[lh * 2 + 0]);
        const int aV = static_cast<int>(anchor_lhk[lh * 2 + 1]);
        const int64_t gk = (lh * 2 + 0) * N + t;
        const int64_t gv = (lh * 2 + 1) * N + t;
        const uint8_t avK = avail[gk];
        const uint8_t avV = avail[gv];
        const float scK = scale_lhk[lh * 2 + 0];
        const float scV = scale_lhk[lh * 2 + 1];
        const float* dKt = d6 + gk * 6;
        const float* dVt = d6 + gv * 6;
        const float* wKt = wK_lhn4 + idx * 4;
        const float* wVt = wV_lhn4 + idx * 4;

        // Optimal per-k masks for Key (kK in 1..4) and Value (kV in 1..4)
        float eK_best[5] = {1e38f, 1e38f, 1e38f, 1e38f, 1e38f};
        float eV_best[5] = {1e38f, 1e38f, 1e38f, 1e38f, 1e38f};
        uint8_t mK_best[5] = {255, 255, 255, 255, 255};
        uint8_t mV_best[5] = {255, 255, 255, 255, 255};

        for (int mi = 0; mi < 8; ++mi) {
            uint8_t m = LEGAL_1[aK][mi];
            if ((avK & m) == m) {
                float e = (k_centroid ? centroid_err(m, dKt, wKt) : medoid_err(m, dKt, wKt)) * scK;
                int k = MASK_POP[m];
                if (e < eK_best[k]) { eK_best[k] = e; mK_best[k] = m; }
            }
        }
        for (int mi = 0; mi < 8; ++mi) {
            uint8_t m = LEGAL_1[aV][mi];
            if ((avV & m) == m) {
                float e = (v_centroid ? centroid_err(m, dVt, wVt) : medoid_err(m, dVt, wVt)) * scV;
                int k = MASK_POP[m];
                if (e < eV_best[k]) { eV_best[k] = e; mV_best[k] = m; }
            }
        }

        // Fallback if anchor was unavailable (should never happen, but keep safe)
        bool anyK = (mK_best[1] <= 15 || mK_best[2] <= 15 || mK_best[3] <= 15 || mK_best[4] <= 15);
        bool anyV = (mV_best[1] <= 15 || mV_best[2] <= 15 || mV_best[3] <= 15 || mV_best[4] <= 15);
        if (!anyK) {
            uint8_t fb = avK ? avK : static_cast<uint8_t>(1u << aK);
            int k = MASK_POP[fb];
            eK_best[k] = 0.0f; mK_best[k] = fb;
        }
        if (!anyV) {
            uint8_t fb = avV ? avV : static_cast<uint8_t>(1u << aV);
            int k = MASK_POP[fb];
            eV_best[k] = 0.0f; mV_best[k] = fb;
        }

        // Joint live frontier E_live[s] for s in {2..8}
        float best_e[9];
        uint8_t best_mk[9], best_mv[9];
        for (int s = 0; s <= 8; ++s) { best_e[s] = 1e38f; best_mk[s] = 255; best_mv[s] = 255; }
        int min_live_s = 9;
        for (int kK = 1; kK <= 4; ++kK) {
            if (mK_best[kK] > 15) continue;
            for (int kV = 1; kV <= 4; ++kV) {
                if (mV_best[kV] > 15) continue;
                int s = kK + kV;
                float tot = eK_best[kK] + eV_best[kV];
                if (tot < best_e[s]) {
                    best_e[s] = tot;
                    best_mk[s] = mK_best[kK];
                    best_mv[s] = mV_best[kV];
                }
                if (s < min_live_s) min_live_s = s;
            }
        }

        // Assemble candidate points (s, E[s], mk, mv) including s=0 if evictable!
        int ss[9], cnt = 0;
        float es[9];
        uint8_t pks[9], pvs[9];

        if (allow_evict && !prot_lh[idx] && min_live_s <= 8) {
            float evc = evict_cost_lh[idx];
            if (evc < 1e-12f) evc = 1e-12f;
            if (evict_additive == 3) {
                // Exact Harmonic Soft-Min Ceiling: E[0] = evc, E[s] = (evc * best_e[s]) / (evc + best_e[s]).
                // Guarantees no dead token (tiny evc) can ever inflate E[0] via large cross-loop drift (e.g., Layer 0 haystack)!
                ss[cnt] = 0; es[cnt] = evc; pks[cnt] = 0; pvs[cnt] = 0; cnt++;
                for (int s = 2; s <= 8; ++s) {
                    if (best_mk[s] <= 15) {
                        float eb = best_e[s];
                        float es_eff = (eb > 0.0f) ? ((evc * eb) / (evc + eb)) : 0.0f;
                        ss[cnt] = s; es[cnt] = es_eff; pks[cnt] = best_mk[s]; pvs[cnt] = best_mv[s]; cnt++;
                    }
                }
            } else {
                float e0;
                if (evict_additive == 2) {
                    e0 = evc;  // Exact physical eviction error: independent of cross-loop approximation error!
                } else if (evict_additive == 1) {
                    e0 = best_e[min_live_s] + evc;
                } else {
                    e0 = std::max(best_e[min_live_s] + 1e-9f, evc);
                }
                ss[cnt] = 0; es[cnt] = e0; pks[cnt] = 0; pvs[cnt] = 0; cnt++;
                for (int s = 2; s <= 8; ++s) {
                    if (best_mk[s] <= 15) {
                        ss[cnt] = s; es[cnt] = best_e[s]; pks[cnt] = best_mk[s]; pvs[cnt] = best_mv[s]; cnt++;
                    }
                }
            }
        } else {
            for (int s = 2; s <= 8; ++s) {
                if (best_mk[s] <= 15) {
                    ss[cnt] = s; es[cnt] = best_e[s]; pks[cnt] = best_mk[s]; pvs[cnt] = best_mv[s]; cnt++;
                }
            }
        }

        // Exact Lower Convex Hull!
        GroupHullJ gh;
        gh.n_segs = 0;
        int hs[9], hm = 0;
        float he[9];
        uint8_t hmk[9], hmv[9];
        for (int i = 0; i < cnt; ++i) {
            if (hm > 0 && es[i] >= he[hm - 1] - 1e-18f) continue;
            while (hm >= 2) {
                float s1 = (he[hm - 2] - he[hm - 1]) / static_cast<float>(hs[hm - 1] - hs[hm - 2]);
                float s2 = (he[hm - 1] - es[i]) / static_cast<float>(ss[i] - hs[hm - 1]);
                if (s2 >= s1 - 1e-12f) hm--; else break;
            }
            hs[hm] = ss[i]; he[hm] = es[i]; hmk[hm] = pks[i]; hmv[hm] = pvs[i]; hm++;
        }
        gh.base_s = static_cast<uint8_t>(hs[0]);
        gh.base_mk = hmk[0];
        gh.base_mv = hmv[0];
        for (int i = 0; i + 1 < hm; ++i) {
            float slope = (he[i] - he[i + 1]) / static_cast<float>(hs[i + 1] - hs[i]);
            if (slope > 0.0f) {
                gh.segs[gh.n_segs++] = HullSegJ{
                    slope, static_cast<uint8_t>(hs[i]), static_cast<uint8_t>(hs[i + 1]), hmk[i + 1], hmv[i + 1]
                };
            }
        }
        hulls[idx] = gh;
        total_base_s += static_cast<int64_t>(gh.base_s);
        if (gh.n_segs > 0) {
            if (gh.segs[0].slope > global_max_slope) global_max_slope = gh.segs[0].slope;
            max_possible_extra += static_cast<int64_t>(gh.segs[gh.n_segs - 1].s_hi - gh.base_s);
        }
    }

    const int64_t free_extra = std::max<int64_t>(0, total_budget_vecs - total_base_s);
    if (free_extra <= 0 || max_possible_extra == 0 || global_max_slope <= 0.0f) {
        #pragma omp parallel for schedule(static)
        for (int64_t idx = 0; idx < M; ++idx) { win_mk[idx] = hulls[idx].base_mk; win_mv[idx] = hulls[idx].base_mv; }
    } else if (free_extra >= max_possible_extra) {
        #pragma omp parallel for schedule(static)
        for (int64_t idx = 0; idx < M; ++idx) {
            const auto& gh = hulls[idx];
            if (gh.n_segs > 0) { win_mk[idx] = gh.segs[gh.n_segs - 1].mk_hi; win_mv[idx] = gh.segs[gh.n_segs - 1].mv_hi; }
            else { win_mk[idx] = gh.base_mk; win_mv[idx] = gh.base_mv; }
        }
    } else {
        double lo = 0.0, hi = static_cast<double>(global_max_slope) * 1.0001;
        for (int iter = 0; iter < 40; ++iter) {
            double mid = 0.5 * (lo + hi);
            int64_t used = 0;
            #pragma omp parallel for reduction(+:used) schedule(static)
            for (int64_t idx = 0; idx < M; ++idx) {
                const auto& gh = hulls[idx];
                int s = gh.base_s;
                for (int j = 0; j < gh.n_segs; ++j) {
                    if (static_cast<double>(gh.segs[j].slope) > mid) s = gh.segs[j].s_hi;
                    else break;
                }
                used += static_cast<int64_t>(s - gh.base_s);
            }
            if (used > free_extra) lo = mid; else hi = mid;
        }
        int64_t used_strict = 0;
        #pragma omp parallel for reduction(+:used_strict) schedule(static)
        for (int64_t idx = 0; idx < M; ++idx) {
            const auto& gh = hulls[idx];
            uint8_t mk = gh.base_mk, mv = gh.base_mv;
            int s = gh.base_s;
            for (int j = 0; j < gh.n_segs; ++j) {
                if (static_cast<double>(gh.segs[j].slope) > hi) {
                    mk = gh.segs[j].mk_hi; mv = gh.segs[j].mv_hi; s = gh.segs[j].s_hi;
                } else break;
            }
            win_mk[idx] = mk; win_mv[idx] = mv;
            used_strict += static_cast<int64_t>(s - gh.base_s);
        }
        int64_t rem = free_extra - used_strict;
        if (rem > 0) {
            struct TieJ { float slope; int64_t idx; uint8_t ds; uint8_t mk; uint8_t mv; };
            std::vector<TieJ> ties;
            const float eps_lo = static_cast<float>(lo * 0.999999);
            for (int64_t idx = 0; idx < M; ++idx) {
                const auto& gh = hulls[idx];
                for (int j = 0; j < gh.n_segs; ++j) {
                    float sl = gh.segs[j].slope;
                    if (sl <= static_cast<float>(hi) && sl >= eps_lo) {
                        uint8_t cur_s = MASK_POP[win_mk[idx]] + MASK_POP[win_mv[idx]];
                        if (gh.segs[j].s_hi > cur_s) {
                            ties.push_back(TieJ{sl, idx, static_cast<uint8_t>(gh.segs[j].s_hi - cur_s), gh.segs[j].mk_hi, gh.segs[j].mv_hi});
                        }
                        break;
                    }
                }
            }
            std::sort(ties.begin(), ties.end(), [](const TieJ& a, const TieJ& b) {
                if (a.slope != b.slope) return a.slope > b.slope;
                return a.idx < b.idx;
            });
            for (const auto& ti : ties) {
                if (rem < ti.ds) continue;
                win_mk[ti.idx] = ti.mk; win_mv[ti.idx] = ti.mv;
                rem -= ti.ds;
                if (rem == 0) break;
            }
        }
    }

    #pragma omp parallel for schedule(static)
    for (int lh = 0; lh < L * H; ++lh) {
        std::memcpy(out_mask + static_cast<int64_t>(lh * 2 + 0) * N, win_mk.data() + static_cast<int64_t>(lh) * N, N);
        std::memcpy(out_mask + static_cast<int64_t>(lh * 2 + 1) * N, win_mv.data() + static_cast<int64_t>(lh) * N, N);
    }
    return 0;
}

// 3. Materialize Asymmetric K/V from pinned [L, 2, 4, H, N_stride, 128] bf16 into vec_out [total_vecs, 128] bf16:
//    Supports independent k_centroid (default 0 = On-Manifold K!) and v_centroid (default 1 = Voronoi Centroid V!).
void materialize_v4j_pinned_omp(
    const uint16_t* pinned_kv,
    const uint8_t* chosen,      // [L, H, 2, N]
    const float* d6,            // [L, H, 2, N, 6]
    const float* wK_lhn4,       // [L, H, N, 4]
    const float* wV_lhn4,       // [L, H, N, 4]
    const int32_t* slot_ids,    // [total_vecs]
    const int64_t* slice_offs,  // [L*H*2]
    int k_centroid,
    int v_centroid,
    uint16_t* vec_out,          // [total_vecs, 128]
    int32_t* own_raw,           // [L, H, 2, N, 4]
    int L,
    int H,
    int64_t N,
    int64_t N_stride,
    int num_threads
) {
    constexpr int D = 128;
    const int64_t stride_h = N_stride * D;
    const int64_t stride_r = H * stride_h;
    const int64_t stride_k = 4 * stride_r;
    const int64_t stride_l = 2 * stride_k;

    omp_set_num_threads(num_threads);
    #pragma omp parallel for schedule(static)
    for (int lhk = 0; lhk < L * H * 2; ++lhk) {
        const int l = lhk / (H * 2);
        const int rem = lhk % (H * 2);
        const int h = rem / 2;
        const int kind = rem % 2;
        const bool do_cent = (kind == 0) ? (k_centroid != 0) : (v_centroid != 0);

        const uint16_t* kv_base = pinned_kv + l * stride_l + kind * stride_k + h * stride_h;
        const uint8_t* ch = chosen + static_cast<int64_t>(lhk) * N;
        const float* d_base = d6 + static_cast<int64_t>(lhk) * N * 6;
        const float* w_base = (kind == 0 ? wK_lhn4 : wV_lhn4) + static_cast<int64_t>(l * H + h) * N * 4;
        int32_t* os = own_raw + static_cast<int64_t>(lhk) * N * 4;
        int64_t out_i = slice_offs[lhk];

        for (int64_t t = 0; t < N; ++t) {
            uint8_t m = ch[t];
            os[t * 4 + 0] = -1; os[t * 4 + 1] = -1; os[t * 4 + 2] = -1; os[t * 4 + 3] = -1;
            if (!m) continue;

            if (!do_cent || m == 15) {
                for (int r = 0; r < 4; ++r) {
                    if (m & (1u << r)) {
                        int32_t sid = slot_ids[out_i];
                        std::memcpy(vec_out + out_i * D, kv_base + r * stride_r + t * D, D * sizeof(uint16_t));
                        os[t * 4 + r] = sid;
                        out_i++;
                    }
                }
            } else {
                const float* dt = d_base + t * 6;
                const float* wt = w_base + t * 4;
                int owner[4];
                for (int r = 0; r < 4; ++r) {
                    if (m & (1u << r)) owner[r] = r;
                    else {
                        int bj = -1; float best = 1e38f;
                        for (int j = 0; j < 4; ++j) {
                            if (m & (1u << j)) {
                                float dij = dt[PAIR_IDX[r][j]];
                                if (dij < best) { best = dij; bj = j; }
                            }
                        }
                        owner[r] = bj;
                    }
                }
                for (int j = 0; j < 4; ++j) {
                    if (!(m & (1u << j))) continue;
                    int32_t sid = slot_ids[out_i];
                    uint16_t* dst = vec_out + out_i * D;
                    os[t * 4 + j] = sid;
                    out_i++;

                    int mem[4], nm = 0;
                    float Wc = 0.0f;
                    for (int r = 0; r < 4; ++r) {
                        if (owner[r] == j) { mem[nm++] = r; Wc += wt[r]; }
                    }
                    if (nm == 1) {
                        std::memcpy(dst, kv_base + j * stride_r + t * D, D * sizeof(uint16_t));
                    } else {
                        float wf[4];
                        if (Wc <= 1e-18f) {
                            for (int a = 0; a < nm; ++a) wf[a] = 1.0f / static_cast<float>(nm);
                        } else {
                            float invW = 1.0f / Wc;
                            for (int a = 0; a < nm; ++a) wf[a] = wt[mem[a]] * invW;
                        }
                        for (int d = 0; d < D; ++d) {
                            float acc = 0.0f;
                            for (int a = 0; a < nm; ++a) {
                                acc += wf[a] * bf16_to_f32(kv_base[mem[a] * stride_r + t * D + d]);
                            }
                            dst[d] = f32_to_bf16_rne(acc);
                        }
                    }
                }
            }
        }
    }
}

// 4. Ultra-fast OpenMP decode statistics scatter-accumulator (replaces 1,536-iter Python loop in _compress_window!):
//    Scatters md_snap [L, 4, H, max_len_now] and pk_snap [L, H, max_len_now] into new_cov_lr, new_cov2_lr, new_peak_lr
//    for both existing live tokens (via live_pos_pad [L, H, max_lp] + nls [L, H]) and W newly appended tokens [old_n..new_n).
void accumulate_decode_stats_omp(
    const float* md_snap,        // [L, 4, H, max_len_now] (already scaled by 4.0 * stats_stride)
    const float* pk_snap,        // [L, H, max_len_now]
    const int32_t* live_pos_pad, // [L, H, max_lp]
    const int32_t* nls,          // [L, H]
    double* new_cov_lr,          // [L, 4, H, new_n] (prefix [:old_n] pre-populated!)
    double* new_cov2_lr,         // [L, 4, H, new_n] (prefix [:old_n] pre-populated!)
    float* new_peak_lr,          // [L, 4, H, new_n] (prefix [:old_n] pre-populated!)
    int L,
    int H,
    int64_t old_n,
    int64_t W,
    int64_t max_len_now,
    int64_t max_lp,
    int num_threads
) {
    const int64_t new_n = old_n + W;
    const double inv_W = 1.0 / std::max<double>(static_cast<double>(W), 1.0);
    omp_set_num_threads(num_threads);
    #pragma omp parallel for schedule(static)
    for (int lrh = 0; lrh < L * 4 * H; ++lrh) {
        const int l = lrh / (4 * H);
        const int rem = lrh % (4 * H);
        const int r = rem / H;
        const int h = rem % H;

        const int32_t nlo = nls[l * H + h];
        const int32_t* lp = live_pos_pad + static_cast<int64_t>(l * H + h) * max_lp;
        const float* md = md_snap + static_cast<int64_t>(lrh) * max_len_now;
        const float* pk = pk_snap + static_cast<int64_t>(l * H + h) * max_len_now;

        double* cov = new_cov_lr + static_cast<int64_t>(lrh) * new_n;
        double* cov2 = new_cov2_lr + static_cast<int64_t>(lrh) * new_n;
        float* peak = new_peak_lr + static_cast<int64_t>(lrh) * new_n;

        for (int32_t i = 0; i < nlo; ++i) {
            const int32_t pos = lp[i];
            const double dm = static_cast<double>(md[i]);
            cov[pos] += dm;
            cov2[pos] += std::min(dm, (dm * dm) * inv_W);
            const float pv = pk[i];
            if (pv > peak[pos]) peak[pos] = pv;
        }
        for (int64_t ti = 0; ti < W; ++ti) {
            const int64_t pos = old_n + ti;
            const double dm = static_cast<double>(md[nlo + ti]);
            cov[pos] = dm;
            cov2[pos] = std::min(dm, (dm * dm) * inv_W);
            peak[pos] = pk[nlo + ti];
        }
    }
}

} // extern "C"
