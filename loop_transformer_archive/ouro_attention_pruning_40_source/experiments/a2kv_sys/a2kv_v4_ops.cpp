// Unified First-Principles Asymmetric K-V C++ OpenMP Kernels (Head-A2KV v4 Prototype)
// Zero-branch, zero-range-restriction (a_K, a_V in {0..R-1}) solver supporting:
//   - Separate K and V importance weights wK_lhn4 (e.g. alpha*(1-alpha)) and wV_lhn4 (e.g. alpha)
//   - Unrestricted independent per-head coherent anchors a_K, a_V in {0, 1, 2, 3}
//   - Asymmetric geometry:
//       * Key   : strictly On-Manifold medoid routing (NEVER averaged -> preserves RoPE sharpness)
//       * Value : exact Huygens-Steiner Voronoi weighted centroid per cluster (minimizes linear MSE)
//   - Optional Value-Nested constraint (mask_K subseteq mask_V)
//   - Zero interference with existing liba2kv_centroid_ops.so!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace {

static constexpr int8_t PAIR_IDX[4][4] = {
    {-1,  0,  1,  2},
    { 0, -1,  3,  4},
    { 1,  3, -1,  5},
    { 2,  4,  5, -1},
};

struct HullSeg4 {
    float slope;
    uint8_t k_lo;
    uint8_t k_hi;
    uint8_t m_lo;
    uint8_t m_hi;
};

struct GroupHull4 {
    uint8_t base_k;
    uint8_t base_m;
    uint8_t n_segs;
    HullSeg4 segs[4];
};

struct HullSegVN4 {
    float slope;
    uint8_t s_lo;
    uint8_t s_hi;
    uint8_t mk_hi;
    uint8_t mv_hi;
};

struct GroupHullVN4 {
    uint8_t base_s;
    uint8_t base_mk;
    uint8_t base_mv;
    uint8_t n_segs;
    HullSegVN4 segs[6];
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

// Compute Key (On-Manifold medoid) error for mask m (m != 0) using d6[6] and w4[4]
static inline float key_medoid_err(uint8_t m, const float* dt, const float* wt) {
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

// Compute Value (Voronoi Huygens-Steiner weighted centroid) error for mask m (m != 0).
// Every omitted loop r is assigned to its metric-nearest kept loop j in m, forming k clusters.
// For each cluster C, exact weighted MSE around centroid = (1 / (2*W_C)) * sum_{r,u in C} w_r w_u d(r,u).
static inline float val_centroid_err(uint8_t m, const float* dt, const float* wt) {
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
        if (nm <= 1) continue;
        if (Wc <= 1e-18f) continue;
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

// 1. Unrestricted Independent Per-Head Coherent Anchor Selection (a_K, a_V in {0, 1, 2, 3}!)
//    Key uses wK_lhn4 (e.g. alpha*(1-alpha)) and On-Manifold medoid error.
//    Value uses wV_lhn4 (e.g. alpha) and either On-Manifold medoid error or centroid variance!
//    (Note: when k=1, ALL 4 loops collapse to 1 cluster; for Key the optimal single vector is
//     the medoid loop a_K minimizing sum_{r!=a} wK_r dK(r,a); for Value, a_V anchors multi-slot
//     subsets while k=1 itself stores the weighted centroid of all 4 loops!)
//    restrict_23: 0 = UNRESTRICTED {0,1,2,3} (default!), 1 = {2,3} (for ablation only)
void select_anchors_v4_omp(
    const float* d6,            // [L, H, 2, N, 6]
    const float* wK_lhn4,       // [L, H, N, 4]
    const float* wV_lhn4,       // [L, H, N, 4]
    int L,
    int H,
    int64_t N,
    int restrict_23,
    int l0_dual,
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
        const bool is_l0d = (l == 0 && l0_dual != 0);

        int cands[4], nc = 0;
        if (is_l0d) {
            cands[0] = 1; cands[1] = 2; cands[2] = 3; nc = 3;
        } else if (restrict_23) {
            cands[0] = 2; cands[1] = 3; nc = 2;
        } else {
            // ZERO range restriction: full {0, 1, 2, 3}!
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
                    if (is_l0d && r == 0) continue;
                    float dr = dt[PAIR_IDX[r][a]];
                    if (is_l0d) {
                        float d0 = dt[PAIR_IDX[r][0]];
                        if (d0 < dr) dr = d0;
                    }
                    err += static_cast<double>(wt[r]) * static_cast<double>(dr);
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

// 2. Unified Independent K/V Exact Global Convex-Hull Allocator (Asymmetric Dual Formulas!)
//    - Key   (kind=0): uses wK_lhn4, scale_lhk[...,0], On-Manifold medoid error
//    - Value (kind=1): uses wV_lhn4, scale_lhk[...,1], Huygens-Steiner Voronoi Centroid error (if v_centroid=1)
//                      or On-Manifold medoid error (if v_centroid=0)
int solve_v4_independent_omp(
    const float* d6,            // [L, H, 2, N, 6]
    const float* scale_lhk,     // [L, H, 2]
    const float* wK_lhn4,       // [L, H, N, 4]
    const float* wV_lhn4,       // [L, H, N, 4]
    const uint8_t* avail,       // [L, H, 2, N]
    const uint8_t* roots_lh,    // [L, H, N]
    const uint8_t* anchor_lhk,  // [L, H, 2]
    int L,
    int H,
    int64_t N,
    int64_t total_budget_vecs,
    int l0_dual,
    int v_centroid,             // 1 = Value uses Voronoi weighted centroid MSE; 0 = On-Manifold V
    uint8_t* out_mask,          // [L, H, 2, N]
    int num_threads
) {
    static uint8_t LEGAL_1[4][8];
    static uint8_t LEGAL_0A[4][4];
    static uint8_t MASK_POP[16];
    static bool init_done = false;
    if (!init_done) {
        for (int m = 0; m < 16; ++m) MASK_POP[m] = static_cast<uint8_t>(__builtin_popcount(m));
        for (int a = 0; a < 4; ++a) {
            int c1 = 0, c0 = 0;
            for (int m = 1; m < 16; ++m) {
                if (!(m & (1 << a))) continue;
                LEGAL_1[a][c1++] = static_cast<uint8_t>(m);
                if ((m & 1) && a != 0) LEGAL_0A[a][c0++] = static_cast<uint8_t>(m);
            }
        }
        init_done = true;
    }

    const int64_t G = static_cast<int64_t>(L) * H * 2 * N;
    std::vector<GroupHull4> hulls(G);
    float global_max_slope = 0.0f;
    int64_t max_possible_extra = 0;
    int64_t total_base_k = 0;

    omp_set_num_threads(num_threads);
    #pragma omp parallel for reduction(max:global_max_slope) reduction(+:max_possible_extra,total_base_k) schedule(static)
    for (int64_t g = 0; g < G; ++g) {
        const int64_t lhk = g / N;
        const int64_t t = g % N;
        const int l = static_cast<int>(lhk / (H * 2));
        const int rem = static_cast<int>(lhk % (H * 2));
        const int h = rem / 2;
        const int kind = rem % 2;
        const int64_t lh_t = static_cast<int64_t>(l * H + h) * N + t;

        if (!roots_lh[lh_t]) {
            hulls[g].base_k = 0; hulls[g].base_m = 0; hulls[g].n_segs = 0;
            out_mask[g] = 0;
            continue;
        }
        const int a = static_cast<int>(anchor_lhk[lhk]);
        const uint8_t av = avail[g];
        const float sc = scale_lhk[lhk];
        const float* dt = d6 + g * 6;
        const float* wt = (kind == 0 ? wK_lhn4 : wV_lhn4) + lh_t * 4;
        const bool is_l0d = (l == 0 && l0_dual != 0 && a != 0);
        const bool use_cent = (kind == 1 && v_centroid != 0);

        float best_e[5] = {1e38f, 1e38f, 1e38f, 1e38f, 1e38f};
        uint8_t best_m[5] = {255, 255, 255, 255, 255};
        const int n_masks = is_l0d ? 4 : 8;
        const uint8_t* mlist = is_l0d ? LEGAL_0A[a] : LEGAL_1[a];

        for (int mi = 0; mi < n_masks; ++mi) {
            uint8_t m = mlist[mi];
            if ((av & m) != m) continue;
            float err = use_cent ? val_centroid_err(m, dt, wt) : key_medoid_err(m, dt, wt);
            err *= sc;
            int k = MASK_POP[m];
            if (err < best_e[k]) {
                best_e[k] = err;
                best_m[k] = m;
            }
        }

        GroupHull4 gh;
        gh.n_segs = 0;
        int ks[4], hm = 0, cnt = 0;
        float es[4], he[4];
        uint8_t ms[4], hm_arr[4];
        int hk[4];
        for (int k = 1; k <= 4; ++k) {
            if (best_m[k] <= 15) { ks[cnt] = k; es[cnt] = best_e[k]; ms[cnt] = best_m[k]; cnt++; }
        }
        if (cnt == 0) {
            uint8_t fb = av ? av : static_cast<uint8_t>(1u << a);
            gh.base_k = MASK_POP[fb]; gh.base_m = fb;
        } else {
            for (int i = 0; i < cnt; ++i) {
                if (hm > 0 && es[i] >= he[hm - 1] - 1e-18f) continue;
                while (hm >= 2) {
                    float s1 = (he[hm - 2] - he[hm - 1]) / static_cast<float>(hk[hm - 1] - hk[hm - 2]);
                    float s2 = (he[hm - 1] - es[i]) / static_cast<float>(ks[i] - hk[hm - 1]);
                    if (s2 >= s1 - 1e-12f) hm--; else break;
                }
                hk[hm] = ks[i]; he[hm] = es[i]; hm_arr[hm] = ms[i]; hm++;
            }
            gh.base_k = static_cast<uint8_t>(hk[0]);
            gh.base_m = hm_arr[0];
            for (int i = 0; i + 1 < hm; ++i) {
                float slope = (he[i] - he[i + 1]) / static_cast<float>(hk[i + 1] - hk[i]);
                if (slope > 0.0f) {
                    gh.segs[gh.n_segs++] = HullSeg4{
                        slope, static_cast<uint8_t>(hk[i]), static_cast<uint8_t>(hk[i + 1]), hm_arr[i], hm_arr[i + 1]
                    };
                }
            }
        }
        hulls[g] = gh;
        total_base_k += static_cast<int64_t>(gh.base_k);
        if (gh.n_segs > 0) {
            if (gh.segs[0].slope > global_max_slope) global_max_slope = gh.segs[0].slope;
            max_possible_extra += static_cast<int64_t>(gh.segs[gh.n_segs - 1].k_hi - gh.base_k);
        }
    }

    const int64_t free_extra = std::max<int64_t>(0, total_budget_vecs - total_base_k);
    if (free_extra <= 0 || max_possible_extra == 0 || global_max_slope <= 0.0f) {
        #pragma omp parallel for schedule(static)
        for (int64_t g = 0; g < G; ++g) out_mask[g] = hulls[g].base_m;
        return 0;
    }
    if (free_extra >= max_possible_extra) {
        #pragma omp parallel for schedule(static)
        for (int64_t g = 0; g < G; ++g) {
            const auto& gh = hulls[g];
            out_mask[g] = (gh.n_segs > 0) ? gh.segs[gh.n_segs - 1].m_hi : gh.base_m;
        }
        return 0;
    }

    double lo = 0.0, hi = static_cast<double>(global_max_slope) * 1.0001;
    for (int iter = 0; iter < 36; ++iter) {
        double mid = 0.5 * (lo + hi);
        int64_t used = 0;
        #pragma omp parallel for reduction(+:used) schedule(static)
        for (int64_t g = 0; g < G; ++g) {
            const auto& gh = hulls[g];
            int k = gh.base_k;
            for (int s = 0; s < gh.n_segs; ++s) {
                if (static_cast<double>(gh.segs[s].slope) > mid) k = gh.segs[s].k_hi;
                else break;
            }
            used += static_cast<int64_t>(k - gh.base_k);
        }
        if (used > free_extra) lo = mid; else hi = mid;
    }

    int64_t used_strict = 0;
    #pragma omp parallel for reduction(+:used_strict) schedule(static)
    for (int64_t g = 0; g < G; ++g) {
        const auto& gh = hulls[g];
        uint8_t m = gh.base_m;
        int k = gh.base_k;
        for (int s = 0; s < gh.n_segs; ++s) {
            if (static_cast<double>(gh.segs[s].slope) > hi) { m = gh.segs[s].m_hi; k = gh.segs[s].k_hi; }
            else break;
        }
        out_mask[g] = m;
        used_strict += static_cast<int64_t>(k - gh.base_k);
    }

    int64_t rem = free_extra - used_strict;
    if (rem > 0) {
        struct Tie4 { float slope; int64_t g; uint8_t dk; uint8_t m_hi; };
        std::vector<Tie4> ties;
        const float eps_lo = static_cast<float>(lo * 0.999999);
        for (int64_t g = 0; g < G; ++g) {
            const auto& gh = hulls[g];
            for (int s = 0; s < gh.n_segs; ++s) {
                float sl = gh.segs[s].slope;
                if (sl <= static_cast<float>(hi) && sl >= eps_lo) {
                    uint8_t cur_k = MASK_POP[out_mask[g]];
                    if (gh.segs[s].k_hi > cur_k) {
                        ties.push_back(Tie4{sl, g, static_cast<uint8_t>(gh.segs[s].k_hi - cur_k), gh.segs[s].m_hi});
                    }
                    break;
                }
            }
        }
        std::sort(ties.begin(), ties.end(), [](const Tie4& a, const Tie4& b) {
            if (a.slope != b.slope) return a.slope > b.slope;
            return a.g < b.g;
        });
        for (const auto& ti : ties) {
            if (rem < ti.dk) continue;
            out_mask[ti.g] = ti.m_hi;
            rem -= ti.dk;
            if (rem == 0) break;
        }
    }
    return 0;
}

// 3. Value-Nested Unified Solver (mask_K subseteq mask_V) with Unrestricted Independent Anchors!
//    Note: requires a_K in mV, which is automatic if we require mK to contain a_K and mV to contain (mK | (1<<a_V)),
//    OR if a_V == a_K (so base_s = 2). When a_K != a_V, forcing mask_K subseteq mask_V means either mV contains {a_K, a_V}
//    or we keep mV anchored at a_K (a_K in mK subseteq mV). Here we allow independent a_K, a_V and only enforce
//    |mK| <= |mV| with mask_K subseteq mask_V (mV includes a_K and optionally a_V)!
int solve_v4_vnest_omp(
    const float* d6,
    const float* scale_lhk,
    const float* wK_lhn4,
    const float* wV_lhn4,
    const uint8_t* avail,
    const uint8_t* roots_lh,
    const uint8_t* anchor_lhk,  // [L, H, 2]
    int L,
    int H,
    int64_t N,
    int64_t total_budget_vecs,
    int l0_dual,
    int v_centroid,
    uint8_t* out_mask,
    int num_threads
) {
    static uint8_t LEGAL_1[4][8];
    static uint8_t LEGAL_0A[4][4];
    static uint8_t MASK_POP[16];
    static bool init_vn = false;
    if (!init_vn) {
        for (int m = 0; m < 16; ++m) MASK_POP[m] = static_cast<uint8_t>(__builtin_popcount(m));
        for (int a = 0; a < 4; ++a) {
            int c1 = 0, c0 = 0;
            for (int m = 1; m < 16; ++m) {
                if (!(m & (1 << a))) continue;
                LEGAL_1[a][c1++] = static_cast<uint8_t>(m);
                if ((m & 1) && a != 0) LEGAL_0A[a][c0++] = static_cast<uint8_t>(m);
            }
        }
        init_vn = true;
    }

    const int64_t M = static_cast<int64_t>(L) * H * N;
    std::vector<GroupHullVN4> hulls(M);
    std::vector<uint8_t> win_mk(M, 0), win_mv(M, 0);
    float global_max_slope = 0.0f;
    int64_t max_possible_extra = 0;
    int64_t total_base_s = 0;

    omp_set_num_threads(num_threads);
    #pragma omp parallel for reduction(max:global_max_slope) reduction(+:max_possible_extra,total_base_s) schedule(static)
    for (int64_t idx = 0; idx < M; ++idx) {
        if (!roots_lh[idx]) {
            hulls[idx].base_s = 0; hulls[idx].base_mk = 0; hulls[idx].base_mv = 0; hulls[idx].n_segs = 0;
            continue;
        }
        const int64_t lh = idx / N;
        const int64_t t = idx % N;
        const int l = static_cast<int>(lh / H);
        const int aK = static_cast<int>(anchor_lhk[lh * 2 + 0]);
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
        const bool is_l0d = (l == 0 && l0_dual != 0 && aK != 0);

        const int n_masks = is_l0d ? 4 : 8;
        const uint8_t* mlist = is_l0d ? LEGAL_0A[aK] : LEGAL_1[aK];

        float eK_tab[16], eV_tab[16];
        bool okK[16] = {false}, okV[16] = {false};
        for (int mi = 0; mi < n_masks; ++mi) {
            uint8_t m = mlist[mi];
            if ((avK & m) == m) {
                eK_tab[m] = key_medoid_err(m, dKt, wKt) * scK;
                okK[m] = true;
            }
            if ((avV & m) == m) {
                eV_tab[m] = (v_centroid ? val_centroid_err(m, dVt, wVt) : key_medoid_err(m, dVt, wVt)) * scV;
                okV[m] = true;
            }
        }

        float best_e[9];
        uint8_t best_mk[9], best_mv[9];
        for (int s = 0; s <= 8; ++s) { best_e[s] = 1e38f; best_mk[s] = 255; best_mv[s] = 255; }
        for (int iK = 0; iK < n_masks; ++iK) {
            uint8_t mK = mlist[iK];
            if (!okK[mK]) continue;
            float eK = eK_tab[mK];
            int kK = MASK_POP[mK];
            for (int iV = 0; iV < n_masks; ++iV) {
                uint8_t mV = mlist[iV];
                if (!okV[mV]) continue;
                if ((mK & mV) != mK) continue; // mask_K subseteq mask_V
                int s = kK + MASK_POP[mV];
                float tot = eK + eV_tab[mV];
                if (tot < best_e[s]) { best_e[s] = tot; best_mk[s] = mK; best_mv[s] = mV; }
            }
        }

        GroupHullVN4 gh;
        gh.n_segs = 0;
        int ss[8], hm = 0, cnt = 0;
        float es[8], he[8];
        uint8_t pks[8], pvs[8], hmk[8], hmv[8];
        int hs[8];
        for (int s = 2; s <= 8; ++s) {
            if (best_mk[s] <= 15) { ss[cnt] = s; es[cnt] = best_e[s]; pks[cnt] = best_mk[s]; pvs[cnt] = best_mv[s]; cnt++; }
        }
        if (cnt == 0) {
            uint8_t fb = (avK & avV) ? (avK & avV) : static_cast<uint8_t>(1u << aK);
            gh.base_s = static_cast<uint8_t>(2 * MASK_POP[fb]);
            gh.base_mk = fb; gh.base_mv = fb;
        } else {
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
            gh.base_mk = hmk[0]; gh.base_mv = hmv[0];
            for (int i = 0; i + 1 < hm; ++i) {
                float slope = (he[i] - he[i + 1]) / static_cast<float>(hs[i + 1] - hs[i]);
                if (slope > 0.0f) {
                    gh.segs[gh.n_segs++] = HullSegVN4{
                        slope, static_cast<uint8_t>(hs[i]), static_cast<uint8_t>(hs[i + 1]), hmk[i + 1], hmv[i + 1]
                    };
                }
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
        for (int iter = 0; iter < 36; ++iter) {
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
                if (static_cast<double>(gh.segs[j].slope) > hi) { mk = gh.segs[j].mk_hi; mv = gh.segs[j].mv_hi; s = gh.segs[j].s_hi; }
                else break;
            }
            win_mk[idx] = mk; win_mv[idx] = mv;
            used_strict += static_cast<int64_t>(s - gh.base_s);
        }
        int64_t rem = free_extra - used_strict;
        if (rem > 0) {
            struct TieVN { float slope; int64_t idx; uint8_t ds; uint8_t mk; uint8_t mv; };
            std::vector<TieVN> ties;
            const float eps_lo = static_cast<float>(lo * 0.999999);
            for (int64_t idx = 0; idx < M; ++idx) {
                const auto& gh = hulls[idx];
                for (int j = 0; j < gh.n_segs; ++j) {
                    float sl = gh.segs[j].slope;
                    if (sl <= static_cast<float>(hi) && sl >= eps_lo) {
                        uint8_t cur_s = MASK_POP[win_mk[idx]] + MASK_POP[win_mv[idx]];
                        if (gh.segs[j].s_hi > cur_s) {
                            ties.push_back(TieVN{sl, idx, static_cast<uint8_t>(gh.segs[j].s_hi - cur_s), gh.segs[j].mk_hi, gh.segs[j].mv_hi});
                        }
                        break;
                    }
                }
            }
            std::sort(ties.begin(), ties.end(), [](const TieVN& a, const TieVN& b) {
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

// 4. Materialize Asymmetric K/V from pinned [L, 2, 4, H, N_stride, 128] bf16 into vec_out [total_vecs, 128] bf16:
//    - Key   (kind=0): ALWAYS exact On-Manifold memcpy of kept loop j!
//    - Value (kind=1): if v_centroid=1, computes exact Voronoi weighted centroid of all loops routed to j!
void materialize_v4_pinned_omp(
    const uint16_t* pinned_kv,
    const uint8_t* chosen,      // [L, H, 2, N]
    const float* d6,            // [L, H, 2, N, 6]
    const float* wV_lhn4,       // [L, H, N, 4]
    const int32_t* slot_ids,    // [total_vecs]
    const int64_t* slice_offs,  // [L*H*2]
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
        const bool do_cent = (kind == 1 && v_centroid != 0);

        const uint16_t* kv_base = pinned_kv + l * stride_l + kind * stride_k + h * stride_h;
        const uint8_t* ch = chosen + static_cast<int64_t>(lhk) * N;
        const float* d_base = d6 + static_cast<int64_t>(lhk) * N * 6;
        const float* w_base = wV_lhn4 + static_cast<int64_t>(l * H + h) * N * 4;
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
                // Assign each loop r to its metric-nearest kept loop j in m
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

} // extern "C"
