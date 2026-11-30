// Head-A2KV v2 High-Performance C++17 + AVX2 + OpenMP Kernels:
//   1. compute_6pair_abs_head_bf16_omp : Unnormalized absolute 6-pair squared L2 + head mean ||X||^2
//   2. head_a1_roots_sink_omp          : Per-(L,H) A1 root selector with Attention Sink + Recent protection
//   3. solve_centroid_15part_omp       : Exact global Bell(4)=15 optimal loop-cluster centroid allocator
//                                        using Huygens-Steiner identity + parallel upper-convex-hull threshold
//   4. materialize_centroids_bf16_omp  : Parallel weighted-centroid BF16 materialization into flat slab buffer
//   5. build_direct_head_routes_omp    : Parallel compact live-only route_k / route_v / peak builder

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace {

// All B_4 = 15 set partitions of {0, 1, 2, 3}.
// Each partition pid in [0..14] has k clusters; clusters[pid][c] is a 4-bit mask of loops in cluster c.
constexpr int NUM_PARTS = 15;
constexpr uint8_t PART_K[NUM_PARTS] = {
    1,                   // 0: {0,1,2,3}
    2, 2, 2, 2, 2, 2, 2, // 1..7: all 7 2-partitions
    3, 3, 3, 3, 3, 3,    // 8..13: all 6 3-partitions
    4                    // 14: {0}|{1}|{2}|{3}
};

constexpr uint8_t PART_CLUSTERS[NUM_PARTS][4] = {
    {0b1111, 0, 0, 0},                    // 0: {0,1,2,3}
    {0b0001, 0b1110, 0, 0},               // 1: {0}|{1,2,3}
    {0b0010, 0b1101, 0, 0},               // 2: {1}|{0,2,3}
    {0b0100, 0b1011, 0, 0},               // 3: {2}|{0,1,3}
    {0b1000, 0b0111, 0, 0},               // 4: {3}|{0,1,2}
    {0b0011, 0b1100, 0, 0},               // 5: {0,1}|{2,3}
    {0b0101, 0b1010, 0, 0},               // 6: {0,2}|{1,3}
    {0b1001, 0b0110, 0, 0},               // 7: {0,3}|{1,2}
    {0b0011, 0b0100, 0b1000, 0},          // 8: {0,1}|{2}|{3}
    {0b0101, 0b0010, 0b1000, 0},          // 9: {0,2}|{1}|{3}
    {0b1001, 0b0010, 0b0100, 0},          // 10: {0,3}|{1}|{2}
    {0b0110, 0b0001, 0b1000, 0},          // 11: {1,2}|{0}|{3}
    {0b1010, 0b0001, 0b0100, 0},          // 12: {1,3}|{0}|{2}
    {0b1100, 0b0001, 0b0010, 0},          // 13: {2,3}|{0}|{1}
    {0b0001, 0b0010, 0b0100, 0b1000},     // 14: {0}|{1}|{2}|{3}
};

// Precomputed coarsening lattice bitmask: bit `q` is 1 iff partition `q` is a valid coarsening of `p`
// (every cluster of `p` is contained in a single cluster of `q`).
static uint16_t build_coarsen_mask(int p) {
    uint16_t mask = 0;
    for (int q = 0; q < NUM_PARTS; ++q) {
        bool ok = true;
        for (int ci = 0; ci < PART_K[p]; ++ci) {
            uint8_t cp = PART_CLUSTERS[p][ci];
            bool covered = false;
            for (int cj = 0; cj < PART_K[q]; ++cj) {
                if ((cp & PART_CLUSTERS[q][cj]) == cp) {
                    covered = true;
                    break;
                }
            }
            if (!covered) { ok = false; break; }
        }
        if (ok) mask |= (1u << q);
    }
    return mask;
}

static const uint16_t* get_coarsen_masks() {
    static uint16_t masks[NUM_PARTS];
    static bool init = false;
    if (!init) {
        for (int p = 0; p < NUM_PARTS; ++p) masks[p] = build_coarsen_mask(p);
        init = true;
    }
    return masks;
}

inline __m256 bf16x8_to_fp32(const uint16_t* ptr) {
    __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
    __m256i v32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(v16), 16);
    return _mm256_castsi256_ps(v32);
}

inline void fp32x8_to_bf16_rne(const __m256 x, uint16_t* dst) {
    // IEEE round-to-nearest-even FP32 -> BF16
    __m256i u = _mm256_castps_si256(x);
    __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb);
    __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(u, bias), 16);
    alignas(32) uint32_t tmp[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), rounded);
    for (int i = 0; i < 8; ++i) dst[i] = static_cast<uint16_t>(tmp[i]);
}

inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Exact Huygens-Steiner weighted MSE of a single cluster C (bitmask in 1..15)
// given w0..w3 and pairwise squared L2 distances d01, d02, d03, d12, d13, d23.
inline float cluster_err(uint8_t cmask, const float w[4], const float d[6]) {
    // Pairs: (0,1)->0, (0,2)->1, (0,3)->2, (1,2)->3, (1,3)->4, (2,3)->5
    if ((cmask & (cmask - 1)) == 0) return 0.0f; // singleton
    float W = 0.0f;
    if (cmask & 1) W += w[0];
    if (cmask & 2) W += w[1];
    if (cmask & 4) W += w[2];
    if (cmask & 8) W += w[3];
    if (W <= 1e-20f) return 0.0f;
    float num = 0.0f;
    if ((cmask & 0b0011) == 0b0011) num += w[0] * w[1] * d[0];
    if ((cmask & 0b0101) == 0b0101) num += w[0] * w[2] * d[1];
    if ((cmask & 0b1001) == 0b1001) num += w[0] * w[3] * d[2];
    if ((cmask & 0b0110) == 0b0110) num += w[1] * w[2] * d[3];
    if ((cmask & 0b1010) == 0b1010) num += w[1] * w[3] * d[4];
    if ((cmask & 0b1100) == 0b1100) num += w[2] * w[3] * d[5];
    return num / W;
}

inline float partition_err(int pid, const float w[4], const float d[6]) {
    float tot = 0.0f;
    int k = PART_K[pid];
    for (int c = 0; c < k; ++c) {
        tot += cluster_err(PART_CLUSTERS[pid][c], w, d);
    }
    return tot;
}

struct HullSeg {
    float slope;
    uint8_t k_lo;
    uint8_t k_hi;
    uint8_t p_lo;
    uint8_t p_hi;
};

struct GroupHull {
    uint8_t base_k;
    uint8_t base_p;
    uint8_t n_segs;
    HullSeg segs[3];
};

// Build exact upper convex hull of (k, -cost[k]) over legal cardinalities k in {1,2,3,4}.
// Returns monotonically decreasing marginal gains per slot!
inline GroupHull build_group_hull(const float best_e[5], const uint8_t best_p[5]) {
    GroupHull h;
    h.n_segs = 0;
    int ks[4];
    float es[4];
    uint8_t ps[4];
    int m = 0;
    for (int k = 1; k <= 4; ++k) {
        if (best_p[k] < NUM_PARTS) {
            ks[m] = k;
            es[m] = best_e[k];
            ps[m] = best_p[k];
            m++;
        }
    }
    if (m == 0) {
        h.base_k = 0;
        h.base_p = 255;
        return h;
    }
    // Lower convex hull of (k, e[k]) (= upper convex hull of (k, -e[k]))
    int hk[4];
    float he[4];
    uint8_t hp[4];
    int hm = 0;
    for (int i = 0; i < m; ++i) {
        // Skip dominated points with e >= previous e (no improvement for more slots)
        if (hm > 0 && es[i] >= he[hm - 1] - 1e-18f) continue;
        while (hm >= 2) {
            // Check if slope(hm-2 -> hm-1) <= slope(hm-1 -> i), i.e., non-convex!
            float s1 = (he[hm - 2] - he[hm - 1]) / static_cast<float>(hk[hm - 1] - hk[hm - 2]);
            float s2 = (he[hm - 1] - es[i]) / static_cast<float>(ks[i] - hk[hm - 1]);
            if (s2 >= s1 - 1e-12f) {
                hm--;
            } else {
                break;
            }
        }
        hk[hm] = ks[i];
        he[hm] = es[i];
        hp[hm] = ps[i];
        hm++;
    }
    h.base_k = static_cast<uint8_t>(hk[0]);
    h.base_p = hp[0];
    for (int i = 0; i + 1 < hm; ++i) {
        float slope = (he[i] - he[i + 1]) / static_cast<float>(hk[i + 1] - hk[i]);
        if (slope > 0.0f) {
            h.segs[h.n_segs++] = HullSeg{
                slope,
                static_cast<uint8_t>(hk[i]),
                static_cast<uint8_t>(hk[i + 1]),
                hp[i],
                hp[i + 1],
            };
        }
    }
    return h;
}

} // namespace

extern "C" {

// 1. Unnormalized absolute 6-pair squared L2 distances + head-level mean ||X||^2
// pinned_kv: [L, 2, 4, 16, N_stride, 128] bf16 (uint16_t)
// out_d6   : [L, 16, 2, N, 6] float32
// out_norm2: [L, 16, 2] float32 (mean_{r,t} ||X||^2)
void compute_6pair_abs_head_bf16_omp(
    const uint16_t* pinned_kv,
    float* out_d6,
    float* out_norm2,
    int L,
    int64_t N,
    int64_t N_stride,
    int num_threads
) {
    constexpr int H = 16;
    constexpr int D = 128;
    const int64_t stride_h = N_stride * D;
    const int64_t stride_r = H * stride_h;
    const int64_t stride_k = 4 * stride_r;
    const int64_t stride_l = 2 * stride_k;

    omp_set_num_threads(num_threads);
    #pragma omp parallel for schedule(static)
    for (int lkh = 0; lkh < L * 2 * H; ++lkh) {
        const int l = lkh / (2 * H);
        const int rem = lkh % (2 * H);
        const int kind = rem / H;
        const int h = rem % H;

        const uint16_t* base = pinned_kv + l * stride_l + kind * stride_k + h * stride_h;
        const uint16_t* p0 = base + 0 * stride_r;
        const uint16_t* p1 = base + 1 * stride_r;
        const uint16_t* p2 = base + 2 * stride_r;
        const uint16_t* p3 = base + 3 * stride_r;

        float* dst = out_d6 + ((static_cast<int64_t>(l) * H + h) * 2 + kind) * N * 6;
        double sum_n2 = 0.0;

        for (int64_t t = 0; t < N; ++t) {
            const uint16_t* r0 = p0 + t * D;
            const uint16_t* r1 = p1 + t * D;
            const uint16_t* r2 = p2 + t * D;
            const uint16_t* r3 = p3 + t * D;

            __m256 a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
            __m256 a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps(), a23 = _mm256_setzero_ps();
            __m256 an = _mm256_setzero_ps();

            for (int d = 0; d < D; d += 8) {
                __m256 x0 = bf16x8_to_fp32(r0 + d);
                __m256 x1 = bf16x8_to_fp32(r1 + d);
                __m256 x2 = bf16x8_to_fp32(r2 + d);
                __m256 x3 = bf16x8_to_fp32(r3 + d);

                an = _mm256_fmadd_ps(x0, x0, an);
                an = _mm256_fmadd_ps(x1, x1, an);
                an = _mm256_fmadd_ps(x2, x2, an);
                an = _mm256_fmadd_ps(x3, x3, an);

                __m256 d01 = _mm256_sub_ps(x1, x0); a01 = _mm256_fmadd_ps(d01, d01, a01);
                __m256 d02 = _mm256_sub_ps(x2, x0); a02 = _mm256_fmadd_ps(d02, d02, a02);
                __m256 d03 = _mm256_sub_ps(x3, x0); a03 = _mm256_fmadd_ps(d03, d03, a03);
                __m256 d12 = _mm256_sub_ps(x2, x1); a12 = _mm256_fmadd_ps(d12, d12, a12);
                __m256 d13 = _mm256_sub_ps(x3, x1); a13 = _mm256_fmadd_ps(d13, d13, a13);
                __m256 d23 = _mm256_sub_ps(x3, x2); a23 = _mm256_fmadd_ps(d23, d23, a23);
            }
            sum_n2 += static_cast<double>(hsum256(an));
            dst[t * 6 + 0] = hsum256(a01);
            dst[t * 6 + 1] = hsum256(a02);
            dst[t * 6 + 2] = hsum256(a03);
            dst[t * 6 + 3] = hsum256(a12);
            dst[t * 6 + 4] = hsum256(a13);
            dst[t * 6 + 5] = hsum256(a23);
        }
        out_norm2[(l * H + h) * 2 + kind] = static_cast<float>(sum_n2 / static_cast<double>(4 * N));
    }
}

// 2. Per-(L,H) Head-A1 root selector WITH mandatory Attention Sink (first `sink_tokens`) + Recent protection
void head_a1_roots_sink_omp(
    const uint8_t* eligible_lh,  // [L, H, N] uint8 (1 if token still live/eligible, 0 if dead)
    const float* score_lh,       // [L, H, N] float32 (sort score: peak or mass)
    const double* cov_cum_lh,    // [L, H, N] float64 (cumulative attention mass)
    int L,
    int H,
    int N,
    int recent,
    int sink_tokens,
    double tau,
    uint8_t* roots_out,          // [L, H, N] uint8
    int num_threads
) {
    const int rec_start = std::max(0, N - recent);
    const int sink_end = std::min(N, std::max(0, sink_tokens));

    omp_set_num_threads(num_threads);
    #pragma omp parallel for schedule(static)
    for (int lh = 0; lh < L * H; ++lh) {
        const uint8_t* el = eligible_lh + static_cast<int64_t>(lh) * N;
        const float* sc = score_lh + static_cast<int64_t>(lh) * N;
        const double* cv = cov_cum_lh + static_cast<int64_t>(lh) * N;
        uint8_t* rt = roots_out + static_cast<int64_t>(lh) * N;

        double total = 0.0;
        double cur = 0.0;
        std::vector<int> cands;
        cands.reserve(N);

        for (int t = 0; t < N; ++t) {
            total += cv[t];
            if (el[t]) {
                if (t < sink_end || t >= rec_start) {
                    rt[t] = 1;
                    cur += cv[t];
                } else {
                    rt[t] = 0;
                    cands.push_back(t);
                }
            } else {
                rt[t] = 0;
            }
        }
        const double target = tau * total;
        if (cur < target && !cands.empty()) {
            std::sort(cands.begin(), cands.end(), [&](int a, int b) {
                if (sc[a] != sc[b]) return sc[a] > sc[b];
                return a < b;
            });
            for (int t : cands) {
                rt[t] = 1;
                cur += cv[t];
                if (cur >= target) break;
            }
        }
    }
}

// 3. Exact Global Bell(4)=15 Loop-Cluster Centroid Allocator (Parallel Binary Search on Marginal Gain!)
// d6       : [G, 6] float32 (unnormalized pairwise squared L2)
// w4       : [G, 4] float32 (per-loop attention weights for each group g)
// scale_g  : [G] float32    (head-level output-perturbation scale: q2/d^2 for K, 1/v2 for V; or pass per-group!)
// cur_pid  : [G] uint8      (current resident partition 0..14; 14 at prefill)
// live     : [G] uint8      (1 if live, 0 if dead)
// out_pid  : [G] uint8      (winning partition 0..14, or 255 if dead)
int solve_centroid_15part_omp(
    const float* d6,
    const float* w4,
    const float* scale_lhk,  // [L*H*2] float32 (each group g belongs to slice g / N)
    const uint8_t* cur_pid,
    const uint8_t* live,
    int64_t G,
    int64_t N,
    int64_t free_extra,
    uint8_t* out_pid,
    int num_threads
) {
    const uint16_t* coarsen_masks = get_coarsen_masks();
    std::vector<GroupHull> hulls(G);
    float global_max_slope = 0.0f;
    int64_t max_possible_extra = 0;

    omp_set_num_threads(num_threads);
    #pragma omp parallel for reduction(max:global_max_slope) reduction(+:max_possible_extra) schedule(static)
    for (int64_t g = 0; g < G; ++g) {
        if (!live[g]) {
            hulls[g].base_k = 0;
            hulls[g].base_p = 255;
            hulls[g].n_segs = 0;
            out_pid[g] = 255;
            continue;
        }
        const float* dg = d6 + g * 6;
        const float* wg = w4 + g * 4;
        const float sc = scale_lhk[g / N];
        const uint8_t cp = cur_pid[g] < NUM_PARTS ? cur_pid[g] : 14;
        const uint16_t cmask = coarsen_masks[cp];

        // Ensure tiny floor so zero-mass loops still have valid centroid weights
        float wsum = wg[0] + wg[1] + wg[2] + wg[3];
        float wf[4];
        if (wsum <= 1e-18f) {
            wf[0] = wf[1] = wf[2] = wf[3] = 0.25f;
        } else {
            float fl = wsum * 1e-6f;
            wf[0] = wg[0] + fl;
            wf[1] = wg[1] + fl;
            wf[2] = wg[2] + fl;
            wf[3] = wg[3] + fl;
        }

        float best_e[5] = {1e38f, 1e38f, 1e38f, 1e38f, 1e38f};
        uint8_t best_p[5] = {255, 255, 255, 255, 255};
        for (int p = 0; p < NUM_PARTS; ++p) {
            if (!(cmask & (1u << p))) continue;
            float err = (p == 14) ? 0.0f : (partition_err(p, wf, dg) * sc);
            int k = PART_K[p];
            if (err < best_e[k]) {
                best_e[k] = err;
                best_p[k] = static_cast<uint8_t>(p);
            }
        }
        GroupHull gh = build_group_hull(best_e, best_p);
        hulls[g] = gh;
        if (gh.n_segs > 0) {
            if (gh.segs[0].slope > global_max_slope) global_max_slope = gh.segs[0].slope;
            max_possible_extra += static_cast<int64_t>(gh.segs[gh.n_segs - 1].k_hi - gh.base_k);
        }
    }

    if (free_extra <= 0 || max_possible_extra == 0 || global_max_slope <= 0.0f) {
        #pragma omp parallel for schedule(static)
        for (int64_t g = 0; g < G; ++g) {
            out_pid[g] = hulls[g].base_p;
        }
        return 0;
    }

    if (free_extra >= max_possible_extra) {
        #pragma omp parallel for schedule(static)
        for (int64_t g = 0; g < G; ++g) {
            const auto& gh = hulls[g];
            out_pid[g] = (gh.n_segs > 0) ? gh.segs[gh.n_segs - 1].p_hi : gh.base_p;
        }
        return 0;
    }

    // Parallel exact binary search on marginal gain threshold lambda (36 iterations -> fp32 exact!)
    double lo = 0.0;
    double hi = static_cast<double>(global_max_slope) * 1.0001;
    for (int iter = 0; iter < 36; ++iter) {
        double mid = 0.5 * (lo + hi);
        int64_t used = 0;
        #pragma omp parallel for reduction(+:used) schedule(static)
        for (int64_t g = 0; g < G; ++g) {
            const auto& gh = hulls[g];
            int k = gh.base_k;
            for (int s = 0; s < gh.n_segs; ++s) {
                if (static_cast<double>(gh.segs[s].slope) > mid) {
                    k = gh.segs[s].k_hi;
                } else {
                    break;
                }
            }
            used += static_cast<int64_t>(k - gh.base_k);
        }
        if (used > free_extra) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    // First pass: take all segments with slope > hi (strictly <= free_extra!)
    int64_t used_strict = 0;
    std::vector<int64_t> tie_groups;
    #pragma omp parallel for reduction(+:used_strict) schedule(static)
    for (int64_t g = 0; g < G; ++g) {
        const auto& gh = hulls[g];
        uint8_t pid = gh.base_p;
        int k = gh.base_k;
        for (int s = 0; s < gh.n_segs; ++s) {
            if (static_cast<double>(gh.segs[s].slope) > hi) {
                pid = gh.segs[s].p_hi;
                k = gh.segs[s].k_hi;
            } else {
                break;
            }
        }
        out_pid[g] = pid;
        used_strict += static_cast<int64_t>(k - gh.base_k);
    }

    // Deterministic tie-breaking for segments with slope in [lo, hi] up to exact remaining budget
    int64_t rem = free_extra - used_strict;
    if (rem > 0) {
        struct TieItem { float slope; int64_t g; uint8_t dk; uint8_t p_hi; };
        std::vector<TieItem> ties;
        const float eps_lo = static_cast<float>(lo * 0.999999);
        for (int64_t g = 0; g < G; ++g) {
            const auto& gh = hulls[g];
            for (int s = 0; s < gh.n_segs; ++s) {
                float sl = gh.segs[s].slope;
                if (sl <= static_cast<float>(hi) && sl >= eps_lo) {
                    uint8_t cur_k = (out_pid[g] < NUM_PARTS) ? PART_K[out_pid[g]] : 0;
                    if (gh.segs[s].k_hi > cur_k) {
                        ties.push_back(TieItem{sl, g, static_cast<uint8_t>(gh.segs[s].k_hi - cur_k), gh.segs[s].p_hi});
                    }
                    break;
                }
            }
        }
        std::sort(ties.begin(), ties.end(), [](const TieItem& a, const TieItem& b) {
            if (a.slope != b.slope) return a.slope > b.slope;
            return a.g < b.g;
        });
        for (const auto& ti : ties) {
            if (rem < ti.dk) continue;
            out_pid[ti.g] = ti.p_hi;
            rem -= ti.dk;
            if (rem == 0) break;
        }
    }
    return 0;
}

// 4. Materialize weighted BF16 centroid vectors from pinned_kv [L, 2, 4, 16, N_stride, 128]
//    into flat vec_out [total_vecs, 128] bf16 and fill own_slots [L, 16, 2, N, 4] int32 with slot_ids!
//    slot_ids: [total_vecs] int32 (popped from FreeSlotPool)
//    slice_offsets: [L*16*2 + 1] int64 (exclusive prefix sums of vector counts per (l, h, kind))
void materialize_centroids_pinned_omp(
    const uint16_t* pinned_kv,
    const uint8_t* out_pid,     // [L, 16, 2, N]
    const float* w4,            // [L, 16, 2, N, 4]
    const int32_t* slot_ids,    // [total_vecs]
    const int64_t* slice_offs,  // [L*16*2] starting index in vec_out/slot_ids per (l, h, kind)
    uint16_t* vec_out,          // [total_vecs, 128] bf16
    int32_t* own_slots,         // [L, 16, 2, N, 4] int32 (initialized to -1 for dead tokens)
    int L,
    int64_t N,
    int64_t N_stride,
    int num_threads
) {
    constexpr int H = 16;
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

        const uint16_t* kv_base = pinned_kv + l * stride_l + kind * stride_k + h * stride_h;
        const uint8_t* pids = out_pid + static_cast<int64_t>(lhk) * N;
        const float* ws = w4 + static_cast<int64_t>(lhk) * N * 4;
        int32_t* os = own_slots + static_cast<int64_t>(lhk) * N * 4;
        int64_t out_i = slice_offs[lhk];

        for (int64_t t = 0; t < N; ++t) {
            uint8_t pid = pids[t];
            if (pid >= NUM_PARTS) {
                os[t * 4 + 0] = -1; os[t * 4 + 1] = -1; os[t * 4 + 2] = -1; os[t * 4 + 3] = -1;
                continue;
            }
            const float* wt = ws + t * 4;
            float wsum = wt[0] + wt[1] + wt[2] + wt[3];
            float wf[4];
            if (wsum <= 1e-18f) { wf[0] = wf[1] = wf[2] = wf[3] = 0.25f; }
            else {
                float fl = wsum * 1e-6f;
                wf[0] = wt[0] + fl; wf[1] = wt[1] + fl; wf[2] = wt[2] + fl; wf[3] = wt[3] + fl;
            }

            int k = PART_K[pid];
            for (int c = 0; c < k; ++c) {
                uint8_t cmask = PART_CLUSTERS[pid][c];
                int32_t sid = slot_ids[out_i];
                uint16_t* dst = vec_out + out_i * D;
                out_i++;

                if ((cmask & (cmask - 1)) == 0) {
                    // Singleton cluster: direct 256B memcpy!
                    int r = __builtin_ctz(cmask);
                    std::memcpy(dst, kv_base + r * stride_r + t * D, D * sizeof(uint16_t));
                    os[t * 4 + r] = sid;
                } else {
                    // Weighted centroid in FP32 AVX2 -> BF16 RNE
                    float Wc = 0.0f;
                    int loops[4], nl = 0;
                    for (int r = 0; r < 4; ++r) {
                        if (cmask & (1u << r)) {
                            loops[nl++] = r;
                            Wc += wf[r];
                            os[t * 4 + r] = sid;
                        }
                    }
                    const float invW = 1.0f / Wc;
                    for (int d = 0; d < D; d += 8) {
                        __m256 acc = _mm256_setzero_ps();
                        for (int j = 0; j < nl; ++j) {
                            int r = loops[j];
                            __m256 xv = bf16x8_to_fp32(kv_base + r * stride_r + t * D + d);
                            acc = _mm256_fmadd_ps(xv, _mm256_set1_ps(wf[r] * invW), acc);
                        }
                        fp32x8_to_bf16_rne(acc, dst + d);
                    }
                }
            }
        }
    }
}

// 5. Build compact live-only GPU routing tables directly from own_slots [L, H, 2, N, 4]
//    (every live token has valid slot_id in own_slots[l, h, kind, t, r] for all r=0..3!)
void build_direct_head_routes_omp(
    const uint8_t* out_pid,     // [L, H, 2, N] (token live iff out_pid[l, h, 0, t] < 15)
    const int32_t* own_slots,   // [L, H, 2, N, 4]
    const float* peak_lh,       // [L, H, N]
    int L,
    int H,
    int N,
    int32_t* nls_out,           // [L, H]
    int32_t* rk_out,            // [L, 4, H, max_nl]
    int32_t* rv_out,            // [L, 4, H, max_nl]
    float* pk_out,              // [L, H, max_nl]
    int32_t* live_pos_out,      // [L, H, max_nl]
    int max_nl,
    int num_threads
) {
    omp_set_num_threads(num_threads);
    #pragma omp parallel for schedule(static)
    for (int lh = 0; lh < L * H; ++lh) {
        const int l = lh / H;
        const int h = lh % H;
        const uint8_t* pid_k = out_pid + (static_cast<int64_t>(lh) * 2 + 0) * N;
        const int32_t* os_k = own_slots + (static_cast<int64_t>(lh) * 2 + 0) * N * 4;
        const int32_t* os_v = own_slots + (static_cast<int64_t>(lh) * 2 + 1) * N * 4;
        const float* pk_src = peak_lh + static_cast<int64_t>(lh) * N;

        int32_t* lp_dst = live_pos_out + static_cast<int64_t>(lh) * max_nl;
        float* pk_dst = pk_out + static_cast<int64_t>(lh) * max_nl;

        int pos = 0;
        for (int t = 0; t < N; ++t) {
            if (pid_k[t] < NUM_PARTS) {
                lp_dst[pos] = t;
                pk_dst[pos] = pk_src[t];
                for (int r = 0; r < 4; ++r) {
                    int64_t dst_off = ((static_cast<int64_t>(l) * 4 + r) * H + h) * max_nl + pos;
                    rk_out[dst_off] = os_k[t * 4 + r];
                    rv_out[dst_off] = os_v[t * 4 + r];
                }
                pos++;
            }
        }
        nls_out[lh] = pos;
    }
}

// 6. Exact Global Anchored 8-Mask Path-Directed Allocator (Per-Head Coherent Anchor a_{l,h} in {0,1,2,3}!)
//    Supports:
//      - anchor = 3: rightward 0->1->2->3 (exact v1 routing!)
//      - anchor = 2: convergent 0->1->2<-3
//      - anchor = 1: convergent 0->1<-2<-3
//      - anchor = 0: leftward  0<-1<-2<-3
//      - Per-head adaptive anchor_lh[l, h] in {0,1,2,3} preserving 100% cross-token Key coherence per head!
//    d6_scaled: [L, H, 2, N, 6] float32 (already scaled by head_norm or tok_norm AND attention mass w!)
//    avail    : [L, H, 2, N] uint8 (resident bitmask; 15 at prefill)
//    live     : [L, H, 2, N] uint8 (1 if live, 0 if dead)
//    anchor_lh: [L, H] uint8 (coherent anchor per (l, h) head, in {0,1,2,3})
//    l3_boost : float (optional extra weight on loop-3 error when loop 3 is routed to another loop)
//    out_mask : [L, H, 2, N] uint8 (winning 4-bit mask, or 0 if dead)
int solve_anchored_8masks_omp(
    const float* d6_scaled,
    const uint8_t* avail,
    const uint8_t* live,
    const uint8_t* anchor_lhk,  // [L, H, 2] uint8 in {0,1,2,3} (independent K/V per head!)
    int L,
    int H,
    int64_t N,
    int64_t free_extra,
    float l3_boost,
    int metric_nearest,         // 0 = path-directed toward anchor; 1 = metric-optimal argmin_{j in m} d(r,j)
    uint8_t* out_mask,
    int num_threads
) {
    // Pair index table for unordered pair (i, j), i != j:
    // (0,1)->0, (0,2)->1, (0,3)->2, (1,2)->3, (1,3)->4, (2,3)->5
    static constexpr int8_t PAIR_IDX[4][4] = {
        {-1,  0,  1,  2},
        { 0, -1,  3,  4},
        { 1,  3, -1,  5},
        { 2,  4,  5, -1},
    };
    // Precompute legal 8 masks + routing destination for each (anchor, idx_0..7, loop r)
    static uint8_t LEGAL_MASKS[4][8];
    static uint8_t MASK_POP[16];
    static int8_t ROUTE_PAIR[4][8][4]; // pair index for loop r -> dst(r), or -1 if r in mask
    static bool init_done = false;
    if (!init_done) {
        for (int m = 0; m < 16; ++m) MASK_POP[m] = static_cast<uint8_t>(__builtin_popcount(m));
        for (int a = 0; a < 4; ++a) {
            int cnt = 0;
            for (int m = 1; m < 16; ++m) {
                if (!(m & (1 << a))) continue;
                LEGAL_MASKS[a][cnt] = static_cast<uint8_t>(m);
                for (int r = 0; r < 4; ++r) {
                    if (m & (1 << r)) {
                        ROUTE_PAIR[a][cnt][r] = -1;
                    } else if (r < a) {
                        int dst = a;
                        for (int j = r + 1; j <= a; ++j) {
                            if (m & (1 << j)) { dst = j; break; }
                        }
                        ROUTE_PAIR[a][cnt][r] = PAIR_IDX[r][dst];
                    } else {
                        int dst = a;
                        for (int j = r - 1; j >= a; --j) {
                            if (m & (1 << j)) { dst = j; break; }
                        }
                        ROUTE_PAIR[a][cnt][r] = PAIR_IDX[r][dst];
                    }
                }
                cnt++;
            }
        }
        init_done = true;
    }

    const int64_t G = static_cast<int64_t>(L) * H * 2 * N;
    std::vector<GroupHull> hulls(G);
    float global_max_slope = 0.0f;
    int64_t max_possible_extra = 0;

    omp_set_num_threads(num_threads);
    #pragma omp parallel for reduction(max:global_max_slope) reduction(+:max_possible_extra) schedule(static)
    for (int64_t g = 0; g < G; ++g) {
        if (!live[g]) {
            hulls[g].base_k = 0;
            hulls[g].base_p = 0;
            hulls[g].n_segs = 0;
            out_mask[g] = 0;
            continue;
        }
        const int64_t lhk = g / N;
        const int a = static_cast<int>(anchor_lhk[lhk]);
        const uint8_t av = avail[g];
        const float* c = d6_scaled + g * 6;

        float best_e[5] = {1e38f, 1e38f, 1e38f, 1e38f, 1e38f};
        uint8_t best_m[5] = {255, 255, 255, 255, 255};
        for (int mi = 0; mi < 8; ++mi) {
            uint8_t m = LEGAL_MASKS[a][mi];
            if ((av & m) != m) continue;
            float err = 0.0f;
            if (!metric_nearest) {
                for (int r = 0; r < 4; ++r) {
                    int8_t pi = ROUTE_PAIR[a][mi][r];
                    if (pi >= 0) {
                        err += (r == 3) ? (c[pi] * l3_boost) : c[pi];
                    }
                }
            } else {
                for (int r = 0; r < 4; ++r) {
                    if (m & (1 << r)) continue;
                    float best_r = 1e38f;
                    for (int j = 0; j < 4; ++j) {
                        if (m & (1 << j)) {
                            float dij = c[PAIR_IDX[r][j]];
                            if (dij < best_r) best_r = dij;
                        }
                    }
                    err += (r == 3) ? (best_r * l3_boost) : best_r;
                }
            }
            int k = MASK_POP[m];
            if (err < best_e[k]) {
                best_e[k] = err;
                best_m[k] = m;
            }
        }
        // Build lower convex hull over k in 1..4 (note best_m[k] <= 15; reuse build_group_hull with sentinel 255!)
        GroupHull gh;
        gh.n_segs = 0;
        int ks[4], hm = 0, m_cnt = 0;
        float es[4], he[4];
        uint8_t ps[4], hp[4];
        int hk[4];
        for (int k = 1; k <= 4; ++k) {
            if (best_m[k] <= 15) {
                ks[m_cnt] = k; es[m_cnt] = best_e[k]; ps[m_cnt] = best_m[k]; m_cnt++;
            }
        }
        if (m_cnt == 0) {
            gh.base_k = 0; gh.base_p = 0;
        } else {
            for (int i = 0; i < m_cnt; ++i) {
                if (hm > 0 && es[i] >= he[hm - 1] - 1e-18f) continue;
                while (hm >= 2) {
                    float s1 = (he[hm - 2] - he[hm - 1]) / static_cast<float>(hk[hm - 1] - hk[hm - 2]);
                    float s2 = (he[hm - 1] - es[i]) / static_cast<float>(ks[i] - hk[hm - 1]);
                    if (s2 >= s1 - 1e-12f) hm--; else break;
                }
                hk[hm] = ks[i]; he[hm] = es[i]; hp[hm] = ps[i]; hm++;
            }
            gh.base_k = static_cast<uint8_t>(hk[0]);
            gh.base_p = hp[0];
            for (int i = 0; i + 1 < hm; ++i) {
                float slope = (he[i] - he[i + 1]) / static_cast<float>(hk[i + 1] - hk[i]);
                if (slope > 0.0f) {
                    gh.segs[gh.n_segs++] = HullSeg{
                        slope, static_cast<uint8_t>(hk[i]), static_cast<uint8_t>(hk[i + 1]), hp[i], hp[i + 1]
                    };
                }
            }
        }
        hulls[g] = gh;
        if (gh.n_segs > 0) {
            if (gh.segs[0].slope > global_max_slope) global_max_slope = gh.segs[0].slope;
            max_possible_extra += static_cast<int64_t>(gh.segs[gh.n_segs - 1].k_hi - gh.base_k);
        }
    }

    if (free_extra <= 0 || max_possible_extra == 0 || global_max_slope <= 0.0f) {
        #pragma omp parallel for schedule(static)
        for (int64_t g = 0; g < G; ++g) out_mask[g] = hulls[g].base_p;
        return 0;
    }
    if (free_extra >= max_possible_extra) {
        #pragma omp parallel for schedule(static)
        for (int64_t g = 0; g < G; ++g) {
            const auto& gh = hulls[g];
            out_mask[g] = (gh.n_segs > 0) ? gh.segs[gh.n_segs - 1].p_hi : gh.base_p;
        }
        return 0;
    }

    double lo = 0.0;
    double hi = static_cast<double>(global_max_slope) * 1.0001;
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
        uint8_t m = gh.base_p;
        int k = gh.base_k;
        for (int s = 0; s < gh.n_segs; ++s) {
            if (static_cast<double>(gh.segs[s].slope) > hi) {
                m = gh.segs[s].p_hi; k = gh.segs[s].k_hi;
            } else break;
        }
        out_mask[g] = m;
        used_strict += static_cast<int64_t>(k - gh.base_k);
    }

    int64_t rem = free_extra - used_strict;
    if (rem > 0) {
        struct TieItem { float slope; int64_t g; uint8_t dk; uint8_t m_hi; };
        std::vector<TieItem> ties;
        const float eps_lo = static_cast<float>(lo * 0.999999);
        for (int64_t g = 0; g < G; ++g) {
            const auto& gh = hulls[g];
            for (int s = 0; s < gh.n_segs; ++s) {
                float sl = gh.segs[s].slope;
                if (sl <= static_cast<float>(hi) && sl >= eps_lo) {
                    uint8_t cur_k = MASK_POP[out_mask[g]];
                    if (gh.segs[s].k_hi > cur_k) {
                        ties.push_back(TieItem{sl, g, static_cast<uint8_t>(gh.segs[s].k_hi - cur_k), gh.segs[s].p_hi});
                    }
                    break;
                }
            }
        }
        std::sort(ties.begin(), ties.end(), [](const TieItem& a, const TieItem& b) {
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

// 7. Build compact live-only GPU routing tables directly from anchored chosen masks + own_raw [L, H, 2, N, 4]
//    Supports independent K/V per-head anchor_lhk[L, H, 2] AND optional metric_nearest routing using d6!
void build_anchored_head_routes_omp(
    const uint8_t* chosen,      // [L, H, 2, N] (token live iff chosen[l, h, 0, t] != 0)
    const int32_t* own_raw,     // [L, H, 2, N, 4] (-1 where bit not set)
    const uint8_t* anchor_lhk,  // [L, H, 2] in {0,1,2,3}
    const float* d6,            // [L, H, 2, N, 6] (used only if metric_nearest != 0, else may be nullptr)
    const float* peak_lh,       // [L, H, N]
    int L,
    int H,
    int N,
    int metric_nearest,
    int32_t* nls_out,           // [L, H]
    int32_t* rk_out,            // [L, 4, H, max_nl]
    int32_t* rv_out,            // [L, 4, H, max_nl]
    float* pk_out,              // [L, H, max_nl]
    int32_t* live_pos_out,      // [L, H, max_nl]
    int max_nl,
    int num_threads
) {
    static constexpr int8_t PAIR_IDX[4][4] = {
        {-1,  0,  1,  2},
        { 0, -1,  3,  4},
        { 1,  3, -1,  5},
        { 2,  4,  5, -1},
    };
    omp_set_num_threads(num_threads);
    #pragma omp parallel for schedule(static)
    for (int lh = 0; lh < L * H; ++lh) {
        const int l = lh / H;
        const int h = lh % H;
        const int ak = static_cast<int>(anchor_lhk[lh * 2 + 0]);
        const int av = static_cast<int>(anchor_lhk[lh * 2 + 1]);
        const uint8_t* ch_k = chosen + (static_cast<int64_t>(lh) * 2 + 0) * N;
        const int32_t* os_k = own_raw + (static_cast<int64_t>(lh) * 2 + 0) * N * 4;
        const int32_t* os_v = own_raw + (static_cast<int64_t>(lh) * 2 + 1) * N * 4;
        const float* d6_k = d6 ? (d6 + (static_cast<int64_t>(lh) * 2 + 0) * N * 6) : nullptr;
        const float* d6_v = d6 ? (d6 + (static_cast<int64_t>(lh) * 2 + 1) * N * 6) : nullptr;
        const float* pk_src = peak_lh + static_cast<int64_t>(lh) * N;

        int32_t* lp_dst = live_pos_out + static_cast<int64_t>(lh) * max_nl;
        float* pk_dst = pk_out + static_cast<int64_t>(lh) * max_nl;

        auto fill4 = [&](int32_t out4[4], const int32_t src4[4], int a, const float* dt) {
            for (int r = 0; r < 4; ++r) out4[r] = src4[r];
            if (!metric_nearest) {
                for (int r = a - 1; r >= 0; --r) if (out4[r] < 0) out4[r] = out4[r + 1];
                for (int r = a + 1; r < 4; ++r) if (out4[r] < 0) out4[r] = out4[r - 1];
            } else {
                for (int r = 0; r < 4; ++r) {
                    if (out4[r] >= 0) continue;
                    int best_j = a;
                    float best_d = 1e38f;
                    for (int j = 0; j < 4; ++j) {
                        if (src4[j] >= 0) {
                            float dij = dt[PAIR_IDX[r][j]];
                            if (dij < best_d) { best_d = dij; best_j = j; }
                        }
                    }
                    out4[r] = src4[best_j];
                }
            }
        };

        int pos = 0;
        for (int t = 0; t < N; ++t) {
            if (ch_k[t] != 0) {
                lp_dst[pos] = t;
                pk_dst[pos] = pk_src[t];
                int32_t rk4[4], rv4[4];
                fill4(rk4, os_k + t * 4, ak, d6_k ? (d6_k + t * 6) : nullptr);
                fill4(rv4, os_v + t * 4, av, d6_v ? (d6_v + t * 6) : nullptr);
                for (int r = 0; r < 4; ++r) {
                    int64_t dst_off = ((static_cast<int64_t>(l) * 4 + r) * H + h) * max_nl + pos;
                    rk_out[dst_off] = rk4[r];
                    rv_out[dst_off] = rv4[r];
                }
                pos++;
            }
        }
        nls_out[lh] = pos;
    }
}

// 8. Materialize exact BF16 anchored vectors from pinned_kv [L, 2, 4, 16, N_stride, 128]
//    into flat vec_out [total_vecs, 128] bf16 and fill own_raw [L, 16, 2, N, 4] int32!
void materialize_anchored_pinned_omp(
    const uint16_t* pinned_kv,
    const uint8_t* chosen,      // [L, 16, 2, N] uint8
    const int32_t* slot_ids,    // [total_vecs]
    const int64_t* slice_offs,  // [L*16*2]
    uint16_t* vec_out,          // [total_vecs, 128] bf16
    int32_t* own_raw,           // [L, 16, 2, N, 4] int32
    int L,
    int64_t N,
    int64_t N_stride,
    int num_threads
) {
    constexpr int H = 16;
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

        const uint16_t* kv_base = pinned_kv + l * stride_l + kind * stride_k + h * stride_h;
        const uint8_t* ch = chosen + static_cast<int64_t>(lhk) * N;
        int32_t* os = own_raw + static_cast<int64_t>(lhk) * N * 4;
        int64_t out_i = slice_offs[lhk];

        for (int64_t t = 0; t < N; ++t) {
            uint8_t m = ch[t];
            for (int r = 0; r < 4; ++r) {
                if (m & (1u << r)) {
                    os[t * 4 + r] = slot_ids[out_i];
                    std::memcpy(vec_out + out_i * D, kv_base + r * stride_r + t * D, D * sizeof(uint16_t));
                    out_i++;
                } else {
                    os[t * 4 + r] = -1;
                }
            }
        }
    }
}

// 9. Head-A2KV v3: Zero-Allocation Per-Loop Coherent Anchor Selector (with Bipartite Layer-0 Dual Anchor!)
//    d6        : [L, H, 2, N, 6] float32 (unnormalized pairwise squared L2)
//    scale_lhk : [L, H, 2] float32 (k_scale / head_norm for K, 1.0 / head_norm for V)
//    w_lhn4    : [L, H, N, 4] float32 (per-loop attention weights)
//    mode      : 0=R3 (a=3), 1=R2 (a=2), 2=kv_ha23 (a in {2,3}, L0 dual in {1,2,3}), 3=kv_ha123 (a in {1,2,3})
//    l0_dual   : 1 = Layer 0 keeps mandatory {0, a} (a in {1,2,3} minimizes min(d(r,0), d(r,a)))
//    out_anc   : [L, H, 2] uint8
void select_anchors_v3_omp(
    const float* d6,
    const float* scale_lhk,
    const float* w_lhn4,
    int L,
    int H,
    int64_t N,
    int mode,
    int l0_dual,
    float l3_boost,
    uint8_t* out_anc,
    int num_threads
) {
    static constexpr int8_t PAIR_IDX[4][4] = {
        {-1,  0,  1,  2},
        { 0, -1,  3,  4},
        { 1,  3, -1,  5},
        { 2,  4,  5, -1},
    };
    omp_set_num_threads(num_threads);
    #pragma omp parallel for schedule(static)
    for (int lhk = 0; lhk < L * H * 2; ++lhk) {
        const int l = lhk / (H * 2);
        const int rem = lhk % (H * 2);
        const int h = rem / 2;
        const bool is_l0d = (l == 0 && l0_dual != 0);

        if (mode == 0 && !is_l0d) { out_anc[lhk] = 3; continue; }
        if (mode == 1 && !is_l0d) { out_anc[lhk] = 2; continue; }

        int cands[4];
        int nc = 0;
        if (is_l0d) {
            if (mode == 0) { cands[0] = 3; nc = 1; }
            else if (mode == 1) { cands[0] = 2; nc = 1; }
            else { cands[0] = 1; cands[1] = 2; cands[2] = 3; nc = 3; }
        } else if (mode == 2) {
            cands[0] = 2; cands[1] = 3; nc = 2;
        } else {
            cands[0] = 1; cands[1] = 2; cands[2] = 3; nc = 3;
        }

        const float* d_base = d6 + static_cast<int64_t>(lhk) * N * 6;
        const float* w_base = w_lhn4 + static_cast<int64_t>(l * H + h) * N * 4;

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
                    float wr = (r == 3) ? (wt[r] * l3_boost) : wt[r];
                    err += static_cast<double>(wr) * static_cast<double>(dr);
                }
            }
            if (err < best_e) {
                best_e = err;
                best_a = static_cast<uint8_t>(a);
            }
        }
        out_anc[lhk] = best_a;
    }
    (void)scale_lhk;
}

// 10. Head-A2KV v3: Exact Per-Loop Weighted Convex-Hull Allocator with Bipartite Layer-0 Dual Anchor!
//     Zero extra [L, H, 2, N, 6] scaling copy in Python: fuses scale_lhk * w_lhn4 * d6 directly!
//     Enforces exact global total_budget_vecs across heterogeneous base_k (L0 base_k=2, L1..23 base_k=1).
int solve_anchored_v3_omp(
    const float* d6,            // [L, H, 2, N, 6] float32 (unnormalized pairwise squared L2)
    const float* scale_lhk,     // [L, H, 2] float32 (k_scale/head_norm for K, 1/head_norm for V)
    const float* w_lhn4,        // [L, H, N, 4] float32 (exact per-loop attention weights)
    const uint8_t* avail,       // [L, H, 2, N] uint8 (resident bitmask; 15 at prefill)
    const uint8_t* live,        // [L, H, 2, N] uint8 (1 if live, 0 if dead)
    const uint8_t* anchor_lhk,  // [L, H, 2] uint8 in {0,1,2,3} (in {1,2,3} for l==0 when l0_dual)
    int L,
    int H,
    int64_t N,
    int64_t total_budget_vecs,
    int l0_dual,                // 1 = mandatory {0, a} dual anchor on Layer 0 (4 legal masks, base_k=2)
    float l3_boost,
    int metric_nearest,
    uint8_t* out_mask,          // [L, H, 2, N] uint8
    int num_threads
) {
    static constexpr int8_t PAIR_IDX[4][4] = {
        {-1,  0,  1,  2},
        { 0, -1,  3,  4},
        { 1,  3, -1,  5},
        { 2,  4,  5, -1},
    };
    static uint8_t LEGAL_1[4][8];
    static uint8_t LEGAL_0A[4][4];
    static uint8_t MASK_POP[16];
    static int8_t ROUTE_PAIR[4][8][4];
    static bool init_v3 = false;
    if (!init_v3) {
        for (int m = 0; m < 16; ++m) MASK_POP[m] = static_cast<uint8_t>(__builtin_popcount(m));
        for (int a = 0; a < 4; ++a) {
            int c1 = 0, c0 = 0;
            for (int m = 1; m < 16; ++m) {
                if (!(m & (1 << a))) continue;
                LEGAL_1[a][c1] = static_cast<uint8_t>(m);
                for (int r = 0; r < 4; ++r) {
                    if (m & (1 << r)) {
                        ROUTE_PAIR[a][c1][r] = -1;
                    } else if (r < a) {
                        int dst = a;
                        for (int j = r + 1; j <= a; ++j) if (m & (1 << j)) { dst = j; break; }
                        ROUTE_PAIR[a][c1][r] = PAIR_IDX[r][dst];
                    } else {
                        int dst = a;
                        for (int j = r - 1; j >= a; --j) if (m & (1 << j)) { dst = j; break; }
                        ROUTE_PAIR[a][c1][r] = PAIR_IDX[r][dst];
                    }
                }
                c1++;
                if ((m & 1) && a != 0) {
                    LEGAL_0A[a][c0++] = static_cast<uint8_t>(m);
                }
            }
        }
        init_v3 = true;
    }

    const int64_t G = static_cast<int64_t>(L) * H * 2 * N;
    std::vector<GroupHull> hulls(G);
    float global_max_slope = 0.0f;
    int64_t max_possible_extra = 0;
    int64_t total_base_k = 0;

    omp_set_num_threads(num_threads);
    #pragma omp parallel for reduction(max:global_max_slope) reduction(+:max_possible_extra,total_base_k) schedule(static)
    for (int64_t g = 0; g < G; ++g) {
        if (!live[g]) {
            hulls[g].base_k = 0;
            hulls[g].base_p = 0;
            hulls[g].n_segs = 0;
            out_mask[g] = 0;
            continue;
        }
        const int64_t lhk = g / N;
        const int64_t t = g % N;
        const int l = static_cast<int>(lhk / (H * 2));
        const int h = static_cast<int>((lhk % (H * 2)) / 2);
        const int a = static_cast<int>(anchor_lhk[lhk]);
        const uint8_t av = avail[g];
        const float sc = scale_lhk[lhk];
        const float* dt = d6 + g * 6;
        const float* wt = w_lhn4 + (static_cast<int64_t>(l * H + h) * N + t) * 4;
        const bool is_l0d = (l == 0 && l0_dual != 0 && a != 0);

        float best_e[5] = {1e38f, 1e38f, 1e38f, 1e38f, 1e38f};
        uint8_t best_m[5] = {255, 255, 255, 255, 255};

        const int n_masks = is_l0d ? 4 : 8;
        const uint8_t* mlist = is_l0d ? LEGAL_0A[a] : LEGAL_1[a];

        for (int mi = 0; mi < n_masks; ++mi) {
            uint8_t m = mlist[mi];
            if ((av & m) != m) continue;
            float err = 0.0f;
            if (!metric_nearest && !is_l0d) {
                for (int r = 0; r < 4; ++r) {
                    int8_t pi = ROUTE_PAIR[a][mi][r];
                    if (pi >= 0) {
                        float wr = (r == 3) ? (wt[r] * l3_boost) : wt[r];
                        err += wr * dt[pi];
                    }
                }
            } else {
                for (int r = 0; r < 4; ++r) {
                    if (m & (1 << r)) continue;
                    float best_r = 1e38f;
                    for (int j = 0; j < 4; ++j) {
                        if (m & (1 << j)) {
                            float dij = dt[PAIR_IDX[r][j]];
                            if (dij < best_r) best_r = dij;
                        }
                    }
                    float wr = (r == 3) ? (wt[r] * l3_boost) : wt[r];
                    err += wr * best_r;
                }
            }
            err *= sc;
            int k = MASK_POP[m];
            if (err < best_e[k]) {
                best_e[k] = err;
                best_m[k] = m;
            }
        }

        // Defensive fallback if resident mask av lacked dual bit
        GroupHull gh;
        gh.n_segs = 0;
        int ks[4], hm = 0, m_cnt = 0;
        float es[4], he[4];
        uint8_t ps[4], hp[4];
        int hk[4];
        for (int k = 1; k <= 4; ++k) {
            if (best_m[k] <= 15) {
                ks[m_cnt] = k; es[m_cnt] = best_e[k]; ps[m_cnt] = best_m[k]; m_cnt++;
            }
        }
        if (m_cnt == 0) {
            uint8_t fb = av ? av : static_cast<uint8_t>(1u << a);
            gh.base_k = MASK_POP[fb];
            gh.base_p = fb;
        } else {
            for (int i = 0; i < m_cnt; ++i) {
                if (hm > 0 && es[i] >= he[hm - 1] - 1e-18f) continue;
                while (hm >= 2) {
                    float s1 = (he[hm - 2] - he[hm - 1]) / static_cast<float>(hk[hm - 1] - hk[hm - 2]);
                    float s2 = (he[hm - 1] - es[i]) / static_cast<float>(ks[i] - hk[hm - 1]);
                    if (s2 >= s1 - 1e-12f) hm--; else break;
                }
                hk[hm] = ks[i]; he[hm] = es[i]; hp[hm] = ps[i]; hm++;
            }
            gh.base_k = static_cast<uint8_t>(hk[0]);
            gh.base_p = hp[0];
            for (int i = 0; i + 1 < hm; ++i) {
                float slope = (he[i] - he[i + 1]) / static_cast<float>(hk[i + 1] - hk[i]);
                if (slope > 0.0f) {
                    gh.segs[gh.n_segs++] = HullSeg{
                        slope, static_cast<uint8_t>(hk[i]), static_cast<uint8_t>(hk[i + 1]), hp[i], hp[i + 1]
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
        for (int64_t g = 0; g < G; ++g) out_mask[g] = hulls[g].base_p;
        return 0;
    }
    if (free_extra >= max_possible_extra) {
        #pragma omp parallel for schedule(static)
        for (int64_t g = 0; g < G; ++g) {
            const auto& gh = hulls[g];
            out_mask[g] = (gh.n_segs > 0) ? gh.segs[gh.n_segs - 1].p_hi : gh.base_p;
        }
        return 0;
    }

    double lo = 0.0;
    double hi = static_cast<double>(global_max_slope) * 1.0001;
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
        uint8_t m = gh.base_p;
        int k = gh.base_k;
        for (int s = 0; s < gh.n_segs; ++s) {
            if (static_cast<double>(gh.segs[s].slope) > hi) {
                m = gh.segs[s].p_hi; k = gh.segs[s].k_hi;
            } else break;
        }
        out_mask[g] = m;
        used_strict += static_cast<int64_t>(k - gh.base_k);
    }

    int64_t rem = free_extra - used_strict;
    if (rem > 0) {
        struct TieItem { float slope; int64_t g; uint8_t dk; uint8_t m_hi; };
        std::vector<TieItem> ties;
        const float eps_lo = static_cast<float>(lo * 0.999999);
        for (int64_t g = 0; g < G; ++g) {
            const auto& gh = hulls[g];
            for (int s = 0; s < gh.n_segs; ++s) {
                float sl = gh.segs[s].slope;
                if (sl <= static_cast<float>(hi) && sl >= eps_lo) {
                    uint8_t cur_k = MASK_POP[out_mask[g]];
                    if (gh.segs[s].k_hi > cur_k) {
                        ties.push_back(TieItem{sl, g, static_cast<uint8_t>(gh.segs[s].k_hi - cur_k), gh.segs[s].p_hi});
                    }
                    break;
                }
            }
        }
        std::sort(ties.begin(), ties.end(), [](const TieItem& a, const TieItem& b) {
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

// 11. Head-A2KV v3 PAIRED K-V: Select shared per-head coherent anchor a_{l,h} using joint distance (scK*dK + scV*dV)
void select_paired_anchors_v3_omp(
    const float* d6,            // [L, H, 2, N, 6] float32
    const float* scale_lhk,     // [L, H, 2] float32
    const float* w_lhn4,        // [L, H, N, 4] float32
    int L,
    int H,
    int64_t N,
    int mode,                   // 0=R3, 1=R2, 2=ha23, 3=ha123
    int l0_dual,
    float l3_boost,
    uint8_t* out_anc_lhk,       // [L, H, 2] uint8 (writes identical a to K and V!)
    int num_threads
) {
    static constexpr int8_t PAIR_IDX[4][4] = {
        {-1,  0,  1,  2},
        { 0, -1,  3,  4},
        { 1,  3, -1,  5},
        { 2,  4,  5, -1},
    };
    omp_set_num_threads(num_threads);
    #pragma omp parallel for schedule(static)
    for (int lh = 0; lh < L * H; ++lh) {
        const int l = lh / H;
        const bool is_l0d = (l == 0 && l0_dual != 0);

        if (mode == 0 && !is_l0d) { out_anc_lhk[lh * 2] = 3; out_anc_lhk[lh * 2 + 1] = 3; continue; }
        if (mode == 1 && !is_l0d) { out_anc_lhk[lh * 2] = 2; out_anc_lhk[lh * 2 + 1] = 2; continue; }

        int cands[4], nc = 0;
        if (is_l0d) {
            if (mode == 0) { cands[0] = 3; nc = 1; }
            else if (mode == 1) { cands[0] = 2; nc = 1; }
            else { cands[0] = 1; cands[1] = 2; cands[2] = 3; nc = 3; }
        } else if (mode == 2) {
            cands[0] = 2; cands[1] = 3; nc = 2;
        } else {
            cands[0] = 1; cands[1] = 2; cands[2] = 3; nc = 3;
        }

        const float scK = scale_lhk[lh * 2 + 0];
        const float scV = scale_lhk[lh * 2 + 1];
        const float* dK_base = d6 + static_cast<int64_t>(lh * 2 + 0) * N * 6;
        const float* dV_base = d6 + static_cast<int64_t>(lh * 2 + 1) * N * 6;
        const float* w_base = w_lhn4 + static_cast<int64_t>(lh) * N * 4;

        double best_e = 1e300;
        uint8_t best_a = static_cast<uint8_t>(cands[nc - 1]);
        for (int ci = 0; ci < nc; ++ci) {
            const int a = cands[ci];
            double err = 0.0;
            for (int64_t t = 0; t < N; ++t) {
                const float* dKt = dK_base + t * 6;
                const float* dVt = dV_base + t * 6;
                const float* wt = w_base + t * 4;
                for (int r = 0; r < 4; ++r) {
                    if (r == a) continue;
                    if (is_l0d && r == 0) continue;
                    int pi = PAIR_IDX[r][a];
                    float dr = scK * dKt[pi] + scV * dVt[pi];
                    if (is_l0d) {
                        int p0 = PAIR_IDX[r][0];
                        float d0 = scK * dKt[p0] + scV * dVt[p0];
                        if (d0 < dr) dr = d0;
                    }
                    float wr = (r == 3) ? (wt[r] * l3_boost) : wt[r];
                    err += static_cast<double>(wr) * static_cast<double>(dr);
                }
            }
            if (err < best_e) { best_e = err; best_a = static_cast<uint8_t>(a); }
        }
        out_anc_lhk[lh * 2 + 0] = best_a;
        out_anc_lhk[lh * 2 + 1] = best_a;
    }
}

// 12. Head-A2KV v3 PAIRED K-V: Exact Paired Convex-Hull Allocator (mask_K == mask_V, ZERO K-V Loop Desync!)
//     2x smaller G = L*H*N -> 2x faster! Guarantees every loop r reads (K_j, V_j) from the EXACT same loop j!
int solve_paired_v3_omp(
    const float* d6,            // [L, H, 2, N, 6] float32
    const float* scale_lhk,     // [L, H, 2] float32
    const float* w_lhn4,        // [L, H, N, 4] float32
    const uint8_t* avail,       // [L, H, 2, N] uint8
    const uint8_t* roots_lh,    // [L, H, N] uint8 (1 if live, 0 if dead)
    const uint8_t* anchor_lhk,  // [L, H, 2] uint8 (K and V identical)
    int L,
    int H,
    int64_t N,
    int64_t total_budget_vecs,
    int l0_dual,
    float l3_boost,
    int metric_nearest,
    uint8_t* out_mask,          // [L, H, 2, N] uint8 (writes identical winning mask to K and V!)
    int num_threads
) {
    static constexpr int8_t PAIR_IDX[4][4] = {
        {-1,  0,  1,  2},
        { 0, -1,  3,  4},
        { 1,  3, -1,  5},
        { 2,  4,  5, -1},
    };
    static uint8_t LEGAL_1[4][8];
    static uint8_t LEGAL_0A[4][4];
    static uint8_t MASK_POP[16];
    static int8_t ROUTE_PAIR[4][8][4];
    static bool init_p3 = false;
    if (!init_p3) {
        for (int m = 0; m < 16; ++m) MASK_POP[m] = static_cast<uint8_t>(__builtin_popcount(m));
        for (int a = 0; a < 4; ++a) {
            int c1 = 0, c0 = 0;
            for (int m = 1; m < 16; ++m) {
                if (!(m & (1 << a))) continue;
                LEGAL_1[a][c1] = static_cast<uint8_t>(m);
                for (int r = 0; r < 4; ++r) {
                    if (m & (1 << r)) ROUTE_PAIR[a][c1][r] = -1;
                    else if (r < a) {
                        int dst = a;
                        for (int j = r + 1; j <= a; ++j) if (m & (1 << j)) { dst = j; break; }
                        ROUTE_PAIR[a][c1][r] = PAIR_IDX[r][dst];
                    } else {
                        int dst = a;
                        for (int j = r - 1; j >= a; --j) if (m & (1 << j)) { dst = j; break; }
                        ROUTE_PAIR[a][c1][r] = PAIR_IDX[r][dst];
                    }
                }
                c1++;
                if ((m & 1) && a != 0) LEGAL_0A[a][c0++] = static_cast<uint8_t>(m);
            }
        }
        init_p3 = true;
    }

    const int64_t M = static_cast<int64_t>(L) * H * N;
    const int64_t total_pair_budget = total_budget_vecs / 2;
    std::vector<GroupHull> hulls(M);
    std::vector<uint8_t> win_m(M, 0);
    float global_max_slope = 0.0f;
    int64_t max_possible_extra = 0;
    int64_t total_base_k = 0;

    omp_set_num_threads(num_threads);
    #pragma omp parallel for reduction(max:global_max_slope) reduction(+:max_possible_extra,total_base_k) schedule(static)
    for (int64_t idx = 0; idx < M; ++idx) {
        if (!roots_lh[idx]) {
            hulls[idx].base_k = 0; hulls[idx].base_p = 0; hulls[idx].n_segs = 0;
            continue;
        }
        const int64_t lh = idx / N;
        const int64_t t = idx % N;
        const int l = static_cast<int>(lh / H);
        const int a = static_cast<int>(anchor_lhk[lh * 2]);
        const int64_t gk = (lh * 2 + 0) * N + t;
        const int64_t gv = (lh * 2 + 1) * N + t;
        const uint8_t av = avail[gk] & avail[gv];
        const float scK = scale_lhk[lh * 2 + 0];
        const float scV = scale_lhk[lh * 2 + 1];
        const float* dKt = d6 + gk * 6;
        const float* dVt = d6 + gv * 6;
        const float* wt = w_lhn4 + idx * 4;
        const bool is_l0d = (l == 0 && l0_dual != 0 && a != 0);

        float dj[6];
        for (int p = 0; p < 6; ++p) dj[p] = scK * dKt[p] + scV * dVt[p];

        float best_e[5] = {1e38f, 1e38f, 1e38f, 1e38f, 1e38f};
        uint8_t best_m[5] = {255, 255, 255, 255, 255};
        const int n_masks = is_l0d ? 4 : 8;
        const uint8_t* mlist = is_l0d ? LEGAL_0A[a] : LEGAL_1[a];

        for (int mi = 0; mi < n_masks; ++mi) {
            uint8_t m = mlist[mi];
            if ((av & m) != m) continue;
            float err = 0.0f;
            if (!metric_nearest && !is_l0d) {
                for (int r = 0; r < 4; ++r) {
                    int8_t pi = ROUTE_PAIR[a][mi][r];
                    if (pi >= 0) {
                        float wr = (r == 3) ? (wt[r] * l3_boost) : wt[r];
                        err += wr * dj[pi];
                    }
                }
            } else {
                for (int r = 0; r < 4; ++r) {
                    if (m & (1 << r)) continue;
                    float best_r = 1e38f;
                    for (int j = 0; j < 4; ++j) {
                        if (m & (1 << j)) {
                            float dij = dj[PAIR_IDX[r][j]];
                            if (dij < best_r) best_r = dij;
                        }
                    }
                    float wr = (r == 3) ? (wt[r] * l3_boost) : wt[r];
                    err += wr * best_r;
                }
            }
            int k = MASK_POP[m];
            if (err < best_e[k]) { best_e[k] = err; best_m[k] = m; }
        }

        GroupHull gh;
        gh.n_segs = 0;
        int ks[4], hm = 0, m_cnt = 0;
        float es[4], he[4];
        uint8_t ps[4], hp[4];
        int hk[4];
        for (int k = 1; k <= 4; ++k) {
            if (best_m[k] <= 15) {
                ks[m_cnt] = k; es[m_cnt] = best_e[k]; ps[m_cnt] = best_m[k]; m_cnt++;
            }
        }
        if (m_cnt == 0) {
            uint8_t fb = av ? av : static_cast<uint8_t>(1u << a);
            gh.base_k = MASK_POP[fb]; gh.base_p = fb;
        } else {
            for (int i = 0; i < m_cnt; ++i) {
                if (hm > 0 && es[i] >= he[hm - 1] - 1e-18f) continue;
                while (hm >= 2) {
                    float s1 = (he[hm - 2] - he[hm - 1]) / static_cast<float>(hk[hm - 1] - hk[hm - 2]);
                    float s2 = (he[hm - 1] - es[i]) / static_cast<float>(ks[i] - hk[hm - 1]);
                    if (s2 >= s1 - 1e-12f) hm--; else break;
                }
                hk[hm] = ks[i]; he[hm] = es[i]; hp[hm] = ps[i]; hm++;
            }
            gh.base_k = static_cast<uint8_t>(hk[0]);
            gh.base_p = hp[0];
            for (int i = 0; i + 1 < hm; ++i) {
                float slope = (he[i] - he[i + 1]) / static_cast<float>(hk[i + 1] - hk[i]);
                if (slope > 0.0f) {
                    gh.segs[gh.n_segs++] = HullSeg{
                        slope, static_cast<uint8_t>(hk[i]), static_cast<uint8_t>(hk[i + 1]), hp[i], hp[i + 1]
                    };
                }
            }
        }
        hulls[idx] = gh;
        total_base_k += static_cast<int64_t>(gh.base_k);
        if (gh.n_segs > 0) {
            if (gh.segs[0].slope > global_max_slope) global_max_slope = gh.segs[0].slope;
            max_possible_extra += static_cast<int64_t>(gh.segs[gh.n_segs - 1].k_hi - gh.base_k);
        }
    }

    const int64_t free_extra = std::max<int64_t>(0, total_pair_budget - total_base_k);

    if (free_extra <= 0 || max_possible_extra == 0 || global_max_slope <= 0.0f) {
        #pragma omp parallel for schedule(static)
        for (int64_t idx = 0; idx < M; ++idx) win_m[idx] = hulls[idx].base_p;
    } else if (free_extra >= max_possible_extra) {
        #pragma omp parallel for schedule(static)
        for (int64_t idx = 0; idx < M; ++idx) {
            const auto& gh = hulls[idx];
            win_m[idx] = (gh.n_segs > 0) ? gh.segs[gh.n_segs - 1].p_hi : gh.base_p;
        }
    } else {
        double lo = 0.0;
        double hi = static_cast<double>(global_max_slope) * 1.0001;
        for (int iter = 0; iter < 36; ++iter) {
            double mid = 0.5 * (lo + hi);
            int64_t used = 0;
            #pragma omp parallel for reduction(+:used) schedule(static)
            for (int64_t idx = 0; idx < M; ++idx) {
                const auto& gh = hulls[idx];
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
        for (int64_t idx = 0; idx < M; ++idx) {
            const auto& gh = hulls[idx];
            uint8_t m = gh.base_p;
            int k = gh.base_k;
            for (int s = 0; s < gh.n_segs; ++s) {
                if (static_cast<double>(gh.segs[s].slope) > hi) { m = gh.segs[s].p_hi; k = gh.segs[s].k_hi; }
                else break;
            }
            win_m[idx] = m;
            used_strict += static_cast<int64_t>(k - gh.base_k);
        }
        int64_t rem = free_extra - used_strict;
        if (rem > 0) {
            struct TieItem { float slope; int64_t idx; uint8_t dk; uint8_t m_hi; };
            std::vector<TieItem> ties;
            const float eps_lo = static_cast<float>(lo * 0.999999);
            for (int64_t idx = 0; idx < M; ++idx) {
                const auto& gh = hulls[idx];
                for (int s = 0; s < gh.n_segs; ++s) {
                    float sl = gh.segs[s].slope;
                    if (sl <= static_cast<float>(hi) && sl >= eps_lo) {
                        uint8_t cur_k = MASK_POP[win_m[idx]];
                        if (gh.segs[s].k_hi > cur_k) {
                            ties.push_back(TieItem{sl, idx, static_cast<uint8_t>(gh.segs[s].k_hi - cur_k), gh.segs[s].p_hi});
                        }
                        break;
                    }
                }
            }
            std::sort(ties.begin(), ties.end(), [](const TieItem& a, const TieItem& b) {
                if (a.slope != b.slope) return a.slope > b.slope;
                return a.idx < b.idx;
            });
            for (const auto& ti : ties) {
                if (rem < ti.dk) continue;
                win_m[ti.idx] = ti.m_hi;
                rem -= ti.dk;
                if (rem == 0) break;
            }
        }
    }

    // Write identical winning mask to BOTH K (kind=0) and V (kind=1)!
    #pragma omp parallel for schedule(static)
    for (int lh = 0; lh < L * H; ++lh) {
        const uint8_t* src = win_m.data() + static_cast<int64_t>(lh) * N;
        uint8_t* dstK = out_mask + static_cast<int64_t>(lh * 2 + 0) * N;
        uint8_t* dstV = out_mask + static_cast<int64_t>(lh * 2 + 1) * N;
        std::memcpy(dstK, src, N);
        std::memcpy(dstV, src, N);
    }
    return 0;
}

// 13. Build strictly PAIRED GPU routing tables (guarantees rk4[r] and rv4[r] come from the EXACT SAME loop j!)
void build_paired_head_routes_omp(
    const uint8_t* chosen,      // [L, H, 2, N]
    const int32_t* own_raw,     // [L, H, 2, N, 4]
    const uint8_t* anchor_lhk,  // [L, H, 2]
    const float* d6,            // [L, H, 2, N, 6]
    const float* scale_lhk,     // [L, H, 2]
    const float* peak_lh,       // [L, H, N]
    int L,
    int H,
    int N,
    int metric_nearest,
    int32_t* nls_out,
    int32_t* rk_out,
    int32_t* rv_out,
    float* pk_out,
    int32_t* live_pos_out,
    int max_nl,
    int num_threads
) {
    static constexpr int8_t PAIR_IDX[4][4] = {
        {-1,  0,  1,  2},
        { 0, -1,  3,  4},
        { 1,  3, -1,  5},
        { 2,  4,  5, -1},
    };
    omp_set_num_threads(num_threads);
    #pragma omp parallel for schedule(static)
    for (int lh = 0; lh < L * H; ++lh) {
        const int l = lh / H;
        const int h = lh % H;
        const int a = static_cast<int>(anchor_lhk[lh * 2 + 0]);
        const float scK = scale_lhk[lh * 2 + 0];
        const float scV = scale_lhk[lh * 2 + 1];
        const uint8_t* ch_k = chosen + (static_cast<int64_t>(lh) * 2 + 0) * N;
        const int32_t* os_k = own_raw + (static_cast<int64_t>(lh) * 2 + 0) * N * 4;
        const int32_t* os_v = own_raw + (static_cast<int64_t>(lh) * 2 + 1) * N * 4;
        const float* d6_k = d6 + (static_cast<int64_t>(lh) * 2 + 0) * N * 6;
        const float* d6_v = d6 + (static_cast<int64_t>(lh) * 2 + 1) * N * 6;
        const float* pk_src = peak_lh + static_cast<int64_t>(lh) * N;

        int32_t* lp_dst = live_pos_out + static_cast<int64_t>(lh) * max_nl;
        float* pk_dst = pk_out + static_cast<int64_t>(lh) * max_nl;

        int pos = 0;
        for (int t = 0; t < N; ++t) {
            if (ch_k[t] != 0) {
                lp_dst[pos] = t;
                pk_dst[pos] = pk_src[t];
                const int32_t* sk = os_k + t * 4;
                const int32_t* sv = os_v + t * 4;
                const float* dKt = d6_k + t * 6;
                const float* dVt = d6_v + t * 6;
                int32_t rk4[4], rv4[4];
                for (int r = 0; r < 4; ++r) { rk4[r] = sk[r]; rv4[r] = sv[r]; }
                if (!metric_nearest) {
                    for (int r = a - 1; r >= 0; --r) if (rk4[r] < 0) { rk4[r] = rk4[r + 1]; rv4[r] = rv4[r + 1]; }
                    for (int r = a + 1; r < 4; ++r) if (rk4[r] < 0) { rk4[r] = rk4[r - 1]; rv4[r] = rv4[r - 1]; }
                } else {
                    for (int r = 0; r < 4; ++r) {
                        if (rk4[r] >= 0) continue;
                        int best_j = a;
                        float best_d = 1e38f;
                        for (int j = 0; j < 4; ++j) {
                            if (sk[j] >= 0) {
                                int pi = PAIR_IDX[r][j];
                                float dij = scK * dKt[pi] + scV * dVt[pi];
                                if (dij < best_d) { best_d = dij; best_j = j; }
                            }
                        }
                        rk4[r] = sk[best_j];
                        rv4[r] = sv[best_j];
                    }
                }
                for (int r = 0; r < 4; ++r) {
                    int64_t dst_off = ((static_cast<int64_t>(l) * 4 + r) * H + h) * max_nl + pos;
                    rk_out[dst_off] = rk4[r];
                    rv_out[dst_off] = rv4[r];
                }
                pos++;
            }
        }
        nls_out[lh] = pos;
    }
}

// 14. Head-A2KV v3 VALUE-NESTED ASYMMETRIC K-V SOLVER (Strictly enforces mask_K subseteq mask_V!)
//     Operationalizes the 44.1x K-V Directional Asymmetry Theorem:
//       - Never allows mask_K > mask_V (eliminates 36x-44x K-V desync catastrophe)
//       - Allows 1-vector Value upgrades (mK={a}, mV={a,r*}) -> 2x more Value loop upgrades per slot!
struct HullSegVN {
    float slope;
    uint8_t s_lo;
    uint8_t s_hi;
    uint8_t mk_hi;
    uint8_t mv_hi;
};
struct GroupHullVN {
    uint8_t base_s;
    uint8_t base_mk;
    uint8_t base_mv;
    uint8_t n_segs;
    HullSegVN segs[6];
};

int solve_vnest_v3_omp(
    const float* d6,            // [L, H, 2, N, 6] float32
    const float* scale_lhk,     // [L, H, 2] float32
    const float* w_lhn4,        // [L, H, N, 4] float32
    const uint8_t* avail,       // [L, H, 2, N] uint8
    const uint8_t* roots_lh,    // [L, H, N] uint8
    const uint8_t* anchor_lhk,  // [L, H, 2] uint8 (shared per head)
    int L,
    int H,
    int64_t N,
    int64_t total_budget_vecs,
    int l0_dual,
    float l3_boost,
    int metric_nearest,
    uint8_t* out_mask,          // [L, H, 2, N] uint8
    int num_threads
) {
    static constexpr int8_t PAIR_IDX[4][4] = {
        {-1,  0,  1,  2},
        { 0, -1,  3,  4},
        { 1,  3, -1,  5},
        { 2,  4,  5, -1},
    };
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
    std::vector<GroupHullVN> hulls(M);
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
        const int a = static_cast<int>(anchor_lhk[lh * 2]);
        const int64_t gk = (lh * 2 + 0) * N + t;
        const int64_t gv = (lh * 2 + 1) * N + t;
        const uint8_t avK = avail[gk];
        const uint8_t avV = avail[gv];
        const float scK = scale_lhk[lh * 2 + 0];
        const float scV = scale_lhk[lh * 2 + 1];
        const float* dKt = d6 + gk * 6;
        const float* dVt = d6 + gv * 6;
        const float* wt = w_lhn4 + idx * 4;
        const bool is_l0d = (l == 0 && l0_dual != 0 && a != 0);

        const int n_masks = is_l0d ? 4 : 8;
        const uint8_t* mlist = is_l0d ? LEGAL_0A[a] : LEGAL_1[a];

        float eK_tab[16], eV_tab[16];
        bool okK[16] = {false}, okV[16] = {false};
        for (int mi = 0; mi < n_masks; ++mi) {
            uint8_t m = mlist[mi];
            bool k_ok = ((avK & m) == m);
            bool v_ok = ((avV & m) == m);
            if (!k_ok && !v_ok) continue;
            float ek = 0.0f, ev = 0.0f;
            for (int r = 0; r < 4; ++r) {
                if (m & (1 << r)) continue;
                float bestK = 1e38f, bestV = 1e38f;
                for (int j = 0; j < 4; ++j) {
                    if (m & (1 << j)) {
                        int pi = PAIR_IDX[r][j];
                        if (k_ok && dKt[pi] < bestK) bestK = dKt[pi];
                        if (v_ok && dVt[pi] < bestV) bestV = dVt[pi];
                    }
                }
                float wr = (r == 3) ? (wt[r] * l3_boost) : wt[r];
                if (k_ok) ek += wr * bestK;
                if (v_ok) ev += wr * bestV;
            }
            if (k_ok) { eK_tab[m] = ek * scK; okK[m] = true; }
            if (v_ok) { eV_tab[m] = ev * scV; okV[m] = true; }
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
                if ((mK & mV) != mK) continue; // STRICTLY ENFORCE mask_K subseteq mask_V!
                int s = kK + MASK_POP[mV];
                float tot = eK + eV_tab[mV];
                if (tot < best_e[s]) {
                    best_e[s] = tot; best_mk[s] = mK; best_mv[s] = mV;
                }
            }
        }

        GroupHullVN gh;
        gh.n_segs = 0;
        int ss[8], hm = 0, cnt = 0;
        float es[8], he[8];
        uint8_t pks[8], pvs[8], hmk[8], hmv[8];
        int hs[8];
        for (int s = 2; s <= 8; ++s) {
            if (best_mk[s] <= 15) {
                ss[cnt] = s; es[cnt] = best_e[s]; pks[cnt] = best_mk[s]; pvs[cnt] = best_mv[s]; cnt++;
            }
        }
        if (cnt == 0) {
            uint8_t fb = (avK & avV) ? (avK & avV) : static_cast<uint8_t>(1u << a);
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
                    gh.segs[gh.n_segs++] = HullSegVN{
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
                if (static_cast<double>(gh.segs[j].slope) > hi) {
                    mk = gh.segs[j].mk_hi; mv = gh.segs[j].mv_hi; s = gh.segs[j].s_hi;
                } else break;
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
    (void)metric_nearest;
    return 0;
}

} // extern "C"
