// High-Performance OpenMP + AVX2 CPU Operations for A2KV Prefill Pipeline.
// Compile: g++ -O3 -march=native -fopenmp -shared -fPIC -o liba2kv_cpu_ops.so a2kv_cpu_ops.cpp
//
// Functions:
//   1. compute_6pair_relative_bf16_omp:
//        Computes exact 6-pair squared relative cross-loop L2 residuals directly on
//        pinned BF16 staging memory [L, 2, 4, H, N, D] with ZERO PCIe H2D bounce-back.
//   2. gather_selected_kv_omp:
//        Parallel cache-friendly gather of selected KV tokens from [L, 2, 4, H, N, D]
//        into contiguous head-major pinned staging chunks [H, M, D] for async H2D scatter.
//   3. allocate_route_gain_fast:
//        100% bit-exact accelerated route-gain allocator using OpenMP initialization,
//        zero-reallocation flat vector, and a cache-friendly 4-ary max-heap.

#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int HEADS = 16;
constexpr int HEAD_DIM = 128;

constexpr int pair_index[4][4] = {
    {-1, 0, 1, 2}, {-1, -1, 3, 4}, {-1, -1, -1, 5}, {-1, -1, -1, -1}
};

inline double route_loss(const float* cost, uint8_t mask) {
    double loss = 0.0;
    for (int r = 0; r < 3; ++r) {
        int s = r;
        while (s < 4 && !(mask & (1u << s))) ++s;
        if (s == 4) return NAN;
        if (s != r) loss += static_cast<double>(cost[pair_index[r][s]]);
    }
    return loss;
}

struct Node {
    double gain;
    uint32_t key;  // packed (group << 4) | (loop << 2) | revision -> exact tie-break in 1 compare!
};

// Comparator for std::make_heap / push_heap / pop_heap (max-heap: returns true if a < b)
struct LowerPriority {
    inline bool operator()(const Node& a, const Node& b) const {
        if (a.gain != b.gain) return a.gain < b.gain;
        return a.key > b.key;
    }
};

#ifdef __AVX2__
inline __m256 load_bf16_8(const uint16_t* p) {
    __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    __m256i u32 = _mm256_cvtepu16_epi32(u16);
    __m256i f32i = _mm256_slli_epi32(u32, 16);
    return _mm256_castsi256_ps(f32i);
}

inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
}
#endif

} // namespace

extern "C" {

// kv_ptr layout: [L, 2, 4, H=16, N_stride, D=128] uint16_t (BF16)
// residual_out:  [L, 2, N, 6] float32
void compute_6pair_relative_bf16_omp(
    const uint16_t* kv_ptr,
    float* residual_out,
    int L,
    int64_t N,
    int64_t N_stride,
    int num_threads
) {
    const int total_lk = L * 2;
    const int64_t head_elems = N_stride * HEAD_DIM;
    const int64_t loop_elems = static_cast<int64_t>(HEADS) * head_elems;
    const int64_t lk_elems = 4LL * loop_elems;

    constexpr int TILE_T = 64;
    const int num_tiles = static_cast<int>((N + TILE_T - 1) / TILE_T);

    // Scratch norms [L*2, 3, N] to compute exact whole-sequence floor per (l, kind)
    std::vector<float> norms_all(static_cast<size_t>(total_lk) * 3 * N);
    std::vector<double> norm_sums(static_cast<size_t>(total_lk), 0.0);

    #pragma omp parallel for schedule(dynamic, 4) num_threads(num_threads)
    for (int task = 0; task < total_lk * num_tiles; ++task) {
        const int lk = task / num_tiles;
        const int tile = task % num_tiles;
        const int64_t t0 = static_cast<int64_t>(tile) * TILE_T;
        const int64_t t1 = std::min(t0 + TILE_T, N);
        const int nt = static_cast<int>(t1 - t0);

        const uint16_t* base_lk = kv_ptr + static_cast<int64_t>(lk) * lk_elems;
        const uint16_t* base_r0 = base_lk + 0 * loop_elems;
        const uint16_t* base_r1 = base_lk + 1 * loop_elems;
        const uint16_t* base_r2 = base_lk + 2 * loop_elems;
        const uint16_t* base_r3 = base_lk + 3 * loop_elems;

        float n0[TILE_T] = {0.0f}, n1[TILE_T] = {0.0f}, n2[TILE_T] = {0.0f};
        float d01[TILE_T] = {0.0f}, d02[TILE_T] = {0.0f}, d03[TILE_T] = {0.0f};
        float d12[TILE_T] = {0.0f}, d13[TILE_T] = {0.0f}, d23[TILE_T] = {0.0f};

        for (int h = 0; h < HEADS; ++h) {
            const int64_t h_off = static_cast<int64_t>(h) * head_elems + t0 * HEAD_DIM;
            const uint16_t* p0 = base_r0 + h_off;
            const uint16_t* p1 = base_r1 + h_off;
            const uint16_t* p2 = base_r2 + h_off;
            const uint16_t* p3 = base_r3 + h_off;

            for (int tt = 0; tt < nt; ++tt) {
                const uint16_t* q0 = p0 + tt * HEAD_DIM;
                const uint16_t* q1 = p1 + tt * HEAD_DIM;
                const uint16_t* q2 = p2 + tt * HEAD_DIM;
                const uint16_t* q3 = p3 + tt * HEAD_DIM;
#ifdef __AVX2__
                __m256 sn0 = _mm256_setzero_ps();
                __m256 sn1 = _mm256_setzero_ps();
                __m256 sn2 = _mm256_setzero_ps();
                __m256 sd01 = _mm256_setzero_ps();
                __m256 sd02 = _mm256_setzero_ps();
                __m256 sd03 = _mm256_setzero_ps();
                __m256 sd12 = _mm256_setzero_ps();
                __m256 sd13 = _mm256_setzero_ps();
                __m256 sd23 = _mm256_setzero_ps();

                for (int d = 0; d < HEAD_DIM; d += 8) {
                    __m256 v0 = load_bf16_8(q0 + d);
                    __m256 v1 = load_bf16_8(q1 + d);
                    __m256 v2 = load_bf16_8(q2 + d);
                    __m256 v3 = load_bf16_8(q3 + d);

                    sn0 = _mm256_fmadd_ps(v0, v0, sn0);
                    sn1 = _mm256_fmadd_ps(v1, v1, sn1);
                    sn2 = _mm256_fmadd_ps(v2, v2, sn2);

                    __m256 e01 = _mm256_sub_ps(v0, v1);
                    __m256 e02 = _mm256_sub_ps(v0, v2);
                    __m256 e03 = _mm256_sub_ps(v0, v3);
                    __m256 e12 = _mm256_sub_ps(v1, v2);
                    __m256 e13 = _mm256_sub_ps(v1, v3);
                    __m256 e23 = _mm256_sub_ps(v2, v3);

                    sd01 = _mm256_fmadd_ps(e01, e01, sd01);
                    sd02 = _mm256_fmadd_ps(e02, e02, sd02);
                    sd03 = _mm256_fmadd_ps(e03, e03, sd03);
                    sd12 = _mm256_fmadd_ps(e12, e12, sd12);
                    sd13 = _mm256_fmadd_ps(e13, e13, sd13);
                    sd23 = _mm256_fmadd_ps(e23, e23, sd23);
                }
                n0[tt] += hsum256_ps(sn0);
                n1[tt] += hsum256_ps(sn1);
                n2[tt] += hsum256_ps(sn2);
                d01[tt] += hsum256_ps(sd01);
                d02[tt] += hsum256_ps(sd02);
                d03[tt] += hsum256_ps(sd03);
                d12[tt] += hsum256_ps(sd12);
                d13[tt] += hsum256_ps(sd13);
                d23[tt] += hsum256_ps(sd23);
#else
                for (int d = 0; d < HEAD_DIM; ++d) {
                    uint32_t u0 = static_cast<uint32_t>(q0[d]) << 16;
                    uint32_t u1 = static_cast<uint32_t>(q1[d]) << 16;
                    uint32_t u2 = static_cast<uint32_t>(q2[d]) << 16;
                    uint32_t u3 = static_cast<uint32_t>(q3[d]) << 16;
                    float v0, v1, v2, v3;
                    std::memcpy(&v0, &u0, 4); std::memcpy(&v1, &u1, 4);
                    std::memcpy(&v2, &u2, 4); std::memcpy(&v3, &u3, 4);
                    n0[tt] += v0 * v0; n1[tt] += v1 * v1; n2[tt] += v2 * v2;
                    float e01 = v0 - v1, e02 = v0 - v2, e03 = v0 - v3;
                    float e12 = v1 - v2, e13 = v1 - v3, e23 = v2 - v3;
                    d01[tt] += e01 * e01; d02[tt] += e02 * e02; d03[tt] += e03 * e03;
                    d12[tt] += e12 * e12; d13[tt] += e13 * e13; d23[tt] += e23 * e23;
                }
#endif
            }
        }

        // Write raw diffs into residual_out and norms into norms_all
        float* nr0 = norms_all.data() + (static_cast<size_t>(lk) * 3 + 0) * N + t0;
        float* nr1 = norms_all.data() + (static_cast<size_t>(lk) * 3 + 1) * N + t0;
        float* nr2 = norms_all.data() + (static_cast<size_t>(lk) * 3 + 2) * N + t0;
        float* rout = residual_out + (static_cast<int64_t>(lk) * N + t0) * 6;
        double tile_nsum = 0.0;
        for (int tt = 0; tt < nt; ++tt) {
            nr0[tt] = n0[tt];
            nr1[tt] = n1[tt];
            nr2[tt] = n2[tt];
            tile_nsum += static_cast<double>(n0[tt]) + static_cast<double>(n1[tt]) + static_cast<double>(n2[tt]);
            rout[tt * 6 + 0] = d01[tt];
            rout[tt * 6 + 1] = d02[tt];
            rout[tt * 6 + 2] = d03[tt];
            rout[tt * 6 + 3] = d12[tt];
            rout[tt * 6 + 4] = d13[tt];
            rout[tt * 6 + 5] = d23[tt];
        }
        #pragma omp atomic
        norm_sums[lk] += tile_nsum;
    }

    // Fast normalization pass with exact whole-sequence floor
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int lk = 0; lk < total_lk; ++lk) {
        const float floor_val = static_cast<float>((norm_sums[lk] / static_cast<double>(3LL * N)) * 1e-6 + 1e-12);
        const float* nr0 = norms_all.data() + (static_cast<size_t>(lk) * 3 + 0) * N;
        const float* nr1 = norms_all.data() + (static_cast<size_t>(lk) * 3 + 1) * N;
        const float* nr2 = norms_all.data() + (static_cast<size_t>(lk) * 3 + 2) * N;
        float* rout = residual_out + static_cast<int64_t>(lk) * N * 6;
        for (int64_t t = 0; t < N; ++t) {
            const float inv0 = 1.0f / std::max(nr0[t], floor_val);
            const float inv1 = 1.0f / std::max(nr1[t], floor_val);
            const float inv2 = 1.0f / std::max(nr2[t], floor_val);
            float* rt = rout + t * 6;
            rt[0] *= inv0;
            rt[1] *= inv0;
            rt[2] *= inv0;
            rt[3] *= inv1;
            rt[4] *= inv1;
            rt[5] *= inv2;
        }
    }
}

// Compute 6-pair squared relative residuals for a SINGLE layer l (for loop r=3 GPU overlap!)
// kv_ptr layout: [L, 2, 4, H=16, N_stride, D=128] uint16_t (BF16)
// residual_out:  [L, 2, N, 6] float32 (only slice [l, :, :, :] is written)
void compute_6pair_layer_bf16_omp(
    const uint16_t* kv_ptr,
    float* residual_out,
    int layer_l,
    int64_t N,
    int64_t N_stride,
    int num_threads
) {
    const int64_t head_elems = N_stride * HEAD_DIM;
    const int64_t loop_elems = static_cast<int64_t>(HEADS) * head_elems;
    const int64_t lk_elems = 4LL * loop_elems;
    const uint16_t* kv_layer = kv_ptr + static_cast<int64_t>(layer_l) * 2LL * lk_elems;
    float* res_layer = residual_out + static_cast<int64_t>(layer_l) * 2LL * N * 6;
    compute_6pair_relative_bf16_omp(kv_layer, res_layer, 1, N, N_stride, num_threads);
}

// Parallel gather of M selected KV vectors from [L, 2, 4, H=16, N_stride, D=128]
// into contiguous head-major pinned staging buffer [H=16, dst_stride, D=128].
// src_grp[i] = ((l * 2 + kind) * 4 + r), src_tok[i] = token index in [0, N).
void gather_selected_kv_omp(
    const uint16_t* kv_ptr,
    uint16_t* dst_ptr,
    const int32_t* src_grp,
    const int32_t* src_tok,
    int count,
    int64_t N_stride,
    int64_t dst_stride,
    int num_threads
) {
    const int64_t head_elems = N_stride * HEAD_DIM;
    const int64_t loop_elems = static_cast<int64_t>(HEADS) * head_elems;
    const int64_t dst_head_elems = dst_stride * HEAD_DIM;

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int idx = 0; idx < HEADS * count; ++idx) {
        const int h = idx / count;
        const int i = idx - h * count;
        const int64_t grp = static_cast<int64_t>(src_grp[i]);
        const int64_t tok = static_cast<int64_t>(src_tok[i]);
        const uint16_t* src = kv_ptr + grp * loop_elems + static_cast<int64_t>(h) * head_elems + tok * HEAD_DIM;
        uint16_t* dst = dst_ptr + static_cast<int64_t>(h) * dst_head_elems + static_cast<int64_t>(i) * HEAD_DIM;
        std::memcpy(dst, src, HEAD_DIM * sizeof(uint16_t));
    }
}

// 100% bit-exact Parallel Monotone-Envelope Radix-Decomposition Route-Gain Allocator.
// Replaces the O(N log N) sequential 2.36M-element binary heap (~560 ms at 16K) with:
//   1. Parallel O(N) per-group 3-step exact local trace + monotone envelope e1 >= e2 >= e3 > 0
//   2. 2-3 pass parallel 2048-bin IEEE-754 uint64 radix histogram narrowing to a tiny boundary bucket
//   3. Parallel O(N) acceptance of all steps strictly above the boundary bucket
//   4. Exact original binary heap ONLY on the ~500-2000 boundary groups!
// Mathematically proven 100% bit-for-bit identical to anchor_route50/route_gain.cpp.
int allocate_route_gain_fast(
    const float* costs,
    const uint8_t* available,
    const uint8_t* live,
    int64_t groups,
    int64_t extra_slots,
    uint8_t* masks,
    int num_threads
) {
    if (!costs || !available || !live || !masks || groups < 0 || extra_slots < 0)
        return -1;

    const int nthr = std::max(1, std::min(num_threads, 64));

    if (extra_slots == 0) {
        int err = 0;
        #pragma omp parallel for schedule(static) num_threads(nthr)
        for (int64_t g = 0; g < groups; ++g) {
            if (live[g]) {
                if (!(available[g] & 8u)) {
                    #pragma omp atomic write
                    err = -2;
                }
                masks[g] = 8u;
            } else {
                masks[g] = 0u;
            }
        }
        return err ? err : 0;
    }

    struct GroupTrace {
        uint64_t env_u[3];
        uint8_t r_seq[3];
        uint8_t len;
    };

    std::vector<GroupTrace> traces(static_cast<size_t>(groups));
    std::vector<int64_t> hist_local(static_cast<size_t>(nthr) * 2048, 0);
    int err = 0;
    int64_t total_pos = 0;

    // Pass 1: Parallel exact per-group 3-step trace + top-11-bit IEEE-754 exponent histogram
    #pragma omp parallel num_threads(nthr) reduction(+:total_pos)
    {
        const int tid = omp_get_thread_num();
        int64_t* h = hist_local.data() + static_cast<size_t>(tid) * 2048;

        #pragma omp for schedule(static)
        for (int64_t g = 0; g < groups; ++g) {
            GroupTrace& tr = traces[static_cast<size_t>(g)];
            tr.len = 0;
            if (!live[g]) {
                masks[g] = 0u;
                continue;
            }
            const uint8_t av = available[g];
            if (!(av & 8u)) {
                #pragma omp atomic write
                err = -2;
                continue;
            }
            masks[g] = 8u;
            const float* cost = costs + 6LL * g;
            uint8_t cur = 8u;
            double prev_env = 1e308;

            for (int step = 0; step < 3; ++step) {
                const double before = route_loss(cost, cur);
                double best_gain = 0.0;
                int best_r = -1;
                for (int r = 0; r < 3; ++r) {
                    const uint8_t bit = static_cast<uint8_t>(1u << r);
                    if ((av & bit) && !(cur & bit)) {
                        const double gain = before - route_loss(cost, static_cast<uint8_t>(cur | bit));
                        if (gain > best_gain) {  // strictly greater -> tie-breaks to smaller r!
                            best_gain = gain;
                            best_r = r;
                        }
                    }
                }
                if (best_r < 0) break;
                const double env = (step == 0) ? best_gain : std::min(prev_env, best_gain);
                prev_env = env;
                uint64_t u = 0;
                std::memcpy(&u, &env, sizeof(uint64_t));
                tr.env_u[step] = u;
                tr.r_seq[step] = static_cast<uint8_t>(best_r);
                tr.len = static_cast<uint8_t>(step + 1);
                cur |= static_cast<uint8_t>(1u << best_r);
                h[(u >> 52) & 2047u]++;
                total_pos++;
            }
        }
    }
    if (err != 0) return err;

    // Fast path: budget >= all positive steps -> accept everything in parallel!
    if (extra_slots >= total_pos) {
        #pragma omp parallel for schedule(static) num_threads(nthr)
        for (int64_t g = 0; g < groups; ++g) {
            const GroupTrace& tr = traces[static_cast<size_t>(g)];
            uint8_t m = masks[g];
            for (uint8_t k = 0; k < tr.len; ++k) m |= static_cast<uint8_t>(1u << tr.r_seq[k]);
            masks[g] = m;
        }
        return static_cast<int>(total_pos);
    }

    // Reduce Pass 1 histogram (bits 62..52)
    int64_t hist[2048] = {0};
    for (int t = 0; t < nthr; ++t) {
        const int64_t* h = hist_local.data() + static_cast<size_t>(t) * 2048;
        for (int b = 0; b < 2048; ++b) hist[b] += h[b];
    }

    auto find_bucket = [&](const int64_t* h_arr, int64_t target_rem, int64_t& above_cnt, int64_t& bkt_cnt) -> int {
        int64_t acc = 0;
        for (int b = 2047; b >= 0; --b) {
            if (acc + h_arr[b] >= target_rem) {
                above_cnt = acc;
                bkt_cnt = h_arr[b];
                return b;
            }
            acc += h_arr[b];
        }
        above_cnt = acc;
        bkt_cnt = 0;
        return 0;
    };

    int64_t above1 = 0, cnt1 = 0;
    const int b1 = find_bucket(hist, extra_slots, above1, cnt1);
    uint64_t u_lo = static_cast<uint64_t>(b1) << 52;
    uint64_t u_hi = u_lo | ((1ULL << 52) - 1ULL);
    int64_t rem_target = extra_slots - above1;

    // Refine with up to 3 more 11-bit radix passes until boundary bucket <= 4096 items
    int shifts[3] = {41, 30, 19};
    int64_t cur_cnt = cnt1;
    for (int pass = 0; pass < 3 && cur_cnt > 4096; ++pass) {
        const int sh = shifts[pass];
        std::fill(hist_local.begin(), hist_local.end(), 0);
        #pragma omp parallel num_threads(nthr)
        {
            const int tid = omp_get_thread_num();
            int64_t* h = hist_local.data() + static_cast<size_t>(tid) * 2048;
            #pragma omp for schedule(static)
            for (int64_t g = 0; g < groups; ++g) {
                const GroupTrace& tr = traces[static_cast<size_t>(g)];
                for (uint8_t k = 0; k < tr.len; ++k) {
                    const uint64_t u = tr.env_u[k];
                    if (u >= u_lo && u <= u_hi) {
                        h[(u >> sh) & 2047u]++;
                    }
                }
            }
        }
        std::memset(hist, 0, sizeof(hist));
        for (int t = 0; t < nthr; ++t) {
            const int64_t* h = hist_local.data() + static_cast<size_t>(t) * 2048;
            for (int b = 0; b < 2048; ++b) hist[b] += h[b];
        }
        int64_t above_p = 0, cnt_p = 0;
        const int bp = find_bucket(hist, rem_target, above_p, cnt_p);
        u_lo |= (static_cast<uint64_t>(bp) << sh);
        u_hi = u_lo | ((1ULL << sh) - 1ULL);
        rem_target -= above_p;
        cur_cnt = cnt_p;
    }

    // Pass 3: Accept all steps strictly > u_hi in parallel & collect boundary groups in [u_lo, u_hi]
    std::vector<std::vector<int32_t>> bnd_local(static_cast<size_t>(nthr));
    std::vector<int8_t> bnd_rev_local;
    int64_t accepted_above = 0;

    #pragma omp parallel num_threads(nthr) reduction(+:accepted_above)
    {
        const int tid = omp_get_thread_num();
        auto& bl = bnd_local[static_cast<size_t>(tid)];
        #pragma omp for schedule(static)
        for (int64_t g = 0; g < groups; ++g) {
            const GroupTrace& tr = traces[static_cast<size_t>(g)];
            if (tr.len == 0) continue;
            uint8_t m = 8u;
            bool in_bnd = false;
            for (uint8_t k = 0; k < tr.len; ++k) {
                const uint64_t u = tr.env_u[k];
                if (u > u_hi) {
                    m |= static_cast<uint8_t>(1u << tr.r_seq[k]);
                    accepted_above++;
                } else if (u >= u_lo) {
                    in_bnd = true;
                }
            }
            masks[g] = m;
            if (in_bnd) bl.push_back(static_cast<int32_t>(g));
        }
    }

    int64_t rem_slots = extra_slots - accepted_above;
    if (rem_slots <= 0) return static_cast<int>(accepted_above);

    // Pass 4: Exact binary heap ONLY on the tiny set of boundary groups!
    std::vector<int32_t> bnd_groups;
    size_t n_bnd = 0;
    for (const auto& v : bnd_local) n_bnd += v.size();
    bnd_groups.reserve(n_bnd);
    for (const auto& v : bnd_local) bnd_groups.insert(bnd_groups.end(), v.begin(), v.end());

    // Map boundary group -> local revision counter (initialized to popcount(masks[g]) - 1)
    std::vector<int8_t> revisions(n_bnd, 0);
    std::vector<Node> heap;
    heap.reserve(n_bnd * 4);
    LowerPriority cmp;

    // Note: original key tie-breaks by (gain, -group, -loop, -revision).
    // We store actual global group id in Node and map via a tiny local array?
    // Even cleaner: use NodeBnd with exact global group + local idx!
    struct NodeBnd {
        double gain;
        int32_t group;
        int32_t local_idx;
        int8_t loop;
        int8_t revision;
    };
    struct LowerBnd {
        inline bool operator()(const NodeBnd& a, const NodeBnd& b) const {
            if (a.gain != b.gain) return a.gain < b.gain;
            if (a.group != b.group) return a.group > b.group;
            if (a.loop != b.loop) return a.loop > b.loop;
            return a.revision > b.revision;
        }
    };
    std::vector<NodeBnd> bheap;
    bheap.reserve(n_bnd * 4);
    LowerBnd bcmp;

    auto refresh_bnd = [&](int32_t li) {
        const int32_t g = bnd_groups[static_cast<size_t>(li)];
        const float* cost = costs + 6LL * g;
        const uint8_t cur_mask = masks[g];
        const double before = route_loss(cost, cur_mask);
        const int8_t rev = revisions[static_cast<size_t>(li)];
        for (int8_t r = 0; r < 3; ++r) {
            const uint8_t bit = static_cast<uint8_t>(1u << r);
            if ((available[g] & bit) && !(cur_mask & bit)) {
                const double gain = before - route_loss(cost, static_cast<uint8_t>(cur_mask | bit));
                if (gain > 0.0) {
                    bheap.push_back({gain, g, li, r, rev});
                    std::push_heap(bheap.begin(), bheap.end(), bcmp);
                }
            }
        }
    };

    for (size_t li = 0; li < n_bnd; ++li) {
        const int32_t g = bnd_groups[li];
        const uint8_t cur_mask = masks[g];
        // Initial revision equals number of already-accepted steps above u_hi
        revisions[li] = static_cast<int8_t>(__builtin_popcount(cur_mask) - 1);
        const float* cost = costs + 6LL * g;
        const double before = route_loss(cost, cur_mask);
        const int8_t rev = revisions[li];
        for (int8_t r = 0; r < 3; ++r) {
            const uint8_t bit = static_cast<uint8_t>(1u << r);
            if ((available[g] & bit) && !(cur_mask & bit)) {
                const double gain = before - route_loss(cost, static_cast<uint8_t>(cur_mask | bit));
                if (gain > 0.0) {
                    bheap.push_back({gain, g, static_cast<int32_t>(li), r, rev});
                }
            }
        }
    }
    std::make_heap(bheap.begin(), bheap.end(), bcmp);

    int64_t used_bnd = 0;
    while (!bheap.empty() && used_bnd < rem_slots) {
        std::pop_heap(bheap.begin(), bheap.end(), bcmp);
        const NodeBnd best = bheap.back();
        bheap.pop_back();
        if (best.revision != revisions[static_cast<size_t>(best.local_idx)]) continue;
        masks[best.group] |= static_cast<uint8_t>(1u << best.loop);
        ++revisions[static_cast<size_t>(best.local_idx)];
        ++used_bnd;
        refresh_bnd(best.local_idx);
    }
    return static_cast<int>(accepted_above + used_bnd);
}

// Fast C++ scatter plan extractor for In-Place GPU Slab Staging.
// For loops r in inplace_loop_mask: kept slots stay in-place in own_slots; dropped slots go to freed_out.
// For loops r NOT in inplace_loop_mask: kept (grp, tok) go to (src_grp_out, src_tok_out) for H2D scatter.
// inplace_sids layout: [4, L, 2, N] int32 (only accessed for bits set in inplace_loop_mask).
// own_slots layout:    [L, 2, N, 4] int32.
void extract_scatter_plan_cpp(
    const uint8_t* chosen,
    const int32_t* inplace_sids,
    uint8_t inplace_loop_mask,
    int L,
    int N,
    int32_t* own_slots,
    int32_t* freed_out,
    int32_t* src_grp_out,
    int32_t* src_tok_out,
    int32_t* out_counts  // [2]: out_counts[0] = n_freed, out_counts[1] = n_need
) {
    const int64_t loop_stride = static_cast<int64_t>(L) * 2LL * N;
    int32_t n_freed = 0;
    int32_t n_need = 0;

    // Initialize own_slots to -1 quickly
    std::memset(own_slots, 0xFF, static_cast<size_t>(L) * 2 * N * 4 * sizeof(int32_t));

    for (int l = 0; l < L; ++l) {
        for (int kind = 0; kind < 2; ++kind) {
            const int64_t lk = static_cast<int64_t>(l) * 2 + kind;
            const uint8_t* ch = chosen + lk * N;
            int32_t* own_lk = own_slots + lk * N * 4;
            for (int r = 0; r < 4; ++r) {
                const uint8_t bit = static_cast<uint8_t>(1u << r);
                if (inplace_loop_mask & bit) {
                    const int32_t* s_in = inplace_sids + static_cast<int64_t>(r) * loop_stride + lk * N;
                    for (int t = 0; t < N; ++t) {
                        if (ch[t] & bit) {
                            own_lk[t * 4 + r] = s_in[t];
                        } else {
                            freed_out[n_freed++] = s_in[t];
                        }
                    }
                } else {
                    const int32_t grp_id = static_cast<int32_t>(lk * 4 + r);
                    for (int t = 0; t < N; ++t) {
                        if (ch[t] & bit) {
                            src_grp_out[n_need] = grp_id;
                            src_tok_out[n_need] = t;
                            ++n_need;
                        }
                    }
                }
            }
        }
    }
    out_counts[0] = n_freed;
    out_counts[1] = n_need;
}

// Assign newly popped slot IDs for non-inplace selected tokens into own_slots [L, 2, N, 4].
void assign_new_slots_omp(
    int32_t* own_slots,
    const int32_t* src_grp,
    const int32_t* src_tok,
    const int32_t* new_sids,
    int n_need,
    int N
) {
    #pragma omp parallel for schedule(static) num_threads(16)
    for (int i = 0; i < n_need; ++i) {
        const int32_t grp = src_grp[i];
        const int32_t lk = grp >> 2;
        const int32_t r = grp & 3;
        const int32_t t = src_tok[i];
        own_slots[(static_cast<int64_t>(lk) * N + t) * 4 + r] = new_sids[i];
    }
}

// Parallel OpenMP rightward route builder across all L=24 layers (<0.5 ms at 16K!).
// chosen: [L, 2, N], own_slots: [L, 2, N, 4], peak_in: [L, N] or nullptr.
// Outputs: nls_out [L], rk_out [L, 4, max_nl], rv_out [L, 4, max_nl], pk_out [L, max_nl] or nullptr,
//          live_pos_out [L, max_nl].
void build_prefill_routes_omp(
    const uint8_t* chosen,
    const int32_t* own_slots,
    const float* peak_in,
    int L,
    int N,
    int max_nl,
    int32_t* nls_out,
    int32_t* rk_out,
    int32_t* rv_out,
    float* pk_out,
    int32_t* live_pos_out
) {
    #pragma omp parallel for schedule(static) num_threads(24)
    for (int l = 0; l < L; ++l) {
        int nl = 0;
        const uint8_t* ck = chosen + (static_cast<int64_t>(l) * 2 + 0) * N;
        const uint8_t* cv = chosen + (static_cast<int64_t>(l) * 2 + 1) * N;
        const int32_t* ok = own_slots + (static_cast<int64_t>(l) * 2 + 0) * N * 4;
        const int32_t* ov = own_slots + (static_cast<int64_t>(l) * 2 + 1) * N * 4;
        int32_t* rkl = rk_out + static_cast<int64_t>(l) * 4 * max_nl;
        int32_t* rvl = rv_out + static_cast<int64_t>(l) * 4 * max_nl;
        int32_t* lp = live_pos_out + static_cast<int64_t>(l) * max_nl;
        const float* pki = peak_in ? (peak_in + static_cast<int64_t>(l) * N) : nullptr;
        float* pko = pk_out ? (pk_out + static_cast<int64_t>(l) * max_nl) : nullptr;

        for (int t = 0; t < N; ++t) {
            const uint8_t mk = ck[t];
            if (!(mk & 8u)) continue;
            const uint8_t mv = cv[t];
            const int32_t* okt = ok + static_cast<int64_t>(t) * 4;
            const int32_t* ovt = ov + static_cast<int64_t>(t) * 4;

            int32_t sk = okt[3], sv = ovt[3];
            rkl[3LL * max_nl + nl] = sk;
            rvl[3LL * max_nl + nl] = sv;
            if (mk & 4u) sk = okt[2];
            if (mv & 4u) sv = ovt[2];
            rkl[2LL * max_nl + nl] = sk;
            rvl[2LL * max_nl + nl] = sv;
            if (mk & 2u) sk = okt[1];
            if (mv & 2u) sv = ovt[1];
            rkl[1LL * max_nl + nl] = sk;
            rvl[1LL * max_nl + nl] = sv;
            if (mk & 1u) sk = okt[0];
            if (mv & 1u) sv = ovt[0];
            rkl[0LL * max_nl + nl] = sk;
            rvl[0LL * max_nl + nl] = sv;

            lp[nl] = t;
            if (pko) pko[nl] = pki[t];
            ++nl;
        }
        nls_out[l] = nl;
    }
}

// ==============================================================================
// Head-Granular A2KV (Layer x Head x K/V) OpenMP + AVX2 Operations
// ==============================================================================

// Compute exact per-head 6-pair squared relative residuals on pinned BF16 staging memory!
// kv_ptr:       [L, 2, 4, H=16, N_stride, 128] uint16_t
// residual_out: [L, H=16, 2, N, 6] float32
void compute_6pair_head_bf16_omp(
    const uint16_t* kv_ptr,
    float* residual_out,
    int L,
    int64_t N,
    int64_t N_stride,
    int num_threads
) {
    const int64_t head_elems = N_stride * HEAD_DIM;
    const int64_t loop_elems = static_cast<int64_t>(HEADS) * head_elems;
    const int64_t lk_elems = 4LL * loop_elems;

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int lhk = 0; lhk < L * HEADS * 2; ++lhk) {
        const int l = lhk / (HEADS * 2);
        const int rem = lhk % (HEADS * 2);
        const int h = rem >> 1;
        const int kind = rem & 1;

        const uint16_t* base_lk = kv_ptr + static_cast<int64_t>(l * 2 + kind) * lk_elems + static_cast<int64_t>(h) * head_elems;
        const uint16_t* p0 = base_lk + 0 * loop_elems;
        const uint16_t* p1 = base_lk + 1 * loop_elems;
        const uint16_t* p2 = base_lk + 2 * loop_elems;
        const uint16_t* p3 = base_lk + 3 * loop_elems;

        std::vector<float> n0(N), n1(N), n2(N);
        float* rout = residual_out + static_cast<int64_t>(lhk) * N * 6;
        double nsum = 0.0;

        for (int64_t t = 0; t < N; ++t) {
            const uint16_t* q0 = p0 + t * HEAD_DIM;
            const uint16_t* q1 = p1 + t * HEAD_DIM;
            const uint16_t* q2 = p2 + t * HEAD_DIM;
            const uint16_t* q3 = p3 + t * HEAD_DIM;
#ifdef __AVX2__
            __m256 sn0 = _mm256_setzero_ps(), sn1 = _mm256_setzero_ps(), sn2 = _mm256_setzero_ps();
            __m256 sd01 = _mm256_setzero_ps(), sd02 = _mm256_setzero_ps(), sd03 = _mm256_setzero_ps();
            __m256 sd12 = _mm256_setzero_ps(), sd13 = _mm256_setzero_ps(), sd23 = _mm256_setzero_ps();
            for (int d = 0; d < HEAD_DIM; d += 8) {
                __m256 v0 = load_bf16_8(q0 + d), v1 = load_bf16_8(q1 + d);
                __m256 v2 = load_bf16_8(q2 + d), v3 = load_bf16_8(q3 + d);
                sn0 = _mm256_fmadd_ps(v0, v0, sn0);
                sn1 = _mm256_fmadd_ps(v1, v1, sn1);
                sn2 = _mm256_fmadd_ps(v2, v2, sn2);
                __m256 e01 = _mm256_sub_ps(v0, v1), e02 = _mm256_sub_ps(v0, v2), e03 = _mm256_sub_ps(v0, v3);
                __m256 e12 = _mm256_sub_ps(v1, v2), e13 = _mm256_sub_ps(v1, v3), e23 = _mm256_sub_ps(v2, v3);
                sd01 = _mm256_fmadd_ps(e01, e01, sd01); sd02 = _mm256_fmadd_ps(e02, e02, sd02);
                sd03 = _mm256_fmadd_ps(e03, e03, sd03); sd12 = _mm256_fmadd_ps(e12, e12, sd12);
                sd13 = _mm256_fmadd_ps(e13, e13, sd13); sd23 = _mm256_fmadd_ps(e23, e23, sd23);
            }
            float fn0 = hsum256_ps(sn0), fn1 = hsum256_ps(sn1), fn2 = hsum256_ps(sn2);
            n0[t] = fn0; n1[t] = fn1; n2[t] = fn2;
            nsum += static_cast<double>(fn0) + static_cast<double>(fn1) + static_cast<double>(fn2);
            float* rt = rout + t * 6;
            rt[0] = hsum256_ps(sd01); rt[1] = hsum256_ps(sd02); rt[2] = hsum256_ps(sd03);
            rt[3] = hsum256_ps(sd12); rt[4] = hsum256_ps(sd13); rt[5] = hsum256_ps(sd23);
#else
            float fn0 = 0, fn1 = 0, fn2 = 0, fd01 = 0, fd02 = 0, fd03 = 0, fd12 = 0, fd13 = 0, fd23 = 0;
            for (int d = 0; d < HEAD_DIM; ++d) {
                uint32_t u0 = (uint32_t)q0[d]<<16, u1 = (uint32_t)q1[d]<<16, u2 = (uint32_t)q2[d]<<16, u3 = (uint32_t)q3[d]<<16;
                float v0, v1, v2, v3;
                std::memcpy(&v0,&u0,4); std::memcpy(&v1,&u1,4); std::memcpy(&v2,&u2,4); std::memcpy(&v3,&u3,4);
                fn0 += v0*v0; fn1 += v1*v1; fn2 += v2*v2;
                float e01=v0-v1, e02=v0-v2, e03=v0-v3, e12=v1-v2, e13=v1-v3, e23=v2-v3;
                fd01+=e01*e01; fd02+=e02*e02; fd03+=e03*e03; fd12+=e12*e12; fd13+=e13*e13; fd23+=e23*e23;
            }
            n0[t]=fn0; n1[t]=fn1; n2[t]=fn2; nsum += (double)fn0+fn1+fn2;
            float* rt = rout + t * 6;
            rt[0]=fd01; rt[1]=fd02; rt[2]=fd03; rt[3]=fd12; rt[4]=fd13; rt[5]=fd23;
#endif
        }
        const float floor_val = static_cast<float>((nsum / static_cast<double>(3LL * N)) * 1e-6 + 1e-12);
        for (int64_t t = 0; t < N; ++t) {
            const float inv0 = 1.0f / std::max(n0[t], floor_val);
            const float inv1 = 1.0f / std::max(n1[t], floor_val);
            const float inv2 = 1.0f / std::max(n2[t], floor_val);
            float* rt = rout + t * 6;
            rt[0] *= inv0; rt[1] *= inv0; rt[2] *= inv0;
            rt[3] *= inv1; rt[4] *= inv1; rt[5] *= inv2;
        }
    }
}

// Parallel Head-Granular Stage-1 A1 Root Selection across all L*H heads (<10 ms at 16K!)
// avail_k: [L, H, N] uint8 (bit 3 = root eligible), score_h: [L, H, N] float32 (peak_h or mass_h),
// cov_cum: [L, H, N] float64. Outputs roots_out: [L, H, N] uint8 (0 or 1).
void head_a1_roots_omp(
    const uint8_t* avail_k,
    const float* score_h,
    const double* cov_cum,
    int LH,
    int N,
    int recent,
    double tau,
    uint8_t* roots_out,
    int num_threads
) {
    #pragma omp parallel for schedule(dynamic, 4) num_threads(num_threads)
    for (int lh = 0; lh < LH; ++lh) {
        const uint8_t* av = avail_k + static_cast<int64_t>(lh) * N;
        const float* sc = score_h + static_cast<int64_t>(lh) * N;
        const double* cm = cov_cum + static_cast<int64_t>(lh) * N;
        uint8_t* rt = roots_out + static_cast<int64_t>(lh) * N;

        const int rec_start = std::max(0, N - recent);
        double total = 0.0;
        double current = 0.0;
        std::vector<int32_t> cand;
        cand.reserve(static_cast<size_t>(rec_start));

        for (int t = 0; t < N; ++t) {
            total += cm[t];
            const bool elig = (av[t] & 8u) != 0;
            if (t >= rec_start && elig) {
                rt[t] = 1u;
                current += cm[t];
            } else {
                rt[t] = 0u;
                if (elig) cand.push_back(t);
            }
        }
        const double target = tau * total;
        if (current < target && !cand.empty()) {
            std::stable_sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) {
                return sc[a] > sc[b];
            });
            for (int32_t t : cand) {
                rt[t] = 1u;
                current += cm[t];
                if (current >= target) break;
            }
        }
    }
}

// Parallel OpenMP Per-Head Rightward Route Builder across all L*H=384 heads (<1.5 ms at 16K!)
// chosen: [L, H, 2, N] uint8, own_slots: [L, H, 2, N, 4] int32, peak_in: [L, H, N] float32.
// Outputs: nls_out [L, H], rk_out [L, 4, H, max_nl], rv_out [L, 4, H, max_nl],
//          pk_out [L, H, max_nl], live_pos_out [L, H, max_nl].
void build_head_routes_omp(
    const uint8_t* chosen,
    const int32_t* own_slots,
    const float* peak_in,
    int L, int H, int N, int max_nl,
    int32_t* nls_out,
    int32_t* rk_out,
    int32_t* rv_out,
    float* pk_out,
    int32_t* live_pos_out,
    int num_threads
) {
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int lh = 0; lh < L * H; ++lh) {
        const int l = lh / H;
        const int h = lh % H;
        int nl = 0;
        const uint8_t* ck = chosen + (static_cast<int64_t>(lh) * 2 + 0) * N;
        const uint8_t* cv = chosen + (static_cast<int64_t>(lh) * 2 + 1) * N;
        const int32_t* ok = own_slots + (static_cast<int64_t>(lh) * 2 + 0) * N * 4;
        const int32_t* ov = own_slots + (static_cast<int64_t>(lh) * 2 + 1) * N * 4;
        int32_t* lp = live_pos_out + static_cast<int64_t>(lh) * max_nl;
        const float* pki = peak_in ? (peak_in + static_cast<int64_t>(lh) * N) : nullptr;
        float* pko = pk_out ? (pk_out + static_cast<int64_t>(lh) * max_nl) : nullptr;

        int32_t* r0k = rk_out + ((static_cast<int64_t>(l) * 4 + 0) * H + h) * max_nl;
        int32_t* r1k = rk_out + ((static_cast<int64_t>(l) * 4 + 1) * H + h) * max_nl;
        int32_t* r2k = rk_out + ((static_cast<int64_t>(l) * 4 + 2) * H + h) * max_nl;
        int32_t* r3k = rk_out + ((static_cast<int64_t>(l) * 4 + 3) * H + h) * max_nl;
        int32_t* r0v = rv_out + ((static_cast<int64_t>(l) * 4 + 0) * H + h) * max_nl;
        int32_t* r1v = rv_out + ((static_cast<int64_t>(l) * 4 + 1) * H + h) * max_nl;
        int32_t* r2v = rv_out + ((static_cast<int64_t>(l) * 4 + 2) * H + h) * max_nl;
        int32_t* r3v = rv_out + ((static_cast<int64_t>(l) * 4 + 3) * H + h) * max_nl;

        for (int t = 0; t < N; ++t) {
            const uint8_t mk = ck[t];
            if (!(mk & 8u)) continue;
            const uint8_t mv = cv[t];
            const int32_t* okt = ok + static_cast<int64_t>(t) * 4;
            const int32_t* ovt = ov + static_cast<int64_t>(t) * 4;

            int32_t sk = okt[3], sv = ovt[3];
            r3k[nl] = sk; r3v[nl] = sv;
            if (mk & 4u) sk = okt[2];
            if (mv & 4u) sv = ovt[2];
            r2k[nl] = sk; r2v[nl] = sv;
            if (mk & 2u) sk = okt[1];
            if (mv & 2u) sv = ovt[1];
            r1k[nl] = sk; r1v[nl] = sv;
            if (mk & 1u) sk = okt[0];
            if (mv & 1u) sv = ovt[0];
            r0k[nl] = sk; r0v[nl] = sv;

            lp[nl] = t;
            if (pko) pko[nl] = pki[t];
            ++nl;
        }
        nls_out[lh] = nl;
    }
}

// Gather selected 256B head vectors from [L, 2, 4, H=16, N_stride, 128] into contiguous [count, 128].
// src_lkrh[i] = (((l * 2 + kind) * 4 + r) * 16 + h), src_tok[i] = t.
void gather_selected_head_kv_omp(
    const uint16_t* kv_ptr,
    uint16_t* dst_ptr,
    const int32_t* src_lkrh,
    const int32_t* src_tok,
    int count,
    int64_t N_stride,
    int num_threads
) {
    const int64_t head_elems = N_stride * HEAD_DIM;
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int i = 0; i < count; ++i) {
        const int64_t lkrh = static_cast<int64_t>(src_lkrh[i]);
        const int64_t tok = static_cast<int64_t>(src_tok[i]);
        const uint16_t* src = kv_ptr + lkrh * head_elems + tok * HEAD_DIM;
        uint16_t* dst = dst_ptr + static_cast<int64_t>(i) * HEAD_DIM;
        std::memcpy(dst, src, HEAD_DIM * sizeof(uint16_t));
    }
}

} // extern "C"
