// Native NVIDIA A100 (sm_80) Pure-GPU End-to-End Compression Solver for PrismKV (Head-A2KV v4-Joint, SP_G10_C64).
// Compile: /usr/local/cuda-12.4/bin/nvcc -O3 -arch=sm_80 --shared -Xcompiler -fPIC -o libprismkv_gpu_solver.so prismkv_gpu_solver.cu
//
// ZERO D2H/H2D copy! ZERO CPU OpenMP bottleneck! ZERO host-device sync inside dual solver!
//   1. obs_row_lse_bf16_kernel + obs_accum_stats_bf16_kernel : Fused BF16 causal softmax + recency-weighted cov/cov2/peak
//   2. compute_6pair_abs_layer_bf16_kernel                   : 1-pass half-warp LDG.E.128 6-pair L2^2 + norm2
//   3. select_anchors_v4j_cuda_kernel                        : Sink-proof shape-normalized unrestricted anchor a_K, a_V in {0..3}
//   4. solve_v4_joint_k0_cuda (4-pass IEEE-754 Radix Dual)   : Exact lower-convex-hull + bit-exact ULP radix Lagrange solver
//   5. materialize_and_route_layer_bf16_kernel               : Fused On-Manifold K / Voronoi Centroid V -> KV_vec_slab + Route_k/v

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {

__device__ __constant__ int8_t D_PAIR_IDX[4][4] = {
    {-1,  0,  1,  2},
    { 0, -1,  3,  4},
    { 1,  3, -1,  5},
    { 2,  4,  5, -1},
};

__device__ __constant__ uint8_t D_LEGAL_1[4][8] = {
    { 1,  3,  5,  7,  9, 11, 13, 15}, // a = 0 (bit 0 set)
    { 2,  3,  6,  7, 10, 11, 14, 15}, // a = 1 (bit 1 set)
    { 4,  5,  6,  7, 12, 13, 14, 15}, // a = 2 (bit 2 set)
    { 8,  9, 10, 11, 12, 13, 14, 15}, // a = 3 (bit 3 set)
};

__device__ __constant__ uint8_t D_MASK_POP[16] = {
    0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
};

__device__ __forceinline__ float halfwarp_sum_f32(float v, unsigned mask) {
    v += __shfl_xor_sync(mask, v, 8, 16);
    v += __shfl_xor_sync(mask, v, 4, 16);
    v += __shfl_xor_sync(mask, v, 2, 16);
    v += __shfl_xor_sync(mask, v, 1, 16);
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float d_medoid_err(uint8_t m, const float dt[6], const float wt[4]) {
    float err = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (m & (1u << r)) continue;
        float best = 1e38f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (m & (1u << j)) {
                float dij = dt[D_PAIR_IDX[r][j]];
                if (dij < best) best = dij;
            }
        }
        err += wt[r] * best;
    }
    return err;
}

__device__ __forceinline__ float d_centroid_err(uint8_t m, const float dt[6], const float wt[4]) {
    int owner[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (m & (1u << r)) {
            owner[r] = r;
        } else {
            int bj = -1;
            float best = 1e38f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (m & (1u << j)) {
                    float dij = dt[D_PAIR_IDX[r][j]];
                    if (dij < best) { best = dij; bj = j; }
                }
            }
            owner[r] = bj;
        }
    }
    float err = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (!(m & (1u << j))) continue;
        int mem[4];
        int nm = 0;
        float Wc = 0.0f;
        #pragma unroll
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
                pair_sum += wt[mem[a]] * wt[mem[b]] * dt[D_PAIR_IDX[mem[a]][mem[b]]];
            }
        }
        err += pair_sum / Wc;
    }
    return err;
}

// ==============================================================================
// 1. Fused Observation Stats: Causal Row-LSE + Register-Accumulated cov/cov2/peak
// ==============================================================================
__global__ void obs_row_lse_bf16_kernel(
    const __nv_bfloat16* __restrict__ Sc,  // [H, C, N] raw q @ k^T
    float* __restrict__ Lse,               // [H, C]
    float scaling,
    int qs,
    int C,
    int N
) {
    const int h = blockIdx.x;
    const int c = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int len = min(N, qs + c + 1);
    const __nv_bfloat16* row = Sc + (static_cast<int64_t>(h) * C + c) * N;

    float lmax = -INFINITY;
    for (int t = tid; t < len; t += 256) {
        float v = __bfloat162float(row[t]) * scaling;
        if (v > lmax) lmax = v;
    }
    lmax = warp_max_f32(lmax);
    __shared__ float s_buf[8];
    if (lane == 0) s_buf[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? s_buf[lane] : -INFINITY;
        m = warp_max_f32(m);
        if (lane == 0) s_buf[0] = m;
    }
    __syncthreads();
    const float rmax = s_buf[0];

    float lsum = 0.0f;
    for (int t = tid; t < len; t += 256) {
        float v = __bfloat162float(row[t]) * scaling;
        lsum += __expf(v - rmax);
    }
    lsum = warp_sum_f32(lsum);
    if (lane == 0) s_buf[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? s_buf[lane] : 0.0f;
        s = warp_sum_f32(s);
        if (lane == 0) {
            Lse[h * C + c] = rmax + __logf(fmaxf(s, 1e-38f));
        }
    }
}

__global__ void obs_accum_stats_bf16_kernel(
    const __nv_bfloat16* __restrict__ Sc,    // [H, C, N]
    const float* __restrict__ Lse,           // [H, C]
    const float* __restrict__ Omega_all,     // [C] or nullptr
    const float* __restrict__ Omega_pk,      // [C] or nullptr
    double* __restrict__ Cov_acc,            // [H, N]
    double* __restrict__ Cov2_acc,           // [H, N]
    float* __restrict__ Peak_acc,            // [H, N]
    float scaling,
    int qs,
    int C,
    int N,
    int first_chunk
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int t = static_cast<int>(blockIdx.y) * 256 + tid;

    __shared__ float s_lse[512];
    __shared__ float s_wq[512];
    __shared__ float s_wpk[512];
    for (int ci = tid; ci < C; ci += 256) {
        s_lse[ci] = Lse[h * C + ci];
        s_wq[ci] = Omega_all ? Omega_all[ci] : 1.0f;
        s_wpk[ci] = Omega_pk ? Omega_pk[ci] : 1.0f;
    }
    __syncthreads();
    if (t >= N) return;

    const int64_t hn_idx = static_cast<int64_t>(h) * N + t;
    const int c_start = (t > qs) ? (t - qs) : 0;
    if (c_start >= C) {
        if (first_chunk) {
            Cov_acc[hn_idx] = 0.0;
            Cov2_acc[hn_idx] = 0.0;
            Peak_acc[hn_idx] = 0.0f;
        }
        return;
    }

    double cov = first_chunk ? 0.0 : Cov_acc[hn_idx];
    double cov2 = first_chunk ? 0.0 : Cov2_acc[hn_idx];
    float pk = first_chunk ? 0.0f : Peak_acc[hn_idx];

    const __nv_bfloat16* base = Sc + static_cast<int64_t>(h) * C * N + t;
    for (int c = c_start; c < C; ++c) {
        float v = __bfloat162float(base[static_cast<int64_t>(c) * N]) * scaling;
        float p = __expf(v - s_lse[c]);
        double wq = static_cast<double>(s_wq[c]);
        cov += static_cast<double>(p) * wq;
        cov2 += static_cast<double>(p) * static_cast<double>(p) * wq;
        float pv = p * s_wpk[c];
        if (pv > pk) pk = pv;
    }

    Cov_acc[hn_idx] = cov;
    Cov2_acc[hn_idx] = cov2;
    Peak_acc[hn_idx] = pk;
}

// ==============================================================================
// 2. Single-Pass 128-bit Coalesced 6-Pair Squared L2 Distance + Norm2 Kernel
//    Grid: (H, cdiv(N, 16)), Block: 256 (16 half-warps x 16 lanes of uint4)
// ==============================================================================
__global__ void compute_6pair_abs_layer_bf16_kernel(
    const __nv_bfloat16* __restrict__ X0,  // [H, N, 128]
    const __nv_bfloat16* __restrict__ X1,  // [H, N, 128]
    const __nv_bfloat16* __restrict__ X2,  // [H, N, 128]
    const __nv_bfloat16* __restrict__ X3,  // [H, N, 128]
    float* __restrict__ D6_out,            // [H, 2, N, 6] if num_kinds==2 else [H, N, 6]
    double* __restrict__ Norm2_acc,        // [H, 2] if num_kinds==2 else [H]
    int H,
    int64_t N,
    int kind,
    int num_kinds
) {
    const int h = blockIdx.x;
    const int hw = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const unsigned hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
    const int64_t t = static_cast<int64_t>(blockIdx.y) * 16 + hw;
    const int64_t hk = static_cast<int64_t>(h) * num_kinds + kind;

    __shared__ double s_n2[16];
    float n2_sum = 0.0f;

    if (t < N) {
        const int64_t vec_off = (static_cast<int64_t>(h) * N + t) * 16 + lane;
        const uint4 u0 = reinterpret_cast<const uint4*>(X0)[vec_off];
        const uint4 u1 = reinterpret_cast<const uint4*>(X1)[vec_off];
        const uint4 u2 = reinterpret_cast<const uint4*>(X2)[vec_off];
        const uint4 u3 = reinterpret_cast<const uint4*>(X3)[vec_off];

        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);

        float d01 = 0.0f, d02 = 0.0f, d03 = 0.0f, d12 = 0.0f, d13 = 0.0f, d23 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(b0[i]);
            float2 f1 = __bfloat1622float2(b1[i]);
            float2 f2 = __bfloat1622float2(b2[i]);
            float2 f3 = __bfloat1622float2(b3[i]);

            float x0a = f0.x, x1a = f1.x, x2a = f2.x, x3a = f3.x;
            n2_sum += x0a * x0a + x1a * x1a + x2a * x2a + x3a * x3a;
            float t01 = x0a - x1a, t02 = x0a - x2a, t03 = x0a - x3a;
            float t12 = x1a - x2a, t13 = x1a - x3a, t23 = x2a - x3a;
            d01 += t01 * t01; d02 += t02 * t02; d03 += t03 * t03;
            d12 += t12 * t12; d13 += t13 * t13; d23 += t23 * t23;

            float x0b = f0.y, x1b = f1.y, x2b = f2.y, x3b = f3.y;
            n2_sum += x0b * x0b + x1b * x1b + x2b * x2b + x3b * x3b;
            t01 = x0b - x1b; t02 = x0b - x2b; t03 = x0b - x3b;
            t12 = x1b - x2b; t13 = x1b - x3b; t23 = x2b - x3b;
            d01 += t01 * t01; d02 += t02 * t02; d03 += t03 * t03;
            d12 += t12 * t12; d13 += t13 * t13; d23 += t23 * t23;
        }

        d01 = halfwarp_sum_f32(d01, hw_mask);
        d02 = halfwarp_sum_f32(d02, hw_mask);
        d03 = halfwarp_sum_f32(d03, hw_mask);
        d12 = halfwarp_sum_f32(d12, hw_mask);
        d13 = halfwarp_sum_f32(d13, hw_mask);
        d23 = halfwarp_sum_f32(d23, hw_mask);
        n2_sum = halfwarp_sum_f32(n2_sum, hw_mask);

        if (lane == 0) {
            float* dst = D6_out + (hk * N + t) * 6;
            dst[0] = d01; dst[1] = d02; dst[2] = d03;
            dst[3] = d12; dst[4] = d13; dst[5] = d23;
            s_n2[hw] = static_cast<double>(n2_sum);
        }
    } else if (lane == 0) {
        s_n2[hw] = 0.0;
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) tot += s_n2[i];
        if (tot > 0.0) atomicAdd(&Norm2_acc[hk], tot);
    }
}

// ==============================================================================
// 3. Unrestricted Sink-Proof Shape-Normalized Anchor Selection (a_K, a_V in {0..3})
//    Grid: (L * H * 2), Block: 256
// ==============================================================================
__global__ void select_anchors_v4j_cuda_kernel(
    const float* __restrict__ D6,        // [L, H, 2, N, 6]
    const float* __restrict__ WK,        // [L, H, N, 4] (already normalized over t >= t_start if needed)
    const float* __restrict__ WV,        // [L, H, N, 4]
    int L,
    int H,
    int64_t N,
    int64_t t_start,
    int restrict_23,
    uint8_t* __restrict__ Out_anc        // [L, H, 2]
) {
    const int lhk = blockIdx.x;
    const int l = lhk / (H * 2);
    const int rem = lhk % (H * 2);
    const int h = rem / 2;
    const int kind = rem % 2;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const float* d_base = D6 + static_cast<int64_t>(lhk) * N * 6;
    const float* w_base = (kind == 0 ? WK : WV) + static_cast<int64_t>(l * H + h) * N * 4;

    double e0 = 0.0, e1 = 0.0, e2 = 0.0, e3 = 0.0;
    for (int64_t t = t_start + tid; t < N; t += 256) {
        const float* dt = d_base + t * 6;
        const float* wt = w_base + t * 4;
        float d01 = dt[0], d02 = dt[1], d03 = dt[2], d12 = dt[3], d13 = dt[4], d23 = dt[5];
        float inv_s = 1.0f / fmaxf(d01 + d02 + d03 + d12 + d13 + d23, 1e-8f);
        double w0 = static_cast<double>(wt[0]);
        double w1 = static_cast<double>(wt[1]);
        double w2 = static_cast<double>(wt[2]);
        double w3 = static_cast<double>(wt[3]);

        if (!restrict_23) {
            e0 += w1 * static_cast<double>(d01 * inv_s) + w2 * static_cast<double>(d02 * inv_s) + w3 * static_cast<double>(d03 * inv_s);
            e1 += w0 * static_cast<double>(d01 * inv_s) + w2 * static_cast<double>(d12 * inv_s) + w3 * static_cast<double>(d13 * inv_s);
        }
        e2 += w0 * static_cast<double>(d02 * inv_s) + w1 * static_cast<double>(d12 * inv_s) + w3 * static_cast<double>(d23 * inv_s);
        e3 += w0 * static_cast<double>(d03 * inv_s) + w1 * static_cast<double>(d13 * inv_s) + w2 * static_cast<double>(d23 * inv_s);
    }

    e0 = warp_sum_f64(e0);
    e1 = warp_sum_f64(e1);
    e2 = warp_sum_f64(e2);
    e3 = warp_sum_f64(e3);

    __shared__ double s_e[4][8];
    if (lane == 0) {
        s_e[0][wid] = e0; s_e[1][wid] = e1; s_e[2][wid] = e2; s_e[3][wid] = e3;
    }
    __syncthreads();
    if (tid == 0) {
        double tot[4] = {0.0, 0.0, 0.0, 0.0};
        for (int w = 0; w < 8; ++w) {
            tot[0] += s_e[0][w]; tot[1] += s_e[1][w]; tot[2] += s_e[2][w]; tot[3] += s_e[3][w];
        }
        int start_a = restrict_23 ? 2 : 0;
        double best_e = 1e300;
        uint8_t best_a = 3;
        for (int a = start_a; a < 4; ++a) {
            if (tot[a] < best_e) {
                best_e = tot[a];
                best_a = static_cast<uint8_t>(a);
            }
        }
        Out_anc[lhk] = best_a;
    }
}

// ==============================================================================
// 4. Exact Global Convex-Hull Dual Solver via 4-Pass IEEE-754 Radix Selection
//    State layout d_state[8] (int64_t):
//      [0] total_base_s
//      [1] max_possible_extra
//      [2] rem_extra (after pass 3: rem_ties)
//      [3] prefix (uint32_t bit prefix -> after pass 3: exact u_star)
//      [4] mode (0 = all base, 1 = all max, 2 = active radix search)
// ==============================================================================
__global__ void v4j_build_hulls_and_hist0_kernel(
    const float* __restrict__ D6,            // [L, H, 2, N, 6]
    const float* __restrict__ Scale_lhk,     // [L, H, 2]
    const float* __restrict__ WK,            // [L, H, N, 4]
    const float* __restrict__ WV,            // [L, H, N, 4]
    const float* __restrict__ Evict_cost,    // [L, H, N]
    const uint8_t* __restrict__ Avail,       // [L, H, 2, N] or nullptr (all 15)
    const uint8_t* __restrict__ Eligible,    // [L, H, N] or nullptr (all 1)
    const uint8_t* __restrict__ Anchor_lhk,  // [L, H, 2]
    int L,
    int H,
    int64_t N,
    int64_t sink_end,
    int64_t recent_start,
    int k_centroid,
    int v_centroid,
    int allow_evict,
    int evict_additive,
    uint16_t* __restrict__ Hull_base,        // [M]
    uint32_t* __restrict__ Hull_u,           // [7, M] SoA
    uint16_t* __restrict__ Hull_meta,        // [7, M] SoA
    unsigned long long* __restrict__ G_hist, // [256]
    unsigned long long* __restrict__ D_state // [8]
) {
    const int64_t M = static_cast<int64_t>(L) * H * N;
    const int tid = threadIdx.x;

    __shared__ uint32_t s_hist[256];
    __shared__ unsigned long long s_base_s;
    __shared__ unsigned long long s_max_extra;
    s_hist[tid] = 0u;
    if (tid == 0) { s_base_s = 0ull; s_max_extra = 0ull; }
    __syncthreads();

    uint64_t loc_base_s = 0ull;
    uint64_t loc_max_extra = 0ull;

    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid; idx < M; idx += stride) {
        if (Eligible && !Eligible[idx]) {
            Hull_base[idx] = 0u;
            continue;
        }
        const int64_t lh = idx / N;
        const int64_t t = idx % N;
        const int aK = static_cast<int>(Anchor_lhk[lh * 2 + 0]);
        const int aV = static_cast<int>(Anchor_lhk[lh * 2 + 1]);
        const int64_t gk = (lh * 2 + 0) * N + t;
        const int64_t gv = (lh * 2 + 1) * N + t;
        const uint8_t avK = Avail ? Avail[gk] : 15u;
        const uint8_t avV = Avail ? Avail[gv] : 15u;
        const float scK = Scale_lhk[lh * 2 + 0];
        const float scV = Scale_lhk[lh * 2 + 1];

        float dKt[6], dVt[6], wKt[4], wVt[4];
        const float* pK = D6 + gk * 6;
        const float* pV = D6 + gv * 6;
        const float* pwK = WK + idx * 4;
        const float* pwV = WV + idx * 4;
        #pragma unroll
        for (int i = 0; i < 6; ++i) { dKt[i] = pK[i]; dVt[i] = pV[i]; }
        #pragma unroll
        for (int i = 0; i < 4; ++i) { wKt[i] = pwK[i]; wVt[i] = pwV[i]; }

        float eK_best[5] = {1e38f, 1e38f, 1e38f, 1e38f, 1e38f};
        float eV_best[5] = {1e38f, 1e38f, 1e38f, 1e38f, 1e38f};
        uint8_t mK_best[5] = {255, 255, 255, 255, 255};
        uint8_t mV_best[5] = {255, 255, 255, 255, 255};

        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            uint8_t m = D_LEGAL_1[aK][mi];
            if ((avK & m) == m) {
                float e = (k_centroid ? d_centroid_err(m, dKt, wKt) : d_medoid_err(m, dKt, wKt)) * scK;
                int k = D_MASK_POP[m];
                if (e < eK_best[k]) { eK_best[k] = e; mK_best[k] = m; }
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            uint8_t m = D_LEGAL_1[aV][mi];
            if ((avV & m) == m) {
                float e = (v_centroid ? d_centroid_err(m, dVt, wVt) : d_medoid_err(m, dVt, wVt)) * scV;
                int k = D_MASK_POP[m];
                if (e < eV_best[k]) { eV_best[k] = e; mV_best[k] = m; }
            }
        }

        bool anyK = (mK_best[1] <= 15 || mK_best[2] <= 15 || mK_best[3] <= 15 || mK_best[4] <= 15);
        bool anyV = (mV_best[1] <= 15 || mV_best[2] <= 15 || mV_best[3] <= 15 || mV_best[4] <= 15);
        if (!anyK) {
            uint8_t fb = avK ? avK : static_cast<uint8_t>(1u << aK);
            int k = D_MASK_POP[fb];
            eK_best[k] = 0.0f; mK_best[k] = fb;
        }
        if (!anyV) {
            uint8_t fb = avV ? avV : static_cast<uint8_t>(1u << aV);
            int k = D_MASK_POP[fb];
            eV_best[k] = 0.0f; mV_best[k] = fb;
        }

        float best_e[9];
        uint8_t best_mk[9], best_mv[9];
        #pragma unroll
        for (int s = 0; s <= 8; ++s) { best_e[s] = 1e38f; best_mk[s] = 255; best_mv[s] = 255; }
        int min_live_s = 9;
        #pragma unroll
        for (int kK = 1; kK <= 4; ++kK) {
            if (mK_best[kK] > 15) continue;
            #pragma unroll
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

        int ss[9], cnt = 0;
        float es[9];
        uint8_t pks[9], pvs[9];
        const bool is_prot = (t < sink_end) || (t >= recent_start);

        if (allow_evict && !is_prot && min_live_s <= 8) {
            float evc = Evict_cost[idx];
            if (evc < 1e-12f) evc = 1e-12f;
            if (evict_additive == 3) {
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
                if (evict_additive == 2) e0 = evc;
                else if (evict_additive == 1) e0 = best_e[min_live_s] + evc;
                else e0 = fmaxf(best_e[min_live_s] + 1e-9f, evc);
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

        // Exact lower convex hull (identical to solve_v4_joint_k0_omp)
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

        uint8_t base_s = static_cast<uint8_t>(hs[0]);
        uint8_t base_mk = hmk[0];
        uint8_t base_mv = hmv[0];
        uint8_t n_segs = 0;
        uint8_t last_s_hi = base_s;

        for (int i = 0; i + 1 < hm; ++i) {
            float slope = (he[i] - he[i + 1]) / static_cast<float>(hs[i + 1] - hs[i]);
            if (slope > 0.0f) {
                uint32_t u = __float_as_uint(slope);
                uint32_t ds = static_cast<uint32_t>(hs[i + 1] - hs[i]);
                uint16_t meta = static_cast<uint16_t>(
                    (ds & 0xFu) |
                    ((static_cast<uint32_t>(hmk[i + 1]) & 0xFu) << 4) |
                    ((static_cast<uint32_t>(hmv[i + 1]) & 0xFu) << 8) |
                    ((static_cast<uint32_t>(hs[i + 1]) & 0xFu) << 12)
                );
                Hull_u[static_cast<int64_t>(n_segs) * M + idx] = u;
                Hull_meta[static_cast<int64_t>(n_segs) * M + idx] = meta;
                atomicAdd(&s_hist[u >> 24], ds);
                last_s_hi = static_cast<uint8_t>(hs[i + 1]);
                n_segs++;
            }
        }

        Hull_base[idx] = static_cast<uint16_t>(
            (static_cast<uint32_t>(base_s) & 0xFu) |
            ((static_cast<uint32_t>(base_mk) & 0xFu) << 4) |
            ((static_cast<uint32_t>(base_mv) & 0xFu) << 8) |
            ((static_cast<uint32_t>(n_segs) & 0xFu) << 12)
        );
        loc_base_s += static_cast<uint64_t>(base_s);
        loc_max_extra += static_cast<uint64_t>(last_s_hi - base_s);
    }

    if (loc_base_s > 0ull) atomicAdd(&s_base_s, static_cast<unsigned long long>(loc_base_s));
    if (loc_max_extra > 0ull) atomicAdd(&s_max_extra, static_cast<unsigned long long>(loc_max_extra));
    __syncthreads();

    uint32_t hval = s_hist[tid];
    if (hval > 0u) atomicAdd(&G_hist[tid], static_cast<unsigned long long>(hval));
    if (tid == 0) {
        if (s_base_s > 0ull) atomicAdd(&D_state[0], s_base_s);
        if (s_max_extra > 0ull) atomicAdd(&D_state[1], s_max_extra);
    }
}

__global__ void v4j_radix_select_bucket_kernel(
    unsigned long long* __restrict__ G_hist, // [256]
    unsigned long long* __restrict__ D_state,// [8]
    int64_t total_budget_vecs,
    int pass_idx                             // 0, 1, 2, 3 (shift = 24, 16, 8, 0)
) {
    if (threadIdx.x != 0) return;

    if (pass_idx == 0) {
        int64_t total_base_s = static_cast<int64_t>(D_state[0]);
        int64_t max_extra = static_cast<int64_t>(D_state[1]);
        int64_t free_extra = total_budget_vecs - total_base_s;
        if (free_extra <= 0 || max_extra <= 0) {
            D_state[4] = 0ull; // mode = all base
            D_state[2] = 0ull;
            D_state[3] = 0ull;
            for (int b = 0; b < 256; ++b) G_hist[b] = 0ull;
            return;
        }
        if (free_extra >= max_extra) {
            D_state[4] = 1ull; // mode = all max
            D_state[2] = 0ull;
            D_state[3] = 0ull;
            for (int b = 0; b < 256; ++b) G_hist[b] = 0ull;
            return;
        }
        D_state[4] = 2ull; // active radix search
        D_state[2] = static_cast<unsigned long long>(free_extra);
        D_state[3] = 0ull;
    }

    if (D_state[4] != 2ull) {
        for (int b = 0; b < 256; ++b) G_hist[b] = 0ull;
        return;
    }

    const int shift = 24 - pass_idx * 8;
    const unsigned long long rem = D_state[2];
    unsigned long long cum = 0ull;
    uint32_t chosen_b = 0u;
    for (int b = 255; b >= 0; --b) {
        unsigned long long c = G_hist[b];
        if (cum + c >= rem) {
            chosen_b = static_cast<uint32_t>(b);
            break;
        }
        cum += c;
    }
    D_state[2] = rem - cum;
    D_state[3] = static_cast<unsigned long long>(static_cast<uint32_t>(D_state[3]) | (chosen_b << shift));
    for (int b = 0; b < 256; ++b) G_hist[b] = 0ull;
}

__global__ void v4j_radix_hist_pass_kernel(
    const uint16_t* __restrict__ Hull_base,  // [M]
    const uint32_t* __restrict__ Hull_u,     // [7, M]
    const uint16_t* __restrict__ Hull_meta,  // [7, M]
    int64_t M,
    const unsigned long long* __restrict__ D_state,
    int pass_idx,                            // 1, 2, 3 (shift = 16, 8, 0)
    unsigned long long* __restrict__ G_hist  // [256]
) {
    if (D_state[4] != 2ull) return;

    const int tid = threadIdx.x;
    const int shift = 24 - pass_idx * 8;
    const uint32_t prefix = static_cast<uint32_t>(D_state[3]);
    const uint32_t prefix_mask = ~((1u << (shift + 8)) - 1u);

    __shared__ uint32_t s_hist[256];
    s_hist[tid] = 0u;
    __syncthreads();

    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid; idx < M; idx += stride) {
        const uint8_t n_segs = static_cast<uint8_t>(Hull_base[idx] >> 12);
        for (int j = 0; j < n_segs; ++j) {
            uint32_t u = Hull_u[static_cast<int64_t>(j) * M + idx];
            if (u < prefix) break;  // Strictly decreasing slopes -> early exit!
            if ((u & prefix_mask) == prefix) {
                uint32_t ds = static_cast<uint32_t>(Hull_meta[static_cast<int64_t>(j) * M + idx] & 0xFu);
                atomicAdd(&s_hist[(u >> shift) & 0xFFu], ds);
            }
        }
    }
    __syncthreads();
    uint32_t hval = s_hist[tid];
    if (hval > 0u) atomicAdd(&G_hist[tid], static_cast<unsigned long long>(hval));
}

__global__ void v4j_assign_masks_kernel(
    const uint16_t* __restrict__ Hull_base,  // [M]
    const uint32_t* __restrict__ Hull_u,     // [7, M]
    const uint16_t* __restrict__ Hull_meta,  // [7, M]
    int L,
    int H,
    int64_t N,
    unsigned long long* __restrict__ D_state,// [8]
    uint8_t* __restrict__ Out_mask           // [L, H, 2, N]
) {
    const int64_t M = static_cast<int64_t>(L) * H * N;
    const uint64_t mode = D_state[4];
    const uint32_t u_star = static_cast<uint32_t>(D_state[3]);

    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < M; idx += stride) {
        const uint16_t hb = Hull_base[idx];
        uint8_t mk = static_cast<uint8_t>((hb >> 4) & 0xFu);
        uint8_t mv = static_cast<uint8_t>((hb >> 8) & 0xFu);
        const uint8_t n_segs = static_cast<uint8_t>(hb >> 12);

        if (mode == 1ull && n_segs > 0) {
            uint16_t meta = Hull_meta[static_cast<int64_t>(n_segs - 1) * M + idx];
            mk = static_cast<uint8_t>((meta >> 4) & 0xFu);
            mv = static_cast<uint8_t>((meta >> 8) & 0xFu);
        } else if (mode == 2ull && n_segs > 0) {
            for (int j = 0; j < n_segs; ++j) {
                uint32_t u = Hull_u[static_cast<int64_t>(j) * M + idx];
                if (u > u_star) {
                    uint16_t meta = Hull_meta[static_cast<int64_t>(j) * M + idx];
                    mk = static_cast<uint8_t>((meta >> 4) & 0xFu);
                    mv = static_cast<uint8_t>((meta >> 8) & 0xFu);
                } else if (u == u_star) {
                    uint16_t meta = Hull_meta[static_cast<int64_t>(j) * M + idx];
                    unsigned long long ds = static_cast<unsigned long long>(meta & 0xFu);
                    unsigned long long old_r = atomicAdd(&D_state[2], 0ull);
                    while (old_r >= ds) {
                        unsigned long long prev = atomicCAS(&D_state[2], old_r, old_r - ds);
                        if (prev == old_r) {
                            mk = static_cast<uint8_t>((meta >> 4) & 0xFu);
                            mv = static_cast<uint8_t>((meta >> 8) & 0xFu);
                            break;
                        }
                        old_r = prev;
                    }
                    break;
                } else {
                    break;
                }
            }
        }

        const int64_t lh = idx / N;
        const int64_t t = idx % N;
        Out_mask[(lh * 2 + 0) * N + t] = mk;
        Out_mask[(lh * 2 + 1) * N + t] = mv;
    }
}

// ==============================================================================
// 5. Fused GPU Materialization (On-Manifold K + Voronoi Centroid V) & Route Builder
//    Writes directly into KV_vec_slab [MAX_VECS, 128] + Route_k/v [4, H, cap_live] + Peak + Live_pos!
//    Grid: (H * 2, cdiv(N, 16)), Block: 256 (16 half-warps x 16 lanes)
// ==============================================================================
__global__ void materialize_and_route_layer_bf16_kernel(
    const __nv_bfloat16* __restrict__ K0,
    const __nv_bfloat16* __restrict__ K1,
    const __nv_bfloat16* __restrict__ K2,
    const __nv_bfloat16* __restrict__ K3,
    const __nv_bfloat16* __restrict__ V0,
    const __nv_bfloat16* __restrict__ V1,
    const __nv_bfloat16* __restrict__ V2,
    const __nv_bfloat16* __restrict__ V3,
    const uint8_t* __restrict__ Chosen_l,      // [H, 2, N]
    const float* __restrict__ D6_l,            // [H, 2, N, 6]
    const float* __restrict__ WK_l,            // [H, N, 4]
    const float* __restrict__ WV_l,            // [H, N, 4]
    const float* __restrict__ Peak_lh_l,       // [H, N] or nullptr
    const uint8_t* __restrict__ Anchor_l,      // [H, 2]
    const int32_t* __restrict__ Live_idx_l,    // [H, N]
    const int64_t* __restrict__ Vec_off_l,     // [H, 2, N]
    int64_t slab_base_offset,
    int k_centroid,
    int v_centroid,
    int H,
    int64_t N,
    int64_t cap_live,
    __nv_bfloat16* __restrict__ KV_vec_slab,   // [MAX_VECS, 128]
    int32_t* __restrict__ Route_k_l,           // [4, H, cap_live]
    int32_t* __restrict__ Route_v_l,           // [4, H, cap_live]
    float* __restrict__ Peak_acc_l,            // [H, cap_live] or nullptr
    int32_t* __restrict__ Live_pos_l           // [H, cap_live] or nullptr
) {
    const int hk = blockIdx.x;
    const int h = hk >> 1;
    const int kind = hk & 1;
    const int hw = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int64_t t = static_cast<int64_t>(blockIdx.y) * 16 + hw;
    if (t >= N) return;

    const int64_t hkn_idx = (static_cast<int64_t>(h) * 2 + kind) * N + t;
    const uint8_t m = Chosen_l[hkn_idx];
    if (m == 0u) return;

    const bool do_cent = (kind == 0) ? (k_centroid != 0) : (v_centroid != 0);
    const __nv_bfloat16* srcs[4] = {
        (kind == 0 ? K0 : V0),
        (kind == 0 ? K1 : V1),
        (kind == 0 ? K2 : V2),
        (kind == 0 ? K3 : V3),
    };

    const float* dt = D6_l + hkn_idx * 6;
    const int anc = static_cast<int>(Anchor_l[h * 2 + kind]);
    int owner[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (m & (1u << r)) {
            owner[r] = r;
        } else {
            int bj = anc;
            float best = 1e38f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (m & (1u << j)) {
                    float dij = dt[D_PAIR_IDX[r][j]];
                    if (dij < best) { best = dij; bj = j; }
                }
            }
            owner[r] = bj;
        }
    }

    int32_t base_sid = static_cast<int32_t>(slab_base_offset + Vec_off_l[hkn_idx]);
    int32_t kept_sid[4] = {-1, -1, -1, -1};
    int32_t cur_sid = base_sid;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (m & (1u << j)) {
            kept_sid[j] = cur_sid++;
        }
    }

    const int64_t src_vec_off = (static_cast<int64_t>(h) * N + t) * 16 + lane;
    if (!do_cent || m == 15u) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (m & (1u << j)) {
                uint4 v = reinterpret_cast<const uint4*>(srcs[j])[src_vec_off];
                reinterpret_cast<uint4*>(KV_vec_slab + static_cast<int64_t>(kept_sid[j]) * 128)[lane] = v;
            }
        }
    } else {
        const float* wt = (kind == 0 ? WK_l : WV_l) + (static_cast<int64_t>(h) * N + t) * 4;
        uint4 u_all[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            u_all[r] = reinterpret_cast<const uint4*>(srcs[r])[src_vec_off];
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (!(m & (1u << j))) continue;
            int mem[4], nm = 0;
            float Wc = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (owner[r] == j) {
                    mem[nm++] = r;
                    Wc += wt[r];
                }
            }
            if (nm == 1) {
                reinterpret_cast<uint4*>(KV_vec_slab + static_cast<int64_t>(kept_sid[j]) * 128)[lane] = u_all[j];
            } else {
                float wf[4];
                if (Wc <= 1e-18f) {
                    float inv_nm = 1.0f / static_cast<float>(nm);
                    for (int a = 0; a < nm; ++a) wf[a] = inv_nm;
                } else {
                    float invW = 1.0f / Wc;
                    for (int a = 0; a < nm; ++a) wf[a] = wt[mem[a]] * invW;
                }
                uint4 out_u;
                __nv_bfloat162* out_b = reinterpret_cast<__nv_bfloat162*>(&out_u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float ax = 0.0f, ay = 0.0f;
                    for (int a = 0; a < nm; ++a) {
                        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&u_all[mem[a]]);
                        float2 f = __bfloat1622float2(sb[i]);
                        ax += wf[a] * f.x;
                        ay += wf[a] * f.y;
                    }
                    out_b[i] = __floats2bfloat162_rn(ax, ay);
                }
                reinterpret_cast<uint4*>(KV_vec_slab + static_cast<int64_t>(kept_sid[j]) * 128)[lane] = out_u;
            }
        }
    }

    if (lane == 0) {
        const int64_t li = static_cast<int64_t>(Live_idx_l[static_cast<int64_t>(h) * N + t]);
        int32_t* r_dst = (kind == 0) ? Route_k_l : Route_v_l;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            r_dst[(static_cast<int64_t>(r) * H + h) * cap_live + li] = kept_sid[owner[r]];
        }
        if (kind == 0) {
            if (Peak_acc_l && Peak_lh_l) {
                Peak_acc_l[static_cast<int64_t>(h) * cap_live + li] = Peak_lh_l[static_cast<int64_t>(h) * N + t];
            }
            if (Live_pos_l) {
                Live_pos_l[static_cast<int64_t>(h) * cap_live + li] = static_cast<int32_t>(t);
            }
        }
    }
}

} // namespace

extern "C" {

void launch_obs_stats_bf16(
    const void* sc_bf16,
    void* lse_buf,
    const void* omega_all,
    const void* omega_pk,
    void* cov_acc,
    void* cov2_acc,
    void* peak_acc,
    float scaling,
    int qs,
    int H,
    int C,
    int N,
    int first_chunk,
    void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 g1(H, C);
    obs_row_lse_bf16_kernel<<<g1, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(sc_bf16),
        reinterpret_cast<float*>(lse_buf),
        scaling, qs, C, N
    );
    dim3 g2(H, (N + 255) / 256);
    obs_accum_stats_bf16_kernel<<<g2, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(sc_bf16),
        reinterpret_cast<const float*>(lse_buf),
        reinterpret_cast<const float*>(omega_all),
        reinterpret_cast<const float*>(omega_pk),
        reinterpret_cast<double*>(cov_acc),
        reinterpret_cast<double*>(cov2_acc),
        reinterpret_cast<float*>(peak_acc),
        scaling, qs, C, N, first_chunk
    );
}

void launch_compute_6pair_abs_layer_bf16(
    const void* x0, const void* x1, const void* x2, const void* x3,
    void* d6_out, void* norm2_acc,
    int H, int64_t N, int kind, int num_kinds, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(H, static_cast<unsigned int>((N + 15) / 16));
    compute_6pair_abs_layer_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x0),
        reinterpret_cast<const __nv_bfloat16*>(x1),
        reinterpret_cast<const __nv_bfloat16*>(x2),
        reinterpret_cast<const __nv_bfloat16*>(x3),
        reinterpret_cast<float*>(d6_out),
        reinterpret_cast<double*>(norm2_acc),
        H, N, kind, num_kinds
    );
}

void launch_select_anchors_v4j_cuda(
    const void* d6, const void* wK, const void* wV,
    int L, int H, int64_t N, int64_t t_start, int restrict_23,
    void* out_anc, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    select_anchors_v4j_cuda_kernel<<<L * H * 2, 256, 0, stream>>>(
        reinterpret_cast<const float*>(d6),
        reinterpret_cast<const float*>(wK),
        reinterpret_cast<const float*>(wV),
        L, H, N, t_start, restrict_23,
        reinterpret_cast<uint8_t*>(out_anc)
    );
}

void launch_solve_v4_joint_k0_cuda(
    const void* d6,
    const void* scale_lhk,
    const void* wK,
    const void* wV,
    const void* evict_cost,
    const void* avail,
    const void* eligible,
    const void* anchor_lhk,
    int L, int H, int64_t N,
    int64_t total_budget_vecs,
    int64_t sink_end,
    int64_t recent_start,
    int k_centroid,
    int v_centroid,
    int allow_evict,
    int evict_additive,
    void* hull_base,
    void* hull_u,
    void* hull_meta,
    void* g_hist,
    void* d_state,
    void* out_mask,
    void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int64_t M = static_cast<int64_t>(L) * H * N;
    int64_t nblk = (M + 255) / 256;
    unsigned int blocks = static_cast<unsigned int>(nblk > 1024 ? 1024 : (nblk < 1 ? 1 : nblk));

    cudaMemsetAsync(g_hist, 0, 256 * sizeof(unsigned long long), stream);
    cudaMemsetAsync(d_state, 0, 8 * sizeof(unsigned long long), stream);

    // Pass 0: Build exact convex hulls + accumulate top-8-bit radix histogram
    v4j_build_hulls_and_hist0_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const float*>(d6),
        reinterpret_cast<const float*>(scale_lhk),
        reinterpret_cast<const float*>(wK),
        reinterpret_cast<const float*>(wV),
        reinterpret_cast<const float*>(evict_cost),
        reinterpret_cast<const uint8_t*>(avail),
        reinterpret_cast<const uint8_t*>(eligible),
        reinterpret_cast<const uint8_t*>(anchor_lhk),
        L, H, N, sink_end, recent_start,
        k_centroid, v_centroid, allow_evict, evict_additive,
        reinterpret_cast<uint16_t*>(hull_base),
        reinterpret_cast<uint32_t*>(hull_u),
        reinterpret_cast<uint16_t*>(hull_meta),
        reinterpret_cast<unsigned long long*>(g_hist),
        reinterpret_cast<unsigned long long*>(d_state)
    );
    v4j_radix_select_bucket_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<unsigned long long*>(g_hist),
        reinterpret_cast<unsigned long long*>(d_state),
        total_budget_vecs, 0
    );

    // Passes 1, 2, 3: Narrow IEEE-754 float32 threshold to exact ULP!
    for (int p = 1; p <= 3; ++p) {
        v4j_radix_hist_pass_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(hull_base),
            reinterpret_cast<const uint32_t*>(hull_u),
            reinterpret_cast<const uint16_t*>(hull_meta),
            M,
            reinterpret_cast<const unsigned long long*>(d_state),
            p,
            reinterpret_cast<unsigned long long*>(g_hist)
        );
        v4j_radix_select_bucket_kernel<<<1, 1, 0, stream>>>(
            reinterpret_cast<unsigned long long*>(g_hist),
            reinterpret_cast<unsigned long long*>(d_state),
            total_budget_vecs, p
        );
    }

    // Final mask assignment with exact lock-free tie handling
    v4j_assign_masks_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(hull_base),
        reinterpret_cast<const uint32_t*>(hull_u),
        reinterpret_cast<const uint16_t*>(hull_meta),
        L, H, N,
        reinterpret_cast<unsigned long long*>(d_state),
        reinterpret_cast<uint8_t*>(out_mask)
    );
}

void launch_materialize_and_route_layer_bf16(
    const void* k0, const void* k1, const void* k2, const void* k3,
    const void* v0, const void* v1, const void* v2, const void* v3,
    const void* chosen_l, const void* d6_l,
    const void* wK_l, const void* wV_l, const void* peak_lh_l,
    const void* anchor_l, const void* live_idx_l, const void* vec_off_l,
    int64_t slab_base_offset, int k_centroid, int v_centroid,
    int H, int64_t N, int64_t cap_live,
    void* kv_vec_slab, void* route_k_l, void* route_v_l,
    void* peak_acc_l, void* live_pos_l, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(H * 2, static_cast<unsigned int>((N + 15) / 16));
    materialize_and_route_layer_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k0),
        reinterpret_cast<const __nv_bfloat16*>(k1),
        reinterpret_cast<const __nv_bfloat16*>(k2),
        reinterpret_cast<const __nv_bfloat16*>(k3),
        reinterpret_cast<const __nv_bfloat16*>(v0),
        reinterpret_cast<const __nv_bfloat16*>(v1),
        reinterpret_cast<const __nv_bfloat16*>(v2),
        reinterpret_cast<const __nv_bfloat16*>(v3),
        reinterpret_cast<const uint8_t*>(chosen_l),
        reinterpret_cast<const float*>(d6_l),
        reinterpret_cast<const float*>(wK_l),
        reinterpret_cast<const float*>(wV_l),
        reinterpret_cast<const float*>(peak_lh_l),
        reinterpret_cast<const uint8_t*>(anchor_l),
        reinterpret_cast<const int32_t*>(live_idx_l),
        reinterpret_cast<const int64_t*>(vec_off_l),
        slab_base_offset, k_centroid, v_centroid, H, N, cap_live,
        reinterpret_cast<__nv_bfloat16*>(kv_vec_slab),
        reinterpret_cast<int32_t*>(route_k_l),
        reinterpret_cast<int32_t*>(route_v_l),
        reinterpret_cast<float*>(peak_acc_l),
        reinterpret_cast<int32_t*>(live_pos_l)
    );
}

} // extern "C"
