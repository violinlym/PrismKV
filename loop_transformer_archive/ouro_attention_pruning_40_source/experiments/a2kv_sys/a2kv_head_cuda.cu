// Native NVIDIA A100 (sm_80) Pure-BF16 Head-Granular CUDA Kernels for Head-A2KV.
// Compile: /usr/local/cuda-12.4/bin/nvcc -O3 -arch=sm_80 --shared -Xcompiler -fPIC -o liba2kv_head_cuda.so a2kv_head_cuda.cu
//
// Unified 256B Single-Vector Slab Pool: KV_vec_slab [MAX_VECS, 128] BF16
//   - Dynamically shared across ALL Layers (24) x ALL Heads (16) x K/V (2)!
//   - Local/sink heads automatically donate unused slots to retrieval heads with ZERO fragmentation!
//   - Every half-warp (16 threads x uint4 = 256B) still issues 100% coalesced 128-bit LDG.E.128!

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace {

__device__ __forceinline__ float halfwarp_sum(float v, unsigned mask) {
    v += __shfl_xor_sync(mask, v, 8, 16);
    v += __shfl_xor_sync(mask, v, 4, 16);
    v += __shfl_xor_sync(mask, v, 2, 16);
    v += __shfl_xor_sync(mask, v, 1, 16);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// ==============================================================================
// 1. Append New K/V Vectors into 256B Unified Vector Slab & Per-Head Route Tables
//    Grid: (B), Block: 256 (16 heads x 16 lanes of uint4)
// ==============================================================================
__global__ void append_bf16_head_route_kernel(
    const __nv_bfloat16* __restrict__ K_new,          // [B, 16, 128]
    const __nv_bfloat16* __restrict__ V_new,          // [B, 16, 128]
    __nv_bfloat16* __restrict__ KV_vec_slab,          // [MAX_VECS, 128]
    const int32_t* __restrict__ Write_k_slots,        // [B, 16]
    const int32_t* __restrict__ Write_v_slots,        // [B, 16]
    int32_t* __restrict__ Route_k,                    // [B, 16, MAX_LEN]
    int32_t* __restrict__ Route_v,                    // [B, 16, MAX_LEN]
    const int32_t* __restrict__ Live_len_write,       // [B, 16]
    int64_t MAX_LEN
) {
    const int64_t b = blockIdx.x;
    const int h = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int64_t bh = b * 16 + h;

    const int64_t ks = static_cast<int64_t>(Write_k_slots[bh]);
    const int64_t vs = static_cast<int64_t>(Write_v_slots[bh]);
    const int64_t pos = static_cast<int64_t>(Live_len_write[bh]);

    const uint4 k_val = reinterpret_cast<const uint4*>(K_new + bh * 128)[lane];
    const uint4 v_val = reinterpret_cast<const uint4*>(V_new + bh * 128)[lane];

    reinterpret_cast<uint4*>(KV_vec_slab + ks * 128)[lane] = k_val;
    reinterpret_cast<uint4*>(KV_vec_slab + vs * 128)[lane] = v_val;

    if (lane == 0) {
        Route_k[bh * MAX_LEN + pos] = static_cast<int32_t>(ks);
        Route_v[bh * MAX_LEN + pos] = static_cast<int32_t>(vs);
    }
}

// ==============================================================================
// 2. Coalesced Scatter into 256B Unified Vector Slab
//    Src: [count, 128] BF16 -> KV_vec_slab[Slot_ids[i], 128]
//    Grid: (cdiv(count, 8)), Block: 128
// ==============================================================================
__global__ void scatter_vec_slab_kernel(
    const __nv_bfloat16* __restrict__ Src,
    const int32_t* __restrict__ Slot_ids,
    __nv_bfloat16* __restrict__ KV_vec_slab,
    int count
) {
    const int local_i = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int i = static_cast<int>(blockIdx.x) * 8 + local_i;
    if (i >= count) return;
    const int64_t sid = static_cast<int64_t>(Slot_ids[i]);
    const uint4 val = reinterpret_cast<const uint4*>(Src + static_cast<int64_t>(i) * 128)[lane];
    reinterpret_cast<uint4*>(KV_vec_slab + sid * 128)[lane] = val;
}

// ==============================================================================
// 3. Head-Granular Dual-Indirection 4-Way MLP Split-K Flash-Decoding Kernel
//    Grid: (B, 16, NUM_SPLITS), Block: 256 (16 half-warps x 16 lanes)
// ==============================================================================
template <bool WRITE_SCORES, bool DIRECT_OUT>
__global__ void decode_bf16_head_stage1_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [B, 16, 128]
    const __nv_bfloat16* __restrict__ KV_vec_slab,// [MAX_VECS, 128]
    const int32_t* __restrict__ Route_k,          // [B, 16, MAX_LEN]
    const int32_t* __restrict__ Route_v,          // [B, 16, MAX_LEN]
    const int32_t* __restrict__ Live_len,         // [B, 16]
    float* __restrict__ Mid_O,                    // [B, 16, NUM_SPLITS, 128]
    float* __restrict__ Mid_LSE,                  // [B, 16, NUM_SPLITS] or [B, 16] if DIRECT_OUT
    __nv_bfloat16* __restrict__ Direct_Out,       // [B, 16, 128] if DIRECT_OUT
    __nv_bfloat16* __restrict__ Score_buf,        // [B, 16, MAX_LEN] BF16 if WRITE_SCORES
    float scale,
    int64_t MAX_LEN,
    int NUM_SPLITS
) {
    const int64_t b = blockIdx.x;
    const int64_t h = blockIdx.y;
    const int64_t s = blockIdx.z;
    const int64_t bh = b * 16 + h;

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int lane = tid & 15;
    constexpr int NUM_HW = 16;
    const unsigned hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
    const int src_lane0 = (hw & 1) ? 16 : 0;

    const int seq_len = Live_len[bh];
    const int chunk = DIRECT_OUT ? seq_len : ((seq_len + NUM_SPLITS - 1) / NUM_SPLITS);
    const int t_start = DIRECT_OUT ? 0 : (static_cast<int>(s) * chunk);
    const int t_end = DIRECT_OUT ? seq_len : min(t_start + chunk, seq_len);

    const int64_t ml_idx = bh * NUM_SPLITS + s;
    const int64_t mo_base = ml_idx * 128;

    if (t_start >= t_end) {
        if constexpr (DIRECT_OUT) {
            if (tid < 128) Direct_Out[bh * 128 + tid] = __float2bfloat16(0.0f);
            if constexpr (WRITE_SCORES) {
                if (tid == 0) Mid_LSE[bh] = -INFINITY;
            }
        } else {
            if (tid == 0) Mid_LSE[ml_idx] = -INFINITY;
            if (tid < 128) Mid_O[mo_base + tid] = 0.0f;
        }
        return;
    }

    const uint4 q_raw = reinterpret_cast<const uint4*>(Q + bh * 128)[lane];
    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&q_raw);
    float2 qf0 = __bfloat1622float2(q2[0]); qf0.x *= scale; qf0.y *= scale;
    float2 qf1 = __bfloat1622float2(q2[1]); qf1.x *= scale; qf1.y *= scale;
    float2 qf2 = __bfloat1622float2(q2[2]); qf2.x *= scale; qf2.y *= scale;
    float2 qf3 = __bfloat1622float2(q2[3]); qf3.x *= scale; qf3.y *= scale;

    const int32_t* rk_bh = Route_k + bh * MAX_LEN;
    const int32_t* rv_bh = Route_v + bh * MAX_LEN;
    const uint4* vec_base = reinterpret_cast<const uint4*>(KV_vec_slab);
    __nv_bfloat16* sc_bh = WRITE_SCORES ? (Score_buf + bh * MAX_LEN) : nullptr;

    __shared__ __nv_bfloat16 smem_sc[2][64];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    constexpr int UNROLL = 4;
    int t_base = t_start;
    int sc_buf = 0;
    for (; t_base + UNROLL * NUM_HW <= t_end; t_base += UNROLL * NUM_HW) {
        const int t = t_base + hw;
        const int64_t ks0 = static_cast<int64_t>(rk_bh[t]);
        const int64_t ks1 = static_cast<int64_t>(rk_bh[t + NUM_HW]);
        const int64_t ks2 = static_cast<int64_t>(rk_bh[t + 2 * NUM_HW]);
        const int64_t ks3 = static_cast<int64_t>(rk_bh[t + 3 * NUM_HW]);
        const int64_t vs0 = static_cast<int64_t>(rv_bh[t]);
        const int64_t vs1 = static_cast<int64_t>(rv_bh[t + NUM_HW]);
        const int64_t vs2 = static_cast<int64_t>(rv_bh[t + 2 * NUM_HW]);
        const int64_t vs3 = static_cast<int64_t>(rv_bh[t + 3 * NUM_HW]);

        uint4 kr0 = __ldg(vec_base + ks0 * 16 + lane);
        uint4 kr1 = __ldg(vec_base + ks1 * 16 + lane);
        uint4 kr2 = __ldg(vec_base + ks2 * 16 + lane);
        uint4 kr3 = __ldg(vec_base + ks3 * 16 + lane);

        auto dot_k = [&](const uint4& kr) -> float {
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kr);
            float2 kf0 = __bfloat1622float2(k2[0]);
            float2 kf1 = __bfloat1622float2(k2[1]);
            float2 kf2 = __bfloat1622float2(k2[2]);
            float2 kf3 = __bfloat1622float2(k2[3]);
            return fmaf(qf0.x, kf0.x, qf0.y * kf0.y)
                 + fmaf(qf1.x, kf1.x, qf1.y * kf1.y)
                 + fmaf(qf2.x, kf2.x, qf2.y * kf2.y)
                 + fmaf(qf3.x, kf3.x, qf3.y * kf3.y);
        };

        float d0 = dot_k(kr0);
        float d1 = dot_k(kr1);
        float d2 = dot_k(kr2);
        float d3 = dot_k(kr3);

        uint4 vr0 = __ldg(vec_base + vs0 * 16 + lane);
        uint4 vr1 = __ldg(vec_base + vs1 * 16 + lane);
        uint4 vr2 = __ldg(vec_base + vs2 * 16 + lane);
        uint4 vr3 = __ldg(vec_base + vs3 * 16 + lane);

        float sc0 = halfwarp_sum(d0, hw_mask);
        float sc1 = halfwarp_sum(d1, hw_mask);
        float sc2 = halfwarp_sum(d2, hw_mask);
        float sc3 = halfwarp_sum(d3, hw_mask);

        if constexpr (WRITE_SCORES) {
            if (lane == 0) {
                smem_sc[sc_buf][0 * 16 + hw] = __float2bfloat16(sc0);
                smem_sc[sc_buf][1 * 16 + hw] = __float2bfloat16(sc1);
                smem_sc[sc_buf][2 * 16 + hw] = __float2bfloat16(sc2);
                smem_sc[sc_buf][3 * 16 + hw] = __float2bfloat16(sc3);
            }
            __syncthreads();
            if (tid < 64) sc_bh[t_base + tid] = smem_sc[sc_buf][tid];
            sc_buf ^= 1;
        }

        float alpha = 1.0f, p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        if (lane == 0) {
            float m_blk = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
            float m_new = fmaxf(m_i, m_blk);
            alpha = (m_i == -INFINITY) ? 0.0f : __expf(m_i - m_new);
            p0 = __expf(sc0 - m_new);
            p1 = __expf(sc1 - m_new);
            p2 = __expf(sc2 - m_new);
            p3 = __expf(sc3 - m_new);
            l_i = l_i * alpha + (p0 + p1 + p2 + p3);
            m_i = m_new;
        }
        alpha = __shfl_sync(hw_mask, alpha, src_lane0);
        p0 = __shfl_sync(hw_mask, p0, src_lane0);
        p1 = __shfl_sync(hw_mask, p1, src_lane0);
        p2 = __shfl_sync(hw_mask, p2, src_lane0);
        p3 = __shfl_sync(hw_mask, p3, src_lane0);

        acc0 *= alpha; acc1 *= alpha; acc2 *= alpha; acc3 *= alpha;
        acc4 *= alpha; acc5 *= alpha; acc6 *= alpha; acc7 *= alpha;

        auto accum_v = [&](float pu, const uint4& vr) {
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vr);
            float2 vf0 = __bfloat1622float2(v2[0]);
            float2 vf1 = __bfloat1622float2(v2[1]);
            float2 vf2 = __bfloat1622float2(v2[2]);
            float2 vf3 = __bfloat1622float2(v2[3]);
            acc0 = fmaf(pu, vf0.x, acc0); acc1 = fmaf(pu, vf0.y, acc1);
            acc2 = fmaf(pu, vf1.x, acc2); acc3 = fmaf(pu, vf1.y, acc3);
            acc4 = fmaf(pu, vf2.x, acc4); acc5 = fmaf(pu, vf2.y, acc5);
            acc6 = fmaf(pu, vf3.x, acc6); acc7 = fmaf(pu, vf3.y, acc7);
        };
        accum_v(p0, vr0);
        accum_v(p1, vr1);
        accum_v(p2, vr2);
        accum_v(p3, vr3);
    }

    for (int t = t_base + hw; t < t_end; t += NUM_HW) {
        const int64_t ks = static_cast<int64_t>(rk_bh[t]);
        const int64_t vs = static_cast<int64_t>(rv_bh[t]);
        uint4 kr = __ldg(vec_base + ks * 16 + lane);
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kr);
        float2 kf0 = __bfloat1622float2(k2[0]);
        float2 kf1 = __bfloat1622float2(k2[1]);
        float2 kf2 = __bfloat1622float2(k2[2]);
        float2 kf3 = __bfloat1622float2(k2[3]);
        float dot = fmaf(qf0.x, kf0.x, qf0.y * kf0.y)
                  + fmaf(qf1.x, kf1.x, qf1.y * kf1.y)
                  + fmaf(qf2.x, kf2.x, qf2.y * kf2.y)
                  + fmaf(qf3.x, kf3.x, qf3.y * kf3.y);
        float score = halfwarp_sum(dot, hw_mask);
        if constexpr (WRITE_SCORES) {
            if (lane == 0) sc_bh[t] = __float2bfloat16(score);
        }
        float alpha = 1.0f, p = 0.0f;
        if (lane == 0) {
            float m_new = fmaxf(m_i, score);
            alpha = (m_i == -INFINITY) ? 0.0f : __expf(m_i - m_new);
            p = __expf(score - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
        alpha = __shfl_sync(hw_mask, alpha, src_lane0);
        p = __shfl_sync(hw_mask, p, src_lane0);
        acc0 *= alpha; acc1 *= alpha; acc2 *= alpha; acc3 *= alpha;
        acc4 *= alpha; acc5 *= alpha; acc6 *= alpha; acc7 *= alpha;

        uint4 vr = __ldg(vec_base + vs * 16 + lane);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vr);
        float2 vf0 = __bfloat1622float2(v2[0]);
        float2 vf1 = __bfloat1622float2(v2[1]);
        float2 vf2 = __bfloat1622float2(v2[2]);
        float2 vf3 = __bfloat1622float2(v2[3]);
        acc0 = fmaf(p, vf0.x, acc0); acc1 = fmaf(p, vf0.y, acc1);
        acc2 = fmaf(p, vf1.x, acc2); acc3 = fmaf(p, vf1.y, acc3);
        acc4 = fmaf(p, vf2.x, acc4); acc5 = fmaf(p, vf2.y, acc5);
        acc6 = fmaf(p, vf3.x, acc6); acc7 = fmaf(p, vf3.y, acc7);
    }

    float l_hw = __shfl_sync(hw_mask, l_i, src_lane0);
    __shared__ float smem_m[NUM_HW];
    __shared__ float smem_l[NUM_HW];
    __shared__ float smem_o[NUM_HW][128];

    if (lane == 0) {
        smem_m[hw] = m_i;
        smem_l[hw] = l_i;
    }
    float inv_l = (l_hw > 0.0f) ? (1.0f / l_hw) : 0.0f;
    smem_o[hw][lane * 8 + 0] = acc0 * inv_l;
    smem_o[hw][lane * 8 + 1] = acc1 * inv_l;
    smem_o[hw][lane * 8 + 2] = acc2 * inv_l;
    smem_o[hw][lane * 8 + 3] = acc3 * inv_l;
    smem_o[hw][lane * 8 + 4] = acc4 * inv_l;
    smem_o[hw][lane * 8 + 5] = acc5 * inv_l;
    smem_o[hw][lane * 8 + 6] = acc6 * inv_l;
    smem_o[hw][lane * 8 + 7] = acc7 * inv_l;
    __syncthreads();

    if (tid < 128) {
        float m_cta = -INFINITY;
        #pragma unroll
        for (int i = 0; i < NUM_HW; ++i) m_cta = fmaxf(m_cta, smem_m[i]);
        float l_cta = 0.0f, o_cta = 0.0f;
        #pragma unroll
        for (int i = 0; i < NUM_HW; ++i) {
            if (smem_l[i] > 0.0f) {
                float w = smem_l[i] * __expf(smem_m[i] - m_cta);
                l_cta += w;
                o_cta += w * smem_o[i][tid];
            }
        }
        float val = (l_cta > 0.0f) ? (o_cta / l_cta) : 0.0f;
        if constexpr (DIRECT_OUT) {
            Direct_Out[bh * 128 + tid] = __float2bfloat16(val);
            if constexpr (WRITE_SCORES) {
                if (tid == 0) Mid_LSE[bh] = (l_cta > 0.0f) ? (m_cta + logf(l_cta)) : -INFINITY;
            }
        } else {
            Mid_O[mo_base + tid] = val;
            if (tid == 0) Mid_LSE[ml_idx] = (l_cta > 0.0f) ? (m_cta + logf(l_cta)) : -INFINITY;
        }
    }
}

template <bool SAVE_GLOBAL_LSE>
__global__ void decode_bf16_head_stage2_merge_kernel(
    const float* __restrict__ Mid_O,
    const float* __restrict__ Mid_LSE,
    __nv_bfloat16* __restrict__ Out,
    float* __restrict__ Global_LSE,
    int NUM_SPLITS
) {
    const int64_t bh = static_cast<int64_t>(blockIdx.x) * 16 + blockIdx.y;
    const int tid = threadIdx.x;

    __shared__ float smem_w[32];
    if (tid < 32) {
        float lse = (tid < NUM_SPLITS) ? Mid_LSE[bh * NUM_SPLITS + tid] : -INFINITY;
        float m_max = warp_max(lse);
        float w = (tid < NUM_SPLITS && lse > -1e30f) ? __expf(lse - m_max) : 0.0f;
        float l_sum = warp_sum(w);
        smem_w[tid] = (l_sum > 0.0f) ? (w / l_sum) : 0.0f;
        if constexpr (SAVE_GLOBAL_LSE) {
            if (tid == 0) Global_LSE[bh] = (l_sum > 0.0f) ? (m_max + logf(l_sum)) : -INFINITY;
        }
    }
    __syncthreads();

    const float* mo_bh = Mid_O + bh * NUM_SPLITS * 128 + tid;
    float acc = 0.0f;
    for (int s = 0; s < NUM_SPLITS; ++s) {
        acc = fmaf(smem_w[s], mo_bh[s * 128], acc);
    }
    Out[bh * 128 + tid] = __float2bfloat16(acc);
}

// ==============================================================================
// 4. Per-Head Online Decode Stats Reduce Kernel (1 thread per (b, h, t)!)
//    Grid: (B * 16, cdiv(stat_bound, 256)), Block: 256
// ==============================================================================
__global__ void decode_head_stats_reduce_kernel(
    const __nv_bfloat16* __restrict__ Score_buf,  // [B, 16, MAX_LEN] BF16
    const float* __restrict__ Global_LSE,         // [B, 16]
    const int32_t* __restrict__ Live_len,         // [B, 16]
    float* __restrict__ Peak_acc,                 // [B, 16, MAX_LEN]
    float* __restrict__ Mass_acc,                 // [B, 16, MAX_LEN]
    int64_t MAX_LEN
) {
    const int64_t bh = blockIdx.x;
    const int t = static_cast<int>(blockIdx.y) * 256 + threadIdx.x;
    if (t >= Live_len[bh]) return;
    const int64_t idx = bh * MAX_LEN + t;
    const float p = __expf(__bfloat162float(Score_buf[idx]) - Global_LSE[bh]);
    Peak_acc[idx] = fmaxf(Peak_acc[idx], p);
    Mass_acc[idx] += p * 0.25f;
}

// ==============================================================================
// 5. Single-Launch GPU Pending Head-Route Splice Kernel
//    Grid: (L, B * 16), Block: 128
// ==============================================================================
__global__ void splice_pending_head_routes_kernel(
    int32_t* __restrict__ Route_k,         // [L, 4, B, 16, MAX_LEN]
    int32_t* __restrict__ Route_v,         // [L, 4, B, 16, MAX_LEN]
    float* __restrict__ Peak_acc,          // [L, B, 16, MAX_LEN]
    const int32_t* __restrict__ Pend_k,    // [L, 4, B, 16, P]
    const int32_t* __restrict__ Pend_v,    // [L, 4, B, 16, P]
    const int32_t* __restrict__ Nls,       // [L, B, 16]
    int BH, int P, int64_t MAX_LEN
) {
    const int64_t l = blockIdx.x;
    const int64_t bh = blockIdx.y;
    const int tid = threadIdx.x;
    const int64_t nl = static_cast<int64_t>(Nls[l * BH + bh]);

    for (int idx = tid; idx < 4 * P; idx += blockDim.x) {
        const int64_t r = idx / P;
        const int64_t j = idx % P;
        const int64_t dst = ((l * 4 + r) * BH + bh) * MAX_LEN + nl + j;
        const int64_t src = ((l * 4 + r) * BH + bh) * P + j;
        Route_k[dst] = Pend_k[src];
        Route_v[dst] = Pend_v[src];
    }
    if (Peak_acc != nullptr) {
        for (int j = tid; j < P; j += blockDim.x) {
            Peak_acc[(l * BH + bh) * MAX_LEN + nl + j] = 0.0f;
        }
    }
}

}  // namespace

extern "C" {

void launch_append_bf16_head_route(
    const void* K_new, const void* V_new, void* KV_vec_slab,
    const int32_t* Write_k_slots, const int32_t* Write_v_slots,
    int32_t* Route_k, int32_t* Route_v, const int32_t* Live_len_write,
    int B, int64_t MAX_LEN, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    append_bf16_head_route_kernel<<<dim3(B), dim3(256), 0, stream>>>(
        (const __nv_bfloat16*)K_new, (const __nv_bfloat16*)V_new, (__nv_bfloat16*)KV_vec_slab,
        Write_k_slots, Write_v_slots, Route_k, Route_v, Live_len_write, MAX_LEN);
}

void launch_scatter_vec_slab(
    const void* Src, const int32_t* Slot_ids, void* KV_vec_slab, int count, void* stream_ptr
) {
    if (count <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    scatter_vec_slab_kernel<<<dim3((count + 7) / 8), dim3(128), 0, stream>>>(
        (const __nv_bfloat16*)Src, Slot_ids, (__nv_bfloat16*)KV_vec_slab, count);
}

void launch_splice_pending_head_routes(
    int32_t* Route_k, int32_t* Route_v, float* Peak_acc,
    const int32_t* Pend_k, const int32_t* Pend_v, const int32_t* Nls,
    int L, int BH, int P, int64_t MAX_LEN, void* stream_ptr
) {
    if (P <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    splice_pending_head_routes_kernel<<<dim3(L, BH), dim3(128), 0, stream>>>(
        Route_k, Route_v, Peak_acc, Pend_k, Pend_v, Nls, BH, P, MAX_LEN);
}

void launch_decode_bf16_head_attn(
    const void* Q, const void* KV_vec_slab,
    const int32_t* Route_k, const int32_t* Route_v, const int32_t* Live_len,
    float* Mid_O, float* Mid_LSE, float* Global_LSE, void* Out,
    void* Score_buf, float* Peak_acc, float* Mass_acc,
    float scale, int B, int NUM_SPLITS, int64_t MAX_LEN, int stat_bound,
    int write_scores, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 block(256);
    if (NUM_SPLITS == 1) {
        dim3 grid(B, 16, 1);
        if (write_scores) {
            decode_bf16_head_stage1_kernel<true, true><<<grid, block, 0, stream>>>(
                (const __nv_bfloat16*)Q, (const __nv_bfloat16*)KV_vec_slab,
                Route_k, Route_v, Live_len, Mid_O, Global_LSE, (__nv_bfloat16*)Out,
                (__nv_bfloat16*)Score_buf, scale, MAX_LEN, 1);
        } else {
            decode_bf16_head_stage1_kernel<false, true><<<grid, block, 0, stream>>>(
                (const __nv_bfloat16*)Q, (const __nv_bfloat16*)KV_vec_slab,
                Route_k, Route_v, Live_len, Mid_O, Global_LSE, (__nv_bfloat16*)Out,
                (__nv_bfloat16*)Score_buf, scale, MAX_LEN, 1);
        }
    } else {
        dim3 grid1(B, 16, NUM_SPLITS);
        if (write_scores) {
            decode_bf16_head_stage1_kernel<true, false><<<grid1, block, 0, stream>>>(
                (const __nv_bfloat16*)Q, (const __nv_bfloat16*)KV_vec_slab,
                Route_k, Route_v, Live_len, Mid_O, Mid_LSE, nullptr,
                (__nv_bfloat16*)Score_buf, scale, MAX_LEN, NUM_SPLITS);
            decode_bf16_head_stage2_merge_kernel<true><<<dim3(B, 16), dim3(128), 0, stream>>>(
                Mid_O, Mid_LSE, (__nv_bfloat16*)Out, Global_LSE, NUM_SPLITS);
        } else {
            decode_bf16_head_stage1_kernel<false, false><<<grid1, block, 0, stream>>>(
                (const __nv_bfloat16*)Q, (const __nv_bfloat16*)KV_vec_slab,
                Route_k, Route_v, Live_len, Mid_O, Mid_LSE, nullptr,
                (__nv_bfloat16*)Score_buf, scale, MAX_LEN, NUM_SPLITS);
            decode_bf16_head_stage2_merge_kernel<false><<<dim3(B, 16), dim3(128), 0, stream>>>(
                Mid_O, Mid_LSE, (__nv_bfloat16*)Out, Global_LSE, NUM_SPLITS);
        }
    }

    if (write_scores) {
        int n_blks = (stat_bound + 255) / 256;
        decode_head_stats_reduce_kernel<<<dim3(B * 16, n_blks), dim3(256), 0, stream>>>(
            (const __nv_bfloat16*)Score_buf, Global_LSE, Live_len, Peak_acc, Mass_acc, MAX_LEN);
    }
}

}  // extern "C"
