// Native NVIDIA A100 (sm_80) Pure-BF16 Split-K Flash-Decoding Kernels for Huginn-3.5B (H=55, D=96).
// Compile: nvcc -O3 -arch=sm_80 --shared -Xcompiler -fPIC -o liba2kv_huginn_cuda.so a2kv_huginn_cuda.cu
//
// Vector stride = 96 BF16 elements = 192 bytes = 12 x uint4 (100% 16B-aligned coalesced LDG.E.128!).
// Provides identical hardware-native Split-K Flash-Decoding for BOTH:
//   - Full KV / FTS / H2O (direct contiguous [B, 55, MAX_LEN, 96] BF16)
//   - PrismKV (dual-indirection head-routed unified 192B vector slab [MAX_VECS, 96] BF16)

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace {

constexpr int HUGINN_H = 55;
constexpr int HUGINN_D = 96;
constexpr int HUGINN_U4 = 12;  // 96 * 2B / 16B = 12 uint4 per vector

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

__global__ void huginn_append_direct_kernel(
    const __nv_bfloat16* __restrict__ K_new,   // [B, 55, 96]
    const __nv_bfloat16* __restrict__ V_new,   // [B, 55, 96]
    __nv_bfloat16* __restrict__ K_cache,       // [B, 55, MAX_LEN, 96]
    __nv_bfloat16* __restrict__ V_cache,       // [B, 55, MAX_LEN, 96]
    const int32_t* __restrict__ Write_pos,     // [1]
    int64_t MAX_LEN
) {
    const int64_t bh = static_cast<int64_t>(blockIdx.x) * HUGINN_H + blockIdx.y;
    const int lane = threadIdx.x;
    if (lane >= HUGINN_U4) return;
    const int64_t pos = static_cast<int64_t>(Write_pos[0]);
    const uint4 kv = reinterpret_cast<const uint4*>(K_new + bh * HUGINN_D)[lane];
    const uint4 vv = reinterpret_cast<const uint4*>(V_new + bh * HUGINN_D)[lane];
    const int64_t dst_off = (bh * MAX_LEN + pos) * HUGINN_D;
    reinterpret_cast<uint4*>(K_cache + dst_off)[lane] = kv;
    reinterpret_cast<uint4*>(V_cache + dst_off)[lane] = vv;
}

__global__ void huginn_append_head_route_kernel(
    const __nv_bfloat16* __restrict__ K_new,          // [B, 55, 96]
    const __nv_bfloat16* __restrict__ V_new,          // [B, 55, 96]
    __nv_bfloat16* __restrict__ KV_vec_slab,          // [MAX_VECS, 96]
    const int32_t* __restrict__ Write_k_slots,        // [B, 55]
    const int32_t* __restrict__ Write_v_slots,        // [B, 55]
    int32_t* __restrict__ Route_k,                    // [B, 55, MAX_LEN]
    int32_t* __restrict__ Route_v,                    // [B, 55, MAX_LEN]
    const int32_t* __restrict__ Live_len_write,       // [B, 55]
    int64_t MAX_LEN
) {
    const int64_t bh = static_cast<int64_t>(blockIdx.x) * HUGINN_H + blockIdx.y;
    const int lane = threadIdx.x;
    const int64_t ks = static_cast<int64_t>(Write_k_slots[bh]);
    const int64_t vs = static_cast<int64_t>(Write_v_slots[bh]);
    const int64_t pos = static_cast<int64_t>(Live_len_write[bh]);

    if (lane < HUGINN_U4) {
        const uint4 kv = reinterpret_cast<const uint4*>(K_new + bh * HUGINN_D)[lane];
        const uint4 vv = reinterpret_cast<const uint4*>(V_new + bh * HUGINN_D)[lane];
        reinterpret_cast<uint4*>(KV_vec_slab + ks * HUGINN_D)[lane] = kv;
        reinterpret_cast<uint4*>(KV_vec_slab + vs * HUGINN_D)[lane] = vv;
    }
    if (lane == 0) {
        Route_k[bh * MAX_LEN + pos] = static_cast<int32_t>(ks);
        Route_v[bh * MAX_LEN + pos] = static_cast<int32_t>(vs);
    }
}

template <bool ROUTED, bool DIRECT_OUT>
__global__ void huginn_decode_stage1_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [B, 55, 96]
    const __nv_bfloat16* __restrict__ K_or_slab,  // [B,55,MAX_LEN,96] or [MAX_VECS,96]
    const __nv_bfloat16* __restrict__ V_cache,    // [B,55,MAX_LEN,96] (unused if ROUTED)
    const int32_t* __restrict__ Route_k,          // [B, 55, MAX_LEN] (unused if !ROUTED)
    const int32_t* __restrict__ Route_v,          // [B, 55, MAX_LEN] (unused if !ROUTED)
    const int32_t* __restrict__ Len_ptr,          // [B] if !ROUTED else [B, 55]
    float* __restrict__ Mid_O,                    // [B, 55, NUM_SPLITS, 96]
    float* __restrict__ Mid_LSE,                  // [B, 55, NUM_SPLITS]
    __nv_bfloat16* __restrict__ Direct_Out,       // [B, 55, 96]
    float scale,
    int64_t MAX_LEN,
    int NUM_SPLITS
) {
    const int64_t b = blockIdx.x;
    const int64_t h = blockIdx.y;
    const int64_t s = blockIdx.z;
    const int64_t bh = b * HUGINN_H + h;

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int lane = tid & 15;
    constexpr int NUM_HW = 16;
    const unsigned hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
    const int src_lane0 = (hw & 1) ? 16 : 0;
    const bool active = (lane < HUGINN_U4);

    const int seq_len = ROUTED ? Len_ptr[bh] : Len_ptr[b];
    const int chunk = DIRECT_OUT ? seq_len : ((seq_len + NUM_SPLITS - 1) / NUM_SPLITS);
    const int t_start = DIRECT_OUT ? 0 : (static_cast<int>(s) * chunk);
    const int t_end = DIRECT_OUT ? seq_len : min(t_start + chunk, seq_len);

    const int64_t ml_idx = bh * NUM_SPLITS + s;
    const int64_t mo_base = ml_idx * HUGINN_D;

    if (t_start >= t_end) {
        if constexpr (DIRECT_OUT) {
            if (tid < HUGINN_D) Direct_Out[bh * HUGINN_D + tid] = __float2bfloat16(0.0f);
        } else {
            if (tid == 0) Mid_LSE[ml_idx] = -INFINITY;
            if (tid < HUGINN_D) Mid_O[mo_base + tid] = 0.0f;
        }
        return;
    }

    float2 qf0 = {0.f, 0.f}, qf1 = {0.f, 0.f}, qf2 = {0.f, 0.f}, qf3 = {0.f, 0.f};
    if (active) {
        const uint4 q_raw = reinterpret_cast<const uint4*>(Q + bh * HUGINN_D)[lane];
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&q_raw);
        qf0 = __bfloat1622float2(q2[0]); qf0.x *= scale; qf0.y *= scale;
        qf1 = __bfloat1622float2(q2[1]); qf1.x *= scale; qf1.y *= scale;
        qf2 = __bfloat1622float2(q2[2]); qf2.x *= scale; qf2.y *= scale;
        qf3 = __bfloat1622float2(q2[3]); qf3.x *= scale; qf3.y *= scale;
    }

    const int32_t* rk_bh = ROUTED ? (Route_k + bh * MAX_LEN) : nullptr;
    const int32_t* rv_bh = ROUTED ? (Route_v + bh * MAX_LEN) : nullptr;
    const uint4* k_base = ROUTED
        ? reinterpret_cast<const uint4*>(K_or_slab)
        : reinterpret_cast<const uint4*>(K_or_slab + bh * MAX_LEN * HUGINN_D);
    const uint4* v_base = ROUTED
        ? reinterpret_cast<const uint4*>(K_or_slab)
        : reinterpret_cast<const uint4*>(V_cache + bh * MAX_LEN * HUGINN_D);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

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

    constexpr int UNROLL = 4;
    int t_base = t_start;
    for (; t_base + UNROLL * NUM_HW <= t_end; t_base += UNROLL * NUM_HW) {
        const int t = t_base + hw;
        int64_t ks0, ks1, ks2, ks3, vs0, vs1, vs2, vs3;
        if constexpr (ROUTED) {
            ks0 = rk_bh[t]; ks1 = rk_bh[t + NUM_HW]; ks2 = rk_bh[t + 2 * NUM_HW]; ks3 = rk_bh[t + 3 * NUM_HW];
            vs0 = rv_bh[t]; vs1 = rv_bh[t + NUM_HW]; vs2 = rv_bh[t + 2 * NUM_HW]; vs3 = rv_bh[t + 3 * NUM_HW];
        } else {
            ks0 = t; ks1 = t + NUM_HW; ks2 = t + 2 * NUM_HW; ks3 = t + 3 * NUM_HW;
            vs0 = ks0; vs1 = ks1; vs2 = ks2; vs3 = ks3;
        }
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint4 vr0, vr1, vr2, vr3;
        if (active) {
            uint4 kr0 = __ldg(k_base + ks0 * HUGINN_U4 + lane);
            uint4 kr1 = __ldg(k_base + ks1 * HUGINN_U4 + lane);
            uint4 kr2 = __ldg(k_base + ks2 * HUGINN_U4 + lane);
            uint4 kr3 = __ldg(k_base + ks3 * HUGINN_U4 + lane);
            d0 = dot_k(kr0); d1 = dot_k(kr1); d2 = dot_k(kr2); d3 = dot_k(kr3);
            vr0 = __ldg(v_base + vs0 * HUGINN_U4 + lane);
            vr1 = __ldg(v_base + vs1 * HUGINN_U4 + lane);
            vr2 = __ldg(v_base + vs2 * HUGINN_U4 + lane);
            vr3 = __ldg(v_base + vs3 * HUGINN_U4 + lane);
        }
        float sc0 = halfwarp_sum(d0, hw_mask);
        float sc1 = halfwarp_sum(d1, hw_mask);
        float sc2 = halfwarp_sum(d2, hw_mask);
        float sc3 = halfwarp_sum(d3, hw_mask);

        float alpha = 1.0f, p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        if (lane == 0) {
            float m_blk = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
            float m_new = fmaxf(m_i, m_blk);
            alpha = (m_i == -INFINITY) ? 0.0f : __expf(m_i - m_new);
            p0 = __expf(sc0 - m_new); p1 = __expf(sc1 - m_new);
            p2 = __expf(sc2 - m_new); p3 = __expf(sc3 - m_new);
            l_i = l_i * alpha + (p0 + p1 + p2 + p3);
            m_i = m_new;
        }
        alpha = __shfl_sync(hw_mask, alpha, src_lane0);
        p0 = __shfl_sync(hw_mask, p0, src_lane0);
        p1 = __shfl_sync(hw_mask, p1, src_lane0);
        p2 = __shfl_sync(hw_mask, p2, src_lane0);
        p3 = __shfl_sync(hw_mask, p3, src_lane0);

        if (active) {
            acc0 *= alpha; acc1 *= alpha; acc2 *= alpha; acc3 *= alpha;
            acc4 *= alpha; acc5 *= alpha; acc6 *= alpha; acc7 *= alpha;
            accum_v(p0, vr0); accum_v(p1, vr1); accum_v(p2, vr2); accum_v(p3, vr3);
        }
    }

    for (int t = t_base + hw; t < t_end; t += NUM_HW) {
        int64_t ks = ROUTED ? static_cast<int64_t>(rk_bh[t]) : static_cast<int64_t>(t);
        int64_t vs = ROUTED ? static_cast<int64_t>(rv_bh[t]) : static_cast<int64_t>(t);
        float dot = 0.0f;
        uint4 vr;
        if (active) {
            uint4 kr = __ldg(k_base + ks * HUGINN_U4 + lane);
            dot = dot_k(kr);
            vr = __ldg(v_base + vs * HUGINN_U4 + lane);
        }
        float score = halfwarp_sum(dot, hw_mask);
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
        if (active) {
            acc0 *= alpha; acc1 *= alpha; acc2 *= alpha; acc3 *= alpha;
            acc4 *= alpha; acc5 *= alpha; acc6 *= alpha; acc7 *= alpha;
            accum_v(p, vr);
        }
    }

    float l_hw = __shfl_sync(hw_mask, l_i, src_lane0);
    __shared__ float smem_m[NUM_HW];
    __shared__ float smem_l[NUM_HW];
    __shared__ float smem_o[NUM_HW][HUGINN_D];

    if (lane == 0) {
        smem_m[hw] = m_i;
        smem_l[hw] = l_i;
    }
    if (active) {
        float inv_l = (l_hw > 0.0f) ? (1.0f / l_hw) : 0.0f;
        smem_o[hw][lane * 8 + 0] = acc0 * inv_l;
        smem_o[hw][lane * 8 + 1] = acc1 * inv_l;
        smem_o[hw][lane * 8 + 2] = acc2 * inv_l;
        smem_o[hw][lane * 8 + 3] = acc3 * inv_l;
        smem_o[hw][lane * 8 + 4] = acc4 * inv_l;
        smem_o[hw][lane * 8 + 5] = acc5 * inv_l;
        smem_o[hw][lane * 8 + 6] = acc6 * inv_l;
        smem_o[hw][lane * 8 + 7] = acc7 * inv_l;
    }
    __syncthreads();

    if (tid < HUGINN_D) {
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
            Direct_Out[bh * HUGINN_D + tid] = __float2bfloat16(val);
        } else {
            Mid_O[mo_base + tid] = val;
            if (tid == 0) Mid_LSE[ml_idx] = (l_cta > 0.0f) ? (m_cta + logf(l_cta)) : -INFINITY;
        }
    }
}

__global__ void huginn_decode_stage2_merge_kernel(
    const float* __restrict__ Mid_O,
    const float* __restrict__ Mid_LSE,
    __nv_bfloat16* __restrict__ Out,
    int NUM_SPLITS
) {
    const int64_t bh = static_cast<int64_t>(blockIdx.x) * HUGINN_H + blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ float smem_w[32];
    if (tid < 32) {
        float lse = (tid < NUM_SPLITS) ? Mid_LSE[bh * NUM_SPLITS + tid] : -INFINITY;
        float m_max = warp_max(lse);
        float w = (tid < NUM_SPLITS && lse > -1e30f) ? __expf(lse - m_max) : 0.0f;
        float l_sum = warp_sum(w);
        smem_w[tid] = (l_sum > 0.0f) ? (w / l_sum) : 0.0f;
    }
    __syncthreads();
    if (tid < HUGINN_D) {
        const float* mo_bh = Mid_O + bh * NUM_SPLITS * HUGINN_D + tid;
        float acc = 0.0f;
        for (int s = 0; s < NUM_SPLITS; ++s) {
            acc = fmaf(smem_w[s], mo_bh[s * HUGINN_D], acc);
        }
        Out[bh * HUGINN_D + tid] = __float2bfloat16(acc);
    }
}

}  // namespace

extern "C" {

void launch_huginn_append_direct(
    const void* K_new, const void* V_new, void* K_cache, void* V_cache,
    const int32_t* Write_pos, int B, int64_t MAX_LEN, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    huginn_append_direct_kernel<<<dim3(B, HUGINN_H), dim3(16), 0, stream>>>(
        (const __nv_bfloat16*)K_new, (const __nv_bfloat16*)V_new,
        (__nv_bfloat16*)K_cache, (__nv_bfloat16*)V_cache, Write_pos, MAX_LEN);
}

void launch_huginn_append_head_route(
    const void* K_new, const void* V_new, void* KV_vec_slab,
    const int32_t* Write_k_slots, const int32_t* Write_v_slots,
    int32_t* Route_k, int32_t* Route_v, const int32_t* Live_len_write,
    int B, int64_t MAX_LEN, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    huginn_append_head_route_kernel<<<dim3(B, HUGINN_H), dim3(16), 0, stream>>>(
        (const __nv_bfloat16*)K_new, (const __nv_bfloat16*)V_new, (__nv_bfloat16*)KV_vec_slab,
        Write_k_slots, Write_v_slots, Route_k, Route_v, Live_len_write, MAX_LEN);
}

void launch_huginn_full_decode_attn(
    const void* Q, const void* K_cache, const void* V_cache, const int32_t* Seq_len,
    float* Mid_O, float* Mid_LSE, void* Out,
    float scale, int B, int NUM_SPLITS, int64_t MAX_LEN, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (NUM_SPLITS == 1) {
        huginn_decode_stage1_kernel<false, true><<<dim3(B, HUGINN_H, 1), dim3(256), 0, stream>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K_cache, (const __nv_bfloat16*)V_cache,
            nullptr, nullptr, Seq_len, Mid_O, Mid_LSE, (__nv_bfloat16*)Out, scale, MAX_LEN, 1);
    } else {
        huginn_decode_stage1_kernel<false, false><<<dim3(B, HUGINN_H, NUM_SPLITS), dim3(256), 0, stream>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K_cache, (const __nv_bfloat16*)V_cache,
            nullptr, nullptr, Seq_len, Mid_O, Mid_LSE, nullptr, scale, MAX_LEN, NUM_SPLITS);
        huginn_decode_stage2_merge_kernel<<<dim3(B, HUGINN_H), dim3(96), 0, stream>>>(
            Mid_O, Mid_LSE, (__nv_bfloat16*)Out, NUM_SPLITS);
    }
}

void launch_huginn_head_decode_attn(
    const void* Q, const void* KV_vec_slab,
    const int32_t* Route_k, const int32_t* Route_v, const int32_t* Live_len,
    float* Mid_O, float* Mid_LSE, void* Out,
    float scale, int B, int NUM_SPLITS, int64_t MAX_LEN, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (NUM_SPLITS == 1) {
        huginn_decode_stage1_kernel<true, true><<<dim3(B, HUGINN_H, 1), dim3(256), 0, stream>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)KV_vec_slab, nullptr,
            Route_k, Route_v, Live_len, Mid_O, Mid_LSE, (__nv_bfloat16*)Out, scale, MAX_LEN, 1);
    } else {
        huginn_decode_stage1_kernel<true, false><<<dim3(B, HUGINN_H, NUM_SPLITS), dim3(256), 0, stream>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)KV_vec_slab, nullptr,
            Route_k, Route_v, Live_len, Mid_O, Mid_LSE, nullptr, scale, MAX_LEN, NUM_SPLITS);
        huginn_decode_stage2_merge_kernel<<<dim3(B, HUGINN_H), dim3(96), 0, stream>>>(
            Mid_O, Mid_LSE, (__nv_bfloat16*)Out, NUM_SPLITS);
    }
}

}  // extern "C"
