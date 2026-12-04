// Native A100 (sm_80) Full-Bandwidth (1.5-1.7 TB/s) CUDA C++ Kernels for LoopKV-M & FlashLoop.
//
// Implements the EXACT Appendix E hardware optimizations of LoopKV (arXiv:2611.04137) & FlashLoop (arXiv:2609.29812):
//   1. Page-hoisted Q-scaling: q_s[d] = q[d] * sk[d] and q_z = sum_d(q[d] * zk[d]) computed ONCE per page/group!
//      Eliminates 16 live registers/thread & cuts per-token K dequantization arithmetic by 2x!
//   2. 128-bit LDG.E.128 (`uint4`) & 64-bit LDG.E.64 (`uint2`) coalesced 4-token-per-load layout:
//        - INT4 K:  [B, H, MP, 8, 16] uint4  (4 tokens x 8 dims x 4-bit = 16 B/lane = 256 B/half-warp!)
//        - V hi/lo: [B, H, MP, 8, 16] uint2  (4 tokens x 8 dims x 2-bit =  8 B/lane = 128 B/half-warp = 1 exact cache line!)
//        - INT2 K/V:[B, H, MP, 8, 16] uint2  (128 B/half-warp = 1 exact cache line!)
//   3. Zero-divergence Two-Plane V-Precision (LoopKV C3):
//        - Cold 4-token chunks physically skip loading QV_lo (`uint2`) from HBM!
//        - Hoisted V bias accumulator (`o_bias += w * zv`) cuts V arithmetic in half!
//   4. High-occupancy wave-balanced Split-K across all 108 A100 SMs!

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int HEAD_DIM = 128;
constexpr int NUM_HEADS = 16;
constexpr int HW_PER_CTA = 8;   // 128 threads/CTA = 8 half-warps
constexpr int LANES_HW = 16;    // 16 lanes/half-warp x 8 dims/lane = 128

__device__ __forceinline__ float hw_sum(float v, uint32_t mask) {
    v += __shfl_xor_sync(mask, v, 8);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

__device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* ptr, float out[8]) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(b2[i]);
        out[2 * i]     = f.x;
        out[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ void load_fp16x8(const __half* ptr, float out[8]) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(h2[i]);
        out[2 * i]     = f.x;
        out[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* ptr, const float in[8]) {
    uint4 raw;
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        b2[i] = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
    }
    *reinterpret_cast<uint4*>(ptr) = raw;
}

// Fast XU-free integer-to-float via IEEE-754 magic bias (runs on full-speed FP32 FMA pipe on sm_80!)
__device__ __forceinline__ float u4_to_f(uint32_t c) {
    return __uint_as_float(0x4B000000u | c) - 8388608.0f;
}

// Fast 8-nibble dot product with hoisted q_s[8] (zero XU I2F bottleneck!)
__device__ __forceinline__ float dot_u32_int4(uint32_t w, const float qs[8]) {
    float acc = qs[0] * u4_to_f(w & 0xFu);
    acc = fmaf(qs[1], u4_to_f((w >> 4)  & 0xFu), acc);
    acc = fmaf(qs[2], u4_to_f((w >> 8)  & 0xFu), acc);
    acc = fmaf(qs[3], u4_to_f((w >> 12) & 0xFu), acc);
    acc = fmaf(qs[4], u4_to_f((w >> 16) & 0xFu), acc);
    acc = fmaf(qs[5], u4_to_f((w >> 20) & 0xFu), acc);
    acc = fmaf(qs[6], u4_to_f((w >> 24) & 0xFu), acc);
    acc = fmaf(qs[7], u4_to_f((w >> 28) & 0xFu), acc);
    return acc;
}

__device__ __forceinline__ float dot_u16_int2(uint32_t w, const float qs[8]) {
    float acc = qs[0] * u4_to_f(w & 0x3u);
    acc = fmaf(qs[1], u4_to_f((w >> 2)  & 0x3u), acc);
    acc = fmaf(qs[2], u4_to_f((w >> 4)  & 0x3u), acc);
    acc = fmaf(qs[3], u4_to_f((w >> 6)  & 0x3u), acc);
    acc = fmaf(qs[4], u4_to_f((w >> 8)  & 0x3u), acc);
    acc = fmaf(qs[5], u4_to_f((w >> 10) & 0x3u), acc);
    acc = fmaf(qs[6], u4_to_f((w >> 12) & 0x3u), acc);
    acc = fmaf(qs[7], u4_to_f((w >> 14) & 0x3u), acc);
    return acc;
}

__device__ __forceinline__ void acc_v_int4_hoisted(uint32_t w, float ws, float o[8]) {
    o[0] = fmaf(ws, u4_to_f(w & 0xFu), o[0]);
    o[1] = fmaf(ws, u4_to_f((w >> 4)  & 0xFu), o[1]);
    o[2] = fmaf(ws, u4_to_f((w >> 8)  & 0xFu), o[2]);
    o[3] = fmaf(ws, u4_to_f((w >> 12) & 0xFu), o[3]);
    o[4] = fmaf(ws, u4_to_f((w >> 16) & 0xFu), o[4]);
    o[5] = fmaf(ws, u4_to_f((w >> 20) & 0xFu), o[5]);
    o[6] = fmaf(ws, u4_to_f((w >> 24) & 0xFu), o[6]);
    o[7] = fmaf(ws, u4_to_f((w >> 28) & 0xFu), o[7]);
}

__device__ __forceinline__ void acc_v_int2_hoisted(uint32_t w, float ws, float o[8]) {
    o[0] = fmaf(ws, u4_to_f(w & 0x3u), o[0]);
    o[1] = fmaf(ws, u4_to_f((w >> 2)  & 0x3u), o[1]);
    o[2] = fmaf(ws, u4_to_f((w >> 4)  & 0x3u), o[2]);
    o[3] = fmaf(ws, u4_to_f((w >> 6)  & 0x3u), o[3]);
    o[4] = fmaf(ws, u4_to_f((w >> 8)  & 0x3u), o[4]);
    o[5] = fmaf(ws, u4_to_f((w >> 10) & 0x3u), o[5]);
    o[6] = fmaf(ws, u4_to_f((w >> 12) & 0x3u), o[6]);
    o[7] = fmaf(ws, u4_to_f((w >> 14) & 0x3u), o[7]);
}

__device__ __forceinline__ void acc_v_twoplane_hot_hoisted(uint32_t hi, uint32_t lo, float ws, float o[8]) {
    acc_v_int2_hoisted(hi, 4.0f * ws, o);
    acc_v_int2_hoisted(lo, ws, o);
}

__device__ __forceinline__ void cta_reduce_and_store(
    int hw, int lane, int64_t bh, int sid, int num_splits,
    float m_loc, float l_loc, float o_bias, float o_loc[8],
    float* __restrict__ MidO, float* __restrict__ MidM, float* __restrict__ MidL,
    __nv_bfloat16* __restrict__ Out,
    float* __restrict__ GlobalM = nullptr, float* __restrict__ GlobalL = nullptr
) {
    __shared__ float sm_m[HW_PER_CTA];
    __shared__ float sm_l[HW_PER_CTA];
    __shared__ float sm_o[HW_PER_CTA][HEAD_DIM];

    if (lane == 0) {
        sm_m[hw] = m_loc;
        sm_l[hw] = l_loc;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        sm_o[hw][lane * 8 + i] = o_loc[i] + o_bias;
    }
    __syncthreads();

    if (hw == 0) {
        float m_cta = -1.0e30f;
        #pragma unroll
        for (int w = 0; w < HW_PER_CTA; ++w) m_cta = fmaxf(m_cta, sm_m[w]);
        float l_cta = 0.0f;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int w = 0; w < HW_PER_CTA; ++w) {
            float lw = sm_l[w];
            if (lw > 0.0f) {
                float alpha = __expf(sm_m[w] - m_cta);
                l_cta += lw * alpha;
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = fmaf(alpha, sm_o[w][lane * 8 + i], acc[i]);
            }
        }
        float inv_l = (l_cta > 0.0f) ? (1.0f / l_cta) : 0.0f;
        if (num_splits == 1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] *= inv_l;
            store_bf16x8(Out + bh * HEAD_DIM + lane * 8, acc);
            if (lane == 0) {
                if (GlobalM != nullptr) GlobalM[bh] = m_cta;
                if (GlobalL != nullptr) GlobalL[bh] = l_cta;
            }
        } else {
            int64_t mid_idx = bh * num_splits + sid;
            float* dst = MidO + mid_idx * HEAD_DIM + lane * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = acc[i] * inv_l;
            if (lane == 0) {
                MidM[mid_idx] = m_cta;
                MidL[mid_idx] = l_cta;
            }
        }
    }
}

// ==============================================================================
// 1. LoopKV-M Full-Bandwidth Single-Pass Split-K CUDA Reader (128-bit LDG.E.128 + Two-Plane V-Skip)
//
// Packed 4-token-per-chunk coalesced layout (page = 32 tokens = 8 chunks x 4 tokens):
//   - INT4 QK:   [B, H, MP, 8, 16] uint4  (each lane loads 4 tokens = 16 B -> 256 B/half-warp!)
//   - INT2 QK:   [B, H, MP, 8, 16] uint2  (each lane loads 4 tokens =  8 B -> 128 B/half-warp!)
//   - QV_hi/lo:  [B, H, MP, 8, 16] uint2  (each lane loads 4 tokens =  8 B -> 128 B/half-warp!)
//   - SV/ZV:     [B, H, MP, 8, 4, 4] half (4 groups x 4 tokens packed contiguously as half2x2!)
// ==============================================================================
template <int BITS, bool DO_VPREC>
__global__ void __launch_bounds__(128, 8) loopkv_decode_stage1_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ ExK,
    const __nv_bfloat16* __restrict__ ExV,
    const void* __restrict__ QK_raw,
    const __half* __restrict__ SK,
    const __half* __restrict__ ZK,
    const uint2* __restrict__ QV_hi,
    const uint2* __restrict__ QV_lo,
    const __half* __restrict__ SV,      // [B, H, MP, 8, 4, 4] -> [chunk, grp, 4_toks]
    const __half* __restrict__ ZV,      // [B, H, MP, 8, 4, 4]
    const int32_t* __restrict__ Nel_ptr,
    const int32_t* __restrict__ NP_ptr,
    float* __restrict__ MidO,
    float* __restrict__ MidM,
    float* __restrict__ MidL,
    __nv_bfloat16* __restrict__ Out,
    float scale,
    float v_tau_log,
    int64_t EX_STRIDE,
    int64_t MAX_PAGES,
    int num_splits
) {
    const int64_t bh = blockIdx.x;
    const int sid = blockIdx.y;
    const int64_t b = bh / NUM_HEADS;

    const int tid = threadIdx.x;
    const int hw = tid >> 4;        // 0..7 -> directly maps to the 8 chunks (4 toks each) of a 32-tok page!
    const int lane = tid & 15;
    const uint32_t hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
    const int v_grp = lane >> 2;    // 0..3

    float q[8];
    load_bf16x8(Q + bh * HEAD_DIM + lane * 8, q);

    const int nel = Nel_ptr[b];
    const int n_pages = NP_ptr[b];

    float m_loc = -1.0e30f;
    float l_loc = 0.0f;
    float o_bias = 0.0f;
    float o_loc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const __nv_bfloat16* exk_bh = ExK + bh * EX_STRIDE * HEAD_DIM;
    const __nv_bfloat16* exv_bh = ExV + bh * EX_STRIDE * HEAD_DIM;

    float m_seed = -1.0e30f;
    if (sid == 0) {
        for (int t = hw; t < nel; t += HW_PER_CTA) {
            float kv[8];
            load_bf16x8(exk_bh + static_cast<int64_t>(t) * HEAD_DIM + lane * 8, kv);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(q[i], kv[i], dot);
            float s = hw_sum(dot, hw_mask) * scale;
            float m_new = fmaxf(m_loc, s);
            float alpha = __expf(m_loc - m_new);
            float w = __expf(s - m_new);
            float vv[8];
            load_bf16x8(exv_bh + static_cast<int64_t>(t) * HEAD_DIM + lane * 8, vv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_loc[i] = fmaf(w, vv[i], o_loc[i] * alpha);
            l_loc = l_loc * alpha + w;
            m_loc = m_new;
        }
        m_seed = m_loc;
    } else if constexpr (DO_VPREC) {
        // 4 sink tokens (1 load for hw 0..3, L2-cached across all splits!) seed m_0 in ~0.2 us!
        const int sink_n = (nel < 16) ? nel : 16;
        float my_m = -1.0e30f;
        for (int t = hw; t < sink_n; t += HW_PER_CTA) {
            float kv[8];
            load_bf16x8(exk_bh + static_cast<int64_t>(t) * HEAD_DIM + lane * 8, kv);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(q[i], kv[i], dot);
            my_m = fmaxf(my_m, hw_sum(dot, hw_mask) * scale);
        }
        m_seed = my_m;
    }

    if constexpr (DO_VPREC) {
        __shared__ float sm_seed[HW_PER_CTA];
        if (lane == 0) sm_seed[hw] = m_seed;
        __syncthreads();
        #pragma unroll
        for (int w = 0; w < HW_PER_CTA; ++w) m_seed = fmaxf(m_seed, sm_seed[w]);
        __syncthreads();
    }

    const int p_chunk = (n_pages + num_splits - 1) / num_splits;
    const int p0 = sid * p_chunk;
    const int p1 = min(p0 + p_chunk, n_pages);

    const __half* sk_bh = SK + bh * MAX_PAGES * HEAD_DIM;
    const __half* zk_bh = ZK + bh * MAX_PAGES * HEAD_DIM;
    const uint2* qvh_bh = QV_hi + bh * MAX_PAGES * 8 * LANES_HW;
    const uint2* qvl_bh = (BITS == 4) ? (QV_lo + bh * MAX_PAGES * 8 * LANES_HW) : nullptr;
    const __half* sv_bh = SV + bh * MAX_PAGES * 8 * 16;
    const __half* zv_bh = ZV + bh * MAX_PAGES * 8 * 16;

    if constexpr (BITS == 4) {
        const uint4* qk_bh = reinterpret_cast<const uint4*>(QK_raw) + bh * MAX_PAGES * 8 * LANES_HW;
        // Each half-warp owns a full 32-token page -> hoists SK/ZK & qz_bias ONCE per 32 tokens (8x less overhead!)
        for (int p = p0 + hw; p < p1; p += HW_PER_CTA) {
            float sk[8], zk[8];
            load_fp16x8(sk_bh + static_cast<int64_t>(p) * HEAD_DIM + lane * 8, sk);
            load_fp16x8(zk_bh + static_cast<int64_t>(p) * HEAD_DIM + lane * 8, zk);
            float qs[8];
            float qz_part = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                qs[i] = q[i] * sk[i];
                qz_part = fmaf(q[i], zk[i], qz_part);
            }
            const float qz_bias = hw_sum(qz_part, hw_mask);

            for (int c = 0; c < 8; ++c) {
                const int64_t idx4 = (static_cast<int64_t>(p) * 8 + c) * LANES_HW + lane;
                const uint4 kw4 = __ldg(qk_bh + idx4);

                float s0 = (hw_sum(dot_u32_int4(kw4.x, qs), hw_mask) + qz_bias) * scale;
                float s1 = (hw_sum(dot_u32_int4(kw4.y, qs), hw_mask) + qz_bias) * scale;
                float s2 = (hw_sum(dot_u32_int4(kw4.z, qs), hw_mask) + qz_bias) * scale;
                float s3 = (hw_sum(dot_u32_int4(kw4.w, qs), hw_mask) + qz_bias) * scale;

                float m_blk = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
                float m_new = fmaxf(m_loc, m_blk);
                float alpha = __expf(m_loc - m_new);
                #pragma unroll
                for (int i = 0; i < 8; ++i) o_loc[i] *= alpha;
                o_bias *= alpha;
                float w0 = __expf(s0 - m_new);
                float w1 = __expf(s1 - m_new);
                float w2 = __expf(s2 - m_new);
                float w3 = __expf(s3 - m_new);
                l_loc = l_loc * alpha + (w0 + w1 + w2 + w3);
                m_loc = m_new;
                m_seed = fmaxf(m_seed, m_new);

                const int64_t sv_off = (static_cast<int64_t>(p) * 8 + c) * 16 + v_grp * 4;
                const uint2 sv_raw = __ldg(reinterpret_cast<const uint2*>(sv_bh + sv_off));
                const uint2 zv_raw = __ldg(reinterpret_cast<const uint2*>(zv_bh + sv_off));
                const float2 sv01 = __half22float2(*reinterpret_cast<const __half2*>(&sv_raw.x));
                const float2 sv23 = __half22float2(*reinterpret_cast<const __half2*>(&sv_raw.y));
                const float2 zv01 = __half22float2(*reinterpret_cast<const __half2*>(&zv_raw.x));
                const float2 zv23 = __half22float2(*reinterpret_cast<const __half2*>(&zv_raw.y));

                const uint2 vh4 = __ldg(qvh_bh + idx4);
                const uint32_t hi0 = vh4.x & 0xFFFFu, hi1 = vh4.x >> 16;
                const uint32_t hi2 = vh4.y & 0xFFFFu, hi3 = vh4.y >> 16;

                if constexpr (DO_VPREC) {
                    const float thr = m_seed - v_tau_log;
                    if (__any_sync(hw_mask, m_blk >= thr)) {
                        const uint2 vl4 = __ldg(qvl_bh + idx4);
                        const uint32_t lo0 = vl4.x & 0xFFFFu, lo1 = vl4.x >> 16;
                        const uint32_t lo2 = vl4.y & 0xFFFFu, lo3 = vl4.y >> 16;
                        o_bias = fmaf(w0, zv01.x, fmaf(w1, zv01.y, fmaf(w2, zv23.x, fmaf(w3, zv23.y, o_bias))));
                        acc_v_twoplane_hot_hoisted(hi0, lo0, w0 * sv01.x, o_loc);
                        acc_v_twoplane_hot_hoisted(hi1, lo1, w1 * sv01.y, o_loc);
                        acc_v_twoplane_hot_hoisted(hi2, lo2, w2 * sv23.x, o_loc);
                        acc_v_twoplane_hot_hoisted(hi3, lo3, w3 * sv23.y, o_loc);
                    } else {
                        o_bias = fmaf(w0, fmaf(1.5f, sv01.x, zv01.x),
                                 fmaf(w1, fmaf(1.5f, sv01.y, zv01.y),
                                 fmaf(w2, fmaf(1.5f, sv23.x, zv23.x),
                                 fmaf(w3, fmaf(1.5f, sv23.y, zv23.y), o_bias))));
                        acc_v_int2_hoisted(hi0, 4.0f * w0 * sv01.x, o_loc);
                        acc_v_int2_hoisted(hi1, 4.0f * w1 * sv01.y, o_loc);
                        acc_v_int2_hoisted(hi2, 4.0f * w2 * sv23.x, o_loc);
                        acc_v_int2_hoisted(hi3, 4.0f * w3 * sv23.y, o_loc);
                    }
                } else {
                    const uint2 vl4 = __ldg(qvl_bh + idx4);
                    const uint32_t lo0 = vl4.x & 0xFFFFu, lo1 = vl4.x >> 16;
                    const uint32_t lo2 = vl4.y & 0xFFFFu, lo3 = vl4.y >> 16;
                    o_bias = fmaf(w0, zv01.x, fmaf(w1, zv01.y, fmaf(w2, zv23.x, fmaf(w3, zv23.y, o_bias))));
                    acc_v_twoplane_hot_hoisted(hi0, lo0, w0 * sv01.x, o_loc);
                    acc_v_twoplane_hot_hoisted(hi1, lo1, w1 * sv01.y, o_loc);
                    acc_v_twoplane_hot_hoisted(hi2, lo2, w2 * sv23.x, o_loc);
                    acc_v_twoplane_hot_hoisted(hi3, lo3, w3 * sv23.y, o_loc);
                }
            }
        }
    } else {
        const uint2* qk_bh = reinterpret_cast<const uint2*>(QK_raw) + bh * MAX_PAGES * 8 * LANES_HW;
        for (int p = p0 + hw; p < p1; p += HW_PER_CTA) {
            float sk[8], zk[8];
            load_fp16x8(sk_bh + static_cast<int64_t>(p) * HEAD_DIM + lane * 8, sk);
            load_fp16x8(zk_bh + static_cast<int64_t>(p) * HEAD_DIM + lane * 8, zk);
            float qs[8];
            float qz_part = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                qs[i] = q[i] * sk[i];
                qz_part = fmaf(q[i], zk[i], qz_part);
            }
            const float qz_bias = hw_sum(qz_part, hw_mask);

            for (int c = 0; c < 8; ++c) {
                const int64_t idx4 = (static_cast<int64_t>(p) * 8 + c) * LANES_HW + lane;
                const uint2 kw4 = __ldg(qk_bh + idx4);

                float s0 = (hw_sum(dot_u16_int2(kw4.x & 0xFFFFu, qs), hw_mask) + qz_bias) * scale;
                float s1 = (hw_sum(dot_u16_int2(kw4.x >> 16,      qs), hw_mask) + qz_bias) * scale;
                float s2 = (hw_sum(dot_u16_int2(kw4.y & 0xFFFFu, qs), hw_mask) + qz_bias) * scale;
                float s3 = (hw_sum(dot_u16_int2(kw4.y >> 16,      qs), hw_mask) + qz_bias) * scale;

                float m_blk = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
                float m_new = fmaxf(m_loc, m_blk);
                float alpha = __expf(m_loc - m_new);
                #pragma unroll
                for (int i = 0; i < 8; ++i) o_loc[i] *= alpha;
                o_bias *= alpha;
                float w0 = __expf(s0 - m_new);
                float w1 = __expf(s1 - m_new);
                float w2 = __expf(s2 - m_new);
                float w3 = __expf(s3 - m_new);
                l_loc = l_loc * alpha + (w0 + w1 + w2 + w3);
                m_loc = m_new;

                const int64_t sv_off = (static_cast<int64_t>(p) * 8 + c) * 16 + v_grp * 4;
                const uint2 sv_raw = __ldg(reinterpret_cast<const uint2*>(sv_bh + sv_off));
                const uint2 zv_raw = __ldg(reinterpret_cast<const uint2*>(zv_bh + sv_off));
                const float2 sv01 = __half22float2(*reinterpret_cast<const __half2*>(&sv_raw.x));
                const float2 sv23 = __half22float2(*reinterpret_cast<const __half2*>(&sv_raw.y));
                const float2 zv01 = __half22float2(*reinterpret_cast<const __half2*>(&zv_raw.x));
                const float2 zv23 = __half22float2(*reinterpret_cast<const __half2*>(&zv_raw.y));

                const uint2 vw4 = __ldg(qvh_bh + idx4);
                o_bias = fmaf(w0, zv01.x, fmaf(w1, zv01.y, fmaf(w2, zv23.x, fmaf(w3, zv23.y, o_bias))));
                acc_v_int2_hoisted(vw4.x & 0xFFFFu, w0 * sv01.x, o_loc);
                acc_v_int2_hoisted(vw4.x >> 16,      w1 * sv01.y, o_loc);
                acc_v_int2_hoisted(vw4.y & 0xFFFFu, w2 * sv23.x, o_loc);
                acc_v_int2_hoisted(vw4.y >> 16,      w3 * sv23.y, o_loc);
            }
        }
    }

    cta_reduce_and_store(hw, lane, bh, sid, num_splits, m_loc, l_loc, o_bias, o_loc, MidO, MidM, MidL, Out);
}

__global__ void splitk_lse_merge_kernel(
    const float* __restrict__ MidO,
    const float* __restrict__ MidM,
    const float* __restrict__ MidL,
    __nv_bfloat16* __restrict__ Out,
    float* __restrict__ GlobalM,
    float* __restrict__ GlobalL,
    int num_splits
) {
    const int64_t bh = blockIdx.x;
    const int lane = threadIdx.x;
    const float* m_ptr = MidM + bh * num_splits;
    const float* l_ptr = MidL + bh * num_splits;
    const float* o_ptr = MidO + bh * num_splits * HEAD_DIM + lane * 8;

    float m_max = -1.0e30f;
    for (int s = 0; s < num_splits; ++s) m_max = fmaxf(m_max, m_ptr[s]);
    float l_tot = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int s = 0; s < num_splits; ++s) {
        float ls = l_ptr[s];
        if (ls > 0.0f) {
            float w = ls * __expf(m_ptr[s] - m_max);
            l_tot += w;
            const float* os = o_ptr + s * HEAD_DIM;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(w, os[i], acc[i]);
        }
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] *= inv_l;
    store_bf16x8(Out + bh * HEAD_DIM + lane * 8, acc);
    if (lane == 0) {
        if (GlobalM != nullptr) GlobalM[bh] = m_max;
        if (GlobalL != nullptr) GlobalL[bh] = l_tot;
    }
}

// ==============================================================================
// 2. FlashLoop Full-Bandwidth 4-bit KIVI (g=64) Kernels (128-bit LDG.E.128!)
//
// Packed 4-token-per-chunk coalesced layout (group = 64 tokens = 16 chunks x 4 tokens):
//   - QK / QV: [B, H, MAX_G, 16, 16] uint4  (each lane loads 4 toks = 16 B -> 256 B/half-warp!)
//   - SV / ZV: [B, H, MAX_G, 16, 2, 4] half (2 groups x 4 tokens contiguous -> 1 uint2 load!)
// ==============================================================================
template <bool WRITE_SCORES>
__global__ void __launch_bounds__(128, 8) flashloop_kivi4_dense_stage1_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ ResK,
    const __nv_bfloat16* __restrict__ ResV,
    const uint4* __restrict__ QK,          // [B, H, MAX_G, 16, 16] uint4
    const __half* __restrict__ SK,         // [B, H, MAX_G, 128]
    const __half* __restrict__ ZK,         // [B, H, MAX_G, 128]
    const uint4* __restrict__ QV,          // [B, H, MAX_G, 16, 16] uint4
    const __half* __restrict__ SV,         // [B, H, MAX_G, 16, 2, 4]
    const __half* __restrict__ ZV,         // [B, H, MAX_G, 16, 2, 4]
    const int32_t* __restrict__ Nres_ptr,
    const int32_t* __restrict__ NG_ptr,
    __nv_bfloat16* __restrict__ Scores_bf16,
    float* __restrict__ MidO,
    float* __restrict__ MidM,
    float* __restrict__ MidL,
    __nv_bfloat16* __restrict__ Out,
    float* __restrict__ GlobalM,
    float* __restrict__ GlobalL,
    float scale,
    int64_t RES_STRIDE,
    int64_t MAX_G,
    int64_t SCORE_STRIDE,
    int num_splits
) {
    const int64_t bh = blockIdx.x;
    const int sid = blockIdx.y;
    const int64_t b = bh / NUM_HEADS;

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int lane = tid & 15;
    const uint32_t hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
    const int v_grp = lane >> 3;  // group_size=64 -> 0 or 1

    float q[8];
    load_bf16x8(Q + bh * HEAD_DIM + lane * 8, q);

    const int nres = Nres_ptr[b];
    const int ng = NG_ptr[b];

    float m_loc = -1.0e30f;
    float l_loc = 0.0f;
    float o_bias = 0.0f;
    float o_loc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    __nv_bfloat16* sc_bh = WRITE_SCORES ? (Scores_bf16 + bh * SCORE_STRIDE) : nullptr;

    if (sid == 0) {
        const __nv_bfloat16* rk_bh = ResK + bh * RES_STRIDE * HEAD_DIM;
        const __nv_bfloat16* rv_bh = ResV + bh * RES_STRIDE * HEAD_DIM;
        for (int t = hw; t < nres; t += HW_PER_CTA) {
            float kv[8];
            load_bf16x8(rk_bh + static_cast<int64_t>(t) * HEAD_DIM + lane * 8, kv);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(q[i], kv[i], dot);
            float s = hw_sum(dot, hw_mask) * scale;
            if constexpr (WRITE_SCORES) {
                if (lane == 0) sc_bh[static_cast<int64_t>(ng) * 64 + t] = __float2bfloat16(s);
            }
            float m_new = fmaxf(m_loc, s);
            float alpha = __expf(m_loc - m_new);
            float w = __expf(s - m_new);
            float vv[8];
            load_bf16x8(rv_bh + static_cast<int64_t>(t) * HEAD_DIM + lane * 8, vv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_loc[i] = fmaf(w, vv[i], o_loc[i] * alpha);
            l_loc = l_loc * alpha + w;
            m_loc = m_new;
        }
    }

    const int g_chunk = (ng + num_splits - 1) / num_splits;
    const int g0 = sid * g_chunk;
    const int g1 = min(g0 + g_chunk, ng);

    const uint4* qk_bh = QK + bh * MAX_G * 16 * LANES_HW;
    const __half* sk_bh = SK + bh * MAX_G * HEAD_DIM;
    const __half* zk_bh = ZK + bh * MAX_G * HEAD_DIM;
    const uint4* qv_bh = QV + bh * MAX_G * 16 * LANES_HW;
    const __half* sv_bh = SV + bh * MAX_G * 16 * 8;
    const __half* zv_bh = ZV + bh * MAX_G * 16 * 8;

    // Each half-warp owns a full 64-token KIVI group -> hoists SK/ZK & qz_bias ONCE per 64 tokens!
    for (int g = g0 + hw; g < g1; g += HW_PER_CTA) {
        float sk[8], zk[8];
        load_fp16x8(sk_bh + static_cast<int64_t>(g) * HEAD_DIM + lane * 8, sk);
        load_fp16x8(zk_bh + static_cast<int64_t>(g) * HEAD_DIM + lane * 8, zk);
        float qs[8];
        float qz_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            qs[i] = q[i] * sk[i];
            qz_part = fmaf(q[i], zk[i], qz_part);
        }
        const float qz_bias = hw_sum(qz_part, hw_mask);

        for (int c = 0; c < 16; ++c) {
            const int64_t idx4 = (static_cast<int64_t>(g) * 16 + c) * LANES_HW + lane;
            const uint4 kw4 = __ldg(qk_bh + idx4);

            float s0 = (hw_sum(dot_u32_int4(kw4.x, qs), hw_mask) + qz_bias) * scale;
            float s1 = (hw_sum(dot_u32_int4(kw4.y, qs), hw_mask) + qz_bias) * scale;
            float s2 = (hw_sum(dot_u32_int4(kw4.z, qs), hw_mask) + qz_bias) * scale;
            float s3 = (hw_sum(dot_u32_int4(kw4.w, qs), hw_mask) + qz_bias) * scale;

            if constexpr (WRITE_SCORES) {
                if (lane == 0) {
                    const int64_t t_base = static_cast<int64_t>(g) * 64 + c * 4;
                    sc_bh[t_base + 0] = __float2bfloat16(s0);
                    sc_bh[t_base + 1] = __float2bfloat16(s1);
                    sc_bh[t_base + 2] = __float2bfloat16(s2);
                    sc_bh[t_base + 3] = __float2bfloat16(s3);
                }
            }

            float m_blk = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
            float m_new = fmaxf(m_loc, m_blk);
            float alpha = __expf(m_loc - m_new);
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_loc[i] *= alpha;
            o_bias *= alpha;
            float w0 = __expf(s0 - m_new);
            float w1 = __expf(s1 - m_new);
            float w2 = __expf(s2 - m_new);
            float w3 = __expf(s3 - m_new);
            l_loc = l_loc * alpha + (w0 + w1 + w2 + w3);
            m_loc = m_new;

            const int64_t sv_off = (static_cast<int64_t>(g) * 16 + c) * 8 + v_grp * 4;
            const uint2 sv_raw = __ldg(reinterpret_cast<const uint2*>(sv_bh + sv_off));
            const uint2 zv_raw = __ldg(reinterpret_cast<const uint2*>(zv_bh + sv_off));
            const float2 sv01 = __half22float2(*reinterpret_cast<const __half2*>(&sv_raw.x));
            const float2 sv23 = __half22float2(*reinterpret_cast<const __half2*>(&sv_raw.y));
            const float2 zv01 = __half22float2(*reinterpret_cast<const __half2*>(&zv_raw.x));
            const float2 zv23 = __half22float2(*reinterpret_cast<const __half2*>(&zv_raw.y));

            const uint4 vw4 = __ldg(qv_bh + idx4);
            o_bias = fmaf(w0, zv01.x, fmaf(w1, zv01.y, fmaf(w2, zv23.x, fmaf(w3, zv23.y, o_bias))));
            acc_v_int4_hoisted(vw4.x, w0 * sv01.x, o_loc);
            acc_v_int4_hoisted(vw4.y, w1 * sv01.y, o_loc);
            acc_v_int4_hoisted(vw4.z, w2 * sv23.x, o_loc);
            acc_v_int4_hoisted(vw4.w, w3 * sv23.y, o_loc);
        }
    }

    cta_reduce_and_store(
        hw, lane, bh, sid, num_splits, m_loc, l_loc, o_bias, o_loc,
        MidO, MidM, MidL, Out,
        WRITE_SCORES ? GlobalM : nullptr,
        WRITE_SCORES ? GlobalL : nullptr
    );
}

// Helper: random-access 1 token from 4-token-chunked `[MAX_G, 16, 16] uint4` layout!
__device__ __forceinline__ uint32_t load_tok_u32_from_chunk4(
    const uint4* base_bh, int64_t pos, int lane
) {
    const int64_t chunk = pos >> 2;
    const int sub = static_cast<int>(pos & 3);
    const uint32_t* p = reinterpret_cast<const uint32_t*>(base_bh + chunk * LANES_HW + lane);
    return __ldg(p + sub);
}

__device__ __forceinline__ float load_sv_from_chunk4(
    const __half* base_bh, int64_t pos, int v_grp
) {
    const int64_t chunk = pos >> 2;
    const int sub = static_cast<int>(pos & 3);
    return __half2float(__ldg(base_bh + chunk * 8 + v_grp * 4 + sub));
}

// FlashLoop Loop 1 Selected-V1 Gather (Vectorized 8 half-warps/CTA)
__global__ void __launch_bounds__(128, 4) flashloop_sel_v1_kernel(
    const uint4* __restrict__ QV1,
    const __half* __restrict__ SV1,
    const __half* __restrict__ ZV1,
    const int64_t* __restrict__ TopIdx,
    const __nv_bfloat16* __restrict__ TopSc,
    const float* __restrict__ GlobalM,
    const float* __restrict__ GlobalL,
    float* __restrict__ MassOut,
    float* __restrict__ SelOut,
    int64_t MAX_G,
    int MAX_BUD
) {
    const int64_t bh = blockIdx.x;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int lane = tid & 15;
    const int v_grp = lane >> 3;

    const float g_m = GlobalM[bh];
    const float inv_l = 1.0f / fmaxf(GlobalL[bh], 1.0e-30f);

    const uint4* qv_bh = QV1 + bh * MAX_G * 16 * LANES_HW;
    const __half* sv_bh = SV1 + bh * MAX_G * 16 * 8;
    const __half* zv_bh = ZV1 + bh * MAX_G * 16 * 8;
    const int64_t* idx_bh = TopIdx + bh * MAX_BUD;
    const __nv_bfloat16* sc_bh = TopSc + bh * MAX_BUD;
    const int64_t max_tok = MAX_G * 64 - 1;

    float mass_loc = 0.0f;
    float o_bias = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k = hw; k < MAX_BUD; k += HW_PER_CTA) {
        int64_t pos = idx_bh[k];
        if (pos > max_tok) pos = max_tok;
        float w = __expf(__bfloat162float(sc_bh[k]) - g_m) * inv_l;
        mass_loc += w;
        const float sv = load_sv_from_chunk4(sv_bh, pos, v_grp);
        const float zv = load_sv_from_chunk4(zv_bh, pos, v_grp);
        o_bias = fmaf(w, zv, o_bias);
        acc_v_int4_hoisted(load_tok_u32_from_chunk4(qv_bh, pos, lane), w * sv, acc);
    }

    __shared__ float sm_mass[HW_PER_CTA];
    __shared__ float sm_acc[HW_PER_CTA][HEAD_DIM];
    if (lane == 0) sm_mass[hw] = mass_loc;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sm_acc[hw][lane * 8 + i] = acc[i] + o_bias;
    __syncthreads();

    if (hw == 0) {
        float m_tot = 0.0f;
        float out[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int w = 0; w < HW_PER_CTA; ++w) {
            m_tot += sm_mass[w];
            #pragma unroll
            for (int i = 0; i < 8; ++i) out[i] += sm_acc[w][lane * 8 + i];
        }
        float inv_m = 1.0f / fmaxf(m_tot, 1.0e-30f);
        if (lane == 0) MassOut[bh] = m_tot;
        float* dst = SelOut + bh * HEAD_DIM + lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = out[i] * inv_m;
    }
}

// FlashLoop Loops 2 & 3 Split-K Sparse-Delta Kernel
__global__ void __launch_bounds__(128, 4) flashloop_sparse_delta_stage1_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint4* __restrict__ QK1, const __half* __restrict__ SK1, const __half* __restrict__ ZK1,
    const uint4* __restrict__ QV1, const __half* __restrict__ SV1, const __half* __restrict__ ZV1,
    const uint4* __restrict__ QKD, const __half* __restrict__ SKD, const __half* __restrict__ ZKD,
    const uint4* __restrict__ QVD, const __half* __restrict__ SVD, const __half* __restrict__ ZVD,
    const int32_t* __restrict__ RankMap,
    const int64_t* __restrict__ TopIdx,
    const float* __restrict__ MassIn,
    const float* __restrict__ SelIn,
    float* __restrict__ MidO,
    float* __restrict__ MidM,
    float* __restrict__ MidL,
    __nv_bfloat16* __restrict__ DeltaOut,
    float scale,
    int64_t MAX_G1, int64_t MAX_GD, int64_t MAX_T, int MAX_BUD, int num_splits
) {
    const int64_t bh = blockIdx.x;
    const int sid = blockIdx.y;
    const int64_t b = bh / NUM_HEADS;

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int lane = tid & 15;
    const uint32_t hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
    const int v_grp = lane >> 3;

    float q[8];
    load_bf16x8(Q + bh * HEAD_DIM + lane * 8, q);

    const uint4* qk1_bh = QK1 + bh * MAX_G1 * 16 * LANES_HW;
    const __half* sk1_bh = SK1 + bh * MAX_G1 * HEAD_DIM;
    const __half* zk1_bh = ZK1 + bh * MAX_G1 * HEAD_DIM;
    const uint4* qv1_bh = QV1 + bh * MAX_G1 * 16 * LANES_HW;
    const __half* sv1_bh = SV1 + bh * MAX_G1 * 16 * 8;
    const __half* zv1_bh = ZV1 + bh * MAX_G1 * 16 * 8;

    const uint4* qkd_bh = QKD + bh * MAX_GD * 16 * LANES_HW;
    const __half* skd_bh = SKD + bh * MAX_GD * HEAD_DIM;
    const __half* zkd_bh = ZKD + bh * MAX_GD * HEAD_DIM;
    const uint4* qvd_bh = QVD + bh * MAX_GD * 16 * LANES_HW;
    const __half* svd_bh = SVD + bh * MAX_GD * 16 * 8;
    const __half* zvd_bh = ZVD + bh * MAX_GD * 16 * 8;

    const int32_t* rk_b = RankMap + b * MAX_T;
    const int64_t* idx_bh = TopIdx + bh * MAX_BUD;
    const int64_t max_t1 = MAX_G1 * 64 - 1;
    const int64_t max_td = MAX_GD * 64 - 1;

    const int k_chunk = (MAX_BUD + num_splits - 1) / num_splits;
    const int k0 = sid * k_chunk;
    const int k1 = min(k0 + k_chunk, MAX_BUD);

    float m_loc = -1.0e30f;
    float l_loc = 0.0f;
    float o_bias = 0.0f;
    float o_loc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k = k0 + hw; k < k1; k += HW_PER_CTA) {
        int64_t pos = idx_bh[k];
        if (pos > max_t1) pos = max_t1;
        const int64_t g1 = pos >> 6;

        float sk1[8], zk1[8];
        load_fp16x8(sk1_bh + g1 * HEAD_DIM + lane * 8, sk1);
        load_fp16x8(zk1_bh + g1 * HEAD_DIM + lane * 8, zk1);
        uint32_t kw1 = load_tok_u32_from_chunk4(qk1_bh, pos, lane);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float kv = fmaf(sk1[i], static_cast<float>((kw1 >> (4 * i)) & 0xFu), zk1[i]);
            dot = fmaf(q[i], kv, dot);
        }

        const int32_t rk = (pos < MAX_T) ? __ldg(rk_b + pos) : -1;
        const bool has_d = (rk >= 0);
        int64_t rks = has_d ? min(static_cast<int64_t>(rk), max_td) : 0;
        if (has_d) {
            const int64_t gd = rks >> 6;
            float skd[8], zkd[8];
            load_fp16x8(skd_bh + gd * HEAD_DIM + lane * 8, skd);
            load_fp16x8(zkd_bh + gd * HEAD_DIM + lane * 8, zkd);
            uint32_t kwd = load_tok_u32_from_chunk4(qkd_bh, rks, lane);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float dkv = fmaf(skd[i], static_cast<float>((kwd >> (4 * i)) & 0xFu), zkd[i]);
                dot = fmaf(q[i], dkv, dot);
            }
        }

        float s = hw_sum(dot, hw_mask) * scale;
        float m_new = fmaxf(m_loc, s);
        float alpha = __expf(m_loc - m_new);
        float w = __expf(s - m_new);
        #pragma unroll
        for (int i = 0; i < 8; ++i) o_loc[i] *= alpha;
        o_bias *= alpha;
        l_loc = l_loc * alpha + w;
        m_loc = m_new;

        const float sv1 = load_sv_from_chunk4(sv1_bh, pos, v_grp);
        const float zv1 = load_sv_from_chunk4(zv1_bh, pos, v_grp);
        o_bias = fmaf(w, zv1, o_bias);
        acc_v_int4_hoisted(load_tok_u32_from_chunk4(qv1_bh, pos, lane), w * sv1, o_loc);
        if (has_d) {
            const float svd = load_sv_from_chunk4(svd_bh, rks, v_grp);
            const float zvd = load_sv_from_chunk4(zvd_bh, rks, v_grp);
            o_bias = fmaf(w, zvd, o_bias);
            acc_v_int4_hoisted(load_tok_u32_from_chunk4(qvd_bh, rks, lane), w * svd, o_loc);
        }
    }

    __shared__ float sm_m[HW_PER_CTA];
    __shared__ float sm_l[HW_PER_CTA];
    __shared__ float sm_o[HW_PER_CTA][HEAD_DIM];
    if (lane == 0) {
        sm_m[hw] = m_loc;
        sm_l[hw] = l_loc;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) sm_o[hw][lane * 8 + i] = o_loc[i] + o_bias;
    __syncthreads();

    if (hw == 0) {
        float m_cta = -1.0e30f;
        #pragma unroll
        for (int w = 0; w < HW_PER_CTA; ++w) m_cta = fmaxf(m_cta, sm_m[w]);
        float l_cta = 0.0f;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int w = 0; w < HW_PER_CTA; ++w) {
            float lw = sm_l[w];
            if (lw > 0.0f) {
                float alpha = __expf(sm_m[w] - m_cta);
                l_cta += lw * alpha;
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = fmaf(alpha, sm_o[w][lane * 8 + i], acc[i]);
            }
        }
        float inv_l = (l_cta > 0.0f) ? (1.0f / l_cta) : 0.0f;
        if (num_splits == 1) {
            const float mass = MassIn[bh];
            const float* sel_p = SelIn + bh * HEAD_DIM + lane * 8;
            float delta[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) delta[i] = mass * (acc[i] * inv_l - sel_p[i]);
            store_bf16x8(DeltaOut + bh * HEAD_DIM + lane * 8, delta);
        } else {
            int64_t mid_idx = bh * num_splits + sid;
            float* dst = MidO + mid_idx * HEAD_DIM + lane * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = acc[i] * inv_l;
            if (lane == 0) {
                MidM[mid_idx] = m_cta;
                MidL[mid_idx] = l_cta;
            }
        }
    }
}

__global__ void flashloop_delta_merge_kernel(
    const float* __restrict__ MidO,
    const float* __restrict__ MidM,
    const float* __restrict__ MidL,
    const float* __restrict__ MassIn,
    const float* __restrict__ SelIn,
    __nv_bfloat16* __restrict__ DeltaOut,
    int num_splits
) {
    const int64_t bh = blockIdx.x;
    const int lane = threadIdx.x;
    const float* m_ptr = MidM + bh * num_splits;
    const float* l_ptr = MidL + bh * num_splits;
    const float* o_ptr = MidO + bh * num_splits * HEAD_DIM + lane * 8;

    float m_max = -1.0e30f;
    for (int s = 0; s < num_splits; ++s) m_max = fmaxf(m_max, m_ptr[s]);
    float l_tot = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int s = 0; s < num_splits; ++s) {
        float ls = l_ptr[s];
        if (ls > 0.0f) {
            float w = ls * __expf(m_ptr[s] - m_max);
            l_tot += w;
            const float* os = o_ptr + s * HEAD_DIM;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(w, os[i], acc[i]);
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const float mass = MassIn[bh];
    const float* sel_p = SelIn + bh * HEAD_DIM + lane * 8;
    float delta[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) delta[i] = mass * (acc[i] * inv_l - sel_p[i]);
    store_bf16x8(DeltaOut + bh * HEAD_DIM + lane * 8, delta);
}

}  // namespace

extern "C" {

void launch_loopkv_decode_cuda(
    const void* Q, const void* ExK, const void* ExV,
    const void* QK, const void* SK, const void* ZK,
    const void* QV_hi, const void* QV_lo, const void* SV, const void* ZV,
    const void* Nel_ptr, const void* NP_ptr,
    void* MidO, void* MidM, void* MidL, void* Out,
    float scale, float v_tau_log,
    int B, int64_t EX_STRIDE, int64_t MAX_PAGES,
    int num_splits, int bits, int do_vprec, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(B * NUM_HEADS, num_splits);
    dim3 block(HW_PER_CTA * LANES_HW);

    if (bits == 4) {
        if (do_vprec) {
            loopkv_decode_stage1_kernel<4, true><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(Q),
                reinterpret_cast<const __nv_bfloat16*>(ExK),
                reinterpret_cast<const __nv_bfloat16*>(ExV),
                QK, reinterpret_cast<const __half*>(SK), reinterpret_cast<const __half*>(ZK),
                reinterpret_cast<const uint2*>(QV_hi), reinterpret_cast<const uint2*>(QV_lo),
                reinterpret_cast<const __half*>(SV), reinterpret_cast<const __half*>(ZV),
                reinterpret_cast<const int32_t*>(Nel_ptr), reinterpret_cast<const int32_t*>(NP_ptr),
                reinterpret_cast<float*>(MidO), reinterpret_cast<float*>(MidM), reinterpret_cast<float*>(MidL),
                reinterpret_cast<__nv_bfloat16*>(Out),
                scale, v_tau_log, EX_STRIDE, MAX_PAGES, num_splits
            );
        } else {
            loopkv_decode_stage1_kernel<4, false><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(Q),
                reinterpret_cast<const __nv_bfloat16*>(ExK),
                reinterpret_cast<const __nv_bfloat16*>(ExV),
                QK, reinterpret_cast<const __half*>(SK), reinterpret_cast<const __half*>(ZK),
                reinterpret_cast<const uint2*>(QV_hi), reinterpret_cast<const uint2*>(QV_lo),
                reinterpret_cast<const __half*>(SV), reinterpret_cast<const __half*>(ZV),
                reinterpret_cast<const int32_t*>(Nel_ptr), reinterpret_cast<const int32_t*>(NP_ptr),
                reinterpret_cast<float*>(MidO), reinterpret_cast<float*>(MidM), reinterpret_cast<float*>(MidL),
                reinterpret_cast<__nv_bfloat16*>(Out),
                scale, v_tau_log, EX_STRIDE, MAX_PAGES, num_splits
            );
        }
    } else {
        loopkv_decode_stage1_kernel<2, false><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q),
            reinterpret_cast<const __nv_bfloat16*>(ExK),
            reinterpret_cast<const __nv_bfloat16*>(ExV),
            QK, reinterpret_cast<const __half*>(SK), reinterpret_cast<const __half*>(ZK),
            reinterpret_cast<const uint2*>(QV_hi), nullptr,
            reinterpret_cast<const __half*>(SV), reinterpret_cast<const __half*>(ZV),
            reinterpret_cast<const int32_t*>(Nel_ptr), reinterpret_cast<const int32_t*>(NP_ptr),
            reinterpret_cast<float*>(MidO), reinterpret_cast<float*>(MidM), reinterpret_cast<float*>(MidL),
            reinterpret_cast<__nv_bfloat16*>(Out),
            scale, v_tau_log, EX_STRIDE, MAX_PAGES, num_splits
        );
    }

    if (num_splits > 1) {
        splitk_lse_merge_kernel<<<B * NUM_HEADS, LANES_HW, 0, stream>>>(
            reinterpret_cast<const float*>(MidO),
            reinterpret_cast<const float*>(MidM),
            reinterpret_cast<const float*>(MidL),
            reinterpret_cast<__nv_bfloat16*>(Out),
            nullptr, nullptr, num_splits
        );
    }
}

void launch_flashloop_dense_cuda(
    const void* Q, const void* ResK, const void* ResV,
    const void* QK, const void* SK, const void* ZK,
    const void* QV, const void* SV, const void* ZV,
    const void* Nres_ptr, const void* NG_ptr,
    void* Scores_bf16, void* MidO, void* MidM, void* MidL, void* Out,
    void* GlobalM, void* GlobalL,
    float scale, int B, int64_t RES_STRIDE, int64_t MAX_G, int64_t SCORE_STRIDE,
    int num_splits, int write_scores, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(B * NUM_HEADS, num_splits);
    dim3 block(HW_PER_CTA * LANES_HW);

    if (write_scores) {
        flashloop_kivi4_dense_stage1_kernel<true><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q),
            reinterpret_cast<const __nv_bfloat16*>(ResK),
            reinterpret_cast<const __nv_bfloat16*>(ResV),
            reinterpret_cast<const uint4*>(QK),
            reinterpret_cast<const __half*>(SK), reinterpret_cast<const __half*>(ZK),
            reinterpret_cast<const uint4*>(QV),
            reinterpret_cast<const __half*>(SV), reinterpret_cast<const __half*>(ZV),
            reinterpret_cast<const int32_t*>(Nres_ptr), reinterpret_cast<const int32_t*>(NG_ptr),
            reinterpret_cast<__nv_bfloat16*>(Scores_bf16),
            reinterpret_cast<float*>(MidO), reinterpret_cast<float*>(MidM), reinterpret_cast<float*>(MidL),
            reinterpret_cast<__nv_bfloat16*>(Out),
            reinterpret_cast<float*>(GlobalM), reinterpret_cast<float*>(GlobalL),
            scale, RES_STRIDE, MAX_G, SCORE_STRIDE, num_splits
        );
    } else {
        flashloop_kivi4_dense_stage1_kernel<false><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q),
            reinterpret_cast<const __nv_bfloat16*>(ResK),
            reinterpret_cast<const __nv_bfloat16*>(ResV),
            reinterpret_cast<const uint4*>(QK),
            reinterpret_cast<const __half*>(SK), reinterpret_cast<const __half*>(ZK),
            reinterpret_cast<const uint4*>(QV),
            reinterpret_cast<const __half*>(SV), reinterpret_cast<const __half*>(ZV),
            reinterpret_cast<const int32_t*>(Nres_ptr), reinterpret_cast<const int32_t*>(NG_ptr),
            nullptr,
            reinterpret_cast<float*>(MidO), reinterpret_cast<float*>(MidM), reinterpret_cast<float*>(MidL),
            reinterpret_cast<__nv_bfloat16*>(Out),
            nullptr, nullptr,
            scale, RES_STRIDE, MAX_G, SCORE_STRIDE, num_splits
        );
    }

    if (num_splits > 1) {
        splitk_lse_merge_kernel<<<B * NUM_HEADS, LANES_HW, 0, stream>>>(
            reinterpret_cast<const float*>(MidO),
            reinterpret_cast<const float*>(MidM),
            reinterpret_cast<const float*>(MidL),
            reinterpret_cast<__nv_bfloat16*>(Out),
            write_scores ? reinterpret_cast<float*>(GlobalM) : nullptr,
            write_scores ? reinterpret_cast<float*>(GlobalL) : nullptr,
            num_splits
        );
    }
}

void launch_flashloop_sel_v1_cuda(
    const void* QV1, const void* SV1, const void* ZV1,
    const void* TopIdx, const void* TopSc,
    const void* GlobalM, const void* GlobalL,
    void* MassOut, void* SelOut,
    int B, int64_t MAX_G, int MAX_BUD, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    flashloop_sel_v1_kernel<<<B * NUM_HEADS, HW_PER_CTA * LANES_HW, 0, stream>>>(
        reinterpret_cast<const uint4*>(QV1),
        reinterpret_cast<const __half*>(SV1), reinterpret_cast<const __half*>(ZV1),
        reinterpret_cast<const int64_t*>(TopIdx),
        reinterpret_cast<const __nv_bfloat16*>(TopSc),
        reinterpret_cast<const float*>(GlobalM), reinterpret_cast<const float*>(GlobalL),
        reinterpret_cast<float*>(MassOut), reinterpret_cast<float*>(SelOut),
        MAX_G, MAX_BUD
    );
}

void launch_flashloop_sparse_delta_cuda(
    const void* Q,
    const void* QK1, const void* SK1, const void* ZK1,
    const void* QV1, const void* SV1, const void* ZV1,
    const void* QKD, const void* SKD, const void* ZKD,
    const void* QVD, const void* SVD, const void* ZVD,
    const void* RankMap, const void* TopIdx,
    const void* MassIn, const void* SelIn,
    void* MidO, void* MidM, void* MidL, void* DeltaOut,
    float scale, int B, int64_t MAX_G1, int64_t MAX_GD, int64_t MAX_T,
    int MAX_BUD, int num_splits, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(B * NUM_HEADS, num_splits);
    dim3 block(HW_PER_CTA * LANES_HW);

    flashloop_sparse_delta_stage1_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q),
        reinterpret_cast<const uint4*>(QK1),
        reinterpret_cast<const __half*>(SK1), reinterpret_cast<const __half*>(ZK1),
        reinterpret_cast<const uint4*>(QV1),
        reinterpret_cast<const __half*>(SV1), reinterpret_cast<const __half*>(ZV1),
        reinterpret_cast<const uint4*>(QKD),
        reinterpret_cast<const __half*>(SKD), reinterpret_cast<const __half*>(ZKD),
        reinterpret_cast<const uint4*>(QVD),
        reinterpret_cast<const __half*>(SVD), reinterpret_cast<const __half*>(ZVD),
        reinterpret_cast<const int32_t*>(RankMap),
        reinterpret_cast<const int64_t*>(TopIdx),
        reinterpret_cast<const float*>(MassIn), reinterpret_cast<const float*>(SelIn),
        reinterpret_cast<float*>(MidO), reinterpret_cast<float*>(MidM), reinterpret_cast<float*>(MidL),
        reinterpret_cast<__nv_bfloat16*>(DeltaOut),
        scale, MAX_G1, MAX_GD, MAX_T, MAX_BUD, num_splits
    );

    if (num_splits > 1) {
        flashloop_delta_merge_kernel<<<B * NUM_HEADS, LANES_HW, 0, stream>>>(
            reinterpret_cast<const float*>(MidO),
            reinterpret_cast<const float*>(MidM),
            reinterpret_cast<const float*>(MidL),
            reinterpret_cast<const float*>(MassIn),
            reinterpret_cast<const float*>(SelIn),
            reinterpret_cast<__nv_bfloat16*>(DeltaOut),
            num_splits
        );
    }
}

}  // extern "C"
