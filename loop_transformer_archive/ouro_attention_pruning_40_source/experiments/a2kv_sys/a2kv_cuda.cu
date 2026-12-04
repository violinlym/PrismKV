// Ultra-Fast Native A100 (sm_80) CUDA Kernels for A2KV (Adaptive Asymmetric KV).
//
// Key A100 Hardware Optimizations:
//   1. Exact IEEE-754 magic-constant int->fp32 unpack (0x4B000000u = 2^23 = 8388608.0f):
//      1 LOP3 + 1 FSUB per code, zero I2F stalls!
//   2. Algebraic scale/min folding: zero per-element zero-point add on K or V!
//   3. Lane-0-only SFU __expf() + 4-token mini-tile online softmax rescaling:
//      cuts SFU __expf traffic by 16x and acc*=alpha rescaling by 4x!
//   4. 256 threads/CTA (16 half-warps) + exact half-warp active masks (100% deadlock-free).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {

// Exact branchless unsigned int [0..255] -> float32 via IEEE-754 2^23 exponent trick!
__device__ __forceinline__ float u_to_f32(uint32_t x) {
    return __int_as_float(0x4B000000u | x) - 8388608.0f;
}

__device__ __forceinline__ float halfwarp_sum(float v, uint32_t mask) {
    v += __shfl_xor_sync(mask, v, 8);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

template <bool K_IS_INT4, bool WRITE_SCORES>
__global__ void __launch_bounds__(256, 4) decode_quant_stage1_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [B, H, 128]
    const uint32_t* __restrict__ K_slab,       // INT4: [H, KS, 16]; INT8: [H, KS, 32]
    const __half* __restrict__ K_sm,           // [H, 4, KS] fp16
    const uint32_t* __restrict__ V_slab,       // [H, VS, 16]
    const __half* __restrict__ V_sm,           // [H, 4, VS] fp16
    const int32_t* __restrict__ Route_k,       // [B, MAX_LEN]
    const int32_t* __restrict__ Route_v,       // [B, MAX_LEN]
    const int32_t* __restrict__ Live_len,      // [B]
    float* __restrict__ Mid_O,                 // [B, H, NUM_SPLITS, 128]
    float* __restrict__ Mid_LSE,               // [B, H, NUM_SPLITS]
    float* __restrict__ Score_buf,             // [B, H, MAX_LEN]
    float scale,
    int64_t KS, int64_t VS, int64_t MAX_LEN, int NUM_SPLITS
) {
    constexpr int NUM_HW = 16;   // 256 threads / 16 = 16 half-warps per CTA
    const int64_t b = blockIdx.x;
    const int64_t h = blockIdx.y;
    const int64_t s = blockIdx.z;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;     // 0..15
    const int lane = tid & 15;   // 0..15 (owns dims lane*8 .. lane*8+7)
    const int grp = lane >> 3;   // 0 (dims 0..63) or 1 (dims 64..127)
    const uint32_t hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
    const int src_lane0 = (hw & 1) ? 16 : 0;

    const int seq_len = Live_len[b];
    const int tokens_per_split = (seq_len + NUM_SPLITS - 1) / NUM_SPLITS;
    const int chunk = ((tokens_per_split + NUM_HW - 1) / NUM_HW) * NUM_HW;
    const int t_start = static_cast<int>(s) * chunk;
    const int t_end = min(t_start + chunk, seq_len);

    const int64_t H = gridDim.y;
    const int64_t mo_base = ((b * H + h) * NUM_SPLITS + s) * 128;
    const int64_t ml_idx = (b * H + h) * NUM_SPLITS + s;

    if (t_start >= t_end) {
        if (tid == 0) Mid_LSE[ml_idx] = -INFINITY;
        if (tid < 128) Mid_O[mo_base + tid] = 0.0f;
        return;
    }

    // Load 8 query elements via vectorized uint4 (16 bytes = 8 BF16s in ONE LDG.128!)
    const uint4 q_raw = reinterpret_cast<const uint4*>(Q + (b * H + h) * 128)[lane];
    const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(&q_raw);
    const float q0 = __bfloat162float(qp[0]) * scale;
    const float q1 = __bfloat162float(qp[1]) * scale;
    const float q2 = __bfloat162float(qp[2]) * scale;
    const float q3 = __bfloat162float(qp[3]) * scale;
    const float q4 = __bfloat162float(qp[4]) * scale;
    const float q5 = __bfloat162float(qp[5]) * scale;
    const float q6 = __bfloat162float(qp[6]) * scale;
    const float q7 = __bfloat162float(qp[7]) * scale;

    // Group sum of q (lanes 0..7 -> sum(q[0..63]), lanes 8..15 -> sum(q[64..127]))
    float q_grp_sum = (q0 + q1) + (q2 + q3) + (q4 + q5) + (q6 + q7);
    q_grp_sum += __shfl_xor_sync(hw_mask, q_grp_sum, 4);
    q_grp_sum += __shfl_xor_sync(hw_mask, q_grp_sum, 2);
    q_grp_sum += __shfl_xor_sync(hw_mask, q_grp_sum, 1);

    const int32_t* rk_b = Route_k + b * MAX_LEN;
    const int32_t* rv_b = Route_v + b * MAX_LEN;
    const uint32_t* k_slab_h = K_slab + h * KS * (K_IS_INT4 ? 16 : 32);
    const __half* k_sm_h = K_sm + h * 4 * KS;
    const uint32_t* v_slab_h = V_slab + h * VS * 16;
    const __half* v_sm_h = V_sm + h * 4 * VS;
    float* sc_bh = WRITE_SCORES ? (Score_buf + (b * H + h) * MAX_LEN) : nullptr;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    float bias = 0.0f;

    // 4-token mini-tile loop: 4x fewer acc*=alpha rescalings, 16x fewer SFU __expf calls!
    constexpr int UNROLL = 4;
    int t = t_start + hw;
    for (; t + (UNROLL - 1) * NUM_HW < t_end; t += UNROLL * NUM_HW) {
        float sc_arr[UNROLL];
        int64_t vs_arr[UNROLL];

        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int tu = t + u * NUM_HW;
            const int64_t ks = static_cast<int64_t>(rk_b[tu]);
            vs_arr[u] = static_cast<int64_t>(rv_b[tu]);
            float k_sc = __half2float(__ldg(&k_sm_h[(grp * 2) * KS + ks]));
            float k_mn = __half2float(__ldg(&k_sm_h[(grp * 2 + 1) * KS + ks]));

            float dot_part;
            if constexpr (K_IS_INT4) {
                uint32_t w = __ldg(&k_slab_h[ks * 16 + lane]);
                dot_part = q0 * u_to_f32(w & 0xFu)
                         + q1 * u_to_f32((w >> 4) & 0xFu)
                         + q2 * u_to_f32((w >> 8) & 0xFu)
                         + q3 * u_to_f32((w >> 12) & 0xFu)
                         + q4 * u_to_f32((w >> 16) & 0xFu)
                         + q5 * u_to_f32((w >> 20) & 0xFu)
                         + q6 * u_to_f32((w >> 24) & 0xFu)
                         + q7 * u_to_f32((w >> 28) & 0xFu);
            } else {
                uint2 w2 = __ldg(reinterpret_cast<const uint2*>(k_slab_h + ks * 32) + lane);
                uint32_t w0 = w2.x, w1 = w2.y;
                dot_part = q0 * u_to_f32(w0 & 0xFFu)
                         + q1 * u_to_f32((w0 >> 8) & 0xFFu)
                         + q2 * u_to_f32((w0 >> 16) & 0xFFu)
                         + q3 * u_to_f32((w0 >> 24) & 0xFFu)
                         + q4 * u_to_f32(w1 & 0xFFu)
                         + q5 * u_to_f32((w1 >> 8) & 0xFFu)
                         + q6 * u_to_f32((w1 >> 16) & 0xFFu)
                         + q7 * u_to_f32((w1 >> 24) & 0xFFu);
            }
            dot_part *= k_sc;
            if ((lane & 7) == 0) dot_part += k_mn * q_grp_sum;
            sc_arr[u] = halfwarp_sum(dot_part, hw_mask);
            if constexpr (WRITE_SCORES) {
                if (lane == 0) sc_bh[tu] = sc_arr[u];
            }
        }

        // Compute online softmax weights ONLY on lane 0 (16x fewer SFU __expf!), broadcast via shuffle!
        float alpha = 1.0f;
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        if (lane == 0) {
            float m_blk = fmaxf(fmaxf(sc_arr[0], sc_arr[1]), fmaxf(sc_arr[2], sc_arr[3]));
            float m_new = fmaxf(m_i, m_blk);
            alpha = (m_i == -INFINITY) ? 0.0f : __expf(m_i - m_new);
            p0 = __expf(sc_arr[0] - m_new);
            p1 = __expf(sc_arr[1] - m_new);
            p2 = __expf(sc_arr[2] - m_new);
            p3 = __expf(sc_arr[3] - m_new);
            l_i = l_i * alpha + (p0 + p1 + p2 + p3);
            m_i = m_new;
        }
        alpha = __shfl_sync(hw_mask, alpha, src_lane0);
        p0 = __shfl_sync(hw_mask, p0, src_lane0);
        p1 = __shfl_sync(hw_mask, p1, src_lane0);
        p2 = __shfl_sync(hw_mask, p2, src_lane0);
        p3 = __shfl_sync(hw_mask, p3, src_lane0);
        float p_arr[4] = {p0, p1, p2, p3};

        // Rescale accumulators ONCE per 4 tokens!
        acc0 *= alpha; acc1 *= alpha; acc2 *= alpha; acc3 *= alpha;
        acc4 *= alpha; acc5 *= alpha; acc6 *= alpha; acc7 *= alpha;
        bias *= alpha;

        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int64_t vs = vs_arr[u];
            const float pu = p_arr[u];
            float v_sc = __half2float(__ldg(&v_sm_h[(grp * 2) * VS + vs]));
            float v_mn = __half2float(__ldg(&v_sm_h[(grp * 2 + 1) * VS + vs]));
            uint32_t vw = __ldg(&v_slab_h[vs * 16 + lane]);

            float ps = pu * v_sc;
            bias = fmaf(pu, v_mn, bias);
            acc0 = fmaf(ps, u_to_f32(vw & 0xFu), acc0);
            acc1 = fmaf(ps, u_to_f32((vw >> 4) & 0xFu), acc1);
            acc2 = fmaf(ps, u_to_f32((vw >> 8) & 0xFu), acc2);
            acc3 = fmaf(ps, u_to_f32((vw >> 12) & 0xFu), acc3);
            acc4 = fmaf(ps, u_to_f32((vw >> 16) & 0xFu), acc4);
            acc5 = fmaf(ps, u_to_f32((vw >> 20) & 0xFu), acc5);
            acc6 = fmaf(ps, u_to_f32((vw >> 24) & 0xFu), acc6);
            acc7 = fmaf(ps, u_to_f32((vw >> 28) & 0xFu), acc7);
        }
    }

    // Tail tokens (< 4 * NUM_HW remaining)
    for (; t < t_end; t += NUM_HW) {
        const int64_t ks = static_cast<int64_t>(rk_b[t]);
        float k_sc = __half2float(__ldg(&k_sm_h[(grp * 2) * KS + ks]));
        float k_mn = __half2float(__ldg(&k_sm_h[(grp * 2 + 1) * KS + ks]));
        float dot_part;
        if constexpr (K_IS_INT4) {
            uint32_t w = __ldg(&k_slab_h[ks * 16 + lane]);
            dot_part = q0 * u_to_f32(w & 0xFu) + q1 * u_to_f32((w >> 4) & 0xFu)
                     + q2 * u_to_f32((w >> 8) & 0xFu) + q3 * u_to_f32((w >> 12) & 0xFu)
                     + q4 * u_to_f32((w >> 16) & 0xFu) + q5 * u_to_f32((w >> 20) & 0xFu)
                     + q6 * u_to_f32((w >> 24) & 0xFu) + q7 * u_to_f32((w >> 28) & 0xFu);
        } else {
            uint2 w2 = __ldg(reinterpret_cast<const uint2*>(k_slab_h + ks * 32) + lane);
            uint32_t w0 = w2.x, w1 = w2.y;
            dot_part = q0 * u_to_f32(w0 & 0xFFu) + q1 * u_to_f32((w0 >> 8) & 0xFFu)
                     + q2 * u_to_f32((w0 >> 16) & 0xFFu) + q3 * u_to_f32((w0 >> 24) & 0xFFu)
                     + q4 * u_to_f32(w1 & 0xFFu) + q5 * u_to_f32((w1 >> 8) & 0xFFu)
                     + q6 * u_to_f32((w1 >> 16) & 0xFFu) + q7 * u_to_f32((w1 >> 24) & 0xFFu);
        }
        dot_part *= k_sc;
        if ((lane & 7) == 0) dot_part += k_mn * q_grp_sum;
        float score = halfwarp_sum(dot_part, hw_mask);
        if constexpr (WRITE_SCORES) {
            if (lane == 0) sc_bh[t] = score;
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
        bias *= alpha;

        const int64_t vs = static_cast<int64_t>(rv_b[t]);
        float v_sc = __half2float(__ldg(&v_sm_h[(grp * 2) * VS + vs]));
        float v_mn = __half2float(__ldg(&v_sm_h[(grp * 2 + 1) * VS + vs]));
        uint32_t vw = __ldg(&v_slab_h[vs * 16 + lane]);
        float ps = p * v_sc;
        bias = fmaf(p, v_mn, bias);
        acc0 = fmaf(ps, u_to_f32(vw & 0xFu), acc0);
        acc1 = fmaf(ps, u_to_f32((vw >> 4) & 0xFu), acc1);
        acc2 = fmaf(ps, u_to_f32((vw >> 8) & 0xFu), acc2);
        acc3 = fmaf(ps, u_to_f32((vw >> 12) & 0xFu), acc3);
        acc4 = fmaf(ps, u_to_f32((vw >> 16) & 0xFu), acc4);
        acc5 = fmaf(ps, u_to_f32((vw >> 20) & 0xFu), acc5);
        acc6 = fmaf(ps, u_to_f32((vw >> 24) & 0xFu), acc6);
        acc7 = fmaf(ps, u_to_f32((vw >> 28) & 0xFu), acc7);
    }

    // Broadcast lane-0 l_i across half-warp for normalization
    float l_hw = __shfl_sync(hw_mask, l_i, src_lane0);
    __shared__ float smem_m[NUM_HW];
    __shared__ float smem_l[NUM_HW];
    __shared__ float smem_o[NUM_HW][128];

    if (lane == 0) {
        smem_m[hw] = m_i;
        smem_l[hw] = l_i;
    }
    float inv_l = (l_hw > 0.0f) ? (1.0f / l_hw) : 0.0f;
    smem_o[hw][lane * 8 + 0] = (acc0 + bias) * inv_l;
    smem_o[hw][lane * 8 + 1] = (acc1 + bias) * inv_l;
    smem_o[hw][lane * 8 + 2] = (acc2 + bias) * inv_l;
    smem_o[hw][lane * 8 + 3] = (acc3 + bias) * inv_l;
    smem_o[hw][lane * 8 + 4] = (acc4 + bias) * inv_l;
    smem_o[hw][lane * 8 + 5] = (acc5 + bias) * inv_l;
    smem_o[hw][lane * 8 + 6] = (acc6 + bias) * inv_l;
    smem_o[hw][lane * 8 + 7] = (acc7 + bias) * inv_l;
    __syncthreads();

    if (tid < 128) {
        float m_cta = -INFINITY;
        #pragma unroll
        for (int i = 0; i < NUM_HW; ++i) m_cta = fmaxf(m_cta, smem_m[i]);

        float l_cta = 0.0f;
        float o_cta = 0.0f;
        #pragma unroll
        for (int i = 0; i < NUM_HW; ++i) {
            if (smem_l[i] > 0.0f) {
                float w = smem_l[i] * __expf(smem_m[i] - m_cta);
                l_cta += w;
                o_cta += w * smem_o[i][tid];
            }
        }
        Mid_O[mo_base + tid] = (l_cta > 0.0f) ? (o_cta / l_cta) : 0.0f;
        if (tid == 0) {
            Mid_LSE[ml_idx] = (l_cta > 0.0f) ? (m_cta + logf(l_cta)) : -INFINITY;
        }
    }
}

template <bool K_IS_INT4>
__global__ void quant_append_packed_kernel(
    const __nv_bfloat16* __restrict__ K_new,
    const __nv_bfloat16* __restrict__ V_new,
    uint32_t* __restrict__ K_slab,
    __half* __restrict__ K_sm,
    uint32_t* __restrict__ V_slab,
    __half* __restrict__ V_sm,
    const int32_t* __restrict__ Write_k,
    const int32_t* __restrict__ Write_v,
    int32_t* __restrict__ Route_k,
    int32_t* __restrict__ Route_v,
    const int32_t* __restrict__ Live_len,
    int64_t KS, int64_t VS, int64_t MAX_LEN
) {
    const int64_t b = blockIdx.x;
    const int64_t h = blockIdx.y;
    const int64_t H = gridDim.y;
    const int lane = threadIdx.x;
    const int grp = lane >> 3;

    const int64_t ks = static_cast<int64_t>(Write_k[b]);
    const int64_t vs = static_cast<int64_t>(Write_v[b]);
    const int64_t pos = static_cast<int64_t>(Live_len[b]);

    const __nv_bfloat16* kp = K_new + (b * H + h) * 128 + lane * 8;
    float kv[8];
    float kmn = INFINITY, kmx = -INFINITY;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        kv[i] = __bfloat162float(kp[i]);
        kmn = fminf(kmn, kv[i]);
        kmx = fmaxf(kmx, kv[i]);
    }
    kmn = fminf(kmn, __shfl_xor_sync(0x0000ffffu, kmn, 4));
    kmn = fminf(kmn, __shfl_xor_sync(0x0000ffffu, kmn, 2));
    kmn = fminf(kmn, __shfl_xor_sync(0x0000ffffu, kmn, 1));
    kmx = fmaxf(kmx, __shfl_xor_sync(0x0000ffffu, kmx, 4));
    kmx = fmaxf(kmx, __shfl_xor_sync(0x0000ffffu, kmx, 2));
    kmx = fmaxf(kmx, __shfl_xor_sync(0x0000ffffu, kmx, 1));

    const float kqmax = K_IS_INT4 ? 15.0f : 255.0f;
    __half ksc_h = __float2half(fmaxf((kmx - kmn) / kqmax, 1e-6f));
    __half kmn_h = __float2half(kmn);
    float ksc_f = __half2float(ksc_h);
    float kmn_f = __half2float(kmn_h);
    float inv_ksc = 1.0f / ksc_f;

    if ((lane & 7) == 0) {
        K_sm[h * 4 * KS + (grp * 2) * KS + ks] = ksc_h;
        K_sm[h * 4 * KS + (grp * 2 + 1) * KS + ks] = kmn_h;
    }
    if constexpr (K_IS_INT4) {
        uint32_t packed = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t q = static_cast<uint32_t>(fminf(fmaxf(rintf((kv[i] - kmn_f) * inv_ksc), 0.0f), 15.0f));
            packed |= (q << (i * 4));
        }
        K_slab[(h * KS + ks) * 16 + lane] = packed;
    } else {
        uint32_t w0 = 0u, w1 = 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t q0 = static_cast<uint32_t>(fminf(fmaxf(rintf((kv[i] - kmn_f) * inv_ksc), 0.0f), 255.0f));
            uint32_t q1 = static_cast<uint32_t>(fminf(fmaxf(rintf((kv[i + 4] - kmn_f) * inv_ksc), 0.0f), 255.0f));
            w0 |= (q0 << (i * 8));
            w1 |= (q1 << (i * 8));
        }
        reinterpret_cast<uint2*>(K_slab + (h * KS + ks) * 32)[lane] = make_uint2(w0, w1);
    }

    const __nv_bfloat16* vp = V_new + (b * H + h) * 128 + lane * 8;
    float vv[8];
    float vmn = INFINITY, vmx = -INFINITY;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        vv[i] = __bfloat162float(vp[i]);
        vmn = fminf(vmn, vv[i]);
        vmx = fmaxf(vmx, vv[i]);
    }
    vmn = fminf(vmn, __shfl_xor_sync(0x0000ffffu, vmn, 4));
    vmn = fminf(vmn, __shfl_xor_sync(0x0000ffffu, vmn, 2));
    vmn = fminf(vmn, __shfl_xor_sync(0x0000ffffu, vmn, 1));
    vmx = fmaxf(vmx, __shfl_xor_sync(0x0000ffffu, vmx, 4));
    vmx = fmaxf(vmx, __shfl_xor_sync(0x0000ffffu, vmx, 2));
    vmx = fmaxf(vmx, __shfl_xor_sync(0x0000ffffu, vmx, 1));

    __half vsc_h = __float2half(fmaxf((vmx - vmn) / 15.0f, 1e-6f));
    __half vmn_h = __float2half(vmn);
    float vsc_f = __half2float(vsc_h);
    float vmn_f = __half2float(vmn_h);
    float inv_vsc = 1.0f / vsc_f;

    if ((lane & 7) == 0) {
        V_sm[h * 4 * VS + (grp * 2) * VS + vs] = vsc_h;
        V_sm[h * 4 * VS + (grp * 2 + 1) * VS + vs] = vmn_h;
    }
    uint32_t vpacked = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t q = static_cast<uint32_t>(fminf(fmaxf(rintf((vv[i] - vmn_f) * inv_vsc), 0.0f), 15.0f));
        vpacked |= (q << (i * 4));
    }
    V_slab[(h * VS + vs) * 16 + lane] = vpacked;

    if (h == 0 && lane == 0) {
        Route_k[b * MAX_LEN + pos] = static_cast<int32_t>(ks);
        Route_v[b * MAX_LEN + pos] = static_cast<int32_t>(vs);
    }
}

}  // namespace

extern "C" {

void launch_decode_quant_stage1(
    const void* Q,
    const void* K_slab, const void* K_sm,
    const void* V_slab, const void* V_sm,
    const int32_t* Route_k, const int32_t* Route_v, const int32_t* Live_len,
    float* Mid_O, float* Mid_LSE, float* Score_buf,
    float scale,
    int B, int H, int NUM_SPLITS,
    int64_t KS, int64_t VS, int64_t MAX_LEN,
    int k_is_int4, int write_scores,
    void* stream_ptr
) {
    dim3 grid(B, H, NUM_SPLITS);
    dim3 block(256);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    if (k_is_int4 && write_scores) {
        decode_quant_stage1_kernel<true, true><<<grid, block, 0, stream>>>(
            (const __nv_bfloat16*)Q, (const uint32_t*)K_slab, (const __half*)K_sm,
            (const uint32_t*)V_slab, (const __half*)V_sm,
            Route_k, Route_v, Live_len, Mid_O, Mid_LSE, Score_buf,
            scale, KS, VS, MAX_LEN, NUM_SPLITS);
    } else if (k_is_int4 && !write_scores) {
        decode_quant_stage1_kernel<true, false><<<grid, block, 0, stream>>>(
            (const __nv_bfloat16*)Q, (const uint32_t*)K_slab, (const __half*)K_sm,
            (const uint32_t*)V_slab, (const __half*)V_sm,
            Route_k, Route_v, Live_len, Mid_O, Mid_LSE, Score_buf,
            scale, KS, VS, MAX_LEN, NUM_SPLITS);
    } else if (!k_is_int4 && write_scores) {
        decode_quant_stage1_kernel<false, true><<<grid, block, 0, stream>>>(
            (const __nv_bfloat16*)Q, (const uint32_t*)K_slab, (const __half*)K_sm,
            (const uint32_t*)V_slab, (const __half*)V_sm,
            Route_k, Route_v, Live_len, Mid_O, Mid_LSE, Score_buf,
            scale, KS, VS, MAX_LEN, NUM_SPLITS);
    } else {
        decode_quant_stage1_kernel<false, false><<<grid, block, 0, stream>>>(
            (const __nv_bfloat16*)Q, (const uint32_t*)K_slab, (const __half*)K_sm,
            (const uint32_t*)V_slab, (const __half*)V_sm,
            Route_k, Route_v, Live_len, Mid_O, Mid_LSE, Score_buf,
            scale, KS, VS, MAX_LEN, NUM_SPLITS);
    }
}

void launch_quant_append(
    const void* K_new, const void* V_new,
    void* K_slab, void* K_sm,
    void* V_slab, void* V_sm,
    const int32_t* Write_k, const int32_t* Write_v,
    int32_t* Route_k, int32_t* Route_v,
    const int32_t* Live_len,
    int B, int H, int64_t KS, int64_t VS, int64_t MAX_LEN,
    int k_is_int4, void* stream_ptr
) {
    dim3 grid(B, H);
    dim3 block(16);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (k_is_int4) {
        quant_append_packed_kernel<true><<<grid, block, 0, stream>>>(
            (const __nv_bfloat16*)K_new, (const __nv_bfloat16*)V_new,
            (uint32_t*)K_slab, (__half*)K_sm, (uint32_t*)V_slab, (__half*)V_sm,
            Write_k, Write_v, Route_k, Route_v, Live_len, KS, VS, MAX_LEN);
    } else {
        quant_append_packed_kernel<false><<<grid, block, 0, stream>>>(
            (const __nv_bfloat16*)K_new, (const __nv_bfloat16*)V_new,
            (uint32_t*)K_slab, (__half*)K_sm, (uint32_t*)V_slab, (__half*)V_sm,
            Write_k, Write_v, Route_k, Route_v, Live_len, KS, VS, MAX_LEN);
    }
}

}  // extern "C"
