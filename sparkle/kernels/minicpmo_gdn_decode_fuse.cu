// SPDX-License-Identifier: Apache-2.0
//
// Qwen3.8-Flash-Next exact fused decode kernels (ATLAS_QWEN4EXP_DECODE_FUSE=1):
// the GDN mixer's small kernels as one launch, and the EP MoE shared-expert
// blend with the mHC post (`moe_blend_hc_post`, at the end). The mHC seam
// twin (`hc_post_stage_vec`) lives in hyper_connection.cu with its helpers.
// The same step over the rows of a batched decode and of an exact MTP verify
// (`qwen4exp_gdn_decode_fused_rows`, `qwen4exp_gdn_verify_fused_rows`) serves
// ATLAS_QWEN4EXP_BATCH_SMALL=1.
//
// ── qwen4exp_gdn_decode_fused ──
//
// One launch for the four small kernels a single-token GDN mixer runs between
// its QKVZ and out projections:
//
//   causal_conv1d_update_l2norm_f32    (common/causal_conv1d.cu)
//   dense_gemv_ba_gates                (common/ssm_preprocess.cu)
//   gated_delta_rule_decode_f32        (gated_delta_rule.cu, this dir)
//   gated_rms_norm_f32_input_sigmoid   (common/rms_norm.cu)
//
// BIT-EXACT BY CONSTRUCTION. Every output element is produced by the same
// IEEE operations in the same order as in the four kernels (this target
// builds with --fmad=false, so no contraction differs either):
//
//   * BA gates: rows are split over 64 lanes with the same `kv += 64` walk,
//     the same 32-lane shfl_down tree and the same two-warp sum, exactly as a
//     64-thread quarter of `dense_gemv_ba_gates`'s 256-thread block does.
//     Block `vh` computes its own two rows (beta, alpha) in its two 64-thread
//     halves.
//   * Conv: the shifted window is held in registers and contracted in the
//     same k order; SiLU and the per-head L2 norm (shfl_down tree, then the
//     four warp sums left to right, rsqrtf(total + eps)) are the 128-thread
//     slice of the conv kernel's 256-thread block that holds this head.
//   * Recurrence and gated norm: `gated_delta_rule_decode_f32` and
//     `gated_rms_norm_f32_input_sigmoid` verbatim, the FP32 output kept in
//     shared instead of a global round trip (the same float either way).
//
// THE ONE STRUCTURAL CHANGE is the conv state. The conv kernel updates every
// channel's window in place, one thread per channel. Here block `vh` needs
// the q/k channels of key head vh / 3, which the other two v-heads of that
// key head (head_repeat = 48 / 16 = 3) need too. Each block therefore
// computes the q/k conv from the OLD window, and the three blocks of a key
// head form a thread-block cluster: after a cluster barrier (every block has
// consumed the old window) the first block of the cluster stores the shifted
// q/k windows. V channels belong to one v-head and are stored by their
// block. The stored windows equal the conv kernel's.
//
// Grid: (num_v_heads, 1, 1) with clusters of QDF_REPEAT; block QDF_D.
// Host checks: k_dim == v_dim == 128, head_repeat == 3, d_conv == 4,
// ba_k % 8 == 0, 16-byte alignment of the vector-loaded buffers, batch 1.
//
// Prior art: the conv+recurrence+norm chain fusion follows this tree's own
// `gated_delta_rule_decode_f32_conv_norm` (per-key-head grid, not exact); the
// cluster barrier for the shared window is ours.

#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include "atlas_pdl.cuh"

#define QDF_D 128
#ifndef QDF_REPEAT
#define QDF_REPEAT 2
#endif
#define QDF_DCONV 4

// The conv kernel's SiLU and the conv window contraction, for one channel.
// `win` is the window AFTER the shift (old[1..3], new).
__device__ __forceinline__ float qdf_conv_silu(const float (&win)[QDF_DCONV],
                                               const __nv_bfloat16* __restrict__ w) {
    float acc = 0.0f;
    #pragma unroll
    for (unsigned int k = 0; k < QDF_DCONV; k++) acc += win[k] * (float)w[k];
    float sigmoid_acc = 1.0f / (1.0f + __expf(-acc));
    return acc * sigmoid_acc;
}

// Fused Q+K per-head L2 norm over 128 channels (1 barrier instead of 6,
// bit-identical IEEE reduction order to two calls of `qdf_l2`).
__device__ __forceinline__ void qdf_l2_qk(float q_silu, float k_silu, float* ws,
                                          float* smem_q, float* smem_k, float l2_eps) {
    const unsigned int tid = threadIdx.x;
    float sq_q = q_silu * q_silu;
    float sq_k = k_silu * k_silu;
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        sq_q += __shfl_down_sync(0xFFFFFFFF, sq_q, offset);
        sq_k += __shfl_down_sync(0xFFFFFFFF, sq_k, offset);
    }
    if ((tid & 31u) == 0) {
        ws[tid >> 5] = sq_q;
        ws[4u + (tid >> 5)] = sq_k;
    }
    __syncthreads();
    const float rq = rsqrtf((ws[0] + ws[1] + ws[2] + ws[3]) + l2_eps);
    const float rk = rsqrtf((ws[4] + ws[5] + ws[6] + ws[7]) + l2_eps);
    smem_q[tid] = q_silu * rq;
    smem_k[tid] = k_silu * rk;
}

__device__ __forceinline__ void qdf_load_window(const float* p, float (&old)[QDF_DCONV]) {
    const float4 v = *reinterpret_cast<const float4*>(p);
    old[0] = v.x; old[1] = v.y; old[2] = v.z; old[3] = v.w;
}

__device__ __forceinline__ void qdf_store_window(float* p, const float (&win)[QDF_DCONV]) {
    *reinterpret_cast<float4*>(p) = make_float4(win[0], win[1], win[2], win[3]);
}

// One token's conv on windows held in registers: shift in the token's
// channel inputs, contract and SiLU (`qdf_conv_silu`), L2-normalize q and k
// over the head into `smem_q` / `smem_k` (`qdf_l2`). Returns v (SiLU only).
// The windows are left holding what the conv kernel stores.
__device__ __forceinline__ float qdf_conv_step(float (&wq)[QDF_DCONV], float (&wk)[QDF_DCONV],
                                               float (&wv)[QDF_DCONV],
                                               const __nv_bfloat16* __restrict__ qkv,
                                               const unsigned int cq, const unsigned int ck,
                                               const unsigned int cv,
                                               const __nv_bfloat16* __restrict__ conv_w,
                                               float* smem_q, float* smem_k, const float l2_eps) {
    wq[0] = wq[1]; wq[1] = wq[2]; wq[2] = wq[3]; wq[3] = (float)qkv[cq];
    wk[0] = wk[1]; wk[1] = wk[2]; wk[2] = wk[3]; wk[3] = (float)qkv[ck];
    wv[0] = wv[1]; wv[1] = wv[2]; wv[2] = wv[3]; wv[3] = (float)qkv[cv];
    const float q_silu = qdf_conv_silu(wq, conv_w + (unsigned long long)cq * QDF_DCONV);
    const float k_silu = qdf_conv_silu(wk, conv_w + (unsigned long long)ck * QDF_DCONV);
    const float v_i = qdf_conv_silu(wv, conv_w + (unsigned long long)cv * QDF_DCONV);
    __shared__ float ws[8];
    qdf_l2_qk(q_silu, k_silu, ws, smem_q, smem_k, l2_eps);
    return v_i;
}

// `gated_delta_rule_decode_f32`'s step for this block's value head (thread
// = column of H, held in `H_reg`): the clamped gate, the hk and q dots, the
// state update. Returns the FP32 output `x` (before the gated norm).
__device__ __forceinline__ float qdf_recur(float (&H_reg)[QDF_D], const float* smem_k,
                                           const float* smem_q, const float gate,
                                           const float bt, const float v_i,
                                           const unsigned int head_dim) {
    float g = fminf(fmaxf(gate, 1e-6f), 1.0f - 1e-6f);

    float hk0 = 0.0f, hk1 = 0.0f, hk2 = 0.0f, hk3 = 0.0f;
    #pragma unroll
    for (int j = 0; j < QDF_D; j += 4) {
        hk0 += H_reg[j]     * smem_k[j];
        hk1 += H_reg[j + 1] * smem_k[j + 1];
        hk2 += H_reg[j + 2] * smem_k[j + 2];
        hk3 += H_reg[j + 3] * smem_k[j + 3];
    }
    float hk_dot = (hk0 + hk1) + (hk2 + hk3);

    float v_new = (v_i - g * hk_dot) * bt;

    float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f;
    #pragma unroll
    for (int j = 0; j < QDF_D; j += 4) {
        float h0 = g * H_reg[j]     + smem_k[j]     * v_new;
        float h1 = g * H_reg[j + 1] + smem_k[j + 1] * v_new;
        float h2 = g * H_reg[j + 2] + smem_k[j + 2] * v_new;
        float h3 = g * H_reg[j + 3] + smem_k[j + 3] * v_new;
        H_reg[j]     = h0;
        H_reg[j + 1] = h1;
        H_reg[j + 2] = h2;
        H_reg[j + 3] = h3;
        qd0 += h0 * smem_q[j];
        qd1 += h1 * smem_q[j + 1];
        qd2 += h2 * smem_q[j + 2];
        qd3 += h3 * smem_q[j + 3];
    }
    float q_dot = (qd0 + qd1) + (qd2 + qd3);

    // `rsqrtf` of the runtime head dim, as the recurrence kernel computes it:
    // a compile-time `rsqrtf(128.0f)` folds to the correctly rounded value,
    // one ulp off the hardware approximation the original issues, which
    // flips the BF16 rounding of a few outputs per thousand steps.
    float inv_sqrt_d = rsqrtf((float)head_dim);
    return q_dot * inv_sqrt_d;
}

// `gated_rms_norm_f32_input_sigmoid` over one head (block = 128): all 4 warps
// compute their own channel's `expf` in parallel (1 barrier, zero x_cache SMEM).
__device__ __forceinline__ void qdf_gated_norm(const float x,
                                               const __nv_bfloat16* __restrict__ z_head,
                                               const __nv_bfloat16* __restrict__ norm_w,
                                               __nv_bfloat16* __restrict__ out_head,
                                               const unsigned int head_dim, const float eps) {
    const unsigned int tid = threadIdx.x;
    float sum_sq = x * x;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFF, sum_sq, offset);
    }
    __shared__ float warp_sums[4];
    const unsigned int warp_id = tid >> 5;
    const unsigned int lane_id = tid & 31u;
    if (lane_id == 0) warp_sums[warp_id] = sum_sq;
    __syncthreads();
    const float total = (warp_sums[0] + warp_sums[2]) + (warp_sums[1] + warp_sums[3]);
    const float rms = rsqrtf(total / (float)head_dim + eps);
    const float w = __bfloat162float(norm_w[tid]);
    const float g = __bfloat162float(z_head[tid]);
    const float s = g / (1.0f + expf(-g));  // Qwen3.5 GDN uses w * silu(z)
    out_head[tid] = __float2bfloat16(x * rms * w * s);
}

// Warp-local 4 KiB transpose scratch for 128-bit streaming H load/store
// (zero __syncthreads(), zero bank conflicts, L2::evict_first + L2::256B).
union QdfTrSmem {
    float f32[4][8][32];
    unsigned short u16[4][16][32];
};

__device__ __forceinline__ unsigned long long qdf_pol_ef() {
    unsigned long long p = 0ull;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
#endif
    return p;
}

__device__ __forceinline__ unsigned short qdf_ld16_ef(const void* src, unsigned long long pol_ef) {
    unsigned short v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.L2::cache_hint.L2::256B.u16 %0, [%1], %2;"
                 : "=h"(v) : "l"(src), "l"(pol_ef));
#else
    (void)pol_ef;
    v = *reinterpret_cast<const unsigned short*>(src);
#endif
    return v;
}

__device__ __forceinline__ float qdf_ld32_ef(const void* src, unsigned long long pol_ef) {
    float v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.L2::cache_hint.L2::256B.f32 %0, [%1], %2;"
                 : "=f"(v) : "l"(src), "l"(pol_ef));
#else
    (void)pol_ef;
    v = *reinterpret_cast<const float*>(src);
#endif
    return v;
}

__device__ __forceinline__ uint4 qdf_ld128_ef(const void* src, unsigned long long pol_ef) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src), "l"(pol_ef));
#else
    (void)pol_ef;
    v = *reinterpret_cast<const uint4*>(src);
#endif
    return v;
}

__device__ __forceinline__ void qdf_st128_ef(void* dst, uint4 v, unsigned long long pol_ef) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol_ef) : "memory");
#else
    (void)pol_ef;
    *reinterpret_cast<uint4*>(dst) = v;
#endif
}

template <typename HType>
__device__ __forceinline__ void qdf_h_load_all(const HType* __restrict__ h_state,
                                               unsigned long long head,
                                               float (&H_reg)[QDF_D],
                                               QdfTrSmem& /*s_tr*/) {
    const unsigned int tid = threadIdx.x;
    const unsigned long long pol_ef = qdf_pol_ef();
    if constexpr (sizeof(HType) == 2u) {
        const __nv_bfloat16* base = reinterpret_cast<const __nv_bfloat16*>(h_state) + head;
        #pragma unroll
        for (unsigned int j = 0; j < QDF_D; ++j) {
            const unsigned short raw = qdf_ld16_ef(base + (size_t)j * QDF_D + tid, pol_ef);
            H_reg[j] = __bfloat162float(__ushort_as_bfloat16(raw));
        }
    } else {
        const float* base = reinterpret_cast<const float*>(h_state) + head;
        #pragma unroll
        for (unsigned int j = 0; j < QDF_D; ++j) {
            H_reg[j] = qdf_ld32_ef(base + (size_t)j * QDF_D + tid, pol_ef);
        }
    }
}

template <typename HType>
__device__ __forceinline__ void qdf_h_store_all(HType* __restrict__ h_state,
                                                unsigned long long head,
                                                const float (&H_reg)[QDF_D],
                                                QdfTrSmem& s_tr) {
    const unsigned int tid = threadIdx.x;
    const unsigned int w = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned long long pol_ef = qdf_pol_ef();
    if constexpr (sizeof(HType) == 2u) {
        __nv_bfloat16* base = reinterpret_cast<__nv_bfloat16*>(h_state) + head;
        const unsigned int lr = lane >> 2;
        const unsigned int lc = (lane & 3u) * 8u;
        #pragma unroll
        for (unsigned int j0 = 0; j0 < QDF_D; j0 += 16u) {
            #pragma unroll
            for (unsigned int r = 0; r < 16u; ++r) {
                s_tr.u16[w][r][lane] = __bfloat16_as_ushort(__float2bfloat16_rn(H_reg[j0 + r]));
            }
            __syncwarp();
            const uint4 v0 = *reinterpret_cast<const uint4*>(&s_tr.u16[w][lr][lc]);
            const uint4 v1 = *reinterpret_cast<const uint4*>(&s_tr.u16[w][lr + 8u][lc]);
            qdf_st128_ef(base + (size_t)(j0 + lr) * QDF_D + w * 32u + lc, v0, pol_ef);
            qdf_st128_ef(base + (size_t)(j0 + lr + 8u) * QDF_D + w * 32u + lc, v1, pol_ef);
            __syncwarp();
        }
    } else {
        float* base = reinterpret_cast<float*>(h_state) + head;
        const unsigned int lr = lane >> 3;
        const unsigned int lc = (lane & 7u) * 4u;
        #pragma unroll
        for (unsigned int j0 = 0; j0 < QDF_D; j0 += 8u) {
            #pragma unroll
            for (unsigned int r = 0; r < 8u; ++r) {
                s_tr.f32[w][r][lane] = H_reg[j0 + r];
            }
            __syncwarp();
            const uint4 v0 = *reinterpret_cast<const uint4*>(&s_tr.f32[w][lr][lc]);
            const uint4 v1 = *reinterpret_cast<const uint4*>(&s_tr.f32[w][lr + 4u][lc]);
            qdf_st128_ef(base + (size_t)(j0 + lr) * QDF_D + w * 32u + lc, v0, pol_ef);
            qdf_st128_ef(base + (size_t)(j0 + lr + 4u) * QDF_D + w * 32u + lc, v1, pol_ef);
            __syncwarp();
        }
    }
}

// One block (value head blockIdx.x) of the fused step for one token: the
// body of `qwen4exp_gdn_decode_fused` and, a token per blockIdx.y, of
// `qwen4exp_gdn_decode_fused_rows`. The caller is a (QDF_REPEAT, 1, 1)
// cluster of QDF_D-thread blocks.
template <typename HType>
__device__ __forceinline__ void qdf_gdn_block(
    HType* __restrict__ h_state,               // [nv, 128, 128] FP32 or BF16
    float* __restrict__ conv_state,            // [conv_dim, 4] FP32
    const __nv_bfloat16* __restrict__ qkv,     // [conv_dim]: Q nk*128 | K nk*128 | V nv*128
    const __nv_bfloat16* __restrict__ conv_w,  // [conv_dim, 4]
    const __nv_bfloat16* __restrict__ ba_in,   // [ba_k] (the mixer input row)
    const __nv_bfloat16* __restrict__ ba_w,    // [2 * nv, ba_k], groups of 2 * vpg rows
    const float* __restrict__ a_log,           // [nv]
    const float* __restrict__ dt_bias,         // [nv]
    float* __restrict__ gate_out,              // [nv]
    float* __restrict__ beta_out,              // [nv]
    const __nv_bfloat16* __restrict__ z_gate,  // [nv, 128]
    const __nv_bfloat16* __restrict__ norm_w,  // [128]
    __nv_bfloat16* __restrict__ out,           // [nv, 128]
    const unsigned int num_k_heads,
    const unsigned int num_v_heads,
    const unsigned int ba_k,
    const unsigned int head_dim,               // 128 (host checks); a RUNTIME value
                                               // on purpose, see below
    const float l2_eps,
    const float eps
) {
    namespace cg = cooperative_groups;

    const unsigned int vh = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int vpg = num_v_heads / num_k_heads;
    const unsigned int kh = vh / vpg;
    const unsigned int key_dim = num_k_heads * QDF_D;
    const unsigned long long head = (unsigned long long)vh * QDF_D * QDF_D;

    // The recurrence state is this block's alone and the bulk of its traffic:
    // stream it with 128-bit L2::evict_first loads before BA gates and conv.
    __shared__ __align__(16) QdfTrSmem s_tr;
    float H_reg[QDF_D];
    qdf_h_load_all<HType>(h_state, head, H_reg, s_tr);

    // ── BA gates: half 0 the beta row, half 1 the alpha row of v-head vh ──
    __shared__ float smem_ba[4];
    __shared__ float smem_gb[2];
    {
        const unsigned int which = tid >> 6;
        const unsigned int lane = tid & 63u;
        const unsigned int group = vh / vpg;
        const unsigned int within = vh % vpg;
        const unsigned int n = group * 2u * vpg + (which ? vpg : 0u) + within;
        float acc = 0.0f;
        const unsigned int K_VEC = ba_k / 8;
        const uint4* A_vec = (const uint4*)ba_in;
        const uint4* B_vec = (const uint4*)(ba_w + (unsigned long long)n * ba_k);
        for (unsigned int kv = lane; kv < K_VEC; kv += 64u) {
            uint4 a_data = A_vec[kv];
            uint4 b_data = B_vec[kv];
            const unsigned int a_raw[4] = {a_data.x, a_data.y, a_data.z, a_data.w};
            const unsigned int b_raw[4] = {b_data.x, b_data.y, b_data.z, b_data.w};
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                __nv_bfloat16 a_lo, a_hi, b_lo, b_hi;
                *(unsigned short*)&a_lo = (unsigned short)(a_raw[i] & 0xFFFF);
                *(unsigned short*)&a_hi = (unsigned short)(a_raw[i] >> 16);
                *(unsigned short*)&b_lo = (unsigned short)(b_raw[i] & 0xFFFF);
                *(unsigned short*)&b_hi = (unsigned short)(b_raw[i] >> 16);
                acc += __bfloat162float(a_lo) * __bfloat162float(b_lo);
                acc += __bfloat162float(a_hi) * __bfloat162float(b_hi);
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFF, acc, offset);
        }
        if ((tid & 31u) == 0) smem_ba[which * 2 + (lane / 32)] = acc;
        __syncthreads();
        if (lane == 0) {
            float result = smem_ba[which * 2] + smem_ba[which * 2 + 1];
            if (which == 0) {
                const float b = 1.0f / (1.0f + __expf(-result));
                beta_out[vh] = b;
                smem_gb[1] = b;
            } else {
                float a_log_val = a_log[vh];
                float dt_b = dt_bias[vh];
                float A_val = __expf(fminf(a_log_val, 20.0f));
                float dt = __logf(1.0f + __expf(fminf(result + dt_b, 20.0f)));
                const float gv = __expf(-A_val * dt);
                gate_out[vh] = gv;
                smem_gb[0] = gv;
            }
        }
    }

    // ── Conv: q/k of key head kh (from the old window), v of v-head vh ──
    const unsigned int cq = kh * QDF_D + tid;
    const unsigned int ck = key_dim + kh * QDF_D + tid;
    const unsigned int cv = 2u * key_dim + vh * QDF_D + tid;
    float wq[QDF_DCONV], wk[QDF_DCONV], wv[QDF_DCONV];
    qdf_load_window(conv_state + (unsigned long long)cq * QDF_DCONV, wq);
    qdf_load_window(conv_state + (unsigned long long)ck * QDF_DCONV, wk);
    qdf_load_window(conv_state + (unsigned long long)cv * QDF_DCONV, wv);
    __shared__ float smem_k[QDF_D];
    __shared__ float smem_q[QDF_D];
    const float v_i = qdf_conv_step(wq, wk, wv, qkv, cq, ck, cv, conv_w, smem_q, smem_k, l2_eps);

    // Every block of the key head has read the old q/k window (and used it):
    // only now may the cluster's first block overwrite it.
    cg::this_cluster().sync();
    if (cg::this_cluster().block_rank() == 0) {
        qdf_store_window(conv_state + (unsigned long long)cq * QDF_DCONV, wq);
        qdf_store_window(conv_state + (unsigned long long)ck * QDF_DCONV, wk);
    }
    qdf_store_window(conv_state + (unsigned long long)cv * QDF_DCONV, wv);

    // ── Recurrence: gated_delta_rule_decode_f32 ──
    const float x = qdf_recur(H_reg, smem_k, smem_q, smem_gb[0], smem_gb[1], v_i, head_dim);

    // ── gated_rms_norm_f32_input_sigmoid over this head (block = 128) ──
    qdf_gated_norm(x, z_gate + vh * QDF_D, norm_w, out + vh * QDF_D, head_dim, eps);

    qdf_h_store_all<HType>(h_state, head, H_reg, s_tr);
}

extern "C" __global__ void __cluster_dims__(QDF_REPEAT, 1, 1) __launch_bounds__(QDF_D, 1)
qwen4exp_gdn_decode_fused(
    float* __restrict__ h_state,               // [nv, 128, 128] FP32
    float* __restrict__ conv_state,            // [conv_dim, 4] FP32
    const __nv_bfloat16* __restrict__ qkv,     // [conv_dim]: Q nk*128 | K nk*128 | V nv*128
    const __nv_bfloat16* __restrict__ conv_w,  // [conv_dim, 4]
    const __nv_bfloat16* __restrict__ ba_in,   // [ba_k] (the mixer input row)
    const __nv_bfloat16* __restrict__ ba_w,    // [2 * nv, ba_k], groups of 2 * vpg rows
    const float* __restrict__ a_log,           // [nv]
    const float* __restrict__ dt_bias,         // [nv]
    float* __restrict__ gate_out,              // [nv]
    float* __restrict__ beta_out,              // [nv]
    const __nv_bfloat16* __restrict__ z_gate,  // [nv, 128]
    const __nv_bfloat16* __restrict__ norm_w,  // [128]
    __nv_bfloat16* __restrict__ out,           // [nv, 128]
    const unsigned int num_k_heads,
    const unsigned int num_v_heads,
    const unsigned int ba_k,
    const unsigned int head_dim,
    const float l2_eps,
    const float eps
) {
    atlas_pdl_enter();
    qdf_gdn_block<float>(h_state, conv_state, qkv, conv_w, ba_in, ba_w, a_log, dt_bias, gate_out,
                         beta_out, z_gate, norm_w, out, num_k_heads, num_v_heads, ba_k, head_dim,
                         l2_eps, eps);
}

// ── Wave D1 Zero-Spill 256-Thread Split-KD BF16 GDN (`H_reg[64]`, STACK:0!) ──
// Eliminates the 152-184 B local-memory register spills of the 128-thread `H_reg[128]`
// kernels, doubles FP32 throughput inside `qdf_recur`, uses 128-bit coalesced `H` loads
// AND stores, and fuses multi-row `ba_gates` directly into deferred verify (-30 launches!).
union Qdf256TrSmem {
    unsigned short u16[8][16][40];  // 10,240 B (stride 20 banks -> 0 bank conflicts on uint4 & u16!)
};

__device__ __forceinline__ void qdf256_h_load_bf16(const __nv_bfloat16* __restrict__ h_state,
                                                   unsigned long long head,
                                                   float (&H_reg)[64],
                                                   Qdf256TrSmem& s_tr) {
    const unsigned int tid = threadIdx.x;
    const unsigned int w = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int w_half = w >> 2;         // 0: rows 0..63, 1: rows 64..127
    const unsigned int w_col = (w & 3u) * 32u;  // 0, 32, 64, 96
    const unsigned int lr = lane >> 2;          // 0..7
    const unsigned int lc = (lane & 3u) * 8u;   // 0, 8, 16, 24
    const unsigned long long pol_ef = qdf_pol_ef();
    const __nv_bfloat16* base = h_state + head + (size_t)(w_half * 64u) * QDF_D + w_col;
    #pragma unroll
    for (unsigned int j0 = 0; j0 < 64u; j0 += 16u) {
        const uint4 v0 = qdf_ld128_ef(base + (size_t)(j0 + lr) * QDF_D + lc, pol_ef);
        const uint4 v1 = qdf_ld128_ef(base + (size_t)(j0 + lr + 8u) * QDF_D + lc, pol_ef);
        *reinterpret_cast<uint4*>(&s_tr.u16[w][lr][lc]) = v0;
        *reinterpret_cast<uint4*>(&s_tr.u16[w][lr + 8u][lc]) = v1;
        __syncwarp();
        #pragma unroll
        for (unsigned int r = 0; r < 16u; ++r) {
            H_reg[j0 + r] = __bfloat162float(__ushort_as_bfloat16(s_tr.u16[w][r][lane]));
        }
        __syncwarp();
    }
}

__device__ __forceinline__ void qdf256_h_store_bf16(__nv_bfloat16* __restrict__ h_state,
                                                    unsigned long long head,
                                                    const float (&H_reg)[64],
                                                    Qdf256TrSmem& s_tr) {
    const unsigned int tid = threadIdx.x;
    const unsigned int w = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int w_half = w >> 2;
    const unsigned int w_col = (w & 3u) * 32u;
    const unsigned int lr = lane >> 2;
    const unsigned int lc = (lane & 3u) * 8u;
    const unsigned long long pol_ef = qdf_pol_ef();
    __nv_bfloat16* base = h_state + head + (size_t)(w_half * 64u) * QDF_D + w_col;
    #pragma unroll
    for (unsigned int j0 = 0; j0 < 64u; j0 += 16u) {
        #pragma unroll
        for (unsigned int r = 0; r < 16u; ++r) {
            s_tr.u16[w][r][lane] = __bfloat16_as_ushort(__float2bfloat16_rn(H_reg[j0 + r]));
        }
        __syncwarp();
        const uint4 v0 = *reinterpret_cast<const uint4*>(&s_tr.u16[w][lr][lc]);
        const uint4 v1 = *reinterpret_cast<const uint4*>(&s_tr.u16[w][lr + 8u][lc]);
        qdf_st128_ef(base + (size_t)(j0 + lr) * QDF_D + lc, v0, pol_ef);
        qdf_st128_ef(base + (size_t)(j0 + lr + 8u) * QDF_D + lc, v1, pol_ef);
        __syncwarp();
    }
}

// All 256 threads MUST call this; `half == 0` runs conv+L2 and produces `v_i_out`.
__device__ __forceinline__ float qdf256_conv_step(
    float (&wq)[QDF_DCONV], float (&wk)[QDF_DCONV], float (&wv)[QDF_DCONV],
    const __nv_bfloat16* __restrict__ qkv, unsigned int cq, unsigned int ck, unsigned int cv,
    const __nv_bfloat16* __restrict__ conv_w, float* smem_q, float* smem_k, float* smem_ws,
    float l2_eps) {
    const unsigned int tid = threadIdx.x;
    const unsigned int half = tid >> 7;
    const unsigned int col = tid & 127u;
    float q_silu = 0.0f, k_silu = 0.0f, v_i = 0.0f;
    if (half == 0u) {
        wq[0] = wq[1]; wq[1] = wq[2]; wq[2] = wq[3]; wq[3] = (float)qkv[cq];
        wk[0] = wk[1]; wk[1] = wk[2]; wk[2] = wk[3]; wk[3] = (float)qkv[ck];
        wv[0] = wv[1]; wv[1] = wv[2]; wv[2] = wv[3]; wv[3] = (float)qkv[cv];
        q_silu = qdf_conv_silu(wq, conv_w + (unsigned long long)cq * QDF_DCONV);
        k_silu = qdf_conv_silu(wk, conv_w + (unsigned long long)ck * QDF_DCONV);
        v_i = qdf_conv_silu(wv, conv_w + (unsigned long long)cv * QDF_DCONV);
        float sq_q = q_silu * q_silu;
        float sq_k = k_silu * k_silu;
        #pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
            sq_q += __shfl_down_sync(0xFFFFFFFFu, sq_q, offset);
            sq_k += __shfl_down_sync(0xFFFFFFFFu, sq_k, offset);
        }
        if ((tid & 31u) == 0u) {
            smem_ws[tid >> 5] = sq_q;
            smem_ws[4u + (tid >> 5)] = sq_k;
        }
        asm volatile("bar.sync 1, 128;");
        const float rq = rsqrtf((smem_ws[0] + smem_ws[1] + smem_ws[2] + smem_ws[3]) + l2_eps);
        const float rk = rsqrtf((smem_ws[4] + smem_ws[5] + smem_ws[6] + smem_ws[7]) + l2_eps);
        smem_q[col] = q_silu * rq;
        smem_k[col] = k_silu * rk;
    }
    __syncthreads();
    return v_i;
}

template <bool DO_NORM>
__device__ __forceinline__ void qdf256_recur_step(
    float (&H_reg)[64], const float* smem_k, const float* smem_q,
    float* smem_hk, float* smem_qd, float* smem_ws,
    float gate, float bt, float v_i, unsigned int head_dim,
    const __nv_bfloat16* __restrict__ z_head, const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_head, float eps) {
    const unsigned int tid = threadIdx.x;
    const unsigned int half = tid >> 7;
    const unsigned int col = tid & 127u;
    const unsigned int k_base = half * 64u;
    const float g = fminf(fmaxf(gate, 1e-6f), 1.0f - 1e-6f);

    float hk0 = 0.0f, hk1 = 0.0f, hk2 = 0.0f, hk3 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 64; j += 4) {
        hk0 = fmaf(H_reg[j],     smem_k[k_base + j],     hk0);
        hk1 = fmaf(H_reg[j + 1], smem_k[k_base + j + 1], hk1);
        hk2 = fmaf(H_reg[j + 2], smem_k[k_base + j + 2], hk2);
        hk3 = fmaf(H_reg[j + 3], smem_k[k_base + j + 3], hk3);
    }
    const float hk_part = (hk0 + hk1) + (hk2 + hk3);
    if (half == 1u) smem_hk[col] = hk_part;
    __syncthreads();
    if (half == 0u) {
        const float hk_dot = hk_part + smem_hk[col];
        smem_hk[col] = (v_i - g * hk_dot) * bt;
    }
    __syncthreads();

    const float v_new = smem_hk[col];
    float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 64; j += 4) {
        const float h0 = fmaf(smem_k[k_base + j],     v_new, g * H_reg[j]);
        const float h1 = fmaf(smem_k[k_base + j + 1], v_new, g * H_reg[j + 1]);
        const float h2 = fmaf(smem_k[k_base + j + 2], v_new, g * H_reg[j + 2]);
        const float h3 = fmaf(smem_k[k_base + j + 3], v_new, g * H_reg[j + 3]);
        H_reg[j]     = h0;
        H_reg[j + 1] = h1;
        H_reg[j + 2] = h2;
        H_reg[j + 3] = h3;
        if constexpr (DO_NORM) {
            qd0 = fmaf(h0, smem_q[k_base + j],     qd0);
            qd1 = fmaf(h1, smem_q[k_base + j + 1], qd1);
            qd2 = fmaf(h2, smem_q[k_base + j + 2], qd2);
            qd3 = fmaf(h3, smem_q[k_base + j + 3], qd3);
        }
    }
    if constexpr (DO_NORM) {
        const float qd_part = (qd0 + qd1) + (qd2 + qd3);
        if (half == 1u) smem_qd[col] = qd_part;
        __syncthreads();
        float x = 0.0f;
        if (half == 0u) {
            x = (qd_part + smem_qd[col]) * rsqrtf((float)head_dim);
            float sum_sq = x * x;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
            }
            if ((tid & 31u) == 0u) smem_ws[tid >> 5] = sum_sq;
            asm volatile("bar.sync 1, 128;");
            const float total = (smem_ws[0] + smem_ws[2]) + (smem_ws[1] + smem_ws[3]);
            const float rms = rsqrtf(total / (float)head_dim + eps);
            const float w = __bfloat162float(norm_w[col]);
            const float gv = __bfloat162float(z_head[col]);
            const float s = gv / (1.0f + __expf(-gv));
            out_head[col] = __float2bfloat16_rn(x * rms * w * s);
            asm volatile("bar.sync 1, 128;");  // Guard smem_ws[0..3] before next token's conv!
        }
    }
}

__device__ __forceinline__ void qdf256_gdn_block_bf16(
    __nv_bfloat16* __restrict__ h_state, float* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ ba_in, const __nv_bfloat16* __restrict__ ba_w,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    float* __restrict__ gate_out, float* __restrict__ beta_out,
    const __nv_bfloat16* __restrict__ z_gate, const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out, unsigned int num_k_heads, unsigned int num_v_heads,
    unsigned int ba_k, unsigned int head_dim, float l2_eps, float eps) {
    namespace cg = cooperative_groups;
    const unsigned int vh = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int half = tid >> 7;
    const unsigned int col = tid & 127u;
    const unsigned int vpg = num_v_heads / num_k_heads;
    const unsigned int kh = vh / vpg;
    const unsigned int key_dim = num_k_heads * QDF_D;
    const unsigned long long head = (unsigned long long)vh * QDF_D * QDF_D;

    __shared__ __align__(16) Qdf256TrSmem s_tr;
    __shared__ float smem_ba[8];
    __shared__ float smem_gb[2];
    __shared__ float smem_k[QDF_D];
    __shared__ float smem_q[QDF_D];
    __shared__ float smem_hk[QDF_D];
    __shared__ float smem_qd[QDF_D];
    __shared__ float smem_ws[8];

    float H_reg[64];
    qdf256_h_load_bf16(h_state, head, H_reg, s_tr);

    // BA gates: 256 threads -> 128 threads/proj -> 2 uint4 loads/thread for H=2048!
    {
        const unsigned int which = half;
        const unsigned int lane128 = col;
        const unsigned int group = vh / vpg;
        const unsigned int within = vh % vpg;
        const unsigned int n = group * 2u * vpg + (which ? vpg : 0u) + within;
        float acc = 0.0f;
        const unsigned int K_VEC = ba_k >> 3;
        const uint4* A_vec = reinterpret_cast<const uint4*>(ba_in);
        const uint4* B_vec = reinterpret_cast<const uint4*>(ba_w + (unsigned long long)n * ba_k);
        for (unsigned int kv = lane128; kv < K_VEC; kv += 128u) {
            const uint4 a_data = __ldg(&A_vec[kv]);
            const uint4 b_data = __ldg(&B_vec[kv]);
            const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a_data);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b_data);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 af = __bfloat1622float2(ap[i]);
                const float2 bf = __bfloat1622float2(bp[i]);
                acc = fmaf(af.x, bf.x, fmaf(af.y, bf.y, acc));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if ((tid & 31u) == 0u) smem_ba[tid >> 5] = acc;
        __syncthreads();
        if (lane128 == 0u) {
            const unsigned int base_w = which * 4u;
            const float res = (smem_ba[base_w] + smem_ba[base_w + 1u]) +
                              (smem_ba[base_w + 2u] + smem_ba[base_w + 3u]);
            if (which == 0u) {
                const float b = 1.0f / (1.0f + __expf(-res));
                beta_out[vh] = b;
                smem_gb[1] = b;
            } else {
                const float a_val = __expf(fminf(a_log[vh], 20.0f));
                const float dt = __logf(1.0f + __expf(fminf(res + dt_bias[vh], 20.0f)));
                const float gv = __expf(-a_val * dt);
                gate_out[vh] = gv;
                smem_gb[0] = gv;
            }
        }
    }

    const unsigned int cq = kh * QDF_D + col;
    const unsigned int ck = key_dim + kh * QDF_D + col;
    const unsigned int cv = 2u * key_dim + vh * QDF_D + col;
    float wq[QDF_DCONV], wk[QDF_DCONV], wv[QDF_DCONV];
    if (half == 0u) {
        qdf_load_window(conv_state + (unsigned long long)cq * QDF_DCONV, wq);
        qdf_load_window(conv_state + (unsigned long long)ck * QDF_DCONV, wk);
        qdf_load_window(conv_state + (unsigned long long)cv * QDF_DCONV, wv);
    }
    const float v_i = qdf256_conv_step(wq, wk, wv, qkv, cq, ck, cv, conv_w, smem_q, smem_k,
                                       smem_ws, l2_eps);

    cg::this_cluster().sync();
    if (half == 0u) {
        if (cg::this_cluster().block_rank() == 0) {
            qdf_store_window(conv_state + (unsigned long long)cq * QDF_DCONV, wq);
            qdf_store_window(conv_state + (unsigned long long)ck * QDF_DCONV, wk);
        }
        qdf_store_window(conv_state + (unsigned long long)cv * QDF_DCONV, wv);
    }

    qdf256_recur_step<true>(H_reg, smem_k, smem_q, smem_hk, smem_qd, smem_ws,
                            smem_gb[0], smem_gb[1], v_i, head_dim,
                            z_gate + vh * QDF_D, norm_w, out + vh * QDF_D, eps);
    qdf256_h_store_bf16(h_state, head, H_reg, s_tr);
}

extern "C" __global__ void __cluster_dims__(QDF_REPEAT, 1, 1) __launch_bounds__(256, 2)
qwen4exp_gdn_decode_fused_bf16(
    __nv_bfloat16* __restrict__ h_state,       // [nv, 128, 128] BF16 storage (FP32 in registers!)
    float* __restrict__ conv_state,            // [conv_dim, 4] FP32
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ ba_in,
    const __nv_bfloat16* __restrict__ ba_w,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ gate_out,
    float* __restrict__ beta_out,
    const __nv_bfloat16* __restrict__ z_gate,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    const unsigned int num_k_heads,
    const unsigned int num_v_heads,
    const unsigned int ba_k,
    const unsigned int head_dim,
    const float l2_eps,
    const float eps
) {
    atlas_pdl_enter();
    qdf256_gdn_block_bf16(h_state, conv_state, qkv, conv_w, ba_in, ba_w, a_log, dt_bias,
                          gate_out, beta_out, z_gate, norm_w, out, num_k_heads, num_v_heads,
                          ba_k, head_dim, l2_eps, eps);
}

// ── qwen4exp_gdn_decode_fused_rows (ATLAS_QWEN4EXP_BATCH_SMALL) ──
//
// The fused step for up to QDF_ROWS_MAX independent sequences in one launch,
// one token each (a batched decode step): block (vh, r) is block vh of
// `qwen4exp_gdn_decode_fused` on sequence r, against that sequence's own
// recurrence and conv state (`states`, by value: graph-stable, no table to
// upload). Every byte is what a launch per sequence writes, which is what the
// four-kernel chain writes per sequence (see the head of this file).
//
// Rows: qkvz `qkvz_stride` BF16 apart (Q|K|V then the Z gate at conv_dim),
// ba_in `ba_k` apart, gates `2 * nv` FP32 apart (gate | beta), out
// `nv * 128` apart. A cluster is three heads of one sequence, so the conv
// window handoff is the single-sequence one.
//
// Grid: (num_v_heads, rows, 1) with clusters of QDF_REPEAT; block QDF_D.
#define QDF_ROWS_MAX 16

struct QdfRowStates {
    float* h[QDF_ROWS_MAX];     // [nv, 128, 128] FP32 per sequence
    float* conv[QDF_ROWS_MAX];  // [conv_dim, 4] FP32 per sequence
};

struct QdfRowStatesBf16 {
    __nv_bfloat16* h[QDF_ROWS_MAX];  // [nv, 128, 128] BF16 per sequence
    float* conv[QDF_ROWS_MAX];       // [conv_dim, 4] FP32 per sequence
};

extern "C" __global__ void __cluster_dims__(QDF_REPEAT, 1, 1) __launch_bounds__(QDF_D, 1)
qwen4exp_gdn_decode_fused_rows(
    const __grid_constant__ QdfRowStates states,
    const __nv_bfloat16* __restrict__ qkvz,    // [rows, qkvz_stride]
    const __nv_bfloat16* __restrict__ conv_w,  // [conv_dim, 4]
    const __nv_bfloat16* __restrict__ ba_in,   // [rows, ba_k]
    const __nv_bfloat16* __restrict__ ba_w,    // [2 * nv, ba_k]
    const float* __restrict__ a_log,           // [nv]
    const float* __restrict__ dt_bias,         // [nv]
    float* __restrict__ gates,                 // [rows, 2 * nv]: gate | beta
    const __nv_bfloat16* __restrict__ norm_w,  // [128]
    __nv_bfloat16* __restrict__ out,           // [rows, nv * 128]
    const unsigned int num_k_heads,
    const unsigned int num_v_heads,
    const unsigned int ba_k,
    const unsigned int head_dim,
    const unsigned int qkvz_stride,
    const float l2_eps,
    const float eps
) {
    atlas_pdl_enter();
    const unsigned int r = blockIdx.y;
    const unsigned long long conv_dim = (2ull * num_k_heads + num_v_heads) * QDF_D;
    const __nv_bfloat16* qkv = qkvz + (unsigned long long)r * qkvz_stride;
    float* g = gates + 2ull * r * num_v_heads;
    qdf_gdn_block<float>(states.h[r], states.conv[r], qkv, conv_w,
                         ba_in + (unsigned long long)r * ba_k, ba_w, a_log, dt_bias, g,
                         g + num_v_heads, qkv + conv_dim, norm_w,
                         out + (unsigned long long)r * num_v_heads * QDF_D, num_k_heads,
                         num_v_heads, ba_k, head_dim, l2_eps, eps);
}

extern "C" __global__ void __cluster_dims__(QDF_REPEAT, 1, 1) __launch_bounds__(256, 2)
qwen4exp_gdn_decode_fused_rows_bf16(
    const __grid_constant__ QdfRowStatesBf16 states,
    const __nv_bfloat16* __restrict__ qkvz,    // [rows, qkvz_stride]
    const __nv_bfloat16* __restrict__ conv_w,  // [conv_dim, 4]
    const __nv_bfloat16* __restrict__ ba_in,   // [rows, ba_k]
    const __nv_bfloat16* __restrict__ ba_w,    // [2 * nv, ba_k]
    const float* __restrict__ a_log,           // [nv]
    const float* __restrict__ dt_bias,         // [nv]
    float* __restrict__ gates,                 // [rows, 2 * nv]: gate | beta
    const __nv_bfloat16* __restrict__ norm_w,  // [128]
    __nv_bfloat16* __restrict__ out,           // [rows, nv * 128]
    const unsigned int num_k_heads,
    const unsigned int num_v_heads,
    const unsigned int ba_k,
    const unsigned int head_dim,
    const unsigned int qkvz_stride,
    const float l2_eps,
    const float eps
) {
    atlas_pdl_enter();
    const unsigned int r = blockIdx.y;
    const unsigned long long conv_dim = (2ull * num_k_heads + num_v_heads) * QDF_D;
    const __nv_bfloat16* qkv = qkvz + (unsigned long long)r * qkvz_stride;
    float* g = gates + 2ull * r * num_v_heads;
    qdf256_gdn_block_bf16(states.h[r], states.conv[r], qkv, conv_w,
                          ba_in + (unsigned long long)r * ba_k, ba_w, a_log, dt_bias, g,
                          g + num_v_heads, qkv + conv_dim, norm_w,
                          out + (unsigned long long)r * num_v_heads * QDF_D, num_k_heads,
                          num_v_heads, ba_k, head_dim, l2_eps, eps);
}

// ── qwen4exp_gdn_verify_fused_rows (ATLAS_QWEN4EXP_BATCH_SMALL) ──
//
// The exact MTP verify's GDN chain for up to QDF_ROWS_MAX sequences, each
// with its own `k` <= QDF_VERIFY_KMAX consecutive tokens (rows row0..row0+k-1
// of the step), in one launch. Per token the exact arm
// (trait_decode_batched_conv_gdn_exact.rs) runs causal_conv1d_update_l2norm_f32,
// a copy of the conv state to its rollback slot, gated_delta_rule_decode_f32,
// gated_rms_norm_f32_input_sigmoid and a copy of the recurrence state to its
// slot (the copies for tokens 0..k-2). Block (vh, s) does all of that for
// value head vh of sequence s with H and the conv windows in registers across
// the tokens: each token is the same IEEE operations in the same order (H
// stored and reloaded in FP32 is the same float), the rollback slots get the
// bytes the copies give, and the final state is the k-th token's. Gates and
// betas come from the step's gate rows, as the exact arm reads them.
//
// The q/k windows of a key head are evolved redundantly by its three blocks
// (the same values); the cluster's first block stores them, once every block
// has loaded the old ones.
//
// Grid: (num_v_heads, sequences, 1) with clusters of QDF_REPEAT; block QDF_D.
// 8 = the exact lane's deepest verify window (7 drafts, verify_rows.rs). The
// token loop runs to the sequence's own k, so a k <= 4 sequence executes the
// same instructions it did under KMAX 4; only the by-value table grows
// (8 x 136 B).
#define QDF_VERIFY_KMAX 16

struct QdfVerifySeq {
    float* h;                                // [nv, 128, 128] FP32
    float* conv;                             // [conv_dim, 4] FP32
    float* h_snap[QDF_VERIFY_KMAX - 1];      // after token t, t < k - 1
    float* conv_snap[QDF_VERIFY_KMAX - 1];
    unsigned int row0;                       // first row of the step
    unsigned int k;                          // tokens, 1..QDF_VERIFY_KMAX
};

struct QdfVerifyRows {
    QdfVerifySeq seq[QDF_ROWS_MAX];
};

extern "C" __global__ void __cluster_dims__(QDF_REPEAT, 1, 1) __launch_bounds__(QDF_D, 1)
qwen4exp_gdn_verify_fused_rows(
    const __grid_constant__ QdfVerifyRows rows,
    const __nv_bfloat16* __restrict__ qkvz,    // [rows, qkvz_stride]: Q|K|V|Z
    const __nv_bfloat16* __restrict__ conv_w,  // [conv_dim, 4]
    const float* __restrict__ gates,           // [rows, 2 * nv]: gate | beta
    const __nv_bfloat16* __restrict__ norm_w,  // [128]
    __nv_bfloat16* __restrict__ out,           // [rows, nv * 128]
    const unsigned int num_k_heads,
    const unsigned int num_v_heads,
    const unsigned int head_dim,
    const unsigned int qkvz_stride,
    const float l2_eps,
    const float eps
) {
    namespace cg = cooperative_groups;
    const QdfVerifySeq& sq = rows.seq[blockIdx.y];
    const unsigned int vh = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int kh = vh / (num_v_heads / num_k_heads);
    const unsigned int key_dim = num_k_heads * QDF_D;
    const unsigned long long conv_dim = 2ull * key_dim + num_v_heads * QDF_D;
    const unsigned long long head = (unsigned long long)vh * QDF_D * QDF_D;
    const bool lead = cg::this_cluster().block_rank() == 0;

    __shared__ __align__(16) QdfTrSmem s_tr;
    float H_reg[QDF_D];
    qdf_h_load_all<float>(sq.h, head, H_reg, s_tr);
    const unsigned int cq = kh * QDF_D + tid;
    const unsigned int ck = key_dim + kh * QDF_D + tid;
    const unsigned int cv = 2u * key_dim + vh * QDF_D + tid;
    float wq[QDF_DCONV], wk[QDF_DCONV], wv[QDF_DCONV];
    qdf_load_window(sq.conv + (unsigned long long)cq * QDF_DCONV, wq);
    qdf_load_window(sq.conv + (unsigned long long)ck * QDF_DCONV, wk);
    qdf_load_window(sq.conv + (unsigned long long)cv * QDF_DCONV, wv);

    __shared__ float smem_k[QDF_D];
    __shared__ float smem_q[QDF_D];
    for (unsigned int t = 0; t < sq.k; t++) {
        const unsigned long long row = sq.row0 + t;
        const __nv_bfloat16* qkv = qkvz + row * qkvz_stride;
        const float v_i = qdf_conv_step(wq, wk, wv, qkv, cq, ck, cv, conv_w, smem_q, smem_k, l2_eps);
        __syncthreads();  // every smem_k / smem_q entry before the dots read them
        const bool snap = t + 1 < sq.k;
        if (snap) {
            if (lead) {
                qdf_store_window(sq.conv_snap[t] + (unsigned long long)cq * QDF_DCONV, wq);
                qdf_store_window(sq.conv_snap[t] + (unsigned long long)ck * QDF_DCONV, wk);
            }
            qdf_store_window(sq.conv_snap[t] + (unsigned long long)cv * QDF_DCONV, wv);
        }
        const float* g = gates + row * 2u * num_v_heads;
        const float x = qdf_recur(H_reg, smem_k, smem_q, g[vh], g[num_v_heads + vh], v_i, head_dim);
        if (snap) {
            qdf_h_store_all<float>(sq.h_snap[t], head, H_reg, s_tr);
        }
        qdf_gated_norm(x, qkv + conv_dim + vh * QDF_D, norm_w,
                       out + row * num_v_heads * QDF_D + vh * QDF_D, head_dim, eps);
    }

    // Every block of the key head has loaded the old q/k windows.
    cg::this_cluster().sync();
    if (lead) {
        qdf_store_window(sq.conv + (unsigned long long)cq * QDF_DCONV, wq);
        qdf_store_window(sq.conv + (unsigned long long)ck * QDF_DCONV, wk);
    }
    qdf_store_window(sq.conv + (unsigned long long)cv * QDF_DCONV, wv);
    qdf_h_store_all<float>(sq.h, head, H_reg, s_tr);
}

// ── qwen4exp_gdn_verify_defer_rows + qwen4exp_gdn_commit_layers ──
// (ATLAS_QWEN4EXP_EXACT_DEFER)
//
// The exact verify above writes, per sequence and layer, the recurrence state
// after every token but the last (k - 1 rollback slots of nv x 128 x 128 FP32)
// plus the final state, so the commit of an `n`-token accepted prefix is a
// copy of slot n - 1. At C8 x K=4 that is 3 + 1 state writes per sequence and
// layer inside the verify and a 56.6 MB copy per partially accepted sequence
// after it -- most of the verify step's DRAM traffic.
//
// Deferred, the verify writes no state: `qwen4exp_gdn_verify_defer_rows` is
// the kernel above with the slot and final stores removed and the token's
// conv inputs (the raw BF16 Q|K|V channels) and its gate and beta staged per
// sequence instead (a few KiB). The state stays at H0 and the windows before
// the step. After the verdict `qwen4exp_gdn_commit_layers` replays the
// accepted `n` tokens from there -- one launch per sequence over all its GDN
// layers -- with the same functions the verify ran (`qdf_conv_step`,
// `qdf_recur`) on the same inputs, so the state it stores is, byte for byte,
// slot n - 1 (or the final state when n == k) of the storing kernel. Only the
// gated norm, whose output the verify already produced, is skipped; it does
// not feed the state. Both kernels are checked against the storing one by
// scripts/dev/qwen4exp_batch_small_bench.cu (defer-check).
//
// Commit fused into the next verify (ATLAS_QWEN4EXP_GDN_COMMIT_FUSE): with
// `fuse_n` set and the word it points at n > 0, the previous step's commit of
// n accepted tokens is still pending -- `h` and `conv` hold the state before
// that step and the staging holds its inputs. The verify first runs
// `qwen4exp_gdn_commit_layers`' token loop on them (the same calls, the same
// barriers, from the same loaded state), stores the committed recurrence and
// windows exactly as that kernel does, then verifies its own rows from the
// state still in registers -- the floats the unfused verify reloads from the
// stored state. One state read and one write a step instead of the commit's
// read and write plus the verify's read. The cluster barrier after the replay
// also orders every block's reads of the old staging before the lead block
// overwrites the q/k staging with this step's rows. A NULL `fuse_n` (switch
// off) or n == 0 skips all of it: the kernel above, unchanged.
struct QdfDeferSeq {
    void* h;                       // [nv, 128, 128] FP32 or BF16: H0 (written only by a fused commit)
    float* conv;                   // [conv_dim, 4] FP32: the step's input windows (idem)
    __nv_bfloat16* stage_qkv;      // [k, conv_dim] BF16: token t's raw Q | K | V channels
    float* stage_gb;               // [k, 2 * nv] FP32: token t's gate | beta
    unsigned int row0;             // first row of the step
    unsigned int k;                // tokens, 1..QDF_VERIFY_KMAX
    const unsigned int* fuse_n;    // the pending commit's accepted tokens, or NULL
};

struct QdfDeferRows {
    QdfDeferSeq seq[QDF_ROWS_MAX];
};

template <typename HType>
__device__ __forceinline__ void qdf_verify_defer_rows_impl(
    const QdfDeferRows& rows,
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ gates,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    const unsigned int num_k_heads,
    const unsigned int num_v_heads,
    const unsigned int head_dim,
    const unsigned int qkvz_stride,
    const float l2_eps,
    const float eps
) {
    namespace cg = cooperative_groups;
    const QdfDeferSeq& sq = rows.seq[blockIdx.y];
    const unsigned int vh = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int kh = vh / (num_v_heads / num_k_heads);
    const unsigned int key_dim = num_k_heads * QDF_D;
    const unsigned long long conv_dim = 2ull * key_dim + num_v_heads * QDF_D;
    const unsigned long long head = (unsigned long long)vh * QDF_D * QDF_D;
    const bool lead = cg::this_cluster().block_rank() == 0;
    HType* h_ptr = static_cast<HType*>(sq.h);

    __shared__ __align__(16) QdfTrSmem s_tr;
    float H_reg[QDF_D];
    qdf_h_load_all<HType>(h_ptr, head, H_reg, s_tr);
    const unsigned int cq = kh * QDF_D + tid;
    const unsigned int ck = key_dim + kh * QDF_D + tid;
    const unsigned int cv = 2u * key_dim + vh * QDF_D + tid;
    float wq[QDF_DCONV], wk[QDF_DCONV], wv[QDF_DCONV];
    qdf_load_window(sq.conv + (unsigned long long)cq * QDF_DCONV, wq);
    qdf_load_window(sq.conv + (unsigned long long)ck * QDF_DCONV, wk);
    qdf_load_window(sq.conv + (unsigned long long)cv * QDF_DCONV, wv);

    __shared__ float smem_k[QDF_D];
    __shared__ float smem_q[QDF_D];
    const unsigned int n_prev = sq.fuse_n ? *sq.fuse_n : 0u;
    if (n_prev > QDF_VERIFY_KMAX) __trap();
    if (n_prev) {
        for (unsigned int t = 0; t < n_prev; t++) {
            const __nv_bfloat16* sqkv = sq.stage_qkv + (unsigned long long)t * conv_dim;
            const float* sg = sq.stage_gb + (unsigned long long)t * 2u * num_v_heads;
            const float v_i = qdf_conv_step(wq, wk, wv, sqkv, cq, ck, cv, conv_w, smem_q, smem_k, l2_eps);
            __syncthreads();
            (void)qdf_recur(H_reg, smem_k, smem_q, sg[vh], sg[num_v_heads + vh], v_i, head_dim);
            __syncthreads();
        }
        cg::this_cluster().sync();
        if (lead) {
            qdf_store_window(sq.conv + (unsigned long long)cq * QDF_DCONV, wq);
            qdf_store_window(sq.conv + (unsigned long long)ck * QDF_DCONV, wk);
        }
        qdf_store_window(sq.conv + (unsigned long long)cv * QDF_DCONV, wv);
        qdf_h_store_all<HType>(h_ptr, head, H_reg, s_tr);
    }
    for (unsigned int t = 0; t < sq.k; t++) {
        const unsigned long long row = sq.row0 + t;
        const __nv_bfloat16* qkv = qkvz + row * qkvz_stride;
        const float* g = gates + row * 2u * num_v_heads;
        __nv_bfloat16* st = sq.stage_qkv + (unsigned long long)t * conv_dim;
        if (lead) {
            st[cq] = qkv[cq];
            st[ck] = qkv[ck];
        }
        st[cv] = qkv[cv];
        if (tid == 0) {
            float* gb = sq.stage_gb + (unsigned long long)t * 2u * num_v_heads;
            gb[vh] = g[vh];
            gb[num_v_heads + vh] = g[num_v_heads + vh];
        }
        const float v_i = qdf_conv_step(wq, wk, wv, qkv, cq, ck, cv, conv_w, smem_q, smem_k, l2_eps);
        __syncthreads();
        const float x = qdf_recur(H_reg, smem_k, smem_q, g[vh], g[num_v_heads + vh], v_i, head_dim);
        qdf_gated_norm(x, qkv + conv_dim + vh * QDF_D, norm_w,
                       out + row * num_v_heads * QDF_D + vh * QDF_D, head_dim, eps);
    }
}

extern "C" __global__ void __cluster_dims__(QDF_REPEAT, 1, 1) __launch_bounds__(QDF_D, 1)
qwen4exp_gdn_verify_defer_rows(
    const __grid_constant__ QdfDeferRows rows,
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ gates,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    const unsigned int num_k_heads,
    const unsigned int num_v_heads,
    const unsigned int head_dim,
    const unsigned int qkvz_stride,
    const float l2_eps,
    const float eps
) {
    atlas_pdl_enter();
    qdf_verify_defer_rows_impl<float>(rows, qkvz, conv_w, gates, norm_w, out, num_k_heads,
                                      num_v_heads, head_dim, qkvz_stride, l2_eps, eps);
}

extern "C" __global__ void __cluster_dims__(QDF_REPEAT, 1, 1) __launch_bounds__(256, 2)
qwen4exp_gdn_verify_defer_rows_bf16(
    const __grid_constant__ QdfDeferRows rows,
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ ba_in,
    const __nv_bfloat16* __restrict__ ba_w,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    const unsigned int num_k_heads,
    const unsigned int num_v_heads,
    const unsigned int ba_k,
    const unsigned int head_dim,
    const unsigned int qkvz_stride,
    const float l2_eps,
    const float eps
) {
    atlas_pdl_enter();
    namespace cg = cooperative_groups;
    const QdfDeferSeq& sq = rows.seq[blockIdx.y];
    const unsigned int vh = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int half = tid >> 7;
    const unsigned int col = tid & 127u;
    const unsigned int vpg = num_v_heads / num_k_heads;
    const unsigned int kh = vh / vpg;
    const unsigned int key_dim = num_k_heads * QDF_D;
    const unsigned long long conv_dim = 2ull * key_dim + num_v_heads * QDF_D;
    const unsigned long long head = (unsigned long long)vh * QDF_D * QDF_D;
    const bool lead = cg::this_cluster().block_rank() == 0;
    __nv_bfloat16* h_ptr = static_cast<__nv_bfloat16*>(sq.h);

    __shared__ __align__(16) Qdf256TrSmem s_tr;
    __shared__ float s_ba_red[8][QDF_VERIFY_KMAX];
    __shared__ float s_gate[QDF_VERIFY_KMAX];
    __shared__ float s_beta[QDF_VERIFY_KMAX];
    __shared__ float smem_k[QDF_D];
    __shared__ float smem_q[QDF_D];
    __shared__ float smem_hk[QDF_D];
    __shared__ float smem_qd[QDF_D];
    __shared__ float smem_ws[8];

    // Fused multi-row BA gates (`sq.k <= 16`) BEFORE H_reg load using 8-row unrolled passes
    // -> eliminates STACK:8 local spill cleanly (100% register-resident acc[8])!
    {
        const unsigned int which = half;
        const unsigned int lane128 = col;
        const unsigned int group = vh / vpg;
        const unsigned int within = vh % vpg;
        const unsigned int w_row = group * 2u * vpg + (which ? vpg : 0u) + within;
        const unsigned int k_vec = ba_k >> 3;
        const uint4* w_vec = reinterpret_cast<const uint4*>(ba_w + (unsigned long long)w_row * ba_k);
        const uint4* a_vec = reinterpret_cast<const uint4*>(ba_in + (unsigned long long)sq.row0 * ba_k);
        for (unsigned int r0 = 0u; r0 < sq.k; r0 += 8u) {
            const unsigned int rem = sq.k - r0;
            const unsigned int nr = (rem < 8u) ? rem : 8u;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (unsigned int kv = lane128; kv < k_vec; kv += 128u) {
                const uint4 wraw = __ldg(&w_vec[kv]);
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                float2 wf[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);
                #pragma unroll
                for (unsigned int i = 0u; i < 8u; ++i) {
                    if (i < nr) {
                        const uint4 araw = __ldg(&a_vec[(unsigned long long)(r0 + i) * k_vec + kv]);
                        const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&araw);
                        float s = acc[i];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 af = __bfloat1622float2(ap[j]);
                            s = fmaf(af.x, wf[j].x, fmaf(af.y, wf[j].y, s));
                        }
                        acc[i] = s;
                    }
                }
            }
            #pragma unroll
            for (unsigned int i = 0u; i < 8u; ++i) {
                if (i < nr) {
                    float s = acc[i];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
                    if ((tid & 31u) == 0u) s_ba_red[tid >> 5][r0 + i] = s;
                }
            }
        }
        __syncthreads();
        if (tid < 2u * sq.k) {
            const unsigned int r = (tid < sq.k) ? tid : (tid - sq.k);
            const unsigned int is_a = (tid >= sq.k) ? 1u : 0u;
            const unsigned int bw = is_a * 4u;
            const float res = (s_ba_red[bw][r] + s_ba_red[bw + 1u][r]) +
                              (s_ba_red[bw + 2u][r] + s_ba_red[bw + 3u][r]);
            if (!is_a) {
                s_beta[r] = 1.0f / (1.0f + __expf(-res));
            } else {
                const float a_val = __expf(fminf(a_log[vh], 20.0f));
                const float dt = __logf(1.0f + __expf(fminf(res + dt_bias[vh], 20.0f)));
                s_gate[r] = __expf(-a_val * dt);
            }
        }
        __syncthreads();
    }

    float H_reg[64];
    qdf256_h_load_bf16(h_ptr, head, H_reg, s_tr);

    const unsigned int cq = kh * QDF_D + col;
    const unsigned int ck = key_dim + kh * QDF_D + col;
    const unsigned int cv = 2u * key_dim + vh * QDF_D + col;
    float wq[QDF_DCONV], wk[QDF_DCONV], wv[QDF_DCONV];
    if (half == 0u) {
        qdf_load_window(sq.conv + (unsigned long long)cq * QDF_DCONV, wq);
        qdf_load_window(sq.conv + (unsigned long long)ck * QDF_DCONV, wk);
        qdf_load_window(sq.conv + (unsigned long long)cv * QDF_DCONV, wv);
    }

    const unsigned int n_prev = sq.fuse_n ? *sq.fuse_n : 0u;
    if (n_prev > QDF_VERIFY_KMAX) __trap();
    if (n_prev) {
        for (unsigned int t = 0u; t < n_prev; ++t) {
            const __nv_bfloat16* sqkv = sq.stage_qkv + (unsigned long long)t * conv_dim;
            const float* sg = sq.stage_gb + (unsigned long long)t * 2u * num_v_heads;
            const float v_i = qdf256_conv_step(wq, wk, wv, sqkv, cq, ck, cv, conv_w,
                                               smem_q, smem_k, smem_ws, l2_eps);
            qdf256_recur_step<false>(H_reg, smem_k, smem_q, smem_hk, smem_qd, smem_ws,
                                     sg[vh], sg[num_v_heads + vh], v_i, head_dim,
                                     nullptr, nullptr, nullptr, eps);
            __syncthreads();
        }
        cg::this_cluster().sync();
        if (half == 0u) {
            if (lead) {
                qdf_store_window(sq.conv + (unsigned long long)cq * QDF_DCONV, wq);
                qdf_store_window(sq.conv + (unsigned long long)ck * QDF_DCONV, wk);
            }
            qdf_store_window(sq.conv + (unsigned long long)cv * QDF_DCONV, wv);
        }
        qdf256_h_store_bf16(h_ptr, head, H_reg, s_tr);
    }

    for (unsigned int t = 0u; t < sq.k; ++t) {
        const unsigned long long row = sq.row0 + t;
        const __nv_bfloat16* qkv = qkvz + row * qkvz_stride;
        if (half == 0u) {
            __nv_bfloat16* st = sq.stage_qkv + (unsigned long long)t * conv_dim;
            if (lead) {
                st[cq] = qkv[cq];
                st[ck] = qkv[ck];
            }
            st[cv] = qkv[cv];
            if (tid == 0u) {
                float* gb = sq.stage_gb + (unsigned long long)t * 2u * num_v_heads;
                gb[vh] = s_gate[t];
                gb[num_v_heads + vh] = s_beta[t];
            }
        }
        const float v_i = qdf256_conv_step(wq, wk, wv, qkv, cq, ck, cv, conv_w,
                                           smem_q, smem_k, smem_ws, l2_eps);
        qdf256_recur_step<true>(H_reg, smem_k, smem_q, smem_hk, smem_qd, smem_ws,
                                s_gate[t], s_beta[t], v_i, head_dim,
                                qkv + conv_dim + vh * QDF_D, norm_w,
                                out + row * num_v_heads * QDF_D + vh * QDF_D, eps);
    }
}

// ── Wave D9-1: 128-CTA Hardware Cluster-8 (`4 CTAs/head x 2 v-heads`) BF16 GDN! ──
// Saturates ALL 48 GB10 SMs (was 32 CTAs leaving 16 SMs idle!), halves `H_reg` (64 -> 32),
// cuts SMEM to 7.7 KB, and reduces `sum_sq` across the 4 sibling v-quarter CTAs via SM121
// Distributed Shared Memory (`cluster.map_shared_rank`) with ZERO extra kernel launches!
union Qdf128TrSmem {
    unsigned short u16[4][16][40];  // 5,120 B (0 bank conflicts!)
};

__device__ __forceinline__ void qdf128_h_load_bf16(const __nv_bfloat16* __restrict__ h_state,
                                                   unsigned long long head, unsigned int sub,
                                                   float (&H_reg)[32], Qdf128TrSmem& s_tr) {
    const unsigned int tid = threadIdx.x;
    const unsigned int w = tid >> 5;            // 0..3 (k rows w*32 .. w*32+31)
    const unsigned int lane = tid & 31u;        // 0..31 (v col sub*32 + lane)
    const unsigned int lr = lane >> 2;          // 0..7
    const unsigned int lc = (lane & 3u) * 8u;   // 0, 8, 16, 24
    const unsigned long long pol_ef = qdf_pol_ef();
    const __nv_bfloat16* base = h_state + head + (size_t)(w * 32u) * QDF_D + sub * 32u;
    #pragma unroll
    for (unsigned int j0 = 0u; j0 < 32u; j0 += 16u) {
        const uint4 v0 = qdf_ld128_ef(base + (size_t)(j0 + lr) * QDF_D + lc, pol_ef);
        const uint4 v1 = qdf_ld128_ef(base + (size_t)(j0 + lr + 8u) * QDF_D + lc, pol_ef);
        *reinterpret_cast<uint4*>(&s_tr.u16[w][lr][lc]) = v0;
        *reinterpret_cast<uint4*>(&s_tr.u16[w][lr + 8u][lc]) = v1;
        __syncwarp();
        #pragma unroll
        for (unsigned int r = 0u; r < 16u; ++r) {
            H_reg[j0 + r] = __bfloat162float(__ushort_as_bfloat16(s_tr.u16[w][r][lane]));
        }
        __syncwarp();
    }
}

__device__ __forceinline__ void qdf128_h_store_bf16(__nv_bfloat16* __restrict__ h_state,
                                                    unsigned long long head, unsigned int sub,
                                                    const float (&H_reg)[32], Qdf128TrSmem& s_tr) {
    const unsigned int tid = threadIdx.x;
    const unsigned int w = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int lr = lane >> 2;
    const unsigned int lc = (lane & 3u) * 8u;
    const unsigned long long pol_ef = qdf_pol_ef();
    __nv_bfloat16* base = h_state + head + (size_t)(w * 32u) * QDF_D + sub * 32u;
    #pragma unroll
    for (unsigned int j0 = 0u; j0 < 32u; j0 += 16u) {
        #pragma unroll
        for (unsigned int r = 0u; r < 16u; ++r) {
            s_tr.u16[w][r][lane] = __bfloat16_as_ushort(__float2bfloat16_rn(H_reg[j0 + r]));
        }
        __syncwarp();
        const uint4 v0 = *reinterpret_cast<const uint4*>(&s_tr.u16[w][lr][lc]);
        const uint4 v1 = *reinterpret_cast<const uint4*>(&s_tr.u16[w][lr + 8u][lc]);
        qdf_st128_ef(base + (size_t)(j0 + lr) * QDF_D + lc, v0, pol_ef);
        qdf_st128_ef(base + (size_t)(j0 + lr + 8u) * QDF_D + lc, v1, pol_ef);
        __syncwarp();
    }
}

__device__ __forceinline__ void qdf128_conv_step(
    float (&wq)[QDF_DCONV], float (&wk)[QDF_DCONV], float (&wv)[QDF_DCONV],
    const __nv_bfloat16* __restrict__ qkv, unsigned int cq, unsigned int ck, unsigned int cv,
    const __nv_bfloat16* __restrict__ conv_w, float* smem_q, float* smem_k, float* smem_v,
    float* smem_ws, float l2_eps) {
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;

    wq[0] = wq[1]; wq[1] = wq[2]; wq[2] = wq[3]; wq[3] = (float)qkv[cq];
    wk[0] = wk[1]; wk[1] = wk[2]; wk[2] = wk[3]; wk[3] = (float)qkv[ck];
    const float q_silu = qdf_conv_silu(wq, conv_w + (unsigned long long)cq * QDF_DCONV);
    const float k_silu = qdf_conv_silu(wk, conv_w + (unsigned long long)ck * QDF_DCONV);
    if (warp == 0u) {
        wv[0] = wv[1]; wv[1] = wv[2]; wv[2] = wv[3]; wv[3] = (float)qkv[cv];
        smem_v[lane] = qdf_conv_silu(wv, conv_w + (unsigned long long)cv * QDF_DCONV);
    }
    float sq_q = q_silu * q_silu;
    float sq_k = k_silu * k_silu;
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        sq_q += __shfl_down_sync(0xFFFFFFFFu, sq_q, offset);
        sq_k += __shfl_down_sync(0xFFFFFFFFu, sq_k, offset);
    }
    if (lane == 0u) {
        smem_ws[warp] = sq_q;
        smem_ws[4u + warp] = sq_k;
    }
    __syncthreads();
    const float rq = rsqrtf(((smem_ws[0] + smem_ws[1]) + (smem_ws[2] + smem_ws[3])) + l2_eps);
    const float rk = rsqrtf(((smem_ws[4] + smem_ws[5]) + (smem_ws[6] + smem_ws[7])) + l2_eps);
    smem_q[tid] = q_silu * rq;
    smem_k[tid] = k_silu * rk;
    __syncthreads();
}

template <bool DO_NORM>
__device__ __forceinline__ void qdf128_recur_step(
    float (&H_reg)[32], const float* smem_k, const float* smem_q, const float* smem_v,
    float smem_hk[4][32], float smem_qd[4][32], float* s_part_sq, unsigned int slot,
    unsigned int vh_rank0, unsigned int sub, float gate, float bt, unsigned int head_dim,
    const __nv_bfloat16* __restrict__ z_head, const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_head, float eps) {
    namespace cg = cooperative_groups;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int k_base = warp * 32u;
    const float g = fminf(fmaxf(gate, 1e-6f), 1.0f - 1e-6f);

    float hk0 = 0.0f, hk1 = 0.0f, hk2 = 0.0f, hk3 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; j += 4) {
        hk0 = fmaf(H_reg[j],     smem_k[k_base + j],     hk0);
        hk1 = fmaf(H_reg[j + 1], smem_k[k_base + j + 1], hk1);
        hk2 = fmaf(H_reg[j + 2], smem_k[k_base + j + 2], hk2);
        hk3 = fmaf(H_reg[j + 3], smem_k[k_base + j + 3], hk3);
    }
    smem_hk[warp][lane] = (hk0 + hk1) + (hk2 + hk3);
    __syncthreads();

    const float hk_dot =
        (smem_hk[0][lane] + smem_hk[1][lane]) + (smem_hk[2][lane] + smem_hk[3][lane]);
    const float v_new = (smem_v[lane] - g * hk_dot) * bt;

    float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; j += 4) {
        const float h0 = fmaf(smem_k[k_base + j],     v_new, g * H_reg[j]);
        const float h1 = fmaf(smem_k[k_base + j + 1], v_new, g * H_reg[j + 1]);
        const float h2 = fmaf(smem_k[k_base + j + 2], v_new, g * H_reg[j + 2]);
        const float h3 = fmaf(smem_k[k_base + j + 3], v_new, g * H_reg[j + 3]);
        H_reg[j]     = h0;
        H_reg[j + 1] = h1;
        H_reg[j + 2] = h2;
        H_reg[j + 3] = h3;
        if constexpr (DO_NORM) {
            qd0 = fmaf(h0, smem_q[k_base + j],     qd0);
            qd1 = fmaf(h1, smem_q[k_base + j + 1], qd1);
            qd2 = fmaf(h2, smem_q[k_base + j + 2], qd2);
            qd3 = fmaf(h3, smem_q[k_base + j + 3], qd3);
        }
    }
    if constexpr (DO_NORM) {
        smem_qd[warp][lane] = (qd0 + qd1) + (qd2 + qd3);
        __syncthreads();
        float x = 0.0f;
        if (warp == 0u) {
            x = ((smem_qd[0][lane] + smem_qd[1][lane]) + (smem_qd[2][lane] + smem_qd[3][lane])) *
                rsqrtf((float)head_dim);
            float sum_sq = x * x;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
            }
            if (lane == 0u) s_part_sq[slot] = sum_sq;
        }
        const auto cl = cg::this_cluster();
        cl.sync();
        if (warp == 0u) {
            const float sq0 = *cl.map_shared_rank(&s_part_sq[slot], vh_rank0 + 0u);
            const float sq1 = *cl.map_shared_rank(&s_part_sq[slot], vh_rank0 + 1u);
            const float sq2 = *cl.map_shared_rank(&s_part_sq[slot], vh_rank0 + 2u);
            const float sq3 = *cl.map_shared_rank(&s_part_sq[slot], vh_rank0 + 3u);
            const float total = (sq0 + sq2) + (sq1 + sq3);
            const float rms = rsqrtf(total / (float)head_dim + eps);
            const unsigned int vcol = sub * 32u + lane;
            const float w = __bfloat162float(norm_w[vcol]);
            const float gv = __bfloat162float(z_head[vcol]);
            const float sv = gv / (1.0f + __expf(-gv));
            out_head[vcol] = __float2bfloat16_rn(x * rms * w * sv);
        }
    }
}

extern "C" __global__ void __cluster_dims__(QDF_REPEAT * 4, 1, 1) __launch_bounds__(128, 4)
qwen4exp_gdn_decode_fused_bf16_c4(
    __nv_bfloat16* __restrict__ h_state, float* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ ba_in, const __nv_bfloat16* __restrict__ ba_w,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    float* __restrict__ gate_out, float* __restrict__ beta_out,
    const __nv_bfloat16* __restrict__ z_gate, const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out, unsigned int num_k_heads, unsigned int num_v_heads,
    unsigned int ba_k, unsigned int head_dim, float l2_eps, float eps) {
    atlas_pdl_enter();
    namespace cg = cooperative_groups;
    const unsigned int vh = blockIdx.x >> 2;
    const unsigned int sub = blockIdx.x & 3u;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int vpg = num_v_heads / num_k_heads;
    const unsigned int kh = vh / vpg;
    const unsigned int key_dim = num_k_heads * QDF_D;
    const unsigned long long head = (unsigned long long)vh * QDF_D * QDF_D;
    const auto cl = cg::this_cluster();
    const unsigned int rank = cl.block_rank();
    const bool lead_kh = (rank == 0u);
    const unsigned int vh_rank0 = rank & ~3u;

    __shared__ __align__(16) Qdf128TrSmem s_tr;
    __shared__ float smem_ba[4];
    __shared__ float smem_gb[2];
    __shared__ float smem_k[QDF_D];
    __shared__ float smem_q[QDF_D];
    __shared__ float smem_v[32];
    __shared__ float smem_hk[4][32];
    __shared__ float smem_qd[4][32];
    __shared__ float smem_ws[8];
    __shared__ float s_part_sq[2];

    float H_reg[32];
    qdf128_h_load_bf16(h_state, head, sub, H_reg, s_tr);

    {
        const unsigned int which = tid >> 6;
        const unsigned int lane64 = tid & 63u;
        const unsigned int group = vh / vpg;
        const unsigned int within = vh % vpg;
        const unsigned int n = group * 2u * vpg + (which ? vpg : 0u) + within;
        float acc = 0.0f;
        const unsigned int K_VEC = ba_k >> 3;
        const uint4* A_vec = reinterpret_cast<const uint4*>(ba_in);
        const uint4* B_vec = reinterpret_cast<const uint4*>(ba_w + (unsigned long long)n * ba_k);
        for (unsigned int kv = lane64; kv < K_VEC; kv += 64u) {
            const uint4 a_data = __ldg(&A_vec[kv]);
            const uint4 b_data = __ldg(&B_vec[kv]);
            const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a_data);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b_data);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 af = __bfloat1622float2(ap[i]);
                const float2 bf = __bfloat1622float2(bp[i]);
                acc = fmaf(af.x, bf.x, fmaf(af.y, bf.y, acc));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0u) smem_ba[warp] = acc;
        __syncthreads();
        if (lane64 == 0u) {
            const float res = smem_ba[which * 2u] + smem_ba[which * 2u + 1u];
            if (which == 0u) {
                const float b = 1.0f / (1.0f + __expf(-res));
                if (sub == 0u) beta_out[vh] = b;
                smem_gb[1] = b;
            } else {
                const float a_val = __expf(fminf(a_log[vh], 20.0f));
                const float dt = __logf(1.0f + __expf(fminf(res + dt_bias[vh], 20.0f)));
                const float gv = __expf(-a_val * dt);
                if (sub == 0u) gate_out[vh] = gv;
                smem_gb[0] = gv;
            }
        }
    }

    const unsigned int cq = kh * QDF_D + tid;
    const unsigned int ck = key_dim + kh * QDF_D + tid;
    const unsigned int cv = 2u * key_dim + vh * QDF_D + sub * 32u + lane;
    float wq[QDF_DCONV], wk[QDF_DCONV], wv[QDF_DCONV];
    qdf_load_window(conv_state + (unsigned long long)cq * QDF_DCONV, wq);
    qdf_load_window(conv_state + (unsigned long long)ck * QDF_DCONV, wk);
    if (warp == 0u) qdf_load_window(conv_state + (unsigned long long)cv * QDF_DCONV, wv);

    qdf128_conv_step(wq, wk, wv, qkv, cq, ck, cv, conv_w, smem_q, smem_k, smem_v, smem_ws, l2_eps);

    cl.sync();
    if (lead_kh) {
        qdf_store_window(conv_state + (unsigned long long)cq * QDF_DCONV, wq);
        qdf_store_window(conv_state + (unsigned long long)ck * QDF_DCONV, wk);
    }
    if (warp == 0u) qdf_store_window(conv_state + (unsigned long long)cv * QDF_DCONV, wv);

    qdf128_recur_step<true>(H_reg, smem_k, smem_q, smem_v, smem_hk, smem_qd, s_part_sq, 0u,
                            vh_rank0, sub, smem_gb[0], smem_gb[1], head_dim, z_gate + vh * QDF_D,
                            norm_w, out + vh * QDF_D, eps);
    qdf128_h_store_bf16(h_state, head, sub, H_reg, s_tr);
    cl.sync();  // Keep peer CTAs' s_part_sq SMEM alive until all DSMEM loads complete!
}

extern "C" __global__ void __cluster_dims__(QDF_REPEAT * 4, 1, 1) __launch_bounds__(128, 3)
qwen4exp_gdn_verify_defer_rows_bf16_c4(
    const __grid_constant__ QdfDeferRows rows,
    const __nv_bfloat16* __restrict__ qkvz, const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ ba_in, const __nv_bfloat16* __restrict__ ba_w,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_w, __nv_bfloat16* __restrict__ out,
    const unsigned int num_k_heads, const unsigned int num_v_heads, const unsigned int ba_k,
    const unsigned int head_dim, const unsigned int qkvz_stride, const float l2_eps,
    const float eps) {
    atlas_pdl_enter();
    namespace cg = cooperative_groups;
    const QdfDeferSeq& sq = rows.seq[blockIdx.y];
    const unsigned int vh = blockIdx.x >> 2;
    const unsigned int sub = blockIdx.x & 3u;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int vpg = num_v_heads / num_k_heads;
    const unsigned int kh = vh / vpg;
    const unsigned int key_dim = num_k_heads * QDF_D;
    const unsigned long long conv_dim = 2ull * key_dim + num_v_heads * QDF_D;
    const unsigned long long head = (unsigned long long)vh * QDF_D * QDF_D;
    const auto cl = cg::this_cluster();
    const unsigned int rank = cl.block_rank();
    const bool lead_kh = (rank == 0u);
    const unsigned int vh_rank0 = rank & ~3u;
    __nv_bfloat16* h_ptr = static_cast<__nv_bfloat16*>(sq.h);

    __shared__ __align__(16) Qdf128TrSmem s_tr;
    __shared__ float s_ba_red[4][QDF_VERIFY_KMAX];
    __shared__ float s_gate[QDF_VERIFY_KMAX];
    __shared__ float s_beta[QDF_VERIFY_KMAX];
    __shared__ float smem_k[QDF_D];
    __shared__ float smem_q[QDF_D];
    __shared__ float smem_v[32];
    __shared__ float smem_hk[4][32];
    __shared__ float smem_qd[4][32];
    __shared__ float smem_ws[8];
    __shared__ float s_part_sq[2];

    {
        const unsigned int which = tid >> 6;
        const unsigned int lane64 = tid & 63u;
        const unsigned int group = vh / vpg;
        const unsigned int within = vh % vpg;
        const unsigned int w_row = group * 2u * vpg + (which ? vpg : 0u) + within;
        const unsigned int k_vec = ba_k >> 3;
        const uint4* w_vec = reinterpret_cast<const uint4*>(ba_w + (unsigned long long)w_row * ba_k);
        const uint4* a_vec = reinterpret_cast<const uint4*>(ba_in + (unsigned long long)sq.row0 * ba_k);
        for (unsigned int r0 = 0u; r0 < sq.k; r0 += 8u) {
            const unsigned int rem = sq.k - r0;
            const unsigned int nr = (rem < 8u) ? rem : 8u;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (unsigned int kv = lane64; kv < k_vec; kv += 64u) {
                const uint4 wraw = __ldg(&w_vec[kv]);
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                float2 wf[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);
                #pragma unroll
                for (unsigned int i = 0u; i < 8u; ++i) {
                    if (i < nr) {
                        const uint4 araw = __ldg(&a_vec[(unsigned long long)(r0 + i) * k_vec + kv]);
                        const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&araw);
                        float s = acc[i];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 af = __bfloat1622float2(ap[j]);
                            s = fmaf(af.x, wf[j].x, fmaf(af.y, wf[j].y, s));
                        }
                        acc[i] = s;
                    }
                }
            }
            #pragma unroll
            for (unsigned int i = 0u; i < 8u; ++i) {
                if (i < nr) {
                    float s = acc[i];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
                    if (lane == 0u) s_ba_red[warp][r0 + i] = s;
                }
            }
        }
        __syncthreads();
        if (tid < 2u * sq.k) {
            const unsigned int r = (tid < sq.k) ? tid : (tid - sq.k);
            const unsigned int is_a = (tid >= sq.k) ? 1u : 0u;
            const unsigned int bw = is_a * 2u;
            const float res = s_ba_red[bw][r] + s_ba_red[bw + 1u][r];
            if (!is_a) {
                s_beta[r] = 1.0f / (1.0f + __expf(-res));
            } else {
                const float a_val = __expf(fminf(a_log[vh], 20.0f));
                const float dt = __logf(1.0f + __expf(fminf(res + dt_bias[vh], 20.0f)));
                s_gate[r] = __expf(-a_val * dt);
            }
        }
        __syncthreads();
    }

    float H_reg[32];
    qdf128_h_load_bf16(h_ptr, head, sub, H_reg, s_tr);

    const unsigned int cq = kh * QDF_D + tid;
    const unsigned int ck = key_dim + kh * QDF_D + tid;
    const unsigned int cv = 2u * key_dim + vh * QDF_D + sub * 32u + lane;
    float wq[QDF_DCONV], wk[QDF_DCONV], wv[QDF_DCONV];
    qdf_load_window(sq.conv + (unsigned long long)cq * QDF_DCONV, wq);
    qdf_load_window(sq.conv + (unsigned long long)ck * QDF_DCONV, wk);
    if (warp == 0u) qdf_load_window(sq.conv + (unsigned long long)cv * QDF_DCONV, wv);

    const unsigned int n_prev = sq.fuse_n ? *sq.fuse_n : 0u;
    if (n_prev > QDF_VERIFY_KMAX) __trap();
    if (n_prev) {
        for (unsigned int t = 0u; t < n_prev; ++t) {
            const __nv_bfloat16* sqkv = sq.stage_qkv + (unsigned long long)t * conv_dim;
            const float* sg = sq.stage_gb + (unsigned long long)t * 2u * num_v_heads;
            qdf128_conv_step(wq, wk, wv, sqkv, cq, ck, cv, conv_w, smem_q, smem_k, smem_v, smem_ws,
                             l2_eps);
            qdf128_recur_step<false>(H_reg, smem_k, smem_q, smem_v, smem_hk, smem_qd, s_part_sq,
                                     0u, vh_rank0, sub, sg[vh], sg[num_v_heads + vh], head_dim,
                                     nullptr, nullptr, nullptr, eps);
            __syncthreads();
        }
        cl.sync();
        if (lead_kh) {
            qdf_store_window(sq.conv + (unsigned long long)cq * QDF_DCONV, wq);
            qdf_store_window(sq.conv + (unsigned long long)ck * QDF_DCONV, wk);
        }
        if (warp == 0u) qdf_store_window(sq.conv + (unsigned long long)cv * QDF_DCONV, wv);
        qdf128_h_store_bf16(h_ptr, head, sub, H_reg, s_tr);
    }

    for (unsigned int t = 0u; t < sq.k; ++t) {
        const unsigned long long row = sq.row0 + t;
        const __nv_bfloat16* qkv = qkvz + row * qkvz_stride;
        __nv_bfloat16* st = sq.stage_qkv + (unsigned long long)t * conv_dim;
        if (lead_kh) {
            st[cq] = qkv[cq];
            st[ck] = qkv[ck];
        }
        if (warp == 0u) {
            st[cv] = qkv[cv];
            if (sub == 0u && lane == 0u) {
                float* gb = sq.stage_gb + (unsigned long long)t * 2u * num_v_heads;
                gb[vh] = s_gate[t];
                gb[num_v_heads + vh] = s_beta[t];
            }
        }
        qdf128_conv_step(wq, wk, wv, qkv, cq, ck, cv, conv_w, smem_q, smem_k, smem_v, smem_ws,
                         l2_eps);
        qdf128_recur_step<true>(H_reg, smem_k, smem_q, smem_v, smem_hk, smem_qd, s_part_sq,
                                t & 1u, vh_rank0, sub, s_gate[t], s_beta[t], head_dim,
                                qkv + conv_dim + vh * QDF_D, norm_w,
                                out + row * num_v_heads * QDF_D + vh * QDF_D, eps);
    }
    cl.sync();  // Keep peer CTAs' s_part_sq SMEM alive until all DSMEM loads complete!
}

// One GDN layer of one sequence for the commit: its live state (H0 and the
// windows, updated in place) and what the deferred verify staged for it.
struct QdfCommitLayer {
    void* h;                            // [nv, 128, 128] FP32 or BF16
    float* conv;                        // [conv_dim, 4] FP32
    const __nv_bfloat16* stage_qkv;     // [n, conv_dim] BF16
    const float* stage_gb;              // [n, 2 * nv] FP32
    const __nv_bfloat16* conv_w;        // this layer's [conv_dim, 4]
};

#define QDF_COMMIT_LAYERS 48

struct QdfCommitLayers {
    QdfCommitLayer layer[QDF_COMMIT_LAYERS];
};

template <typename HType>
__device__ __forceinline__ void qdf_commit_layers_impl(
    const QdfCommitLayers& layers,
    const unsigned int n_tokens,
    const unsigned int num_k_heads,
    const unsigned int num_v_heads,
    const unsigned int head_dim,
    const float l2_eps
) {
    namespace cg = cooperative_groups;
    const QdfCommitLayer& L = layers.layer[blockIdx.y];
    const unsigned int vh = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int kh = vh / (num_v_heads / num_k_heads);
    const unsigned int key_dim = num_k_heads * QDF_D;
    const unsigned long long conv_dim = 2ull * key_dim + num_v_heads * QDF_D;
    const unsigned long long head = (unsigned long long)vh * QDF_D * QDF_D;
    const bool lead = cg::this_cluster().block_rank() == 0;
    HType* h_ptr = static_cast<HType*>(L.h);

    __shared__ __align__(16) QdfTrSmem s_tr;
    float H_reg[QDF_D];
    qdf_h_load_all<HType>(h_ptr, head, H_reg, s_tr);
    const unsigned int cq = kh * QDF_D + tid;
    const unsigned int ck = key_dim + kh * QDF_D + tid;
    const unsigned int cv = 2u * key_dim + vh * QDF_D + tid;
    float wq[QDF_DCONV], wk[QDF_DCONV], wv[QDF_DCONV];
    qdf_load_window(L.conv + (unsigned long long)cq * QDF_DCONV, wq);
    qdf_load_window(L.conv + (unsigned long long)ck * QDF_DCONV, wk);
    qdf_load_window(L.conv + (unsigned long long)cv * QDF_DCONV, wv);

    __shared__ float smem_k[QDF_D];
    __shared__ float smem_q[QDF_D];
    for (unsigned int t = 0; t < n_tokens; t++) {
        const __nv_bfloat16* qkv = L.stage_qkv + (unsigned long long)t * conv_dim;
        const float* g = L.stage_gb + (unsigned long long)t * 2u * num_v_heads;
        const float v_i = qdf_conv_step(wq, wk, wv, qkv, cq, ck, cv, L.conv_w, smem_q, smem_k, l2_eps);
        __syncthreads();
        (void)qdf_recur(H_reg, smem_k, smem_q, g[vh], g[num_v_heads + vh], v_i, head_dim);
        __syncthreads();
    }

    cg::this_cluster().sync();
    if (lead) {
        qdf_store_window(L.conv + (unsigned long long)cq * QDF_DCONV, wq);
        qdf_store_window(L.conv + (unsigned long long)ck * QDF_DCONV, wk);
    }
    qdf_store_window(L.conv + (unsigned long long)cv * QDF_DCONV, wv);
    qdf_h_store_all<HType>(h_ptr, head, H_reg, s_tr);
}

// Grid: (num_v_heads, layers, 1) with clusters of QDF_REPEAT; block QDF_D.
extern "C" __global__ void __cluster_dims__(QDF_REPEAT, 1, 1) __launch_bounds__(QDF_D, 1)
qwen4exp_gdn_commit_layers(
    const __grid_constant__ QdfCommitLayers layers,
    const unsigned int n_tokens,
    const unsigned int num_k_heads,
    const unsigned int num_v_heads,
    const unsigned int head_dim,
    const float l2_eps
) {
    atlas_pdl_enter();
    qdf_commit_layers_impl<float>(layers, n_tokens, num_k_heads, num_v_heads, head_dim, l2_eps);
}

extern "C" __global__ void __cluster_dims__(QDF_REPEAT, 1, 1) __launch_bounds__(256, 2)
qwen4exp_gdn_commit_layers_bf16(
    const __grid_constant__ QdfCommitLayers layers,
    const unsigned int n_tokens,
    const unsigned int num_k_heads,
    const unsigned int num_v_heads,
    const unsigned int head_dim,
    const float l2_eps
) {
    atlas_pdl_enter();
    namespace cg = cooperative_groups;
    const QdfCommitLayer& L = layers.layer[blockIdx.y];
    const unsigned int vh = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int half = tid >> 7;
    const unsigned int col = tid & 127u;
    const unsigned int kh = vh / (num_v_heads / num_k_heads);
    const unsigned int key_dim = num_k_heads * QDF_D;
    const unsigned long long conv_dim = 2ull * key_dim + num_v_heads * QDF_D;
    const unsigned long long head = (unsigned long long)vh * QDF_D * QDF_D;
    const bool lead = cg::this_cluster().block_rank() == 0;
    __nv_bfloat16* h_ptr = static_cast<__nv_bfloat16*>(L.h);

    __shared__ __align__(16) Qdf256TrSmem s_tr;
    __shared__ float smem_k[QDF_D];
    __shared__ float smem_q[QDF_D];
    __shared__ float smem_hk[QDF_D];
    __shared__ float smem_qd[QDF_D];
    __shared__ float smem_ws[8];

    float H_reg[64];
    qdf256_h_load_bf16(h_ptr, head, H_reg, s_tr);
    const unsigned int cq = kh * QDF_D + col;
    const unsigned int ck = key_dim + kh * QDF_D + col;
    const unsigned int cv = 2u * key_dim + vh * QDF_D + col;
    float wq[QDF_DCONV], wk[QDF_DCONV], wv[QDF_DCONV];
    if (half == 0u) {
        qdf_load_window(L.conv + (unsigned long long)cq * QDF_DCONV, wq);
        qdf_load_window(L.conv + (unsigned long long)ck * QDF_DCONV, wk);
        qdf_load_window(L.conv + (unsigned long long)cv * QDF_DCONV, wv);
    }

    for (unsigned int t = 0u; t < n_tokens; ++t) {
        const __nv_bfloat16* qkv = L.stage_qkv + (unsigned long long)t * conv_dim;
        const float* g = L.stage_gb + (unsigned long long)t * 2u * num_v_heads;
        const float v_i = qdf256_conv_step(wq, wk, wv, qkv, cq, ck, cv, L.conv_w,
                                           smem_q, smem_k, smem_ws, l2_eps);
        qdf256_recur_step<false>(H_reg, smem_k, smem_q, smem_hk, smem_qd, smem_ws,
                                 g[vh], g[num_v_heads + vh], v_i, head_dim,
                                 nullptr, nullptr, nullptr, 1e-6f);
        __syncthreads();
    }

    cg::this_cluster().sync();
    if (half == 0u) {
        if (lead) {
            qdf_store_window(L.conv + (unsigned long long)cq * QDF_DCONV, wq);
            qdf_store_window(L.conv + (unsigned long long)ck * QDF_DCONV, wk);
        }
        qdf_store_window(L.conv + (unsigned long long)cv * QDF_DCONV, wv);
    }
    qdf256_h_store_bf16(h_ptr, head, H_reg, s_tr);
}

// ── moe_blend_hc_post ──
//
// Under EP the MoE adds its gated shared expert after the expert all-reduce
// (`moe_batched_blend`, common/moe_permute.cu), and the layer then injects
// the MoE output into the highway (`hc_post_vec`, hyper_connection.cu). This
// kernel does both: each block recomputes the token's shared-expert gate
// exactly as `moe_batched_blend`'s one block does (256 threads, i += 256,
// shfl_down tree, the eight warp partials summed in order, sigmoid via
// __expf), blends its slice of the MoE output and stores it (the buffer holds
// what the blend leaves), then injects that stored BF16 value into every
// stream with `hc_post_vec`'s expression. Bit-identical (--fmad=false).
//
// Grid: (T, ceil(H / (4 * 256))), block 256 (the gate reduction is only
// bit-identical at that width). `streams` in place.
// Host checks: H % 4 == 0, 16-byte aligned highway.
#define QDF_BLEND_BLOCK 256

extern "C" __global__ void __launch_bounds__(QDF_BLEND_BLOCK)
moe_blend_hc_post(
    __nv_bfloat16* __restrict__ output,            // [T, H] routed sum in, blended out
    const __nv_bfloat16* __restrict__ shared_out,  // [T, H]
    const __nv_bfloat16* __restrict__ normed,      // [T, H] the MoE input
    const __nv_bfloat16* __restrict__ gate_weight, // [H] or null (gate 1)
    float* streams,                                // [T, hc, H]
    const float* __restrict__ inj,                 // [T, hc]
    const unsigned int hidden_size,
    const unsigned int hc
) {
    atlas_pdl_enter();
    __shared__ float s_dot_partial[8];

    const unsigned int token = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid / 32;
    const unsigned int lane = tid % 32;
    const unsigned int H = hidden_size;

    const __nv_bfloat16* my_normed = normed + token * hidden_size;
    const __nv_bfloat16* my_shared = shared_out + token * hidden_size;
    __nv_bfloat16* my_output = output + token * hidden_size;

    float local_dot = 0.0f;
    if (gate_weight != 0) {
        for (unsigned int i = tid; i < hidden_size; i += blockDim.x) {
            float n = __bfloat162float(my_normed[i]);
            float g = __bfloat162float(gate_weight[i]);
            local_dot += n * g;
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_dot += __shfl_down_sync(0xFFFFFFFF, local_dot, offset);
    }
    if (lane == 0) s_dot_partial[warp_id] = local_dot;
    __syncthreads();

    float gate_scalar;
    if (tid == 0) {
        if (gate_weight == 0) {
            gate_scalar = 1.0f;
        } else {
            float total = 0.0f;
            for (unsigned int w = 0; w < blockDim.x / 32; w++) {
                total += s_dot_partial[w];
            }
            gate_scalar = 1.0f / (1.0f + __expf(-total));
        }
        s_dot_partial[0] = gate_scalar;
    }
    __syncthreads();
    gate_scalar = s_dot_partial[0];

    const unsigned int d = 4u * (blockIdx.y * blockDim.x + tid);
    if (d >= H) return;
    float x[4];
    #pragma unroll
    for (unsigned int j = 0; j < 4; j++) {
        float o = __bfloat162float(my_output[d + j]);
        float s = __bfloat162float(my_shared[d + j]);
        const __nv_bfloat16 b = __float2bfloat16(o + gate_scalar * s);
        my_output[d + j] = b;
        x[j] = (float)b;
    }
    float* res = streams + (size_t)token * hc * H;
    for (unsigned int s = 0; s < hc; ++s) {
        const float wv = inj[(size_t)token * hc + s];
        const float4 r = *reinterpret_cast<const float4*>(res + (size_t)s * H + d);
        float4 v;
        v.x = r.x + x[0] * wv;
        v.y = r.y + x[1] * wv;
        v.z = r.z + x[2] * wv;
        v.w = r.w + x[3] * wv;
        *reinterpret_cast<float4*>(res + (size_t)s * H + d) = v;
    }
}
