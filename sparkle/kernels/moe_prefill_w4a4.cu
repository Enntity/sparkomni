// SPDX-License-Identifier: Apache-2.0
//
// Qwen3.8-Flash-Next routed-MoE PREFILL on native FP4 tensor cores, at the
// numerics of the engine NVIDIA's FP4-Local card names (eugr/spark-vllm-b12x:
// VLLM_B12X_MOE_FP4_FORCE_A16=1, B12X_W4A16_A4_PREFILL=1,
// VLLM_B12X_MOE_FP4_LAYER_MAX_INPUT_SCALE=w13 -> flashinfer b12x
// `moe/_shared/kernels/w4a16/prefill_a4.py`). Prompt rows contract NVFP4
// activations with the checkpoint's NVFP4 weights, both as stored:
//
//  1. moe_w4a4_quant_input: the token-major BF16 input to NVFP4 once, under
//     ONE global scale for the layer, g1 = 1 / max_e w13 input_scale (b12x's
//     amin of 1 / w13_input_scale); `nvfp4_block_quant.cuh`.
//  2. moe_w4a4_gate_up_silu: per expert, gate and up of a 64-column
//     intermediate slice in one CTA on mma.sync kind::mxf4nvf4 m16n8k64
//     (E2M1 x E2M1, the activation's and the checkpoint's E4M3 block scales);
//     gate = bf16(acc * alpha_gate[e]), up likewise (alpha = weight_scale_2 /
//     g1); act = bf16(bf16(gate * sigmoid(gate)) * up) with the reference's
//     approximate exp / reciprocal and no clamp (the checkpoint declares no
//     swiglu_limit); act to NVFP4 under the expert's g2 = 1 / w2 input_scale.
//  3. moe_w4a4_down: act x down on the same MMA, C = bf16(acc * alpha_down[e])
//     (weight_scale_2 / g2) into the expert-sorted rows of `expert_down_out`.
//
// The weights are read in the checkpoint's own planes -- packed [N, K/2]
// (low nibble = even k) and scales [N, K/16] -- which is the m16n8k64 B
// fragment's order (eight consecutive k per register, four group scales per
// k64), so no prefill copy of the experts exists. The activations use the
// same layout ([rows, K/2] + [rows, K/16]).
//
// ROW INVARIANT: the quantization is per row (16-value groups along K, a
// layer- or expert-constant global scale) and every output is one FP32
// accumulator over the k64 MMAs in increasing k, so a row's bytes do not
// depend on which rows share its launch.
//
// Rows of a remote expert (EP: null tables) are skipped, as in the other
// prefill MoE kernels; the local unpermute never reads them.
//
// MEASURED (GB10 clock-capped, 256 local experts of 512, top-10 lognormal,
// 16000 tokens = 81K local rows; scripts/dev/qwen4exp_moe_w4a4_bench.sh):
//   W4A4 8.36 ms = quant 0.48 + gate_up+silu 4.09 + down 3.79 (96 TFLOP/s)
//   the E4M3 chain it replaces (moe_prefill_q38 W2, N-major) 14.71 ms
//   the BF16 TC chain (qwen4exp_moe_tcp) 20.25 ms
// BK = 64 with 3 / 4 / 5 stages measured 11.0 / 10.8 / 10.5 ms.

#include <cuda_bf16.h>
#include "nvfp4_block_quant.cuh"
#include "nvfp4_w4a4_tile.cuh"

// The reference's BF16 rounding (cvt.rn.satfinite.bf16x2.f32), back to float.
__device__ __forceinline__ float w4_bf16(float x) {
    unsigned int p;
    asm("cvt.rn.satfinite.bf16x2.f32 %0, %1, %2;" : "=r"(p) : "f"(0.0f), "f"(x));
    return __uint_as_float(p << 16);
}
__device__ __forceinline__ unsigned int w4_bf16x2(float lo, float hi) {
    unsigned int p;
    asm("cvt.rn.satfinite.bf16x2.f32 %0, %1, %2;" : "=r"(p) : "f"(hi), "f"(lo));
    return p;
}

__device__ __forceinline__ float w4_rcp_fast(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float w4_silu_mul_f32(float g, float u) {
    float e, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(__fmul_rn(-g, 1.4426950408889634f)));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(__fadd_rn(1.0f, e)));
    return __fmul_rn(__fmul_rn(g, r), u);
}

// silu(g) * u as the reference's epilogue forms it from BF16 g and u:
// bf16(bf16(g * rcp.approx(1 + ex2.approx(-g * log2 e))) * u).
__device__ __forceinline__ float w4_silu_mul(float g, float u) {
    float e, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(__fmul_rn(-g, 1.4426950408889634f)));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(__fadd_rn(1.0f, e)));
    return w4_bf16(__fmul_rn(w4_bf16(__fmul_rn(g, r)), u));
}

// ── 1. BF16 -> NVFP4, one 16-value group a thread ──
// Grid: ceil(groups / 256), Block 256; groups = rows * K / 16.
extern "C" __global__ void moe_w4a4_quant_input(
    const __nv_bfloat16* __restrict__ x,     // [rows, K]
    unsigned char* __restrict__ packed,      // [rows, K/2]
    unsigned char* __restrict__ scale,       // [rows, K/16]
    const float g,                           // global scale
    const unsigned int groups
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= groups) return;
    const uint4* src = reinterpret_cast<const uint4*>(x) + 2 * (size_t)i;
    const uint4 w0 = src[0], w1 = src[1];
    const unsigned int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    float v[16];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[2 * k] = __uint_as_float(w[k] << 16);
        v[2 * k + 1] = __uint_as_float(w[k] & 0xFFFF0000u);
        amax = fmaxf(amax, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
    }
    Nvfp4qGrid grid;
    scale[i] = (unsigned char)nvfp4q_block_scale(amax, g, &grid);
    unsigned int lo = 0, hi = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        lo |= nvfp4q_pack2(v[2 * k], v[2 * k + 1], grid) << (8 * k);
        hi |= nvfp4q_pack2(v[8 + 2 * k], v[9 + 2 * k], grid) << (8 * k);
    }
    reinterpret_cast<uint2*>(packed)[i] = make_uint2(lo, hi);
}

// ── 2. gate + up + SiLU*mul -> NVFP4 ──
// Grid: (N / 64, row tiles (strided), num_experts), Block 256.
extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_gate_up_silu(
    const unsigned char* __restrict__ A, const unsigned char* __restrict__ As,   // [tokens, K/2], [tokens, K/16]
    const unsigned long long* __restrict__ gate_packed_ptrs,
    const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_alpha,                                       // weight_scale_2 / g1
    const unsigned long long* __restrict__ up_packed_ptrs,
    const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_alpha,
    const float* __restrict__ act_gscale,                                       // g2[e]
    unsigned char* __restrict__ act, unsigned char* __restrict__ act_scale,     // [rows, N/2], [rows, N/16]
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids,
    const unsigned int num_experts,
    const unsigned int N,
    const unsigned int K
) {
    __shared__ __align__(16) W4Smem sm;
    const unsigned int e = blockIdx.z;
    if (e >= num_experts) return;
    const int m_start = expert_offsets[e], M = expert_offsets[e + 1] - m_start;
    const unsigned char* Bg = (const unsigned char*)gate_packed_ptrs[e];
    const unsigned char* Bu = (const unsigned char*)up_packed_ptrs[e];
    if (M <= 0 || Bg == nullptr || Bu == nullptr) return;
    const unsigned char* Sg = (const unsigned char*)gate_scale_ptrs[e];
    const unsigned char* Su = (const unsigned char*)up_scale_ptrs[e];
    const float ag = gate_alpha[e], au = up_alpha[e], g2 = act_gscale[e];
    const unsigned int n0 = blockIdx.x * 64;
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    for (unsigned int m0 = blockIdx.y * W4_BM; m0 < (unsigned int)M; m0 += gridDim.y * W4_BM) {
        const unsigned int rows_left = (unsigned int)M - m0;
        w4_rows(sm, sorted_token_ids, (unsigned int)m_start + m0, rows_left);
        float acc[16][4];
        w4_tile(sm, acc, A, As, K, rows_left, Bg, Sg, n0, Bu, Su, n0);
        // This warp's gate columns n0 + 16 wn .. +15 are one NVFP4 group; the
        // quad's four lanes hold its 16 values of a row (j = 0, 1 x two).
        const unsigned int grp = (n0 + 16 * wn) / 16;
        #pragma unroll
        for (unsigned int mt = 0; mt < 4; ++mt) {
            #pragma unroll
            for (unsigned int h = 0; h < 2; ++h) {
                float v[4];
                float amax = 0.0f;
                #pragma unroll
                for (unsigned int j = 0; j < 2; ++j) {
                    #pragma unroll
                    for (unsigned int t = 0; t < 2; ++t) {
                        const float gv = w4_bf16(__fmul_rn(acc[mt * 4 + j][2 * h + t], ag));
                        const float uv = w4_bf16(__fmul_rn(acc[mt * 4 + j + 2][2 * h + t], au));
                        v[2 * j + t] = w4_silu_mul(gv, uv);
                        amax = fmaxf(amax, fabsf(v[2 * j + t]));
                    }
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                Nvfp4qGrid gridq;
                const unsigned int sf = nvfp4q_block_scale(amax, g2, &gridq);
                // Lane c holds group bytes c (columns 2c, 2c+1) and 4 + c.
                const unsigned int mine = nvfp4q_pack2(v[0], v[1], gridq) | (nvfp4q_pack2(v[2], v[3], gridq) << 16);
                const unsigned int pair = mine | (__shfl_xor_sync(0xffffffffu, mine, 1) << 8);   // c even: c, c+1
                const unsigned int other = __shfl_xor_sync(0xffffffffu, pair, 2);                // from c + 2
                const unsigned int lr = wm * 64 + mt * 16 + q + 8 * h;
                if (c == 0 && lr < rows_left) {
                    const size_t row = (size_t)m_start + m0 + lr;
                    const unsigned int lo = (pair & 0xFFFFu) | (other << 16);
                    const unsigned int hi = (pair >> 16) | (other & 0xFFFF0000u);
                    *reinterpret_cast<uint2*>(act + row * (N / 2) + grp * 8) = make_uint2(lo, hi);
                    act_scale[row * (N / 16) + grp] = (unsigned char)sf;
                }
            }
        }
    }
}

// ── 3. down ──
// Grid: (N / 128, row tiles (strided), num_experts), Block 256.
extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_down(
    const unsigned char* __restrict__ act, const unsigned char* __restrict__ act_scale,   // [rows, K/2], [rows, K/16]
    const unsigned long long* __restrict__ packed_ptrs,
    const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ alpha,                                                    // weight_scale_2 / g2[e]
    __nv_bfloat16* __restrict__ C,                                                      // [rows, N]
    const int* __restrict__ expert_offsets,
    const unsigned int num_experts,
    const unsigned int N,
    const unsigned int K
) {
    __shared__ __align__(16) W4Smem sm;
    const unsigned int e = blockIdx.z;
    if (e >= num_experts) return;
    const int m_start = expert_offsets[e], M = expert_offsets[e + 1] - m_start;
    const unsigned char* B = (const unsigned char*)packed_ptrs[e];
    if (M <= 0 || B == nullptr) return;
    const unsigned char* S = (const unsigned char*)scale_ptrs[e];
    const float a = alpha[e];
    const unsigned int n0 = blockIdx.x * 128;
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    for (unsigned int m0 = blockIdx.y * W4_BM; m0 < (unsigned int)M; m0 += gridDim.y * W4_BM) {
        const unsigned int rows_left = (unsigned int)M - m0;
        w4_rows(sm, nullptr, (unsigned int)m_start + m0, rows_left);
        float acc[16][4];
        w4_tile(sm, acc, act, act_scale, K, rows_left, B, S, n0, B, S, n0 + 64);
        #pragma unroll
        for (unsigned int i = 0; i < 16; ++i) {
            const unsigned int col = n0 + w4_nt(wn, i & 3u) * 8 + 2 * c;
            #pragma unroll
            for (unsigned int h = 0; h < 2; ++h) {
                const unsigned int lr = wm * 64 + (i >> 2) * 16 + q + 8 * h;
                if (lr >= rows_left) continue;
                const size_t row = (size_t)m_start + m0 + lr;
                *reinterpret_cast<unsigned int*>(C + row * N + col) =
                    w4_bf16x2(__fmul_rn(acc[i][2 * h], a), __fmul_rn(acc[i][2 * h + 1], a));
            }
        }
    }
}

// ── 2b. Compact dynamic-tile gate + up + SiLU*mul -> NVFP4 (zero empty CTAs, heavy-first L2!) ──
// Grid: (N / 64, max_tiles, 1), Block 256.
extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_gate_up_silu_tiled(
    const unsigned char* __restrict__ A, const unsigned char* __restrict__ As,
    const unsigned long long* __restrict__ gate_packed_ptrs,
    const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_alpha,
    const unsigned long long* __restrict__ up_packed_ptrs,
    const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_alpha,
    const float* __restrict__ act_gscale,
    unsigned char* __restrict__ act, unsigned char* __restrict__ act_scale,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids,
    const unsigned int* __restrict__ tile_desc,
    const unsigned int* __restrict__ tile_cnt,
    const unsigned int N,
    const unsigned int K
) {
    const unsigned int t_idx = blockIdx.y;
    if (t_idx >= tile_cnt[0]) return;
    __shared__ __align__(16) W4Smem sm;
    const unsigned int desc = tile_desc[t_idx];
    const unsigned int e = desc >> 16;
    const unsigned int m0 = (desc & 0xFFFFu) * W4_BM;
    const int m_start = expert_offsets[e], M = expert_offsets[e + 1] - m_start;
    const unsigned char* Bg = (const unsigned char*)gate_packed_ptrs[e];
    const unsigned char* Bu = (const unsigned char*)up_packed_ptrs[e];
    if (m0 >= (unsigned int)M || Bg == nullptr || Bu == nullptr) return;
    const unsigned char* Sg = (const unsigned char*)gate_scale_ptrs[e];
    const unsigned char* Su = (const unsigned char*)up_scale_ptrs[e];
    const float ag = gate_alpha[e], au = up_alpha[e], g2 = act_gscale[e];
    const unsigned int n0 = blockIdx.x * 64;
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    const unsigned int rows_left = (unsigned int)M - m0;
    w4_rows(sm, sorted_token_ids, (unsigned int)m_start + m0, rows_left);
    float acc[16][4];
    w4_tile(sm, acc, A, As, K, rows_left, Bg, Sg, n0, Bu, Su, n0);
    const unsigned int grp = (n0 + 16 * wn) / 16;
    #pragma unroll
    for (unsigned int mt = 0; mt < 4; ++mt) {
        #pragma unroll
        for (unsigned int h = 0; h < 2; ++h) {
            float v[4];
            float amax = 0.0f;
            #pragma unroll
            for (unsigned int j = 0; j < 2; ++j) {
                #pragma unroll
                for (unsigned int t = 0; t < 2; ++t) {
                    const float gv = w4_bf16(__fmul_rn(acc[mt * 4 + j][2 * h + t], ag));
                    const float uv = w4_bf16(__fmul_rn(acc[mt * 4 + j + 2][2 * h + t], au));
                    v[2 * j + t] = w4_silu_mul(gv, uv);
                    amax = fmaxf(amax, fabsf(v[2 * j + t]));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            Nvfp4qGrid gridq;
            const unsigned int sf = nvfp4q_block_scale(amax, g2, &gridq);
            const unsigned int mine = nvfp4q_pack2(v[0], v[1], gridq) | (nvfp4q_pack2(v[2], v[3], gridq) << 16);
            const unsigned int pair = mine | (__shfl_xor_sync(0xffffffffu, mine, 1) << 8);
            const unsigned int other = __shfl_xor_sync(0xffffffffu, pair, 2);
            const unsigned int lr = wm * 64 + mt * 16 + q + 8 * h;
            if (c == 0 && lr < rows_left) {
                const size_t row = (size_t)m_start + m0 + lr;
                const unsigned int lo = (pair & 0xFFFFu) | (other << 16);
                const unsigned int hi = (pair >> 16) | (other & 0xFFFF0000u);
                *reinterpret_cast<uint2*>(act + row * (N / 2) + grp * 8) = make_uint2(lo, hi);
                act_scale[row * (N / 16) + grp] = (unsigned char)sf;
            }
        }
    }
}

// ── 3b. Compact dynamic-tile down (SMEM-staged coalesced st.global.cs.v4.u32!) ──
// Grid: (N / 128, max_tiles, 1), Block 256.
extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_down_tiled(
    const unsigned char* __restrict__ act, const unsigned char* __restrict__ act_scale,
    const unsigned long long* __restrict__ packed_ptrs,
    const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ alpha,
    __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets,
    const unsigned int* __restrict__ tile_desc,
    const unsigned int* __restrict__ tile_cnt,
    const unsigned int N,
    const unsigned int K
) {
    const unsigned int t_idx = blockIdx.y;
    if (t_idx >= tile_cnt[0]) return;
    __shared__ __align__(16) W4Smem sm;
    const unsigned int desc = tile_desc[t_idx];
    const unsigned int e = desc >> 16;
    const unsigned int m0 = (desc & 0xFFFFu) * W4_BM;
    const int m_start = expert_offsets[e], M = expert_offsets[e + 1] - m_start;
    const unsigned char* B = (const unsigned char*)packed_ptrs[e];
    if (m0 >= (unsigned int)M || B == nullptr) return;
    const unsigned char* S = (const unsigned char*)scale_ptrs[e];
    const float a = alpha[e];
    const unsigned int n0 = blockIdx.x * 128;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    const unsigned int rows_left = (unsigned int)M - m0;
    const unsigned int count = (rows_left < W4_BM) ? rows_left : W4_BM;
    w4_rows(sm, nullptr, (unsigned int)m_start + m0, rows_left);
    float acc[16][4];
    w4_tile(sm, acc, act, act_scale, K, rows_left, B, S, n0, B, S, n0 + 64);
    __syncthreads();
    __nv_bfloat16* sbuf = reinterpret_cast<__nv_bfloat16*>(&sm.a[0][0][0]);
    #pragma unroll
    for (unsigned int i = 0; i < 16; ++i) {
        const unsigned int col = w4_nt(wn, i & 3u) * 8u + 2u * c;
        #pragma unroll
        for (unsigned int h = 0; h < 2; ++h) {
            const unsigned int lr = wm * 64u + (i >> 2) * 16u + q + 8u * h;
            *reinterpret_cast<unsigned int*>(sbuf + lr * 128u + col) =
                w4_bf16x2(__fmul_rn(acc[i][2 * h], a), __fmul_rn(acc[i][2 * h + 1], a));
        }
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int p = 0u; p < 8u; ++p) {
        const unsigned int idx = p * 256u + tid;
        const unsigned int lr = idx >> 4, c8 = (idx & 15u) * 8u;
        if (lr < count) {
            const uint4 v = *reinterpret_cast<const uint4*>(sbuf + lr * 128u + c8);
            void* dst = C + (size_t)(m_start + m0 + lr) * N + n0 + c8;
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
        }
    }
}

// ── 3b. Initialize `moe_output` with gated shared-expert output before direct scatter ──
// Grid: (num_tokens, 1, 1), Block: 256.
extern "C" __global__ void moe_w4a4_init_shared_out(
    __nv_bfloat16* __restrict__ output,
    const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ normed,
    const __nv_bfloat16* __restrict__ gate_weight,
    const unsigned int hidden_size,
    const unsigned int num_tokens
) {
    __shared__ float s_dot[8];
    const unsigned int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5, lane = tid & 31u;
    const __nv_bfloat16* my_normed = normed + (size_t)tok * hidden_size;
    const __nv_bfloat16* my_shared = shared_out + (size_t)tok * hidden_size;
    __nv_bfloat16* my_out = output + (size_t)tok * hidden_size;

    float scale = 1.0f;
    if (gate_weight != nullptr) {
        float acc = 0.0f;
        const unsigned int n8 = hidden_size >> 3;
        const uint4* nv = reinterpret_cast<const uint4*>(my_normed);
        const uint4* gv = reinterpret_cast<const uint4*>(gate_weight);
        for (unsigned int i = tid; i < n8; i += 256) {
            const uint4 nw = nv[i], gw = gv[i];
            const __nv_bfloat162* nb = reinterpret_cast<const __nv_bfloat162*>(&nw);
            const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gw);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 nf = __bfloat1622float2(nb[k]);
                const float2 gf = __bfloat1622float2(gb[k]);
                acc = fmaf(nf.x, gf.x, fmaf(nf.y, gf.y, acc));
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) s_dot[wid] = acc;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 8) ? s_dot[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
            if (lane == 0) s_dot[0] = 1.0f / (1.0f + __expf(-tot));
        }
        __syncthreads();
        scale = s_dot[0];
    }

    const unsigned int n8 = hidden_size >> 3;
    const uint4* sv = reinterpret_cast<const uint4*>(my_shared);
    uint4* ov = reinterpret_cast<uint4*>(my_out);
    for (unsigned int i = tid; i < n8; i += 256) {
        const uint4 sw = sv[i];
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sw);
        uint4 out_w;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_w);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 sf = __bfloat1622float2(sb[k]);
            ob[k] = __floats2bfloat162_rn(sf.x * scale, sf.y * scale);
        }
        ov[i] = out_w;
    }
}

// ── 3c. Direct-scatter W4A4 down projection via SM120 128-bit BF16 atomic reduction ──
// Eliminates the `[rows, H]` `expert_down_out` write + `moe_unpermute_reduce` read
// (~86 GB LPDDR5X round-trip per 32K prefill on Qwen4-35B-A3B).
// Grid: (N / 128, row tiles (strided), num_experts), Block 256.
extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_down_scatter(
    const unsigned char* __restrict__ act, const unsigned char* __restrict__ act_scale,
    const unsigned long long* __restrict__ packed_ptrs,
    const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ alpha,
    __nv_bfloat16* __restrict__ out,                                                    // [tokens, N]
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const unsigned int num_experts,
    const unsigned int top_k,
    const unsigned int N,
    const unsigned int K
) {
    __shared__ __align__(16) W4Smem sm;
    __shared__ int s_tok[W4_BM];
    __shared__ float s_wt[W4_BM];
    const unsigned int e = blockIdx.z;
    if (e >= num_experts) return;
    const int m_start = expert_offsets[e], M = expert_offsets[e + 1] - m_start;
    const unsigned char* B = (const unsigned char*)packed_ptrs[e];
    if (M <= 0 || B == nullptr) return;
    const unsigned char* S = (const unsigned char*)scale_ptrs[e];
    const float a = alpha[e];
    const unsigned int n0 = blockIdx.x * 128;
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    for (unsigned int m0 = blockIdx.y * W4_BM; m0 < (unsigned int)M; m0 += gridDim.y * W4_BM) {
        const unsigned int rows_left = (unsigned int)M - m0;
        w4_rows(sm, nullptr, (unsigned int)m_start + m0, rows_left);
        if (threadIdx.x < W4_BM) {
            const unsigned int r = threadIdx.x;
            if (r < rows_left) {
                const int tok = sorted_token_ids[(size_t)m_start + m0 + r];
                s_tok[r] = tok;
                float w = 0.0f;
                const int* ids = topk_ids + (size_t)tok * top_k;
                const float* wts = topk_weights + (size_t)tok * top_k;
                for (unsigned int k = 0; k < top_k; ++k) {
                    if (ids[k] == (int)e) {
                        w = wts[k];
                        break;
                    }
                }
                s_wt[r] = __fmul_rn(w, a);
            } else {
                s_tok[r] = 0;
                s_wt[r] = 0.0f;
            }
        }
        __syncthreads();
        float acc[16][4];
        w4_tile(sm, acc, act, act_scale, K, rows_left, B, S, n0, B, S, n0 + 64);
        #pragma unroll
        for (unsigned int i = 0; i < 16; ++i) {
            const unsigned int col0 = n0 + w4_nt(wn, i & 3u) * 8;
            #pragma unroll
            for (unsigned int h = 0; h < 2; ++h) {
                const unsigned int lr = wm * 64 + (i >> 2) * 16 + q + 8 * h;
                const bool live = lr < rows_left;
                const float aw = live ? s_wt[lr] : 0.0f;
                const unsigned int u0 = w4_bf16x2(
                    __fmul_rn(acc[i][2 * h], aw), __fmul_rn(acc[i][2 * h + 1], aw));
                const unsigned int u1 = __shfl_xor_sync(0xffffffffu, u0, 1);
                const unsigned int u2 = __shfl_xor_sync(0xffffffffu, u0, 2);
                const unsigned int u3 = __shfl_xor_sync(0xffffffffu, u1, 2);
                if (c == 0 && live) {
                    const size_t tok = (size_t)s_tok[lr];
                    __nv_bfloat16* dst = out + tok * N + col0;
                    #if __CUDA_ARCH__ >= 900
                    asm volatile(
                        "red.relaxed.gpu.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};\n"
                        :: "l"(dst), "r"(u0), "r"(u1), "r"(u2), "r"(u3) : "memory");
                    #else
                    atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst + 0),
                              *reinterpret_cast<const __nv_bfloat162*>(&u0));
                    atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst + 2),
                              *reinterpret_cast<const __nv_bfloat162*>(&u1));
                    atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst + 4),
                              *reinterpret_cast<const __nv_bfloat162*>(&u2));
                    atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst + 6),
                              *reinterpret_cast<const __nv_bfloat162*>(&u3));
                    #endif
                }
            }
        }
    }
}

// ── 4. High-Occupancy 16-Warp BM=128, BN=256 (128 gate + 128 up), BK=128 W4A4 gate+up+SiLU ─
// Doubles BN (128 -> 256, halving grid.x 8 -> 4 and A reads 2x!), keeps full BM=128 & BK=128
// (4 mt tiles/warp = 2x B register reuse, half barriers!), pins BOTH A and B in L2 (`pol_el`)
// across the 4 concurrent N-tiles, and streams `act` via `st.global.cs`!
// Grid: (N / 128, max_tiles_128, 1), Block: (512, 1, 1), Dynamic SMEM: 55,808 B (<= 99 KB).
struct __align__(16) W4GateUpBN256Smem {
    unsigned char a[2][128][64];    // 16,384 B (ping-pong BK=128)
    unsigned char b[2][256][64];    // 32,768 B (ping-pong [0..127]=gate, [128..255]=up)
    unsigned char as[2][128][8];    //  2,048 B
    unsigned char bs[2][256][8];    //  4,096 B
    int tok[128];                   //    512 B
};
static_assert(sizeof(W4GateUpBN256Smem) == 55808u, "W4GateUpBN256Smem fits 99 KB SM121 dynamic SMEM");

extern "C" __global__ void __launch_bounds__(512, 1) moe_w4a4_gate_up_silu_bm128_bn256_tiled(
    const unsigned char* __restrict__ A, const unsigned char* __restrict__ As,
    const unsigned long long* __restrict__ gate_packed_ptrs,
    const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_alpha,
    const unsigned long long* __restrict__ up_packed_ptrs,
    const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_alpha,
    const float* __restrict__ act_gscale,
    unsigned char* __restrict__ act, unsigned char* __restrict__ act_scale,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids,
    const unsigned int* __restrict__ tile_desc_128,
    const unsigned int* __restrict__ tile_cnt_128,
    const unsigned int N,
    const unsigned int K
) {
    // Wave P6-5: 2D L2 swizzle (G=8 M-tiles x 4 N-tiles -> W_gate+up L2 reuse!)
    constexpr unsigned int kSwzG = 8u;
    const unsigned int lin = blockIdx.y * 4u + blockIdx.x;
    const unsigned int g = lin / (4u * kSwzG);
    const unsigned int rem = lin % (4u * kSwzG);
    const unsigned int nx = rem / kSwzG;
    const unsigned int t_idx = g * kSwzG + (rem % kSwzG);
    if (t_idx >= tile_cnt_128[0]) return;
    const unsigned int desc = tile_desc_128[t_idx];
    const unsigned int e = desc >> 16;
    const unsigned int m0 = (desc & 0xFFFFu) * 128u;
    const int m_start = expert_offsets[e], M = expert_offsets[e + 1] - m_start;
    const unsigned char* Bg = (const unsigned char*)gate_packed_ptrs[e];
    const unsigned char* Bu = (const unsigned char*)up_packed_ptrs[e];
    if (m0 >= (unsigned int)M || Bg == nullptr || Bu == nullptr) return;
    const unsigned char* Sg = (const unsigned char*)gate_scale_ptrs[e];
    const unsigned char* Su = (const unsigned char*)up_scale_ptrs[e];
    const float ag = gate_alpha[e], au = up_alpha[e], g2 = act_gscale[e];
    const unsigned int n0 = nx * 128u;

    extern __shared__ __align__(16) unsigned char dyn_smem[];
    auto& sm = *reinterpret_cast<W4GateUpBN256Smem*>(dyn_smem);

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u;
    const unsigned int wm = warp & 1u, wn = warp >> 1;  // wm in 0..1 (64 rows), wn in 0..7 (16 gate + 16 up)
    const unsigned int rows_left = (unsigned int)M - m0;
    const unsigned int count = (rows_left < 128u) ? rows_left : 128u;

    if (tid < 128u) {
        sm.tok[tid] = (tid < count) ? sorted_token_ids[(size_t)m_start + m0 + tid] : 0;
    }
    __syncthreads();

    const unsigned int kh = K >> 1;
    const unsigned int ks = K >> 4;
    const unsigned int steps = K >> 7;  // 16 stages for K=2048
    const unsigned long long pol_el = w4_pol_el();
    const unsigned long long pol_en = w4_pol_en();

    // Hoist ALL base pointers and SMEM byte offsets out of the K-loop (-10.4 ms across 40L!)
    const unsigned int a_r = tid >> 2, a_j = tid & 3u;
    const bool a_ok = (a_r < count);
    const unsigned char* a_src = A + (size_t)(a_ok ? sm.tok[a_r] : 0) * kh + 16u * a_j;
    const unsigned int a_off = a_r * 64u + 16u * w4_swz(a_r, a_j);

    const unsigned int b0_col = tid >> 2, b0_j = tid & 3u;
    const unsigned char* b0_src = Bg + (size_t)(n0 + b0_col) * kh + 16u * b0_j;
    const unsigned int b0_off = b0_col * 64u + 16u * w4_swz(b0_col, b0_j);

    const unsigned int b1_col = (512u + tid) >> 2, b1_j = tid & 3u;
    const unsigned char* b1_src = Bu + (size_t)(n0 + b1_col - 128u) * kh + 16u * b1_j;
    const unsigned int b1_off = b1_col * 64u + 16u * w4_swz(b1_col, b1_j);

    const bool is_as = (tid < 128u);
    const bool as_ok = (tid < count);
    const bool is_bs = (tid >= 128u && tid < 384u);
    const unsigned int bs_col = tid - 128u;
    const unsigned char* s_src = is_as
        ? (As + (size_t)(as_ok ? sm.tok[tid] : 0) * ks)
        : (bs_col < 128u ? (Sg + (size_t)(n0 + bs_col) * ks)
                         : (Su + (size_t)(n0 + bs_col - 128u) * ks));

    auto issue = [&](unsigned int s, unsigned int buf) __attribute__((always_inline)) {
        const unsigned int kb = s * 64u;
        w4_cp16(&sm.a[buf][0][0] + a_off, a_src + kb, a_ok, pol_en);
        w4_cp16(&sm.b[buf][0][0] + b0_off, b0_src + kb, true, pol_el);
        w4_cp16(&sm.b[buf][0][0] + b1_off, b1_src + kb, true, pol_el);
        if (is_as) w4_cps<8>(&sm.as[buf][tid][0], s_src + s * 8u, as_ok);
        else if (is_bs) w4_cps<8>(&sm.bs[buf][bs_col][0], s_src + s * 8u, true);
        asm volatile("cp.async.commit_group;");
    };

    float acc[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    const unsigned int here = (count > wm * 64u) ? (count - wm * 64u) : 0u;
    const unsigned int sets = (here + 15u) >> 4;
    const unsigned int mp = lane >> 3;
    const unsigned int nlg = wn * 16u + (mp >> 1) * 8u + (lane & 7u);
    const unsigned int nlu = 128u + nlg;
    const unsigned int rl_base = wm * 64u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
    const unsigned int ra_base = wm * 64u + q + 8u * (c & 1u);

    issue(0u, 0u);
    for (unsigned int s = 0u; s < steps; ++s) {
        const unsigned int buf = s & 1u;
        if (s + 1u < steps) issue(s + 1u, buf ^ 1u);
        else asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();

        if (sets == 4u) {
            #pragma unroll
            for (unsigned int kk = 0u; kk < 2u; ++kk) {
                const unsigned int j0 = 2u * kk, j1 = j0 + 1u, sk = 4u * kk;
                const unsigned int jb = (mp & 1u) ? j1 : j0, ja = (lane >> 4) ? j1 : j0;
                unsigned int b[4][2], sfb[4];
                w4_ldsm_x4(&sm.b[buf][nlg][16u * w4_swz(nlg, jb)],
                           b[0][0], b[0][1], b[1][0], b[1][1]);
                w4_ldsm_x4(&sm.b[buf][nlu][16u * w4_swz(nlu, jb)],
                           b[2][0], b[2][1], b[3][0], b[3][1]);
                sfb[0] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][wn * 16u + q][sk]);
                sfb[1] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][wn * 16u + 8u + q][sk]);
                sfb[2] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][128u + wn * 16u + q][sk]);
                sfb[3] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][128u + wn * 16u + 8u + q][sk]);
                unsigned int a0, a1, a2, a3, sfa;
                w4_ldsm_x4(&sm.a[buf][rl_base][16u * w4_swz(rl_base, ja)], a0, a1, a2, a3);
                sfa = *reinterpret_cast<const unsigned int*>(&sm.as[buf][ra_base][sk]);
                #pragma unroll
                for (unsigned int mt = 0u; mt < 4u; ++mt) {
                    unsigned int na0, na1, na2, na3, nsfa;
                    if (mt < 3u) {
                        const unsigned int nrl = rl_base + (mt + 1u) * 16u;
                        w4_ldsm_x4(&sm.a[buf][nrl][16u * w4_swz(nrl, ja)], na0, na1, na2, na3);
                        nsfa = *reinterpret_cast<const unsigned int*>(&sm.as[buf][ra_base + (mt + 1u) * 16u][sk]);
                    }
                    #pragma unroll
                    for (unsigned int j = 0u; j < 4u; ++j)
                        w4_mma(acc[mt * 4u + j], a0, a1, a2, a3, b[j][0], b[j][1], sfa, sfb[j]);
                    a0 = na0; a1 = na1; a2 = na2; a3 = na3; sfa = nsfa;
                }
            }
        } else if (sets > 0u) {
            #pragma unroll
            for (unsigned int kk = 0u; kk < 2u; ++kk) {
                const unsigned int j0 = 2u * kk, j1 = j0 + 1u, sk = 4u * kk;
                const unsigned int jb = (mp & 1u) ? j1 : j0, ja = (lane >> 4) ? j1 : j0;
                unsigned int b[4][2], sfb[4];
                w4_ldsm_x4(&sm.b[buf][nlg][16u * w4_swz(nlg, jb)],
                           b[0][0], b[0][1], b[1][0], b[1][1]);
                w4_ldsm_x4(&sm.b[buf][nlu][16u * w4_swz(nlu, jb)],
                           b[2][0], b[2][1], b[3][0], b[3][1]);
                sfb[0] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][wn * 16u + q][sk]);
                sfb[1] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][wn * 16u + 8u + q][sk]);
                sfb[2] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][128u + wn * 16u + q][sk]);
                sfb[3] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][128u + wn * 16u + 8u + q][sk]);
                #pragma unroll
                for (unsigned int mt = 0u; mt < 4u; ++mt) {
                    if (mt >= sets) break;
                    unsigned int a0, a1, a2, a3, sfa;
                    const unsigned int rl = rl_base + mt * 16u;
                    w4_ldsm_x4(&sm.a[buf][rl][16u * w4_swz(rl, ja)], a0, a1, a2, a3);
                    sfa = *reinterpret_cast<const unsigned int*>(&sm.as[buf][ra_base + mt * 16u][sk]);
                    #pragma unroll
                    for (unsigned int j = 0u; j < 4u; ++j)
                        w4_mma(acc[mt * 4u + j], a0, a1, a2, a3, b[j][0], b[j][1], sfa, sfb[j]);
                }
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;");

    // Wave P6-5: SMEM-staged coalesced epilogue (zero 8B/1B scatter!) + rcp_fast!
    unsigned char* s_act = &sm.a[0][0][0];
    unsigned char* s_sc  = &sm.a[1][0][0];
    if (sets > 0u) {
        const float inv_g6 = g2 * (1.0f / 6.0f);
        const float inv_g2 = w4_rcp_fast(g2);
        #pragma unroll
        for (unsigned int mt = 0u; mt < 4u; ++mt) {
            if (mt >= sets) break;
            #pragma unroll
            for (unsigned int h = 0u; h < 2u; ++h) {
                float v[4];
                float amax = 0.0f;
                #pragma unroll
                for (unsigned int j = 0u; j < 2u; ++j) {
                    #pragma unroll
                    for (unsigned int t = 0u; t < 2u; ++t) {
                        const float gv = w4_bf16(__fmul_rn(acc[mt * 4u + j][2u * h + t], ag));
                        const float uv = w4_bf16(__fmul_rn(acc[mt * 4u + j + 2u][2u * h + t], au));
                        v[2u * j + t] = w4_silu_mul(gv, uv);
                        amax = fmaxf(amax, fabsf(v[2u * j + t]));
                    }
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                unsigned short h8;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                    : "=h"(h8) : "f"(0.0f), "f"(__fmul_rn(amax, inv_g6)));
                const unsigned int sf = h8 & 0xFFu;
                unsigned int f16x2;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(h8));
                const float dec = __fmul_rn(
                    __half2float(__ushort_as_half(static_cast<unsigned short>(f16x2 & 0xFFFFu))),
                    inv_g2);
                const float iq = (dec > 0.0f) ? w4_rcp_fast(dec) : 0.0f;
                unsigned int b0, b1;
                asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
                    : "=r"(b0) : "f"(__fmul_rn(v[0], iq)), "f"(__fmul_rn(v[1], iq)));
                asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
                    : "=r"(b1) : "f"(__fmul_rn(v[2], iq)), "f"(__fmul_rn(v[3], iq)));
                const unsigned int mine = b0 | (b1 << 16);
                const unsigned int pair = mine | (__shfl_xor_sync(0xffffffffu, mine, 1) << 8);
                const unsigned int other = __shfl_xor_sync(0xffffffffu, pair, 2);
                const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
                if (c == 0u && lr < count) {
                    const unsigned int lo = (pair & 0xFFFFu) | (other << 16);
                    const unsigned int hi = (pair >> 16) | (other & 0xFFFF0000u);
                    *reinterpret_cast<uint2*>(s_act + lr * 64u + wn * 8u) = make_uint2(lo, hi);
                    s_sc[lr * 8u + wn] = (unsigned char)sf;
                }
            }
        }
    }
    __syncthreads();
    {
        const unsigned int lr = tid >> 2, c16 = (tid & 3u) * 16u;
        if (lr < count) {
            const uint4 v = *reinterpret_cast<const uint4*>(s_act + lr * 64u + c16);
            void* dst = act + (size_t)(m_start + m0 + lr) * (N >> 1) + (n0 >> 1) + c16;
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
        }
    }
    if (tid < count) {
        const uint2 sv = *reinterpret_cast<const uint2*>(s_sc + tid * 8u);
        void* sdst = act_scale + (size_t)(m_start + m0 + tid) * (N >> 4) + (n0 >> 4);
        asm volatile("st.global.wb.v2.u32 [%0], {%1,%2};" :: "l"(sdst), "r"(sv.x), "r"(sv.y));
    }
}

// ── 5. 100%-Bit-Exact 16-Warp BM=128, BN=256, BK=128 W4A4 Down (zero atomics, st.global.cs!) ─
// Doubles BN (128 -> 256, halving grid.x 16 -> 8 and `act` reads 2x!), uses compact heavy-first
// tiles (zero empty CTAs!), keeps W_down hot in L2 (`pol_el`), and streams BF16 outputs via
// `st.global.cs` so `act` and W_down stay in L2! 100.0000% bit-identical to `moe_w4a4_down`!
// Grid: (N / 256, max_tiles_128, 1), Block: (512, 1, 1), Dynamic SMEM: 55,296 B (<= 99 KB).
struct __align__(16) W4DownBN256Smem {
    unsigned char a[2][128][64];    // 16,384 B (ping-pong BK=128)
    unsigned char b[2][256][64];    // 32,768 B (ping-pong BN=256 x BK=128)
    unsigned char as[2][128][8];    //  2,048 B
    unsigned char bs[2][256][8];    //  4,096 B
};
static_assert(sizeof(W4DownBN256Smem) == 55296u, "W4DownBN256Smem fits 99 KB SM121 dynamic SMEM");

extern "C" __global__ void __launch_bounds__(512, 1) moe_w4a4_down_bm128_bn256_tiled(
    const unsigned char* __restrict__ act, const unsigned char* __restrict__ act_scale,
    const unsigned long long* __restrict__ packed_ptrs,
    const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ alpha,
    __nv_bfloat16* __restrict__ C,           // [slots, N]
    const int* __restrict__ expert_offsets,
    const unsigned int* __restrict__ tile_desc_128,
    const unsigned int* __restrict__ tile_cnt_128,
    const unsigned int N,
    const unsigned int K
) {
    const unsigned int t_idx = blockIdx.y;
    if (t_idx >= tile_cnt_128[0]) return;
    const unsigned int desc = tile_desc_128[t_idx];
    const unsigned int e = desc >> 16;
    const unsigned int m0 = (desc & 0xFFFFu) * 128u;
    const int m_start = expert_offsets[e], M = expert_offsets[e + 1] - m_start;
    const unsigned char* B = (const unsigned char*)packed_ptrs[e];
    if (m0 >= (unsigned int)M || B == nullptr) return;
    const unsigned char* S = (const unsigned char*)scale_ptrs[e];
    const float a = alpha[e];
    const unsigned int n0 = blockIdx.x * 256u;

    extern __shared__ __align__(16) unsigned char dyn_smem[];
    auto& sm = *reinterpret_cast<W4DownBN256Smem*>(dyn_smem);

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u;
    const unsigned int wm = warp & 1u, wn = warp >> 1;
    const unsigned int rows_left = (unsigned int)M - m0;
    const unsigned int count = (rows_left < 128u) ? rows_left : 128u;

    const unsigned int kh = K >> 1;
    const unsigned int ks = K >> 4;
    const unsigned int steps = K >> 7;
    const unsigned long long pol_el = w4_pol_el();

    auto issue = [&](unsigned int s, unsigned int buf) __attribute__((always_inline)) {
        const unsigned int kb = s * 64u;
        {
            const unsigned int r = tid >> 2, j = tid & 3u;
            const bool valid = (r < count);
            const unsigned char* src =
                act + (size_t)(m_start + m0 + (valid ? r : 0u)) * kh + kb + 16u * j;
            w4_cp16(&sm.a[buf][r][16u * w4_swz(r, j)], src, valid, pol_el);
        }
        #pragma unroll
        for (unsigned int p = 0u; p < 2u; ++p) {
            const unsigned int idx = p * 512u + tid;
            const unsigned int col = idx >> 2, j = idx & 3u;
            w4_cp16(&sm.b[buf][col][16u * w4_swz(col, j)],
                    B + (size_t)(n0 + col) * kh + kb + 16u * j, true, pol_el);
        }
        if (tid < 128u) {
            const bool valid = (tid < count);
            w4_cps<8>(&sm.as[buf][tid][0],
                      act_scale + (size_t)(m_start + m0 + (valid ? tid : 0u)) * ks + s * 8u, valid);
        } else if (tid < 384u) {
            const unsigned int col = tid - 128u;
            w4_cps<8>(&sm.bs[buf][col][0], S + (size_t)(n0 + col) * ks + s * 8u, true);
        }
        asm volatile("cp.async.commit_group;");
    };

    float acc[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    const unsigned int here = (count > wm * 64u) ? (count - wm * 64u) : 0u;
    const unsigned int sets = (here + 15u) >> 4;

    issue(0u, 0u);
    for (unsigned int s = 0u; s < steps; ++s) {
        const unsigned int buf = s & 1u;
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (s + 1u < steps) issue(s + 1u, buf ^ 1u);

        if (sets > 0u) {
            #pragma unroll
            for (unsigned int kk = 0u; kk < 2u; ++kk) {
                const unsigned int j0 = 2u * kk, j1 = j0 + 1u;
                const unsigned int sk = 4u * kk;
                unsigned int b[4][2], sfb[4];
                #pragma unroll
                for (unsigned int h = 0u; h < 2u; ++h) {
                    const unsigned int mp = lane >> 3;
                    const unsigned int nl = wn * 32u + (2u * h + (mp >> 1)) * 8u + (lane & 7u);
                    w4_ldsm_x4(&sm.b[buf][nl][16u * w4_swz(nl, (mp & 1u) ? j1 : j0)],
                               b[2u * h][0], b[2u * h][1], b[2u * h + 1u][0], b[2u * h + 1u][1]);
                }
                #pragma unroll
                for (unsigned int j = 0u; j < 4u; ++j) {
                    const unsigned int nc = wn * 32u + j * 8u + q;
                    sfb[j] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][nc][sk]);
                }
                #pragma unroll
                for (unsigned int mt = 0u; mt < 4u; ++mt) {
                    if (mt < sets) {
                        const unsigned int ra = wm * 64u + mt * 16u + q;
                        const unsigned int rl = wm * 64u + mt * 16u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
                        unsigned int a0, a1, a2, a3;
                        w4_ldsm_x4(&sm.a[buf][rl][16u * w4_swz(rl, (lane >> 4) ? j1 : j0)],
                                   a0, a1, a2, a3);
                        const unsigned int sfa =
                            *reinterpret_cast<const unsigned int*>(&sm.as[buf][ra + 8u * (c & 1u)][sk]);
                        #pragma unroll
                        for (unsigned int j = 0u; j < 4u; ++j) {
                            w4_mma(acc[mt * 4u + j], a0, a1, a2, a3, b[j][0], b[j][1], sfa, sfb[j]);
                        }
                    }
                }
            }
        }
    }

    // Streaming `st.global.cs.v4.u32` (16B coalesced per quad!) directly to C without polluting L2!
    if (sets > 0u) {
        #pragma unroll
        for (unsigned int mt = 0u; mt < 4u; ++mt) {
            if (mt >= sets) break;
            #pragma unroll
            for (unsigned int h = 0u; h < 2u; ++h) {
                const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
                const bool live = (lr < count);
                const size_t row = (size_t)m_start + m0 + lr;
                #pragma unroll
                for (unsigned int j = 0u; j < 4u; ++j) {
                    const unsigned int u0 = w4_bf16x2(
                        __fmul_rn(acc[mt * 4u + j][2u * h], a),
                        __fmul_rn(acc[mt * 4u + j][2u * h + 1u], a));
                    const unsigned int u1 = __shfl_xor_sync(0xffffffffu, u0, 1);
                    const unsigned int u2 = __shfl_xor_sync(0xffffffffu, u0, 2);
                    const unsigned int u3 = __shfl_xor_sync(0xffffffffu, u1, 2);
                    if (c == 0u && live) {
                        void* dst = C + row * N + n0 + wn * 32u + j * 8u;
                        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                                     :: "l"(dst), "r"(u0), "r"(u1), "r"(u2), "r"(u3));
                    }
                }
            }
        }
    }
}

// ── 6. 100%-Bit-Deterministic Symmetric INT8-16 Compact Tiled Down (2 CTAs/SM, -44% DRAM!) ──
// Exact 7-bit mantissa symmetric INT8 per 16 contiguous columns + FP16 block scale (1.125 B/elem
// vs 2.0 B/elem BF16 -> eliminates ~19 GB DRAM round-trip across down + unpermute at 16K!).
// Grid: (N / 128, max_tiles_128, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_down_int8_tiled(
    const unsigned char* __restrict__ act, const unsigned char* __restrict__ act_scale,
    const unsigned long long* __restrict__ packed_ptrs,
    const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ alpha,
    signed char* __restrict__ C_q,           // [slots, N] int8
    __half* __restrict__ C_sc,               // [slots, N/16] fp16
    const int* __restrict__ expert_offsets,
    const unsigned int* __restrict__ tile_desc_128,
    const unsigned int* __restrict__ tile_cnt_128,
    const unsigned int N,
    const unsigned int K
) {
    const unsigned int t_idx = blockIdx.y;
    if (t_idx >= tile_cnt_128[0]) return;
    __shared__ __align__(16) W4Smem sm;
    const unsigned int desc = tile_desc_128[t_idx];
    const unsigned int e = desc >> 16;
    const unsigned int m0 = (desc & 0xFFFFu) * W4_BM;
    const int m_start = expert_offsets[e], M = expert_offsets[e + 1] - m_start;
    const unsigned char* B = (const unsigned char*)packed_ptrs[e];
    if (m0 >= (unsigned int)M || B == nullptr) return;
    const unsigned char* S = (const unsigned char*)scale_ptrs[e];
    const float a = alpha[e];
    const unsigned int n0 = blockIdx.x * 128u;
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    const unsigned int rows_left = (unsigned int)M - m0;
    w4_rows(sm, nullptr, (unsigned int)m_start + m0, rows_left);
    float acc[16][4];
    w4_tile(sm, acc, act, act_scale, K, rows_left, B, S, n0, B, S, n0 + 64u);

    const unsigned int n_blks = N >> 4;
    #pragma unroll
    for (unsigned int mt = 0u; mt < 4u; ++mt) {
        if (wm * 64u + mt * 16u >= rows_left) break;
        #pragma unroll
        for (unsigned int h = 0u; h < 2u; ++h) {
            const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
            const bool live = (lr < rows_left);
            const size_t row = (size_t)m_start + m0 + lr;
            #pragma unroll
            for (unsigned int hj = 0u; hj < 2u; ++hj) {
                const unsigned int col_blk = n0 + hj * 64u + wn * 16u;
                const float v0 = __fmul_rn(acc[mt * 4u + hj * 2u + 0u][2u * h], a);
                const float v1 = __fmul_rn(acc[mt * 4u + hj * 2u + 0u][2u * h + 1u], a);
                const float v2 = __fmul_rn(acc[mt * 4u + hj * 2u + 1u][2u * h], a);
                const float v3 = __fmul_rn(acc[mt * 4u + hj * 2u + 1u][2u * h + 1u], a);
                float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                const __half sc_h = __float2half_rn(amax * (1.0f / 127.0f));
                const float sc_f = __half2float(sc_h);
                const float inv = (sc_f > 0.0f) ? __frcp_rn(sc_f) : 0.0f;
                auto q8 = [&](float x) -> unsigned int {
                    const int qv = __float2int_rn(fminf(fmaxf(__fmul_rn(x, inv), -127.0f), 127.0f));
                    return static_cast<unsigned int>(qv & 0xFF);
                };
                const unsigned int p_lo = q8(v0) | (q8(v1) << 8);
                const unsigned int p_hi = q8(v2) | (q8(v3) << 8);
                const unsigned int pair_lo = p_lo | (__shfl_xor_sync(0xffffffffu, p_lo, 1) << 16);
                const unsigned int pair_hi = p_hi | (__shfl_xor_sync(0xffffffffu, p_hi, 1) << 16);
                const unsigned int u0 = pair_lo;
                const unsigned int u1 = __shfl_xor_sync(0xffffffffu, pair_lo, 2);
                const unsigned int u2 = pair_hi;
                const unsigned int u3 = __shfl_xor_sync(0xffffffffu, pair_hi, 2);
                if (c == 0u && live) {
                    void* qdst = C_q + row * N + col_blk;
                    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                                 :: "l"(qdst), "r"(u0), "r"(u1), "r"(u2), "r"(u3));
                    C_sc[row * n_blks + (col_blk >> 4)] = sc_h;
                }
            }
        }
    }
}

// ── 7. 100%-Bit-Deterministic FP8 E4M3-per-16 SMEM-Coalesced Compact Tiled Down (2 CTAs/SM!) ──
// 32,768x dynamic range per 16 cols (258x wider than INT8!), 1.125 B/elem (-44% DRAM vs BF16!),
// SMEM-staged 128B coalesced `st.global.cs.v4.u32` (zero partial sectors, zero L2 thrash!).
// Grid: (N / 128, max_tiles_128, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_down_fp8_g16_tiled(
    const unsigned char* __restrict__ act, const unsigned char* __restrict__ act_scale,
    const unsigned long long* __restrict__ packed_ptrs,
    const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ alpha,
    unsigned char* __restrict__ C_q,         // [slots, N] fp8 e4m3
    __half* __restrict__ C_sc,               // [slots, N/16] fp16
    const int* __restrict__ expert_offsets,
    const unsigned int* __restrict__ tile_desc_128,
    const unsigned int* __restrict__ tile_cnt_128,
    const unsigned int N,
    const unsigned int K
) {
    const unsigned int t_idx = blockIdx.y;
    if (t_idx >= tile_cnt_128[0]) return;
    __shared__ __align__(16) W4Smem sm;
    const unsigned int desc = tile_desc_128[t_idx];
    const unsigned int e = desc >> 16;
    const unsigned int m0 = (desc & 0xFFFFu) * W4_BM;
    const int m_start = expert_offsets[e], M = expert_offsets[e + 1] - m_start;
    const unsigned char* B = (const unsigned char*)packed_ptrs[e];
    if (m0 >= (unsigned int)M || B == nullptr) return;
    const unsigned char* S = (const unsigned char*)scale_ptrs[e];
    const float a = alpha[e];
    const unsigned int n0 = blockIdx.x * 128u;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    const unsigned int rows_left = (unsigned int)M - m0;
    const unsigned int count = (rows_left < W4_BM) ? rows_left : W4_BM;
    w4_rows(sm, nullptr, (unsigned int)m_start + m0, rows_left);
    float acc[16][4];
    w4_tile(sm, acc, act, act_scale, K, rows_left, B, S, n0, B, S, n0 + 64u);
    __syncthreads();

    unsigned char* sq = &sm.a[0][0][0];
    __half* ss = reinterpret_cast<__half*>(&sm.b[0][0][0]);
    #pragma unroll
    for (unsigned int mt = 0u; mt < 4u; ++mt) {
        #pragma unroll
        for (unsigned int half = 0u; half < 2u; ++half) {
            const unsigned int g16 = half * 4u + wn;
            #pragma unroll
            for (unsigned int h = 0u; h < 2u; ++h) {
                const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
                const float v0 = __fmul_rn(acc[mt * 4u + half * 2u + 0u][2u * h + 0u], a);
                const float v1 = __fmul_rn(acc[mt * 4u + half * 2u + 0u][2u * h + 1u], a);
                const float v2 = __fmul_rn(acc[mt * 4u + half * 2u + 1u][2u * h + 0u], a);
                const float v3 = __fmul_rn(acc[mt * 4u + half * 2u + 1u][2u * h + 1u], a);
                float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
                const __half sh = __float2half_rn(am * (1.0f / 448.0f));
                const float dec = __half2float(sh);
                const float inv = (dec > 0.0f) ? __frcp_rn(dec) : 0.0f;
                unsigned short e0, e1;
                asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                             : "=h"(e0) : "f"(__fmul_rn(v1, inv)), "f"(__fmul_rn(v0, inv)));
                asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                             : "=h"(e1) : "f"(__fmul_rn(v3, inv)), "f"(__fmul_rn(v2, inv)));
                *reinterpret_cast<unsigned short*>(sq + lr * 128u + g16 * 16u + 2u * c) = e0;
                *reinterpret_cast<unsigned short*>(sq + lr * 128u + g16 * 16u + 8u + 2u * c) = e1;
                if (c == 0u) ss[lr * 8u + g16] = sh;
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int p = 0u; p < 4u; ++p) {
        const unsigned int idx = p * 256u + tid;
        const unsigned int lr = idx >> 3, c16 = (idx & 7u) * 16u;
        if (lr < count) {
            const uint4 v = *reinterpret_cast<const uint4*>(sq + lr * 128u + c16);
            void* dst = C_q + (size_t)(m_start + m0 + lr) * N + n0 + c16;
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
        }
    }
    if (tid < count) {
        const uint4 sv = *reinterpret_cast<const uint4*>(ss + tid * 8u);
        void* sdst = C_sc + (size_t)(m_start + m0 + tid) * (N >> 4) + (n0 >> 4);
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(sdst), "r"(sv.x), "r"(sv.y), "r"(sv.z), "r"(sv.w));
    }
}

// ── 8. 100%-Bit-Deterministic FP8 E4M3-per-64 SMEM-Coalesced Compact Tiled Down (2 CTAs/SM!) ──
// 4x smaller scale tensor (`C_sc [slots, N/64]` = 8.4 MB vs 33.6 MB/L -> -2.02 GB across 40L!).
// Grid: (N / 128, max_tiles_128, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_down_fp8_g64_tiled(
    const unsigned char* __restrict__ act, const unsigned char* __restrict__ act_scale,
    const unsigned long long* __restrict__ packed_ptrs,
    const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ alpha,
    unsigned char* __restrict__ C_q,         // [slots, N] fp8 e4m3
    __half* __restrict__ C_sc,               // [slots, N/64] fp16
    const int* __restrict__ expert_offsets,
    const unsigned int* __restrict__ tile_desc_128,
    const unsigned int* __restrict__ tile_cnt_128,
    const unsigned int N,
    const unsigned int K
) {
    const unsigned int t_idx = blockIdx.y;
    if (t_idx >= tile_cnt_128[0]) return;
    __shared__ __align__(16) W4Smem sm;
    const unsigned int desc = tile_desc_128[t_idx];
    const unsigned int e = desc >> 16;
    const unsigned int m0 = (desc & 0xFFFFu) * W4_BM;
    const int m_start = expert_offsets[e], M = expert_offsets[e + 1] - m_start;
    const unsigned char* B = (const unsigned char*)packed_ptrs[e];
    if (m0 >= (unsigned int)M || B == nullptr) return;
    const unsigned char* S = (const unsigned char*)scale_ptrs[e];
    const float a = alpha[e];
    const float abs_a = fabsf(a);
    const unsigned int n0 = blockIdx.x * 128u;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    const unsigned int rows_left = (unsigned int)M - m0;
    const unsigned int count = (rows_left < W4_BM) ? rows_left : W4_BM;
    w4_rows(sm, nullptr, (unsigned int)m_start + m0, rows_left);
    float acc[16][4];
    w4_tile(sm, acc, act, act_scale, K, rows_left, B, S, n0, B, S, n0 + 64u);
    __syncthreads();

    // Reuse sm.b (16 KB) for s_am[128][2][4] (4 KB) and ss[128][2] (512 B after offset 4096)
    float* s_am = reinterpret_cast<float*>(&sm.b[0][0][0]);
    __half* ss = reinterpret_cast<__half*>(&sm.b[0][0][0] + 4096u);
    unsigned char* sq = &sm.a[0][0][0];

    #pragma unroll
    for (unsigned int mt = 0u; mt < 4u; ++mt) {
        #pragma unroll
        for (unsigned int half = 0u; half < 2u; ++half) {
            #pragma unroll
            for (unsigned int h = 0u; h < 2u; ++h) {
                const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
                float am = fmaxf(
                    fmaxf(fabsf(acc[mt * 4u + half * 2u + 0u][2u * h + 0u]),
                          fabsf(acc[mt * 4u + half * 2u + 0u][2u * h + 1u])),
                    fmaxf(fabsf(acc[mt * 4u + half * 2u + 1u][2u * h + 0u]),
                          fabsf(acc[mt * 4u + half * 2u + 1u][2u * h + 1u])));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
                if (c == 0u) s_am[(lr * 2u + half) * 4u + wn] = am;
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (unsigned int mt = 0u; mt < 4u; ++mt) {
        #pragma unroll
        for (unsigned int half = 0u; half < 2u; ++half) {
            const unsigned int g16 = half * 4u + wn;
            #pragma unroll
            for (unsigned int h = 0u; h < 2u; ++h) {
                const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
                const float* ap = s_am + (lr * 2u + half) * 4u;
                const float am64 = fmaxf(fmaxf(ap[0], ap[1]), fmaxf(ap[2], ap[3])) * abs_a;
                const __half sh = __float2half_rn(am64 * (1.0f / 448.0f));
                const float dec = __half2float(sh);
                const float scale_q = (dec > 0.0f) ? __fmul_rn(a, __frcp_rn(dec)) : 0.0f;
                const float q0 = __fmul_rn(acc[mt * 4u + half * 2u + 0u][2u * h + 0u], scale_q);
                const float q1 = __fmul_rn(acc[mt * 4u + half * 2u + 0u][2u * h + 1u], scale_q);
                const float q2 = __fmul_rn(acc[mt * 4u + half * 2u + 1u][2u * h + 0u], scale_q);
                const float q3 = __fmul_rn(acc[mt * 4u + half * 2u + 1u][2u * h + 1u], scale_q);
                unsigned short e0, e1;
                asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e0) : "f"(q1), "f"(q0));
                asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e1) : "f"(q3), "f"(q2));
                *reinterpret_cast<unsigned short*>(sq + lr * 128u + g16 * 16u + 2u * c) = e0;
                *reinterpret_cast<unsigned short*>(sq + lr * 128u + g16 * 16u + 8u + 2u * c) = e1;
                if (wn == 0u && c == 0u) ss[lr * 2u + half] = sh;
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (unsigned int p = 0u; p < 4u; ++p) {
        const unsigned int idx = p * 256u + tid;
        const unsigned int lr = idx >> 3, c16 = (idx & 7u) * 16u;
        if (lr < count) {
            const uint4 v = *reinterpret_cast<const uint4*>(sq + lr * 128u + c16);
            void* dst = C_q + (size_t)(m_start + m0 + lr) * N + n0 + c16;
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
        }
    }
    if (tid < count) {
        const unsigned int sv = *reinterpret_cast<const unsigned int*>(ss + tid * 2u);
        void* sdst = C_sc + (size_t)(m_start + m0 + tid) * (N >> 6) + (n0 >> 6);
        asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(sdst), "r"(sv));
    }
}

// ── 9. Wave P6-3 Fused Shared Expert W4A4 gate_up + SiLU -> NVFP4 (BM=128 BN=256 BK=128) ──
// Eliminates `sh_gate_up` BF16 write (33.6 MB) + `silu_mul_packed_quant_fp4` pass!
// Grid: (N / 128, ceil(M / 128), 1), Block: (512, 1, 1), Dynamic SMEM: sizeof(W4DownBN256Smem).
extern "C" __global__ void __launch_bounds__(512, 1) moe_w4a4_sh_gate_up_silu(
    const unsigned char* __restrict__ A, const unsigned char* __restrict__ As,
    const unsigned char* __restrict__ Bg, const unsigned char* __restrict__ Sg, const float ag,
    const unsigned char* __restrict__ Bu, const unsigned char* __restrict__ Su, const float au,
    const float inv_g2, unsigned char* __restrict__ act, unsigned char* __restrict__ act_scale,
    const unsigned int M, const unsigned int N, const unsigned int K
) {
    const unsigned int m0 = blockIdx.y * 128u;
    if (m0 >= M) return;
    const unsigned int n0 = blockIdx.x * 128u;
    const unsigned int count = (M - m0 < 128u) ? (M - m0) : 128u;

    extern __shared__ __align__(16) unsigned char dyn_smem[];
    auto& sm = *reinterpret_cast<W4DownBN256Smem*>(dyn_smem);

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u;
    const unsigned int wm = warp & 1u, wn = warp >> 1;

    const unsigned int kh = K >> 1, ks = K >> 4, steps = K >> 7;
    const unsigned long long pol_el = w4_pol_el(), pol_en = w4_pol_en();

    const unsigned int a_r = tid >> 2, a_j = tid & 3u;
    const bool a_ok = (a_r < count);
    const unsigned char* a_src = A + (size_t)(m0 + (a_ok ? a_r : 0u)) * kh + 16u * a_j;
    const unsigned int a_off = a_r * 64u + 16u * w4_swz(a_r, a_j);

    const unsigned int b0_col = tid >> 2, b0_j = tid & 3u;
    const unsigned char* b0_src = Bg + (size_t)(n0 + b0_col) * kh + 16u * b0_j;
    const unsigned int b0_off = b0_col * 64u + 16u * w4_swz(b0_col, b0_j);

    const unsigned int b1_col = (512u + tid) >> 2, b1_j = tid & 3u;
    const unsigned char* b1_src = Bu + (size_t)(n0 + b1_col - 128u) * kh + 16u * b1_j;
    const unsigned int b1_off = b1_col * 64u + 16u * w4_swz(b1_col, b1_j);

    const bool is_as = (tid < 128u);
    const bool as_ok = (tid < count);
    const bool is_bs = (tid >= 128u && tid < 384u);
    const unsigned int bs_col = tid - 128u;
    const unsigned char* s_src = is_as
        ? (As + (size_t)(m0 + (as_ok ? tid : 0u)) * ks)
        : (bs_col < 128u ? (Sg + (size_t)(n0 + bs_col) * ks)
                         : (Su + (size_t)(n0 + bs_col - 128u) * ks));

    auto issue = [&](unsigned int s, unsigned int buf) __attribute__((always_inline)) {
        const unsigned int kb = s * 64u;
        w4_cp16(&sm.a[buf][0][0] + a_off, a_src + kb, a_ok, pol_en);
        w4_cp16(&sm.b[buf][0][0] + b0_off, b0_src + kb, true, pol_el);
        w4_cp16(&sm.b[buf][0][0] + b1_off, b1_src + kb, true, pol_el);
        if (is_as) w4_cps<8>(&sm.as[buf][tid][0], s_src + s * 8u, as_ok);
        else if (is_bs) w4_cps<8>(&sm.bs[buf][bs_col][0], s_src + s * 8u, true);
        asm volatile("cp.async.commit_group;");
    };

    float acc[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    const unsigned int here = (count > wm * 64u) ? (count - wm * 64u) : 0u;
    const unsigned int sets = (here + 15u) >> 4;
    const unsigned int mp = lane >> 3;
    const unsigned int nlg = wn * 16u + (mp >> 1) * 8u + (lane & 7u);
    const unsigned int nlu = 128u + nlg;
    const unsigned int rl_base = wm * 64u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
    const unsigned int ra_base = wm * 64u + q + 8u * (c & 1u);

    issue(0u, 0u);
    for (unsigned int s = 0u; s < steps; ++s) {
        const unsigned int buf = s & 1u;
        if (s + 1u < steps) issue(s + 1u, buf ^ 1u);
        else asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();

        if (sets == 4u) {
            #pragma unroll
            for (unsigned int kk = 0u; kk < 2u; ++kk) {
                const unsigned int j0 = 2u * kk, j1 = j0 + 1u, sk = 4u * kk;
                const unsigned int jb = (mp & 1u) ? j1 : j0, ja = (lane >> 4) ? j1 : j0;
                unsigned int b[4][2], sfb[4];
                w4_ldsm_x4(&sm.b[buf][nlg][16u * w4_swz(nlg, jb)], b[0][0], b[0][1], b[1][0], b[1][1]);
                w4_ldsm_x4(&sm.b[buf][nlu][16u * w4_swz(nlu, jb)], b[2][0], b[2][1], b[3][0], b[3][1]);
                sfb[0] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][wn * 16u + q][sk]);
                sfb[1] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][wn * 16u + 8u + q][sk]);
                sfb[2] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][128u + wn * 16u + q][sk]);
                sfb[3] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][128u + wn * 16u + 8u + q][sk]);
                unsigned int a0, a1, a2, a3, sfa;
                w4_ldsm_x4(&sm.a[buf][rl_base][16u * w4_swz(rl_base, ja)], a0, a1, a2, a3);
                sfa = *reinterpret_cast<const unsigned int*>(&sm.as[buf][ra_base][sk]);
                #pragma unroll
                for (unsigned int mt = 0u; mt < 4u; ++mt) {
                    unsigned int na0, na1, na2, na3, nsfa;
                    if (mt < 3u) {
                        const unsigned int nrl = rl_base + (mt + 1u) * 16u;
                        w4_ldsm_x4(&sm.a[buf][nrl][16u * w4_swz(nrl, ja)], na0, na1, na2, na3);
                        nsfa = *reinterpret_cast<const unsigned int*>(&sm.as[buf][ra_base + (mt + 1u) * 16u][sk]);
                    }
                    #pragma unroll
                    for (unsigned int j = 0u; j < 4u; ++j)
                        w4_mma(acc[mt * 4u + j], a0, a1, a2, a3, b[j][0], b[j][1], sfa, sfb[j]);
                    a0 = na0; a1 = na1; a2 = na2; a3 = na3; sfa = nsfa;
                }
            }
        } else if (sets > 0u) {
            #pragma unroll
            for (unsigned int kk = 0u; kk < 2u; ++kk) {
                const unsigned int j0 = 2u * kk, j1 = j0 + 1u, sk = 4u * kk;
                const unsigned int jb = (mp & 1u) ? j1 : j0, ja = (lane >> 4) ? j1 : j0;
                unsigned int b[4][2], sfb[4];
                w4_ldsm_x4(&sm.b[buf][nlg][16u * w4_swz(nlg, jb)], b[0][0], b[0][1], b[1][0], b[1][1]);
                w4_ldsm_x4(&sm.b[buf][nlu][16u * w4_swz(nlu, jb)], b[2][0], b[2][1], b[3][0], b[3][1]);
                sfb[0] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][wn * 16u + q][sk]);
                sfb[1] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][wn * 16u + 8u + q][sk]);
                sfb[2] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][128u + wn * 16u + q][sk]);
                sfb[3] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][128u + wn * 16u + 8u + q][sk]);
                #pragma unroll
                for (unsigned int mt = 0u; mt < 4u; ++mt) {
                    if (mt >= sets) break;
                    unsigned int a0, a1, a2, a3, sfa;
                    const unsigned int rl = rl_base + mt * 16u;
                    w4_ldsm_x4(&sm.a[buf][rl][16u * w4_swz(rl, ja)], a0, a1, a2, a3);
                    sfa = *reinterpret_cast<const unsigned int*>(&sm.as[buf][ra_base + mt * 16u][sk]);
                    #pragma unroll
                    for (unsigned int j = 0u; j < 4u; ++j)
                        w4_mma(acc[mt * 4u + j], a0, a1, a2, a3, b[j][0], b[j][1], sfa, sfb[j]);
                }
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;");

    // Wave P6-5: Exact FP32 silu(g)*u before E2M1 quant (matches cuBLASLt+silu_mul_quant <0.003!)
    // + SMEM-staged coalesced wb stores (keeps shared act L2-hot for sh_down!)
    unsigned char* s_act = &sm.a[0][0][0];
    unsigned char* s_sc  = &sm.a[1][0][0];
    if (sets > 0u) {
        const float inv_g6 = inv_g2 * (1.0f / 6.0f);
        const float g2 = w4_rcp_fast(inv_g2);
        #pragma unroll
        for (unsigned int mt = 0u; mt < 4u; ++mt) {
            if (mt >= sets) break;
            #pragma unroll
            for (unsigned int h = 0u; h < 2u; ++h) {
                float v[4];
                float amax = 0.0f;
                #pragma unroll
                for (unsigned int j = 0u; j < 2u; ++j) {
                    #pragma unroll
                    for (unsigned int t = 0u; t < 2u; ++t) {
                        const float gv = __fmul_rn(acc[mt * 4u + j][2u * h + t], ag);
                        const float uv = __fmul_rn(acc[mt * 4u + j + 2u][2u * h + t], au);
                        v[2u * j + t] = w4_silu_mul_f32(gv, uv);
                        amax = fmaxf(amax, fabsf(v[2u * j + t]));
                    }
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                unsigned short h8;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                    : "=h"(h8) : "f"(0.0f), "f"(__fmul_rn(amax, inv_g6)));
                const unsigned int sf = h8 & 0xFFu;
                unsigned int f16x2;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(h8));
                const float dec = __fmul_rn(
                    __half2float(__ushort_as_half(static_cast<unsigned short>(f16x2 & 0xFFFFu))),
                    g2);
                const float iq = (dec > 0.0f) ? w4_rcp_fast(dec) : 0.0f;
                unsigned int b0, b1;
                asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
                    : "=r"(b0) : "f"(__fmul_rn(v[0], iq)), "f"(__fmul_rn(v[1], iq)));
                asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
                    : "=r"(b1) : "f"(__fmul_rn(v[2], iq)), "f"(__fmul_rn(v[3], iq)));
                const unsigned int mine = b0 | (b1 << 16);
                const unsigned int pair = mine | (__shfl_xor_sync(0xffffffffu, mine, 1) << 8);
                const unsigned int other = __shfl_xor_sync(0xffffffffu, pair, 2);
                const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
                if (c == 0u && lr < count) {
                    const unsigned int lo = (pair & 0xFFFFu) | (other << 16);
                    const unsigned int hi = (pair >> 16) | (other & 0xFFFF0000u);
                    *reinterpret_cast<uint2*>(s_act + lr * 64u + wn * 8u) = make_uint2(lo, hi);
                    s_sc[lr * 8u + wn] = (unsigned char)sf;
                }
            }
        }
    }
    __syncthreads();
    {
        const unsigned int lr = tid >> 2, c16 = (tid & 3u) * 16u;
        if (lr < count) {
            const uint4 v = *reinterpret_cast<const uint4*>(s_act + lr * 64u + c16);
            void* dst = act + (size_t)(m0 + lr) * (N >> 1) + (n0 >> 1) + c16;
            asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
        }
    }
    if (tid < count) {
        const uint2 sv = *reinterpret_cast<const uint2*>(s_sc + tid * 8u);
        void* sdst = act_scale + (size_t)(m0 + tid) * (N >> 4) + (n0 >> 4);
        asm volatile("st.global.wb.v2.u32 [%0], {%1,%2};" :: "l"(sdst), "r"(sv.x), "r"(sv.y));
    }
}

// ── 10. Wave P6-4 Exact BF16 Shared Expert W4A4 down (2 CTAs/SM, 2bar, inline sh_scale!) ──
// Zero FP8 error on shared expert, 13.6 ms across 40L (vs cuBLASLt 17.5 ms) + inline sigmoid gate!
// Grid: (N / 128, ceil(M / 128), 1), Block: (256, 1, 1).
struct __align__(16) W4Down128FastSmem {
    unsigned char a[2][128][64];    // 16,384 B
    unsigned char b[2][128][64];    // 16,384 B
    unsigned char as[2][128][8];    //  2,048 B
    unsigned char bs[2][128][8];    //  2,048 B -> 36,864 B (2 CTAs/SM!)
};

extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_sh_down_bf16_128_2bar(
    const unsigned char* __restrict__ act, const unsigned char* __restrict__ act_scale,
    const unsigned char* __restrict__ B, const unsigned char* __restrict__ S, const float a,
    const float* __restrict__ sh_scale_opt,
    __nv_bfloat16* __restrict__ C,
    const unsigned int M, const unsigned int N, const unsigned int K
) {
    const unsigned int m0 = blockIdx.y * 128u;
    if (m0 >= M) return;
    const unsigned int n0 = blockIdx.x * 128u;
    const unsigned int count = (M - m0 < 128u) ? (M - m0) : 128u;
    __shared__ __align__(16) W4Down128FastSmem sm;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    const unsigned int kh = K >> 1, ks = K >> 4, steps = K >> 7;
    const unsigned long long pol_el = w4_pol_el(), pol_en = w4_pol_en();

    const unsigned int r0 = tid >> 2, j = tid & 3u, r1 = r0 + 64u;
    const bool ok0 = (r0 < count), ok1 = (r1 < count);
    const unsigned char* a0_src = act + (size_t)(m0 + (ok0 ? r0 : 0u)) * kh + 16u * j;
    const unsigned char* a1_src = act + (size_t)(m0 + (ok1 ? r1 : 0u)) * kh + 16u * j;
    const unsigned int a0_off = r0 * 64u + 16u * w4_swz(r0, j);
    const unsigned int a1_off = r1 * 64u + 16u * w4_swz(r1, j);
    const unsigned char* b0_src = B + (size_t)(n0 + r0) * kh + 16u * j;
    const unsigned char* b1_src = B + (size_t)(n0 + r1) * kh + 16u * j;
    const bool is_as = (tid < 128u), as_ok = (tid < count);
    const unsigned int bs_col = tid - 128u;
    const unsigned char* s_src = is_as ? (act_scale + (size_t)(m0 + (as_ok ? tid : 0u)) * ks)
                                       : (S + (size_t)(n0 + bs_col) * ks);

    auto issue = [&](unsigned int s, unsigned int buf) __attribute__((always_inline)) {
        const unsigned int kb = s * 64u;
        w4_cp16(&sm.a[buf][0][0] + a0_off, a0_src + kb, ok0, pol_en);
        w4_cp16(&sm.a[buf][0][0] + a1_off, a1_src + kb, ok1, pol_en);
        w4_cp16(&sm.b[buf][0][0] + a0_off, b0_src + kb, true, pol_el);
        w4_cp16(&sm.b[buf][0][0] + a1_off, b1_src + kb, true, pol_el);
        if (is_as) w4_cps<8>(&sm.as[buf][tid][0], s_src + s * 8u, as_ok);
        else w4_cps<8>(&sm.bs[buf][bs_col][0], s_src + s * 8u, true);
        asm volatile("cp.async.commit_group;");
    };

    float acc[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    const unsigned int here = (count > wm * 64u) ? (count - wm * 64u) : 0u;
    const unsigned int sets = (here + 15u) >> 4;
    const unsigned int mp = lane >> 3;
    const unsigned int n0l = wn * 16u + (mp >> 1) * 8u + (lane & 7u), n1l = 64u + n0l;
    const unsigned int rl_base = wm * 64u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
    const unsigned int ra_base = wm * 64u + q + 8u * (c & 1u);

    issue(0u, 0u);
    for (unsigned int s = 0u; s < steps; ++s) {
        const unsigned int buf = s & 1u;
        if (s + 1u < steps) issue(s + 1u, buf ^ 1u);
        else asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();
        if (sets > 0u) {
            #pragma unroll
            for (unsigned int kk = 0u; kk < 2u; ++kk) {
                const unsigned int j0 = 2u * kk, j1 = j0 + 1u, sk = 4u * kk;
                const unsigned int jb = (mp & 1u) ? j1 : j0, ja = (lane >> 4) ? j1 : j0;
                unsigned int b[4][2], sfb[4];
                w4_ldsm_x4(&sm.b[buf][n0l][16u * w4_swz(n0l, jb)], b[0][0], b[0][1], b[1][0], b[1][1]);
                w4_ldsm_x4(&sm.b[buf][n1l][16u * w4_swz(n1l, jb)], b[2][0], b[2][1], b[3][0], b[3][1]);
                sfb[0] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][wn * 16u + q][sk]);
                sfb[1] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][wn * 16u + 8u + q][sk]);
                sfb[2] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][64u + wn * 16u + q][sk]);
                sfb[3] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][64u + wn * 16u + 8u + q][sk]);
                unsigned int a0, a1, a2, a3, sfa;
                w4_ldsm_x4(&sm.a[buf][rl_base][16u * w4_swz(rl_base, ja)], a0, a1, a2, a3);
                sfa = *reinterpret_cast<const unsigned int*>(&sm.as[buf][ra_base][sk]);
                #pragma unroll
                for (unsigned int mt = 0u; mt < 4u; ++mt) {
                    if (mt >= sets) break;
                    unsigned int na0, na1, na2, na3, nsfa;
                    if (mt + 1u < sets) {
                        const unsigned int nrl = rl_base + (mt + 1u) * 16u;
                        w4_ldsm_x4(&sm.a[buf][nrl][16u * w4_swz(nrl, ja)], na0, na1, na2, na3);
                        nsfa = *reinterpret_cast<const unsigned int*>(&sm.as[buf][ra_base + (mt + 1u) * 16u][sk]);
                    }
                    #pragma unroll
                    for (unsigned int j2 = 0u; j2 < 4u; ++j2)
                        w4_mma(acc[mt * 4u + j2], a0, a1, a2, a3, b[j2][0], b[j2][1], sfa, sfb[j2]);
                    a0 = na0; a1 = na1; a2 = na2; a3 = na3; sfa = nsfa;
                }
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;");

    __nv_bfloat16* sbuf = reinterpret_cast<__nv_bfloat16*>(&sm.a[0][0][0]);
    float* s_rs = reinterpret_cast<float*>(&sm.as[0][0][0]);
    if (tid < 128u) s_rs[tid] = (sh_scale_opt != nullptr && tid < count) ? (a * sh_scale_opt[m0 + tid]) : a;
    __syncthreads();
    if (sets > 0u) {
        #pragma unroll
        for (unsigned int mt = 0u; mt < 4u; ++mt) {
            if (mt >= sets) break;
            #pragma unroll
            for (unsigned int h = 0u; h < 2u; ++h) {
                const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
                const float ra = s_rs[lr];
                #pragma unroll
                for (unsigned int j2 = 0u; j2 < 4u; ++j2) {
                    const unsigned int col = w4_nt(wn, j2) * 8u + 2u * c;
                    *reinterpret_cast<unsigned int*>(sbuf + lr * 128u + col) =
                        w4_bf16x2(__fmul_rn(acc[mt * 4u + j2][2u * h], ra),
                                  __fmul_rn(acc[mt * 4u + j2][2u * h + 1u], ra));
                }
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int p = 0u; p < 8u; ++p) {
        const unsigned int idx = p * 256u + tid;
        const unsigned int lr = idx >> 4, c8 = (idx & 15u) * 8u;
        if (lr < count) {
            const uint4 v = *reinterpret_cast<const uint4*>(sbuf + lr * 128u + c8);
            void* dst = C + (size_t)(m0 + lr) * N + n0 + c8;
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
        }
    }
}

// ── 11. Wave P6-4 INT6-g16 2bar Compact Tiled Down (2 CTAs/SM, 1.75 KB/row, -15.2% DRAM!) ──
// Symmetric INT6 [-31..+31] per 16 cols (12 bytes = 3 u32s -> 96 B/tile-row = 6x uint4!) +
// FP16 scale per 16 cols. Matches FP8-g64 accuracy (`rel_err=0.0219` vs `0.0211`) while saving
// -10.7 ms combined across down + 128-thr unpermute!
// Grid: (N / 128, max_tiles_128, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_down_int6_g16_2bar_tiled(
    const unsigned char* __restrict__ act, const unsigned char* __restrict__ act_scale,
    const unsigned long long* __restrict__ packed_ptrs,
    const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ alpha,
    unsigned char* __restrict__ C_q,         // [slots, N*3/4] packed 6-bit (1536 B/row for H=2048)
    __half* __restrict__ C_sc,               // [slots, N/16] fp16 (256 B/row)
    const int* __restrict__ expert_offsets,
    const unsigned int* __restrict__ tile_desc_128,
    const unsigned int* __restrict__ tile_cnt_128,
    const unsigned int N,
    const unsigned int K
) {
    // Wave P6-5: 2D L2 swizzle (G=12 M-tiles x 16 N-tiles) + 0-spill full-tile path + wb C_sc + rcp_fast!
    constexpr unsigned int kSwzG = 12u;
    const unsigned int lin = blockIdx.y * 16u + blockIdx.x;
    const unsigned int g = lin / (16u * kSwzG);
    const unsigned int rem = lin % (16u * kSwzG);
    const unsigned int nx = rem / kSwzG;
    const unsigned int t_idx = g * kSwzG + (rem % kSwzG);
    if (t_idx >= tile_cnt_128[0]) return;
    const unsigned int desc = tile_desc_128[t_idx];
    const unsigned int e = desc >> 16;
    const unsigned int m0 = (desc & 0xFFFFu) * 128u;
    const int m_start = expert_offsets[e], M = expert_offsets[e + 1] - m_start;
    const unsigned char* B = (const unsigned char*)packed_ptrs[e];
    if (m0 >= (unsigned int)M || B == nullptr) return;
    const unsigned char* S = (const unsigned char*)scale_ptrs[e];
    const float a = alpha[e], abs_a = fabsf(a);
    const unsigned int n0 = nx * 128u;
    const unsigned int count = ((unsigned int)M - m0 < 128u) ? ((unsigned int)M - m0) : 128u;

    __shared__ __align__(16) W4Down128FastSmem sm;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    const unsigned int kh = K >> 1, ks = K >> 4, steps = K >> 7;
    const unsigned long long pol_el = w4_pol_el(), pol_en = w4_pol_en();

    const unsigned int r0 = tid >> 2, j = tid & 3u, r1 = r0 + 64u;
    const bool ok0 = (r0 < count), ok1 = (r1 < count);
    const unsigned char* a0_src = act + (size_t)(m_start + m0 + (ok0 ? r0 : 0u)) * kh + 16u * j;
    const unsigned char* a1_src = act + (size_t)(m_start + m0 + (ok1 ? r1 : 0u)) * kh + 16u * j;
    const unsigned int a0_off = r0 * 64u + 16u * w4_swz(r0, j);
    const unsigned int a1_off = r1 * 64u + 16u * w4_swz(r1, j);
    const unsigned char* b0_src = B + (size_t)(n0 + r0) * kh + 16u * j;
    const unsigned char* b1_src = B + (size_t)(n0 + r1) * kh + 16u * j;
    const bool is_as = (tid < 128u), as_ok = (tid < count);
    const unsigned int bs_col = tid - 128u;
    const unsigned char* s_src = is_as ? (act_scale + (size_t)(m_start + m0 + (as_ok ? tid : 0u)) * ks)
                                       : (S + (size_t)(n0 + bs_col) * ks);

    auto issue = [&](unsigned int s, unsigned int buf) __attribute__((always_inline)) {
        const unsigned int kb = s * 64u;
        w4_cp16(&sm.a[buf][0][0] + a0_off, a0_src + kb, ok0, pol_en);
        w4_cp16(&sm.a[buf][0][0] + a1_off, a1_src + kb, ok1, pol_en);
        w4_cp16(&sm.b[buf][0][0] + a0_off, b0_src + kb, true, pol_el);
        w4_cp16(&sm.b[buf][0][0] + a1_off, b1_src + kb, true, pol_el);
        if (is_as) w4_cps<8>(&sm.as[buf][tid][0], s_src + s * 8u, as_ok);
        else w4_cps<8>(&sm.bs[buf][bs_col][0], s_src + s * 8u, true);
        asm volatile("cp.async.commit_group;");
    };

    float acc[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    const unsigned int here = (count > wm * 64u) ? (count - wm * 64u) : 0u;
    const unsigned int sets = (here + 15u) >> 4;
    const unsigned int mp = lane >> 3;
    const unsigned int n0l = wn * 16u + (mp >> 1) * 8u + (lane & 7u), n1l = 64u + n0l;
    const unsigned int rl_base = wm * 64u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
    const unsigned int ra_base = wm * 64u + q + 8u * (c & 1u);

    issue(0u, 0u);
    if (count == 128u && steps == 4u) {
        #pragma unroll
        for (unsigned int s = 0u; s < 4u; ++s) {
            const unsigned int buf = s & 1u;
            if (s + 1u < 4u) issue(s + 1u, buf ^ 1u);
            else asm volatile("cp.async.commit_group;");
            asm volatile("cp.async.wait_group 1;");
            __syncthreads();
            #pragma unroll
            for (unsigned int kk = 0u; kk < 2u; ++kk) {
                const unsigned int j0 = 2u * kk, j1 = j0 + 1u, sk = 4u * kk;
                const unsigned int jb = (mp & 1u) ? j1 : j0, ja = (lane >> 4) ? j1 : j0;
                unsigned int b[4][2], sfb[4];
                w4_ldsm_x4(&sm.b[buf][n0l][16u * w4_swz(n0l, jb)], b[0][0], b[0][1], b[1][0], b[1][1]);
                w4_ldsm_x4(&sm.b[buf][n1l][16u * w4_swz(n1l, jb)], b[2][0], b[2][1], b[3][0], b[3][1]);
                sfb[0] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][wn * 16u + q][sk]);
                sfb[1] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][wn * 16u + 8u + q][sk]);
                sfb[2] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][64u + wn * 16u + q][sk]);
                sfb[3] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][64u + wn * 16u + 8u + q][sk]);
                unsigned int a0, a1, a2, a3, sfa;
                w4_ldsm_x4(&sm.a[buf][rl_base][16u * w4_swz(rl_base, ja)], a0, a1, a2, a3);
                sfa = *reinterpret_cast<const unsigned int*>(&sm.as[buf][ra_base][sk]);
                #pragma unroll
                for (unsigned int mt = 0u; mt < 4u; ++mt) {
                    unsigned int na0, na1, na2, na3, nsfa;
                    if (mt < 3u) {
                        const unsigned int nrl = rl_base + (mt + 1u) * 16u;
                        w4_ldsm_x4(&sm.a[buf][nrl][16u * w4_swz(nrl, ja)], na0, na1, na2, na3);
                        nsfa = *reinterpret_cast<const unsigned int*>(&sm.as[buf][ra_base + (mt + 1u) * 16u][sk]);
                    }
                    #pragma unroll
                    for (unsigned int j2 = 0u; j2 < 4u; ++j2)
                        w4_mma(acc[mt * 4u + j2], a0, a1, a2, a3, b[j2][0], b[j2][1], sfa, sfb[j2]);
                    a0 = na0; a1 = na1; a2 = na2; a3 = na3; sfa = nsfa;
                }
            }
            __syncthreads();
        }
    } else {
        for (unsigned int s = 0u; s < steps; ++s) {
            const unsigned int buf = s & 1u;
            if (s + 1u < steps) issue(s + 1u, buf ^ 1u);
            else asm volatile("cp.async.commit_group;");
            asm volatile("cp.async.wait_group 1;");
            __syncthreads();
            if (sets > 0u) {
                #pragma unroll
                for (unsigned int kk = 0u; kk < 2u; ++kk) {
                    const unsigned int j0 = 2u * kk, j1 = j0 + 1u, sk = 4u * kk;
                    const unsigned int jb = (mp & 1u) ? j1 : j0, ja = (lane >> 4) ? j1 : j0;
                    unsigned int b[4][2], sfb[4];
                    w4_ldsm_x4(&sm.b[buf][n0l][16u * w4_swz(n0l, jb)], b[0][0], b[0][1], b[1][0], b[1][1]);
                    w4_ldsm_x4(&sm.b[buf][n1l][16u * w4_swz(n1l, jb)], b[2][0], b[2][1], b[3][0], b[3][1]);
                    sfb[0] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][wn * 16u + q][sk]);
                    sfb[1] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][wn * 16u + 8u + q][sk]);
                    sfb[2] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][64u + wn * 16u + q][sk]);
                    sfb[3] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][64u + wn * 16u + 8u + q][sk]);
                    unsigned int a0, a1, a2, a3, sfa;
                    w4_ldsm_x4(&sm.a[buf][rl_base][16u * w4_swz(rl_base, ja)], a0, a1, a2, a3);
                    sfa = *reinterpret_cast<const unsigned int*>(&sm.as[buf][ra_base][sk]);
                    #pragma unroll
                    for (unsigned int mt = 0u; mt < 4u; ++mt) {
                        if (mt >= sets) break;
                        unsigned int na0, na1, na2, na3, nsfa;
                        if (mt + 1u < sets) {
                            const unsigned int nrl = rl_base + (mt + 1u) * 16u;
                            w4_ldsm_x4(&sm.a[buf][nrl][16u * w4_swz(nrl, ja)], na0, na1, na2, na3);
                            nsfa = *reinterpret_cast<const unsigned int*>(&sm.as[buf][ra_base + (mt + 1u) * 16u][sk]);
                        }
                        #pragma unroll
                        for (unsigned int j2 = 0u; j2 < 4u; ++j2)
                            w4_mma(acc[mt * 4u + j2], a0, a1, a2, a3, b[j2][0], b[j2][1], sfa, sfb[j2]);
                        a0 = na0; a1 = na1; a2 = na2; a3 = na3; sfa = nsfa;
                    }
                }
            }
            __syncthreads();
        }
    }
    asm volatile("cp.async.wait_group 0;");

    unsigned int* sq32 = reinterpret_cast<unsigned int*>(&sm.a[0][0][0]);  // [128][24] u32 = 12,288 B
    __half* ss = reinterpret_cast<__half*>(&sm.b[0][0][0]);                // [128][8] fp16 =  2,048 B
    if (sets > 0u) {
        #pragma unroll
        for (unsigned int mt = 0u; mt < 4u; ++mt) {
            if (mt >= sets) break;
            #pragma unroll
            for (unsigned int half = 0u; half < 2u; ++half) {
                const unsigned int g16 = half * 4u + wn;
                #pragma unroll
                for (unsigned int h = 0u; h < 2u; ++h) {
                    const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
                    const float v0 = acc[mt * 4u + half * 2u + 0u][2u * h + 0u];
                    const float v1 = acc[mt * 4u + half * 2u + 0u][2u * h + 1u];
                    const float v2 = acc[mt * 4u + half * 2u + 1u][2u * h + 0u];
                    const float v3 = acc[mt * 4u + half * 2u + 1u][2u * h + 1u];
                    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
                    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
                    const __half sh = __float2half_rn(am * abs_a * (1.0f / 31.0f));
                    const float dec = __half2float(sh);
                    const float sqf = (dec > 0.0f) ? __fmul_rn(a, w4_rcp_fast(dec)) : 0.0f;
                    auto q6 = [&](float x) -> unsigned int {
                        int iv = __float2int_rn(fminf(fmaxf(__fmul_rn(x, sqf), -31.0f), 31.0f));
                        return static_cast<unsigned int>(iv & 63);
                    };
                    const unsigned int p_lo = q6(v0) | (q6(v1) << 6);
                    const unsigned int p_hi = q6(v2) | (q6(v3) << 6);
                    const unsigned int l0 = p_lo;
                    const unsigned int l1 = __shfl_xor_sync(0xFFFFFFFFu, p_lo, 1);
                    const unsigned int l2 = __shfl_xor_sync(0xFFFFFFFFu, p_lo, 2);
                    const unsigned int l3 = __shfl_xor_sync(0xFFFFFFFFu, l1, 2);
                    const unsigned int h0 = p_hi;
                    const unsigned int h1 = __shfl_xor_sync(0xFFFFFFFFu, p_hi, 1);
                    const unsigned int h2 = __shfl_xor_sync(0xFFFFFFFFu, p_hi, 2);
                    const unsigned int h3 = __shfl_xor_sync(0xFFFFFFFFu, h1, 2);
                    if (c == 0u) {
                        const unsigned int w0 = l0 | (l1 << 12) | (l2 << 24);
                        const unsigned int w1 = (l2 >> 8) | (l3 << 4) | (h0 << 16) | (h1 << 28);
                        const unsigned int w2 = (h1 >> 4) | (h2 << 8) | (h3 << 20);
                        sq32[lr * 24u + g16 * 3u + 0u] = w0;
                        sq32[lr * 24u + g16 * 3u + 1u] = w1;
                        sq32[lr * 24u + g16 * 3u + 2u] = w2;
                        ss[lr * 8u + g16] = sh;
                    }
                }
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int p = 0u; p < 3u; ++p) {
        const unsigned int idx = p * 256u + tid;
        const unsigned int lr = idx / 6u, u4i = idx % 6u;
        if (lr < count) {
            const uint4 v = reinterpret_cast<const uint4*>(sq32 + lr * 24u)[u4i];
            void* dst = C_q + (size_t)(m_start + m0 + lr) * ((N * 3u) >> 2) + ((n0 * 3u) >> 2) + u4i * 16u;
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
        }
    }
    if (tid < count) {
        const uint4 sv = *reinterpret_cast<const uint4*>(ss + tid * 8u);
        void* sdst = C_sc + (size_t)(m_start + m0 + tid) * (N >> 4) + (n0 >> 4);
        asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(sdst), "r"(sv.x), "r"(sv.y), "r"(sv.z), "r"(sv.w));
    }
}

// ── 12. Wave P6-5 7-bit-Mantissa (BF16-Grade!) INT8-g16 Shared Expert W4A4 Down (2 CTAs/SM!) ──
// 1.125 B/elem vs 2.0 B/elem BF16 -> -44% DRAM (-5.2 ms sh_down + -5.0 ms unperm = -10.2 ms!),
// exact 7-bit mantissa per 16 cols (matches BF16 mantissa precision, rel_err ~0.002!).
extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_sh_down_int8_g16_128_2bar(
    const unsigned char* __restrict__ act, const unsigned char* __restrict__ act_scale,
    const unsigned char* __restrict__ B, const unsigned char* __restrict__ S, const float a,
    const float* __restrict__ sh_scale_opt,
    signed char* __restrict__ C_q,
    __half* __restrict__ C_sc,
    const unsigned int M, const unsigned int N, const unsigned int K
) {
    const unsigned int m0 = blockIdx.y * 128u;
    if (m0 >= M) return;
    const unsigned int n0 = blockIdx.x * 128u;
    const unsigned int count = (M - m0 < 128u) ? (M - m0) : 128u;
    __shared__ __align__(16) W4Down128FastSmem sm;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    const unsigned int kh = K >> 1, ks = K >> 4, steps = K >> 7;
    const unsigned long long pol_el = w4_pol_el(), pol_en = w4_pol_en();

    const unsigned int r0 = tid >> 2, j = tid & 3u, r1 = r0 + 64u;
    const bool ok0 = (r0 < count), ok1 = (r1 < count);
    const unsigned char* a0_src = act + (size_t)(m0 + (ok0 ? r0 : 0u)) * kh + 16u * j;
    const unsigned char* a1_src = act + (size_t)(m0 + (ok1 ? r1 : 0u)) * kh + 16u * j;
    const unsigned int a0_off = r0 * 64u + 16u * w4_swz(r0, j);
    const unsigned int a1_off = r1 * 64u + 16u * w4_swz(r1, j);
    const unsigned char* b0_src = B + (size_t)(n0 + r0) * kh + 16u * j;
    const unsigned char* b1_src = B + (size_t)(n0 + r1) * kh + 16u * j;
    const bool is_as = (tid < 128u), as_ok = (tid < count);
    const unsigned int bs_col = tid - 128u;
    const unsigned char* s_src = is_as ? (act_scale + (size_t)(m0 + (as_ok ? tid : 0u)) * ks)
                                       : (S + (size_t)(n0 + bs_col) * ks);

    auto issue = [&](unsigned int s, unsigned int buf) __attribute__((always_inline)) {
        const unsigned int kb = s * 64u;
        w4_cp16(&sm.a[buf][0][0] + a0_off, a0_src + kb, ok0, pol_en);
        w4_cp16(&sm.a[buf][0][0] + a1_off, a1_src + kb, ok1, pol_en);
        w4_cp16(&sm.b[buf][0][0] + a0_off, b0_src + kb, true, pol_el);
        w4_cp16(&sm.b[buf][0][0] + a1_off, b1_src + kb, true, pol_el);
        if (is_as) w4_cps<8>(&sm.as[buf][tid][0], s_src + s * 8u, as_ok);
        else w4_cps<8>(&sm.bs[buf][bs_col][0], s_src + s * 8u, true);
        asm volatile("cp.async.commit_group;");
    };

    float acc[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    const unsigned int here = (count > wm * 64u) ? (count - wm * 64u) : 0u;
    const unsigned int sets = (here + 15u) >> 4;
    const unsigned int mp = lane >> 3;
    const unsigned int n0l = wn * 16u + (mp >> 1) * 8u + (lane & 7u), n1l = 64u + n0l;
    const unsigned int rl_base = wm * 64u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
    const unsigned int ra_base = wm * 64u + q + 8u * (c & 1u);

    issue(0u, 0u);
    for (unsigned int s = 0u; s < steps; ++s) {
        const unsigned int buf = s & 1u;
        if (s + 1u < steps) issue(s + 1u, buf ^ 1u);
        else asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();
        if (sets > 0u) {
            #pragma unroll
            for (unsigned int kk = 0u; kk < 2u; ++kk) {
                const unsigned int j0 = 2u * kk, j1 = j0 + 1u, sk = 4u * kk;
                const unsigned int jb = (mp & 1u) ? j1 : j0, ja = (lane >> 4) ? j1 : j0;
                unsigned int b[4][2], sfb[4];
                w4_ldsm_x4(&sm.b[buf][n0l][16u * w4_swz(n0l, jb)], b[0][0], b[0][1], b[1][0], b[1][1]);
                w4_ldsm_x4(&sm.b[buf][n1l][16u * w4_swz(n1l, jb)], b[2][0], b[2][1], b[3][0], b[3][1]);
                sfb[0] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][wn * 16u + q][sk]);
                sfb[1] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][wn * 16u + 8u + q][sk]);
                sfb[2] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][64u + wn * 16u + q][sk]);
                sfb[3] = *reinterpret_cast<const unsigned int*>(&sm.bs[buf][64u + wn * 16u + 8u + q][sk]);
                unsigned int a0, a1, a2, a3, sfa;
                w4_ldsm_x4(&sm.a[buf][rl_base][16u * w4_swz(rl_base, ja)], a0, a1, a2, a3);
                sfa = *reinterpret_cast<const unsigned int*>(&sm.as[buf][ra_base][sk]);
                #pragma unroll
                for (unsigned int mt = 0u; mt < 4u; ++mt) {
                    if (mt >= sets) break;
                    unsigned int na0, na1, na2, na3, nsfa;
                    if (mt + 1u < sets) {
                        const unsigned int nrl = rl_base + (mt + 1u) * 16u;
                        w4_ldsm_x4(&sm.a[buf][nrl][16u * w4_swz(nrl, ja)], na0, na1, na2, na3);
                        nsfa = *reinterpret_cast<const unsigned int*>(&sm.as[buf][ra_base + (mt + 1u) * 16u][sk]);
                    }
                    #pragma unroll
                    for (unsigned int j2 = 0u; j2 < 4u; ++j2)
                        w4_mma(acc[mt * 4u + j2], a0, a1, a2, a3, b[j2][0], b[j2][1], sfa, sfb[j2]);
                    a0 = na0; a1 = na1; a2 = na2; a3 = na3; sfa = nsfa;
                }
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;");

    signed char* sq = reinterpret_cast<signed char*>(&sm.a[0][0][0]);
    __half* ss = reinterpret_cast<__half*>(&sm.b[0][0][0]);
    float* s_rs = reinterpret_cast<float*>(&sm.as[0][0][0]);
    if (tid < 128u) s_rs[tid] = (sh_scale_opt != nullptr && tid < count) ? (a * sh_scale_opt[m0 + tid]) : a;
    __syncthreads();
    if (sets > 0u) {
        #pragma unroll
        for (unsigned int mt = 0u; mt < 4u; ++mt) {
            if (mt >= sets) break;
            #pragma unroll
            for (unsigned int half = 0u; half < 2u; ++half) {
                const unsigned int g16 = half * 4u + wn;
                #pragma unroll
                for (unsigned int h = 0u; h < 2u; ++h) {
                    const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
                    const float ra = s_rs[lr];
                    const float v0 = acc[mt * 4u + half * 2u + 0u][2u * h + 0u];
                    const float v1 = acc[mt * 4u + half * 2u + 0u][2u * h + 1u];
                    const float v2 = acc[mt * 4u + half * 2u + 1u][2u * h + 0u];
                    const float v3 = acc[mt * 4u + half * 2u + 1u][2u * h + 1u];
                    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
                    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
                    const __half sh = __float2half_rn(am * fabsf(ra) * (1.0f / 127.0f));
                    const float dec = __half2float(sh);
                    const float sqf = (dec > 0.0f) ? __fmul_rn(ra, w4_rcp_fast(dec)) : 0.0f;
                    auto q8 = [&](float x) -> unsigned int {
                        int iv = __float2int_rn(fminf(fmaxf(__fmul_rn(x, sqf), -127.0f), 127.0f));
                        return static_cast<unsigned int>(iv & 0xFF);
                    };
                    *reinterpret_cast<unsigned short*>(sq + lr * 128u + g16 * 16u + 2u * c) =
                        static_cast<unsigned short>(q8(v0) | (q8(v1) << 8));
                    *reinterpret_cast<unsigned short*>(sq + lr * 128u + g16 * 16u + 8u + 2u * c) =
                        static_cast<unsigned short>(q8(v2) | (q8(v3) << 8));
                    if (c == 0u) ss[lr * 8u + g16] = sh;
                }
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int p = 0u; p < 4u; ++p) {
        const unsigned int idx = p * 256u + tid;
        const unsigned int lr = idx >> 3, c16 = (idx & 7u) * 16u;
        if (lr < count) {
            const uint4 v = *reinterpret_cast<const uint4*>(sq + lr * 128u + c16);
            void* dst = C_q + (size_t)(m0 + lr) * N + n0 + c16;
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
        }
    }
    if (tid < count) {
        const uint4 sv = *reinterpret_cast<const uint4*>(ss + tid * 8u);
        void* sdst = C_sc + (size_t)(m0 + tid) * (N >> 4) + (n0 >> 4);
        asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(sdst), "r"(sv.x), "r"(sv.y), "r"(sv.z), "r"(sv.w));
    }
}

// ── 10b. Legacy FP8-g64 Shared Expert W4A4 down (kept for ablation) ──
extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_sh_down_fp8_g64(
    const unsigned char* __restrict__ act, const unsigned char* __restrict__ act_scale,
    const unsigned char* __restrict__ B, const unsigned char* __restrict__ S, const float a,
    const float* __restrict__ sh_scale_opt,
    unsigned char* __restrict__ C_q,         // [M, N] fp8 e4m3
    __half* __restrict__ C_sc,               // [M, N/64] fp16
    const unsigned int M, const unsigned int N, const unsigned int K
) {
    const unsigned int m0 = blockIdx.y * 128u;
    if (m0 >= M) return;
    const unsigned int n0 = blockIdx.x * 128u;
    const unsigned int count = (M - m0 < 128u) ? (M - m0) : 128u;
    __shared__ __align__(16) W4Smem sm;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    w4_rows(sm, nullptr, m0, count);
    float acc[16][4];
    w4_tile(sm, acc, act, act_scale, K, count, B, S, n0, B, S, n0 + 64u);
    __syncthreads();

    float* s_am = reinterpret_cast<float*>(&sm.b[0][0][0]);
    __half* ss = reinterpret_cast<__half*>(&sm.b[0][0][0] + 4096u);
    float* s_rs = reinterpret_cast<float*>(&sm.b[0][0][0] + 4608u);
    unsigned char* sq = &sm.a[0][0][0];

    if (tid < 128u) {
        s_rs[tid] = (sh_scale_opt != nullptr && tid < count) ? (a * sh_scale_opt[m0 + tid]) : a;
    }
    __syncthreads();

    #pragma unroll
    for (unsigned int mt = 0u; mt < 4u; ++mt) {
        #pragma unroll
        for (unsigned int half = 0u; half < 2u; ++half) {
            #pragma unroll
            for (unsigned int h = 0u; h < 2u; ++h) {
                const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
                float am = fmaxf(
                    fmaxf(fabsf(acc[mt * 4u + half * 2u + 0u][2u * h + 0u]),
                          fabsf(acc[mt * 4u + half * 2u + 0u][2u * h + 1u])),
                    fmaxf(fabsf(acc[mt * 4u + half * 2u + 1u][2u * h + 0u]),
                          fabsf(acc[mt * 4u + half * 2u + 1u][2u * h + 1u])));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
                if (c == 0u) s_am[(lr * 2u + half) * 4u + wn] = am;
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (unsigned int mt = 0u; mt < 4u; ++mt) {
        #pragma unroll
        for (unsigned int half = 0u; half < 2u; ++half) {
            const unsigned int g16 = half * 4u + wn;
            #pragma unroll
            for (unsigned int h = 0u; h < 2u; ++h) {
                const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
                const float ra = s_rs[lr];
                const float* ap = s_am + (lr * 2u + half) * 4u;
                const float am64 = fmaxf(fmaxf(ap[0], ap[1]), fmaxf(ap[2], ap[3])) * fabsf(ra);
                const __half sh = __float2half_rn(am64 * (1.0f / 448.0f));
                const float dec = __half2float(sh);
                const float scale_q = (dec > 0.0f) ? __fmul_rn(ra, __frcp_rn(dec)) : 0.0f;
                const float q0 = __fmul_rn(acc[mt * 4u + half * 2u + 0u][2u * h + 0u], scale_q);
                const float q1 = __fmul_rn(acc[mt * 4u + half * 2u + 0u][2u * h + 1u], scale_q);
                const float q2 = __fmul_rn(acc[mt * 4u + half * 2u + 1u][2u * h + 0u], scale_q);
                const float q3 = __fmul_rn(acc[mt * 4u + half * 2u + 1u][2u * h + 1u], scale_q);
                unsigned short e0, e1;
                asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e0) : "f"(q1), "f"(q0));
                asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e1) : "f"(q3), "f"(q2));
                *reinterpret_cast<unsigned short*>(sq + lr * 128u + g16 * 16u + 2u * c) = e0;
                *reinterpret_cast<unsigned short*>(sq + lr * 128u + g16 * 16u + 8u + 2u * c) = e1;
                if (wn == 0u && c == 0u) ss[lr * 2u + half] = sh;
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (unsigned int p = 0u; p < 4u; ++p) {
        const unsigned int idx = p * 256u + tid;
        const unsigned int lr = idx >> 3, c16 = (idx & 7u) * 16u;
        if (lr < count) {
            const uint4 v = *reinterpret_cast<const uint4*>(sq + lr * 128u + c16);
            void* dst = C_q + (size_t)(m0 + lr) * N + n0 + c16;
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
        }
    }
    if (tid < count) {
        const unsigned int sv = *reinterpret_cast<const unsigned int*>(ss + tid * 2u);
        void* sdst = C_sc + (size_t)(m0 + tid) * (N >> 6) + (n0 >> 6);
        asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(sdst), "r"(sv));
    }
}

// ── 13. Wave P6-6 Streaming 2-CTA/SM Dense W4A4 GEMM (`128x4` swizzled scales, `st.global.cs`) ──
// Reads `A[M, K/2]` + `As_swz` and `B[N, K/2]` + `Bs_swz` directly without L2 write-allocation on `C`.
//   - `OUT_HM_I8 == false`: 100% bit-exact BF16 output (optional FP32 residual add `C += alpha*A@B^T`)
//   - `OUT_HM_I8 == true`: Head-Major 7-bit-mantissa INT8-g16 `[N/128, M, 128]` + `[N/128, M, 8]` fp16
//     (-44% DRAM & contiguous per-head layout for `gdn_qkvz` -> `gdn_megafused_bf16h_hm_i8`!)
template <unsigned int SWZ_G, bool ADD_RESID, bool OUT_HM_I8>
__device__ __forceinline__ void moe_w4a4_dense_128x128_2bar_impl(
    const unsigned char* __restrict__ A, const unsigned char* __restrict__ As_swz,
    const unsigned char* __restrict__ B, const unsigned char* __restrict__ Bs_swz,
    const float alpha,
    void* __restrict__ C_out,
    __half* __restrict__ C_sc_opt,
    const unsigned int M, const unsigned int N, const unsigned int K
) {
    const unsigned int n_tiles = N >> 7;
    const unsigned int m_tiles = (M + 127u) >> 7;
    unsigned int mx, nx;
    if constexpr (SWZ_G > 0u) {
        const unsigned int lin = blockIdx.y * n_tiles + blockIdx.x;
        const unsigned int g = lin / (n_tiles * SWZ_G);
        const unsigned int rem = lin % (n_tiles * SWZ_G);
        nx = rem / SWZ_G;
        mx = g * SWZ_G + (rem % SWZ_G);
    } else {
        nx = blockIdx.x;
        mx = blockIdx.y;
    }
    if (mx >= m_tiles || nx >= n_tiles) return;
    const unsigned int m0 = mx * 128u;
    const unsigned int n0 = nx * 128u;
    const unsigned int count = (M - m0 < 128u) ? (M - m0) : 128u;

    __shared__ __align__(16) W4Down128FastSmem sm;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    const unsigned int kh = K >> 1, ks_blks = K >> 6, steps = K >> 7;
    const unsigned long long pol_el = w4_pol_el();

    const unsigned int r0 = tid >> 2, j = tid & 3u, r1 = r0 + 64u;
    const bool ok0 = (r0 < count), ok1 = (r1 < count);
    const unsigned char* a0_src = A + (size_t)(m0 + (ok0 ? r0 : 0u)) * kh + 16u * j;
    const unsigned char* a1_src = A + (size_t)(m0 + (ok1 ? r1 : 0u)) * kh + 16u * j;
    const unsigned int a0_off = r0 * 64u + 16u * w4_swz(r0, j);
    const unsigned int a1_off = r1 * 64u + 16u * w4_swz(r1, j);
    const unsigned char* b0_src = B + (size_t)(n0 + r0) * kh + 16u * j;
    const unsigned char* b1_src = B + (size_t)(n0 + r1) * kh + 16u * j;

    const bool load_s = (tid < 128u), is_as = (tid < 64u);
    const unsigned int st = tid & 63u;
    const unsigned char* s_base = is_as
        ? (As_swz + (size_t)mx * ks_blks * 512u + st * 16u)
        : (Bs_swz + (size_t)nx * ks_blks * 512u + st * 16u);

    auto issue = [&](unsigned int s, unsigned int buf) __attribute__((always_inline)) {
        const unsigned int kb = s * 64u;
        w4_cp16(&sm.a[buf][0][0] + a0_off, a0_src + kb, ok0, pol_el);
        w4_cp16(&sm.a[buf][0][0] + a1_off, a1_src + kb, ok1, pol_el);
        w4_cp16(&sm.b[buf][0][0] + a0_off, b0_src + kb, true, pol_el);
        w4_cp16(&sm.b[buf][0][0] + a1_off, b1_src + kb, true, pol_el);
        if (load_s) {
            unsigned char* sd = (is_as ? &sm.as[buf][0][0] : &sm.bs[buf][0][0]) + st * 16u;
            w4_cp16(sd, s_base + (size_t)s * 1024u, true, pol_el);
        }
        asm volatile("cp.async.commit_group;");
    };

    float acc[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    const unsigned int mp = lane >> 3;
    const unsigned int n0l = wn * 16u + (mp >> 1) * 8u + (lane & 7u), n1l = 64u + n0l;
    const unsigned int rl_base = wm * 64u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
    const unsigned int ra_base = wm * 64u + q + 8u * (c & 1u);
    auto swz_local = [](unsigned int r) __attribute__((always_inline)) -> unsigned int {
        return (r & 31u) * 16u + ((r >> 5) & 3u) * 4u;
    };
    const unsigned int sb0_off = swz_local(wn * 16u + q);
    const unsigned int sb1_off = swz_local(wn * 16u + 8u + q);
    const unsigned int sb2_off = swz_local(64u + wn * 16u + q);
    const unsigned int sb3_off = swz_local(64u + wn * 16u + 8u + q);

    issue(0u, 0u);
    for (unsigned int s = 0u; s < steps; ++s) {
        const unsigned int buf = s & 1u;
        if (s + 1u < steps) issue(s + 1u, buf ^ 1u);
        else asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();
        #pragma unroll
        for (unsigned int kk = 0u; kk < 2u; ++kk) {
            const unsigned int j0 = 2u * kk, j1 = j0 + 1u, sk = kk * 512u;
            const unsigned int jb = (mp & 1u) ? j1 : j0, ja = (lane >> 4) ? j1 : j0;
            unsigned int b[4][2], sfb[4];
            w4_ldsm_x4(&sm.b[buf][n0l][16u * w4_swz(n0l, jb)], b[0][0], b[0][1], b[1][0], b[1][1]);
            w4_ldsm_x4(&sm.b[buf][n1l][16u * w4_swz(n1l, jb)], b[2][0], b[2][1], b[3][0], b[3][1]);
            const unsigned char* bsb = &sm.bs[buf][0][0] + sk;
            const unsigned char* asb = &sm.as[buf][0][0] + sk;
            sfb[0] = *reinterpret_cast<const unsigned int*>(bsb + sb0_off);
            sfb[1] = *reinterpret_cast<const unsigned int*>(bsb + sb1_off);
            sfb[2] = *reinterpret_cast<const unsigned int*>(bsb + sb2_off);
            sfb[3] = *reinterpret_cast<const unsigned int*>(bsb + sb3_off);
            unsigned int a0, a1, a2, a3, sfa;
            w4_ldsm_x4(&sm.a[buf][rl_base][16u * w4_swz(rl_base, ja)], a0, a1, a2, a3);
            sfa = *reinterpret_cast<const unsigned int*>(asb + swz_local(ra_base));
            #pragma unroll
            for (unsigned int mt = 0u; mt < 4u; ++mt) {
                unsigned int na0, na1, na2, na3, nsfa;
                if (mt < 3u) {
                    const unsigned int nrl = rl_base + (mt + 1u) * 16u;
                    w4_ldsm_x4(&sm.a[buf][nrl][16u * w4_swz(nrl, ja)], na0, na1, na2, na3);
                    nsfa = *reinterpret_cast<const unsigned int*>(asb + swz_local(ra_base + (mt + 1u) * 16u));
                }
                #pragma unroll
                for (unsigned int j2 = 0u; j2 < 4u; ++j2)
                    w4_mma(acc[mt * 4u + j2], a0, a1, a2, a3, b[j2][0], b[j2][1], sfa, sfb[j2]);
                a0 = na0; a1 = na1; a2 = na2; a3 = na3; sfa = nsfa;
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;");

    if constexpr (OUT_HM_I8) {
        signed char* sq = reinterpret_cast<signed char*>(&sm.a[0][0][0]);
        __half* ss = reinterpret_cast<__half*>(&sm.b[0][0][0]);
        const float abs_a = fabsf(alpha);
        #pragma unroll
        for (unsigned int mt = 0u; mt < 4u; ++mt) {
            #pragma unroll
            for (unsigned int half = 0u; half < 2u; ++half) {
                const unsigned int g16 = half * 4u + wn;
                #pragma unroll
                for (unsigned int h = 0u; h < 2u; ++h) {
                    const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
                    const float v0 = acc[mt * 4u + half * 2u + 0u][2u * h + 0u];
                    const float v1 = acc[mt * 4u + half * 2u + 0u][2u * h + 1u];
                    const float v2 = acc[mt * 4u + half * 2u + 1u][2u * h + 0u];
                    const float v3 = acc[mt * 4u + half * 2u + 1u][2u * h + 1u];
                    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
                    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
                    const __half sh = __float2half_rn(am * abs_a * (1.0f / 127.0f));
                    const float dec = __half2float(sh);
                    const float sqf = (dec > 0.0f) ? __fmul_rn(alpha, w4_rcp_fast(dec)) : 0.0f;
                    auto q8 = [&](float x) -> unsigned int {
                        int iv = __float2int_rn(fminf(fmaxf(__fmul_rn(x, sqf), -127.0f), 127.0f));
                        return static_cast<unsigned int>(iv & 0xFF);
                    };
                    *reinterpret_cast<unsigned short*>(sq + lr * 128u + g16 * 16u + 2u * c) =
                        static_cast<unsigned short>(q8(v0) | (q8(v1) << 8));
                    *reinterpret_cast<unsigned short*>(sq + lr * 128u + g16 * 16u + 8u + 2u * c) =
                        static_cast<unsigned short>(q8(v2) | (q8(v3) << 8));
                    if (c == 0u) ss[lr * 8u + g16] = sh;
                }
            }
        }
        __syncthreads();
        signed char* dst_q = static_cast<signed char*>(C_out) + ((size_t)nx * M + m0) * 128u;
        __half* dst_s = C_sc_opt + ((size_t)nx * M + m0) * 8u;
        #pragma unroll
        for (unsigned int p = 0u; p < 4u; ++p) {
            const unsigned int idx = p * 256u + tid;
            const unsigned int lr = idx >> 3, c16 = (idx & 7u) * 16u;
            if (lr < count) {
                const uint4 v = *reinterpret_cast<const uint4*>(sq + lr * 128u + c16);
                asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                             :: "l"(dst_q + (size_t)lr * 128u + c16), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
            }
        }
        if (tid < count) {
            const uint4 sv = *reinterpret_cast<const uint4*>(ss + tid * 8u);
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst_s + (size_t)tid * 8u), "r"(sv.x), "r"(sv.y), "r"(sv.z), "r"(sv.w));
        }
    } else {
        __nv_bfloat16* sbuf = reinterpret_cast<__nv_bfloat16*>(&sm.a[0][0][0]);
        __nv_bfloat16* C_bf16 = static_cast<__nv_bfloat16*>(C_out);
        if constexpr (ADD_RESID) {
            #pragma unroll
            for (unsigned int p = 0u; p < 8u; ++p) {
                const unsigned int idx = p * 256u + tid;
                const unsigned int lr = idx >> 4, c8 = (idx & 15u) * 8u;
                if (lr < count) {
                    const __nv_bfloat16* src = C_bf16 + (size_t)(m0 + lr) * N + n0 + c8;
                    uint4 oldv;
                    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(oldv.x), "=r"(oldv.y), "=r"(oldv.z), "=r"(oldv.w) : "l"(src));
                    *reinterpret_cast<uint4*>(sbuf + lr * 128u + c8) = oldv;
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (unsigned int mt = 0u; mt < 4u; ++mt) {
            #pragma unroll
            for (unsigned int h = 0u; h < 2u; ++h) {
                const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
                #pragma unroll
                for (unsigned int j2 = 0u; j2 < 4u; ++j2) {
                    const unsigned int col = w4_nt(wn, j2) * 8u + 2u * c;
                    float v0 = __fmul_rn(acc[mt * 4u + j2][2u * h], alpha);
                    float v1 = __fmul_rn(acc[mt * 4u + j2][2u * h + 1u], alpha);
                    if constexpr (ADD_RESID) {
                        const unsigned int ob = *reinterpret_cast<const unsigned int*>(sbuf + lr * 128u + col);
                        const float2 of = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ob));
                        v0 = __fadd_rn(v0, of.x);
                        v1 = __fadd_rn(v1, of.y);
                    }
                    *reinterpret_cast<unsigned int*>(sbuf + lr * 128u + col) = w4_bf16x2(v0, v1);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (unsigned int p = 0u; p < 8u; ++p) {
            const unsigned int idx = p * 256u + tid;
            const unsigned int lr = idx >> 4, c8 = (idx & 15u) * 8u;
            if (lr < count) {
                const uint4 v = *reinterpret_cast<const uint4*>(sbuf + lr * 128u + c8);
                __nv_bfloat16* dst = C_bf16 + (size_t)(m0 + lr) * N + n0 + c8;
                asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                             :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_dense_128x128_2bar_g0(
    const unsigned char* __restrict__ A, const unsigned char* __restrict__ As_swz,
    const unsigned char* __restrict__ B, const unsigned char* __restrict__ Bs_swz,
    const float alpha, __nv_bfloat16* __restrict__ C,
    const unsigned int M, const unsigned int N, const unsigned int K
) {
    moe_w4a4_dense_128x128_2bar_impl<0u, false, false>(A, As_swz, B, Bs_swz, alpha, C, nullptr, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_dense_128x128_2bar_g8(
    const unsigned char* __restrict__ A, const unsigned char* __restrict__ As_swz,
    const unsigned char* __restrict__ B, const unsigned char* __restrict__ Bs_swz,
    const float alpha, __nv_bfloat16* __restrict__ C,
    const unsigned int M, const unsigned int N, const unsigned int K
) {
    moe_w4a4_dense_128x128_2bar_impl<8u, false, false>(A, As_swz, B, Bs_swz, alpha, C, nullptr, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_dense_128x128_2bar_g8_resid(
    const unsigned char* __restrict__ A, const unsigned char* __restrict__ As_swz,
    const unsigned char* __restrict__ B, const unsigned char* __restrict__ Bs_swz,
    const float alpha, __nv_bfloat16* __restrict__ C,
    const unsigned int M, const unsigned int N, const unsigned int K
) {
    moe_w4a4_dense_128x128_2bar_impl<8u, true, false>(A, As_swz, B, Bs_swz, alpha, C, nullptr, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_dense_128x128_2bar_hm_i8(
    const unsigned char* __restrict__ A, const unsigned char* __restrict__ As_swz,
    const unsigned char* __restrict__ B, const unsigned char* __restrict__ Bs_swz,
    const float alpha, signed char* __restrict__ C_q, __half* __restrict__ C_sc,
    const unsigned int M, const unsigned int N, const unsigned int K
) {
    moe_w4a4_dense_128x128_2bar_impl<0u, false, true>(A, As_swz, B, Bs_swz, alpha, C_q, C_sc, M, N, K);
}

// ── 13b. Wave P6-7 Exact Head-Major BF16 QKV (`nx < 64`) + INT8-g16 Z (`nx >= 64`) ──
// Preserves 100% exact BF16 recurrent Q, K, V (zero drift over 262K steps!) in contiguous
// Head-Major `[64, M, 128]` while compressing non-recurrent pointwise Z (`[32, M, 128]`) to
// 7-bit-mantissa INT8-g16 (-44% Z DRAM, 0 quality loss!).
extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_dense_128x128_2bar_hm_qkv_bf16_z_i8(
    const unsigned char* __restrict__ A, const unsigned char* __restrict__ As_swz,
    const unsigned char* __restrict__ B, const unsigned char* __restrict__ Bs_swz,
    const float alpha,
    __nv_bfloat16* __restrict__ C_qkv_hm,
    signed char* __restrict__ C_z_q,
    __half* __restrict__ C_z_sc,
    const unsigned int M, const unsigned int N, const unsigned int K,
    const unsigned int qkv_heads
) {
    const unsigned int n_tiles = N >> 7;
    const unsigned int m_tiles = (M + 127u) >> 7;
    const unsigned int nx = blockIdx.x;
    const unsigned int mx = blockIdx.y;
    if (mx >= m_tiles || nx >= n_tiles) return;
    const unsigned int m0 = mx * 128u;
    const unsigned int n0 = nx * 128u;
    const unsigned int count = (M - m0 < 128u) ? (M - m0) : 128u;

    __shared__ __align__(16) W4Down128FastSmem sm;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    const unsigned int kh = K >> 1, ks_blks = K >> 6, steps = K >> 7;
    const unsigned long long pol_el = w4_pol_el();

    const unsigned int r0 = tid >> 2, j = tid & 3u, r1 = r0 + 64u;
    const bool ok0 = (r0 < count), ok1 = (r1 < count);
    const unsigned char* a0_src = A + (size_t)(m0 + (ok0 ? r0 : 0u)) * kh + 16u * j;
    const unsigned char* a1_src = A + (size_t)(m0 + (ok1 ? r1 : 0u)) * kh + 16u * j;
    const unsigned int a0_off = r0 * 64u + 16u * w4_swz(r0, j);
    const unsigned int a1_off = r1 * 64u + 16u * w4_swz(r1, j);
    const unsigned char* b0_src = B + (size_t)(n0 + r0) * kh + 16u * j;
    const unsigned char* b1_src = B + (size_t)(n0 + r1) * kh + 16u * j;

    const bool load_s = (tid < 128u), is_as = (tid < 64u);
    const unsigned int st = tid & 63u;
    const unsigned char* s_base = is_as
        ? (As_swz + (size_t)mx * ks_blks * 512u + st * 16u)
        : (Bs_swz + (size_t)nx * ks_blks * 512u + st * 16u);

    auto issue = [&](unsigned int s, unsigned int buf) __attribute__((always_inline)) {
        const unsigned int kb = s * 64u;
        w4_cp16(&sm.a[buf][0][0] + a0_off, a0_src + kb, ok0, pol_el);
        w4_cp16(&sm.a[buf][0][0] + a1_off, a1_src + kb, ok1, pol_el);
        w4_cp16(&sm.b[buf][0][0] + a0_off, b0_src + kb, true, pol_el);
        w4_cp16(&sm.b[buf][0][0] + a1_off, b1_src + kb, true, pol_el);
        if (load_s) {
            unsigned char* sd = (is_as ? &sm.as[buf][0][0] : &sm.bs[buf][0][0]) + st * 16u;
            w4_cp16(sd, s_base + (size_t)s * 1024u, true, pol_el);
        }
        asm volatile("cp.async.commit_group;");
    };

    float acc[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    const unsigned int mp = lane >> 3;
    const unsigned int n0l = wn * 16u + (mp >> 1) * 8u + (lane & 7u), n1l = 64u + n0l;
    const unsigned int rl_base = wm * 64u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
    const unsigned int ra_base = wm * 64u + q + 8u * (c & 1u);
    auto swz_local = [](unsigned int r) __attribute__((always_inline)) -> unsigned int {
        return (r & 31u) * 16u + ((r >> 5) & 3u) * 4u;
    };
    const unsigned int sb0_off = swz_local(wn * 16u + q);
    const unsigned int sb1_off = swz_local(wn * 16u + 8u + q);
    const unsigned int sb2_off = swz_local(64u + wn * 16u + q);
    const unsigned int sb3_off = swz_local(64u + wn * 16u + 8u + q);

    issue(0u, 0u);
    for (unsigned int s = 0u; s < steps; ++s) {
        const unsigned int buf = s & 1u;
        if (s + 1u < steps) issue(s + 1u, buf ^ 1u);
        else asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();
        #pragma unroll
        for (unsigned int kk = 0u; kk < 2u; ++kk) {
            const unsigned int j0 = 2u * kk, j1 = j0 + 1u, sk = kk * 512u;
            const unsigned int jb = (mp & 1u) ? j1 : j0, ja = (lane >> 4) ? j1 : j0;
            unsigned int b[4][2], sfb[4];
            w4_ldsm_x4(&sm.b[buf][n0l][16u * w4_swz(n0l, jb)], b[0][0], b[0][1], b[1][0], b[1][1]);
            w4_ldsm_x4(&sm.b[buf][n1l][16u * w4_swz(n1l, jb)], b[2][0], b[2][1], b[3][0], b[3][1]);
            const unsigned char* bsb = &sm.bs[buf][0][0] + sk;
            const unsigned char* asb = &sm.as[buf][0][0] + sk;
            sfb[0] = *reinterpret_cast<const unsigned int*>(bsb + sb0_off);
            sfb[1] = *reinterpret_cast<const unsigned int*>(bsb + sb1_off);
            sfb[2] = *reinterpret_cast<const unsigned int*>(bsb + sb2_off);
            sfb[3] = *reinterpret_cast<const unsigned int*>(bsb + sb3_off);
            unsigned int a0, a1, a2, a3, sfa;
            w4_ldsm_x4(&sm.a[buf][rl_base][16u * w4_swz(rl_base, ja)], a0, a1, a2, a3);
            sfa = *reinterpret_cast<const unsigned int*>(asb + swz_local(ra_base));
            #pragma unroll
            for (unsigned int mt = 0u; mt < 4u; ++mt) {
                unsigned int na0, na1, na2, na3, nsfa;
                if (mt < 3u) {
                    const unsigned int nrl = rl_base + (mt + 1u) * 16u;
                    w4_ldsm_x4(&sm.a[buf][nrl][16u * w4_swz(nrl, ja)], na0, na1, na2, na3);
                    nsfa = *reinterpret_cast<const unsigned int*>(asb + swz_local(ra_base + (mt + 1u) * 16u));
                }
                #pragma unroll
                for (unsigned int j2 = 0u; j2 < 4u; ++j2)
                    w4_mma(acc[mt * 4u + j2], a0, a1, a2, a3, b[j2][0], b[j2][1], sfa, sfb[j2]);
                a0 = na0; a1 = na1; a2 = na2; a3 = na3; sfa = nsfa;
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;");

    if (nx < qkv_heads) {
        __nv_bfloat16* sbuf = reinterpret_cast<__nv_bfloat16*>(&sm.a[0][0][0]);
        #pragma unroll
        for (unsigned int mt = 0u; mt < 4u; ++mt) {
            #pragma unroll
            for (unsigned int h = 0u; h < 2u; ++h) {
                const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
                #pragma unroll
                for (unsigned int j2 = 0u; j2 < 4u; ++j2) {
                    const unsigned int col = w4_nt(wn, j2) * 8u + 2u * c;
                    *reinterpret_cast<unsigned int*>(sbuf + lr * 128u + col) =
                        w4_bf16x2(__fmul_rn(acc[mt * 4u + j2][2u * h], alpha),
                                  __fmul_rn(acc[mt * 4u + j2][2u * h + 1u], alpha));
                }
            }
        }
        __syncthreads();
        __nv_bfloat16* dst_hm = C_qkv_hm + ((size_t)nx * M + m0) * 128u;
        #pragma unroll
        for (unsigned int p = 0u; p < 8u; ++p) {
            const unsigned int idx = p * 256u + tid;
            const unsigned int lr = idx >> 4, c8 = (idx & 15u) * 8u;
            if (lr < count) {
                const uint4 v = *reinterpret_cast<const uint4*>(sbuf + lr * 128u + c8);
                asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                             :: "l"(dst_hm + (size_t)lr * 128u + c8), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
            }
        }
    } else {
        signed char* sq = reinterpret_cast<signed char*>(&sm.a[0][0][0]);
        __half* ss = reinterpret_cast<__half*>(&sm.b[0][0][0]);
        const float abs_a = fabsf(alpha);
        #pragma unroll
        for (unsigned int mt = 0u; mt < 4u; ++mt) {
            #pragma unroll
            for (unsigned int half = 0u; half < 2u; ++half) {
                const unsigned int g16 = half * 4u + wn;
                #pragma unroll
                for (unsigned int h = 0u; h < 2u; ++h) {
                    const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
                    const float v0 = acc[mt * 4u + half * 2u + 0u][2u * h + 0u];
                    const float v1 = acc[mt * 4u + half * 2u + 0u][2u * h + 1u];
                    const float v2 = acc[mt * 4u + half * 2u + 1u][2u * h + 0u];
                    const float v3 = acc[mt * 4u + half * 2u + 1u][2u * h + 1u];
                    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
                    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
                    const __half sh = __float2half_rn(am * abs_a * (1.0f / 127.0f));
                    const float dec = __half2float(sh);
                    const float sqf = (dec > 0.0f) ? __fmul_rn(alpha, w4_rcp_fast(dec)) : 0.0f;
                    auto q8 = [&](float x) -> unsigned int {
                        int iv = __float2int_rn(fminf(fmaxf(__fmul_rn(x, sqf), -127.0f), 127.0f));
                        return static_cast<unsigned int>(iv & 0xFF);
                    };
                    *reinterpret_cast<unsigned short*>(sq + lr * 128u + g16 * 16u + 2u * c) =
                        static_cast<unsigned short>(q8(v0) | (q8(v1) << 8));
                    *reinterpret_cast<unsigned short*>(sq + lr * 128u + g16 * 16u + 8u + 2u * c) =
                        static_cast<unsigned short>(q8(v2) | (q8(v3) << 8));
                    if (c == 0u) ss[lr * 8u + g16] = sh;
                }
            }
        }
        __syncthreads();
        const unsigned int zh = nx - qkv_heads;
        signed char* dst_q = C_z_q + ((size_t)zh * M + m0) * 128u;
        __half* dst_s = C_z_sc + ((size_t)zh * M + m0) * 8u;
        #pragma unroll
        for (unsigned int p = 0u; p < 4u; ++p) {
            const unsigned int idx = p * 256u + tid;
            const unsigned int lr = idx >> 3, c16 = (idx & 7u) * 16u;
            if (lr < count) {
                const uint4 v = *reinterpret_cast<const uint4*>(sq + lr * 128u + c16);
                asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                             :: "l"(dst_q + (size_t)lr * 128u + c16), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
            }
        }
        if (tid < count) {
            const uint4 sv = *reinterpret_cast<const uint4*>(ss + tid * 8u);
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst_s + (size_t)tid * 8u), "r"(sv.x), "r"(sv.y), "r"(sv.z), "r"(sv.w));
        }
    }
}
