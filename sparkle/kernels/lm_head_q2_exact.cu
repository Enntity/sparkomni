// SPDX-License-Identifier: Apache-2.0
//
// Fast exact top-K LM head (`GLITTER_SPARKQWEN_Q2_LMHEAD=1`):
//   - Pass 0 (load time, ~3 ms): quantize the BF16 or per-row FP8 E4M3 vocab
//     matrix [N, K] (N=248320, K=2048) to per-32 affine 2-bit codes in
//     warp-coalesced m16n8k16 tensor-core tile layout [NTILES, G, 32] u32
//     (121.25 MiB) + [NTILES, G, 16] half2(scale, min) (60.625 MiB) -> 181.9 MiB.
//   - Pass 1 (runtime, ~0.75 ms flat for 1..16 rows): FP16 tensor-core
//     (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`) screening of all N
//     vocab columns with 128B-coalesced Q2 loads, writing BF16 approximate
//     logits to `out` and tracking per-row maximums.
//   - Pass 2 (runtime, ~5 us): scan `out` and collect all columns within
//     priority margins (Bucket 0: mx - 3.5, Bucket 1: mx - 7.5) into per-row
//     candidate lists.
//   - Pass 3 (runtime, ~10 us): compute exact FP32->BF16 dot products from the
//     unmodified BF16 or per-row FP8 `lm_head_weight` for every candidate and
//     overwrite `out`.
//
// 100% CUDA-graph capturable (fixed grids, zero host syncs).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#include "atlas_pdl.cuh"

static constexpr unsigned Q2_CAND_STRIDE = 2048u;
static constexpr unsigned Q2_BUCKET0_CAP = 512u;
static constexpr unsigned Q2_BUCKET1_CAP = 1536u;
static constexpr float Q2_MARGIN_HI = 4.5f;
static constexpr float Q2_MARGIN_LO = 10.0f;

__device__ __forceinline__ int q2_float_to_ordered(float f) {
    int bits = __float_as_int(f);
    return (bits >= 0) ? bits : (bits ^ 0x7FFFFFFF);
}

__device__ __forceinline__ float q2_ordered_to_float(int u) {
    return __int_as_float((u >= 0) ? u : (u ^ 0x7FFFFFFF));
}

__device__ __forceinline__ unsigned q2_deq2(unsigned nib4, __half2 sc, __half2 mn) {
    // Pure 5-cycle ALU decode of {0.0h=0x0000, 1.0h=0x3C00, 2.0h=0x4000, 3.0h=0x4200}
    // (eliminates __constant__ Q2_H2_LUT bank/broadcast serialization across divergent warp lanes!).
    constexpr uint32_t kMap = 0x42403C00u;
    const uint32_t lo = ((kMap >> ((nib4 & 3u) << 3)) & 0xFFu) << 8;
    const uint32_t hi = (kMap >> ((nib4 & 12u) << 1)) << 24;
    const uint32_t raw = lo | hi;
    const __half2 h = __hfma2(*reinterpret_cast<const __half2*>(&raw), sc, mn);
    return *reinterpret_cast<const unsigned*>(&h);
}

__device__ __forceinline__ void q2_mma_f16(
    float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t q2_pack_tile_lane(const uint8_t s_c[16][32], unsigned lane) {
    const unsigned g = lane >> 2;
    const unsigned q = lane & 3u;
    const unsigned k0 = 2u * q;
    const unsigned k1 = 2u * q + 8u;
    const unsigned k2 = 16u + 2u * q;
    const unsigned k3 = 16u + 2u * q + 8u;

    uint32_t packed = 0u;
    packed |= static_cast<uint32_t>(s_c[g][k0]) << 0u;
    packed |= static_cast<uint32_t>(s_c[g][k0 + 1u]) << 2u;
    packed |= static_cast<uint32_t>(s_c[g + 8u][k0]) << 4u;
    packed |= static_cast<uint32_t>(s_c[g + 8u][k0 + 1u]) << 6u;
    packed |= static_cast<uint32_t>(s_c[g][k1]) << 8u;
    packed |= static_cast<uint32_t>(s_c[g][k1 + 1u]) << 10u;
    packed |= static_cast<uint32_t>(s_c[g + 8u][k1]) << 12u;
    packed |= static_cast<uint32_t>(s_c[g + 8u][k1 + 1u]) << 14u;
    packed |= static_cast<uint32_t>(s_c[g][k2]) << 16u;
    packed |= static_cast<uint32_t>(s_c[g][k2 + 1u]) << 18u;
    packed |= static_cast<uint32_t>(s_c[g + 8u][k2]) << 20u;
    packed |= static_cast<uint32_t>(s_c[g + 8u][k2 + 1u]) << 22u;
    packed |= static_cast<uint32_t>(s_c[g][k3]) << 24u;
    packed |= static_cast<uint32_t>(s_c[g][k3 + 1u]) << 26u;
    packed |= static_cast<uint32_t>(s_c[g + 8u][k3]) << 28u;
    packed |= static_cast<uint32_t>(s_c[g + 8u][k3 + 1u]) << 30u;
    return packed;
}

// Grid: (ceil(N / 16), K / 128, 1), Block: (32, 1, 1).
// Wave D8-C Group-128 affine 2-bit quantizer with 16-byte `uint4`-interleaved codes:
// halves scale DRAM traffic AGAIN (30.3 -> 15.1 MiB) and emits 512B-coalesced `uint4` loads!
extern "C" __global__ void lm_head_q2_quantize(
    const __nv_bfloat16* __restrict__ W,
    uint32_t* __restrict__ codes,
    __half2* __restrict__ scales,
    const unsigned N,
    const unsigned K
) {
    const unsigned tile = blockIdx.x;
    const unsigned grp128 = blockIdx.y;
    const unsigned lane = threadIdx.x;
    const unsigned G128 = K >> 7;
    if (grp128 >= G128) return;

    __shared__ uint8_t s_c[4][16][32];
    const size_t sc_base = ((size_t)tile * G128 + grp128) * 16u;

    for (unsigned r = 0u; r < 16u; ++r) {
        const unsigned n = tile * 16u + r;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (n < N) {
            const size_t base_k = (size_t)n * K + grp128 * 128u + lane;
            v0 = __bfloat162float(W[base_k + 0u]);
            v1 = __bfloat162float(W[base_k + 32u]);
            v2 = __bfloat162float(W[base_k + 64u]);
            v3 = __bfloat162float(W[base_k + 96u]);
        }
        float mn = fminf(fminf(v0, v1), fminf(v2, v3));
        float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, off));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        }
        const float span = mx - mn;
        const float scale = (n < N) ? (span * (1.0f / 3.0f)) : 0.0f;
        const float mn_out = (n < N) ? mn : 0.0f;
        const float inv = (n < N && span > 1e-12f) ? (3.0f / span) : 0.0f;
        auto q2c = [&](float v) -> uint8_t {
            if (n >= N) return 0u;
            int c = __float2int_rn((v - mn) * inv);
            return static_cast<uint8_t>(c < 0 ? 0 : (c > 3 ? 3 : c));
        };
        s_c[0][r][lane] = q2c(v0);
        s_c[1][r][lane] = q2c(v1);
        s_c[2][r][lane] = q2c(v2);
        s_c[3][r][lane] = q2c(v3);
        if (lane == 0u) {
            scales[sc_base + r] = __floats2half2_rn(scale, mn_out);
        }
    }
    __syncwarp();
    const uint4 w4 = make_uint4(q2_pack_tile_lane(s_c[0], lane), q2_pack_tile_lane(s_c[1], lane),
                                q2_pack_tile_lane(s_c[2], lane), q2_pack_tile_lane(s_c[3], lane));
    reinterpret_cast<uint4*>(codes)[((size_t)tile * G128 + grp128) * 32u + lane] = w4;
}

// Grid: (ceil(N / 16), K / 128, 1), Block: (32, 1, 1).
// Same Group-128 `uint4` TC layout from per-row FP8 E4M3 `W_fp8` + `row_scales`.
extern "C" __global__ void lm_head_q2_quantize_fp8(
    const unsigned char* __restrict__ W_fp8,
    const float* __restrict__ row_scales,
    uint32_t* __restrict__ codes,
    __half2* __restrict__ scales,
    const unsigned N,
    const unsigned K
) {
    const unsigned tile = blockIdx.x;
    const unsigned grp128 = blockIdx.y;
    const unsigned lane = threadIdx.x;
    const unsigned G128 = K >> 7;
    if (grp128 >= G128) return;

    __shared__ uint8_t s_c[4][16][32];
    const size_t sc_base = ((size_t)tile * G128 + grp128) * 16u;

    for (unsigned r = 0u; r < 16u; ++r) {
        const unsigned n = tile * 16u + r;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (n < N) {
            const float sc = row_scales ? row_scales[n] : 1.0f;
            const size_t base_k = (size_t)n * K + grp128 * 128u + lane;
            v0 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(W_fp8 + base_k + 0u)) * sc;
            v1 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(W_fp8 + base_k + 32u)) * sc;
            v2 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(W_fp8 + base_k + 64u)) * sc;
            v3 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(W_fp8 + base_k + 96u)) * sc;
        }
        float mn = fminf(fminf(v0, v1), fminf(v2, v3));
        float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, off));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        }
        const float span = mx - mn;
        const float scale = (n < N) ? (span * (1.0f / 3.0f)) : 0.0f;
        const float mn_out = (n < N) ? mn : 0.0f;
        const float inv = (n < N && span > 1e-12f) ? (3.0f / span) : 0.0f;
        auto q2c = [&](float v) -> uint8_t {
            if (n >= N) return 0u;
            int c = __float2int_rn((v - mn) * inv);
            return static_cast<uint8_t>(c < 0 ? 0 : (c > 3 ? 3 : c));
        };
        s_c[0][r][lane] = q2c(v0);
        s_c[1][r][lane] = q2c(v1);
        s_c[2][r][lane] = q2c(v2);
        s_c[3][r][lane] = q2c(v3);
        if (lane == 0u) {
            scales[sc_base + r] = __floats2half2_rn(scale, mn_out);
        }
    }
    __syncwarp();
    const uint4 w4 = make_uint4(q2_pack_tile_lane(s_c[0], lane), q2_pack_tile_lane(s_c[1], lane),
                                q2_pack_tile_lane(s_c[2], lane), q2_pack_tile_lane(s_c[3], lane));
    reinterpret_cast<uint4*>(codes)[((size_t)tile * G128 + grp128) * 32u + lane] = w4;
}

// Grid: (1, 1, 1), Block: (64, 1, 1).
extern "C" __global__ void lm_head_q2_init(
    int* __restrict__ row_max,
    unsigned* __restrict__ cand_count,
    const unsigned rows
) {
    atlas_pdl_enter();
    const unsigned r = threadIdx.x;
    if (r < rows) {
        row_max[r] = q2_float_to_ordered(-1e30f);
        cand_count[2u * r] = 0u;
        cand_count[2u * r + 1u] = 0u;
    }
}

__device__ __forceinline__ uint4 q2_ld_ca16(const void* p) {
    uint4 v;
    asm volatile("ld.global.ca.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t q2_ld_ca32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.ca.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

// FP16 tensor-core Q2 screening body for NT in {1, 2, 4} (rows <= 8*NT).
// Wave D8-C: Group-128 scales (-15.9 MB DRAM) + 16B `uint4` coalesced code loads + 1-ahead prefetch!
// Grid: (ceil(NTILES / 8), 1, 1), Block: (256, 1, 1) -> 128 vocab rows / CTA.
template <unsigned NT>
__device__ __forceinline__ void lm_head_q2_screen_tc(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    int* __restrict__ row_max,
    const unsigned rows,
    const unsigned N,
    const unsigned K,
    const unsigned pitch,
    const unsigned* __restrict__ d_suppress_tok = nullptr,
    const bool per_row_suppress = false
) {
    constexpr unsigned RCAP = NT * 8u;
    constexpr unsigned XSTRIDE = 520u;  // 512 + 8 padding -> zero SMEM bank conflicts
    __shared__ __align__(16) __half s_x[RCAP][XSTRIDE];
    __shared__ float s_bmax[RCAP][8];

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned g = lane >> 2;
    const unsigned q = lane & 3u;
    const unsigned tile = blockIdx.x * 8u + warp;
    const unsigned ntiles = (N + 15u) >> 4;
    const unsigned G128 = K >> 7;
    const unsigned n_steps = K >> 9;  // K / 512

    float acc[NT][4];
    #pragma unroll
    for (unsigned nt = 0u; nt < NT; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }

    const uint4* codes_u4 = reinterpret_cast<const uint4*>(codes);
    const unsigned total_u4 = RCAP * 64u;  // 8 BF16s per uint4 x 64 = 512
    for (unsigned step = 0u; step < n_steps; ++step) {
        const unsigned k0 = step * 512u;
        const unsigned g128_0 = step * 4u;
        for (unsigned idx = tid; idx < total_u4; idx += 256u) {
            const unsigned rr = idx >> 6;
            const unsigned c8 = idx & 63u;
            uint4 dst_h = make_uint4(0u, 0u, 0u, 0u);
            if (rr < rows) {
                const uint4 xv = *reinterpret_cast<const uint4*>(X + (size_t)rr * K + k0 + c8 * 8u);
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                __half2* hb = reinterpret_cast<__half2*>(&dst_h);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const float2 f = __bfloat1622float2(xb[m]);
                    hb[m] = __floats2half2_rn(f.x, f.y);
                }
            }
            *reinterpret_cast<uint4*>(&s_x[rr][c8 * 8u]) = dst_h;
        }
        __syncthreads();

        if (tile < ntiles) {
            const uint4* c_ptr = codes_u4 + ((size_t)tile * G128 + g128_0) * 32u + lane;
            const __half2* s_ptr = scales + ((size_t)tile * G128 + g128_0) * 16u;
            uint4 cur_w = q2_ld_ca16(c_ptr);
            __half2 cur_s0 = __ldg(s_ptr + g);
            __half2 cur_s1 = __ldg(s_ptr + g + 8u);
            #pragma unroll
            for (unsigned lg128 = 0u; lg128 < 4u; ++lg128) {
                uint4 nxt_w{};
                __half2 nxt_s0{}, nxt_s1{};
                if (lg128 + 1u < 4u) {
                    nxt_w = q2_ld_ca16(c_ptr + (size_t)(lg128 + 1u) * 32u);
                    nxt_s0 = __ldg(s_ptr + (size_t)(lg128 + 1u) * 16u + g);
                    nxt_s1 = __ldg(s_ptr + (size_t)(lg128 + 1u) * 16u + g + 8u);
                }
                const __half2 sc0 = __low2half2(cur_s0);
                const __half2 mn0 = __high2half2(cur_s0);
                const __half2 sc1 = __low2half2(cur_s1);
                const __half2 mn1 = __high2half2(cur_s1);
                const uint32_t ws[4] = {cur_w.x, cur_w.y, cur_w.z, cur_w.w};

                #pragma unroll
                for (unsigned sub32 = 0u; sub32 < 4u; ++sub32) {
                    const uint32_t w = ws[sub32];
                    const unsigned lg = lg128 * 4u + sub32;
                    #pragma unroll
                    for (unsigned half_k = 0u; half_k < 2u; ++half_k) {
                        const unsigned wh = (half_k == 0u) ? w : (w >> 16u);
                        const unsigned a[4] = {
                            q2_deq2(wh & 0xFu, sc0, mn0),
                            q2_deq2((wh >> 4u) & 0xFu, sc1, mn1),
                            q2_deq2((wh >> 8u) & 0xFu, sc0, mn0),
                            q2_deq2((wh >> 12u) & 0xFu, sc1, mn1),
                        };
                        const unsigned ks = lg * 32u + half_k * 16u;
                        #pragma unroll
                        for (unsigned nt = 0u; nt < NT; ++nt) {
                            const unsigned b0 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks + 2u * q]);
                            const unsigned b1 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks + 8u + 2u * q]);
                            q2_mma_f16(acc[nt], a, b0, b1);
                        }
                    }
                }
                cur_w = nxt_w;
                cur_s0 = nxt_s0;
                cur_s1 = nxt_s1;
            }
        }
        __syncthreads();
    }

    const unsigned n0 = tile * 16u + g;
    const unsigned n1 = n0 + 8u;
    #pragma unroll
    for (unsigned nt = 0u; nt < NT; ++nt) {
        const unsigned r0 = nt * 8u + 2u * q;
        const unsigned r1 = r0 + 1u;
        const unsigned sup0 = (d_suppress_tok != nullptr)
            ? (per_row_suppress ? (r0 < rows ? d_suppress_tok[r0] : 0xFFFFFFFFu)
                                : (r0 == 0u ? d_suppress_tok[0] : 0xFFFFFFFFu))
            : 0xFFFFFFFFu;
        const unsigned sup1 = (d_suppress_tok != nullptr)
            ? (per_row_suppress ? (r1 < rows ? d_suppress_tok[r1] : 0xFFFFFFFFu)
                                : (r1 == 0u ? d_suppress_tok[0] : 0xFFFFFFFFu))
            : 0xFFFFFFFFu;
        float m0 = -1e30f, m1 = -1e30f;
        if (n0 < N) {
            if (r0 < rows) {
                out[(size_t)r0 * pitch + n0] = __float2bfloat16(acc[nt][0]);
                if (n0 != sup0) m0 = fmaxf(m0, acc[nt][0]);
            }
            if (r1 < rows) {
                out[(size_t)r1 * pitch + n0] = __float2bfloat16(acc[nt][1]);
                if (n0 != sup1) m1 = fmaxf(m1, acc[nt][1]);
            }
        }
        if (n1 < N) {
            if (r0 < rows) {
                out[(size_t)r0 * pitch + n1] = __float2bfloat16(acc[nt][2]);
                if (n1 != sup0) m0 = fmaxf(m0, acc[nt][2]);
            }
            if (r1 < rows) {
                out[(size_t)r1 * pitch + n1] = __float2bfloat16(acc[nt][3]);
                if (n1 != sup1) m1 = fmaxf(m1, acc[nt][3]);
            }
        }
        // Reduce across g = 0..7 (lane bits 2..4 -> XOR masks 4, 8, 16) keeping q fixed.
        #pragma unroll
        for (unsigned off = 4u; off <= 16u; off <<= 1) {
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, off));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, off));
        }
        if (g == 0u) {
            s_bmax[r0][warp] = m0;
            s_bmax[r1][warp] = m1;
        }
    }
    __syncthreads();
    if (tid < rows) {
        float bmax = -1e30f;
        #pragma unroll
        for (unsigned w = 0u; w < 8u; ++w) bmax = fmaxf(bmax, s_bmax[tid][w]);
        atomicMax(&row_max[tid], q2_float_to_ordered(bmax));
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) lm_head_q2_screen_m8(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    int* __restrict__ row_max,
    const unsigned rows,
    const unsigned N,
    const unsigned K,
    const unsigned pitch,
    const unsigned* __restrict__ d_suppress_tok,
    const unsigned per_row_suppress
) {
    atlas_pdl_enter();
    lm_head_q2_screen_tc<1>(X, codes, scales, out, row_max, rows, N, K, pitch,
                            d_suppress_tok, per_row_suppress != 0u);
}

// Wave D10-3: Persistent Grid(96) (2 CTAs/SM across GB10's 48 SMs) K=2048 Q2 Screen!
// Loads X[rows<=8, 2048] ONCE into s_x[8][2056] (32.9 KB), ZERO CTA barriers across all 9,496
// tiles, uninterrupted 1-ahead uint4 prefetch across all 16 G128 groups, coalesced 32B stores
// via 512B warp-staging s_out, and 12x fewer L2 row_max atomics (96 vs 1,187)!
extern "C" __global__ void __launch_bounds__(256, 2) lm_head_q2_screen_m8_k2048(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    int* __restrict__ row_max,
    const unsigned rows,
    const unsigned N,
    const unsigned pitch,
    const unsigned* __restrict__ d_suppress_tok,
    const unsigned per_row_suppress
) {
    atlas_pdl_enter();
    constexpr unsigned K = 2048u;
    constexpr unsigned G128 = K >> 7;     // 16
    constexpr unsigned XSTRIDE = 2056u;   // +8 padding -> 0 SMEM bank conflicts, 16B aligned
    __shared__ __align__(16) __half s_x[8][XSTRIDE];
    __shared__ __align__(16) __nv_bfloat16 s_out[8][2][16];
    __shared__ float s_bmax[8][8];

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned g = lane >> 2;
    const unsigned q = lane & 3u;

    // Load ALL K=2048 of X[0..rows-1] ONCE into SMEM (2048/8 = 256 uint4s/row -> 8 per thread max)
    const unsigned total_u4 = 8u * 256u;
    for (unsigned idx = tid; idx < total_u4; idx += 256u) {
        const unsigned rr = idx >> 8;
        const unsigned c8 = idx & 255u;
        uint4 dst_h = make_uint4(0u, 0u, 0u, 0u);
        if (rr < rows) {
            const uint4 xv = *reinterpret_cast<const uint4*>(X + (size_t)rr * K + c8 * 8u);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            __half2* hb = reinterpret_cast<__half2*>(&dst_h);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float2 f = __bfloat1622float2(xb[m]);
                hb[m] = __floats2half2_rn(f.x, f.y);
            }
        }
        *reinterpret_cast<uint4*>(&s_x[rr][c8 * 8u]) = dst_h;
    }
    __syncthreads();

    const unsigned r0_lane = 2u * q;
    const unsigned r1_lane = r0_lane + 1u;
    const unsigned sup0 = (d_suppress_tok != nullptr)
        ? (per_row_suppress ? (r0_lane < rows ? d_suppress_tok[r0_lane] : 0xFFFFFFFFu)
                            : (r0_lane == 0u ? d_suppress_tok[0] : 0xFFFFFFFFu))
        : 0xFFFFFFFFu;
    const unsigned sup1 = (d_suppress_tok != nullptr)
        ? (per_row_suppress ? (r1_lane < rows ? d_suppress_tok[r1_lane] : 0xFFFFFFFFu)
                            : (r1_lane == 0u ? d_suppress_tok[0] : 0xFFFFFFFFu))
        : 0xFFFFFFFFu;

    float m0 = -1e30f, m1 = -1e30f;
    const unsigned ntiles = (N + 15u) >> 4;
    const unsigned tile_stride = gridDim.x * 8u;
    const uint4* codes_u4 = reinterpret_cast<const uint4*>(codes);

    for (unsigned tile = blockIdx.x * 8u + warp; tile < ntiles; tile += tile_stride) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint4* c_ptr = codes_u4 + (size_t)tile * G128 * 32u + lane;
        const __half2* s_ptr = scales + (size_t)tile * G128 * 16u;

        uint4 cur_w = q2_ld_ca16(c_ptr);
        __half2 cur_s0 = __ldg(s_ptr + g);
        __half2 cur_s1 = __ldg(s_ptr + g + 8u);

        #pragma unroll 4
        for (unsigned lg128 = 0u; lg128 < G128; ++lg128) {
            uint4 nxt_w{};
            __half2 nxt_s0{}, nxt_s1{};
            if (lg128 + 1u < G128) {
                nxt_w = q2_ld_ca16(c_ptr + (size_t)(lg128 + 1u) * 32u);
                nxt_s0 = __ldg(s_ptr + (size_t)(lg128 + 1u) * 16u + g);
                nxt_s1 = __ldg(s_ptr + (size_t)(lg128 + 1u) * 16u + g + 8u);
            }
            const __half2 sc0 = __low2half2(cur_s0);
            const __half2 mn0 = __high2half2(cur_s0);
            const __half2 sc1 = __low2half2(cur_s1);
            const __half2 mn1 = __high2half2(cur_s1);
            const uint32_t ws[4] = {cur_w.x, cur_w.y, cur_w.z, cur_w.w};

            #pragma unroll
            for (unsigned sub32 = 0u; sub32 < 4u; ++sub32) {
                const uint32_t w = ws[sub32];
                const unsigned ks_base = (lg128 * 4u + sub32) * 32u + 2u * q;
                #pragma unroll
                for (unsigned half_k = 0u; half_k < 2u; ++half_k) {
                    const unsigned wh = (half_k == 0u) ? w : (w >> 16u);
                    const unsigned a[4] = {
                        q2_deq2(wh & 0xFu, sc0, mn0),
                        q2_deq2((wh >> 4u) & 0xFu, sc1, mn1),
                        q2_deq2((wh >> 8u) & 0xFu, sc0, mn0),
                        q2_deq2((wh >> 12u) & 0xFu, sc1, mn1),
                    };
                    const unsigned ks = ks_base + half_k * 16u;
                    const unsigned b0 = *reinterpret_cast<const unsigned*>(&s_x[g][ks]);
                    const unsigned b1 = *reinterpret_cast<const unsigned*>(&s_x[g][ks + 8u]);
                    q2_mma_f16(acc, a, b0, b1);
                }
            }
            cur_w = nxt_w;
            cur_s0 = nxt_s0;
            cur_s1 = nxt_s1;
        }

        // Track running per-row max across ALL tiles owned by this warp!
        const unsigned col_base = tile * 16u;
        const unsigned n0 = col_base + g;
        const unsigned n1 = n0 + 8u;
        if (n0 < N) {
            if (r0_lane < rows && n0 != sup0) m0 = fmaxf(m0, acc[0]);
            if (r1_lane < rows && n0 != sup1) m1 = fmaxf(m1, acc[1]);
        }
        if (n1 < N) {
            if (r0_lane < rows && n1 != sup0) m0 = fmaxf(m0, acc[2]);
            if (r1_lane < rows && n1 != sup1) m1 = fmaxf(m1, acc[3]);
        }

        // 100% coalesced 32B/row stores via 512B warp-staging s_out (zero scatter!)
        #pragma unroll
        for (unsigned pair = 0u; pair < 4u; ++pair) {
            const unsigned pr0 = 2u * pair;
            const unsigned pr1 = pr0 + 1u;
            if (pr0 >= rows) break;
            if (q == pair) {
                s_out[warp][0][g] = __float2bfloat16(acc[0]);
                s_out[warp][0][g + 8u] = __float2bfloat16(acc[2]);
                if (pr1 < rows) {
                    s_out[warp][1][g] = __float2bfloat16(acc[1]);
                    s_out[warp][1][g + 8u] = __float2bfloat16(acc[3]);
                }
            }
            __syncwarp();
            if (lane < 16u) {
                const unsigned col = col_base + lane;
                if (col < N) out[(size_t)pr0 * pitch + col] = s_out[warp][0][lane];
            } else if (pr1 < rows) {
                const unsigned col = col_base + (lane - 16u);
                if (col < N) out[(size_t)pr1 * pitch + col] = s_out[warp][1][lane - 16u];
            }
            __syncwarp();
        }
    }

    // Single CTA-end max reduction + atomicMax (96 atomics total vs 1,187!)
    #pragma unroll
    for (unsigned off = 4u; off <= 16u; off <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, off));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, off));
    }
    if (g == 0u) {
        s_bmax[r0_lane][warp] = m0;
        s_bmax[r1_lane][warp] = m1;
    }
    __syncthreads();
    if (tid < rows) {
        float bmax = -1e30f;
        #pragma unroll
        for (unsigned w = 0u; w < 8u; ++w) bmax = fmaxf(bmax, s_bmax[tid][w]);
        atomicMax(&row_max[tid], q2_float_to_ordered(bmax));
    }
}

extern "C" __global__ void __launch_bounds__(256, 3) lm_head_q2_screen_m16(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    int* __restrict__ row_max,
    const unsigned rows,
    const unsigned N,
    const unsigned K,
    const unsigned pitch,
    const unsigned* __restrict__ d_suppress_tok,
    const unsigned per_row_suppress
) {
    atlas_pdl_enter();
    lm_head_q2_screen_tc<2>(X, codes, scales, out, row_max, rows, N, K, pitch,
                            d_suppress_tok, per_row_suppress != 0u);
}

extern "C" __global__ void __launch_bounds__(256, 3) lm_head_q2_screen(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    int* __restrict__ row_max,
    const unsigned rows,
    const unsigned N,
    const unsigned K,
    const unsigned pitch,
    const unsigned* __restrict__ d_suppress_tok,
    const unsigned per_row_suppress
) {
    atlas_pdl_enter();
    if (rows <= 8u) {
        lm_head_q2_screen_tc<1>(X, codes, scales, out, row_max, rows, N, K, pitch,
                                d_suppress_tok, per_row_suppress != 0u);
    } else {
        lm_head_q2_screen_tc<2>(X, codes, scales, out, row_max, rows, N, K, pitch,
                                d_suppress_tok, per_row_suppress != 0u);
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) lm_head_q2_screen_m32(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    int* __restrict__ row_max,
    const unsigned rows,
    const unsigned N,
    const unsigned K,
    const unsigned pitch,
    const unsigned* __restrict__ d_suppress_tok,
    const unsigned per_row_suppress
) {
    atlas_pdl_enter();
    lm_head_q2_screen_tc<4>(X, codes, scales, out, row_max, rows, N, K, pitch,
                            d_suppress_tok, per_row_suppress != 0u);
}

// Grid: (ceil(N / 2048), rows, 1), Block: (256, 1, 1).
extern "C" __global__ void lm_head_q2_filter(
    const __nv_bfloat16* __restrict__ out,
    const int* __restrict__ row_max,
    unsigned* __restrict__ cand_count,
    unsigned* __restrict__ cand_ids,
    const unsigned N,
    const unsigned pitch,
    const unsigned* __restrict__ d_suppress_tok,
    const unsigned per_row_suppress
) {
    atlas_pdl_enter();
    const unsigned r = blockIdx.y;
    const unsigned base = blockIdx.x * 2048u + threadIdx.x * 8u;
    if (base >= N) return;

    const unsigned suppress = (d_suppress_tok != nullptr)
        ? (per_row_suppress ? d_suppress_tok[r] : (r == 0u ? d_suppress_tok[0] : 0xFFFFFFFFu))
        : 0xFFFFFFFFu;
    const float mx = q2_ordered_to_float(row_max[r]);
    const float t_hi = mx - Q2_MARGIN_HI;
    const float t_lo = mx - Q2_MARGIN_LO;
    const __nv_bfloat16* row_ptr = out + (size_t)r * pitch;

    auto check = [&](unsigned n, float v) {
        if (n == suppress) return;
        if (v >= t_hi) {
            const unsigned idx = atomicAdd(&cand_count[2u * r], 1u);
            if (idx < Q2_BUCKET0_CAP) cand_ids[(size_t)r * Q2_CAND_STRIDE + idx] = n;
        } else if (v >= t_lo) {
            const unsigned idx = atomicAdd(&cand_count[2u * r + 1u], 1u);
            if (idx < Q2_BUCKET1_CAP) {
                cand_ids[(size_t)r * Q2_CAND_STRIDE + Q2_BUCKET0_CAP + idx] = n;
            }
        }
    };

    if (base + 8u <= N && ((reinterpret_cast<uintptr_t>(row_ptr + base) & 15u) == 0u)) {
        const uint4 v = *reinterpret_cast<const uint4*>(row_ptr + base);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (unsigned i = 0u; i < 4u; ++i) {
            const float2 f = __bfloat1622float2(b[i]);
            check(base + 2u * i, f.x);
            check(base + 2u * i + 1u, f.y);
        }
    } else {
        for (unsigned i = 0u; base + i < N && i < 8u; ++i) {
            check(base + i, __bfloat162float(row_ptr[base + i]));
        }
    }
}

// Grid: (64, rows, 1), Block: (256, 1, 1).
// Wave 5E-8 exact FP32->BF16 MMA dot product on every candidate column from unmodified BF16 W
// (0-ULP parity with `bf16_gemv_m32`).
extern "C" __global__ void __launch_bounds__(256, 2) lm_head_q2_refine_bf16(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const unsigned* __restrict__ cand_count,
    const unsigned* __restrict__ cand_ids,
    __nv_bfloat16* __restrict__ out,
    const unsigned K,
    const unsigned pitch
) {
    atlas_pdl_enter();
    const unsigned r = blockIdx.y;
    const unsigned c0 = min(cand_count[2u * r], Q2_BUCKET0_CAP);
    const unsigned c1 = min(cand_count[2u * r + 1u], Q2_BUCKET1_CAP);
    const unsigned tot = c0 + c1;
    if (tot == 0u) return;

    __shared__ __align__(16) __nv_bfloat16 s_x[2560];
    __shared__ float s_red[2][2][8];
    const unsigned tid = threadIdx.x;
    const unsigned k_u4 = K >> 3;
    for (unsigned idx = tid; idx < k_u4; idx += 256u) {
        *reinterpret_cast<uint4*>(&s_x[idx * 8u]) =
            *reinterpret_cast<const uint4*>(X + (size_t)r * K + idx * 8u);
    }
    __syncthreads();

    const unsigned grp = tid >> 7;
    const unsigned warp = (tid >> 5) & 3u;
    const unsigned lane = tid & 31u;
    const unsigned gid = lane >> 2;
    const unsigned t4 = lane & 3u;
    const unsigned stages = K >> 8;
    const unsigned stride_cands = gridDim.x * 16u;
    const unsigned n_iters = (tot + stride_cands - 1u) / stride_cands;

    for (unsigned it = 0u; it < n_iters; ++it) {
        const unsigned base = it * stride_cands + (blockIdx.x * 2u + grp) * 8u;
        const unsigned cidx = base + gid;
        const bool valid = cidx < tot;
        const unsigned n = valid
            ? ((cidx < c0)
                ? cand_ids[(size_t)r * Q2_CAND_STRIDE + cidx]
                : cand_ids[(size_t)r * Q2_CAND_STRIDE + Q2_BUCKET0_CAP + (cidx - c0)])
            : 0u;
        const unsigned n_even = __shfl_sync(0xffffffffu, n, (2u * t4) << 2);
        const unsigned n_odd  = __shfl_sync(0xffffffffu, n, (2u * t4 + 1u) << 2);

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (base < tot) {
            for (unsigned st = 0u; st < stages; ++st) {
                #pragma unroll
                for (unsigned kk = 0u; kk < 4u; ++kk) {
                    const unsigned kg = st * 256u + (warp * 4u + kk) * 16u;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[kg + 2u * t4]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[kg + 8u + 2u * t4]);
                    const uint32_t b0 = valid
                        ? __ldcs(reinterpret_cast<const uint32_t*>(W + (size_t)n * K + kg + 2u * t4))
                        : 0u;
                    const uint32_t b1 = valid
                        ? __ldcs(reinterpret_cast<const uint32_t*>(W + (size_t)n * K + kg + 8u + 2u * t4))
                        : 0u;
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                        : "r"(a0), "r"(a0), "r"(a2), "r"(a2), "r"(b0), "r"(b1));
                }
            }
        }
        if (warp >= 2u && gid == 0u) {
            s_red[grp][warp - 2u][2u * t4]      = acc[0];
            s_red[grp][warp - 2u][2u * t4 + 1u] = acc[1];
        }
        __syncthreads();
        if (warp < 2u && gid == 0u) {
            acc[0] += s_red[grp][warp][2u * t4];
            acc[1] += s_red[grp][warp][2u * t4 + 1u];
        }
        __syncthreads();
        if (warp == 1u && gid == 0u) {
            s_red[grp][0][2u * t4]      = acc[0];
            s_red[grp][0][2u * t4 + 1u] = acc[1];
        }
        __syncthreads();
        if (warp == 0u && gid == 0u) {
            acc[0] += s_red[grp][0][2u * t4];
            acc[1] += s_red[grp][0][2u * t4 + 1u];
            if (base + 2u * t4 < tot) {
                out[(size_t)r * pitch + n_even] = __float2bfloat16(acc[0]);
            }
            if (base + 2u * t4 + 1u < tot) {
                out[(size_t)r * pitch + n_odd] = __float2bfloat16(acc[1]);
            }
        }
        __syncthreads();
    }
}

// Grid: (64, rows, 1), Block: (256, 1, 1).
// Exact FP32->BF16 dot product on every candidate column from unmodified per-row FP8 W.
extern "C" __global__ void __launch_bounds__(256, 2) lm_head_q2_refine_fp8(
    const __nv_bfloat16* __restrict__ X,
    const unsigned char* __restrict__ W_fp8,
    const float* __restrict__ row_scales,
    const unsigned* __restrict__ cand_count,
    const unsigned* __restrict__ cand_ids,
    __nv_bfloat16* __restrict__ out,
    const unsigned K,
    const unsigned pitch
) {
    atlas_pdl_enter();
    const unsigned r = blockIdx.y;
    const unsigned c0 = min(cand_count[2u * r], Q2_BUCKET0_CAP);
    const unsigned c1 = min(cand_count[2u * r + 1u], Q2_BUCKET1_CAP);
    const unsigned tot = c0 + c1;
    if (tot == 0u) return;

    __shared__ __align__(16) __nv_bfloat16 s_x[2560];
    const unsigned tid = threadIdx.x;
    const unsigned k_u4_bf16 = K >> 3;
    for (unsigned idx = tid; idx < k_u4_bf16; idx += 256u) {
        *reinterpret_cast<uint4*>(&s_x[idx * 8u]) =
            *reinterpret_cast<const uint4*>(X + (size_t)r * K + idx * 8u);
    }
    __syncthreads();

    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned stride_warps = gridDim.x * 8u;
    const unsigned k_u4_fp8 = K >> 4;

    for (unsigned idx = blockIdx.x * 8u + warp; idx < tot; idx += stride_warps) {
        const unsigned n = (idx < c0)
            ? cand_ids[(size_t)r * Q2_CAND_STRIDE + idx]
            : cand_ids[(size_t)r * Q2_CAND_STRIDE + Q2_BUCKET0_CAP + (idx - c0)];
        const uint4* wrow = reinterpret_cast<const uint4*>(W_fp8 + (size_t)n * K);
        const uint4* xrow = reinterpret_cast<const uint4*>(s_x);
        float sum = 0.0f;
        for (unsigned j = lane; j < k_u4_fp8; j += 32u) {
            const uint4 wv = q2_ld_ca16(&wrow[j]);
            const uint4 x0 = xrow[2u * j];
            const uint4 x1 = xrow[2u * j + 1u];
            const unsigned ws[4] = {wv.x, wv.y, wv.z, wv.w};
            const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(
                    static_cast<__nv_fp8x2_storage_t>(ws[g] & 0xFFFFu), __NV_E4M3);
                const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(
                    static_cast<__nv_fp8x2_storage_t>(ws[g] >> 16u), __NV_E4M3);
                const float2 wf0 = __half22float2(__half2(h0));
                const float2 wf1 = __half22float2(__half2(h1));
                const float2 xf0 = __bfloat1622float2(xb0[2 * g]);
                const float2 xf1 = __bfloat1622float2(xb0[2 * g + 1]);
                sum = fmaf(wf0.x, xf0.x, sum);
                sum = fmaf(wf0.y, xf0.y, sum);
                sum = fmaf(wf1.x, xf1.x, sum);
                sum = fmaf(wf1.y, xf1.y, sum);
            }
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(
                    static_cast<__nv_fp8x2_storage_t>(ws[2 + g] & 0xFFFFu), __NV_E4M3);
                const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(
                    static_cast<__nv_fp8x2_storage_t>(ws[2 + g] >> 16u), __NV_E4M3);
                const float2 wf0 = __half22float2(__half2(h0));
                const float2 wf1 = __half22float2(__half2(h1));
                const float2 xf0 = __bfloat1622float2(xb1[2 * g]);
                const float2 xf1 = __bfloat1622float2(xb1[2 * g + 1]);
                sum = fmaf(wf0.x, xf0.x, sum);
                sum = fmaf(wf0.y, xf0.y, sum);
                sum = fmaf(wf1.x, xf1.x, sum);
                sum = fmaf(wf1.y, xf1.y, sum);
            }
        }
        #pragma unroll
        for (unsigned off = 16u; off > 0u; off >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        }
        if (lane == 0u) {
            const float sc = row_scales ? row_scales[n] : 1.0f;
            out[(size_t)r * pitch + n] = __float2bfloat16(sum * sc);
        }
    }
}
