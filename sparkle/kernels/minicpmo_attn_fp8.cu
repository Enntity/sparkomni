// SPDX-License-Identifier: Apache-2.0
//
// SM121 Dense Causal Attention Kernels for MiniCPM-o 5.5 (`nq=16, nkv=2, gqa=8, hd=256`):
//   1. `minicpmo_kv_to_fp8_linear`: converts contiguous BF16 KV cache `[0..total)` to an
//      L2-friendly FP8 E4M3 shadow (`k_fp8 [nkv, pad, 256]`, `v_fp8 [nkv, pad/4, 256]` packed
//      4 tokens per u32) while keeping the resident decode KV cache 100% pure BF16.
//   2. `minicpmo_prefill_attn_fp8_2tok`: 2-token-paired SM121 FP8 Tensor-Core FlashAttention-2
//      (`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32...e4m3.e4m3`).
//      Pairs 2 query tokens x 8 GQA heads = 16 full M-rows per CTA -> 100% Tensor Core
//      utilization (0 padding) and 2x lower KV memory traffic!
//   3. `minicpmo_decode_attn_gqa8_splitk` + `minicpmo_decode_attn_gqa8_combine`:
//      2-warp `m16n8k16` BF16 Tensor-Core GQA=8 Split-K decode/verify (`K=1..16`, `cp.async.ca`,
//      100% MMA utilization with transposed `S^T[16,8] = K[16,256] @ Q^T[256,8]` and
//      `O^T[256,8] = V^T[256,16] @ P^T[16,8]`) + fused `O * sigmoid(gate)` combine!

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#include "atlas_pdl.cuh"

namespace minicpmo_attn {

static constexpr unsigned int kHd = 256u;
static constexpr unsigned int kGqa = 8u;
static constexpr unsigned int kFp8Bc = 32u;
static constexpr unsigned int kFp8KStride = 272u;
static constexpr unsigned int kFp8VStride = 264u;

__device__ __forceinline__ unsigned int pack4_e4m3(float f0, float f1, float f2, float f3) {
  unsigned short h0, h1;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h0) : "f"(f1), "f"(f0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h1) : "f"(f3), "f"(f2));
  return (static_cast<unsigned int>(h1) << 16) | static_cast<unsigned int>(h0);
}

__device__ __forceinline__ float warp_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
  return v;
}

__device__ __forceinline__ float warp_sum(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  return v;
}

__device__ __forceinline__ void cp16_ca(void* smem_ptr, const void* gmem_ptr) {
  const unsigned int sa = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" : : "r"(sa), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp8_ca(void* smem_ptr, const void* gmem_ptr) {
  const unsigned int sa = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" : : "r"(sa), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp16_ca_pred(void* smem_ptr, const void* gmem_ptr, bool ok) {
  const unsigned int sa = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
               : : "r"(sa), "l"(gmem_ptr), "r"(ok ? 16 : 0));
}

__device__ __forceinline__ void cp8_ca_pred(void* smem_ptr, const void* gmem_ptr, bool ok) {
  const unsigned int sa = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
               : : "r"(sa), "l"(gmem_ptr), "r"(ok ? 8 : 0));
}

__device__ __forceinline__ float ex2_fast(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float rcp_fast(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ void mma_fp8_sfa(float (&d)[4], unsigned int a0, unsigned int a1,
                                            unsigned int a2, unsigned int a3, unsigned int b0,
                                            unsigned int b1, unsigned int sfa) {
#if __CUDA_ARCH__ >= 1200
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3."
      "f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(0x7fu));
#else
  (void)sfa;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_fp8_raw(float (&d)[4], unsigned int a0, unsigned int a1,
                                            unsigned int a2, unsigned int a3, unsigned int b0,
                                            unsigned int b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldm_x4(unsigned int& r0, unsigned int& r1, unsigned int& r2,
                                       unsigned int& r3, const void* smem_ptr) {
  const unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void pv_to_ue8m0(float pv_max, unsigned int& ue8, float& inv_ps) {
  const float raw = fmaxf(pv_max * (1.0f / 448.0f), 1.1754944e-38f);
  const unsigned int bits = __float_as_uint(raw);
  unsigned int e = ((bits + 0x7FFFFFu) >> 23) & 0xFFu;
  e = min(max(e, 1u), 254u);
  ue8 = e;
  inv_ps = (pv_max > 0.0f) ? __uint_as_float((254u - e) << 23) : 0.0f;
}

__device__ __forceinline__ unsigned int f32_to_e4m3_fast(float v, float& decoded_out) {
  unsigned short h8;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h8) : "f"(0.0f), "f"(v));
  unsigned int f16x2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(h8));
  decoded_out = __half2float(__ushort_as_half(static_cast<unsigned short>(f16x2 & 0xFFFFu)));
  return static_cast<unsigned int>(h8 & 0xFFu);
}

__device__ __forceinline__ size_t attn_sf_swz_off(unsigned int r, unsigned int kb,
                                                  unsigned int k_pad) {
  return (static_cast<size_t>(r >> 7) * (k_pad >> 2) + (kb >> 2)) * 512u + (r & 31u) * 16u +
         ((r >> 5) & 3u) * 4u + (kb & 3u);
}

__device__ __forceinline__ void mma_fp8_m16n8k32(float (&d)[4], unsigned int a0, unsigned int a1,
                                                 unsigned int a2, unsigned int a3, unsigned int b0,
                                                 unsigned int b1) {
#if __CUDA_ARCH__ >= 1200
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3."
      "f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, {%14}, {0,0}, {%14}, {0,0};"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(d[0]), "f"(d[1]), "f"(d[2]),
        "f"(d[3]), "r"(0x7fu));
#else
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(d[0]), "f"(d[1]), "f"(d[2]),
        "f"(d[3]));
#endif
}

}  // namespace minicpmo_attn

// ── 1. Incremental BF16 KV cache `[start_blk16*16..total)` -> persistent per-head FP8 V16 shadow ──
// K: `[nkv, stride_blks*4, 256]`, V16: `[nkv, stride_blks/4, 256, 16]` (16 tok/uint4; every 8-tok
// sub-block `(blk8>>1, d, (blk8&1)*8)` is 8B-aligned for SMQ2-8 & decode, and every 16-tok block is
// 16B-aligned for Dense `cp16`!).
// Grid: (num_blk16_to_update, nkv, 1). Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) minicpmo_kv_to_fp8_range(
    const __nv_bfloat16* __restrict__ k_cache,  // [max_ctx, nkv, 256]
    const __nv_bfloat16* __restrict__ v_cache,  // [max_ctx, nkv, 256]
    unsigned char* __restrict__ k_fp8,          // [nkv, stride_blks*4, 256]
    unsigned int* __restrict__ v_fp8,           // [nkv, stride_blks/4, 256, 4] (V16: 16 tok/uint4)
    float* __restrict__ k_scale,                // [nkv, stride_blks*4]
    float* __restrict__ v_scale,                // [nkv, stride_blks*4]
    const unsigned int start_blk16, const unsigned int total, const unsigned int nkv,
    const unsigned int stride_blks) {
  atlas_pdl_enter();
  __shared__ unsigned char sV[16][256];

  const unsigned int blk16 = start_blk16 + blockIdx.x;
  const unsigned int kvh = blockIdx.y;
  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;

  const size_t total_pad = static_cast<size_t>(stride_blks) * 4u;
  const size_t stride_blks8 = static_cast<size_t>(stride_blks) >> 1;
  unsigned char* my_k = k_fp8 + static_cast<size_t>(kvh) * total_pad * 256u;
  // Contiguous V8 `[nkv, stride_blks/2, 256, 8B]`: every 8-tok block is 2 KB contiguous in DRAM
  // (eliminates 2x cache-line overfetch in SMQ2 sparse prefill & decode!)
  uint2* my_v8 = reinterpret_cast<uint2*>(v_fp8) + static_cast<size_t>(kvh) * stride_blks8 * 256u;
  float* my_ks = k_scale + static_cast<size_t>(kvh) * total_pad;
  float* my_vs = v_scale + static_cast<size_t>(kvh) * total_pad;

#pragma unroll
  for (unsigned int h = 0u; h < 2u; ++h) {
    const unsigned int sub = h * 8u + warp;
    const unsigned int t = blk16 * 16u + sub;
    if (t < total) {
      const size_t off = (static_cast<size_t>(t) * nkv + kvh) * 256u + lane * 8u;
      const uint4 kw = *reinterpret_cast<const uint4*>(k_cache + off);
      float kf[8];
      kf[0] = __uint_as_float(kw.x << 16);
      kf[1] = __uint_as_float(kw.x & 0xFFFF0000u);
      kf[2] = __uint_as_float(kw.y << 16);
      kf[3] = __uint_as_float(kw.y & 0xFFFF0000u);
      kf[4] = __uint_as_float(kw.z << 16);
      kf[5] = __uint_as_float(kw.z & 0xFFFF0000u);
      kf[6] = __uint_as_float(kw.w << 16);
      kf[7] = __uint_as_float(kw.w & 0xFFFF0000u);
      float amax_k = fmaxf(
          fmaxf(fmaxf(fabsf(kf[0]), fabsf(kf[1])), fmaxf(fabsf(kf[2]), fabsf(kf[3]))),
          fmaxf(fmaxf(fabsf(kf[4]), fabsf(kf[5])), fmaxf(fabsf(kf[6]), fabsf(kf[7]))));
      amax_k = minicpmo_attn::warp_max(amax_k);
      const float ks = amax_k * (1.0f / 448.0f);
      const float inv_ks = (amax_k > 0.0f) ? (448.0f / amax_k) : 0.0f;
      const unsigned int pk0 = minicpmo_attn::pack4_e4m3(kf[0] * inv_ks, kf[1] * inv_ks,
                                                         kf[2] * inv_ks, kf[3] * inv_ks);
      const unsigned int pk1 = minicpmo_attn::pack4_e4m3(kf[4] * inv_ks, kf[5] * inv_ks,
                                                         kf[6] * inv_ks, kf[7] * inv_ks);
      *reinterpret_cast<uint2*>(my_k + static_cast<size_t>(t) * 256u + lane * 8u) =
          make_uint2(pk0, pk1);
      if (lane == 0u) my_ks[t] = ks;

      const uint4 vw = *reinterpret_cast<const uint4*>(v_cache + off);
      float vf[8];
      vf[0] = __uint_as_float(vw.x << 16);
      vf[1] = __uint_as_float(vw.x & 0xFFFF0000u);
      vf[2] = __uint_as_float(vw.y << 16);
      vf[3] = __uint_as_float(vw.y & 0xFFFF0000u);
      vf[4] = __uint_as_float(vw.z << 16);
      vf[5] = __uint_as_float(vw.z & 0xFFFF0000u);
      vf[6] = __uint_as_float(vw.w << 16);
      vf[7] = __uint_as_float(vw.w & 0xFFFF0000u);
      float amax_v = fmaxf(
          fmaxf(fmaxf(fabsf(vf[0]), fabsf(vf[1])), fmaxf(fabsf(vf[2]), fabsf(vf[3]))),
          fmaxf(fmaxf(fabsf(vf[4]), fabsf(vf[5])), fmaxf(fabsf(vf[6]), fabsf(vf[7]))));
      amax_v = minicpmo_attn::warp_max(amax_v);
      const float vs = amax_v * (1.0f / 448.0f);
      const float inv_vs = (amax_v > 0.0f) ? (448.0f / amax_v) : 0.0f;
      const unsigned int pv0 = minicpmo_attn::pack4_e4m3(vf[0] * inv_vs, vf[1] * inv_vs,
                                                         vf[2] * inv_vs, vf[3] * inv_vs);
      const unsigned int pv1 = minicpmo_attn::pack4_e4m3(vf[4] * inv_vs, vf[5] * inv_vs,
                                                         vf[6] * inv_vs, vf[7] * inv_vs);
      *reinterpret_cast<uint2*>(&sV[sub][lane * 8u]) = make_uint2(pv0, pv1);
      if (lane == 0u) my_vs[t] = vs;
    } else {
      *reinterpret_cast<uint2*>(my_k + static_cast<size_t>(t) * 256u + lane * 8u) =
          make_uint2(0u, 0u);
      *reinterpret_cast<uint2*>(&sV[sub][lane * 8u]) = make_uint2(0u, 0u);
      if (lane == 0u) {
        my_ks[t] = 0.0f;
        my_vs[t] = 0.0f;
      }
    }
  }
  __syncthreads();

  const unsigned int d = tid;
  const unsigned int w0 =
      static_cast<unsigned int>(sV[0][d]) | (static_cast<unsigned int>(sV[1][d]) << 8) |
      (static_cast<unsigned int>(sV[2][d]) << 16) | (static_cast<unsigned int>(sV[3][d]) << 24);
  const unsigned int w1 =
      static_cast<unsigned int>(sV[4][d]) | (static_cast<unsigned int>(sV[5][d]) << 8) |
      (static_cast<unsigned int>(sV[6][d]) << 16) | (static_cast<unsigned int>(sV[7][d]) << 24);
  const unsigned int w2 =
      static_cast<unsigned int>(sV[8][d]) | (static_cast<unsigned int>(sV[9][d]) << 8) |
      (static_cast<unsigned int>(sV[10][d]) << 16) | (static_cast<unsigned int>(sV[11][d]) << 24);
  const unsigned int w3 =
      static_cast<unsigned int>(sV[12][d]) | (static_cast<unsigned int>(sV[13][d]) << 8) |
      (static_cast<unsigned int>(sV[14][d]) << 16) | (static_cast<unsigned int>(sV[15][d]) << 24);
  my_v8[static_cast<size_t>(blk16 * 2u + 0u) * 256u + d] = make_uint2(w0, w1);
  my_v8[static_cast<size_t>(blk16 * 2u + 1u) * 256u + d] = make_uint2(w2, w3);
}

// ── 1b. Incremental 64-Token KV Block Bounding Box (`K_mid`, `K_rad`) in FP8 E4M3 ─────────────
// Exact algebraic upper bound identity for every token j in block b:
//   max_{j in b} <q, K[j]> <= <q, K_mid[b]> + <|q|, K_rad[b]>
// Grid: (num_blk64_to_update, nkv, 1), Block: (256, 1, 1) (1 thread per dim d in 0..255).
extern "C" __global__ void __launch_bounds__(256, 2) minicpmo_kv_block_bounds_64(
    const __nv_bfloat16* __restrict__ k_cache,  // [max_ctx, nkv, 256]
    unsigned char* __restrict__ k_mid_fp8,      // [nkv, blk64_stride, 256]
    unsigned char* __restrict__ k_rad_fp8,      // [nkv, blk64_stride, 256]
    float* __restrict__ k_mid_sc,               // [nkv, blk64_stride]
    float* __restrict__ k_rad_sc,               // [nkv, blk64_stride]
    const unsigned int start_blk64, const unsigned int total, const unsigned int nkv,
    const unsigned int blk64_stride) {
  atlas_pdl_enter();
  const unsigned int b = start_blk64 + blockIdx.x;
  const unsigned int kvh = blockIdx.y;
  const unsigned int d = threadIdx.x;
  const unsigned int warp = d >> 5;
  const unsigned int lane = d & 31u;

  const unsigned int t0 = b * 64u;
  const unsigned int t1 = min(total, t0 + 64u);
  const size_t row_stride = static_cast<size_t>(nkv) * 256u;
  const size_t head_off = static_cast<size_t>(kvh) * 256u + d;

  float kmin = 1e30f;
  float kmax = -1e30f;
  for (unsigned int t = t0; t < t1; ++t) {
    const float v = __bfloat162float(k_cache[static_cast<size_t>(t) * row_stride + head_off]);
    kmin = fminf(kmin, v);
    kmax = fmaxf(kmax, v);
  }
  const float mid = (t0 < t1) ? (0.5f * (kmax + kmin)) : 0.0f;
  const float rad = (t0 < t1) ? (0.5f * (kmax - kmin)) : 0.0f;

  float am = minicpmo_attn::warp_max(fabsf(mid));
  float ar = minicpmo_attn::warp_max(rad);
  __shared__ float s_am[8];
  __shared__ float s_ar[8];
  if (lane == 0u) {
    s_am[warp] = am;
    s_ar[warp] = ar;
  }
  __syncthreads();
  if (d < 8u) {
    float vm = s_am[d];
    vm = fmaxf(vm, __shfl_xor_sync(0xFFu, vm, 4));
    vm = fmaxf(vm, __shfl_xor_sync(0xFFu, vm, 2));
    vm = fmaxf(vm, __shfl_xor_sync(0xFFu, vm, 1));
    float vr = s_ar[d];
    vr = fmaxf(vr, __shfl_xor_sync(0xFFu, vr, 4));
    vr = fmaxf(vr, __shfl_xor_sync(0xFFu, vr, 2));
    vr = fmaxf(vr, __shfl_xor_sync(0xFFu, vr, 1));
    if (d == 0u) {
      s_am[0] = vm;
      s_ar[0] = vr;
    }
  }
  __syncthreads();

  const float amax_m = s_am[0];
  const float amax_r = s_ar[0];
  const float inv_m = (amax_m > 0.0f) ? (448.0f / amax_m) : 0.0f;
  const float inv_r = (amax_r > 0.0f) ? (448.0f / amax_r) : 0.0f;

  unsigned short hm, hr;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hm) : "f"(0.0f), "f"(mid * inv_m));
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hr) : "f"(0.0f), "f"(rad * inv_r));

  const size_t blk_idx = static_cast<size_t>(kvh) * blk64_stride + b;
  k_mid_fp8[blk_idx * 256u + d] = static_cast<unsigned char>(hm & 0xFFu);
  k_rad_fp8[blk_idx * 256u + d] = static_cast<unsigned char>(hr & 0xFFu);
  if (d == 0u) {
    k_mid_sc[blk_idx] = amax_m * (1.0f / 448.0f);
    k_rad_sc[blk_idx] = amax_r * (1.0f / 448.0f);
  }
}

// ── 1c. Exact Bounding-Box Margin-Normalized Top-K Block Selector (32 Q-tok/CTA) ────────────
// Computes per-block score over ALL 32 Q-tokens x 8 GQA heads = 256 M-rows (zero query dilution!):
//   U(r, h, b) = <Q[r,h], K_mid[b]> + rad_w * <|Q[r,h]|, K_rad[b]>
//   score[b]   = max_{r in 0..31, h in 0..7} (U(r, h, b) - local_sink_max(r, h))
// Uses 1-cycle `qf & 0x7F7F7F7Fu` for exact FP8 |Q|, keeps all scores in dynamic SMEM (zero
// global score buffer!), selects exact Top-K distant blocks in registers, bitonic-sorts ascending,
// and emits `[0..sink-1 | sorted topk_dist | local_start..n_causal-1]`.
// Grid: (ceil(num_tokens / 32), nkv, 1), Block: (256, 1, 1), Dynamic SMEM: sizeof(BlockSelectSmem).
struct __align__(16) BlockSelectSmem {
  union {
    unsigned char q[8][16][256];
    struct {
      unsigned char mid[2][32][272];
      unsigned char rad[2][32][272];
    } kr;
  } u;
  float scores[4096];
  float qscale[8][16];
  float ks_mid[2][32];
  float ks_rad[2][32];
  float warp_max[8][32];
  float top_v[8];
  unsigned int top_i[8];
  unsigned short picked[64];
};

extern "C" __global__ void __launch_bounds__(256, 1) minicpmo_attn_block_select_64(
    const __nv_bfloat16* __restrict__ Q,          // [num_tokens, nq, 256]
    const unsigned char* __restrict__ k_mid_fp8,  // [nkv, blk64_stride, 256]
    const unsigned char* __restrict__ k_rad_fp8,  // [nkv, blk64_stride, 256]
    const float* __restrict__ k_mid_sc,           // [nkv, blk64_stride]
    const float* __restrict__ k_rad_sc,           // [nkv, blk64_stride]
    unsigned short* __restrict__ blk_lists,       // [num_q_groups, nkv, blk_list_stride]
    unsigned short* __restrict__ blk_counts,      // [num_q_groups, nkv]
    const unsigned int num_tokens, const unsigned int start_pos, const unsigned int nq,
    const unsigned int nkv, const unsigned int blk64_stride, const unsigned int blk_list_stride,
    const unsigned int sink_blks, const unsigned int local_blks, const unsigned int topk_dist,
    const float inv_sqrt_d, const float rad_weight) {
  atlas_pdl_enter();
  using namespace minicpmo_attn;

  const unsigned int q_group = blockIdx.x;
  const unsigned int kvh = blockIdx.y;
  const unsigned int cta_r0 = q_group * 32u;
  if (cta_r0 >= num_tokens) return;

  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int gid = lane >> 2;
  const unsigned int t4 = lane & 3u;

  const unsigned int cta_last_r = min(num_tokens - 1u, cta_r0 + 31u);
  const unsigned int max_kv = start_pos + cta_last_r + 1u;
  const unsigned int n_causal_blks = (max_kv + 63u) >> 6;
  const unsigned int local_start =
      (n_causal_blks > local_blks) ? (n_causal_blks - local_blks) : 0u;

  const size_t out_idx = static_cast<size_t>(q_group) * nkv + kvh;
  unsigned short* my_list = blk_lists + out_idx * blk_list_stride;
  unsigned short* my_cnt = blk_counts + out_idx;

  // Fast path: all causal blocks fit inside dense/sparse budget -> exact dense list!
  if (local_start <= sink_blks + topk_dist) {
    for (unsigned int i = tid; i < n_causal_blks; i += 256u) {
      my_list[i] = static_cast<unsigned short>(i);
    }
    if (tid == 0u) *my_cnt = static_cast<unsigned short>(n_causal_blks);
    return;
  }

  extern __shared__ __align__(16) unsigned char raw_smem[];
  BlockSelectSmem* sm = reinterpret_cast<BlockSelectSmem*>(raw_smem);

  const unsigned int r0 = cta_r0 + warp * 4u;
  const unsigned int r1 = r0 + 1u;
  const unsigned int r2 = r0 + 2u;
  const unsigned int r3 = r0 + 3u;
  const bool has0 = (r0 < num_tokens);
  const bool has1 = (r1 < num_tokens);
  const bool has2 = (r2 < num_tokens);
  const bool has3 = (r3 < num_tokens);
  const unsigned int pos0 = start_pos + r0;
  const unsigned int pos1 = start_pos + r1;
  const unsigned int pos2 = start_pos + r2;
  const unsigned int pos3 = start_pos + r3;

  // Helper: quantize 2 tokens (ta, tb) x 8 GQA heads into FP8 register array qf[8][4]
  auto quant_q_pair = [&](unsigned int ta, bool va, unsigned int tb, bool vb,
                          unsigned int (&qf)[8][4], float& qsa, float& qsb) {
#pragma unroll
    for (unsigned int m = 0u; m < 16u; ++m) {
      const bool is_b = (m >= 8u);
      const unsigned int tok = is_b ? tb : ta;
      const bool valid = is_b ? vb : va;
      const unsigned int qh = kvh * kGqa + (m & 7u);
      if (valid) {
        const __nv_bfloat16* qp = Q + (static_cast<size_t>(tok) * nq + qh) * kHd + lane * 8u;
        const uint4 qw = *reinterpret_cast<const uint4*>(qp);
        float qv[8];
        qv[0] = __uint_as_float(qw.x << 16);
        qv[1] = __uint_as_float(qw.x & 0xFFFF0000u);
        qv[2] = __uint_as_float(qw.y << 16);
        qv[3] = __uint_as_float(qw.y & 0xFFFF0000u);
        qv[4] = __uint_as_float(qw.z << 16);
        qv[5] = __uint_as_float(qw.z & 0xFFFF0000u);
        qv[6] = __uint_as_float(qw.w << 16);
        qv[7] = __uint_as_float(qw.w & 0xFFFF0000u);
        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(qv[0]), fabsf(qv[1])), fmaxf(fabsf(qv[2]), fabsf(qv[3]))),
            fmaxf(fmaxf(fabsf(qv[4]), fabsf(qv[5])), fmaxf(fabsf(qv[6]), fabsf(qv[7]))));
        amax = warp_max(amax);
        const float inv_qs = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
        const unsigned int pq0 =
            pack4_e4m3(qv[0] * inv_qs, qv[1] * inv_qs, qv[2] * inv_qs, qv[3] * inv_qs);
        const unsigned int pq1 =
            pack4_e4m3(qv[4] * inv_qs, qv[5] * inv_qs, qv[6] * inv_qs, qv[7] * inv_qs);
        *reinterpret_cast<uint2*>(&sm->u.q[warp][m][lane * 8u]) = make_uint2(pq0, pq1);
        if (lane == 0u) sm->qscale[warp][m] = (amax * (1.0f / 448.0f)) * inv_sqrt_d;
      } else {
        *reinterpret_cast<uint2*>(&sm->u.q[warp][m][lane * 8u]) = make_uint2(0u, 0u);
        if (lane == 0u) sm->qscale[warp][m] = 0.0f;
      }
    }
    __syncwarp();
#pragma unroll
    for (unsigned int ks = 0u; ks < 8u; ++ks) {
      const unsigned int k0 = ks * 32u + t4 * 4u;
      const unsigned int k1 = k0 + 16u;
      qf[ks][0] = *reinterpret_cast<const unsigned int*>(&sm->u.q[warp][gid][k0]);
      qf[ks][1] = *reinterpret_cast<const unsigned int*>(&sm->u.q[warp][gid + 8u][k0]);
      qf[ks][2] = *reinterpret_cast<const unsigned int*>(&sm->u.q[warp][gid][k1]);
      qf[ks][3] = *reinterpret_cast<const unsigned int*>(&sm->u.q[warp][gid + 8u][k1]);
    }
    qsa = sm->qscale[warp][gid];
    qsb = sm->qscale[warp][gid + 8u];
    __syncwarp();
  };

  unsigned int qf0[8][4], qf1[8][4];
  float qs0 = 0.0f, qs1 = 0.0f, qs2 = 0.0f, qs3 = 0.0f;
  quant_q_pair(r0, has0, r1, has1, qf0, qs0, qs1);
  quant_q_pair(r2, has2, r3, has3, qf1, qs2, qs3);
  __syncthreads();  // Safe to overwrite sm->u.q with sm->u.kr!

  const size_t kvh_blk_off = static_cast<size_t>(kvh) * blk64_stride;
  const unsigned char* my_mid = k_mid_fp8 + kvh_blk_off * 256u;
  const unsigned char* my_rad = k_rad_fp8 + kvh_blk_off * 256u;
  const float* my_ms = k_mid_sc + kvh_blk_off;
  const float* my_rs = k_rad_sc + kvh_blk_off;
  const bool use_rad = (rad_weight > 0.0f);

  // Pass 0: Load 32 reference blocks (sink + local window) to compute per-row baseline `lmax0..3`
  {
    const unsigned int n_ref = min(32u, sink_blks + (n_causal_blks - local_start));
#pragma unroll
    for (unsigned int c = 0u; c < 2u; ++c) {
      const unsigned int idx = c * 256u + tid;
      const unsigned int row = idx >> 4;
      const unsigned int col16 = (idx & 15u) << 4;
      if (row < n_ref) {
        const unsigned int b_id =
            (row < sink_blks) ? row : (local_start + (row - sink_blks));
        cp16_ca(&sm->u.kr.mid[0][row][col16], my_mid + static_cast<size_t>(b_id) * 256u + col16);
        if (use_rad) {
          cp16_ca(&sm->u.kr.rad[0][row][col16], my_rad + static_cast<size_t>(b_id) * 256u + col16);
        }
      } else {
        *reinterpret_cast<uint4*>(&sm->u.kr.mid[0][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
        if (use_rad) {
          *reinterpret_cast<uint4*>(&sm->u.kr.rad[0][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    if (tid < 32u) {
      if (tid < n_ref) {
        const unsigned int b_id =
            (tid < sink_blks) ? tid : (local_start + (tid - sink_blks));
        sm->ks_mid[0][tid] = my_ms[b_id];
        sm->ks_rad[0][tid] = use_rad ? (my_rs[b_id] * rad_weight) : 0.0f;
      } else {
        sm->ks_mid[0][tid] = 0.0f;
        sm->ks_rad[0][tid] = 0.0f;
      }
    }
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
  }
  __syncthreads();

  float lmax0 = -1e30f, lmax1 = -1e30f, lmax2 = -1e30f, lmax3 = -1e30f;
  {
    const unsigned int n_ref = min(32u, sink_blks + (n_causal_blks - local_start));
#pragma unroll
    for (unsigned int nt = 0u; nt < 4u; ++nt) {
      float m0[4] = {0.f, 0.f, 0.f, 0.f}, r0a[4] = {0.f, 0.f, 0.f, 0.f};
      float m1[4] = {0.f, 0.f, 0.f, 0.f}, r1a[4] = {0.f, 0.f, 0.f, 0.f};
      const unsigned char* km_row = &sm->u.kr.mid[0][nt * 8u + gid][0];
      const unsigned char* kr_row = &sm->u.kr.rad[0][nt * 8u + gid][0];
#pragma unroll
      for (unsigned int ks = 0u; ks < 8u; ++ks) {
        const unsigned int k0 = ks * 32u + t4 * 4u;
        const unsigned int bm0 = *reinterpret_cast<const unsigned int*>(km_row + k0);
        const unsigned int bm1 = *reinterpret_cast<const unsigned int*>(km_row + k0 + 16u);
        mma_fp8_m16n8k32(m0, qf0[ks][0], qf0[ks][1], qf0[ks][2], qf0[ks][3], bm0, bm1);
        mma_fp8_m16n8k32(m1, qf1[ks][0], qf1[ks][1], qf1[ks][2], qf1[ks][3], bm0, bm1);
        if (use_rad) {
          const unsigned int br0 = *reinterpret_cast<const unsigned int*>(kr_row + k0);
          const unsigned int br1 = *reinterpret_cast<const unsigned int*>(kr_row + k0 + 16u);
          mma_fp8_m16n8k32(r0a, qf0[ks][0] & 0x7F7F7F7Fu, qf0[ks][1] & 0x7F7F7F7Fu,
                           qf0[ks][2] & 0x7F7F7F7Fu, qf0[ks][3] & 0x7F7F7F7Fu, br0, br1);
          mma_fp8_m16n8k32(r1a, qf1[ks][0] & 0x7F7F7F7Fu, qf1[ks][1] & 0x7F7F7F7Fu,
                           qf1[ks][2] & 0x7F7F7F7Fu, qf1[ks][3] & 0x7F7F7F7Fu, br0, br1);
        }
      }
      const unsigned int c0 = nt * 8u + t4 * 2u;
      const unsigned int c1 = c0 + 1u;
      const float kms0 = sm->ks_mid[0][c0], kms1 = sm->ks_mid[0][c1];
      const float krs0 = sm->ks_rad[0][c0], krs1 = sm->ks_rad[0][c1];
      const unsigned int b0 = (c0 < sink_blks) ? c0 : (local_start + (c0 - sink_blks));
      const unsigned int b1 = (c1 < sink_blks) ? c1 : (local_start + (c1 - sink_blks));
      if (c0 < n_ref) {
        if (has0 && b0 * 64u <= pos0) lmax0 = fmaxf(lmax0, qs0 * (m0[0] * kms0 + r0a[0] * krs0));
        if (has1 && b0 * 64u <= pos1) lmax1 = fmaxf(lmax1, qs1 * (m0[2] * kms0 + r0a[2] * krs0));
        if (has2 && b0 * 64u <= pos2) lmax2 = fmaxf(lmax2, qs2 * (m1[0] * kms0 + r1a[0] * krs0));
        if (has3 && b0 * 64u <= pos3) lmax3 = fmaxf(lmax3, qs3 * (m1[2] * kms0 + r1a[2] * krs0));
      }
      if (c1 < n_ref) {
        if (has0 && b1 * 64u <= pos0) lmax0 = fmaxf(lmax0, qs0 * (m0[1] * kms1 + r0a[1] * krs1));
        if (has1 && b1 * 64u <= pos1) lmax1 = fmaxf(lmax1, qs1 * (m0[3] * kms1 + r0a[3] * krs1));
        if (has2 && b1 * 64u <= pos2) lmax2 = fmaxf(lmax2, qs2 * (m1[1] * kms1 + r1a[1] * krs1));
        if (has3 && b1 * 64u <= pos3) lmax3 = fmaxf(lmax3, qs3 * (m1[3] * kms1 + r1a[3] * krs1));
      }
    }
    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xFFFFFFFFu, lmax0, 1));
    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xFFFFFFFFu, lmax0, 2));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xFFFFFFFFu, lmax1, 1));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xFFFFFFFFu, lmax1, 2));
    lmax2 = fmaxf(lmax2, __shfl_xor_sync(0xFFFFFFFFu, lmax2, 1));
    lmax2 = fmaxf(lmax2, __shfl_xor_sync(0xFFFFFFFFu, lmax2, 2));
    lmax3 = fmaxf(lmax3, __shfl_xor_sync(0xFFFFFFFFu, lmax3, 1));
    lmax3 = fmaxf(lmax3, __shfl_xor_sync(0xFFFFFFFFu, lmax3, 2));
  }
  __syncthreads();

  // Pass 1: Score all `n_dist` distant blocks `[sink_blks .. local_start)` with double-buffered cp.async
  const unsigned int n_dist = local_start - sink_blks;
  const unsigned int n_tiles = (n_dist + 31u) >> 5;

  auto load_dist_tile = [&](unsigned int tile_i, unsigned int buf) {
    const unsigned int i0 = tile_i * 32u;
#pragma unroll
    for (unsigned int c = 0u; c < 2u; ++c) {
      const unsigned int idx = c * 256u + tid;
      const unsigned int row = idx >> 4;
      const unsigned int col16 = (idx & 15u) << 4;
      const unsigned int di = i0 + row;
      if (di < n_dist) {
        const size_t b_id = sink_blks + di;
        cp16_ca(&sm->u.kr.mid[buf][row][col16], my_mid + b_id * 256u + col16);
        if (use_rad) {
          cp16_ca(&sm->u.kr.rad[buf][row][col16], my_rad + b_id * 256u + col16);
        }
      } else {
        *reinterpret_cast<uint4*>(&sm->u.kr.mid[buf][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
        if (use_rad) {
          *reinterpret_cast<uint4*>(&sm->u.kr.rad[buf][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    if (tid < 32u) {
      const unsigned int di = i0 + tid;
      if (di < n_dist) {
        const size_t b_id = sink_blks + di;
        sm->ks_mid[buf][tid] = my_ms[b_id];
        sm->ks_rad[buf][tid] = use_rad ? (my_rs[b_id] * rad_weight) : 0.0f;
      } else {
        sm->ks_mid[buf][tid] = 0.0f;
        sm->ks_rad[buf][tid] = 0.0f;
      }
    }
    asm volatile("cp.async.commit_group;");
  };

  load_dist_tile(0u, 0u);
  asm volatile("cp.async.wait_group 0;");
  __syncthreads();

  for (unsigned int ti = 0u; ti < n_tiles; ++ti) {
    const unsigned int buf = ti & 1u;
    const bool has_next = (ti + 1u < n_tiles);
    if (has_next) {
      load_dist_tile(ti + 1u, buf ^ 1u);
    }

#pragma unroll
    for (unsigned int nt = 0u; nt < 4u; ++nt) {
      float m0[4] = {0.f, 0.f, 0.f, 0.f}, r0a[4] = {0.f, 0.f, 0.f, 0.f};
      float m1[4] = {0.f, 0.f, 0.f, 0.f}, r1a[4] = {0.f, 0.f, 0.f, 0.f};
      const unsigned char* km_row = &sm->u.kr.mid[buf][nt * 8u + gid][0];
      const unsigned char* kr_row = &sm->u.kr.rad[buf][nt * 8u + gid][0];
#pragma unroll
      for (unsigned int ks = 0u; ks < 8u; ++ks) {
        const unsigned int k0 = ks * 32u + t4 * 4u;
        const unsigned int bm0 = *reinterpret_cast<const unsigned int*>(km_row + k0);
        const unsigned int bm1 = *reinterpret_cast<const unsigned int*>(km_row + k0 + 16u);
        mma_fp8_m16n8k32(m0, qf0[ks][0], qf0[ks][1], qf0[ks][2], qf0[ks][3], bm0, bm1);
        mma_fp8_m16n8k32(m1, qf1[ks][0], qf1[ks][1], qf1[ks][2], qf1[ks][3], bm0, bm1);
        if (use_rad) {
          const unsigned int br0 = *reinterpret_cast<const unsigned int*>(kr_row + k0);
          const unsigned int br1 = *reinterpret_cast<const unsigned int*>(kr_row + k0 + 16u);
          mma_fp8_m16n8k32(r0a, qf0[ks][0] & 0x7F7F7F7Fu, qf0[ks][1] & 0x7F7F7F7Fu,
                           qf0[ks][2] & 0x7F7F7F7Fu, qf0[ks][3] & 0x7F7F7F7Fu, br0, br1);
          mma_fp8_m16n8k32(r1a, qf1[ks][0] & 0x7F7F7F7Fu, qf1[ks][1] & 0x7F7F7F7Fu,
                           qf1[ks][2] & 0x7F7F7F7Fu, qf1[ks][3] & 0x7F7F7F7Fu, br0, br1);
        }
      }
      const unsigned int c0 = nt * 8u + t4 * 2u;
      const unsigned int c1 = c0 + 1u;
      const float kms0 = sm->ks_mid[buf][c0], kms1 = sm->ks_mid[buf][c1];
      const float krs0 = sm->ks_rad[buf][c0], krs1 = sm->ks_rad[buf][c1];
      float sc0 = -1e30f;
      float sc1 = -1e30f;
      if (has0) {
        sc0 = fmaxf(sc0, qs0 * (m0[0] * kms0 + r0a[0] * krs0) - lmax0);
        sc1 = fmaxf(sc1, qs0 * (m0[1] * kms1 + r0a[1] * krs1) - lmax0);
      }
      if (has1) {
        sc0 = fmaxf(sc0, qs1 * (m0[2] * kms0 + r0a[2] * krs0) - lmax1);
        sc1 = fmaxf(sc1, qs1 * (m0[3] * kms1 + r0a[3] * krs1) - lmax1);
      }
      if (has2) {
        sc0 = fmaxf(sc0, qs2 * (m1[0] * kms0 + r1a[0] * krs0) - lmax2);
        sc1 = fmaxf(sc1, qs2 * (m1[1] * kms1 + r1a[1] * krs1) - lmax2);
      }
      if (has3) {
        sc0 = fmaxf(sc0, qs3 * (m1[2] * kms0 + r1a[2] * krs0) - lmax3);
        sc1 = fmaxf(sc1, qs3 * (m1[3] * kms1 + r1a[3] * krs1) - lmax3);
      }
      // Reduce across all 8 GQA heads (gid = 0..7 share the same t4, lanes spaced by 4!)
      sc0 = fmaxf(sc0, __shfl_xor_sync(0xFFFFFFFFu, sc0, 4));
      sc0 = fmaxf(sc0, __shfl_xor_sync(0xFFFFFFFFu, sc0, 8));
      sc0 = fmaxf(sc0, __shfl_xor_sync(0xFFFFFFFFu, sc0, 16));
      sc1 = fmaxf(sc1, __shfl_xor_sync(0xFFFFFFFFu, sc1, 4));
      sc1 = fmaxf(sc1, __shfl_xor_sync(0xFFFFFFFFu, sc1, 8));
      sc1 = fmaxf(sc1, __shfl_xor_sync(0xFFFFFFFFu, sc1, 16));
      if (gid == 0u) {
        sm->warp_max[warp][c0] = sc0;
        sm->warp_max[warp][c1] = sc1;
      }
    }
    if (has_next) {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

    if (tid < 32u && ti * 32u + tid < n_dist) {
      float mx = sm->warp_max[0][tid];
#pragma unroll
      for (int w = 1; w < 8; ++w) mx = fmaxf(mx, sm->warp_max[w][tid]);
      sm->scores[ti * 32u + tid] = mx;
    }
    __syncthreads();
  }

  // Pass 2: Exact register-resident Top-K distant block selection (up to 64 picked, 0 SMEM reads!)
  float reg_s[16];
  const unsigned int n_per_thr = (n_dist + 255u) >> 8;
#pragma unroll
  for (unsigned int k = 0u; k < 16u; ++k) {
    const unsigned int idx = (k << 8) + tid;
    reg_s[k] = (k < n_per_thr && idx < n_dist) ? sm->scores[idx] : -1e30f;
  }

  const unsigned int k_pick = min(topk_dist, 64u);
  for (unsigned int sel = 0u; sel < k_pick; ++sel) {
    float bv = -1e30f;
    unsigned int bi = 0xFFFFFFFFu;
#pragma unroll
    for (unsigned int k = 0u; k < 16u; ++k) {
      if (k < n_per_thr && reg_s[k] > bv) {
        bv = reg_s[k];
        bi = (k << 8) + tid;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
      const unsigned int oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0u) {
      sm->top_v[warp] = bv;
      sm->top_i[warp] = bi;
    }
    __syncthreads();
    if (tid == 0u) {
      float mv = -1e30f;
      unsigned int mi = 0u;
      for (int w = 0; w < 8; ++w) {
        if (sm->top_v[w] > mv || (sm->top_v[w] == mv && sm->top_i[w] < mi)) {
          mv = sm->top_v[w];
          mi = sm->top_i[w];
        }
      }
      sm->picked[sel] = static_cast<unsigned short>(sink_blks + mi);
      sm->top_i[0] = mi;
    }
    __syncthreads();
    const unsigned int win_i = sm->top_i[0];
    if ((win_i & 255u) == tid) {
      reg_s[win_i >> 8] = -1e30f;
    }
  }

  // Sort picked[0..k_pick-1] strictly ascending via 64-element parallel bitonic sort in SMEM
  if (tid < 64u && tid >= k_pick) sm->picked[tid] = 0xFFFFu;
  __syncthreads();
  for (unsigned int sz = 2u; sz <= 64u; sz <<= 1) {
    for (unsigned int st = sz >> 1; st > 0u; st >>= 1) {
      if (tid < 32u) {
        const unsigned int pos = ((tid / st) * (st << 1)) + (tid % st);
        const unsigned int partner = pos + st;
        const bool asc = ((pos & sz) == 0u);
        const unsigned short a = sm->picked[pos];
        const unsigned short b = sm->picked[partner];
        if (asc ? (a > b) : (a < b)) {
          sm->picked[pos] = b;
          sm->picked[partner] = a;
        }
      }
      __syncthreads();
    }
  }

  // Emit strictly ascending block list: [0..sink-1 | sorted topk_dist | local_start..n_causal-1]
  const unsigned int n_local = n_causal_blks - local_start;
  if (tid < sink_blks) my_list[tid] = static_cast<unsigned short>(tid);
  if (tid < k_pick) my_list[sink_blks + tid] = sm->picked[tid];
  if (tid < n_local) {
    my_list[sink_blks + k_pick + tid] = static_cast<unsigned short>(local_start + tid);
  }
  if (tid == 0u) *my_cnt = static_cast<unsigned short>(sink_blks + k_pick + n_local);
}

// ── 2. 2-Token-Paired SM121 FP8 Tensor-Core Causal FlashAttention-2 (HD=256) ─
// Packs 2 query rows (r0 = 2*blockIdx.x, r1 = r0+1) x 8 GQA heads = 16 M-rows!
// Grid: (ceil(num_tokens / 2), nkv, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 2) minicpmo_prefill_attn_fp8_2tok(
    const __nv_bfloat16* __restrict__ Q,       // [num_tokens, nq, 256]
    const unsigned char* __restrict__ k_fp8,   // [nkv, n_blocks*4, 256]
    const unsigned int* __restrict__ v_fp8,    // [nkv, n_blocks, 256]
    const float* __restrict__ k_scale,         // [nkv, n_blocks*4]
    const float* __restrict__ v_scale,         // [nkv, n_blocks*4]
    __nv_bfloat16* __restrict__ O,             // [num_tokens, nq, 256]
    const unsigned int num_tokens, const unsigned int start_pos, const unsigned int nq,
    const unsigned int nkv, const unsigned int n_blocks, const float inv_sqrt_d) {
  atlas_pdl_enter();
  using namespace minicpmo_attn;

  const unsigned int r0 = blockIdx.x * 2u;
  if (r0 >= num_tokens) return;
  const unsigned int r1 = r0 + 1u;
  const bool has_r1 = (r1 < num_tokens);
  const unsigned int kvh = blockIdx.y;
  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int gid = lane >> 2;
  const unsigned int t4 = lane & 3u;

  const unsigned int pos0 = start_pos + r0;
  const unsigned int pos1 = has_r1 ? (start_pos + r1) : pos0;
  const unsigned int max_kv = pos1 + 1u;
  const unsigned int num_kv_blocks = (max_kv + kFp8Bc - 1u) / kFp8Bc;

  const size_t total_pad = static_cast<size_t>(n_blocks) * 4u;
  const unsigned int stride_blks8 = n_blocks >> 1;
  const unsigned char* my_k = k_fp8 + static_cast<size_t>(kvh) * total_pad * 256u;
  const uint2* my_v8 =
      reinterpret_cast<const uint2*>(v_fp8) + static_cast<size_t>(kvh) * stride_blks8 * 256u;
  const float* my_ks = k_scale + static_cast<size_t>(kvh) * total_pad;
  const float* my_vs = v_scale + static_cast<size_t>(kvh) * total_pad;

  __shared__ __align__(16) unsigned char smem_K[2][kFp8Bc][kFp8KStride];
  __shared__ __align__(16) union {
    unsigned char q[16][kHd];
    unsigned char vt[kHd][40];
  } smem_qv;
  __shared__ float smem_Qscale[16];
  __shared__ float smem_S[16][36];
  __shared__ __align__(16) unsigned char smem_P[16][36];
  __shared__ float smem_Ks[2][kFp8Bc];
  __shared__ float smem_Vs[2][kFp8Bc];
  __shared__ float smem_Pscale[16];
  __shared__ float smem_exp_old[16];
  __shared__ float smem_l[16];

  // Quantize 16 query rows: rows 0..7 = token r0's 8 GQA heads, rows 8..15 = token r1's 8 heads.
#pragma unroll
  for (unsigned int hi = 0u; hi < 4u; ++hi) {
    const unsigned int m = warp * 4u + hi;
    const bool is_tok1 = (m >= 8u);
    const unsigned int tok = is_tok1 ? r1 : r0;
    const unsigned int qh = kvh * kGqa + (m & 7u);
    if (!is_tok1 || has_r1) {
      const __nv_bfloat16* qp = Q + (static_cast<size_t>(tok) * nq + qh) * kHd + lane * 8u;
      const uint4 qw = *reinterpret_cast<const uint4*>(qp);
      float qf_val[8];
      qf_val[0] = __uint_as_float(qw.x << 16);
      qf_val[1] = __uint_as_float(qw.x & 0xFFFF0000u);
      qf_val[2] = __uint_as_float(qw.y << 16);
      qf_val[3] = __uint_as_float(qw.y & 0xFFFF0000u);
      qf_val[4] = __uint_as_float(qw.z << 16);
      qf_val[5] = __uint_as_float(qw.z & 0xFFFF0000u);
      qf_val[6] = __uint_as_float(qw.w << 16);
      qf_val[7] = __uint_as_float(qw.w & 0xFFFF0000u);
      float amax = fmaxf(
          fmaxf(fmaxf(fabsf(qf_val[0]), fabsf(qf_val[1])),
                fmaxf(fabsf(qf_val[2]), fabsf(qf_val[3]))),
          fmaxf(fmaxf(fabsf(qf_val[4]), fabsf(qf_val[5])),
                fmaxf(fabsf(qf_val[6]), fabsf(qf_val[7]))));
      amax = warp_max(amax);
      const float inv_qs = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
      const unsigned int pq0 = pack4_e4m3(qf_val[0] * inv_qs, qf_val[1] * inv_qs,
                                          qf_val[2] * inv_qs, qf_val[3] * inv_qs);
      const unsigned int pq1 = pack4_e4m3(qf_val[4] * inv_qs, qf_val[5] * inv_qs,
                                          qf_val[6] * inv_qs, qf_val[7] * inv_qs);
      *reinterpret_cast<uint2*>(&smem_qv.q[m][lane * 8u]) = make_uint2(pq0, pq1);
      if (lane == 0u) smem_Qscale[m] = (amax * (1.0f / 448.0f)) * inv_sqrt_d;
    } else {
      *reinterpret_cast<uint2*>(&smem_qv.q[m][lane * 8u]) = make_uint2(0u, 0u);
      if (lane == 0u) smem_Qscale[m] = 0.0f;
    }
  }
  __syncthreads();

  unsigned int qf[8][4];
#pragma unroll
  for (unsigned int ks = 0u; ks < 8u; ++ks) {
    const unsigned int k0 = ks * 32u + t4 * 4u;
    const unsigned int k1 = k0 + 16u;
    qf[ks][0] = *reinterpret_cast<const unsigned int*>(&smem_qv.q[gid][k0]);
    qf[ks][1] = *reinterpret_cast<const unsigned int*>(&smem_qv.q[gid + 8u][k0]);
    qf[ks][2] = *reinterpret_cast<const unsigned int*>(&smem_qv.q[gid][k1]);
    qf[ks][3] = *reinterpret_cast<const unsigned int*>(&smem_qv.q[gid + 8u][k1]);
  }
  const float qs0 = smem_Qscale[gid];
  const float qs1 = smem_Qscale[gid + 8u];

  // Preload K[0]
  {
#pragma unroll
    for (unsigned int c = 0u; c < 4u; ++c) {
      const unsigned int idx = c * 128u + tid;
      const unsigned int row = idx >> 4;
      const unsigned int col16 = (idx & 15u) << 4;
      if (row < max_kv) {
        cp16_ca(&smem_K[0][row][col16], my_k + static_cast<size_t>(row) * kHd + col16);
      } else {
        *reinterpret_cast<uint4*>(&smem_K[0][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (tid < 32u) {
      smem_Ks[0][tid] = (tid < max_kv) ? my_ks[tid] : 0.0f;
      smem_Vs[0][tid] = (tid < max_kv) ? my_vs[tid] : 0.0f;
    }
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
  }
  __syncthreads();

  float m_h[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  float l_h[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc_o[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    acc_o[nt][0] = acc_o[nt][1] = acc_o[nt][2] = acc_o[nt][3] = 0.0f;
  }

  const unsigned int pv_n_start = warp * 8u;
  const unsigned int qk_n_col = warp * 8u + gid;
  const unsigned int qk_c0 = warp * 8u + t4 * 2u;
  const unsigned int qk_c1 = qk_c0 + 1u;

  for (unsigned int kv_block = 0u; kv_block < num_kv_blocks; ++kv_block) {
    const unsigned int buf = kv_block & 1u;
    const unsigned int next_buf = buf ^ 1u;
    const unsigned int kv_start = kv_block * kFp8Bc;
    const unsigned int kv_b8 = kv_start >> 3;
    const bool has_next = (kv_block + 1u < num_kv_blocks);

    // Async load V[kv_block] (4 V8 blocks x 256 dims = 1024 uint2s = 8 per thread)
#pragma unroll
    for (unsigned int c = 0u; c < 8u; ++c) {
      const unsigned int idx = c * 128u + tid;
      const unsigned int b8 = idx >> 8;
      const unsigned int d = idx & 255u;
      const unsigned int blk8 = kv_b8 + b8;
      if (blk8 < stride_blks8 && (blk8 * 8u) < max_kv) {
        cp8_ca(&smem_qv.vt[d][b8 * 8u], my_v8 + static_cast<size_t>(blk8) * kHd + d);
      } else {
        *reinterpret_cast<uint2*>(&smem_qv.vt[d][b8 * 8u]) = make_uint2(0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;");

    // QK^T via SM121 FP8 m16n8k32
    float acc_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned char* k_row = &smem_K[buf][qk_n_col][0];
#pragma unroll
    for (unsigned int ks = 0u; ks < 8u; ++ks) {
      const unsigned int k0 = ks * 32u + t4 * 4u;
      const unsigned int b0 = *reinterpret_cast<const unsigned int*>(k_row + k0);
      const unsigned int b1 = *reinterpret_cast<const unsigned int*>(k_row + k0 + 16u);
#if __CUDA_ARCH__ >= 1200
      asm volatile(
          "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3."
          "e4m3.f32.ue8m0 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, {%14}, {0,0}, {%14}, {0,0};"
          : "=f"(acc_s[0]), "=f"(acc_s[1]), "=f"(acc_s[2]), "=f"(acc_s[3])
          : "r"(qf[ks][0]), "r"(qf[ks][1]), "r"(qf[ks][2]), "r"(qf[ks][3]), "r"(b0), "r"(b1),
            "f"(acc_s[0]), "f"(acc_s[1]), "f"(acc_s[2]), "f"(acc_s[3]), "r"(0x7fu));
#else
      asm volatile(
          "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
          : "=f"(acc_s[0]), "=f"(acc_s[1]), "=f"(acc_s[2]), "=f"(acc_s[3])
          : "r"(qf[ks][0]), "r"(qf[ks][1]), "r"(qf[ks][2]), "r"(qf[ks][3]), "r"(b0), "r"(b1),
            "f"(acc_s[0]), "f"(acc_s[1]), "f"(acc_s[2]), "f"(acc_s[3]));
#endif
    }

    const float ks0 = smem_Ks[buf][qk_c0];
    const float ks1 = smem_Ks[buf][qk_c1];
    const unsigned int gk0 = kv_start + qk_c0;
    const unsigned int gk1 = kv_start + qk_c1;
    // Exact per-token causal mask!
    smem_S[gid][qk_c0] = (gk0 <= pos0) ? (acc_s[0] * qs0 * ks0) : -1e30f;
    smem_S[gid][qk_c1] = (gk1 <= pos0) ? (acc_s[1] * qs0 * ks1) : -1e30f;
    smem_S[gid + 8u][qk_c0] = (has_r1 && gk0 <= pos1) ? (acc_s[2] * qs1 * ks0) : -1e30f;
    smem_S[gid + 8u][qk_c1] = (has_r1 && gk1 <= pos1) ? (acc_s[3] * qs1 * ks1) : -1e30f;
    __syncthreads();

    // Prefetch K[kv_block + 1]
    if (has_next) {
      const unsigned int next_start = (kv_block + 1u) * kFp8Bc;
#pragma unroll
      for (unsigned int c = 0u; c < 4u; ++c) {
        const unsigned int idx = c * 128u + tid;
        const unsigned int row = idx >> 4;
        const unsigned int col16 = (idx & 15u) << 4;
        const unsigned int tok = next_start + row;
        if (tok < max_kv) {
          cp16_ca(&smem_K[next_buf][row][col16], my_k + static_cast<size_t>(tok) * kHd + col16);
        } else {
          *reinterpret_cast<uint4*>(&smem_K[next_buf][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      if (tid < 32u) {
        const unsigned int tok = next_start + tid;
        smem_Ks[next_buf][tid] = (tok < max_kv) ? my_ks[tok] : 0.0f;
        smem_Vs[next_buf][tid] = (tok < max_kv) ? my_vs[tok] : 0.0f;
      }
      asm volatile("cp.async.commit_group;");
    }

    // Online softmax + P*v_scale -> FP8
    const float vs_lane = smem_Vs[buf][lane];
    const unsigned int g_lane = kv_start + lane;
#pragma unroll
    for (unsigned int hi = 0u; hi < 4u; ++hi) {
      const unsigned int m = warp * 4u + hi;
      const bool is_tok1 = (m >= 8u);
      const unsigned int my_pos = is_tok1 ? pos1 : pos0;
      if (!is_tok1 || has_r1) {
        const float s = smem_S[m][lane];
        const float rmax = warp_max(s);
        const float m_new = fmaxf(m_h[hi], rmax);
        const float exp_old = (m_h[hi] > -1e29f) ? __expf(m_h[hi] - m_new) : 0.0f;
        const float p = (g_lane <= my_pos) ? __expf(s - m_new) : 0.0f;
        const float psum = warp_sum(p);
        m_h[hi] = m_new;
        l_h[hi] = l_h[hi] * exp_old + psum;

        const float pv = p * vs_lane;
        const float pv_max = warp_max(pv);
        const float ps = pv_max * (1.0f / 448.0f);
        const float inv_ps = (pv_max > 0.0f) ? (448.0f / pv_max) : 0.0f;
        unsigned short h0;
        asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h0) : "f"(0.0f), "f"(pv * inv_ps));
        smem_P[m][lane] = static_cast<unsigned char>(h0 & 0xFFu);
        if (lane == 0u) {
          smem_Pscale[m] = ps;
          smem_exp_old[m] = exp_old;
          smem_l[m] = l_h[hi];
        }
      } else {
        smem_P[m][lane] = 0u;
        if (lane == 0u) {
          smem_Pscale[m] = 0.0f;
          smem_exp_old[m] = 0.0f;
          smem_l[m] = 0.0f;
        }
      }
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 1;");
    } else {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

    // PV via SM121 FP8 m16n8k32
    const float eo0 = smem_exp_old[gid];
    const float eo1 = smem_exp_old[gid + 8u];
    const float ps0 = smem_Pscale[gid];
    const float ps1 = smem_Pscale[gid + 8u];
    const unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_P[gid][t4 * 4u]);
    const unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_P[gid + 8u][t4 * 4u]);
    const unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_P[gid][t4 * 4u + 16u]);
    const unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_P[gid + 8u][t4 * 4u + 16u]);

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      acc_o[nt][0] *= eo0;
      acc_o[nt][1] *= eo0;
      acc_o[nt][2] *= eo1;
      acc_o[nt][3] *= eo1;
      const unsigned int d = (pv_n_start + static_cast<unsigned int>(nt)) * 8u + gid;
      const unsigned int b0 = *reinterpret_cast<const unsigned int*>(&smem_qv.vt[d][t4 * 4u]);
      const unsigned int b1 = *reinterpret_cast<const unsigned int*>(&smem_qv.vt[d][16u + t4 * 4u]);
      float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#if __CUDA_ARCH__ >= 1200
      asm volatile(
          "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3."
          "e4m3.f32.ue8m0 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, {%14}, {0,0}, {%14}, {0,0};"
          : "=f"(t0), "=f"(t1), "=f"(t2), "=f"(t3)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(t0), "f"(t1), "f"(t2),
            "f"(t3), "r"(0x7fu));
#else
      asm volatile(
          "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
          : "=f"(t0), "=f"(t1), "=f"(t2), "=f"(t3)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(t0), "f"(t1), "f"(t2),
            "f"(t3));
#endif
      acc_o[nt][0] = fmaf(t0, ps0, acc_o[nt][0]);
      acc_o[nt][1] = fmaf(t1, ps0, acc_o[nt][1]);
      acc_o[nt][2] = fmaf(t2, ps1, acc_o[nt][2]);
      acc_o[nt][3] = fmaf(t3, ps1, acc_o[nt][3]);
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();
  }

  const float inv_l0 = (smem_l[gid] > 0.0f) ? (1.0f / smem_l[gid]) : 0.0f;
  const float inv_l1 = (smem_l[gid + 8u] > 0.0f) ? (1.0f / smem_l[gid + 8u]) : 0.0f;
  __nv_bfloat16* o0_h = O + (static_cast<size_t>(r0) * nq + kvh * kGqa + gid) * kHd;
  __nv_bfloat16* o1_h = O + (static_cast<size_t>(r1) * nq + kvh * kGqa + gid) * kHd;

#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const unsigned int col0 = (pv_n_start + static_cast<unsigned int>(nt)) * 8u + t4 * 2u;
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(acc_o[nt][0] * inv_l0, acc_o[nt][1] * inv_l0);
    *reinterpret_cast<unsigned int*>(o0_h + col0) = *reinterpret_cast<const unsigned int*>(&p0);
    if (has_r1) {
      const __nv_bfloat162 p1 =
          __floats2bfloat162_rn(acc_o[nt][2] * inv_l1, acc_o[nt][3] * inv_l1);
      *reinterpret_cast<unsigned int*>(o1_h + col0) = *reinterpret_cast<const unsigned int*>(&p1);
    }
  }
}

// ── 2b. 16-Token-Tiled SM121 FP8 Tensor-Core Causal FlashAttention-2 (HD=256) ─
// Supports BOTH 100% exact dense mode (`blk_lists == nullptr`) AND 64-tok block-sparse mode
// (`blk_lists != nullptr`), PLUS zero-SMEM fused `O * sigmoid(gate) -> NVFP4 + 128x4 swz`
// writeback epilogue (eliminating the standalone 6-12 ms `sigmoid_gate_mul_quant_fp4` pass!).
// Grid: (ceil(m_grid / 16), nkv, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 1) minicpmo_prefill_attn_fp8_16tok(
    const __nv_bfloat16* __restrict__ Q,          // [num_tokens, nq, 256]
    const unsigned char* __restrict__ k_fp8,      // [nkv, stride_blks*4, 256]
    const unsigned int* __restrict__ v_fp8,       // [nkv, stride_blks, 256]
    const float* __restrict__ k_scale,            // [nkv, stride_blks*4]
    const float* __restrict__ v_scale,            // [nkv, stride_blks*4]
    const __nv_bfloat16* __restrict__ gate,       // [num_tokens, nq, 256] or nullptr
    __nv_bfloat16* __restrict__ O,                // [num_tokens, nq, 256] (used if o_fp4 == nullptr)
    unsigned char* __restrict__ o_fp4_opt,        // [num_tokens, nq*128] NVFP4 (optional)
    unsigned char* __restrict__ o_sf_swz_opt,     // [m_pad, nq*16] 128x4 swz UE4M3 (optional)
    const unsigned short* __restrict__ blk_lists,   // [num_q_groups, nkv, blk_list_stride] or nullptr
    const unsigned short* __restrict__ blk_counts,  // [num_q_groups, nkv] or nullptr
    const unsigned int num_tokens, const unsigned int m_pad, const unsigned int start_pos,
    const unsigned int nq, const unsigned int nkv, const unsigned int stride_blks,
    const unsigned int blk_list_stride, const float inv_sqrt_d, const float inv_g_a) {
  atlas_pdl_enter();
  using namespace minicpmo_attn;

  const unsigned int cta_r0 = blockIdx.x * 16u;
  const unsigned int kvh = blockIdx.y;
  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int gid = lane >> 2;
  const unsigned int t4 = lane & 3u;
  const unsigned int base_lane = gid * 4u;
  const unsigned int src_lo = base_lane + ((t4 & 1u) << 1);
  const unsigned int src_hi = src_lo + 1u;

  const unsigned int r0 = cta_r0 + warp * 2u;
  const unsigned int r1 = r0 + 1u;
  const bool fuse_fp4 = (o_fp4_opt != nullptr && o_sf_swz_opt != nullptr && gate != nullptr);

  // Zero-fill cuBLASLt padded swizzled scale rows when cta_r0 >= num_tokens!
  if (cta_r0 >= num_tokens) {
    if (fuse_fp4 && t4 == 0u) {
      const unsigned int qh = kvh * kGqa + gid;
      const unsigned int k_pad = nq * 16u;
      if (r0 < m_pad) {
#pragma unroll
        for (unsigned int g = 0u; g < 4u; ++g) {
          *reinterpret_cast<unsigned int*>(
              o_sf_swz_opt + attn_sf_swz_off(r0, qh * 16u + g * 4u, k_pad)) = 0u;
        }
      }
      if (r1 < m_pad) {
#pragma unroll
        for (unsigned int g = 0u; g < 4u; ++g) {
          *reinterpret_cast<unsigned int*>(
              o_sf_swz_opt + attn_sf_swz_off(r1, qh * 16u + g * 4u, k_pad)) = 0u;
        }
      }
    }
    return;
  }

  const bool has_r0 = (r0 < num_tokens);
  const bool has_r1 = (r1 < num_tokens);
  const unsigned int pos0 = start_pos + r0;
  const unsigned int pos1 = start_pos + r1;

  const unsigned int cta_last_r = min(num_tokens - 1u, cta_r0 + 15u);
  const unsigned int max_kv = start_pos + cta_last_r + 1u;
  const bool is_sparse = (blk_lists != nullptr && blk_counts != nullptr);

  __shared__ unsigned short s_blks[128];
  unsigned int num_kv_blocks = (max_kv + kFp8Bc - 1u) / kFp8Bc;
  if (is_sparse) {
    const unsigned int q_group = blockIdx.x >> 1;
    const size_t qg_idx = static_cast<size_t>(q_group) * nkv + kvh;
    const unsigned int n_sel = min(static_cast<unsigned int>(blk_counts[qg_idx]), 128u);
    if (tid < n_sel) {
      s_blks[tid] = blk_lists[qg_idx * blk_list_stride + tid];
    }
    num_kv_blocks = n_sel * 2u;
    __syncthreads();
  }

  auto tile_kv_start = [&](unsigned int ti) -> unsigned int {
    return is_sparse ? (static_cast<unsigned int>(s_blks[ti >> 1]) * 64u + ((ti & 1u) << 5))
                     : (ti * kFp8Bc);
  };

  const size_t total_pad = static_cast<size_t>(stride_blks) * 4u;
  const unsigned int stride_blks8 = stride_blks >> 1;
  const unsigned char* my_k = k_fp8 + static_cast<size_t>(kvh) * total_pad * 256u;
  const uint2* my_v8 =
      reinterpret_cast<const uint2*>(v_fp8) + static_cast<size_t>(kvh) * stride_blks8 * 256u;
  const float* my_ks = k_scale + static_cast<size_t>(kvh) * total_pad;
  const float* my_vs = v_scale + static_cast<size_t>(kvh) * total_pad;

  // Union Q preload scratch (32 KB) with K/V double-buffer (27.6 KB) -> 34.1 KB total static SMEM!
  __shared__ __align__(16) union {
    unsigned char q[8][16][kHd];
    struct {
      unsigned char K[2][kFp8Bc][kFp8KStride];
      unsigned char Vt[kHd][40];
    } kv;
  } smem;
  __shared__ float smem_Qscale[8][16];
  __shared__ float smem_Ks[2][kFp8Bc];
  __shared__ float smem_Vs[2][kFp8Bc];

  // 1. Each warp quantizes its own 2 query tokens x 8 GQA heads = 16 Q rows into FP8
#pragma unroll
  for (unsigned int m = 0u; m < 16u; ++m) {
    const bool is_tok1 = (m >= 8u);
    const unsigned int tok = is_tok1 ? r1 : r0;
    const bool valid = is_tok1 ? has_r1 : has_r0;
    const unsigned int qh = kvh * kGqa + (m & 7u);
    if (valid) {
      const __nv_bfloat16* qp = Q + (static_cast<size_t>(tok) * nq + qh) * kHd + lane * 8u;
      const uint4 qw = *reinterpret_cast<const uint4*>(qp);
      float qv[8];
      qv[0] = __uint_as_float(qw.x << 16);
      qv[1] = __uint_as_float(qw.x & 0xFFFF0000u);
      qv[2] = __uint_as_float(qw.y << 16);
      qv[3] = __uint_as_float(qw.y & 0xFFFF0000u);
      qv[4] = __uint_as_float(qw.z << 16);
      qv[5] = __uint_as_float(qw.z & 0xFFFF0000u);
      qv[6] = __uint_as_float(qw.w << 16);
      qv[7] = __uint_as_float(qw.w & 0xFFFF0000u);
      float amax = fmaxf(
          fmaxf(fmaxf(fabsf(qv[0]), fabsf(qv[1])), fmaxf(fabsf(qv[2]), fabsf(qv[3]))),
          fmaxf(fmaxf(fabsf(qv[4]), fabsf(qv[5])), fmaxf(fabsf(qv[6]), fabsf(qv[7]))));
      amax = warp_max(amax);
      const float inv_qs = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
      const unsigned int pq0 =
          pack4_e4m3(qv[0] * inv_qs, qv[1] * inv_qs, qv[2] * inv_qs, qv[3] * inv_qs);
      const unsigned int pq1 =
          pack4_e4m3(qv[4] * inv_qs, qv[5] * inv_qs, qv[6] * inv_qs, qv[7] * inv_qs);
      *reinterpret_cast<uint2*>(&smem.q[warp][m][lane * 8u]) = make_uint2(pq0, pq1);
      if (lane == 0u) smem_Qscale[warp][m] = (amax * (1.0f / 448.0f)) * inv_sqrt_d;
    } else {
      *reinterpret_cast<uint2*>(&smem.q[warp][m][lane * 8u]) = make_uint2(0u, 0u);
      if (lane == 0u) smem_Qscale[warp][m] = 0.0f;
    }
  }
  __syncwarp();

  unsigned int qf[8][4];
#pragma unroll
  for (unsigned int ks = 0u; ks < 8u; ++ks) {
    const unsigned int k0 = ks * 32u + t4 * 4u;
    const unsigned int k1 = k0 + 16u;
    qf[ks][0] = *reinterpret_cast<const unsigned int*>(&smem.q[warp][gid][k0]);
    qf[ks][1] = *reinterpret_cast<const unsigned int*>(&smem.q[warp][gid + 8u][k0]);
    qf[ks][2] = *reinterpret_cast<const unsigned int*>(&smem.q[warp][gid][k1]);
    qf[ks][3] = *reinterpret_cast<const unsigned int*>(&smem.q[warp][gid + 8u][k1]);
  }
  const float qs0 = smem_Qscale[warp][gid];
  const float qs1 = smem_Qscale[warp][gid + 8u];
  __syncthreads();  // Safe to overwrite smem.q with smem.kv!

  // 2. Preload K[0] across all 256 threads
  if (num_kv_blocks > 0u) {
    const unsigned int ks0 = tile_kv_start(0u);
#pragma unroll
    for (unsigned int c = 0u; c < 2u; ++c) {
      const unsigned int idx = c * 256u + tid;
      const unsigned int row = idx >> 4;
      const unsigned int col16 = (idx & 15u) << 4;
      const unsigned int tok = ks0 + row;
      if (tok < max_kv) {
        cp16_ca(&smem.kv.K[0][row][col16], my_k + static_cast<size_t>(tok) * kHd + col16);
      } else {
        *reinterpret_cast<uint4*>(&smem.kv.K[0][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (tid < 32u) {
      const unsigned int tok = ks0 + tid;
      smem_Ks[0][tid] = (tok < max_kv) ? my_ks[tok] : 0.0f;
      smem_Vs[0][tid] = (tok < max_kv) ? my_vs[tok] : 0.0f;
    }
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
  }
  __syncthreads();

  float m0 = -1e30f, l0 = 0.0f;
  float m1 = -1e30f, l1 = 0.0f;
  float acc_o[32][4];
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    acc_o[nt][0] = acc_o[nt][1] = acc_o[nt][2] = acc_o[nt][3] = 0.0f;
  }

  for (unsigned int kv_block = 0u; kv_block < num_kv_blocks; ++kv_block) {
    const unsigned int buf = kv_block & 1u;
    const unsigned int next_buf = buf ^ 1u;
    const unsigned int kv_start = tile_kv_start(kv_block);
    const unsigned int kv_b8 = kv_start >> 3;
    const bool has_next = (kv_block + 1u < num_kv_blocks);

    // Async load V[kv_block] (4 V8 blocks x 256 dims = 1024 uint2s = 4 per thread)
#pragma unroll
    for (unsigned int c = 0u; c < 4u; ++c) {
      const unsigned int idx = c * 256u + tid;
      const unsigned int b8 = idx >> 8;
      const unsigned int d = idx & 255u;
      const unsigned int blk8 = kv_b8 + b8;
      if (blk8 < stride_blks8 && (blk8 * 8u) < max_kv) {
        cp8_ca(&smem.kv.Vt[d][b8 * 8u], my_v8 + static_cast<size_t>(blk8) * kHd + d);
      } else {
        *reinterpret_cast<uint2*>(&smem.kv.Vt[d][b8 * 8u]) = make_uint2(0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;");

    // Prefetch K[kv_block + 1] immediately to maximize memory overlap
    if (has_next) {
      const unsigned int next_start = tile_kv_start(kv_block + 1u);
#pragma unroll
      for (unsigned int c = 0u; c < 2u; ++c) {
        const unsigned int idx = c * 256u + tid;
        const unsigned int row = idx >> 4;
        const unsigned int col16 = (idx & 15u) << 4;
        const unsigned int tok = next_start + row;
        if (tok < max_kv) {
          cp16_ca(&smem.kv.K[next_buf][row][col16], my_k + static_cast<size_t>(tok) * kHd + col16);
        } else {
          *reinterpret_cast<uint4*>(&smem.kv.K[next_buf][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      if (tid < 32u) {
        const unsigned int tok = next_start + tid;
        smem_Ks[next_buf][tid] = (tok < max_kv) ? my_ks[tok] : 0.0f;
        smem_Vs[next_buf][tid] = (tok < max_kv) ? my_vs[tok] : 0.0f;
      }
      asm volatile("cp.async.commit_group;");
    }

    const bool active_r0 = has_r0 && (kv_start <= pos0);
    const bool active_r1 = has_r1 && (kv_start <= pos1);

    float eo0 = 1.0f, eo1 = 1.0f;
    float ps0 = 0.0f, ps1 = 0.0f;
    unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;

    if (active_r0 || active_r1) {
      // QK^T across all 4 N-tiles (32 KV columns) entirely in registers!
      float s0_reg[4][2];
      float s1_reg[4][2];
#pragma unroll
      for (unsigned int nt = 0u; nt < 4u; ++nt) {
        float acc_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const unsigned char* k_row = &smem.kv.K[buf][nt * 8u + gid][0];
#pragma unroll
        for (unsigned int ks = 0u; ks < 8u; ++ks) {
          const unsigned int k0 = ks * 32u + t4 * 4u;
          const unsigned int b0 = *reinterpret_cast<const unsigned int*>(k_row + k0);
          const unsigned int b1 = *reinterpret_cast<const unsigned int*>(k_row + k0 + 16u);
#if __CUDA_ARCH__ >= 1200
          asm volatile(
              "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32."
              "e4m3.e4m3.f32.ue8m0 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%10}, {0,0};"
              : "+f"(acc_s[0]), "+f"(acc_s[1]), "+f"(acc_s[2]), "+f"(acc_s[3])
              : "r"(qf[ks][0]), "r"(qf[ks][1]), "r"(qf[ks][2]), "r"(qf[ks][3]), "r"(b0), "r"(b1),
                "r"(0x7fu));
#else
          asm volatile(
              "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
              : "+f"(acc_s[0]), "+f"(acc_s[1]), "+f"(acc_s[2]), "+f"(acc_s[3])
              : "r"(qf[ks][0]), "r"(qf[ks][1]), "r"(qf[ks][2]), "r"(qf[ks][3]), "r"(b0), "r"(b1));
#endif
        }
        const unsigned int c0 = nt * 8u + t4 * 2u;
        const unsigned int c1 = c0 + 1u;
        const float ks0 = smem_Ks[buf][c0];
        const float ks1 = smem_Ks[buf][c1];
        const unsigned int gk0 = kv_start + c0;
        const unsigned int gk1 = kv_start + c1;
        s0_reg[nt][0] = (active_r0 && gk0 <= pos0) ? (acc_s[0] * qs0 * ks0) : -1e30f;
        s0_reg[nt][1] = (active_r0 && gk1 <= pos0) ? (acc_s[1] * qs0 * ks1) : -1e30f;
        s1_reg[nt][0] = (active_r1 && gk0 <= pos1) ? (acc_s[2] * qs1 * ks0) : -1e30f;
        s1_reg[nt][1] = (active_r1 && gk1 <= pos1) ? (acc_s[3] * qs1 * ks1) : -1e30f;
      }

      // Register-only online softmax + P*Vs -> MXFP8 UE8M0 hardware block scale (ZERO software ps FMA!)
      if (active_r0) {
        float rmax = fmaxf(fmaxf(fmaxf(s0_reg[0][0], s0_reg[0][1]),
                                 fmaxf(s0_reg[1][0], s0_reg[1][1])),
                           fmaxf(fmaxf(s0_reg[2][0], s0_reg[2][1]),
                                 fmaxf(s0_reg[3][0], s0_reg[3][1])));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
        const float m_new = fmaxf(m0, rmax);
        eo0 = (m0 > -1e29f) ? ((m_new == m0) ? 1.0f : __expf(m0 - m_new)) : 0.0f;

        float psum = 0.0f;
        float pv[4][2];
        float pv_max = 0.0f;
#pragma unroll
        for (unsigned int nt = 0u; nt < 4u; ++nt) {
          const unsigned int c0 = nt * 8u + t4 * 2u;
          const unsigned int c1 = c0 + 1u;
          const float p_0 = (kv_start + c0 <= pos0) ? __expf(s0_reg[nt][0] - m_new) : 0.0f;
          const float p_1 = (kv_start + c1 <= pos0) ? __expf(s0_reg[nt][1] - m_new) : 0.0f;
          psum += p_0 + p_1;
          pv[nt][0] = p_0 * smem_Vs[buf][c0];
          pv[nt][1] = p_1 * smem_Vs[buf][c1];
          pv_max = fmaxf(pv_max, fmaxf(pv[nt][0], pv[nt][1]));
        }
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1);
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 2);
        m0 = m_new;
        l0 = l0 * eo0 + psum;

        pv_max = fmaxf(pv_max, __shfl_xor_sync(0xFFFFFFFFu, pv_max, 1));
        pv_max = fmaxf(pv_max, __shfl_xor_sync(0xFFFFFFFFu, pv_max, 2));
        ps0 = pv_max * (1.0f / 448.0f);
        const float inv_ps = (pv_max > 0.0f) ? (448.0f / pv_max) : 0.0f;

        unsigned int q2[4];
#pragma unroll
        for (unsigned int nt = 0u; nt < 4u; ++nt) {
          unsigned short h;
          asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                       : "=h"(h)
                       : "f"(pv[nt][1] * inv_ps), "f"(pv[nt][0] * inv_ps));
          q2[nt] = static_cast<unsigned int>(h);
        }
        const unsigned int u0l = __shfl_sync(0xFFFFFFFFu, q2[0], src_lo);
        const unsigned int u0h = __shfl_sync(0xFFFFFFFFu, q2[0], src_hi);
        const unsigned int u1l = __shfl_sync(0xFFFFFFFFu, q2[1], src_lo);
        const unsigned int u1h = __shfl_sync(0xFFFFFFFFu, q2[1], src_hi);
        const unsigned int u2l = __shfl_sync(0xFFFFFFFFu, q2[2], src_lo);
        const unsigned int u2h = __shfl_sync(0xFFFFFFFFu, q2[2], src_hi);
        const unsigned int u3l = __shfl_sync(0xFFFFFFFFu, q2[3], src_lo);
        const unsigned int u3h = __shfl_sync(0xFFFFFFFFu, q2[3], src_hi);
        a0 = (t4 < 2u) ? (u0l | (u0h << 16)) : (u1l | (u1h << 16));
        a2 = (t4 < 2u) ? (u2l | (u2h << 16)) : (u3l | (u3h << 16));
      }

      if (active_r1) {
        float rmax = fmaxf(fmaxf(fmaxf(s1_reg[0][0], s1_reg[0][1]),
                                 fmaxf(s1_reg[1][0], s1_reg[1][1])),
                           fmaxf(fmaxf(s1_reg[2][0], s1_reg[2][1]),
                                 fmaxf(s1_reg[3][0], s1_reg[3][1])));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
        const float m_new = fmaxf(m1, rmax);
        eo1 = (m1 > -1e29f) ? ((m_new == m1) ? 1.0f : __expf(m1 - m_new)) : 0.0f;

        float psum = 0.0f;
        float pv[4][2];
        float pv_max = 0.0f;
#pragma unroll
        for (unsigned int nt = 0u; nt < 4u; ++nt) {
          const unsigned int c0 = nt * 8u + t4 * 2u;
          const unsigned int c1 = c0 + 1u;
          const float p_0 = (kv_start + c0 <= pos1) ? __expf(s1_reg[nt][0] - m_new) : 0.0f;
          const float p_1 = (kv_start + c1 <= pos1) ? __expf(s1_reg[nt][1] - m_new) : 0.0f;
          psum += p_0 + p_1;
          pv[nt][0] = p_0 * smem_Vs[buf][c0];
          pv[nt][1] = p_1 * smem_Vs[buf][c1];
          pv_max = fmaxf(pv_max, fmaxf(pv[nt][0], pv[nt][1]));
        }
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1);
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 2);
        m1 = m_new;
        l1 = l1 * eo1 + psum;

        pv_max = fmaxf(pv_max, __shfl_xor_sync(0xFFFFFFFFu, pv_max, 1));
        pv_max = fmaxf(pv_max, __shfl_xor_sync(0xFFFFFFFFu, pv_max, 2));
        ps1 = pv_max * (1.0f / 448.0f);
        const float inv_ps = (pv_max > 0.0f) ? (448.0f / pv_max) : 0.0f;

        unsigned int q2[4];
#pragma unroll
        for (unsigned int nt = 0u; nt < 4u; ++nt) {
          unsigned short h;
          asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                       : "=h"(h)
                       : "f"(pv[nt][1] * inv_ps), "f"(pv[nt][0] * inv_ps));
          q2[nt] = static_cast<unsigned int>(h);
        }
        const unsigned int u0l = __shfl_sync(0xFFFFFFFFu, q2[0], src_lo);
        const unsigned int u0h = __shfl_sync(0xFFFFFFFFu, q2[0], src_hi);
        const unsigned int u1l = __shfl_sync(0xFFFFFFFFu, q2[1], src_lo);
        const unsigned int u1h = __shfl_sync(0xFFFFFFFFu, q2[1], src_hi);
        const unsigned int u2l = __shfl_sync(0xFFFFFFFFu, q2[2], src_lo);
        const unsigned int u2h = __shfl_sync(0xFFFFFFFFu, q2[2], src_hi);
        const unsigned int u3l = __shfl_sync(0xFFFFFFFFu, q2[3], src_lo);
        const unsigned int u3h = __shfl_sync(0xFFFFFFFFu, q2[3], src_hi);
        a1 = (t4 < 2u) ? (u0l | (u0h << 16)) : (u1l | (u1h << 16));
        a3 = (t4 < 2u) ? (u2l | (u2h << 16)) : (u3l | (u3h << 16));
      }
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 1;");
    } else {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

    // PV across all 32 N-tiles (skip 128 acc_o *= eo multiplies whenever max did not increase!)
    if (active_r0 || active_r1) {
      if (__any_sync(0xFFFFFFFFu, (eo0 != 1.0f) | (eo1 != 1.0f))) {
#pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
          acc_o[nt][0] *= eo0;
          acc_o[nt][1] *= eo0;
          acc_o[nt][2] *= eo1;
          acc_o[nt][3] *= eo1;
        }
      }
#pragma unroll
      for (int nt = 0; nt < 32; ++nt) {
        const unsigned int d = static_cast<unsigned int>(nt) * 8u + gid;
        const unsigned int b0 = *reinterpret_cast<const unsigned int*>(&smem.kv.Vt[d][t4 * 4u]);
        const unsigned int b1 = *reinterpret_cast<const unsigned int*>(&smem.kv.Vt[d][16u + t4 * 4u]);
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#if __CUDA_ARCH__ >= 1200
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3."
            "e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, {%14}, {0,0}, {%14}, {0,0};"
            : "=f"(t0), "=f"(t1), "=f"(t2), "=f"(t3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(t0), "f"(t1), "f"(t2),
              "f"(t3), "r"(0x7fu));
#else
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
            : "=f"(t0), "=f"(t1), "=f"(t2), "=f"(t3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(t0), "f"(t1), "f"(t2),
              "f"(t3));
#endif
        acc_o[nt][0] = fmaf(t0, ps0, acc_o[nt][0]);
        acc_o[nt][1] = fmaf(t1, ps0, acc_o[nt][1]);
        acc_o[nt][2] = fmaf(t2, ps1, acc_o[nt][2]);
        acc_o[nt][3] = fmaf(t3, ps1, acc_o[nt][3]);
      }
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();
  }

  // Writeback: either zero-SMEM fused `O * sigmoid(gate) -> NVFP4 + 128x4 swz` OR plain BF16 O
  if (fuse_fp4) {
    const unsigned int qh = kvh * kGqa + gid;
    const unsigned int k_pad = nq * 16u;
    const float inv_g6 = inv_g_a * (1.0f / 6.0f);
    const float g_a = __frcp_rn(inv_g_a);

    auto emit_fp4_row = [&](unsigned int r, bool valid, float inv_l, int slot_off) {
      if (!valid) {
        if (r < m_pad && t4 == 0u) {
#pragma unroll
          for (unsigned int g = 0u; g < 4u; ++g) {
            *reinterpret_cast<unsigned int*>(
                o_sf_swz_opt + attn_sf_swz_off(r, qh * 16u + g * 4u, k_pad)) = 0u;
          }
        }
        return;
      }
      const __nv_bfloat16* gr = gate + (static_cast<size_t>(r) * nq + qh) * kHd;
      unsigned char* qdst = o_fp4_opt + (static_cast<size_t>(r) * nq + qh) * (kHd >> 1);
#pragma unroll
      for (unsigned int g = 0u; g < 4u; ++g) {
        unsigned int sc4 = 0u;
#pragma unroll
        for (unsigned int b = 0u; b < 4u; ++b) {
          const unsigned int dp = g * 4u + b;
          const unsigned int nt0 = 2u * dp;
          const unsigned int nt1 = nt0 + 1u;
          const unsigned int col0 = nt0 * 8u + t4 * 2u;
          const unsigned int col1 = nt1 * 8u + t4 * 2u;
          const float2 gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gr + col0));
          const float2 gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gr + col1));
          const float v0 = (acc_o[nt0][slot_off + 0] * inv_l) * __frcp_rn(1.0f + __expf(-gf0.x));
          const float v1 = (acc_o[nt0][slot_off + 1] * inv_l) * __frcp_rn(1.0f + __expf(-gf0.y));
          const float v2 = (acc_o[nt1][slot_off + 0] * inv_l) * __frcp_rn(1.0f + __expf(-gf1.x));
          const float v3 = (acc_o[nt1][slot_off + 1] * inv_l) * __frcp_rn(1.0f + __expf(-gf1.y));
          float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
          float f8_val;
          const unsigned int sb = f32_to_e4m3_fast(amax * inv_g6, f8_val);
          const float dec = __fmul_rn(f8_val, g_a);
          const float iq = (dec > 0.0f) ? __frcp_rn(dec) : 0.0f;
          unsigned int b0, b1;
          asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
              : "=r"(b0)
              : "f"(__fmul_rn(v0, iq)), "f"(__fmul_rn(v1, iq)));
          asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
              : "=r"(b1)
              : "f"(__fmul_rn(v2, iq)), "f"(__fmul_rn(v3, iq)));
          unsigned int lo = b0 | (__shfl_xor_sync(0xFFFFFFFFu, b0, 1) << 8);
          lo |= (__shfl_xor_sync(0xFFFFFFFFu, lo, 2) << 16);
          unsigned int hi = b1 | (__shfl_xor_sync(0xFFFFFFFFu, b1, 1) << 8);
          hi |= (__shfl_xor_sync(0xFFFFFFFFu, hi, 2) << 16);
          if (t4 == 0u) {
            *reinterpret_cast<uint2*>(qdst + dp * 8u) = make_uint2(lo, hi);
            sc4 |= (sb << (8u * b));
          }
        }
        if (t4 == 0u) {
          *reinterpret_cast<unsigned int*>(
              o_sf_swz_opt + attn_sf_swz_off(r, qh * 16u + g * 4u, k_pad)) = sc4;
        }
      }
    };

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    emit_fp4_row(r0, has_r0, inv_l0, 0);
    emit_fp4_row(r1, has_r1, inv_l1, 2);
  } else {
    if (has_r0) {
      const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
      __nv_bfloat16* o0_h = O + (static_cast<size_t>(r0) * nq + kvh * kGqa + gid) * kHd;
#pragma unroll
      for (int nt = 0; nt < 32; ++nt) {
        const unsigned int col0 = static_cast<unsigned int>(nt) * 8u + t4 * 2u;
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(acc_o[nt][0] * inv_l0, acc_o[nt][1] * inv_l0);
        *reinterpret_cast<unsigned int*>(o0_h + col0) = *reinterpret_cast<const unsigned int*>(&p0);
      }
    }
    if (has_r1) {
      const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
      __nv_bfloat16* o1_h = O + (static_cast<size_t>(r1) * nq + kvh * kGqa + gid) * kHd;
#pragma unroll
      for (int nt = 0; nt < 32; ++nt) {
        const unsigned int col0 = static_cast<unsigned int>(nt) * 8u + t4 * 2u;
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(acc_o[nt][2] * inv_l1, acc_o[nt][3] * inv_l1);
        *reinterpret_cast<unsigned int*>(o1_h + col0) = *reinterpret_cast<const unsigned int*>(&p1);
      }
    }
  }
}

// ── 2b. Wave P6-2A 8-Warp No-Split 1-Barrier Bc=64 V8 `ldmatrix.x4` FP8 FA-2 (256 thr, STACK:0!) ─
// Eliminates split-HD, s_exch (32 KB), pa (8 KB), ep, and ALL bar.syncs!
// Double-buffers BOTH K[2][64][256] (XOR-swz) AND Vt[2][2][256][32] (0-bank-conflict XOR-swz
// `off8 ^ ((d & 4) << 2)`) = 67,072 B SMEM -> ONLY 1 __syncthreads() per Bc=64 tile!
// Software-pipelined ks-outer QK^T (ldmatrix.x4 + mma_fp8_raw, 0 RAW stalls) + split-pass
// pack_pair/PV (ldmatrix.x4 + UE8M0 mma_fp8_sfa, 100% FP32 acc_o, 0.000000 bit-exact!).
// Grid: (ceil(m_pad / 16), nkv, 1), Block: (256, 1, 1), Dynamic SMEM: sizeof(Fa2W16OptSmem).
struct __align__(16) Fa2W16OptSmem {
  union {
    unsigned char q[8][16][256];          // 32,768 B (startup only)
    struct {
      unsigned char K[2][64][256];        // 32,768 B (XOR-swz: c16 ^ ((r & 7) << 4))
      unsigned char Vt[2][2][256][32];    // 32,768 B (XOR-swz: c ^ ((d & 4) << 2), 0 bank conflicts!)
    } kv;                                 // 65,536 B
  } u;
  float sQs[8][16];                       //    512 B
  float sKs[2][64];                       //    512 B
  float sVs[2][64];                       //    512 B -> Total 67,072 B!
};
static_assert(sizeof(Fa2W16OptSmem) <= 101376u, "Fa2W16OptSmem fits 99 KB SM121 dynamic SMEM");

template <bool FUSE_FP4, bool PRE_Q8, bool OUT_MX8 = false>
__device__ __forceinline__ void minicpmo_prefill_attn_fp8_16tok_w16_impl(
    const __nv_bfloat16* __restrict__ Q,          // [num_tokens, nq, 256] (if !PRE_Q8)
    const unsigned char* __restrict__ Q_fp8,      // [num_tokens, nq, 256] (if PRE_Q8)
    const float* __restrict__ Q_sc,               // [num_tokens, nq] (if PRE_Q8)
    const unsigned char* __restrict__ k_fp8,      // [nkv, stride_blks*4, 256]
    const unsigned int* __restrict__ v_fp8,       // [nkv, stride_blks/4, 256, 4] (V16)
    const float* __restrict__ k_scale,            // [nkv, stride_blks*4]
    const float* __restrict__ v_scale,            // [nkv, stride_blks*4]
    const __nv_bfloat16* __restrict__ gate,       // [num_tokens, ...] strided or contiguous
    __nv_bfloat16* __restrict__ O,                // [num_tokens, nq, 256] (if !FUSE_FP4)
    unsigned char* __restrict__ o_fp4_opt,        // [num_tokens, nq*128] NVFP4
    unsigned char* __restrict__ o_sf_swz_opt,     // [m_pad, nq*16] 128x4 swz UE4M3
    const unsigned int num_tokens, const unsigned int m_pad, const unsigned int start_pos,
    const unsigned int nq, const unsigned int nkv, const unsigned int stride_blks,
    const unsigned int gate_tok_stride, const unsigned int gate_head_stride,
    const float inv_sqrt_d, const float inv_g_a) {
  atlas_pdl_enter();
  using namespace minicpmo_attn;

  const unsigned int num_active_tiles = (num_tokens + 15u) >> 4;
  const unsigned int bx = (blockIdx.x < num_active_tiles)
                              ? (num_active_tiles - 1u - blockIdx.x)
                              : blockIdx.x;
  const unsigned int cta_r0 = bx * 16u;
  const unsigned int kvh = blockIdx.y;
  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int gid = lane >> 2;
  const unsigned int t4 = lane & 3u;
  const unsigned int base_lane = gid * 4u;
  const unsigned int src_lo = base_lane + ((t4 & 1u) << 1);
  const unsigned int src_hi = src_lo + 1u;

  const unsigned int r0 = cta_r0 + warp * 2u;
  const unsigned int r1 = r0 + 1u;

  if (cta_r0 >= num_tokens) {
    if constexpr (FUSE_FP4) {
      if (t4 == 0u) {
        const unsigned int qh = kvh * kGqa + gid;
        const unsigned int k_pad = nq * 16u;
        if (r0 < m_pad) {
#pragma unroll
          for (unsigned int gl = 0u; gl < 4u; ++gl) {
            *reinterpret_cast<unsigned int*>(
                o_sf_swz_opt + attn_sf_swz_off(r0, qh * 16u + gl * 4u, k_pad)) = 0u;
          }
        }
        if (r1 < m_pad) {
#pragma unroll
          for (unsigned int gl = 0u; gl < 4u; ++gl) {
            *reinterpret_cast<unsigned int*>(
                o_sf_swz_opt + attn_sf_swz_off(r1, qh * 16u + gl * 4u, k_pad)) = 0u;
          }
        }
      }
    }
    return;
  }

  extern __shared__ __align__(16) unsigned char raw_fa2_w16[];
  auto& sm = *reinterpret_cast<Fa2W16OptSmem*>(raw_fa2_w16);

  const bool has_r0 = (r0 < num_tokens);
  const bool has_r1 = (r1 < num_tokens);
  const int lim0 = has_r0 ? static_cast<int>(start_pos + r0) : -1;
  const int lim1 = has_r1 ? static_cast<int>(start_pos + r1) : -1;
  const int lim_hi = max(lim0, lim1);
  const unsigned int cta_last_r = min(num_tokens - 1u, cta_r0 + 15u);
  const unsigned int max_kv = start_pos + cta_last_r + 1u;
  const unsigned int n_blks = (max_kv + 63u) >> 6;
  const unsigned int full_blks = min((start_pos + cta_r0) >> 6, n_blks);

  const size_t total_pad = static_cast<size_t>(stride_blks) * 4u;
  const unsigned int stride_blks8 = stride_blks >> 1;
  const unsigned char* my_k = k_fp8 + static_cast<size_t>(kvh) * total_pad * 256u;
  const uint2* my_v8 =
      reinterpret_cast<const uint2*>(v_fp8) + static_cast<size_t>(kvh) * stride_blks8 * 256u;
  const float* my_ks = k_scale + static_cast<size_t>(kvh) * total_pad;
  const float* my_vs = v_scale + static_cast<size_t>(kvh) * total_pad;

  // 1. Load pre-quantized Q_fp8 OR quantize Q_bf16 -> FP8 (with log2(e) folded into qs0/qs1!)
  const float q_log2_scale = inv_sqrt_d * 1.4426950408889634f;
  float qs0, qs1;
  if constexpr (PRE_Q8) {
#pragma unroll
    for (unsigned int m = 0u; m < 16u; ++m) {
      const bool is_r1 = (m >= 8u);
      const unsigned int tok = is_r1 ? r1 : r0;
      const bool valid = is_r1 ? has_r1 : has_r0;
      const unsigned int qh = kvh * kGqa + (m & 7u);
      *reinterpret_cast<uint2*>(&sm.u.q[warp][m][lane * 8u]) =
          valid ? *reinterpret_cast<const uint2*>(Q_fp8 + (static_cast<size_t>(tok) * nq + qh) * kHd +
                                                  lane * 8u)
                : make_uint2(0u, 0u);
    }
    qs0 = has_r0 ? (Q_sc[static_cast<size_t>(r0) * nq + kvh * kGqa + gid] * q_log2_scale) : 0.0f;
    qs1 = has_r1 ? (Q_sc[static_cast<size_t>(r1) * nq + kvh * kGqa + gid] * q_log2_scale) : 0.0f;
  } else {
    for (unsigned int m = 0u; m < 16u; ++m) {
      const bool is_r1 = (m >= 8u);
      const unsigned int tok = is_r1 ? r1 : r0;
      const bool valid = is_r1 ? has_r1 : has_r0;
      const unsigned int qh = kvh * kGqa + (m & 7u);
      if (valid) {
        const __nv_bfloat16* qp = Q + (static_cast<size_t>(tok) * nq + qh) * kHd + lane * 8u;
        const uint4 qw = *reinterpret_cast<const uint4*>(qp);
        float qv[8];
        qv[0] = __uint_as_float(qw.x << 16);
        qv[1] = __uint_as_float(qw.x & 0xFFFF0000u);
        qv[2] = __uint_as_float(qw.y << 16);
        qv[3] = __uint_as_float(qw.y & 0xFFFF0000u);
        qv[4] = __uint_as_float(qw.z << 16);
        qv[5] = __uint_as_float(qw.z & 0xFFFF0000u);
        qv[6] = __uint_as_float(qw.w << 16);
        qv[7] = __uint_as_float(qw.w & 0xFFFF0000u);
        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(qv[0]), fabsf(qv[1])), fmaxf(fabsf(qv[2]), fabsf(qv[3]))),
            fmaxf(fmaxf(fabsf(qv[4]), fabsf(qv[5])), fmaxf(fabsf(qv[6]), fabsf(qv[7]))));
        amax = warp_max(amax);
        const float inv_qs = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
        const unsigned int pq0 =
            pack4_e4m3(qv[0] * inv_qs, qv[1] * inv_qs, qv[2] * inv_qs, qv[3] * inv_qs);
        const unsigned int pq1 =
            pack4_e4m3(qv[4] * inv_qs, qv[5] * inv_qs, qv[6] * inv_qs, qv[7] * inv_qs);
        *reinterpret_cast<uint2*>(&sm.u.q[warp][m][lane * 8u]) = make_uint2(pq0, pq1);
        if (lane == 0u) sm.sQs[warp][m] = (amax * (1.0f / 448.0f)) * q_log2_scale;
      } else {
        *reinterpret_cast<uint2*>(&sm.u.q[warp][m][lane * 8u]) = make_uint2(0u, 0u);
        if (lane == 0u) sm.sQs[warp][m] = 0.0f;
      }
    }
    __syncwarp();
    qs0 = sm.sQs[warp][gid];
    qs1 = sm.sQs[warp][gid + 8u];
  }
  __syncwarp();

  unsigned int qf[8][4];
#pragma unroll
  for (unsigned int ks = 0u; ks < 8u; ++ks) {
    const unsigned int k0 = ks * 32u + t4 * 4u;
    const unsigned int k1 = k0 + 16u;
    qf[ks][0] = *reinterpret_cast<const unsigned int*>(&sm.u.q[warp][gid][k0]);
    qf[ks][1] = *reinterpret_cast<const unsigned int*>(&sm.u.q[warp][gid + 8u][k0]);
    qf[ks][2] = *reinterpret_cast<const unsigned int*>(&sm.u.q[warp][gid][k1]);
    qf[ks][3] = *reinterpret_cast<const unsigned int*>(&sm.u.q[warp][gid + 8u][k1]);
  }
  __syncthreads();  // Safe to overlay sm.u.q with sm.u.kv!

  // Wave P6-5: Spread cp.async (1 cp_k per 2 ks in QKt, 1 cp_v per 4 np in PV0 -> 0 MIO bursts!)
  const unsigned int k_col16 = (tid & 15u) << 4;
  const unsigned int k_row0 = tid >> 4;
  const unsigned int v_d = tid & 255u;
  const unsigned int v_swz = (v_d & 4u) << 2;
  auto cp_k_one = [&](unsigned int kb, unsigned int buf, unsigned int c) __attribute__((always_inline)) {
    const unsigned int row = c * 16u + k_row0;
    const unsigned int tok = kb * 64u + row;
    const bool ok = (tok < max_kv);
    cp16_ca_pred(&sm.u.kv.K[buf][row][k_col16 ^ ((row & 7u) << 4)],
                 my_k + static_cast<size_t>(ok ? tok : 0u) * kHd + k_col16, ok);
  };
  auto cp_sc = [&](unsigned int kb, unsigned int buf) __attribute__((always_inline)) {
    const unsigned int start = kb * 64u;
    if (tid < 16u) {
      const unsigned int ts = start + tid * 4u;
      const bool ok = (ts < max_kv);
      cp16_ca_pred(&sm.sKs[buf][tid * 4u], my_ks + (ok ? ts : 0u), ok);
    } else if (tid < 32u) {
      const unsigned int j = tid - 16u;
      const unsigned int ts = start + j * 4u;
      const bool ok = (ts < max_kv);
      cp16_ca_pred(&sm.sVs[buf][j * 4u], my_vs + (ok ? ts : 0u), ok);
    }
  };
  auto cp_v_one = [&](unsigned int kb, unsigned int buf, unsigned int b8) __attribute__((always_inline)) {
    const unsigned int blk8 = kb * 8u + b8;
    const bool ok = (blk8 < stride_blks8 && blk8 * 8u < max_kv);
    const unsigned int off8 = ((b8 & 3u) << 3) ^ v_swz;
    cp8_ca_pred(&sm.u.kv.Vt[buf][b8 >> 2][v_d][off8],
                my_v8 + static_cast<size_t>(ok ? blk8 : 0u) * kHd + v_d, ok);
  };

  if (n_blks > 0u) {
#pragma unroll
    for (unsigned int c = 0u; c < 4u; ++c) cp_k_one(0u, 0u, c);
    cp_sc(0u, 0u);
#pragma unroll
    for (unsigned int b8 = 0u; b8 < 8u; ++b8) cp_v_one(0u, 0u, b8);
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
  }
  __syncthreads();

  float m0 = -1e20f, l0 = 0.0f, m1 = -1e20f, l1 = 0.0f;
  float acc_o[32][4];
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    acc_o[nt][0] = acc_o[nt][1] = acc_o[nt][2] = acc_o[nt][3] = 0.0f;
  }

  const unsigned int x4_r = (lane & 7u) + ((lane >> 4) << 3);
  const unsigned int x4_c = ((lane >> 3) & 1u) << 4;
  const unsigned int x4_swz = (x4_r & 7u) << 4;
  const unsigned int vt_c = x4_c ^ ((x4_r & 4u) << 2);
  (void)lim_hi;

  for (unsigned int kb = 0u; kb < n_blks; ++kb) {
    const bool cc = (kb >= full_blks);
    const unsigned int buf = kb & 1u;
    const unsigned int kv_start = kb * 64u;
    const bool has_next = (kb + 1u < n_blks);

    float sr[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) sr[nt][0] = sr[nt][1] = sr[nt][2] = sr[nt][3] = 0.0f;

    unsigned int kb0, kb1, kb2, kb3;
    ldm_x4(kb0, kb1, kb2, kb3, &sm.u.kv.K[buf][x4_r][x4_c ^ x4_swz]);
#pragma unroll
    for (unsigned int ks = 0u; ks < 8u; ++ks) {
      const unsigned int q0 = qf[ks][0], q1 = qf[ks][1], q2 = qf[ks][2], q3 = qf[ks][3];
      if (has_next && (ks & 1u) == 0u) cp_k_one(kb + 1u, buf ^ 1u, ks >> 1);
#pragma unroll
      for (unsigned int np = 0u; np < 4u; ++np) {
        unsigned int n0, n1, n2, n3;
        const unsigned int next_np = (np + 1u) & 3u;
        const unsigned int next_ks = ks + ((np == 3u) ? 1u : 0u);
        if (next_ks < 8u) {
          const unsigned int kr = next_np * 16u + x4_r;
          ldm_x4(n0, n1, n2, n3, &sm.u.kv.K[buf][kr][(next_ks * 32u + x4_c) ^ x4_swz]);
        }
        mma_fp8_raw(sr[np * 2u + 0u], q0, q1, q2, q3, kb0, kb1);
        mma_fp8_raw(sr[np * 2u + 1u], q0, q1, q2, q3, kb2, kb3);
        kb0 = n0;
        kb1 = n1;
        kb2 = n2;
        kb3 = n3;
      }
    }
    if (has_next) cp_sc(kb + 1u, buf ^ 1u);

    float rm0 = -1e30f, rm1 = -1e30f;
    if (!cc) {
#pragma unroll
      for (unsigned int nt = 0u; nt < 8u; ++nt) {
        const unsigned int c0 = nt * 8u + t4 * 2u;
        const float2 ks2 = *reinterpret_cast<const float2*>(&sm.sKs[buf][c0]);
        sr[nt][0] *= qs0 * ks2.x;
        sr[nt][1] *= qs0 * ks2.y;
        sr[nt][2] *= qs1 * ks2.x;
        sr[nt][3] *= qs1 * ks2.y;
        rm0 = fmaxf(rm0, fmaxf(sr[nt][0], sr[nt][1]));
        rm1 = fmaxf(rm1, fmaxf(sr[nt][2], sr[nt][3]));
      }
    } else {
#pragma unroll
      for (unsigned int nt = 0u; nt < 8u; ++nt) {
        const unsigned int c0 = nt * 8u + t4 * 2u;
        const float2 ks2 = *reinterpret_cast<const float2*>(&sm.sKs[buf][c0]);
        const int gk0 = static_cast<int>(kv_start + c0);
        const int gk1 = gk0 + 1;
        sr[nt][0] = (gk0 <= lim0) ? (sr[nt][0] * qs0 * ks2.x) : -1e30f;
        sr[nt][1] = (gk1 <= lim0) ? (sr[nt][1] * qs0 * ks2.y) : -1e30f;
        sr[nt][2] = (gk0 <= lim1) ? (sr[nt][2] * qs1 * ks2.x) : -1e30f;
        sr[nt][3] = (gk1 <= lim1) ? (sr[nt][3] * qs1 * ks2.y) : -1e30f;
        rm0 = fmaxf(rm0, fmaxf(sr[nt][0], sr[nt][1]));
        rm1 = fmaxf(rm1, fmaxf(sr[nt][2], sr[nt][3]));
      }
    }
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));
    const float mn0 = fmaxf(m0, rm0);
    const float mn1 = fmaxf(m1, rm1);
    const float eo0 = (m0 > -1e19f) ? ((mn0 == m0) ? 1.0f : ex2_fast(m0 - mn0)) : 0.0f;
    const float eo1 = (m1 > -1e19f) ? ((mn1 == m1) ? 1.0f : ex2_fast(m1 - mn1)) : 0.0f;
    float ps0 = 0.0f, ps1 = 0.0f;

    auto pack_pair = [&](int off_nt, unsigned int& a0, unsigned int& a1, unsigned int& a2,
                         unsigned int& a3, unsigned int& sfa) __attribute__((always_inline)) {
      float pv0[4][2], pv1[4][2], pm0 = 0.0f, pm1 = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int nt = off_nt + i;
        const unsigned int c0 = static_cast<unsigned int>(nt) * 8u + t4 * 2u;
        const float p00 = ex2_fast(sr[nt][0] - mn0);
        const float p01 = ex2_fast(sr[nt][1] - mn0);
        const float p10 = ex2_fast(sr[nt][2] - mn1);
        const float p11 = ex2_fast(sr[nt][3] - mn1);
        ps0 += p00 + p01;
        ps1 += p10 + p11;
        const float2 vs2 = *reinterpret_cast<const float2*>(&sm.sVs[buf][c0]);
        pv0[i][0] = p00 * vs2.x;
        pv0[i][1] = p01 * vs2.y;
        pv1[i][0] = p10 * vs2.x;
        pv1[i][1] = p11 * vs2.y;
        pm0 = fmaxf(pm0, fmaxf(pv0[i][0], pv0[i][1]));
        pm1 = fmaxf(pm1, fmaxf(pv1[i][0], pv1[i][1]));
      }
      pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 1));
      pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 2));
      pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 1));
      pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 2));
      unsigned int ue0, ue1;
      float inv0, inv1;
      pv_to_ue8m0(pm0, ue0, inv0);
      pv_to_ue8m0(pm1, ue1, inv1);
      sfa = (t4 == 0u) ? ue0 : ue1;
      unsigned int p[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        unsigned short h0, h1;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
            : "=h"(h0)
            : "f"(pv0[i][1] * inv0), "f"(pv0[i][0] * inv0));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
            : "=h"(h1)
            : "f"(pv1[i][1] * inv1), "f"(pv1[i][0] * inv1));
        p[i] = (static_cast<unsigned int>(h1) << 16) | static_cast<unsigned int>(h0);
      }
      const unsigned int u0l = __shfl_sync(0xFFFFFFFFu, p[0], src_lo);
      const unsigned int u0h = __shfl_sync(0xFFFFFFFFu, p[0], src_hi);
      const unsigned int u1l = __shfl_sync(0xFFFFFFFFu, p[1], src_lo);
      const unsigned int u1h = __shfl_sync(0xFFFFFFFFu, p[1], src_hi);
      const unsigned int u2l = __shfl_sync(0xFFFFFFFFu, p[2], src_lo);
      const unsigned int u2h = __shfl_sync(0xFFFFFFFFu, p[2], src_hi);
      const unsigned int u3l = __shfl_sync(0xFFFFFFFFu, p[3], src_lo);
      const unsigned int u3h = __shfl_sync(0xFFFFFFFFu, p[3], src_hi);
      const unsigned int rl = (t4 < 2u) ? u0l : u1l;
      const unsigned int rh = (t4 < 2u) ? u0h : u1h;
      const unsigned int sl = (t4 < 2u) ? u2l : u3l;
      const unsigned int sh = (t4 < 2u) ? u2h : u3h;
      a0 = __byte_perm(rl, rh, 0x5410u);
      a1 = __byte_perm(rl, rh, 0x7632u);
      a2 = __byte_perm(sl, sh, 0x5410u);
      a3 = __byte_perm(sl, sh, 0x7632u);
    };

    {
      unsigned int a0, a1, a2, a3, sfa;
      pack_pair(0, a0, a1, a2, a3, sfa);
      if (__any_sync(0xFFFFFFFFu, (eo0 != 1.0f) | (eo1 != 1.0f))) {
#pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
          acc_o[nt][0] *= eo0;
          acc_o[nt][1] *= eo0;
          acc_o[nt][2] *= eo1;
          acc_o[nt][3] *= eo1;
        }
      }
      unsigned int vb0, vb1, vb2, vb3;
      ldm_x4(vb0, vb1, vb2, vb3, &sm.u.kv.Vt[buf][0][x4_r][vt_c]);
#pragma unroll
      for (int np = 0; np < 16; ++np) {
        if (has_next && (np & 1) == 0) cp_v_one(kb + 1u, buf ^ 1u, np >> 1);
        unsigned int n0, n1, n2, n3;
        if (np + 1 < 16) {
          ldm_x4(n0, n1, n2, n3, &sm.u.kv.Vt[buf][0][(np + 1) * 16u + x4_r][vt_c]);
        }
        mma_fp8_sfa(acc_o[np * 2 + 0], a0, a1, a2, a3, vb0, vb1, sfa);
        mma_fp8_sfa(acc_o[np * 2 + 1], a0, a1, a2, a3, vb2, vb3, sfa);
        vb0 = n0;
        vb1 = n1;
        vb2 = n2;
        vb3 = n3;
      }
    }
    if (has_next) asm volatile("cp.async.commit_group;");

    {
      unsigned int a0, a1, a2, a3, sfa;
      pack_pair(4, a0, a1, a2, a3, sfa);
      ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1);
      ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
      ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1);
      ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);
      m0 = mn0;
      l0 = l0 * eo0 + ps0;
      m1 = mn1;
      l1 = l1 * eo1 + ps1;

      unsigned int vb0, vb1, vb2, vb3;
      ldm_x4(vb0, vb1, vb2, vb3, &sm.u.kv.Vt[buf][1][x4_r][vt_c]);
#pragma unroll
      for (int np = 0; np < 16; ++np) {
        unsigned int n0, n1, n2, n3;
        if (np + 1 < 16) {
          ldm_x4(n0, n1, n2, n3, &sm.u.kv.Vt[buf][1][(np + 1) * 16u + x4_r][vt_c]);
        }
        mma_fp8_sfa(acc_o[np * 2 + 0], a0, a1, a2, a3, vb0, vb1, sfa);
        mma_fp8_sfa(acc_o[np * 2 + 1], a0, a1, a2, a3, vb2, vb3, sfa);
        vb0 = n0;
        vb1 = n1;
        vb2 = n2;
        vb3 = n3;
      }
    }
    if (has_next) {
      asm volatile("cp.async.wait_group 0;");
      __syncthreads();
    }
  }

  if constexpr (FUSE_FP4) {
    // Wave P6-5: 2-pass SMEM-staged coalesced Gate load (32 KB in K) + coalesced uint4 o_fp4 flush!
    const unsigned int qh = kvh * kGqa + gid;
    const unsigned int k_pad = nq * 16u;
    const float inv_g6 = inv_g_a * (1.0f / 6.0f);
    const float g_a = rcp_fast(inv_g_a);
    auto sig_fast = [](float g) __attribute__((always_inline)) -> float {
      return rcp_fast(__fadd_rn(1.0f, ex2_fast(__fmul_rn(-g, 1.4426950408889634f))));
    };
    __nv_bfloat16* s_gate = reinterpret_cast<__nv_bfloat16*>(&sm.u.kv.K[0][0][0]);
    unsigned char* s_o4 = &sm.u.kv.Vt[0][0][0][0];

    auto do_fp4_pass = [&](unsigned int odd, unsigned int r, bool valid, float l_val,
                           int slot_off) __attribute__((always_inline)) {
      const float inv_l = (l_val > 0.0f) ? rcp_fast(l_val) : 0.0f;
      __syncthreads();
#pragma unroll
      for (unsigned int p = 0u; p < 8u; ++p) {
        const unsigned int idx = p * 256u + tid;
        const unsigned int w = idx >> 8;
        const unsigned int gh = (idx >> 5) & 7u;
        const unsigned int c8 = (idx & 31u) * 8u;
        const unsigned int tok = cta_r0 + w * 2u + odd;
        const bool ok = (tok < num_tokens);
        cp16_ca_pred(s_gate + idx * 8u,
                     gate + static_cast<size_t>(ok ? tok : 0u) * gate_tok_stride +
                         static_cast<size_t>(kvh * kGqa + gh) * gate_head_stride + c8,
                     ok);
      }
      asm volatile("cp.async.commit_group;");
      asm volatile("cp.async.wait_group 0;");
      __syncthreads();
      if constexpr (OUT_MX8) {
        if (valid) {
          const __nv_bfloat16* gr = s_gate + (warp * 8u + gid) * 256u;
          unsigned char* sq8 = s_o4 + (warp * 8u + gid) * 256u;
          unsigned int sc_lo = 0u, sc_hi = 0u;
#pragma unroll
          for (unsigned int b = 0u; b < 8u; ++b) {
            float v[8];
            float amax = 0.0f;
#pragma unroll
            for (unsigned int k = 0u; k < 4u; ++k) {
              const unsigned int nt = b * 4u + k;
              const unsigned int col = nt * 8u + t4 * 2u;
              const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gr + col));
              v[2 * k + 0] = (acc_o[nt][slot_off + 0] * inv_l) * sig_fast(gf.x);
              v[2 * k + 1] = (acc_o[nt][slot_off + 1] * inv_l) * sig_fast(gf.y);
              amax = fmaxf(amax, fmaxf(fabsf(v[2 * k + 0]), fabsf(v[2 * k + 1])));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            unsigned int eb = 127u;
            float inv_s = 0.0f;
            if (amax > 0.0f) {
              const unsigned int u = __float_as_uint(amax * (1.0f / 448.0f));
              eb = ((u + 0x007FFFFFu) >> 23) & 0xFFu;
              if (eb < 1u) eb = 1u;
              if (eb > 253u) eb = 253u;
              inv_s = __uint_as_float((254u - eb) << 23);
            }
#pragma unroll
            for (unsigned int k = 0u; k < 4u; ++k) {
              const unsigned int nt = b * 4u + k;
              const unsigned int col = nt * 8u + t4 * 2u;
              unsigned short h2;
              asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                  : "=h"(h2) : "f"(__fmul_rn(v[2 * k + 1], inv_s)), "f"(__fmul_rn(v[2 * k + 0], inv_s)));
              *reinterpret_cast<unsigned short*>(sq8 + col) = h2;
            }
            if (b < 4u) sc_lo |= (eb << (8u * b));
            else sc_hi |= (eb << (8u * (b - 4u)));
          }
          if (t4 == 0u) {
            const unsigned int k_pad_mx8 = nq * 8u;
            *reinterpret_cast<unsigned int*>(o_sf_swz_opt + attn_sf_swz_off(r, qh * 8u, k_pad_mx8)) = sc_lo;
            *reinterpret_cast<unsigned int*>(o_sf_swz_opt + attn_sf_swz_off(r, qh * 8u + 4u, k_pad_mx8)) = sc_hi;
          }
        } else if (r < m_pad && t4 == 0u) {
          const unsigned int k_pad_mx8 = nq * 8u;
          *reinterpret_cast<unsigned int*>(o_sf_swz_opt + attn_sf_swz_off(r, qh * 8u, k_pad_mx8)) = 0u;
          *reinterpret_cast<unsigned int*>(o_sf_swz_opt + attn_sf_swz_off(r, qh * 8u + 4u, k_pad_mx8)) = 0u;
        }
        __syncthreads();
#pragma unroll
        for (unsigned int p = 0u; p < 4u; ++p) {
          const unsigned int idx = p * 256u + tid;
          const unsigned int w = idx >> 7;
          const unsigned int gh = (idx >> 4) & 7u;
          const unsigned int c16 = (idx & 15u) * 16u;
          const unsigned int tok = cta_r0 + w * 2u + odd;
          if (tok < num_tokens) {
            const uint4 v = *reinterpret_cast<const uint4*>(s_o4 + (w * 8u + gh) * 256u + c16);
            void* dst = o_fp4_opt + (static_cast<size_t>(tok) * nq + (kvh * kGqa + gh)) * 256u + c16;
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
          }
        }
      } else {
        if (valid) {
          const __nv_bfloat16* gr = s_gate + (warp * 8u + gid) * 256u;
          unsigned char* sq = s_o4 + (warp * 8u + gid) * 128u;
#pragma unroll
          for (unsigned int gl = 0u; gl < 4u; ++gl) {
            unsigned int sc4 = 0u;
#pragma unroll
            for (unsigned int b = 0u; b < 4u; ++b) {
              const unsigned int dp = gl * 4u + b;
              const unsigned int nt0 = 2u * dp;
              const unsigned int nt1 = nt0 + 1u;
              const unsigned int col0 = nt0 * 8u + t4 * 2u;
              const unsigned int col1 = nt1 * 8u + t4 * 2u;
              const float2 gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gr + col0));
              const float2 gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gr + col1));
              const float v0 = (acc_o[nt0][slot_off + 0] * inv_l) * sig_fast(gf0.x);
              const float v1 = (acc_o[nt0][slot_off + 1] * inv_l) * sig_fast(gf0.y);
              const float v2 = (acc_o[nt1][slot_off + 0] * inv_l) * sig_fast(gf1.x);
              const float v3 = (acc_o[nt1][slot_off + 1] * inv_l) * sig_fast(gf1.y);
              float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
              amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
              amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
              float f8_val;
              const unsigned int sb = f32_to_e4m3_fast(amax * inv_g6, f8_val);
              const float dec = __fmul_rn(f8_val, g_a);
              const float iq = (dec > 0.0f) ? rcp_fast(dec) : 0.0f;
              unsigned int b0, b1;
              asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
                  : "=r"(b0)
                  : "f"(__fmul_rn(v0, iq)), "f"(__fmul_rn(v1, iq)));
              asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
                  : "=r"(b1)
                  : "f"(__fmul_rn(v2, iq)), "f"(__fmul_rn(v3, iq)));
              unsigned int lo = b0 | (__shfl_xor_sync(0xFFFFFFFFu, b0, 1) << 8);
              lo |= (__shfl_xor_sync(0xFFFFFFFFu, lo, 2) << 16);
              unsigned int hi = b1 | (__shfl_xor_sync(0xFFFFFFFFu, b1, 1) << 8);
              hi |= (__shfl_xor_sync(0xFFFFFFFFu, hi, 2) << 16);
              if (t4 == 0u) {
                *reinterpret_cast<uint2*>(sq + dp * 8u) = make_uint2(lo, hi);
                sc4 |= (sb << (8u * b));
              }
            }
            if (t4 == 0u) {
              *reinterpret_cast<unsigned int*>(
                  o_sf_swz_opt + attn_sf_swz_off(r, qh * 16u + gl * 4u, k_pad)) = sc4;
            }
          }
        } else if (r < m_pad && t4 == 0u) {
#pragma unroll
          for (unsigned int gl = 0u; gl < 4u; ++gl) {
            *reinterpret_cast<unsigned int*>(
                o_sf_swz_opt + attn_sf_swz_off(r, qh * 16u + gl * 4u, k_pad)) = 0u;
          }
        }
        __syncthreads();
#pragma unroll
        for (unsigned int p = 0u; p < 2u; ++p) {
          const unsigned int idx = p * 256u + tid;
          const unsigned int w = idx >> 6;
          const unsigned int gh = (idx >> 3) & 7u;
          const unsigned int c16 = (idx & 7u) * 16u;
          const unsigned int tok = cta_r0 + w * 2u + odd;
          if (tok < num_tokens) {
            const uint4 v = *reinterpret_cast<const uint4*>(s_o4 + (w * 8u + gh) * 128u + c16);
            void* dst = o_fp4_opt + (static_cast<size_t>(tok) * nq + (kvh * kGqa + gh)) * 128u + c16;
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
          }
        }
      }
    };
    do_fp4_pass(0u, r0, has_r0, l0, 0);
    do_fp4_pass(1u, r1, has_r1, l1, 2);
  } else {
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (has_r0) {
      __nv_bfloat16* o0_h = O + (static_cast<size_t>(r0) * nq + kvh * kGqa + gid) * kHd;
#pragma unroll
      for (int nt = 0; nt < 32; ++nt) {
        const unsigned int col0 = static_cast<unsigned int>(nt) * 8u + t4 * 2u;
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(acc_o[nt][0] * inv_l0, acc_o[nt][1] * inv_l0);
        *reinterpret_cast<unsigned int*>(o0_h + col0) = *reinterpret_cast<const unsigned int*>(&p0);
      }
    }
    if (has_r1) {
      __nv_bfloat16* o1_h = O + (static_cast<size_t>(r1) * nq + kvh * kGqa + gid) * kHd;
#pragma unroll
      for (int nt = 0; nt < 32; ++nt) {
        const unsigned int col0 = static_cast<unsigned int>(nt) * 8u + t4 * 2u;
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(acc_o[nt][2] * inv_l1, acc_o[nt][3] * inv_l1);
        *reinterpret_cast<unsigned int*>(o1_h + col0) = *reinterpret_cast<const unsigned int*>(&p1);
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256, 1) minicpmo_prefill_attn_fp8_16tok_w16_fp4(
    const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ k_fp8,
    const unsigned int* __restrict__ v_fp8, const float* __restrict__ k_scale,
    const float* __restrict__ v_scale, const __nv_bfloat16* __restrict__ gate,
    unsigned char* __restrict__ o_fp4_opt, unsigned char* __restrict__ o_sf_swz_opt,
    const unsigned int num_tokens, const unsigned int m_pad, const unsigned int start_pos,
    const unsigned int nq, const unsigned int nkv, const unsigned int stride_blks,
    const unsigned int gate_tok_stride, const unsigned int gate_head_stride,
    const float inv_sqrt_d, const float inv_g_a) {
  minicpmo_prefill_attn_fp8_16tok_w16_impl<true, false>(
      Q, nullptr, nullptr, k_fp8, v_fp8, k_scale, v_scale, gate, nullptr, o_fp4_opt, o_sf_swz_opt,
      num_tokens, m_pad, start_pos, nq, nkv, stride_blks, gate_tok_stride, gate_head_stride,
      inv_sqrt_d, inv_g_a);
}

extern "C" __global__ void __launch_bounds__(256, 1) minicpmo_prefill_attn_fp8_16tok_w16_mx8(
    const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ k_fp8,
    const unsigned int* __restrict__ v_fp8, const float* __restrict__ k_scale,
    const float* __restrict__ v_scale, const __nv_bfloat16* __restrict__ gate,
    unsigned char* __restrict__ o_mx8_q, unsigned char* __restrict__ o_mx8_sc,
    const unsigned int num_tokens, const unsigned int m_pad, const unsigned int start_pos,
    const unsigned int nq, const unsigned int nkv, const unsigned int stride_blks,
    const unsigned int gate_tok_stride, const unsigned int gate_head_stride,
    const float inv_sqrt_d, const float inv_g_a) {
  minicpmo_prefill_attn_fp8_16tok_w16_impl<true, false, true>(
      Q, nullptr, nullptr, k_fp8, v_fp8, k_scale, v_scale, gate, nullptr, o_mx8_q, o_mx8_sc,
      num_tokens, m_pad, start_pos, nq, nkv, stride_blks, gate_tok_stride, gate_head_stride,
      inv_sqrt_d, inv_g_a);
}

extern "C" __global__ void __launch_bounds__(256, 1) minicpmo_prefill_attn_fp8_16tok_w16_mx8_q8(
    const unsigned char* __restrict__ Q_fp8, const float* __restrict__ Q_sc,
    const unsigned char* __restrict__ k_fp8, const unsigned int* __restrict__ v_fp8,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const __nv_bfloat16* __restrict__ gate, unsigned char* __restrict__ o_mx8_q,
    unsigned char* __restrict__ o_mx8_sc, const unsigned int num_tokens,
    const unsigned int m_pad, const unsigned int start_pos, const unsigned int nq,
    const unsigned int nkv, const unsigned int stride_blks, const unsigned int gate_tok_stride,
    const unsigned int gate_head_stride, const float inv_sqrt_d, const float inv_g_a) {
  minicpmo_prefill_attn_fp8_16tok_w16_impl<true, true, true>(
      nullptr, Q_fp8, Q_sc, k_fp8, v_fp8, k_scale, v_scale, gate, nullptr, o_mx8_q, o_mx8_sc,
      num_tokens, m_pad, start_pos, nq, nkv, stride_blks, gate_tok_stride, gate_head_stride,
      inv_sqrt_d, inv_g_a);
}

extern "C" __global__ void __launch_bounds__(256, 1) minicpmo_prefill_attn_fp8_16tok_w16_fp4_q8(
    const unsigned char* __restrict__ Q_fp8, const float* __restrict__ Q_sc,
    const unsigned char* __restrict__ k_fp8, const unsigned int* __restrict__ v_fp8,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const __nv_bfloat16* __restrict__ gate, unsigned char* __restrict__ o_fp4_opt,
    unsigned char* __restrict__ o_sf_swz_opt, const unsigned int num_tokens,
    const unsigned int m_pad, const unsigned int start_pos, const unsigned int nq,
    const unsigned int nkv, const unsigned int stride_blks, const unsigned int gate_tok_stride,
    const unsigned int gate_head_stride, const float inv_sqrt_d, const float inv_g_a) {
  minicpmo_prefill_attn_fp8_16tok_w16_impl<true, true>(
      nullptr, Q_fp8, Q_sc, k_fp8, v_fp8, k_scale, v_scale, gate, nullptr, o_fp4_opt, o_sf_swz_opt,
      num_tokens, m_pad, start_pos, nq, nkv, stride_blks, gate_tok_stride, gate_head_stride,
      inv_sqrt_d, inv_g_a);
}

extern "C" __global__ void __launch_bounds__(256, 1) minicpmo_prefill_attn_fp8_16tok_w16(
    const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ k_fp8,
    const unsigned int* __restrict__ v_fp8, const float* __restrict__ k_scale,
    const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ O,
    const unsigned int num_tokens, const unsigned int m_pad, const unsigned int start_pos,
    const unsigned int nq, const unsigned int nkv, const unsigned int stride_blks,
    const float inv_sqrt_d) {
  minicpmo_prefill_attn_fp8_16tok_w16_impl<false, false>(
      Q, nullptr, nullptr, k_fp8, v_fp8, k_scale, v_scale, nullptr, O, nullptr, nullptr, num_tokens,
      m_pad, start_pos, nq, nkv, stride_blks, 0u, 0u, inv_sqrt_d, 1.0f);
}

// ── 3. 2-Warp TC GQA=8 Split-K Decode/Verify (`m16n8k16`, BF16 KV, 0 padding) ─
// Transposed contractions: S^T[16,8] = K[16,256] @ Q^T[256,8], O^T[256,8] = V^T[256,16] @ P^T[16,8].
// Grid: (num_splits, num_rows, nkv), Block: (64, 1, 1).
extern "C" __global__ void __launch_bounds__(64, 2) minicpmo_decode_attn_gqa8_splitk(
    const __nv_bfloat16* __restrict__ Q,        // [num_rows, nq, 256]
    const __nv_bfloat16* __restrict__ K_cache,  // [max_ctx, nkv, 256]
    const __nv_bfloat16* __restrict__ V_cache,  // [max_ctx, nkv, 256]
    float* __restrict__ split_o,                // [num_rows, nkv, num_splits, 8, 256]
    float* __restrict__ split_ml,               // [num_rows, nkv, num_splits, 8, 2]
    const unsigned int* __restrict__ d_step_pos,  // [0]=pos0
    const unsigned int num_rows, const unsigned int nq, const unsigned int nkv,
    const unsigned int num_splits, const float inv_sqrt_d) {
  atlas_pdl_enter();
  constexpr unsigned int BC = 16u;
  constexpr unsigned int HD = 256u;
  constexpr unsigned int HD_PAD = 264u;
  constexpr unsigned int CHUNKS = BC * (HD / 8u);

  const unsigned int sp = blockIdx.x;
  const unsigned int r = blockIdx.y;
  const unsigned int kvh = blockIdx.z;
  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int g = lane >> 2;
  const unsigned int t4 = lane & 3u;

  const unsigned int pos = d_step_pos[0] + r;
  const unsigned int seq_len = pos + 1u;
  const unsigned int eff_splits = min(num_splits, max(1u, (seq_len + 63u) >> 6));
  if (sp >= eff_splits) return;
  const unsigned int total_blocks = (seq_len + BC - 1u) / BC;
  const unsigned int b_per_sp = (total_blocks + eff_splits - 1u) / eff_splits;
  const unsigned int b0 = sp * b_per_sp;
  const unsigned int b1 = min(total_blocks, b0 + b_per_sp);

  const size_t ml_base =
      ((static_cast<size_t>(r) * nkv + kvh) * num_splits + sp) * 8u;
  const size_t o_base = ml_base * HD;

  if (b0 >= b1) {
    if (tid < 8u) {
      split_ml[(ml_base + tid) * 2u + 0u] = -1e30f;
      split_ml[(ml_base + tid) * 2u + 1u] = 0.0f;
    }
    return;
  }

  __shared__ __align__(16) __nv_bfloat16 smem_K[BC][HD_PAD];
  __shared__ __align__(16) __nv_bfloat16 smem_V[BC][HD_PAD];
  __shared__ float smem_S[2][BC][8];
  __shared__ __align__(16) __nv_bfloat16 smem_P[8][BC + 8];
  __shared__ float smem_m[8];
  __shared__ float smem_l[8];
  __shared__ float smem_exp_old[8];

  const unsigned int k_w_base = warp * 128u;
  const __nv_bfloat16* Q_h = Q + (static_cast<size_t>(r) * nq + static_cast<size_t>(kvh) * 8u) * HD;
  unsigned int qf[8][2];
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    const unsigned int kb = k_w_base + static_cast<unsigned int>(ks) * 16u;
    qf[ks][0] = *reinterpret_cast<const unsigned int*>(&Q_h[static_cast<size_t>(g) * HD + kb + t4 * 2u]);
    qf[ks][1] =
        *reinterpret_cast<const unsigned int*>(&Q_h[static_cast<size_t>(g) * HD + kb + t4 * 2u + 8u]);
  }

  float acc_o[8][4];
#pragma unroll
  for (int mt = 0; mt < 8; ++mt) {
    acc_o[mt][0] = acc_o[mt][1] = acc_o[mt][2] = acc_o[mt][3] = 0.0f;
  }
  if (tid < 8u) {
    smem_m[tid] = -1e30f;
    smem_l[tid] = 0.0f;
  }

  const size_t kv_row_elems = static_cast<size_t>(nkv) * HD;
  const size_t kv_head_off = static_cast<size_t>(kvh) * HD;

  // Preload first K block
  {
    const unsigned int ks0 = b0 * BC;
    const unsigned int kl0 = min(BC, seq_len - ks0);
#pragma unroll
    for (unsigned int idx = tid; idx < CHUNKS; idx += 64u) {
      const unsigned int row = idx >> 5;
      const unsigned int col = (idx & 31u) << 3;
      if (row < kl0) {
        minicpmo_attn::cp16_ca(&smem_K[row][col],
                               K_cache + static_cast<size_t>(ks0 + row) * kv_row_elems + kv_head_off + col);
      } else {
        *reinterpret_cast<uint4*>(&smem_K[row][col]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
  }
  __syncthreads();

  const unsigned int pv_m_base = warp * 128u;
  for (unsigned int blk = b0; blk < b1; ++blk) {
    const unsigned int kv_start = blk * BC;
    const unsigned int kv_len = min(BC, seq_len - kv_start);
    const bool has_next = (blk + 1u < b1);

    // Async load V[blk]
#pragma unroll
    for (unsigned int idx = tid; idx < CHUNKS; idx += 64u) {
      const unsigned int row = idx >> 5;
      const unsigned int col = (idx & 31u) << 3;
      if (row < kv_len) {
        minicpmo_attn::cp16_ca(&smem_V[row][col],
                               V_cache + static_cast<size_t>(kv_start + row) * kv_row_elems + kv_head_off + col);
      } else {
        *reinterpret_cast<uint4*>(&smem_V[row][col]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;");

    // QK^T: S^T[16, 8] = K[16, 256] @ Q^T[256, 8]
    float acc_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned short* sK = reinterpret_cast<const unsigned short*>(smem_K);
    const unsigned int mr0 = g;
    const unsigned int mr1 = g + 8u;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const unsigned int kc0 = k_w_base + static_cast<unsigned int>(ks) * 16u + t4 * 2u;
      const unsigned int kc1 = kc0 + 8u;
      const unsigned int a0 = *reinterpret_cast<const unsigned int*>(&sK[mr0 * HD_PAD + kc0]);
      const unsigned int a1 = *reinterpret_cast<const unsigned int*>(&sK[mr1 * HD_PAD + kc0]);
      const unsigned int a2 = *reinterpret_cast<const unsigned int*>(&sK[mr0 * HD_PAD + kc1]);
      const unsigned int a3 = *reinterpret_cast<const unsigned int*>(&sK[mr1 * HD_PAD + kc1]);
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(acc_s[0]), "+f"(acc_s[1]), "+f"(acc_s[2]), "+f"(acc_s[3])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(qf[ks][0]), "r"(qf[ks][1]));
    }
    smem_S[warp][mr0][t4 * 2u] = acc_s[0];
    smem_S[warp][mr0][t4 * 2u + 1u] = acc_s[1];
    smem_S[warp][mr1][t4 * 2u] = acc_s[2];
    smem_S[warp][mr1][t4 * 2u + 1u] = acc_s[3];
    __syncthreads();

    // Early prefetch K[blk + 1]
    if (has_next) {
      const unsigned int next_start = (blk + 1u) * BC;
      const unsigned int next_len = min(BC, seq_len - next_start);
#pragma unroll
      for (unsigned int idx = tid; idx < CHUNKS; idx += 64u) {
        const unsigned int row = idx >> 5;
        const unsigned int col = (idx & 31u) << 3;
        if (row < next_len) {
          minicpmo_attn::cp16_ca(
              &smem_K[row][col],
              K_cache + static_cast<size_t>(next_start + row) * kv_row_elems + kv_head_off + col);
        } else {
          *reinterpret_cast<uint4*>(&smem_K[row][col]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      asm volatile("cp.async.commit_group;");
    }

    // Softmax over 8 GQA heads (each warp handles 4 heads, 8 threads/head? No: 16 cols per head -> 2 heads per warp -> 4 heads total? Use 8 threads per head or 16 threads per head!)
    // 64 threads = 4 groups of 16 threads -> 2 iterations cover all 8 heads!
    {
      const unsigned int h_grp = tid >> 4;  // 0..3
      const unsigned int col = tid & 15u;   // 0..15
#pragma unroll
      for (unsigned int pass = 0u; pass < 2u; ++pass) {
        const unsigned int h = h_grp + pass * 4u;
        float s = (col < kv_len) ? ((smem_S[0][col][h] + smem_S[1][col][h]) * inv_sqrt_d) : -1e30f;
        float rm = s;
        rm = fmaxf(rm, __shfl_xor_sync(0xFFFFFFFFu, rm, 8));
        rm = fmaxf(rm, __shfl_xor_sync(0xFFFFFFFFu, rm, 4));
        rm = fmaxf(rm, __shfl_xor_sync(0xFFFFFFFFu, rm, 2));
        rm = fmaxf(rm, __shfl_xor_sync(0xFFFFFFFFu, rm, 1));
        const float m_old = smem_m[h];
        const float m_new = fmaxf(m_old, rm);
        const float exp_old = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
        const float p = (col < kv_len) ? __expf(s - m_new) : 0.0f;
        float ps = p;
        ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 8);
        ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 4);
        ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 2);
        ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 1);
        smem_P[h][col] = __float2bfloat16_rn(p);
        if (col == 0u) {
          smem_m[h] = m_new;
          smem_l[h] = smem_l[h] * exp_old + ps;
          smem_exp_old[h] = exp_old;
        }
      }
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 1;");
    } else {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

    // Rescale acc_o by exp_old for each N-col (g = 0..7 is Q-head h!)
    // Output of m16n8k16: acc_o[mt][0,1] = cols (2*t4, 2*t4+1) for row mr0, [2,3] for mr1
    const float eo0 = smem_exp_old[t4 * 2u];
    const float eo1 = smem_exp_old[t4 * 2u + 1u];

    // Load P^T[16, 8] into B fragments: B is [N=8, K=16] row-major -> smem_P[g][2*t4..+2, +8..+10]
    const unsigned int pb0 = *reinterpret_cast<const unsigned int*>(&smem_P[g][t4 * 2u]);
    const unsigned int pb1 = *reinterpret_cast<const unsigned int*>(&smem_P[g][t4 * 2u + 8u]);

    // PV: O^T[256, 8] = V^T[256, 16] @ P^T[16, 8], each warp does 8 m16 tiles = 128 dims!
    const unsigned short* sV = reinterpret_cast<const unsigned short*>(smem_V);
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
      acc_o[mt][0] *= eo0;
      acc_o[mt][1] *= eo1;
      acc_o[mt][2] *= eo0;
      acc_o[mt][3] *= eo1;
      const unsigned int d0 = pv_m_base + static_cast<unsigned int>(mt) * 16u + g;
      const unsigned int d1 = d0 + 8u;
      const unsigned int k0 = t4 * 2u;
      const unsigned int k1 = k0 + 8u;
      const unsigned int a0 =
          static_cast<unsigned int>(sV[k0 * HD_PAD + d0]) |
          (static_cast<unsigned int>(sV[(k0 + 1u) * HD_PAD + d0]) << 16);
      const unsigned int a1 =
          static_cast<unsigned int>(sV[k0 * HD_PAD + d1]) |
          (static_cast<unsigned int>(sV[(k0 + 1u) * HD_PAD + d1]) << 16);
      const unsigned int a2 =
          static_cast<unsigned int>(sV[k1 * HD_PAD + d0]) |
          (static_cast<unsigned int>(sV[(k1 + 1u) * HD_PAD + d0]) << 16);
      const unsigned int a3 =
          static_cast<unsigned int>(sV[k1 * HD_PAD + d1]) |
          (static_cast<unsigned int>(sV[(k1 + 1u) * HD_PAD + d1]) << 16);
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(acc_o[mt][0]), "+f"(acc_o[mt][1]), "+f"(acc_o[mt][2]), "+f"(acc_o[mt][3])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(pb0), "r"(pb1));
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();
  }

  // Write partial unnormalized O and (m, l)
  const unsigned int h0 = t4 * 2u;
  const unsigned int h1 = h0 + 1u;
#pragma unroll
  for (int mt = 0; mt < 8; ++mt) {
    const unsigned int d0 = pv_m_base + static_cast<unsigned int>(mt) * 16u + g;
    const unsigned int d1 = d0 + 8u;
    split_o[o_base + static_cast<size_t>(h0) * HD + d0] = acc_o[mt][0];
    split_o[o_base + static_cast<size_t>(h1) * HD + d0] = acc_o[mt][1];
    split_o[o_base + static_cast<size_t>(h0) * HD + d1] = acc_o[mt][2];
    split_o[o_base + static_cast<size_t>(h1) * HD + d1] = acc_o[mt][3];
  }
  if (tid < 8u) {
    split_ml[(ml_base + tid) * 2u + 0u] = smem_m[tid];
    split_ml[(ml_base + tid) * 2u + 1u] = smem_l[tid];
  }
}

// ── 4. Split-K Combine + Fused `O * sigmoid(gate)` ──────────────────────────
// Grid: (nq, num_rows, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) minicpmo_decode_attn_gqa8_combine(
    const float* __restrict__ split_o,          // [num_rows, nkv, num_splits, 8, 256]
    const float* __restrict__ split_ml,         // [num_rows, nkv, num_splits, 8, 2]
    const __nv_bfloat16* __restrict__ gate,     // [num_rows, nq, 256]
    __nv_bfloat16* __restrict__ out,            // [num_rows, nq, 256]
    const unsigned int* __restrict__ d_step_pos,
    const unsigned int nq, const unsigned int nkv, const unsigned int num_splits) {
  atlas_pdl_enter();
  const unsigned int qh = blockIdx.x;
  const unsigned int r = blockIdx.y;
  const unsigned int d = threadIdx.x;
  const unsigned int kvh = qh >> 3;
  const unsigned int lh = qh & 7u;
  const unsigned int seq_len = d_step_pos[0] + r + 1u;
  const unsigned int eff_splits = min(num_splits, max(1u, (seq_len + 63u) >> 6));

  float m_max = -1e30f;
  for (unsigned int sp = 0u; sp < eff_splits; ++sp) {
    const size_t idx = (((static_cast<size_t>(r) * nkv + kvh) * num_splits + sp) * 8u + lh) * 2u;
    m_max = fmaxf(m_max, split_ml[idx]);
  }
  float l_tot = 0.0f;
  float o_tot = 0.0f;
  for (unsigned int sp = 0u; sp < eff_splits; ++sp) {
    const size_t ml_i = (((static_cast<size_t>(r) * nkv + kvh) * num_splits + sp) * 8u + lh);
    const float m = split_ml[ml_i * 2u + 0u];
    const float l = split_ml[ml_i * 2u + 1u];
    if (l > 0.0f && m > -1e29f) {
      const float w = __expf(m - m_max);
      l_tot += l * w;
      o_tot += split_o[ml_i * 256u + d] * w;
    }
  }
  const size_t out_off = (static_cast<size_t>(r) * nq + qh) * 256u + d;
  const float gv = __bfloat162float(gate[out_off]);
  const float sig = 1.0f / (1.0f + __expf(-gv));
  const float val = (l_tot > 0.0f) ? ((o_tot / l_tot) * sig) : 0.0f;
  out[out_off] = __float2bfloat16_rn(val);
}

// ── 5. Exact BF16 Causal FlashAttention-2 Prefill (`HD=256`, 1-tok/CTA) ─────
// Used for short prefills (`total <= 64`) or bit-exact parity mode (`GLITTER_MINICPMO_BF16_ATTN=1`).
// Grid: (num_tokens, nkv, 1), Block: (64, 1, 1).
extern "C" __global__ void __launch_bounds__(64, 2) minicpmo_prefill_attn_bf16_gqa8(
    const __nv_bfloat16* __restrict__ Q,        // [num_tokens, nq, 256]
    const __nv_bfloat16* __restrict__ K_cache,  // [max_ctx, nkv, 256]
    const __nv_bfloat16* __restrict__ V_cache,  // [max_ctx, nkv, 256]
    __nv_bfloat16* __restrict__ O,              // [num_tokens, nq, 256]
    const unsigned int num_tokens, const unsigned int start_pos, const unsigned int nq,
    const unsigned int nkv, const float inv_sqrt_d) {
  atlas_pdl_enter();
  constexpr unsigned int BC = 16u;
  constexpr unsigned int HD = 256u;
  constexpr unsigned int HD_PAD = 264u;
  constexpr unsigned int CHUNKS = BC * (HD / 8u);

  const unsigned int r = blockIdx.x;
  if (r >= num_tokens) return;
  const unsigned int kvh = blockIdx.y;
  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int g = lane >> 2;
  const unsigned int t4 = lane & 3u;

  const unsigned int seq_len = start_pos + r + 1u;
  const unsigned int num_kv_blocks = (seq_len + BC - 1u) / BC;

  __shared__ __align__(16) __nv_bfloat16 smem_K[BC][HD_PAD];
  __shared__ __align__(16) __nv_bfloat16 smem_V[BC][HD_PAD];
  __shared__ float smem_S[2][BC][8];
  __shared__ __align__(16) __nv_bfloat16 smem_P[8][BC + 8];
  __shared__ float smem_m[8];
  __shared__ float smem_l[8];
  __shared__ float smem_exp_old[8];

  const unsigned int k_w_base = warp * 128u;
  const __nv_bfloat16* Q_h = Q + (static_cast<size_t>(r) * nq + static_cast<size_t>(kvh) * 8u) * HD;
  unsigned int qf[8][2];
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    const unsigned int kb = k_w_base + static_cast<unsigned int>(ks) * 16u;
    qf[ks][0] = *reinterpret_cast<const unsigned int*>(&Q_h[static_cast<size_t>(g) * HD + kb + t4 * 2u]);
    qf[ks][1] =
        *reinterpret_cast<const unsigned int*>(&Q_h[static_cast<size_t>(g) * HD + kb + t4 * 2u + 8u]);
  }
  float acc_o[8][4];
#pragma unroll
  for (int mt = 0; mt < 8; ++mt) {
    acc_o[mt][0] = acc_o[mt][1] = acc_o[mt][2] = acc_o[mt][3] = 0.0f;
  }
  if (tid < 8u) {
    smem_m[tid] = -1e30f;
    smem_l[tid] = 0.0f;
  }

  const size_t kv_row_elems = static_cast<size_t>(nkv) * HD;
  const size_t kv_head_off = static_cast<size_t>(kvh) * HD;

  if (num_kv_blocks > 0u) {
    const unsigned int kl0 = min(BC, seq_len);
#pragma unroll
    for (unsigned int idx = tid; idx < CHUNKS; idx += 64u) {
      const unsigned int row = idx >> 5;
      const unsigned int col = (idx & 31u) << 3;
      if (row < kl0) {
        minicpmo_attn::cp16_ca(&smem_K[row][col],
                               K_cache + static_cast<size_t>(row) * kv_row_elems + kv_head_off + col);
      } else {
        *reinterpret_cast<uint4*>(&smem_K[row][col]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
  }
  __syncthreads();

  const unsigned int pv_m_base = warp * 128u;
  for (unsigned int blk = 0u; blk < num_kv_blocks; ++blk) {
    const unsigned int kv_start = blk * BC;
    const unsigned int kv_len = min(BC, seq_len - kv_start);
    const bool has_next = (blk + 1u < num_kv_blocks);

#pragma unroll
    for (unsigned int idx = tid; idx < CHUNKS; idx += 64u) {
      const unsigned int row = idx >> 5;
      const unsigned int col = (idx & 31u) << 3;
      if (row < kv_len) {
        minicpmo_attn::cp16_ca(&smem_V[row][col],
                               V_cache + static_cast<size_t>(kv_start + row) * kv_row_elems + kv_head_off + col);
      } else {
        *reinterpret_cast<uint4*>(&smem_V[row][col]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;");

    float acc_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned short* sK = reinterpret_cast<const unsigned short*>(smem_K);
    const unsigned int mr0 = g;
    const unsigned int mr1 = g + 8u;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const unsigned int kc0 = k_w_base + static_cast<unsigned int>(ks) * 16u + t4 * 2u;
      const unsigned int kc1 = kc0 + 8u;
      const unsigned int a0 = *reinterpret_cast<const unsigned int*>(&sK[mr0 * HD_PAD + kc0]);
      const unsigned int a1 = *reinterpret_cast<const unsigned int*>(&sK[mr1 * HD_PAD + kc0]);
      const unsigned int a2 = *reinterpret_cast<const unsigned int*>(&sK[mr0 * HD_PAD + kc1]);
      const unsigned int a3 = *reinterpret_cast<const unsigned int*>(&sK[mr1 * HD_PAD + kc1]);
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(acc_s[0]), "+f"(acc_s[1]), "+f"(acc_s[2]), "+f"(acc_s[3])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(qf[ks][0]), "r"(qf[ks][1]));
    }
    smem_S[warp][mr0][t4 * 2u] = acc_s[0];
    smem_S[warp][mr0][t4 * 2u + 1u] = acc_s[1];
    smem_S[warp][mr1][t4 * 2u] = acc_s[2];
    smem_S[warp][mr1][t4 * 2u + 1u] = acc_s[3];
    __syncthreads();

    if (has_next) {
      const unsigned int next_start = (blk + 1u) * BC;
      const unsigned int next_len = min(BC, seq_len - next_start);
#pragma unroll
      for (unsigned int idx = tid; idx < CHUNKS; idx += 64u) {
        const unsigned int row = idx >> 5;
        const unsigned int col = (idx & 31u) << 3;
        if (row < next_len) {
          minicpmo_attn::cp16_ca(
              &smem_K[row][col],
              K_cache + static_cast<size_t>(next_start + row) * kv_row_elems + kv_head_off + col);
        } else {
          *reinterpret_cast<uint4*>(&smem_K[row][col]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      asm volatile("cp.async.commit_group;");
    }

    {
      const unsigned int h_grp = tid >> 4;
      const unsigned int col = tid & 15u;
#pragma unroll
      for (unsigned int pass = 0u; pass < 2u; ++pass) {
        const unsigned int h = h_grp + pass * 4u;
        float s = (col < kv_len) ? ((smem_S[0][col][h] + smem_S[1][col][h]) * inv_sqrt_d) : -1e30f;
        float rm = s;
        rm = fmaxf(rm, __shfl_xor_sync(0xFFFFFFFFu, rm, 8));
        rm = fmaxf(rm, __shfl_xor_sync(0xFFFFFFFFu, rm, 4));
        rm = fmaxf(rm, __shfl_xor_sync(0xFFFFFFFFu, rm, 2));
        rm = fmaxf(rm, __shfl_xor_sync(0xFFFFFFFFu, rm, 1));
        const float m_old = smem_m[h];
        const float m_new = fmaxf(m_old, rm);
        const float exp_old = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
        const float p = (col < kv_len) ? __expf(s - m_new) : 0.0f;
        float ps = p;
        ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 8);
        ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 4);
        ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 2);
        ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 1);
        smem_P[h][col] = __float2bfloat16_rn(p);
        if (col == 0u) {
          smem_m[h] = m_new;
          smem_l[h] = smem_l[h] * exp_old + ps;
          smem_exp_old[h] = exp_old;
        }
      }
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 1;");
    } else {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

    const float eo0 = smem_exp_old[t4 * 2u];
    const float eo1 = smem_exp_old[t4 * 2u + 1u];
    const unsigned int pb0 = *reinterpret_cast<const unsigned int*>(&smem_P[g][t4 * 2u]);
    const unsigned int pb1 = *reinterpret_cast<const unsigned int*>(&smem_P[g][t4 * 2u + 8u]);
    const unsigned short* sV = reinterpret_cast<const unsigned short*>(smem_V);
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
      acc_o[mt][0] *= eo0;
      acc_o[mt][1] *= eo1;
      acc_o[mt][2] *= eo0;
      acc_o[mt][3] *= eo1;
      const unsigned int d0 = pv_m_base + static_cast<unsigned int>(mt) * 16u + g;
      const unsigned int d1 = d0 + 8u;
      const unsigned int k0 = t4 * 2u;
      const unsigned int k1 = k0 + 8u;
      const unsigned int a0 =
          static_cast<unsigned int>(sV[k0 * HD_PAD + d0]) |
          (static_cast<unsigned int>(sV[(k0 + 1u) * HD_PAD + d0]) << 16);
      const unsigned int a1 =
          static_cast<unsigned int>(sV[k0 * HD_PAD + d1]) |
          (static_cast<unsigned int>(sV[(k0 + 1u) * HD_PAD + d1]) << 16);
      const unsigned int a2 =
          static_cast<unsigned int>(sV[k1 * HD_PAD + d0]) |
          (static_cast<unsigned int>(sV[(k1 + 1u) * HD_PAD + d0]) << 16);
      const unsigned int a3 =
          static_cast<unsigned int>(sV[k1 * HD_PAD + d1]) |
          (static_cast<unsigned int>(sV[(k1 + 1u) * HD_PAD + d1]) << 16);
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(acc_o[mt][0]), "+f"(acc_o[mt][1]), "+f"(acc_o[mt][2]), "+f"(acc_o[mt][3])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(pb0), "r"(pb1));
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();
  }

  const unsigned int h0 = t4 * 2u;
  const unsigned int h1 = h0 + 1u;
  const float inv_l0 = (smem_l[h0] > 0.0f) ? (1.0f / smem_l[h0]) : 0.0f;
  const float inv_l1 = (smem_l[h1] > 0.0f) ? (1.0f / smem_l[h1]) : 0.0f;
  __nv_bfloat16* O_h = O + (static_cast<size_t>(r) * nq + static_cast<size_t>(kvh) * 8u) * HD;
#pragma unroll
  for (int mt = 0; mt < 8; ++mt) {
    const unsigned int d0 = pv_m_base + static_cast<unsigned int>(mt) * 16u + g;
    const unsigned int d1 = d0 + 8u;
    O_h[static_cast<size_t>(h0) * HD + d0] = __float2bfloat16_rn(acc_o[mt][0] * inv_l0);
    O_h[static_cast<size_t>(h1) * HD + d0] = __float2bfloat16_rn(acc_o[mt][1] * inv_l1);
    O_h[static_cast<size_t>(h0) * HD + d1] = __float2bfloat16_rn(acc_o[mt][2] * inv_l0);
    O_h[static_cast<size_t>(h1) * HD + d1] = __float2bfloat16_rn(acc_o[mt][3] * inv_l1);
  }
}

// ── 6. CUDA-Graph-Safe Incremental 64-Tok Tail Bounding-Box Update (Decode/Verify) ──────────
// Early-exits in 1 cycle unless `[pos0 .. pos0 + num_rows)` crosses a 64-token block boundary!
// Grid: (1, nkv, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) minicpmo_kv_block_bounds_update_tail(
    const __nv_bfloat16* __restrict__ k_cache,  // [max_ctx, nkv, 256]
    unsigned char* __restrict__ k_mid_fp8,      // [nkv, blk64_stride, 256]
    unsigned char* __restrict__ k_rad_fp8,      // [nkv, blk64_stride, 256]
    float* __restrict__ k_mid_sc,               // [nkv, blk64_stride]
    float* __restrict__ k_rad_sc,               // [nkv, blk64_stride]
    const unsigned int* __restrict__ d_step_pos, const unsigned int num_rows,
    const unsigned int nkv, const unsigned int blk64_stride) {
  atlas_pdl_enter();
  const unsigned int pos0 = d_step_pos[0];
  const unsigned int end_pos = pos0 + num_rows;
  const unsigned int b_start = pos0 >> 6;
  const unsigned int b_end = end_pos >> 6;
  if (b_end <= b_start) return;

  const unsigned int b = b_end - 1u;
  const unsigned int kvh = blockIdx.y;
  const unsigned int d = threadIdx.x;
  const unsigned int warp = d >> 5;
  const unsigned int lane = d & 31u;

  const unsigned int t0 = b * 64u;
  const unsigned int t1 = t0 + 64u;
  const size_t row_stride = static_cast<size_t>(nkv) * 256u;
  const size_t head_off = static_cast<size_t>(kvh) * 256u + d;

  float kmin = 1e30f;
  float kmax = -1e30f;
  for (unsigned int t = t0; t < t1; ++t) {
    const float v = __bfloat162float(k_cache[static_cast<size_t>(t) * row_stride + head_off]);
    kmin = fminf(kmin, v);
    kmax = fmaxf(kmax, v);
  }
  const float mid = 0.5f * (kmax + kmin);
  const float rad = 0.5f * (kmax - kmin);

  float am = minicpmo_attn::warp_max(fabsf(mid));
  float ar = minicpmo_attn::warp_max(rad);
  __shared__ float s_am[8];
  __shared__ float s_ar[8];
  if (lane == 0u) {
    s_am[warp] = am;
    s_ar[warp] = ar;
  }
  __syncthreads();
  if (d < 8u) {
    float vm = s_am[d];
    vm = fmaxf(vm, __shfl_xor_sync(0xFFu, vm, 4));
    vm = fmaxf(vm, __shfl_xor_sync(0xFFu, vm, 2));
    vm = fmaxf(vm, __shfl_xor_sync(0xFFu, vm, 1));
    float vr = s_ar[d];
    vr = fmaxf(vr, __shfl_xor_sync(0xFFu, vr, 4));
    vr = fmaxf(vr, __shfl_xor_sync(0xFFu, vr, 2));
    vr = fmaxf(vr, __shfl_xor_sync(0xFFu, vr, 1));
    if (d == 0u) {
      s_am[0] = vm;
      s_ar[0] = vr;
    }
  }
  __syncthreads();

  const float amax_m = s_am[0];
  const float amax_r = s_ar[0];
  const float inv_m = (amax_m > 0.0f) ? (448.0f / amax_m) : 0.0f;
  const float inv_r = (amax_r > 0.0f) ? (448.0f / amax_r) : 0.0f;

  unsigned short hm, hr;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hm) : "f"(0.0f), "f"(mid * inv_m));
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hr) : "f"(0.0f), "f"(rad * inv_r));

  const size_t blk_idx = static_cast<size_t>(kvh) * blk64_stride + b;
  k_mid_fp8[blk_idx * 256u + d] = static_cast<unsigned char>(hm & 0xFFu);
  k_rad_fp8[blk_idx * 256u + d] = static_cast<unsigned char>(hr & 0xFFu);
  if (d == 0u) {
    k_mid_sc[blk_idx] = amax_m * (1.0f / 448.0f);
    k_rad_sc[blk_idx] = amax_r * (1.0f / 448.0f);
  }
}

// ── 7. CUDA-Graph-Safe 48-CTA Decode Bounding-Box Scorer (`minicpmo_decode_blk_score_64`) ───
// Exact margin-normalized upper bound over distant blocks `[sink .. local_start)` across all 8
// GQA heads (pairing Q[0] and Q[num_rows-1] into 16 M-rows of SM121 FP8 `m16n8k32`).
// Early-exits in 10 ns whenever `n_causal_blks <= sink_blks + local_blks + topk_dist` (<= 4096 tok)!
// Grid: (24, nkv, 1) = 48 CTAs (1 CTA/SM!), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 2) minicpmo_decode_blk_score_64(
    const __nv_bfloat16* __restrict__ Q,          // [num_rows, nq, 256]
    const unsigned char* __restrict__ k_mid_fp8,  // [nkv, blk64_stride, 256]
    const unsigned char* __restrict__ k_rad_fp8,  // [nkv, blk64_stride, 256]
    const float* __restrict__ k_mid_sc,           // [nkv, blk64_stride]
    const float* __restrict__ k_rad_sc,           // [nkv, blk64_stride]
    float* __restrict__ blk_scores,               // [nkv, 4096]
    const unsigned int* __restrict__ d_step_pos, const unsigned int num_rows,
    const unsigned int nq, const unsigned int nkv, const unsigned int blk64_stride,
    const unsigned int sink_blks, const unsigned int local_blks, const unsigned int topk_dist,
    const float inv_sqrt_d, const float rad_weight) {
  atlas_pdl_enter();
  using namespace minicpmo_attn;

  const unsigned int max_kv = d_step_pos[0] + num_rows;
  const unsigned int n_causal_blks = (max_kv + 63u) >> 6;
  const unsigned int budget = sink_blks + local_blks + topk_dist;
  if (n_causal_blks <= budget) return;

  const unsigned int local_start = n_causal_blks - local_blks;
  const unsigned int n_dist = local_start - sink_blks;
  const unsigned int kvh = blockIdx.y;
  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int gid = lane >> 2;
  const unsigned int t4 = lane & 3u;

  const unsigned int r0 = 0u;
  const unsigned int r1 = (num_rows > 1u) ? (num_rows - 1u) : 0u;
  const bool has_r1 = (num_rows > 1u);

  __shared__ __align__(16) union {
    unsigned char q[16][256];
    struct {
      unsigned char mid[2][32][272];
      unsigned char rad[2][32][272];
    } kr;
  } sm;
  __shared__ float s_qs[16];
  __shared__ float s_ms[2][32];
  __shared__ float s_rs[2][32];
  __shared__ float s_wmax[4][32];

  // Quantize 16 M-rows: rows 0..7 = Q[0], rows 8..15 = Q[num_rows-1]
#pragma unroll
  for (unsigned int hi = 0u; hi < 4u; ++hi) {
    const unsigned int m = warp * 4u + hi;
    const bool is_b = (m >= 8u);
    const unsigned int tok = is_b ? r1 : r0;
    const unsigned int qh = kvh * kGqa + (m & 7u);
    if (!is_b || has_r1) {
      const __nv_bfloat16* qp = Q + (static_cast<size_t>(tok) * nq + qh) * kHd + lane * 8u;
      const uint4 qw = *reinterpret_cast<const uint4*>(qp);
      float qv[8];
      qv[0] = __uint_as_float(qw.x << 16);
      qv[1] = __uint_as_float(qw.x & 0xFFFF0000u);
      qv[2] = __uint_as_float(qw.y << 16);
      qv[3] = __uint_as_float(qw.y & 0xFFFF0000u);
      qv[4] = __uint_as_float(qw.z << 16);
      qv[5] = __uint_as_float(qw.z & 0xFFFF0000u);
      qv[6] = __uint_as_float(qw.w << 16);
      qv[7] = __uint_as_float(qw.w & 0xFFFF0000u);
      float amax = fmaxf(
          fmaxf(fmaxf(fabsf(qv[0]), fabsf(qv[1])), fmaxf(fabsf(qv[2]), fabsf(qv[3]))),
          fmaxf(fmaxf(fabsf(qv[4]), fabsf(qv[5])), fmaxf(fabsf(qv[6]), fabsf(qv[7]))));
      amax = warp_max(amax);
      const float inv_qs = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
      const unsigned int pq0 =
          pack4_e4m3(qv[0] * inv_qs, qv[1] * inv_qs, qv[2] * inv_qs, qv[3] * inv_qs);
      const unsigned int pq1 =
          pack4_e4m3(qv[4] * inv_qs, qv[5] * inv_qs, qv[6] * inv_qs, qv[7] * inv_qs);
      *reinterpret_cast<uint2*>(&sm.q[m][lane * 8u]) = make_uint2(pq0, pq1);
      if (lane == 0u) s_qs[m] = (amax * (1.0f / 448.0f)) * inv_sqrt_d;
    } else {
      *reinterpret_cast<uint2*>(&sm.q[m][lane * 8u]) = make_uint2(0u, 0u);
      if (lane == 0u) s_qs[m] = 0.0f;
    }
  }
  __syncthreads();

  unsigned int qf[8][4];
#pragma unroll
  for (unsigned int ks = 0u; ks < 8u; ++ks) {
    const unsigned int k0 = ks * 32u + t4 * 4u;
    const unsigned int k1 = k0 + 16u;
    qf[ks][0] = *reinterpret_cast<const unsigned int*>(&sm.q[gid][k0]);
    qf[ks][1] = *reinterpret_cast<const unsigned int*>(&sm.q[gid + 8u][k0]);
    qf[ks][2] = *reinterpret_cast<const unsigned int*>(&sm.q[gid][k1]);
    qf[ks][3] = *reinterpret_cast<const unsigned int*>(&sm.q[gid + 8u][k1]);
  }
  const float qs0 = s_qs[gid];
  const float qs1 = s_qs[gid + 8u];
  __syncthreads();

  const size_t kvh_off = static_cast<size_t>(kvh) * blk64_stride;
  const unsigned char* my_mid = k_mid_fp8 + kvh_off * 256u;
  const unsigned char* my_rad = k_rad_fp8 + kvh_off * 256u;
  const float* my_ms = k_mid_sc + kvh_off;
  const float* my_rs = k_rad_sc + kvh_off;
  const bool use_rad = (rad_weight > 0.0f);

  // Pass 0: Reference local+sink baseline (`n_ref <= 32` blocks, 100% L2-shared across 24 CTAs)
  const unsigned int n_ref = min(32u, sink_blks + local_blks);
  {
#pragma unroll
    for (unsigned int c = 0u; c < 4u; ++c) {
      const unsigned int idx = c * 128u + tid;
      const unsigned int row = idx >> 4;
      const unsigned int col16 = (idx & 15u) << 4;
      if (row < n_ref) {
        const unsigned int b_id =
            (row < sink_blks) ? row : (local_start + (row - sink_blks));
        cp16_ca(&sm.kr.mid[0][row][col16], my_mid + static_cast<size_t>(b_id) * 256u + col16);
        if (use_rad) {
          cp16_ca(&sm.kr.rad[0][row][col16], my_rad + static_cast<size_t>(b_id) * 256u + col16);
        }
      } else {
        *reinterpret_cast<uint4*>(&sm.kr.mid[0][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
        if (use_rad) {
          *reinterpret_cast<uint4*>(&sm.kr.rad[0][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    if (tid < 32u) {
      if (tid < n_ref) {
        const unsigned int b_id =
            (tid < sink_blks) ? tid : (local_start + (tid - sink_blks));
        s_ms[0][tid] = my_ms[b_id];
        s_rs[0][tid] = use_rad ? (my_rs[b_id] * rad_weight) : 0.0f;
      } else {
        s_ms[0][tid] = 0.0f;
        s_rs[0][tid] = 0.0f;
      }
    }
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
  }
  __syncthreads();

  float lmax0 = -1e30f;
  float lmax1 = -1e30f;
  {
    // Each of 4 warps handles 1 N-tile (8 reference blocks) -> reduce across 4 warps via SMEM!
    const unsigned int nt = warp;
    float m0[4] = {0.f, 0.f, 0.f, 0.f};
    float r0a[4] = {0.f, 0.f, 0.f, 0.f};
    const unsigned char* km_row = &sm.kr.mid[0][nt * 8u + gid][0];
    const unsigned char* kr_row = &sm.kr.rad[0][nt * 8u + gid][0];
#pragma unroll
    for (unsigned int ks = 0u; ks < 8u; ++ks) {
      const unsigned int k0 = ks * 32u + t4 * 4u;
      const unsigned int bm0 = *reinterpret_cast<const unsigned int*>(km_row + k0);
      const unsigned int bm1 = *reinterpret_cast<const unsigned int*>(km_row + k0 + 16u);
      mma_fp8_m16n8k32(m0, qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], bm0, bm1);
      if (use_rad) {
        const unsigned int br0 = *reinterpret_cast<const unsigned int*>(kr_row + k0);
        const unsigned int br1 = *reinterpret_cast<const unsigned int*>(kr_row + k0 + 16u);
        mma_fp8_m16n8k32(r0a, qf[ks][0] & 0x7F7F7F7Fu, qf[ks][1] & 0x7F7F7F7Fu,
                         qf[ks][2] & 0x7F7F7F7Fu, qf[ks][3] & 0x7F7F7F7Fu, br0, br1);
      }
    }
    const unsigned int c0 = nt * 8u + t4 * 2u;
    const unsigned int c1 = c0 + 1u;
    const float kms0 = s_ms[0][c0], kms1 = s_ms[0][c1];
    const float krs0 = s_rs[0][c0], krs1 = s_rs[0][c1];
    if (c0 < n_ref) {
      lmax0 = fmaxf(lmax0, qs0 * (m0[0] * kms0 + r0a[0] * krs0));
      if (has_r1) lmax1 = fmaxf(lmax1, qs1 * (m0[2] * kms0 + r0a[2] * krs0));
    }
    if (c1 < n_ref) {
      lmax0 = fmaxf(lmax0, qs0 * (m0[1] * kms1 + r0a[1] * krs1));
      if (has_r1) lmax1 = fmaxf(lmax1, qs1 * (m0[3] * kms1 + r0a[3] * krs1));
    }
    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xFFFFFFFFu, lmax0, 1));
    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xFFFFFFFFu, lmax0, 2));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xFFFFFFFFu, lmax1, 1));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xFFFFFFFFu, lmax1, 2));
    if (t4 == 0u) {
      s_wmax[warp][gid] = lmax0;
      s_wmax[warp][gid + 8u] = lmax1;
    }
    __syncthreads();
    lmax0 = fmaxf(fmaxf(s_wmax[0][gid], s_wmax[1][gid]), fmaxf(s_wmax[2][gid], s_wmax[3][gid]));
    lmax1 = fmaxf(fmaxf(s_wmax[0][gid + 8u], s_wmax[1][gid + 8u]),
                  fmaxf(s_wmax[2][gid + 8u], s_wmax[3][gid + 8u]));
  }
  __syncthreads();

  // Pass 1: Partition distant tiles `[0 .. n_tiles)` evenly across `gridDim.x` (24) CTAs!
  const unsigned int n_tiles = (n_dist + 31u) >> 5;
  const unsigned int t_per_cta = (n_tiles + gridDim.x - 1u) / gridDim.x;
  const unsigned int t_start = blockIdx.x * t_per_cta;
  const unsigned int t_end = min(n_tiles, t_start + t_per_cta);
  if (t_start >= t_end) return;

  float* my_scores = blk_scores + static_cast<size_t>(kvh) * 4096u;

  auto load_tile = [&](unsigned int ti, unsigned int buf) {
    const unsigned int i0 = ti * 32u;
#pragma unroll
    for (unsigned int c = 0u; c < 4u; ++c) {
      const unsigned int idx = c * 128u + tid;
      const unsigned int row = idx >> 4;
      const unsigned int col16 = (idx & 15u) << 4;
      const unsigned int di = i0 + row;
      if (di < n_dist) {
        const size_t b_id = sink_blks + di;
        cp16_ca(&sm.kr.mid[buf][row][col16], my_mid + b_id * 256u + col16);
        if (use_rad) {
          cp16_ca(&sm.kr.rad[buf][row][col16], my_rad + b_id * 256u + col16);
        }
      } else {
        *reinterpret_cast<uint4*>(&sm.kr.mid[buf][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
        if (use_rad) {
          *reinterpret_cast<uint4*>(&sm.kr.rad[buf][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    if (tid < 32u) {
      const unsigned int di = i0 + tid;
      if (di < n_dist) {
        const size_t b_id = sink_blks + di;
        s_ms[buf][tid] = my_ms[b_id];
        s_rs[buf][tid] = use_rad ? (my_rs[b_id] * rad_weight) : 0.0f;
      } else {
        s_ms[buf][tid] = 0.0f;
        s_rs[buf][tid] = 0.0f;
      }
    }
    asm volatile("cp.async.commit_group;");
  };

  load_tile(t_start, 0u);
  asm volatile("cp.async.wait_group 0;");
  __syncthreads();

  for (unsigned int ti = t_start; ti < t_end; ++ti) {
    const unsigned int buf = (ti - t_start) & 1u;
    const bool has_next = (ti + 1u < t_end);
    if (has_next) load_tile(ti + 1u, buf ^ 1u);

    // Each of 4 warps computes 8 distant blocks (`nt = warp`)!
    const unsigned int nt = warp;
    float m0[4] = {0.f, 0.f, 0.f, 0.f};
    float r0a[4] = {0.f, 0.f, 0.f, 0.f};
    const unsigned char* km_row = &sm.kr.mid[buf][nt * 8u + gid][0];
    const unsigned char* kr_row = &sm.kr.rad[buf][nt * 8u + gid][0];
#pragma unroll
    for (unsigned int ks = 0u; ks < 8u; ++ks) {
      const unsigned int k0 = ks * 32u + t4 * 4u;
      const unsigned int bm0 = *reinterpret_cast<const unsigned int*>(km_row + k0);
      const unsigned int bm1 = *reinterpret_cast<const unsigned int*>(km_row + k0 + 16u);
      mma_fp8_m16n8k32(m0, qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], bm0, bm1);
      if (use_rad) {
        const unsigned int br0 = *reinterpret_cast<const unsigned int*>(kr_row + k0);
        const unsigned int br1 = *reinterpret_cast<const unsigned int*>(kr_row + k0 + 16u);
        mma_fp8_m16n8k32(r0a, qf[ks][0] & 0x7F7F7F7Fu, qf[ks][1] & 0x7F7F7F7Fu,
                         qf[ks][2] & 0x7F7F7F7Fu, qf[ks][3] & 0x7F7F7F7Fu, br0, br1);
      }
    }
    const unsigned int c0 = nt * 8u + t4 * 2u;
    const unsigned int c1 = c0 + 1u;
    const float kms0 = s_ms[buf][c0], kms1 = s_ms[buf][c1];
    const float krs0 = s_rs[buf][c0], krs1 = s_rs[buf][c1];
    float sc0 = qs0 * (m0[0] * kms0 + r0a[0] * krs0) - lmax0;
    float sc1 = qs0 * (m0[1] * kms1 + r0a[1] * krs1) - lmax0;
    if (has_r1) {
      sc0 = fmaxf(sc0, qs1 * (m0[2] * kms0 + r0a[2] * krs0) - lmax1);
      sc1 = fmaxf(sc1, qs1 * (m0[3] * kms1 + r0a[3] * krs1) - lmax1);
    }
    // Reduce across all 8 GQA heads (gid = 0..7 share t4, lanes spaced by 4!)
    sc0 = fmaxf(sc0, __shfl_xor_sync(0xFFFFFFFFu, sc0, 4));
    sc0 = fmaxf(sc0, __shfl_xor_sync(0xFFFFFFFFu, sc0, 8));
    sc0 = fmaxf(sc0, __shfl_xor_sync(0xFFFFFFFFu, sc0, 16));
    sc1 = fmaxf(sc1, __shfl_xor_sync(0xFFFFFFFFu, sc1, 4));
    sc1 = fmaxf(sc1, __shfl_xor_sync(0xFFFFFFFFu, sc1, 8));
    sc1 = fmaxf(sc1, __shfl_xor_sync(0xFFFFFFFFu, sc1, 16));
    if (gid == 0u) {
      const unsigned int di0 = ti * 32u + c0;
      const unsigned int di1 = ti * 32u + c1;
      if (di0 < n_dist) my_scores[di0] = sc0;
      if (di1 < n_dist) my_scores[di1] = sc1;
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();
  }
}

// ── 8. CUDA-Graph-Safe Decode Top-K Distant Block Merge + Bitonic Sort (2 CTAs) ────────────
// Grid: (1, nkv, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) minicpmo_decode_blk_topk_merge(
    const float* __restrict__ blk_scores,         // [nkv, 4096]
    unsigned short* __restrict__ blk_lists,       // [nkv, blk_list_stride]
    unsigned short* __restrict__ blk_counts,      // [nkv]
    const unsigned int* __restrict__ d_step_pos, const unsigned int num_rows,
    const unsigned int blk_list_stride, const unsigned int sink_blks,
    const unsigned int local_blks, const unsigned int topk_dist) {
  atlas_pdl_enter();
  const unsigned int max_kv = d_step_pos[0] + num_rows;
  const unsigned int n_causal_blks = (max_kv + 63u) >> 6;
  const unsigned int budget = sink_blks + local_blks + topk_dist;
  if (n_causal_blks <= budget) return;

  const unsigned int local_start = n_causal_blks - local_blks;
  const unsigned int n_dist = local_start - sink_blks;
  const unsigned int kvh = blockIdx.y;
  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;

  const float* my_scores = blk_scores + static_cast<size_t>(kvh) * 4096u;
  unsigned short* my_list = blk_lists + static_cast<size_t>(kvh) * blk_list_stride;

  float reg_s[16];
  const unsigned int n_per_thr = (n_dist + 255u) >> 8;
#pragma unroll
  for (unsigned int k = 0u; k < 16u; ++k) {
    const unsigned int idx = (k << 8) + tid;
    reg_s[k] = (k < n_per_thr && idx < n_dist) ? my_scores[idx] : -1e30f;
  }

  __shared__ float s_top_v[8];
  __shared__ unsigned int s_top_i[8];
  __shared__ unsigned short s_picked[64];

  const unsigned int k_pick = min(topk_dist, 64u);
  for (unsigned int sel = 0u; sel < k_pick; ++sel) {
    float bv = -1e30f;
    unsigned int bi = 0xFFFFFFFFu;
#pragma unroll
    for (unsigned int k = 0u; k < 16u; ++k) {
      if (k < n_per_thr && reg_s[k] > bv) {
        bv = reg_s[k];
        bi = (k << 8) + tid;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
      const unsigned int oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0u) {
      s_top_v[warp] = bv;
      s_top_i[warp] = bi;
    }
    __syncthreads();
    if (tid == 0u) {
      float mv = -1e30f;
      unsigned int mi = 0u;
      for (int w = 0; w < 8; ++w) {
        if (s_top_v[w] > mv || (s_top_v[w] == mv && s_top_i[w] < mi)) {
          mv = s_top_v[w];
          mi = s_top_i[w];
        }
      }
      s_picked[sel] = static_cast<unsigned short>(sink_blks + mi);
      s_top_i[0] = mi;
    }
    __syncthreads();
    const unsigned int win_i = s_top_i[0];
    if ((win_i & 255u) == tid) reg_s[win_i >> 8] = -1e30f;
  }

  if (tid < 64u && tid >= k_pick) s_picked[tid] = 0xFFFFu;
  __syncthreads();
  for (unsigned int sz = 2u; sz <= 64u; sz <<= 1) {
    for (unsigned int st = sz >> 1; st > 0u; st >>= 1) {
      if (tid < 32u) {
        const unsigned int pos = ((tid / st) * (st << 1)) + (tid % st);
        const unsigned int partner = pos + st;
        const bool asc = ((pos & sz) == 0u);
        const unsigned short a = s_picked[pos];
        const unsigned short b = s_picked[partner];
        if (asc ? (a > b) : (a < b)) {
          s_picked[pos] = b;
          s_picked[partner] = a;
        }
      }
      __syncthreads();
    }
  }

  if (tid < sink_blks) my_list[tid] = static_cast<unsigned short>(tid);
  if (tid < k_pick) my_list[sink_blks + tid] = s_picked[tid];
  if (tid < local_blks) my_list[sink_blks + k_pick + tid] = static_cast<unsigned short>(local_start + tid);
  if (tid == 0u) blk_counts[kvh] = static_cast<unsigned short>(sink_blks + k_pick + local_blks);
}

// ── 9. SM121 FP8 Tensor-Core GQA=8 Split-K Decode/Verify (Dense + Block-Sparse, Paired 2-Tok) ─
// Pairs `(r0, r1)` x 8 GQA heads = 16 M-rows on SM121 FP8 `m16n8k32`:
//   - `seq_len <= 4096` or `force_dense`: exact full-context FP8 KV (2x less DRAM than BF16!)
//   - `seq_len > 4096` & `!force_dense`: attends ONLY the 64 selected blocks (4,096 tok -> ~0.18 ms!)
//   - Tail-byte masking on partial 4-tok V blocks guarantees zero NaN from stale bytes!
// Grid: (num_splits, ceil(num_rows / 2), nkv), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 2) minicpmo_decode_attn_gqa8_fp8_splitk(
    const __nv_bfloat16* __restrict__ Q,          // [num_rows, nq, 256]
    const unsigned char* __restrict__ k_fp8,      // [nkv, stride_blks*4, 256]
    const unsigned int* __restrict__ v_fp8,       // [nkv, stride_blks, 256]
    const float* __restrict__ k_scale,            // [nkv, stride_blks*4]
    const float* __restrict__ v_scale,            // [nkv, stride_blks*4]
    const unsigned short* __restrict__ blk_lists, // [nkv, blk_list_stride]
    float* __restrict__ split_o,                  // [num_rows, nkv, num_splits, 8, 256]
    float* __restrict__ split_ml,                 // [num_rows, nkv, num_splits, 8, 2]
    const unsigned int* __restrict__ d_step_pos, const unsigned int num_rows,
    const unsigned int nq, const unsigned int nkv, const unsigned int stride_blks,
    const unsigned int blk_list_stride, const unsigned int num_splits,
    const unsigned int sparse_budget_blks, const unsigned int force_dense,
    const float inv_sqrt_d) {
  atlas_pdl_enter();
  using namespace minicpmo_attn;

  const unsigned int sp = blockIdx.x;
  const unsigned int r0 = blockIdx.y * 2u;
  if (r0 >= num_rows) return;
  const unsigned int r1 = r0 + 1u;
  const bool has_r1 = (r1 < num_rows);
  const unsigned int kvh = blockIdx.z;

  const unsigned int pos_base = d_step_pos[0];
  const unsigned int max_kv = pos_base + num_rows;
  const unsigned int pos0 = pos_base + r0;
  const unsigned int pos1 = has_r1 ? (pos_base + r1) : pos0;

  const unsigned int n_causal_blks = (max_kv + 63u) >> 6;
  const bool use_sparse = (force_dense == 0u) && (n_causal_blks > sparse_budget_blks);
  const unsigned int total_tiles =
      use_sparse ? (sparse_budget_blks * 2u) : ((max_kv + kFp8Bc - 1u) / kFp8Bc);
  const unsigned int eff_splits = min(num_splits, max(1u, (total_tiles + 1u) >> 1));
  if (sp >= eff_splits) return;

  const unsigned int t_per_sp = (total_tiles + eff_splits - 1u) / eff_splits;
  const unsigned int t0 = sp * t_per_sp;
  const unsigned int t1 = min(total_tiles, t0 + t_per_sp);

  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int gid = lane >> 2;
  const unsigned int t4 = lane & 3u;

  const size_t ml0_base = ((static_cast<size_t>(r0) * nkv + kvh) * num_splits + sp) * 8u;
  const size_t ml1_base = ((static_cast<size_t>(r1) * nkv + kvh) * num_splits + sp) * 8u;

  if (t0 >= t1) {
    if (tid < 8u) {
      split_ml[(ml0_base + tid) * 2u + 0u] = -1e30f;
      split_ml[(ml0_base + tid) * 2u + 1u] = 0.0f;
      if (has_r1) {
        split_ml[(ml1_base + tid) * 2u + 0u] = -1e30f;
        split_ml[(ml1_base + tid) * 2u + 1u] = 0.0f;
      }
    }
    return;
  }

  const size_t total_pad = static_cast<size_t>(stride_blks) * 4u;
  const unsigned int stride_blks8 = stride_blks >> 1;
  const unsigned char* my_k = k_fp8 + static_cast<size_t>(kvh) * total_pad * 256u;
  const uint2* my_v8 =
      reinterpret_cast<const uint2*>(v_fp8) + static_cast<size_t>(kvh) * stride_blks8 * 256u;
  const float* my_ks = k_scale + static_cast<size_t>(kvh) * total_pad;
  const float* my_vs = v_scale + static_cast<size_t>(kvh) * total_pad;
  const unsigned short* my_list = blk_lists + static_cast<size_t>(kvh) * blk_list_stride;

  auto tile_kv_start = [&](unsigned int ti) -> unsigned int {
    return use_sparse ? (static_cast<unsigned int>(my_list[ti >> 1]) * 64u + (ti & 1u) * 32u)
                      : (ti * kFp8Bc);
  };

  __shared__ __align__(16) unsigned char smem_K[2][kFp8Bc][kFp8KStride];
  __shared__ __align__(16) union {
    unsigned char q[16][kHd];
    unsigned char vt[kHd][40];
  } smem_qv;
  __shared__ float smem_Qscale[16];
  __shared__ float smem_S[16][36];
  __shared__ __align__(16) unsigned char smem_P[16][36];
  __shared__ float smem_Ks[2][kFp8Bc];
  __shared__ float smem_Vs[2][kFp8Bc];
  __shared__ float smem_Pscale[16];
  __shared__ float smem_exp_old[16];
  __shared__ float smem_m[16];
  __shared__ float smem_l[16];

  // Quantize 16 query rows: rows 0..7 = r0's 8 GQA heads, rows 8..15 = r1's 8 GQA heads
#pragma unroll
  for (unsigned int hi = 0u; hi < 4u; ++hi) {
    const unsigned int m = warp * 4u + hi;
    const bool is_tok1 = (m >= 8u);
    const unsigned int tok = is_tok1 ? r1 : r0;
    const unsigned int qh = kvh * kGqa + (m & 7u);
    if (!is_tok1 || has_r1) {
      const __nv_bfloat16* qp = Q + (static_cast<size_t>(tok) * nq + qh) * kHd + lane * 8u;
      const uint4 qw = *reinterpret_cast<const uint4*>(qp);
      float qv[8];
      qv[0] = __uint_as_float(qw.x << 16);
      qv[1] = __uint_as_float(qw.x & 0xFFFF0000u);
      qv[2] = __uint_as_float(qw.y << 16);
      qv[3] = __uint_as_float(qw.y & 0xFFFF0000u);
      qv[4] = __uint_as_float(qw.z << 16);
      qv[5] = __uint_as_float(qw.z & 0xFFFF0000u);
      qv[6] = __uint_as_float(qw.w << 16);
      qv[7] = __uint_as_float(qw.w & 0xFFFF0000u);
      float amax = fmaxf(
          fmaxf(fmaxf(fabsf(qv[0]), fabsf(qv[1])), fmaxf(fabsf(qv[2]), fabsf(qv[3]))),
          fmaxf(fmaxf(fabsf(qv[4]), fabsf(qv[5])), fmaxf(fabsf(qv[6]), fabsf(qv[7]))));
      amax = warp_max(amax);
      const float inv_qs = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
      const unsigned int pq0 =
          pack4_e4m3(qv[0] * inv_qs, qv[1] * inv_qs, qv[2] * inv_qs, qv[3] * inv_qs);
      const unsigned int pq1 =
          pack4_e4m3(qv[4] * inv_qs, qv[5] * inv_qs, qv[6] * inv_qs, qv[7] * inv_qs);
      *reinterpret_cast<uint2*>(&smem_qv.q[m][lane * 8u]) = make_uint2(pq0, pq1);
      if (lane == 0u) smem_Qscale[m] = (amax * (1.0f / 448.0f)) * inv_sqrt_d;
    } else {
      *reinterpret_cast<uint2*>(&smem_qv.q[m][lane * 8u]) = make_uint2(0u, 0u);
      if (lane == 0u) smem_Qscale[m] = 0.0f;
    }
  }
  __syncthreads();

  unsigned int qf[8][4];
#pragma unroll
  for (unsigned int ks = 0u; ks < 8u; ++ks) {
    const unsigned int k0 = ks * 32u + t4 * 4u;
    const unsigned int k1 = k0 + 16u;
    qf[ks][0] = *reinterpret_cast<const unsigned int*>(&smem_qv.q[gid][k0]);
    qf[ks][1] = *reinterpret_cast<const unsigned int*>(&smem_qv.q[gid + 8u][k0]);
    qf[ks][2] = *reinterpret_cast<const unsigned int*>(&smem_qv.q[gid][k1]);
    qf[ks][3] = *reinterpret_cast<const unsigned int*>(&smem_qv.q[gid + 8u][k1]);
  }
  const float qs0 = smem_Qscale[gid];
  const float qs1 = smem_Qscale[gid + 8u];

  auto load_k_tile = [&](unsigned int ti, unsigned int buf) {
    const unsigned int ks_base = tile_kv_start(ti);
#pragma unroll
    for (unsigned int c = 0u; c < 4u; ++c) {
      const unsigned int idx = c * 128u + tid;
      const unsigned int row = idx >> 4;
      const unsigned int col16 = (idx & 15u) << 4;
      const unsigned int tok = ks_base + row;
      if (tok < max_kv) {
        cp16_ca(&smem_K[buf][row][col16], my_k + static_cast<size_t>(tok) * kHd + col16);
      } else {
        *reinterpret_cast<uint4*>(&smem_K[buf][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (tid < 32u) {
      const unsigned int tok = ks_base + tid;
      smem_Ks[buf][tid] = (tok < max_kv) ? my_ks[tok] : 0.0f;
      smem_Vs[buf][tid] = (tok < max_kv) ? my_vs[tok] : 0.0f;
    }
    asm volatile("cp.async.commit_group;");
  };

  load_k_tile(t0, 0u);
  asm volatile("cp.async.wait_group 0;");
  __syncthreads();

  float m_h[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  float l_h[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc_o[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    acc_o[nt][0] = acc_o[nt][1] = acc_o[nt][2] = acc_o[nt][3] = 0.0f;
  }

  const unsigned int pv_n_start = warp * 8u;
  const unsigned int qk_n_col = warp * 8u + gid;
  const unsigned int qk_c0 = warp * 8u + t4 * 2u;
  const unsigned int qk_c1 = qk_c0 + 1u;

  for (unsigned int ti = t0; ti < t1; ++ti) {
    const unsigned int buf = (ti - t0) & 1u;
    const unsigned int next_buf = buf ^ 1u;
    const unsigned int kv_start = tile_kv_start(ti);
    const unsigned int kv_b0 = kv_start >> 2;
    const unsigned int kv_b8 = kv_start >> 3;
    const bool has_next = (ti + 1u < t1);

    // Async load V[ti] (4 V8 blocks x 256 dims = 1024 uint2s = 8 per thread)
#pragma unroll
    for (unsigned int c = 0u; c < 8u; ++c) {
      const unsigned int idx = c * 128u + tid;
      const unsigned int b8 = idx >> 8;
      const unsigned int d = idx & 255u;
      const unsigned int blk8 = kv_b8 + b8;
      if (blk8 < stride_blks8 && (blk8 * 8u) < max_kv) {
        cp8_ca(&smem_qv.vt[d][b8 * 8u], my_v8 + static_cast<size_t>(blk8) * kHd + d);
      } else {
        *reinterpret_cast<uint2*>(&smem_qv.vt[d][b8 * 8u]) = make_uint2(0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;");

    // QK^T via SM121 FP8 m16n8k32
    float acc_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned char* k_row = &smem_K[buf][qk_n_col][0];
#pragma unroll
    for (unsigned int ks = 0u; ks < 8u; ++ks) {
      const unsigned int k0 = ks * 32u + t4 * 4u;
      const unsigned int b0 = *reinterpret_cast<const unsigned int*>(k_row + k0);
      const unsigned int b1 = *reinterpret_cast<const unsigned int*>(k_row + k0 + 16u);
      mma_fp8_m16n8k32(acc_s, qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b0, b1);
    }

    const float ks0 = smem_Ks[buf][qk_c0];
    const float ks1 = smem_Ks[buf][qk_c1];
    const unsigned int gk0 = kv_start + qk_c0;
    const unsigned int gk1 = kv_start + qk_c1;
    smem_S[gid][qk_c0] = (gk0 <= pos0) ? (acc_s[0] * qs0 * ks0) : -1e30f;
    smem_S[gid][qk_c1] = (gk1 <= pos0) ? (acc_s[1] * qs0 * ks1) : -1e30f;
    smem_S[gid + 8u][qk_c0] = (has_r1 && gk0 <= pos1) ? (acc_s[2] * qs1 * ks0) : -1e30f;
    smem_S[gid + 8u][qk_c1] = (has_r1 && gk1 <= pos1) ? (acc_s[3] * qs1 * ks1) : -1e30f;
    __syncthreads();

    if (has_next) load_k_tile(ti + 1u, next_buf);

    // Online softmax + P * v_scale -> FP8
    const float vs_lane = smem_Vs[buf][lane];
    const unsigned int g_lane = kv_start + lane;
#pragma unroll
    for (unsigned int hi = 0u; hi < 4u; ++hi) {
      const unsigned int m = warp * 4u + hi;
      const bool is_tok1 = (m >= 8u);
      const unsigned int my_pos = is_tok1 ? pos1 : pos0;
      if (!is_tok1 || has_r1) {
        const float s = smem_S[m][lane];
        const float rmax = warp_max(s);
        const float m_new = fmaxf(m_h[hi], rmax);
        const float exp_old = (m_h[hi] > -1e29f) ? __expf(m_h[hi] - m_new) : 0.0f;
        const float p = (g_lane <= my_pos && m_new > -1e29f) ? __expf(s - m_new) : 0.0f;
        const float psum = warp_sum(p);
        m_h[hi] = m_new;
        l_h[hi] = l_h[hi] * exp_old + psum;

        const float pv = p * vs_lane;
        const float pv_max = warp_max(pv);
        const float ps = pv_max * (1.0f / 448.0f);
        const float inv_ps = (pv_max > 0.0f) ? (448.0f / pv_max) : 0.0f;
        unsigned short h0;
        asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                     : "=h"(h0)
                     : "f"(0.0f), "f"(pv * inv_ps));
        smem_P[m][lane] = static_cast<unsigned char>(h0 & 0xFFu);
        if (lane == 0u) {
          smem_Pscale[m] = ps;
          smem_exp_old[m] = exp_old;
          smem_m[m] = m_h[hi];
          smem_l[m] = l_h[hi];
        }
      } else {
        smem_P[m][lane] = 0u;
        if (lane == 0u) {
          smem_Pscale[m] = 0.0f;
          smem_exp_old[m] = 0.0f;
          smem_m[m] = -1e30f;
          smem_l[m] = 0.0f;
        }
      }
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 1;");
    } else {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

    // PV via SM121 FP8 m16n8k32 with exact tail-byte masking on partial 4-tok V words
    const float eo0 = smem_exp_old[gid];
    const float eo1 = smem_exp_old[gid + 8u];
    const float ps0 = smem_Pscale[gid];
    const float ps1 = smem_Pscale[gid + 8u];
    const unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_P[gid][t4 * 4u]);
    const unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_P[gid + 8u][t4 * 4u]);
    const unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_P[gid][t4 * 4u + 16u]);
    const unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_P[gid + 8u][t4 * 4u + 16u]);
    const unsigned int blk0 = kv_b0 + t4;
    const unsigned int blk1 = kv_b0 + t4 + 4u;
    const unsigned int rem0 = (blk0 * 4u < max_kv) ? min(4u, max_kv - blk0 * 4u) : 0u;
    const unsigned int rem1 = (blk1 * 4u < max_kv) ? min(4u, max_kv - blk1 * 4u) : 0u;
    const unsigned int vmask0 = (rem0 == 4u) ? 0xFFFFFFFFu : ((1u << (rem0 * 8u)) - 1u);
    const unsigned int vmask1 = (rem1 == 4u) ? 0xFFFFFFFFu : ((1u << (rem1 * 8u)) - 1u);

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      acc_o[nt][0] *= eo0;
      acc_o[nt][1] *= eo0;
      acc_o[nt][2] *= eo1;
      acc_o[nt][3] *= eo1;
      const unsigned int d = (pv_n_start + static_cast<unsigned int>(nt)) * 8u + gid;
      const unsigned int b0 = *reinterpret_cast<const unsigned int*>(&smem_qv.vt[d][t4 * 4u]) & vmask0;
      const unsigned int b1 = *reinterpret_cast<const unsigned int*>(&smem_qv.vt[d][16u + t4 * 4u]) & vmask1;
      float t_o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      mma_fp8_m16n8k32(t_o, a0, a1, a2, a3, b0, b1);
      acc_o[nt][0] = fmaf(t_o[0], ps0, acc_o[nt][0]);
      acc_o[nt][1] = fmaf(t_o[1], ps0, acc_o[nt][1]);
      acc_o[nt][2] = fmaf(t_o[2], ps1, acc_o[nt][2]);
      acc_o[nt][3] = fmaf(t_o[3], ps1, acc_o[nt][3]);
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();
  }

  // Write partial unnormalized O and (m, l)
  const size_t o0_base = ml0_base * kHd;
  const size_t o1_base = ml1_base * kHd;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const unsigned int col0 = (pv_n_start + static_cast<unsigned int>(nt)) * 8u + t4 * 2u;
    split_o[o0_base + static_cast<size_t>(gid) * kHd + col0] = acc_o[nt][0];
    split_o[o0_base + static_cast<size_t>(gid) * kHd + col0 + 1u] = acc_o[nt][1];
    if (has_r1) {
      split_o[o1_base + static_cast<size_t>(gid) * kHd + col0] = acc_o[nt][2];
      split_o[o1_base + static_cast<size_t>(gid) * kHd + col0 + 1u] = acc_o[nt][3];
    }
  }
  if (tid < 8u) {
    split_ml[(ml0_base + tid) * 2u + 0u] = smem_m[tid];
    split_ml[(ml0_base + tid) * 2u + 1u] = smem_l[tid];
    if (has_r1) {
      split_ml[(ml1_base + tid) * 2u + 0u] = smem_m[tid + 8u];
      split_ml[(ml1_base + tid) * 2u + 1u] = smem_l[tid + 8u];
    }
  }
}

// ── 10. Split-K Combine for FP8 Decode/Verify + Fused `O * sigmoid(gate)` ──────────────────
// Grid: (nq, num_rows, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) minicpmo_decode_attn_gqa8_fp8_combine(
    const float* __restrict__ split_o,          // [num_rows, nkv, num_splits, 8, 256]
    const float* __restrict__ split_ml,         // [num_rows, nkv, num_splits, 8, 2]
    const __nv_bfloat16* __restrict__ gate,     // [num_rows, nq, 256]
    __nv_bfloat16* __restrict__ out,            // [num_rows, nq, 256]
    const unsigned int* __restrict__ d_step_pos, const unsigned int num_rows,
    const unsigned int nq, const unsigned int nkv, const unsigned int num_splits,
    const unsigned int sparse_budget_blks, const unsigned int force_dense) {
  atlas_pdl_enter();
  const unsigned int qh = blockIdx.x;
  const unsigned int r = blockIdx.y;
  const unsigned int d = threadIdx.x;
  const unsigned int kvh = qh >> 3;
  const unsigned int lh = qh & 7u;

  const unsigned int max_kv = d_step_pos[0] + num_rows;
  const unsigned int n_causal_blks = (max_kv + 63u) >> 6;
  const bool use_sparse = (force_dense == 0u) && (n_causal_blks > sparse_budget_blks);
  const unsigned int total_tiles =
      use_sparse ? (sparse_budget_blks * 2u) : ((max_kv + 31u) >> 5);
  const unsigned int eff_splits = min(num_splits, max(1u, (total_tiles + 1u) >> 1));

  float m_max = -1e30f;
  for (unsigned int sp = 0u; sp < eff_splits; ++sp) {
    const size_t idx = (((static_cast<size_t>(r) * nkv + kvh) * num_splits + sp) * 8u + lh) * 2u;
    m_max = fmaxf(m_max, split_ml[idx]);
  }
  float l_tot = 0.0f;
  float o_tot = 0.0f;
  for (unsigned int sp = 0u; sp < eff_splits; ++sp) {
    const size_t ml_i = (((static_cast<size_t>(r) * nkv + kvh) * num_splits + sp) * 8u + lh);
    const float m = split_ml[ml_i * 2u + 0u];
    const float l = split_ml[ml_i * 2u + 1u];
    if (l > 0.0f && m > -1e29f) {
      const float w = __expf(m - m_max);
      l_tot += l * w;
      o_tot += split_o[ml_i * 256u + d] * w;
    }
  }
  const size_t out_off = (static_cast<size_t>(r) * nq + qh) * 256u + d;
  const float gv = __bfloat162float(gate[out_off]);
  const float sig = 1.0f / (1.0f + __expf(-gv));
  const float val = (l_tot > 0.0f) ? ((o_tot / l_tot) * sig) : 0.0f;
  out[out_off] = __float2bfloat16_rn(val);
}
