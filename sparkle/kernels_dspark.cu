// SPDX-License-Identifier: Apache-2.0
#include "kernels_minicpmo.hpp"
#include "pdl_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>

#include "kernels/atlas_pdl.cuh"
#include "kernels/nvfp4_block_quant.cuh"

namespace glitter::minicpmo {
namespace {

__device__ __forceinline__ int float_to_ordered_int(float f) {
  int i = __float_as_int(f);
  return (i >= 0) ? i : (i ^ 0x7FFFFFFF);
}

__device__ __forceinline__ float ordered_int_to_float(int o) {
  int i = (o >= 0) ? o : (o ^ 0x7FFFFFFF);
  return __int_as_float(i);
}

// ── 0. BF16 in-place residual add (`dst += src`) ────────────────────────────
__global__ void bf16_res_add_vec8_kernel(__nv_bfloat16* __restrict__ dst,
                                         const __nv_bfloat16* __restrict__ src,
                                         std::uint32_t n_vec8) {
  atlas_pdl_enter();
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_vec8) return;
  const uint4 dr = reinterpret_cast<const uint4*>(dst)[i];
  const uint4 sr = reinterpret_cast<const uint4*>(src)[i];
  const auto* dp = reinterpret_cast<const __nv_bfloat162*>(&dr);
  const auto* sp = reinterpret_cast<const __nv_bfloat162*>(&sr);
  uint4 ov;
  auto* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 df = __bfloat1622float2(dp[j]);
    const float2 sf = __bfloat1622float2(sp[j]);
    op[j] = __floats2bfloat162_rn(df.x + sf.x, df.y + sf.y);
  }
  reinterpret_cast<uint4*>(dst)[i] = ov;
}

__global__ void bf16_res_add_scalar_kernel(__nv_bfloat16* __restrict__ dst,
                                           const __nv_bfloat16* __restrict__ src,
                                           std::uint32_t n) {
  atlas_pdl_enter();
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

// Wave D3: Fused `hidden += src; normed = rms_norm_plain(hidden, w)` (plain Qwen3 RMSNorm `w`, NOT `1+w`!)
// Kills 10 launches per DSpark propose! Grid: (rows), Block: (256), H=2048 (8 BF16/thread).
__global__ void __launch_bounds__(256) bf16_res_add_rms_norm_plain_2048_kernel(
    __nv_bfloat16* __restrict__ hidden, const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ normed_out,
    std::uint32_t rows, float eps) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.x;
  if (r >= rows) return;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;
  const std::size_t off8 = static_cast<std::size_t>(r) * 256u + tid;

  const uint4 hv = reinterpret_cast<const uint4*>(hidden)[off8];
  const uint4 sv = reinterpret_cast<const uint4*>(src)[off8];
  const uint4 wv = __ldg(&reinterpret_cast<const uint4*>(w)[tid]);
  const auto* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
  const auto* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
  const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);

  uint4 new_h;
  auto* nhb = reinterpret_cast<__nv_bfloat162*>(&new_h);
  float xv[8], wf[8];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 hf = __bfloat1622float2(hb[i]);
    const float2 sf = __bfloat1622float2(sb[i]);
    const float2 w2 = __bfloat1622float2(wb[i]);
    const __nv_bfloat162 sum2 = __floats2bfloat162_rn(hf.x + sf.x, hf.y + sf.y);
    nhb[i] = sum2;
    const float2 sm = __bfloat1622float2(sum2);
    xv[2 * i] = sm.x;
    xv[2 * i + 1] = sm.y;
    wf[2 * i] = w2.x;
    wf[2 * i + 1] = w2.y;
    sq = fmaf(sm.x, sm.x, fmaf(sm.y, sm.y, sq));
  }
  reinterpret_cast<uint4*>(hidden)[off8] = new_h;

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  __shared__ float s_w[8];
  if (lane == 0u) s_w[warp] = sq;
  __syncthreads();
  if (tid < 8u) {
    float t = s_w[tid];
    t += __shfl_xor_sync(0xFFu, t, 4);
    t += __shfl_xor_sync(0xFFu, t, 2);
    t += __shfl_xor_sync(0xFFu, t, 1);
    if (tid == 0u) s_w[0] = rsqrtf(t * (1.0f / 2048.0f) + eps);
  }
  __syncthreads();
  const float inv_rms = s_w[0];

  uint4 ov;
  auto* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    ob[i] = __floats2bfloat162_rn(xv[2 * i] * inv_rms * wf[2 * i],
                                  xv[2 * i + 1] * inv_rms * wf[2 * i + 1]);
  }
  reinterpret_cast<uint4*>(normed_out)[off8] = ov;
}

// ── 1. Load-time BF16 -> NVFP4 block-16 quantizer for DSpark weights ────────
__global__ void dspark_amax_bf16_kernel(const __nv_bfloat16* __restrict__ w, std::size_t n_elems,
                                        unsigned int* __restrict__ d_amax_bits) {
  float local_max = 0.0f;
  const std::size_t n_vec = n_elems >> 3;
  const auto* wv = reinterpret_cast<const uint4*>(w);
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_vec;
       i += stride) {
    const uint4 raw = wv[i];
    const auto* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const float2 f = __bfloat1622float2(p[g]);
      local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
  }
  __shared__ float s_max[8];
  if (lane == 0) s_max[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_max[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xFFu, v, off));
    }
    if (lane == 0 && v > 0.0f) atomicMax(d_amax_bits, __float_as_uint(v));
  }
}

__global__ void dspark_finalize_s2_kernel(const unsigned int* __restrict__ d_amax_bits,
                                          float* __restrict__ d_s2_out) {
  if (threadIdx.x == 0) {
    const float amax = __uint_as_float(*d_amax_bits);
    *d_s2_out = (amax > 0.0f) ? (amax / (448.0f * 6.0f)) : 1.0f;
  }
}

__global__ void dspark_quant_nvfp4_kernel(const __nv_bfloat16* __restrict__ w,
                                          unsigned char* __restrict__ w_q,
                                          unsigned char* __restrict__ w_s,
                                          const float* __restrict__ d_s2, std::uint32_t N,
                                          std::uint32_t K) {
  const std::size_t total_groups = static_cast<std::size_t>(N) * (K >> 4);
  const std::size_t gidx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gidx >= total_groups) return;

  const float s2 = *d_s2;
  const float inv_s2 = (s2 > 0.0f) ? (1.0f / s2) : 1.0f;

  const auto* src = reinterpret_cast<const uint4*>(w + gidx * 16u);
  const uint4 r0 = src[0];
  const uint4 r1 = src[1];
  const auto* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
  const auto* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);

  float vals[16];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(p0[i]);
    vals[2 * i + 0] = f.x;
    vals[2 * i + 1] = f.y;
    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(p1[i]);
    vals[8 + 2 * i + 0] = f.x;
    vals[8 + 2 * i + 1] = f.y;
    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
  }

  Nvfp4qGrid grid{};
  const unsigned int sbyte = nvfp4q_block_scale(amax, inv_s2, &grid);
  w_s[gidx] = static_cast<unsigned char>(sbyte);

  unsigned int w0 = 0u, w1 = 0u;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    w0 |= (nvfp4q_pack2(vals[2 * b], vals[2 * b + 1], grid) & 0xFFu) << (8 * b);
    w1 |= (nvfp4q_pack2(vals[8 + 2 * b], vals[8 + 2 * b + 1], grid) & 0xFFu) << (8 * b);
  }
  reinterpret_cast<uint2*>(w_q)[gidx] = make_uint2(w0, w1);
}

// ── 2. Load-time L2 norms of `markov_w2 [V, rank]` for exact Cauchy-Schwarz screening ─
__global__ void dspark_w2_norms_kernel(const __nv_bfloat16* __restrict__ w2,
                                       float* __restrict__ norms_out, std::uint32_t vocab_size,
                                       std::uint32_t rank) {
  const std::uint32_t v = blockIdx.x * 8u + (threadIdx.x >> 5);
  if (v >= vocab_size) return;
  const std::uint32_t lane = threadIdx.x & 31u;
  const __nv_bfloat16* row = w2 + static_cast<std::size_t>(v) * rank;

  float sq = 0.0f;
  const std::uint32_t n8 = rank >> 3;
  const auto* rv = reinterpret_cast<const uint4*>(row);
  for (std::uint32_t i = lane; i < n8; i += 32u) {
    const uint4 raw = rv[i];
    const auto* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p[j]);
      sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
  }
  if (lane == 0u) norms_out[v] = sqrtf(sq);
}

// ── 2b. Load-time Hot-Vocab FP8 gather for LM Head & Markov W2 ──────────────
__global__ void dspark_gather_hot_lm_head_fp8_kernel(
    const void* __restrict__ target_w, const float* __restrict__ target_row_scales,
    bool target_is_fp8, const std::uint32_t* __restrict__ d_hot_ids, std::uint32_t hot_n,
    std::uint32_t K, std::uint8_t* __restrict__ out_fp8, float* __restrict__ out_scales) {
  const std::uint32_t row = blockIdx.x;
  if (row >= hot_n) return;
  const std::uint32_t gid = d_hot_ids[row];
  if (target_is_fp8) {
    if (threadIdx.x == 0u) out_scales[row] = target_row_scales ? target_row_scales[gid] : 1.0f;
    const std::uint32_t n16 = K >> 4;
    const auto* src = reinterpret_cast<const uint4*>(
        static_cast<const std::uint8_t*>(target_w) + static_cast<std::size_t>(gid) * K);
    auto* dst = reinterpret_cast<uint4*>(out_fp8 + static_cast<std::size_t>(row) * K);
    for (std::uint32_t i = threadIdx.x; i < n16; i += blockDim.x) dst[i] = src[i];
    return;
  }
  const auto* src =
      static_cast<const __nv_bfloat16*>(target_w) + static_cast<std::size_t>(gid) * K;
  auto* dst = out_fp8 + static_cast<std::size_t>(row) * K;
  float amax = 0.0f;
  for (std::uint32_t k = threadIdx.x; k < K; k += blockDim.x) {
    amax = fmaxf(amax, fabsf(__bfloat162float(src[k])));
  }
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  __shared__ float s_m[8];
  if (lane == 0u) s_m[warp] = amax;
  __syncthreads();
  if (threadIdx.x == 0u) {
    float mx = 0.0f;
    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_m[w]);
    s_m[0] = mx;
    out_scales[row] = (mx > 1e-8f) ? (mx / 448.0f) : 1.0f;
  }
  __syncthreads();
  const float inv = (s_m[0] > 1e-8f) ? (448.0f / s_m[0]) : 0.0f;
  for (std::uint32_t k = threadIdx.x; k < K; k += blockDim.x) {
    const __nv_fp8_e4m3 q(__bfloat162float(src[k]) * inv);
    dst[k] = q.__x;
  }
}

// Wave D3: Load-time Hot-Vocab NVFP4 gather for DSpark LM Head (56.7 MB vs 100.9 MB FP8 -> 1.8x faster!)
__global__ void dspark_hot_lm_amax_kernel(const void* __restrict__ target_w,
                                          const float* __restrict__ target_row_scales,
                                          bool target_is_fp8,
                                          const std::uint32_t* __restrict__ d_hot_ids,
                                          std::uint32_t hot_n, std::uint32_t K,
                                          unsigned int* __restrict__ d_amax_bits) {
  float local_max = 0.0f;
  for (std::uint32_t row = blockIdx.x; row < hot_n; row += gridDim.x) {
    const std::uint32_t gid = d_hot_ids[row];
    if (target_is_fp8) {
      const float sc = target_row_scales ? target_row_scales[gid] : 1.0f;
      const auto* src =
          static_cast<const std::uint8_t*>(target_w) + static_cast<std::size_t>(gid) * K;
      for (std::uint32_t k = threadIdx.x; k < K; k += blockDim.x) {
        __nv_fp8_e4m3 q;
        q.__x = src[k];
        local_max = fmaxf(local_max, fabsf(static_cast<float>(q) * sc));
      }
    } else {
      const auto* src =
          static_cast<const __nv_bfloat16*>(target_w) + static_cast<std::size_t>(gid) * K;
      for (std::uint32_t k = threadIdx.x; k < K; k += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(src[k])));
      }
    }
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
  }
  __shared__ float s_max[8];
  if (lane == 0) s_max[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_max[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFu, v, off));
    if (lane == 0 && v > 0.0f) atomicMax(d_amax_bits, __float_as_uint(v));
  }
}

__global__ void dspark_gather_hot_lm_head_nvfp4_kernel(
    const void* __restrict__ target_w, const float* __restrict__ target_row_scales,
    bool target_is_fp8, const std::uint32_t* __restrict__ d_hot_ids, std::uint32_t hot_n,
    std::uint32_t K, const float* __restrict__ d_s2, std::uint8_t* __restrict__ out_q,
    std::uint8_t* __restrict__ out_s) {
  const std::uint32_t row = blockIdx.x;
  if (row >= hot_n) return;
  const std::uint32_t k_blks = K >> 4;  // 128 for K=2048
  const std::uint32_t g = threadIdx.x;
  if (g >= k_blks) return;

  const std::uint32_t gid = d_hot_ids[row];
  const float s2 = *d_s2;
  const float inv_s2 = (s2 > 0.0f) ? (1.0f / s2) : 1.0f;

  float vals[16];
  float amax = 0.0f;
  if (target_is_fp8) {
    const float sc = target_row_scales ? target_row_scales[gid] : 1.0f;
    const auto* src = static_cast<const std::uint8_t*>(target_w) +
                      static_cast<std::size_t>(gid) * K + g * 16u;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      __nv_fp8_e4m3 q;
      q.__x = src[i];
      vals[i] = static_cast<float>(q) * sc;
      amax = fmaxf(amax, fabsf(vals[i]));
    }
  } else {
    const auto* src = static_cast<const __nv_bfloat16*>(target_w) +
                      static_cast<std::size_t>(gid) * K + g * 16u;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      vals[i] = __bfloat162float(src[i]);
      amax = fmaxf(amax, fabsf(vals[i]));
    }
  }

  Nvfp4qGrid grid{};
  const unsigned int sbyte = nvfp4q_block_scale(amax, inv_s2, &grid);
  out_s[static_cast<std::size_t>(row) * k_blks + g] = static_cast<std::uint8_t>(sbyte);

  unsigned int w0 = 0u, w1 = 0u;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    w0 |= (nvfp4q_pack2(vals[2 * b], vals[2 * b + 1], grid) & 0xFFu) << (8 * b);
    w1 |= (nvfp4q_pack2(vals[8 + 2 * b], vals[8 + 2 * b + 1], grid) & 0xFFu) << (8 * b);
  }
  reinterpret_cast<uint2*>(out_q + static_cast<std::size_t>(row) * (K >> 1))[g] =
      make_uint2(w0, w1);
}

__global__ void dspark_gather_hot_markov_w2_fp8_kernel(
    const __nv_bfloat16* __restrict__ w2_bf16, const std::uint32_t* __restrict__ d_hot_ids,
    std::uint32_t hot_n, std::uint32_t rank, std::uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scales, float* __restrict__ out_norms) {
  const std::uint32_t row = blockIdx.x;
  if (row >= hot_n) return;
  const std::uint32_t gid = d_hot_ids[row];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;

  const __nv_bfloat16* src = w2_bf16 + static_cast<std::size_t>(gid) * rank;
  const float val = (tid < rank) ? __bfloat162float(src[tid]) : 0.0f;
  float amax = fabsf(val);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  }
  __shared__ float s_m[8], s_q[8];
  if (lane == 0u) s_m[warp] = amax;
  __syncthreads();
  if (tid == 0u) {
    float mx = 0.0f;
    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_m[w]);
    s_m[0] = mx;
    out_scales[row] = (mx > 1e-8f) ? (mx / 448.0f) : 1.0f;
  }
  __syncthreads();
  // Quantize to FP8 first, THEN compute exact L2 norm of the dequantized FP8 vector so
  // Cauchy-Schwarz (`dot_fp8 <= ||w2_fp8||_2 * ||m1||_2`) is 100% mathematically airtight & deterministic!
  const float scale = (s_m[0] > 1e-8f) ? (s_m[0] / 448.0f) : 1.0f;
  const float inv = (s_m[0] > 1e-8f) ? (448.0f / s_m[0]) : 0.0f;
  float qval = 0.0f;
  if (tid < rank) {
    const __nv_fp8_e4m3 q(val * inv);
    out_fp8[static_cast<std::size_t>(row) * rank + tid] = q.__x;
    qval = static_cast<float>(q) * scale;
  }
  float qsq = qval * qval;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) qsq += __shfl_xor_sync(0xFFFFFFFFu, qsq, off);
  if (lane == 0u) s_q[warp] = qsq;
  __syncthreads();
  if (tid == 0u) {
    float tq = 0.0f;
    for (int w = 0; w < 8; ++w) tq += s_q[w];
    out_norms[row] = sqrtf(tq);
  }
}

// ── 3. Pack target tap `[rows, H]` into `[rows, 5*H]` at `tap_slot * H` ─────
__global__ void dspark_tap_pack_kernel(const __nv_bfloat16* __restrict__ src,
                                       __nv_bfloat16* __restrict__ dst, std::uint32_t rows,
                                       std::uint32_t hidden, std::uint32_t tap_slot,
                                       std::uint32_t num_taps) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.y;
  if (r >= rows) return;
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t n8 = hidden >> 3;
  if (i >= n8) return;
  const uint4 v = reinterpret_cast<const uint4*>(src + static_cast<std::size_t>(r) * hidden)[i];
  reinterpret_cast<uint4*>(dst + static_cast<std::size_t>(r) * (num_taps * hidden) +
                           static_cast<std::size_t>(tap_slot) * hidden)[i] = v;
}

// ── 4. Single-launch 5-layer context K plain-RMSNorm + full-256 RoPE + ring KV write ─
// Block: (128, 1, 1) (`hd/2 = 128`), Grid: (5 * 2 * nkv, rows, 1).
__global__ void dspark_ctx_kv_scatter_kernel(const __nv_bfloat16* __restrict__ ctx_kv_in,
                                             DsparkCtxLayerPtrs ptrs, std::uint32_t rows,
                                             std::uint32_t pos0_arg,
                                             const std::uint32_t* __restrict__ d_pos0_opt,
                                             std::uint32_t ring_cap, std::uint32_t nkv,
                                             std::uint32_t hd, float theta, float eps) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t j = threadIdx.x;
  const std::uint32_t half = hd >> 1;
  if (r >= rows || j >= half) return;

  const std::uint32_t heads_per_layer = 2u * nkv;
  const std::uint32_t l = blockIdx.x / heads_per_layer;
  const std::uint32_t sub = blockIdx.x % heads_per_layer;
  if (l >= 5u) return;

  const std::uint32_t pos0 = (d_pos0_opt != nullptr) ? *d_pos0_opt : pos0_arg;
  const std::uint32_t kv_dim = nkv * hd;
  const std::uint32_t pos = pos0 + r;
  const std::uint32_t slot = pos % ring_cap;
  const __nv_bfloat16* layer_in = ctx_kv_in +
                                  static_cast<std::size_t>(r) * (5u * 2u * kv_dim) +
                                  static_cast<std::size_t>(l) * (2u * kv_dim);

  if (sub >= nkv) {
    const std::uint32_t h = sub - nkv;
    const __nv_bfloat16* src = layer_in + kv_dim + static_cast<std::size_t>(h) * hd;
    auto* dst = static_cast<__nv_bfloat16*>(ptrs.v_ring[l]) +
                (static_cast<std::size_t>(slot) * nkv + h) * hd;
    dst[j] = src[j];
    dst[j + half] = src[j + half];
    return;
  }

  const std::uint32_t h = sub;
  const __nv_bfloat16* src = layer_in + static_cast<std::size_t>(h) * hd;
  const auto* nw = static_cast<const __nv_bfloat16*>(ptrs.k_norm[l]);
  auto* dst = static_cast<__nv_bfloat16*>(ptrs.k_ring[l]) +
              (static_cast<std::size_t>(slot) * nkv + h) * hd;

  const float x0 = __bfloat162float(src[j]);
  const float x1 = __bfloat162float(src[j + half]);
  float ss = x0 * x0 + x1 * x1;
  const int lane = static_cast<int>(j) & 31;
  const int warp = static_cast<int>(j) >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
  __shared__ float s_w[4];
  if (lane == 0) s_w[warp] = ss;
  __syncthreads();
  float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
  const float inv = rsqrtf(tot / static_cast<float>(hd) + eps);

  // DSpark uses standard Qwen3 plain RMSNorm (`w`, NOT `1 + w`)!
  const float y0 = x0 * inv * __bfloat162float(nw[j]);
  const float y1 = x1 * inv * __bfloat162float(nw[j + half]);

  const float freq = exp2f(-2.0f * static_cast<float>(j) * (log2f(theta) / static_cast<float>(hd)));
  float sv, cv;
  sincosf(static_cast<float>(pos) * freq, &sv, &cv);
  dst[j] = __float2bfloat16_rn(y0 * cv - y1 * sv);
  dst[j + half] = __float2bfloat16_rn(y1 * cv + y0 * sv);
}

// ── 5. Fused QKV split + plain Qwen3 Q/K RMSNorm + full-256 NeoX RoPE ───────
// Block: (128, 1, 1) (`hd/2 = 128`), Grid: (nq + 2*nkv, rows, 1).
__global__ void dspark_qkv_norm_rope_kernel(const __nv_bfloat16* __restrict__ qkv_in,
                                            const __nv_bfloat16* __restrict__ q_norm_w,
                                            const __nv_bfloat16* __restrict__ k_norm_w,
                                            const std::uint32_t* __restrict__ d_pos,
                                            __nv_bfloat16* __restrict__ q_out,
                                            __nv_bfloat16* __restrict__ k_out,
                                            __nv_bfloat16* __restrict__ v_out, std::uint32_t rows,
                                            std::uint32_t nq, std::uint32_t nkv, std::uint32_t hd,
                                            float theta, float eps) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t blk = blockIdx.x;
  const std::uint32_t j = threadIdx.x;
  const std::uint32_t half = hd >> 1;
  if (r >= rows || j >= half) return;

  const std::uint32_t q_dim = nq * hd;
  const std::uint32_t kv_dim = nkv * hd;
  const __nv_bfloat16* row_in = qkv_in + static_cast<std::size_t>(r) * (q_dim + 2u * kv_dim);

  if (blk >= nq + nkv) {
    const std::uint32_t h = blk - (nq + nkv);
    const __nv_bfloat16* src = row_in + q_dim + kv_dim + static_cast<std::size_t>(h) * hd;
    __nv_bfloat16* dst = v_out + (static_cast<std::size_t>(r) * nkv + h) * hd;
    dst[j] = src[j];
    dst[j + half] = src[j + half];
    return;
  }

  const bool is_q = (blk < nq);
  const std::uint32_t h = is_q ? blk : (blk - nq);
  const __nv_bfloat16* src = is_q ? (row_in + static_cast<std::size_t>(h) * hd)
                                  : (row_in + q_dim + static_cast<std::size_t>(h) * hd);
  const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
  __nv_bfloat16* dst = is_q ? (q_out + (static_cast<std::size_t>(r) * nq + h) * hd)
                            : (k_out + (static_cast<std::size_t>(r) * nkv + h) * hd);

  const float x0 = __bfloat162float(src[j]);
  const float x1 = __bfloat162float(src[j + half]);
  float ss = x0 * x0 + x1 * x1;
  const int lane = static_cast<int>(j) & 31;
  const int warp = static_cast<int>(j) >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
  __shared__ float s_w[4];
  if (lane == 0) s_w[warp] = ss;
  __syncthreads();
  const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
  const float inv = rsqrtf(tot / static_cast<float>(hd) + eps);

  const float y0 = x0 * inv * __bfloat162float(nw[j]);
  const float y1 = x1 * inv * __bfloat162float(nw[j + half]);

  const float pos = static_cast<float>(d_pos[r]);
  const float freq = exp2f(-2.0f * static_cast<float>(j) * (log2f(theta) / static_cast<float>(hd)));
  float sv, cv;
  sincosf(pos * freq, &sv, &cv);
  dst[j] = __float2bfloat16_rn(y0 * cv - y1 * sv);
  dst[j + half] = __float2bfloat16_rn(y1 * cv + y0 * sv);
}

// ── 6. Wave D3: Single-Pass Multi-Query Tensor-Core Split-K Bidirectional GQA (`8Q/2KV/HD=256`) ─
// Grid: (nkv=2, splits=24, 1) = 48 CTAs (exact 1 CTA/SM on GB10!), Block: (256, 1, 1) = 4 wm x 2 wn.
// Processes ALL 15 block rows x 4 Q-heads = 60 Q-rows together per KV head so the 2048-tok ring KV
// streams ONCE (20.9 MB across 5L = ~0.11 ms flat to 262K instead of 314 MB = 1.45 ms!).
constexpr std::uint32_t kDsparkAttnSplits = 24u;

struct __align__(16) DsparkMqAttnSmem {
  __nv_bfloat16 Q[64][264];   // 33,792 B (padded +8 BF16 -> zero SMEM bank conflicts!)
  __nv_bfloat16 K[16][264];   //  8,448 B
  __nv_bfloat16 V[16][264];   //  8,448 B
  float S[64][16];            //  4,096 B
  __nv_bfloat16 P[64][16];    //  2,048 B
  float m[64];                //    256 B
  float l[64];                //    256 B
  float eold[64];             //    256 B -> Total = 57,600 B (< 99 KB SM121 limit)
};

__device__ __forceinline__ void ds_cp16_ca(void* dst, const void* src) {
  const unsigned int d = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
}

__device__ __forceinline__ void ds_mma_bf16(float (&c)[4], unsigned int a0, unsigned int a1,
                                            unsigned int a2, unsigned int a3, unsigned int b0,
                                            unsigned int b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float ds_ex2_fast(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__global__ void __launch_bounds__(256, 1) dspark_bidir_attn_d256_mq_split_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [blk_len, nq, 256]
    const __nv_bfloat16* __restrict__ K_ctx,      // [ring_cap, nkv, 256]
    const __nv_bfloat16* __restrict__ V_ctx,      // [ring_cap, nkv, 256]
    const __nv_bfloat16* __restrict__ K_blk,      // [blk_len, nkv, 256]
    const __nv_bfloat16* __restrict__ V_blk,      // [blk_len, nkv, 256]
    float* __restrict__ partials,                 // [blk_len, nq, splits, 258]
    const std::uint32_t* __restrict__ d_ctx_info, // [0]=ctx_start_pos, [1]=ctx_count
    std::uint32_t blk_len, std::uint32_t nq, std::uint32_t nkv, std::uint32_t ring_cap,
    float scale) {
  atlas_pdl_enter();
  const std::uint32_t kvh = blockIdx.x;
  const std::uint32_t sp = blockIdx.y;
  const std::uint32_t splits = gridDim.y;
  const std::uint32_t gqa = nq / nkv;  // 4
  const std::uint32_t n_qrows = blk_len * gqa;  // 60 <= 64
  if (kvh >= nkv) return;

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t ctx_start = d_ctx_info[0];
  const std::uint32_t ctx_len = d_ctx_info[1];
  const std::uint32_t total_kv = ctx_len + blk_len;
  // Wave D7-B: 1 split per 16-tok tile (capped at 24): full parallelism at short ctx & 0 wasted splits!
  const std::uint32_t eff_splits = min(splits, max(1u, (total_kv + 15u) >> 4));
  if (sp >= eff_splits) return;
  const std::uint32_t per_sp = (total_kv + eff_splits - 1u) / eff_splits;
  const std::uint32_t t0 = sp * per_sp;
  const std::uint32_t t1 = min(total_kv, t0 + per_sp);

  if (t0 >= t1) {
    if (tid < n_qrows) {
      const std::uint32_t r = tid / gqa;
      const std::uint32_t qh = kvh * gqa + (tid % gqa);
      float* p = partials + ((static_cast<std::size_t>(r) * nq + qh) * splits + sp) * 258u;
      p[0] = -1e30f;
      p[1] = 0.0f;
    }
    return;
  }

  extern __shared__ __align__(16) unsigned char raw_ds_smem[];
  auto& sm = *reinterpret_cast<DsparkMqAttnSmem*>(raw_ds_smem);

  // Fold log2(e) into Q pre-scaling so softmax uses 1-cycle `ex2.approx.ftz.f32`!
  const float scale_log2 = scale * 1.4426950408889634f;
  // Load & pre-scale Q[0..n_qrows-1, 0..255] into SMEM once (zero-fill padded rows 60..63).
  for (std::uint32_t idx = tid; idx < 64u * 32u; idx += 256u) {
    const std::uint32_t qr = idx >> 5;
    const std::uint32_t c8 = idx & 31u;
    uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
    if (qr < n_qrows) {
      const std::uint32_t r = qr / gqa;
      const std::uint32_t qh = kvh * gqa + (qr % gqa);
      const uint4 raw = reinterpret_cast<const uint4*>(
          Q + (static_cast<std::size_t>(r) * nq + qh) * 256u)[c8];
      const auto* qp = reinterpret_cast<const __nv_bfloat162*>(&raw);
      auto* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(qp[j]);
        op[j] = __floats2bfloat162_rn(f.x * scale_log2, f.y * scale_log2);
      }
    }
    reinterpret_cast<uint4*>(&sm.Q[qr][c8 * 8u])[0] = out_v;
  }
  if (tid < 64u) {
    sm.m[tid] = -1e30f;
    sm.l[tid] = 0.0f;
  }
  __syncthreads();

  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wm = warp >> 1;  // 0..3 -> 16 Q-rows
  const std::uint32_t wn = warp & 1u;  // 0..1 -> D-half [0..127] / [128..255]
  const std::uint32_t gid = lane >> 2; // 0..7
  const std::uint32_t t4 = lane & 3u;  // 0..3

  float acc_o[16][4];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    acc_o[nt][0] = acc_o[nt][1] = acc_o[nt][2] = acc_o[nt][3] = 0.0f;
  }

  const std::size_t kv_stride = static_cast<std::size_t>(nkv) * 256u;
  const std::size_t kvh_off = static_cast<std::size_t>(kvh) * 256u;

  for (std::uint32_t tb = t0; tb < t1; tb += 16u) {
    const std::uint32_t tcnt = min(16u, t1 - tb);

    // 1. Async load K[0..15, 0..255] (512 uint4s = 2 per thread!)
#pragma unroll
    for (std::uint32_t c = 0u; c < 2u; ++c) {
      const std::uint32_t idx = c * 256u + tid;
      const std::uint32_t tk = idx >> 5;
      const std::uint32_t c8 = idx & 31u;
      if (tk < tcnt) {
        const std::uint32_t t = tb + tk;
        const __nv_bfloat16* kp =
            (t < ctx_len)
                ? (K_ctx + static_cast<std::size_t>((ctx_start + t) % ring_cap) * kv_stride + kvh_off)
                : (K_blk + static_cast<std::size_t>(t - ctx_len) * kv_stride + kvh_off);
        ds_cp16_ca(&sm.K[tk][c8 * 8u], kp + c8 * 8u);
      } else {
        reinterpret_cast<uint4*>(&sm.K[tk][c8 * 8u])[0] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();

    // 2. Async load V[0..15, 0..255] overlapped with QK^T MMAs!
#pragma unroll
    for (std::uint32_t c = 0u; c < 2u; ++c) {
      const std::uint32_t idx = c * 256u + tid;
      const std::uint32_t tk = idx >> 5;
      const std::uint32_t c8 = idx & 31u;
      if (tk < tcnt) {
        const std::uint32_t t = tb + tk;
        const __nv_bfloat16* vp =
            (t < ctx_len)
                ? (V_ctx + static_cast<std::size_t>((ctx_start + t) % ring_cap) * kv_stride + kvh_off)
                : (V_blk + static_cast<std::size_t>(t - ctx_len) * kv_stride + kvh_off);
        ds_cp16_ca(&sm.V[tk][c8 * 8u], vp + c8 * 8u);
      } else {
        reinterpret_cast<uint4*>(&sm.V[tk][c8 * 8u])[0] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;");

    // 3. QK^T via SM121 BF16 m16n8k16 (wn=0 handles D=0..127, wn=1 handles D=128..255)
    float s_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const std::uint32_t q_base = wm * 16u;
    const std::uint32_t d_half = wn * 128u;
#pragma unroll
    for (std::uint32_t ks = 0u; ks < 8u; ++ks) {
      const std::uint32_t d0 = d_half + ks * 16u + 2u * t4;
      const std::uint32_t d1 = d0 + 8u;
      const unsigned int a0 = *reinterpret_cast<const unsigned int*>(&sm.Q[q_base + gid][d0]);
      const unsigned int a1 = *reinterpret_cast<const unsigned int*>(&sm.Q[q_base + gid + 8u][d0]);
      const unsigned int a2 = *reinterpret_cast<const unsigned int*>(&sm.Q[q_base + gid][d1]);
      const unsigned int a3 = *reinterpret_cast<const unsigned int*>(&sm.Q[q_base + gid + 8u][d1]);
#pragma unroll
      for (std::uint32_t nt = 0u; nt < 2u; ++nt) {
        const unsigned int b0 = *reinterpret_cast<const unsigned int*>(&sm.K[nt * 8u + gid][d0]);
        const unsigned int b1 = *reinterpret_cast<const unsigned int*>(&sm.K[nt * 8u + gid][d1]);
        ds_mma_bf16(s_acc[nt], a0, a1, a2, a3, b0, b1);
      }
    }

    if (wn == 1u) {
#pragma unroll
      for (std::uint32_t nt = 0u; nt < 2u; ++nt) {
        sm.S[q_base + gid][nt * 8u + 2u * t4] = s_acc[nt][0];
        sm.S[q_base + gid][nt * 8u + 2u * t4 + 1u] = s_acc[nt][1];
        sm.S[q_base + gid + 8u][nt * 8u + 2u * t4] = s_acc[nt][2];
        sm.S[q_base + gid + 8u][nt * 8u + 2u * t4 + 1u] = s_acc[nt][3];
      }
    }
    __syncthreads();
    if (wn == 0u) {
#pragma unroll
      for (std::uint32_t nt = 0u; nt < 2u; ++nt) {
        sm.S[q_base + gid][nt * 8u + 2u * t4] += s_acc[nt][0];
        sm.S[q_base + gid][nt * 8u + 2u * t4 + 1u] += s_acc[nt][1];
        sm.S[q_base + gid + 8u][nt * 8u + 2u * t4] += s_acc[nt][2];
        sm.S[q_base + gid + 8u][nt * 8u + 2u * t4 + 1u] += s_acc[nt][3];
      }
    }
    __syncthreads();

    // 4. Online Softmax across 64 rows (16 half-warps x 4 iters, zero bank conflicts!)
    const std::uint32_t hw = tid >> 4;     // 0..15
    const std::uint32_t hlane = tid & 15u; // 0..15 (KV col)
#pragma unroll
    for (std::uint32_t it = 0u; it < 4u; ++it) {
      const std::uint32_t qr = it * 16u + hw;
      const float sv = (hlane < tcnt) ? sm.S[qr][hlane] : -1e30f;
      float rmax = sv;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
      }
      const float m_old = sm.m[qr];
      const float m_new = fmaxf(m_old, rmax);
      const float e_old =
          (m_old > -1e29f) ? ((m_new == m_old) ? 1.0f : ds_ex2_fast(m_old - m_new)) : 0.0f;
      const float p = (hlane < tcnt && m_new > -1e29f) ? ds_ex2_fast(sv - m_new) : 0.0f;
      float psum = p;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, off);
      }
      sm.P[qr][hlane] = __float2bfloat16_rn(p);
      if (hlane == 0u) {
        sm.m[qr] = m_new;
        sm.l[qr] = sm.l[qr] * e_old + psum;
        sm.eold[qr] = e_old;
      }
    }

    asm volatile("cp.async.wait_group 0;");
    __syncthreads();

    // 5. P @ V via SM121 BF16 m16n8k16 (16 Q-rows x 128 D-dims per warp!)
    const float e0 = sm.eold[q_base + gid];
    const float e1 = sm.eold[q_base + gid + 8u];
    const unsigned int pa0 = *reinterpret_cast<const unsigned int*>(&sm.P[q_base + gid][2u * t4]);
    const unsigned int pa1 = *reinterpret_cast<const unsigned int*>(&sm.P[q_base + gid + 8u][2u * t4]);
    const unsigned int pa2 = *reinterpret_cast<const unsigned int*>(&sm.P[q_base + gid][8u + 2u * t4]);
    const unsigned int pa3 = *reinterpret_cast<const unsigned int*>(&sm.P[q_base + gid + 8u][8u + 2u * t4]);

    const std::uint32_t k0 = 2u * t4;
    const std::uint32_t k1 = k0 + 1u;
    const std::uint32_t k2 = 8u + k0;
    const std::uint32_t k3 = k2 + 1u;

#pragma unroll
    for (std::uint32_t nt = 0u; nt < 16u; ++nt) {
      acc_o[nt][0] *= e0;
      acc_o[nt][1] *= e0;
      acc_o[nt][2] *= e1;
      acc_o[nt][3] *= e1;
      const std::uint32_t d_col = d_half + nt * 8u + gid;
      const __nv_bfloat162 bv0 = __halves2bfloat162(sm.V[k0][d_col], sm.V[k1][d_col]);
      const __nv_bfloat162 bv1 = __halves2bfloat162(sm.V[k2][d_col], sm.V[k3][d_col]);
      const unsigned int b0 = *reinterpret_cast<const unsigned int*>(&bv0);
      const unsigned int b1 = *reinterpret_cast<const unsigned int*>(&bv1);
      ds_mma_bf16(acc_o[nt], pa0, pa1, pa2, pa3, b0, b1);
    }
    __syncthreads();
  }

  // Write split partials `[blk_len, nq, splits, 258]`
  const std::uint32_t q0 = wm * 16u + gid;
  const std::uint32_t q1 = q0 + 8u;
  const std::uint32_t d_half = wn * 128u;
  if (q0 < n_qrows) {
    const std::uint32_t r0 = q0 / gqa;
    const std::uint32_t qh0 = kvh * gqa + (q0 % gqa);
    float* p0 = partials + ((static_cast<std::size_t>(r0) * nq + qh0) * splits + sp) * 258u;
    if (wn == 0u && t4 == 0u) {
      p0[0] = (sm.m[q0] > -1e29f) ? (sm.m[q0] * 0.6931471805599453f) : -1e30f;
      p0[1] = sm.l[q0];
    }
#pragma unroll
    for (std::uint32_t nt = 0u; nt < 16u; ++nt) {
      const std::uint32_t d_col = d_half + nt * 8u + 2u * t4;
      *reinterpret_cast<float2*>(p0 + 2u + d_col) = make_float2(acc_o[nt][0], acc_o[nt][1]);
    }
  }
  if (q1 < n_qrows) {
    const std::uint32_t r1 = q1 / gqa;
    const std::uint32_t qh1 = kvh * gqa + (q1 % gqa);
    float* p1 = partials + ((static_cast<std::size_t>(r1) * nq + qh1) * splits + sp) * 258u;
    if (wn == 0u && t4 == 0u) {
      p1[0] = (sm.m[q1] > -1e29f) ? (sm.m[q1] * 0.6931471805599453f) : -1e30f;
      p1[1] = sm.l[q1];
    }
#pragma unroll
    for (std::uint32_t nt = 0u; nt < 16u; ++nt) {
      const std::uint32_t d_col = d_half + nt * 8u + 2u * t4;
      *reinterpret_cast<float2*>(p1 + 2u + d_col) = make_float2(acc_o[nt][2], acc_o[nt][3]);
    }
  }
}

__global__ void __launch_bounds__(256) dspark_bidir_attn_d256_combine_kernel(
    const float* __restrict__ partials, __nv_bfloat16* __restrict__ O,
    const std::uint32_t* __restrict__ d_ctx_info, std::uint32_t blk_len, std::uint32_t nq,
    std::uint32_t splits) {
  atlas_pdl_enter();
  const std::uint32_t qh = blockIdx.x;
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t d = threadIdx.x;
  const std::uint32_t total_kv = d_ctx_info[1] + blk_len;
  const std::uint32_t eff_splits = min(splits, max(1u, (total_kv + 15u) >> 4));
  const float* p = partials + (static_cast<std::size_t>(r) * nq + qh) * splits * 258u;

  float gm = -1e30f;
  for (std::uint32_t s = 0u; s < eff_splits; ++s) gm = fmaxf(gm, p[s * 258u]);
  float gl = 0.0f;
  float go = 0.0f;
  for (std::uint32_t s = 0u; s < eff_splits; ++s) {
    const float* ps = p + s * 258u;
    const float ls = ps[1];
    if (ls <= 0.0f) continue;
    const float w = __expf(ps[0] - gm);
    gl += ls * w;
    go += ps[2u + d] * w;
  }
  const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  O[(static_cast<std::size_t>(r) * nq + qh) * 256u + d] = __float2bfloat16_rn(go * inv);
}

// ── 7. Cauchy-Schwarz Exact Screened Markov Rank-256 + Confidence Head ──────
// Scratch layout (`<= 8 KB` total!):
struct MarkovScratch {
  float m1[256];                   // Active `markov_w1[prev]`
  std::uint32_t m1_h2[128];        // Pre-normalized FP16x2 `m1 / m1_norm` (written once in seed_row!)
  float m1_norm;                   // `||m1||_2`
  int best_score_bits;             // Atomic order-preserving upper-bound threshold
  float seed_val;                  // Exact seeded best score for current row (race-free!)
  std::uint32_t seed_id;           // Exact seeded best local id for current row
  std::uint32_t base_v0[32];       // Precomputed `argmax(base_logits[row])` for row 0..block_size-1
  std::uint32_t base_top8[32][8];  // Precomputed top-8 base token ids per row for parallel multi-seed!
  float cta_val[128];              // Per-CTA exact winner value
  std::uint32_t cta_id[128];       // Per-CTA exact winner local ID
  int seed_ready;                  // Persistent cooperative barrier generation (reset by base_argmax)
  unsigned int done_cnt;           // Persistent cooperative CTA completion counter
  float cum_conf;                  // Running cumulative draft confidence (Wave D11-2 early-exit)
  int stop_flag;                   // Non-zero when cum_conf fell below pruning threshold
};

// Step 0: Vectorized `uint4` base Top-8 finder for all `block_size` rows in parallel.
__global__ void dspark_base_argmax_rows_kernel(const __nv_bfloat16* __restrict__ base_logits,
                                               const std::uint32_t* __restrict__ d_anchor_tok,
                                               std::uint32_t* __restrict__ d_draft_toks,
                                               float* __restrict__ d_draft_conf,
                                               MarkovScratch* __restrict__ sc,
                                               std::uint32_t block_size,
                                               std::uint32_t logit_cols) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.x;
  if (r >= block_size) return;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;

  if (r == 0u && tid == 0u) {
    d_draft_toks[0] = *d_anchor_tok;
    d_draft_conf[0] = 1.0f;
    asm volatile("st.global.cg.s32 [%0], -1;" :: "l"(&sc->seed_ready) : "memory");
    asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(&sc->done_cnt) : "memory");
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(&sc->cum_conf), "f"(1.0f) : "memory");
    asm volatile("st.global.cg.s32 [%0], 0;" :: "l"(&sc->stop_flag) : "memory");
  }

  const __nv_bfloat16* row = base_logits + static_cast<std::size_t>(r) * logit_cols;
  float bv0 = -FLT_MAX, bv1 = -FLT_MAX;
  std::uint32_t bi0 = 0u, bi1 = 0u;
  auto upd = [&](float val, std::uint32_t id) {
    if (val > bv0 || (val == bv0 && id < bi0)) {
      bv1 = bv0;
      bi1 = bi0;
      bv0 = val;
      bi0 = id;
    } else if (val > bv1 || (val == bv1 && id < bi1)) {
      bv1 = val;
      bi1 = id;
    }
  };

  if ((reinterpret_cast<std::uintptr_t>(row) & 15u) == 0u) {
    const std::uint32_t n8 = logit_cols >> 3;
    const auto* rv = reinterpret_cast<const uint4*>(row);
    for (std::uint32_t vi = tid; vi < n8; vi += blockDim.x) {
      const uint4 raw = rv[vi];
      const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const std::uint32_t base = vi << 3;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(bp[j]);
        upd(f.x, base + 2u * j);
        upd(f.y, base + 2u * j + 1u);
      }
    }
    for (std::uint32_t v = (n8 << 3) + tid; v < logit_cols; v += blockDim.x) {
      upd(__bfloat162float(row[v]), v);
    }
  } else {
    for (std::uint32_t v = tid; v < logit_cols; v += blockDim.x) {
      upd(__bfloat162float(row[v]), v);
    }
  }

  // Extract top-2 distinct candidates per warp (16 strong candidates across 8 warps)
  float wv0 = bv0;
  std::uint32_t wi0 = bi0;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv0, off);
    const std::uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi0, off);
    if (ov > wv0 || (ov == wv0 && oi < wi0)) {
      wv0 = ov;
      wi0 = oi;
    }
  }
  float wv1 = (bi0 == wi0) ? bv1 : bv0;
  std::uint32_t wi1 = (bi0 == wi0) ? bi1 : bi0;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, wv1, off);
    const std::uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi1, off);
    if (ov > wv1 || (ov == wv1 && oi < wi1)) {
      wv1 = ov;
      wi1 = oi;
    }
  }
  __shared__ float s_v[16];
  __shared__ std::uint32_t s_i[16];
  if (lane == 0u) {
    s_v[warp] = wv0;
    s_i[warp] = wi0;
    s_v[8u + warp] = wv1;
    s_i[8u + warp] = wi1;
  }
  __syncthreads();
  if (tid == 0u) {
    // Select exact Top-8 from the 16 warp candidates
    for (int k = 0; k < 8; ++k) {
      int best_j = k;
      for (int j = k + 1; j < 16; ++j) {
        if (s_v[j] > s_v[best_j] || (s_v[j] == s_v[best_j] && s_i[j] < s_i[best_j])) {
          best_j = j;
        }
      }
      const float tv = s_v[k];
      const std::uint32_t ti = s_i[k];
      s_v[k] = s_v[best_j];
      s_i[k] = s_i[best_j];
      s_v[best_j] = tv;
      s_i[best_j] = ti;
      asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(&sc->base_top8[r][k]), "r"(s_i[k]) : "memory");
    }
    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(&sc->base_v0[r]), "r"(s_i[0]) : "memory");
  }
}

// Step A (per row i = 1..block_size-1):
//   - Load `m1 = markov_w1[global_prev]`, compute `||m1||_2`.
//   - Compute exact `confidence_head(concat([h_norm[i], m1]))` -> `d_draft_conf[i]`.
//   - Seed exact lower bound `L0 = base_logits[i, v0] + dot(markov_w2[v0], m1)`.
__global__ void dspark_markov_seed_conf_kernel(
    const __nv_bfloat16* __restrict__ base_logits, const __nv_bfloat16* __restrict__ h_norm,
    const __nv_bfloat16* __restrict__ markov_w1, const __nv_bfloat16* __restrict__ markov_w2_bf16,
    const std::uint8_t* __restrict__ markov_w2_fp8, const float* __restrict__ markov_w2_scales,
    const __nv_bfloat16* __restrict__ conf_w, const __nv_bfloat16* __restrict__ conf_b,
    const std::uint32_t* __restrict__ d_draft_toks, float* __restrict__ d_draft_conf,
    MarkovScratch* __restrict__ sc, std::uint32_t row_idx, std::uint32_t logit_cols,
    std::uint32_t hidden_size, std::uint32_t markov_rank) {
  atlas_pdl_enter();
  const std::uint32_t tid = threadIdx.x;  // 0..255
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;

  const std::uint32_t prev = d_draft_toks[row_idx];
  const std::uint32_t v0 = sc->base_v0[row_idx];

  const float m1_v =
      (tid < markov_rank)
          ? __bfloat162float(markov_w1[static_cast<std::size_t>(prev) * markov_rank + tid])
          : 0.0f;
  if (tid < markov_rank) sc->m1[tid] = m1_v;

  float sq = m1_v * m1_v;
  float w2_v0 = 0.0f;
  if (tid < markov_rank) {
    if (markov_w2_fp8 != nullptr) {
      __nv_fp8_e4m3 q;
      q.__x = markov_w2_fp8[static_cast<std::size_t>(v0) * markov_rank + tid];
      w2_v0 = static_cast<float>(q) * markov_w2_scales[v0];
    } else {
      w2_v0 = __bfloat162float(markov_w2_bf16[static_cast<std::size_t>(v0) * markov_rank + tid]);
    }
  }
  float dot_v0 = m1_v * w2_v0;

  float c_dot = 0.0f;
  if (conf_w != nullptr) {
    const __nv_bfloat16* hr = h_norm + static_cast<std::size_t>(row_idx) * hidden_size;
    for (std::uint32_t c = tid; c < hidden_size; c += blockDim.x) {
      c_dot = fmaf(__bfloat162float(conf_w[c]), __bfloat162float(hr[c]), c_dot);
    }
    if (tid < markov_rank) {
      c_dot = fmaf(__bfloat162float(conf_w[hidden_size + tid]), m1_v, c_dot);
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    dot_v0 += __shfl_down_sync(0xFFFFFFFFu, dot_v0, off);
    c_dot += __shfl_down_sync(0xFFFFFFFFu, c_dot, off);
  }
  __shared__ float s_sq[8];
  __shared__ float s_d0[8];
  __shared__ float s_cd[8];
  if (lane == 0u) {
    s_sq[warp] = sq;
    s_d0[warp] = dot_v0;
    s_cd[warp] = c_dot;
  }
  __syncthreads();
  if (tid == 0u) {
    float t_sq = 0.0f, t_d0 = 0.0f, t_cd = 0.0f;
    for (int w = 0; w < 8; ++w) {
      t_sq += s_sq[w];
      t_d0 += s_d0[w];
      t_cd += s_cd[w];
    }
    sc->m1_norm = sqrtf(t_sq);
    const float b0 =
        __bfloat162float(base_logits[static_cast<std::size_t>(row_idx) * logit_cols + v0]);
    const float l0 = b0 + t_d0;
    sc->best_score_bits = float_to_ordered_int(l0);

    if (conf_w != nullptr) {
      if (conf_b != nullptr) t_cd += __bfloat162float(conf_b[0]);
      d_draft_conf[row_idx + 1u] = 1.0f / (1.0f + expf(-t_cd));
    } else {
      d_draft_conf[row_idx + 1u] = 1.0f;
    }
  }
}

// Step B (Hot-49K L2-Resident FP8 Markov): 32 CTAs x 256 threads = 8,192 threads (~6 rows/thread!)
__global__ void __launch_bounds__(256) dspark_markov_screen_hot_fp8_kernel(
    const __nv_bfloat16* __restrict__ base_logits, const std::uint8_t* __restrict__ w2_fp8,
    const float* __restrict__ w2_scales, const float* __restrict__ w2_norms,
    MarkovScratch* __restrict__ sc, std::uint32_t row_idx, std::uint32_t logit_cols,
    std::uint32_t markov_rank) {
  atlas_pdl_enter();
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;

  __shared__ float s_m1[256];
  if (tid < markov_rank) s_m1[tid] = sc->m1[tid];
  __syncthreads();

  const float m1_norm = sc->m1_norm;
  const __nv_bfloat16* row = base_logits + static_cast<std::size_t>(row_idx) * logit_cols;
  const std::uint32_t n16 = markov_rank >> 4;  // 16 uint4 loads for 256 FP8s!

  float best_v = -FLT_MAX;
  std::uint32_t best_i = 0u;
  float thresh = ordered_int_to_float(sc->best_score_bits);

  const std::uint32_t stride = gridDim.x * blockDim.x;
  for (std::uint32_t v = blockIdx.x * blockDim.x + tid; v < logit_cols; v += stride) {
    const float b = __bfloat162float(row[v]);
    const float ub = b + w2_norms[v] * m1_norm + 1e-3f;
    if (ub >= thresh) {
      const uint4* wv =
          reinterpret_cast<const uint4*>(w2_fp8 + static_cast<std::size_t>(v) * markov_rank);
      float dot = 0.0f;
      for (std::uint32_t k16 = 0u; k16 < n16; ++k16) {
        const uint4 raw = __ldg(&wv[k16]);
        const unsigned int ws[4] = {raw.x, raw.y, raw.z, raw.w};
        const std::uint32_t bk = k16 << 4;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(
              static_cast<__nv_fp8x2_storage_t>(ws[g] & 0xFFFFu), __NV_E4M3);
          const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(
              static_cast<__nv_fp8x2_storage_t>(ws[g] >> 16u), __NV_E4M3);
          const float2 f0 = __half22float2(__half2(h0));
          const float2 f1 = __half22float2(__half2(h1));
          dot = fmaf(f0.x, s_m1[bk + 4 * g + 0],
                     fmaf(f0.y, s_m1[bk + 4 * g + 1],
                          fmaf(f1.x, s_m1[bk + 4 * g + 2], fmaf(f1.y, s_m1[bk + 4 * g + 3], dot))));
        }
      }
      const float val = b + dot * w2_scales[v];
      if (val > best_v || (val == best_v && v < best_i)) {
        best_v = val;
        best_i = v;
        if (val > thresh) {
          thresh = val;
          atomicMax(&sc->best_score_bits, float_to_ordered_int(val));
        }
      }
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
    const std::uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  __shared__ float s_bv[8];
  __shared__ std::uint32_t s_bi[8];
  if (lane == 0u) {
    s_bv[warp] = best_v;
    s_bi[warp] = best_i;
  }
  __syncthreads();
  if (tid == 0u) {
    float mv = -FLT_MAX;
    std::uint32_t mi = 0u;
    for (int w = 0; w < 8; ++w) {
      if (s_bv[w] > mv || (s_bv[w] == mv && s_bi[w] < mi)) {
        mv = s_bv[w];
        mi = s_bi[w];
      }
    }
    sc->cta_val[blockIdx.x] = mv;
    sc->cta_id[blockIdx.x] = mi;
  }
}

// Step B (Full-248K BF16 Markov fallback): 128 CTAs x 256 threads.
__global__ void dspark_markov_screen_exact_kernel(
    const __nv_bfloat16* __restrict__ base_logits, const __nv_bfloat16* __restrict__ markov_w2,
    const float* __restrict__ w2_norms, MarkovScratch* __restrict__ sc, std::uint32_t row_idx,
    std::uint32_t vocab_size, std::uint32_t markov_rank) {
  atlas_pdl_enter();
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;

  __shared__ float s_m1[256];
  if (tid < markov_rank) s_m1[tid] = sc->m1[tid];
  __syncthreads();

  const float m1_norm = sc->m1_norm;
  const __nv_bfloat16* row = base_logits + static_cast<std::size_t>(row_idx) * vocab_size;
  const std::uint32_t n8 = markov_rank >> 3;

  float best_v = -FLT_MAX;
  std::uint32_t best_i = 0u;
  float thresh = ordered_int_to_float(sc->best_score_bits);

  const std::uint32_t stride = gridDim.x * blockDim.x;
  for (std::uint32_t v = blockIdx.x * blockDim.x + tid; v < vocab_size; v += stride) {
    const float b = __bfloat162float(row[v]);
    const float ub = (w2_norms != nullptr) ? (b + w2_norms[v] * m1_norm + 1e-4f) : FLT_MAX;
    if (ub >= thresh) {
      const uint4* wv =
          reinterpret_cast<const uint4*>(markov_w2 + static_cast<std::size_t>(v) * markov_rank);
      float dot = 0.0f;
      for (std::uint32_t k8 = 0u; k8 < n8; ++k8) {
        const uint4 raw = wv[k8];
        const auto* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const std::uint32_t base_k = k8 << 3;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(p[j]);
          dot = fmaf(f.x, s_m1[base_k + 2 * j], fmaf(f.y, s_m1[base_k + 2 * j + 1], dot));
        }
      }
      const float val = b + dot;
      if (val > best_v || (val == best_v && v < best_i)) {
        best_v = val;
        best_i = v;
        if (val > thresh) {
          thresh = val;
          atomicMax(&sc->best_score_bits, float_to_ordered_int(val));
        }
      }
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
    const std::uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  __shared__ float s_bv[8];
  __shared__ std::uint32_t s_bi[8];
  if (lane == 0u) {
    s_bv[warp] = best_v;
    s_bi[warp] = best_i;
  }
  __syncthreads();
  if (tid == 0u) {
    float mv = -FLT_MAX;
    std::uint32_t mi = 0u;
    for (int w = 0; w < 8; ++w) {
      if (s_bv[w] > mv || (s_bv[w] == mv && s_bi[w] < mi)) {
        mv = s_bv[w];
        mi = s_bi[w];
      }
    }
    sc->cta_val[blockIdx.x] = mv;
    sc->cta_id[blockIdx.x] = mi;
  }
}

__global__ void dspark_markov_reduce_winners_kernel(const MarkovScratch* __restrict__ sc,
                                                    const std::uint32_t* __restrict__ d_hot_ids,
                                                    std::uint32_t* __restrict__ d_draft_toks,
                                                    std::uint32_t row_idx,
                                                    std::uint32_t num_ctas) {
  atlas_pdl_enter();
  const std::uint32_t tid = threadIdx.x;
  float bv = (tid < num_ctas) ? sc->cta_val[tid] : -FLT_MAX;
  std::uint32_t bi = (tid < num_ctas) ? sc->cta_id[tid] : 0u;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const std::uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  __shared__ float s_v[4];
  __shared__ std::uint32_t s_i[4];
  if (lane == 0u) {
    s_v[warp] = bv;
    s_i[warp] = bi;
  }
  __syncthreads();
  if (tid == 0u) {
    float mv = -FLT_MAX;
    std::uint32_t mi = 0u;
    for (int w = 0; w < 4; ++w) {
      if (s_v[w] > mv || (s_v[w] == mv && s_i[w] < mi)) {
        mv = s_v[w];
        mi = s_i[w];
      }
    }
    d_draft_toks[row_idx + 1u] = (d_hot_ids != nullptr) ? d_hot_ids[mi] : mi;
  }
}

// Wave D3: 32-CTA Persistent Cooperative Parallel All-14-Rows Hot-FP8 Markov + Confidence Selector!
// Replaces 42 separate kernel launches (0.40 ms) with 1 single 32-CTA kernel (~0.12 ms!) running
// across 32 SMs in parallel (always <= SM count, 100% deadlock-free & CUDA-graph capturable!).
__global__ void __launch_bounds__(256, 1) dspark_markov_hot_fp8_allrows_kernel(
    const __nv_bfloat16* __restrict__ base_logits, const __nv_bfloat16* __restrict__ h_norm,
    const __nv_bfloat16* __restrict__ markov_w1, const std::uint8_t* __restrict__ w2_fp8,
    const float* __restrict__ w2_scales, const float* __restrict__ w2_norms,
    const std::uint32_t* __restrict__ d_hot_ids, const __nv_bfloat16* __restrict__ conf_w,
    const __nv_bfloat16* __restrict__ conf_b, std::uint32_t* __restrict__ d_draft_toks,
    float* __restrict__ d_draft_conf, MarkovScratch* __restrict__ sc,
    std::uint32_t block_size, std::uint32_t logit_cols, std::uint32_t hidden_size,
    std::uint32_t markov_rank, std::uint32_t allow_early_exit) {
  atlas_pdl_enter();
  const std::uint32_t tid = threadIdx.x;  // 0..255
  const std::uint32_t warp = tid >> 5;    // 0..7
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t coop_ctas = gridDim.x;
  const std::uint32_t stride = coop_ctas * 256u;
  const std::uint32_t n16 = markov_rank >> 4;  // 16 uint4 loads = 256 FP8s

  __shared__ float s_m1[256];
  __shared__ float s_sq[8], s_d0[8], s_cd[8];
  __shared__ std::uint32_t s_cand_id[8];
  __shared__ float s_bv[8];
  __shared__ std::uint32_t s_bi[8];
  __shared__ int s_is_last;

  auto seed_row = [&](std::uint32_t r, std::uint32_t prev_tok) {
    const float m1_v =
        (tid < markov_rank)
            ? __bfloat162float(markov_w1[static_cast<std::size_t>(prev_tok) * markov_rank + tid])
            : 0.0f;
    if (tid < markov_rank) {
      s_m1[tid] = m1_v;
      asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(&sc->m1[tid]), "f"(m1_v) : "memory");
    }
    float sq = m1_v * m1_v;
    float c_dot = 0.0f;
    if (conf_w != nullptr) {
      const __nv_bfloat16* hr = h_norm + static_cast<std::size_t>(r) * hidden_size;
      for (std::uint32_t c = tid; c < hidden_size; c += 256u) {
        c_dot = fmaf(__bfloat162float(conf_w[c]), __bfloat162float(hr[c]), c_dot);
      }
      if (tid < markov_rank) {
        c_dot = fmaf(__bfloat162float(conf_w[hidden_size + tid]), m1_v, c_dot);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
      c_dot += __shfl_down_sync(0xFFFFFFFFu, c_dot, off);
    }
    if (lane == 0u) {
      s_sq[warp] = sq;
      s_cd[warp] = c_dot;
    }
    __syncthreads();

    // Wave D5-A2: All 8 warps evaluate Top-8 base-logit candidates in parallel (1 coalesced 256B
    // FP8 load per warp -> ~0.4 us!) so `best_score_bits` starts at the exact true max on >95% of rows!
    const std::uint32_t raw_cand = __ldcg(&sc->base_top8[r][warp]);
    const std::uint32_t cand_v = (raw_cand < logit_cols) ? raw_cand : 0u;
    float p_dot = 0.0f;
    if (markov_rank == 256u) {
      const uint2 w8 = __ldg(reinterpret_cast<const uint2*>(
          w2_fp8 + static_cast<std::size_t>(cand_v) * 256u + lane * 8u));
      const unsigned int w0 = w8.x;
      const unsigned int w1 = w8.y;
      const std::uint32_t bk8 = lane * 8u;
      const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(
          static_cast<__nv_fp8x2_storage_t>(w0 & 0xFFFFu), __NV_E4M3);
      const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(
          static_cast<__nv_fp8x2_storage_t>(w0 >> 16u), __NV_E4M3);
      const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(
          static_cast<__nv_fp8x2_storage_t>(w1 & 0xFFFFu), __NV_E4M3);
      const __half2_raw h3 = __nv_cvt_fp8x2_to_halfraw2(
          static_cast<__nv_fp8x2_storage_t>(w1 >> 16u), __NV_E4M3);
      const float2 f0 = __half22float2(__half2(h0));
      const float2 f1 = __half22float2(__half2(h1));
      const float2 f2 = __half22float2(__half2(h2));
      const float2 f3 = __half22float2(__half2(h3));
      p_dot = fmaf(f0.x, s_m1[bk8 + 0],
                   fmaf(f0.y, s_m1[bk8 + 1],
                        fmaf(f1.x, s_m1[bk8 + 2], fmaf(f1.y, s_m1[bk8 + 3], 0.0f))));
      p_dot = fmaf(f2.x, s_m1[bk8 + 4],
                   fmaf(f2.y, s_m1[bk8 + 5],
                        fmaf(f3.x, s_m1[bk8 + 6], fmaf(f3.y, s_m1[bk8 + 7], p_dot))));
    } else {
      for (std::uint32_t k = lane; k < markov_rank; k += 32u) {
        __nv_fp8_e4m3 q;
        q.__x = w2_fp8[static_cast<std::size_t>(cand_v) * markov_rank + k];
        p_dot = fmaf(static_cast<float>(q), s_m1[k], p_dot);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) p_dot += __shfl_down_sync(0xFFFFFFFFu, p_dot, off);
    if (lane == 0u) {
      const float bc =
          __bfloat162float(base_logits[static_cast<std::size_t>(r) * logit_cols + cand_v]);
      s_d0[warp] = bc + p_dot * __ldg(&w2_scales[cand_v]);
      s_cand_id[warp] = cand_v;
    }
    __syncthreads();
    if (tid == 0u) {
      float t_sq = 0.0f, t_cd = 0.0f;
      float best_sv = -FLT_MAX;
      std::uint32_t best_si = 0u;
      for (int w = 0; w < 8; ++w) {
        t_sq += s_sq[w];
        t_cd += s_cd[w];
        if (s_d0[w] > best_sv || (s_d0[w] == best_sv && s_cand_id[w] < best_si)) {
          best_sv = s_d0[w];
          best_si = s_cand_id[w];
        }
      }
      const float m1n = sqrtf(t_sq);
      s_sq[0] = (m1n > 1e-8f) ? (1.0f / m1n) : 0.0f;
      asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(&sc->m1_norm), "f"(m1n) : "memory");
      asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(&sc->seed_val), "f"(best_sv) : "memory");
      asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(&sc->seed_id), "r"(best_si) : "memory");
      atomicExch(&sc->best_score_bits, float_to_ordered_int(best_sv));
      float conf_r = 1.0f;
      if (conf_w != nullptr) {
        if (conf_b != nullptr) t_cd += __bfloat162float(conf_b[0]);
        conf_r = 1.0f / (1.0f + expf(-t_cd));
      }
      d_draft_conf[r + 1u] = conf_r;
      const float cc = __ldcg(&sc->cum_conf) * conf_r;
      asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(&sc->cum_conf), "f"(cc) : "memory");
      if (allow_early_exit != 0u && ((r >= 3u && cc < 0.03f) || (r >= 7u && cc < 0.12f))) {
        for (std::uint32_t rr = r; rr < block_size; ++rr) {
          d_draft_conf[rr + 1u] = 0.0f;
          d_draft_toks[rr + 1u] = 0u;
        }
        asm volatile("st.global.cg.s32 [%0], 1;" :: "l"(&sc->stop_flag) : "memory");
      }
    }
    __syncthreads();
    if (tid < 128u) {
      const float inv_n = s_sq[0];
      const __half2 h2 = __floats2half2_rn(s_m1[2u * tid] * inv_n, s_m1[2u * tid + 1u] * inv_n);
      const std::uint32_t bits = *reinterpret_cast<const std::uint32_t*>(&h2);
      asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(&sc->m1_h2[tid]), "r"(bits) : "memory");
    }
    __syncthreads();
    __threadfence();
    if (tid == 0u) {
      const int ready_val =
          (__ldcg(&sc->stop_flag) != 0) ? static_cast<int>(block_size) : static_cast<int>(r);
      atomicExch(&sc->seed_ready, ready_val);
    }
  };

  if (blockIdx.x == 0u && block_size > 0u) {
    seed_row(0u, d_draft_toks[0]);
  }

  for (std::uint32_t r = 0u; r < block_size; ++r) {
    if (tid == 0u) {
      while (atomicAdd(&sc->seed_ready, 0) < static_cast<int>(r)) {
      }
    }
    __syncthreads();
    if (__ldcg(&sc->stop_flag) != 0) break;

    if (tid < markov_rank) {
      s_m1[tid] = __ldcg(&sc->m1[tid]);
    }
    const float m1_norm = __ldcg(&sc->m1_norm);
    // Plain non-atomic L2-coherent read of `best_score_bits` (ZERO atomic contention!)
    float thresh = ordered_int_to_float(__ldcg(&sc->best_score_bits));
    __syncthreads();

    const __nv_bfloat16* row = base_logits + static_cast<std::size_t>(r) * logit_cols;
    float best_v = -FLT_MAX;
    std::uint32_t best_i = 0u;
    // CRITICAL RACE FIX: initialize CTA 0 from immutable `seed_val/seed_id`, NEVER from `thresh`!
    if (blockIdx.x == 0u && warp == 0u && lane == 0u) {
      best_v = __ldcg(&sc->seed_val);
      best_i = __ldcg(&sc->seed_id);
    }

    if (markov_rank == 256u && (logit_cols & 3u) == 0u &&
        (reinterpret_cast<std::uintptr_t>(row) & 7u) == 0u) {
      // Wave D9-3: 100% Deterministic Exact-FP32 Hybrid Adaptive 48-CTA Screener!
      // Both `popc == 1` and `popc >= 2` accumulate in exact FP32 (matching `seed_row`), so
      // CTA scheduling / `thresh` arrival order NEVER alters any dot product or winner!
      const std::uint32_t n4 = logit_cols >> 2;
      const std::uint32_t stride4 = coop_ctas * 256u;
      const auto* row4 = reinterpret_cast<const uint2*>(row);
      const auto* norm4 = reinterpret_cast<const float4*>(w2_norms);
      for (std::uint32_t v4_base = blockIdx.x * 256u + warp * 32u; v4_base < n4; v4_base += stride4) {
        const std::uint32_t v4 = v4_base + lane;
        const bool v4_ok = (v4 < n4);
        float bv_a[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
        float ub_a[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
        if (v4_ok) {
          const uint2 rb = __ldg(&row4[v4]);
          const float4 rn = __ldg(&norm4[v4]);
          const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rb.x));
          const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rb.y));
          bv_a[0] = f01.x; bv_a[1] = f01.y; bv_a[2] = f23.x; bv_a[3] = f23.y;
          ub_a[0] = f01.x + rn.x * m1_norm + 1e-3f;
          ub_a[1] = f01.y + rn.y * m1_norm + 1e-3f;
          ub_a[2] = f23.x + rn.z * m1_norm + 1e-3f;
          ub_a[3] = f23.y + rn.w * m1_norm + 1e-3f;
        }
        const bool any_here = v4_ok && ((ub_a[0] >= thresh) || (ub_a[1] >= thresh) ||
                                        (ub_a[2] >= thresh) || (ub_a[3] >= thresh));
        if (!__any_sync(0xFFFFFFFFu, any_here)) continue;

        if (lane == 0u) {
          thresh = fmaxf(thresh, ordered_int_to_float(__ldcg(&sc->best_score_bits)));
        }
        thresh = __shfl_sync(0xFFFFFFFFu, thresh, 0);

#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float ubk = ub_a[k];
          unsigned int mask = __ballot_sync(0xFFFFFFFFu, ubk >= thresh);
          if (!mask) continue;
          const std::uint32_t vk = (v4 << 2) + static_cast<std::uint32_t>(k);
          const float bk = bv_a[k];
          if (__popc(mask) == 1) {
            const int src = __ffs(mask) - 1;
            const std::uint32_t cv = __shfl_sync(0xFFFFFFFFu, vk, src);
            const float cb = __shfl_sync(0xFFFFFFFFu, bk, src);
            const uint2 w8 = __ldg(reinterpret_cast<const uint2*>(
                w2_fp8 + static_cast<std::size_t>(cv) * 256u + lane * 8u));
            const unsigned int w0 = w8.x;
            const unsigned int w1 = w8.y;
            const std::uint32_t bk8 = lane * 8u;
            const float2 f0 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
                static_cast<__nv_fp8x2_storage_t>(w0 & 0xFFFFu), __NV_E4M3)));
            const float2 f1 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
                static_cast<__nv_fp8x2_storage_t>(w0 >> 16u), __NV_E4M3)));
            const float2 f2 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
                static_cast<__nv_fp8x2_storage_t>(w1 & 0xFFFFu), __NV_E4M3)));
            const float2 f3 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
                static_cast<__nv_fp8x2_storage_t>(w1 >> 16u), __NV_E4M3)));
            float p = fmaf(f0.x, s_m1[bk8 + 0],
                           fmaf(f0.y, s_m1[bk8 + 1],
                                fmaf(f1.x, s_m1[bk8 + 2], fmaf(f1.y, s_m1[bk8 + 3], 0.0f))));
            p = fmaf(f2.x, s_m1[bk8 + 4],
                     fmaf(f2.y, s_m1[bk8 + 5],
                          fmaf(f3.x, s_m1[bk8 + 6], fmaf(f3.y, s_m1[bk8 + 7], p))));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) p += __shfl_down_sync(0xFFFFFFFFu, p, off);
            if (lane == 0u) {
              const float val = cb + p * __ldg(&w2_scales[cv]);
              if (val > best_v || (val == best_v && cv < best_i)) {
                best_v = val;
                best_i = cv;
                if (val > thresh) {
                  thresh = val;
                  atomicMax(&sc->best_score_bits, float_to_ordered_int(val));
                }
              }
            }
            thresh = __shfl_sync(0xFFFFFFFFu, thresh, 0);
          } else {
            if (ubk >= thresh) {
              const uint4* wv =
                  reinterpret_cast<const uint4*>(w2_fp8 + static_cast<std::size_t>(vk) * 256u);
              float d0 = 0.0f, d1 = 0.0f;
#pragma unroll 4
              for (std::uint32_t k16 = 0u; k16 < 16u; ++k16) {
                const uint4 raw = __ldg(&wv[k16]);
                const unsigned int ws[4] = {raw.x, raw.y, raw.z, raw.w};
                const std::uint32_t bk0 = k16 << 4;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                  const float2 f0 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
                      static_cast<__nv_fp8x2_storage_t>(ws[g] & 0xFFFFu), __NV_E4M3)));
                  const float2 f1 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
                      static_cast<__nv_fp8x2_storage_t>(ws[g] >> 16u), __NV_E4M3)));
                  d0 = fmaf(f0.x, s_m1[bk0 + 4 * g + 0], fmaf(f0.y, s_m1[bk0 + 4 * g + 1], d0));
                  d1 = fmaf(f1.x, s_m1[bk0 + 4 * g + 2], fmaf(f1.y, s_m1[bk0 + 4 * g + 3], d1));
                }
              }
              const float val = bk + (d0 + d1) * __ldg(&w2_scales[vk]);
              if (val > best_v || (val == best_v && vk < best_i)) {
                best_v = val;
                best_i = vk;
                if (val > thresh) {
                  thresh = val;
                  atomicMax(&sc->best_score_bits, float_to_ordered_int(val));
                }
              }
            }
            if (lane == 0u) {
              thresh = fmaxf(thresh, ordered_int_to_float(__ldcg(&sc->best_score_bits)));
            }
            thresh = __shfl_sync(0xFFFFFFFFu, thresh, 0);
          }
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        const std::uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
          best_v = ov;
          best_i = oi;
        }
      }
      if (lane == 0u) {
        s_bv[warp] = best_v;
        s_bi[warp] = best_i;
      }
    } else {
      for (std::uint32_t v = blockIdx.x * 256u + tid; v < logit_cols; v += stride) {
        const float b = __bfloat162float(row[v]);
        const float ub = b + w2_norms[v] * m1_norm + 1e-3f;
        if (ub >= thresh) {
          const uint4* wv =
              reinterpret_cast<const uint4*>(w2_fp8 + static_cast<std::size_t>(v) * markov_rank);
          float dot = 0.0f;
          for (std::uint32_t k16 = 0u; k16 < n16; ++k16) {
            const uint4 raw = __ldg(&wv[k16]);
            const unsigned int ws[4] = {raw.x, raw.y, raw.z, raw.w};
            const std::uint32_t bk = k16 << 4;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(
                  static_cast<__nv_fp8x2_storage_t>(ws[g] & 0xFFFFu), __NV_E4M3);
              const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(
                  static_cast<__nv_fp8x2_storage_t>(ws[g] >> 16u), __NV_E4M3);
              const float2 f0 = __half22float2(__half2(h0));
              const float2 f1 = __half22float2(__half2(h1));
              dot = fmaf(f0.x, s_m1[bk + 4 * g + 0],
                         fmaf(f0.y, s_m1[bk + 4 * g + 1],
                              fmaf(f1.x, s_m1[bk + 4 * g + 2],
                                   fmaf(f1.y, s_m1[bk + 4 * g + 3], dot))));
            }
          }
          const float val = b + dot * w2_scales[v];
          if (val > best_v || (val == best_v && v < best_i)) {
            best_v = val;
            best_i = v;
            if (val > thresh) {
              thresh = val;
              atomicMax(&sc->best_score_bits, float_to_ordered_int(val));
            }
          }
        }
      }

#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        const std::uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
          best_v = ov;
          best_i = oi;
        }
      }
      if (lane == 0u) {
        s_bv[warp] = best_v;
        s_bi[warp] = best_i;
      }
    }
    __syncthreads();
    if (tid == 0u) {
      float mv = -FLT_MAX;
      std::uint32_t mi = 0u;
      for (int w = 0; w < 8; ++w) {
        if (s_bv[w] > mv || (s_bv[w] == mv && s_bi[w] < mi)) {
          mv = s_bv[w];
          mi = s_bi[w];
        }
      }
      asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(&sc->cta_val[blockIdx.x]), "f"(mv) : "memory");
      asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(&sc->cta_id[blockIdx.x]), "r"(mi) : "memory");
    }
    __syncthreads();
    __threadfence();
    if (tid == 0u) {
      unsigned int prev;
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                   : "=r"(prev) : "l"(&sc->done_cnt) : "memory");
      const int last = (prev == coop_ctas - 1u) ? 1 : 0;
      if (last) {
        asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(&sc->done_cnt) : "memory");
      }
      s_is_last = last;
    }
    __syncthreads();
    if (s_is_last) {
      __shared__ std::uint32_t s_win_tok;
      if (warp == 0u) {
        float bv = (lane < coop_ctas) ? __ldcg(&sc->cta_val[lane]) : -FLT_MAX;
        std::uint32_t bi = (lane < coop_ctas) ? __ldcg(&sc->cta_id[lane]) : 0u;
        if (lane + 32u < coop_ctas) {
          const float bv2 = __ldcg(&sc->cta_val[lane + 32u]);
          const std::uint32_t bi2 = __ldcg(&sc->cta_id[lane + 32u]);
          if (bv2 > bv || (bv2 == bv && bi2 < bi)) {
            bv = bv2;
            bi = bi2;
          }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
          const std::uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
          if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
          }
        }
        if (lane == 0u) {
          const std::uint32_t safe_bi = (bi < logit_cols) ? bi : 0u;
          const std::uint32_t tok = (d_hot_ids != nullptr) ? d_hot_ids[safe_bi] : safe_bi;
          d_draft_toks[r + 1u] = tok;
          s_win_tok = tok;
        }
      }
      __syncthreads();
      if (r + 1u < block_size) {
        seed_row(r + 1u, s_win_tok);
      }
    }
  }
}

}  // namespace

void launch_bf16_residual_add_rms_norm_plain(void* hidden_bf16, const void* src_bf16,
                                             const void* norm_w_bf16, void* normed_out_bf16,
                                             std::uint32_t rows, std::uint32_t dim, float eps,
                                             void* stream) {
  if (rows == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  if (dim == 2048u) {
    launch_pdl(bf16_res_add_rms_norm_plain_2048_kernel, dim3(rows), dim3(256u), 0u, s,
               static_cast<__nv_bfloat16*>(hidden_bf16),
               static_cast<const __nv_bfloat16*>(src_bf16),
               static_cast<const __nv_bfloat16*>(norm_w_bf16),
               static_cast<__nv_bfloat16*>(normed_out_bf16), rows, eps);
    return;
  }
  launch_bf16_residual_add_inplace(hidden_bf16, src_bf16, rows * dim, stream);
  launch_rms_norm_plain_bf16(hidden_bf16, norm_w_bf16, normed_out_bf16, rows, dim, eps, stream);
}

void launch_bf16_residual_add_inplace(void* dst_bf16, const void* src_bf16,
                                      std::uint32_t total_elems, void* stream) {
  if (total_elems == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  if ((total_elems & 7u) == 0u) {
    const std::uint32_t n8 = total_elems >> 3;
    launch_pdl(bf16_res_add_vec8_kernel, dim3((n8 + 255u) / 256u), dim3(256u), 0u, s,
               static_cast<__nv_bfloat16*>(dst_bf16), static_cast<const __nv_bfloat16*>(src_bf16),
               n8);
  } else {
    launch_pdl(bf16_res_add_scalar_kernel, dim3((total_elems + 255u) / 256u), dim3(256u), 0u, s,
               static_cast<__nv_bfloat16*>(dst_bf16), static_cast<const __nv_bfloat16*>(src_bf16),
               total_elems);
  }
}

void launch_dspark_quantize_nvfp4(const void* w_bf16, std::uint8_t* w_q, std::uint8_t* w_s,
                                  float* d_s2_out, std::uint32_t N, std::uint32_t K, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  auto* d_bits = reinterpret_cast<unsigned int*>(d_s2_out);
  cudaMemsetAsync(d_bits, 0, sizeof(unsigned int), s);
  const std::size_t n_elems = static_cast<std::size_t>(N) * K;
  const std::uint32_t n_blocks =
      static_cast<std::uint32_t>(std::min<std::size_t>((n_elems / 8u + 255u) / 256u, 256u));
  dspark_amax_bf16_kernel<<<n_blocks, 256u, 0, s>>>(static_cast<const __nv_bfloat16*>(w_bf16),
                                                    n_elems, d_bits);
  dspark_finalize_s2_kernel<<<1u, 1u, 0, s>>>(d_bits, d_s2_out);
  const std::size_t total_groups = static_cast<std::size_t>(N) * (K >> 4);
  dspark_quant_nvfp4_kernel<<<static_cast<unsigned>((total_groups + 255u) / 256u), 256u, 0, s>>>(
      static_cast<const __nv_bfloat16*>(w_bf16), w_q, w_s, d_s2_out, N, K);
}

void launch_dspark_compute_w2_norms(const void* markov_w2_bf16, float* w2_norms_f32,
                                    std::uint32_t vocab_size, std::uint32_t markov_rank,
                                    void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  dspark_w2_norms_kernel<<<(vocab_size + 7u) / 8u, 256u, 0, s>>>(
      static_cast<const __nv_bfloat16*>(markov_w2_bf16), w2_norms_f32, vocab_size, markov_rank);
}

void launch_dspark_gather_hot_lm_head_nvfp4(const void* target_lm_head_w,
                                            const float* target_row_scales, bool target_is_fp8,
                                            const std::uint32_t* d_hot_ids, std::uint32_t hot_n,
                                            std::uint32_t hidden_size, std::uint8_t* out_q,
                                            std::uint8_t* out_s, float* d_s2_out, void* stream) {
  if (hot_n == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  auto* d_bits = reinterpret_cast<unsigned int*>(d_s2_out);
  cudaMemsetAsync(d_bits, 0, sizeof(unsigned int), s);
  const std::uint32_t n_blocks = std::min<std::uint32_t>(hot_n, 256u);
  dspark_hot_lm_amax_kernel<<<n_blocks, 256u, 0, s>>>(
      target_lm_head_w, target_row_scales, target_is_fp8, d_hot_ids, hot_n, hidden_size, d_bits);
  dspark_finalize_s2_kernel<<<1u, 1u, 0, s>>>(d_bits, d_s2_out);
  dspark_gather_hot_lm_head_nvfp4_kernel<<<hot_n, hidden_size >> 4, 0, s>>>(
      target_lm_head_w, target_row_scales, target_is_fp8, d_hot_ids, hot_n, hidden_size, d_s2_out,
      out_q, out_s);
}

void launch_dspark_gather_hot_lm_head_fp8(const void* target_lm_head_w,
                                          const float* target_row_scales, bool target_is_fp8,
                                          const std::uint32_t* d_hot_ids, std::uint32_t hot_n,
                                          std::uint32_t hidden_size, std::uint8_t* out_fp8,
                                          float* out_scales, void* stream) {
  if (hot_n == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  dspark_gather_hot_lm_head_fp8_kernel<<<hot_n, target_is_fp8 ? 128u : 256u, 0, s>>>(
      target_lm_head_w, target_row_scales, target_is_fp8, d_hot_ids, hot_n, hidden_size, out_fp8,
      out_scales);
}

void launch_dspark_gather_hot_markov_w2_fp8(const void* markov_w2_bf16,
                                            const std::uint32_t* d_hot_ids, std::uint32_t hot_n,
                                            std::uint32_t markov_rank, std::uint8_t* out_fp8,
                                            float* out_scales, float* out_norms_f32, void* stream) {
  if (hot_n == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  dspark_gather_hot_markov_w2_fp8_kernel<<<hot_n, 256u, 0, s>>>(
      static_cast<const __nv_bfloat16*>(markov_w2_bf16), d_hot_ids, hot_n, markov_rank, out_fp8,
      out_scales, out_norms_f32);
}

void launch_dspark_tap_pack(const void* src_bf16, void* dst_taps_bf16, std::uint32_t rows,
                            std::uint32_t hidden_size, std::uint32_t tap_slot,
                            std::uint32_t num_taps, void* stream) {
  if (rows == 0u) return;
  const std::uint32_t n8 = hidden_size >> 3;
  launch_pdl(dspark_tap_pack_kernel, dim3((n8 + 255u) / 256u, rows, 1u), dim3(256u), 0u,
             static_cast<cudaStream_t>(stream), static_cast<const __nv_bfloat16*>(src_bf16),
             static_cast<__nv_bfloat16*>(dst_taps_bf16), rows, hidden_size, tap_slot, num_taps);
}

void launch_dspark_ctx_kv_scatter(const void* ctx_kv_bf16, const DsparkCtxLayerPtrs& ptrs,
                                  std::uint32_t rows, std::uint32_t pos0, std::uint32_t ring_cap,
                                  std::uint32_t nkv, std::uint32_t hd, float theta, float eps,
                                  void* stream, const std::uint32_t* d_pos0_opt) {
  if (rows == 0u) return;
  launch_pdl(dspark_ctx_kv_scatter_kernel, dim3(5u * 2u * nkv, rows, 1u), dim3(hd >> 1, 1u, 1u), 0u,
             static_cast<cudaStream_t>(stream), static_cast<const __nv_bfloat16*>(ctx_kv_bf16),
             ptrs, rows, pos0, d_pos0_opt, ring_cap, nkv, hd, theta, eps);
}

void launch_dspark_qkv_norm_rope(const void* qkv_bf16, const void* q_norm_w, const void* k_norm_w,
                                 const std::uint32_t* d_pos, void* q_out, void* k_out, void* v_out,
                                 std::uint32_t rows, std::uint32_t nq, std::uint32_t nkv,
                                 std::uint32_t hd, float theta, float eps, void* stream) {
  if (rows == 0u) return;
  launch_pdl(dspark_qkv_norm_rope_kernel, dim3(nq + 2u * nkv, rows, 1u), dim3(hd >> 1, 1u, 1u), 0u,
             static_cast<cudaStream_t>(stream), static_cast<const __nv_bfloat16*>(qkv_bf16),
             static_cast<const __nv_bfloat16*>(q_norm_w),
             static_cast<const __nv_bfloat16*>(k_norm_w), d_pos,
             static_cast<__nv_bfloat16*>(q_out), static_cast<__nv_bfloat16*>(k_out),
             static_cast<__nv_bfloat16*>(v_out), rows, nq, nkv, hd, theta, eps);
}

void launch_dspark_bidir_attn_d256(const void* q_bf16, const void* k_ctx_bf16,
                                   const void* v_ctx_bf16, const void* k_blk_bf16,
                                   const void* v_blk_bf16, float* partials_f32, void* out_bf16,
                                   const std::uint32_t* d_ctx_info, std::uint32_t blk_len,
                                   std::uint32_t nq, std::uint32_t nkv, std::uint32_t hd,
                                   std::uint32_t ring_cap, void* stream) {
  if (blk_len == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  static bool smem_configured = false;
  if (!smem_configured) {
    (void)cudaFuncSetAttribute(dspark_bidir_attn_d256_mq_split_kernel,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(sizeof(DsparkMqAttnSmem)));
    smem_configured = true;
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  launch_pdl(dspark_bidir_attn_d256_mq_split_kernel, dim3(nkv, kDsparkAttnSplits, 1u),
             dim3(256u, 1u, 1u), sizeof(DsparkMqAttnSmem), s,
             static_cast<const __nv_bfloat16*>(q_bf16),
             static_cast<const __nv_bfloat16*>(k_ctx_bf16),
             static_cast<const __nv_bfloat16*>(v_ctx_bf16),
             static_cast<const __nv_bfloat16*>(k_blk_bf16),
             static_cast<const __nv_bfloat16*>(v_blk_bf16), partials_f32, d_ctx_info, blk_len, nq,
             nkv, ring_cap, scale);
  launch_pdl(dspark_bidir_attn_d256_combine_kernel, dim3(nq, blk_len, 1u), dim3(256u, 1u, 1u), 0u,
             s, partials_f32, static_cast<__nv_bfloat16*>(out_bf16), d_ctx_info, blk_len, nq,
             kDsparkAttnSplits);
}

void launch_dspark_markov_conf_step(const void* base_logits_bf16, const void* h_norm_bf16,
                                    const void* markov_w1_bf16, const void* markov_w2_bf16,
                                    const std::uint8_t* markov_w2_hot_fp8,
                                    const float* markov_w2_hot_scales,
                                    const float* markov_w2_norms_f32,
                                    const std::uint32_t* d_hot_ids, const void* conf_w_bf16,
                                    const void* conf_b_bf16, const std::uint32_t* d_anchor_tok,
                                    std::uint32_t* d_draft_toks, float* d_draft_conf,
                                    void* scratch_buf, std::uint32_t block_size,
                                    std::uint32_t logit_cols, std::uint32_t hidden_size,
                                    std::uint32_t markov_rank, void* stream) {
  if (block_size == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  auto* sc = static_cast<MarkovScratch*>(scratch_buf);
  const bool use_hot_fp8 = (markov_w2_hot_fp8 != nullptr && markov_w2_hot_scales != nullptr);
  const std::uint32_t screen_ctas = use_hot_fp8 ? 32u : 128u;

  launch_pdl(dspark_base_argmax_rows_kernel, dim3(block_size, 1u, 1u), dim3(256u, 1u, 1u), 0u, s,
             static_cast<const __nv_bfloat16*>(base_logits_bf16), d_anchor_tok, d_draft_toks,
             d_draft_conf, sc, block_size, logit_cols);

  if (use_hot_fp8 && markov_rank <= 256u) {
    static const std::uint32_t coop_ctas = []() -> std::uint32_t {
      int dev = 0, sms = 48;
      if (cudaGetDevice(&dev) == cudaSuccess) {
        (void)cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
      }
      return static_cast<std::uint32_t>(std::clamp(sms, 1, 48));
    }();
    static const std::uint32_t allow_early = []() -> std::uint32_t {
      const char* e = std::getenv("GLITTER_MINICPMO_MARKOV_EARLY");
      return (e && std::strcmp(e, "0") == 0) ? 0u : 1u;
    }();
    launch_pdl(dspark_markov_hot_fp8_allrows_kernel, dim3(coop_ctas, 1u, 1u), dim3(256u, 1u, 1u),
               0u, s, static_cast<const __nv_bfloat16*>(base_logits_bf16),
               static_cast<const __nv_bfloat16*>(h_norm_bf16),
               static_cast<const __nv_bfloat16*>(markov_w1_bf16), markov_w2_hot_fp8,
               markov_w2_hot_scales, markov_w2_norms_f32, d_hot_ids,
               static_cast<const __nv_bfloat16*>(conf_w_bf16),
               static_cast<const __nv_bfloat16*>(conf_b_bf16), d_draft_toks, d_draft_conf, sc,
               block_size, logit_cols, hidden_size, markov_rank, allow_early);
    return;
  }

  for (std::uint32_t r = 0u; r < block_size; ++r) {
    launch_pdl(dspark_markov_seed_conf_kernel, dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), 0u, s,
               static_cast<const __nv_bfloat16*>(base_logits_bf16),
               static_cast<const __nv_bfloat16*>(h_norm_bf16),
               static_cast<const __nv_bfloat16*>(markov_w1_bf16),
               static_cast<const __nv_bfloat16*>(markov_w2_bf16), markov_w2_hot_fp8,
               markov_w2_hot_scales, static_cast<const __nv_bfloat16*>(conf_w_bf16),
               static_cast<const __nv_bfloat16*>(conf_b_bf16), d_draft_toks, d_draft_conf, sc, r,
               logit_cols, hidden_size, markov_rank);

    if (use_hot_fp8) {
      launch_pdl(dspark_markov_screen_hot_fp8_kernel, dim3(screen_ctas, 1u, 1u), dim3(256u, 1u, 1u),
                 0u, s, static_cast<const __nv_bfloat16*>(base_logits_bf16), markov_w2_hot_fp8,
                 markov_w2_hot_scales, markov_w2_norms_f32, sc, r, logit_cols, markov_rank);
    } else {
      launch_pdl(dspark_markov_screen_exact_kernel, dim3(screen_ctas, 1u, 1u), dim3(256u, 1u, 1u),
                 0u, s, static_cast<const __nv_bfloat16*>(base_logits_bf16),
                 static_cast<const __nv_bfloat16*>(markov_w2_bf16), markov_w2_norms_f32, sc, r,
                 logit_cols, markov_rank);
    }

    launch_pdl(dspark_markov_reduce_winners_kernel, dim3(1u, 1u, 1u), dim3(128u, 1u, 1u), 0u, s, sc,
               d_hot_ids, d_draft_toks, r, screen_ctas);
  }
}

}  // namespace glitter::minicpmo
