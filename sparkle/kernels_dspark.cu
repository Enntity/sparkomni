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
                                             std::uint32_t pos0, std::uint32_t ring_cap,
                                             std::uint32_t nkv, std::uint32_t hd, float theta,
                                             float eps) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t j = threadIdx.x;
  const std::uint32_t half = hd >> 1;
  if (r >= rows || j >= half) return;

  const std::uint32_t heads_per_layer = 2u * nkv;
  const std::uint32_t l = blockIdx.x / heads_per_layer;
  const std::uint32_t sub = blockIdx.x % heads_per_layer;
  if (l >= 5u) return;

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

  const float freq =
      static_cast<float>(1.0 / pow(static_cast<double>(theta),
                                   2.0 * static_cast<double>(j) / static_cast<double>(hd)));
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
  const float freq =
      static_cast<float>(1.0 / pow(static_cast<double>(theta),
                                   2.0 * static_cast<double>(j) / static_cast<double>(hd)));
  float sv, cv;
  sincosf(pos * freq, &sv, &cv);
  dst[j] = __float2bfloat16_rn(y0 * cv - y1 * sv);
  dst[j + half] = __float2bfloat16_rn(y1 * cv + y0 * sv);
}

// ── 6. Warp-Per-Head Shared-KV Split-K Bidirectional GQA (`8Q/2KV/HD=256`) ──
// Grid: (nkv=2, blk_len=15, splits=4) = 120 CTAs across GB10's 48 SMs!
// Block: 128 threads = 4 warps; warp w owns Q-head `kvh * 4 + w`, lane 0..31 holds 8 dims = 256!
// Loads K/V tiles ONCE into SMEM across all 4 Q-heads (4x less KV DRAM traffic, zero barriers
// inside dot-product / online softmax!).
constexpr std::uint32_t kDsparkAttnSplits = 4u;
constexpr std::uint32_t kDsparkKvTile = 8u;

__global__ void __launch_bounds__(128) dspark_bidir_attn_d256_split_kernel(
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
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t sp = blockIdx.z;
  const std::uint32_t splits = gridDim.z;
  if (kvh >= nkv || r >= blk_len) return;

  const std::uint32_t warp = threadIdx.x >> 5;  // 0..3 (4 Q-heads per KV head)
  const std::uint32_t lane = threadIdx.x & 31u; // 0..31 (8 dims per lane = 256)
  const std::uint32_t gqa = nq / nkv;           // 4
  const std::uint32_t qh = kvh * gqa + warp;

  const std::uint32_t ctx_start = d_ctx_info[0];
  const std::uint32_t ctx_len = d_ctx_info[1];
  const std::uint32_t total_kv = ctx_len + blk_len;
  const std::uint32_t per_sp = (total_kv + splits - 1u) / splits;
  const std::uint32_t t0 = sp * per_sp;
  const std::uint32_t t1 = min(total_kv, t0 + per_sp);

  float* part_out =
      partials + ((static_cast<std::size_t>(r) * nq + qh) * splits + sp) * 258u;
  if (t0 >= t1) {
    if (warp < gqa && lane == 0u) {
      part_out[0] = -1e30f;
      part_out[1] = 0.0f;
    }
    return;
  }

  float qv[8];
  if (warp < gqa) {
    const uint4 q4 = reinterpret_cast<const uint4*>(
        Q + (static_cast<std::size_t>(r) * nq + qh) * 256u)[lane];
    const auto* qp = reinterpret_cast<const __nv_bfloat162*>(&q4);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(qp[j]);
      qv[2 * j] = f.x * scale;
      qv[2 * j + 1] = f.y * scale;
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) qv[j] = 0.0f;
  }

  float m = -1e30f;
  float l = 0.0f;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  __shared__ __align__(16) __nv_bfloat16 s_K[kDsparkKvTile][256];
  __shared__ __align__(16) __nv_bfloat16 s_V[kDsparkKvTile][256];

  const std::size_t kv_stride = static_cast<std::size_t>(nkv) * 256u;
  const std::size_t kvh_off = static_cast<std::size_t>(kvh) * 256u;

  for (std::uint32_t tb = t0; tb < t1; tb += kDsparkKvTile) {
    const std::uint32_t tcnt = min(kDsparkKvTile, t1 - tb);
    // 128 threads x 2 iters = 256 uint4s = 8 rows x 32 uint4s (100% coalesced!)
#pragma unroll
    for (std::uint32_t idx = threadIdx.x; idx < tcnt * 32u; idx += 128u) {
      const std::uint32_t tk = idx >> 5;
      const std::uint32_t c8 = idx & 31u;
      const std::uint32_t t = tb + tk;
      const __nv_bfloat16* kp;
      const __nv_bfloat16* vp;
      if (t < ctx_len) {
        const std::uint32_t slot = (ctx_start + t) % ring_cap;
        kp = K_ctx + static_cast<std::size_t>(slot) * kv_stride + kvh_off;
        vp = V_ctx + static_cast<std::size_t>(slot) * kv_stride + kvh_off;
      } else {
        const std::uint32_t b = t - ctx_len;
        kp = K_blk + static_cast<std::size_t>(b) * kv_stride + kvh_off;
        vp = V_blk + static_cast<std::size_t>(b) * kv_stride + kvh_off;
      }
      reinterpret_cast<uint4*>(s_K[tk])[c8] = reinterpret_cast<const uint4*>(kp)[c8];
      reinterpret_cast<uint4*>(s_V[tk])[c8] = reinterpret_cast<const uint4*>(vp)[c8];
    }
    __syncthreads();

    if (warp < gqa) {
      for (std::uint32_t tk = 0u; tk < tcnt; ++tk) {
        const uint4 k4 = reinterpret_cast<const uint4*>(s_K[tk])[lane];
        const auto* kp = reinterpret_cast<const __nv_bfloat162*>(&k4);
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 kf = __bfloat1622float2(kp[j]);
          dot = fmaf(qv[2 * j], kf.x, fmaf(qv[2 * j + 1], kf.y, dot));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);

        const float m_new = fmaxf(m, dot);
        const float e_old = (m > -1e29f) ? __expf(m - m_new) : 0.0f;
        const float p = __expf(dot - m_new);
        l = l * e_old + p;
        m = m_new;

        const uint4 v4 = reinterpret_cast<const uint4*>(s_V[tk])[lane];
        const auto* vp = reinterpret_cast<const __nv_bfloat162*>(&v4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 vf = __bfloat1622float2(vp[j]);
          acc[2 * j] = fmaf(acc[2 * j], e_old, p * vf.x);
          acc[2 * j + 1] = fmaf(acc[2 * j + 1], e_old, p * vf.y);
        }
      }
    }
    __syncthreads();
  }

  if (warp < gqa) {
    if (lane == 0u) {
      part_out[0] = m;
      part_out[1] = l;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) part_out[2u + lane * 8u + j] = acc[j];
  }
}

__global__ void __launch_bounds__(256) dspark_bidir_attn_d256_combine_kernel(
    const float* __restrict__ partials, __nv_bfloat16* __restrict__ O, std::uint32_t nq,
    std::uint32_t splits) {
  atlas_pdl_enter();
  const std::uint32_t qh = blockIdx.x;
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t d = threadIdx.x;
  const float* p = partials + (static_cast<std::size_t>(r) * nq + qh) * splits * 258u;

  float gm = -1e30f;
  for (std::uint32_t s = 0u; s < splits; ++s) gm = fmaxf(gm, p[s * 258u]);
  float gl = 0.0f;
  float go = 0.0f;
  for (std::uint32_t s = 0u; s < splits; ++s) {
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
  float m1[256];            // Active `markov_w1[prev]`
  float m1_norm;            // `||m1||_2`
  int best_score_bits;      // Atomic order-preserving upper-bound threshold
  std::uint32_t base_v0[32]; // Precomputed `argmax(base_logits[row])` for row 0..block_size-1
  float cta_val[128];       // Per-CTA exact winner value
  std::uint32_t cta_id[128]; // Per-CTA exact winner local ID
};

// Step 0: Vectorized `uint4` base argmax for all `block_size` rows in parallel.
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
  }

  const __nv_bfloat16* row = base_logits + static_cast<std::size_t>(r) * logit_cols;
  float bv = -FLT_MAX;
  std::uint32_t bi = 0u;
  auto upd = [&](float val, std::uint32_t id) {
    if (val > bv || (val == bv && id < bi)) {
      bv = val;
      bi = id;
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

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const std::uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  __shared__ float s_v[8];
  __shared__ std::uint32_t s_i[8];
  if (lane == 0u) {
    s_v[warp] = bv;
    s_i[warp] = bi;
  }
  __syncthreads();
  if (tid == 0u) {
    float mv = -FLT_MAX;
    std::uint32_t mi = 0u;
    for (int w = 0; w < 8; ++w) {
      if (s_v[w] > mv || (s_v[w] == mv && s_i[w] < mi)) {
        mv = s_v[w];
        mi = s_i[w];
      }
    }
    sc->base_v0[r] = mi;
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

  const std::uint32_t prev = d_draft_toks[row_idx - 1u];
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
      d_draft_conf[row_idx] = 1.0f / (1.0f + expf(-t_cd));
    } else {
      d_draft_conf[row_idx] = 1.0f;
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
    d_draft_toks[row_idx] = (d_hot_ids != nullptr) ? d_hot_ids[mi] : mi;
  }
}

}  // namespace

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
                                  void* stream) {
  if (rows == 0u) return;
  launch_pdl(dspark_ctx_kv_scatter_kernel, dim3(5u * 2u * nkv, rows, 1u), dim3(hd >> 1, 1u, 1u), 0u,
             static_cast<cudaStream_t>(stream), static_cast<const __nv_bfloat16*>(ctx_kv_bf16),
             ptrs, rows, pos0, ring_cap, nkv, hd, theta, eps);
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
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  launch_pdl(dspark_bidir_attn_d256_split_kernel, dim3(nkv, blk_len, kDsparkAttnSplits),
             dim3(128u, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(q_bf16),
             static_cast<const __nv_bfloat16*>(k_ctx_bf16),
             static_cast<const __nv_bfloat16*>(v_ctx_bf16),
             static_cast<const __nv_bfloat16*>(k_blk_bf16),
             static_cast<const __nv_bfloat16*>(v_blk_bf16), partials_f32, d_ctx_info, blk_len, nq,
             nkv, ring_cap, scale);
  launch_pdl(dspark_bidir_attn_d256_combine_kernel, dim3(nq, blk_len, 1u), dim3(256u, 1u, 1u), 0u,
             s, partials_f32, static_cast<__nv_bfloat16*>(out_bf16), nq, kDsparkAttnSplits);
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

  for (std::uint32_t r = 1u; r < block_size; ++r) {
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
