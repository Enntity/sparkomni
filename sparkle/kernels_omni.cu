// SPDX-License-Identifier: Apache-2.0
#include "kernels_minicpmo.hpp"
#include "kernels/atlas_pdl.cuh"
#include "pdl_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>

namespace glitter::minicpmo {
namespace {

// ── 1. LayerNorm BF16 (`y = (x - mean) * rsqrt(var + eps) * w + b`) ─────────
// Grid: (rows, 1, 1), Block: (256, 1, 1).
__global__ void omni_layer_norm_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                            const __nv_bfloat16* __restrict__ w,
                                            const __nv_bfloat16* __restrict__ b,
                                            __nv_bfloat16* __restrict__ out, std::uint32_t dim,
                                            float eps) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;
  const __nv_bfloat16* xr = x + static_cast<std::size_t>(r) * dim;
  __nv_bfloat16* yr = out + static_cast<std::size_t>(r) * dim;

  float s1 = 0.0f;
  float s2 = 0.0f;
  for (std::uint32_t c = tid; c < dim; c += blockDim.x) {
    const float v = __bfloat162float(xr[c]);
    s1 += v;
    s2 += v * v;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    s1 += __shfl_down_sync(0xFFFFFFFFu, s1, off);
    s2 += __shfl_down_sync(0xFFFFFFFFu, s2, off);
  }
  __shared__ float sm1[8];
  __shared__ float sm2[8];
  if (lane == 0u) {
    sm1[warp] = s1;
    sm2[warp] = s2;
  }
  __syncthreads();
  __shared__ float s_mean;
  __shared__ float s_inv;
  if (tid == 0u) {
    float t1 = 0.0f, t2 = 0.0f;
    for (int k = 0; k < 8; ++k) {
      t1 += sm1[k];
      t2 += sm2[k];
    }
    const float mean = t1 / static_cast<float>(dim);
    const float var = fmaxf(0.0f, t2 / static_cast<float>(dim) - mean * mean);
    s_mean = mean;
    s_inv = rsqrtf(var + eps);
  }
  __syncthreads();

  const float mean = s_mean;
  const float inv = s_inv;
  for (std::uint32_t c = tid; c < dim; c += blockDim.x) {
    const float v = (__bfloat162float(xr[c]) - mean) * inv;
    const float wv = (w != nullptr) ? __bfloat162float(w[c]) : 1.0f;
    const float bv = (b != nullptr) ? __bfloat162float(b[c]) : 0.0f;
    yr[c] = __float2bfloat16_rn(v * wv + bv);
  }
}

// ── 1b. In-place Bias Add (`x[r, c] += bias[c]`, vectorized uint4 fast path) ─
__global__ void omni_bias_add_inplace_vec8_kernel(__nv_bfloat16* __restrict__ x,
                                                  const __nv_bfloat16* __restrict__ bias,
                                                  std::uint32_t rows, std::uint32_t dim8) {
  atlas_pdl_enter();
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total8 = static_cast<std::size_t>(rows) * dim8;
  if (idx >= total8) return;
  const std::uint32_t col8 = static_cast<std::uint32_t>(idx % dim8);
  const uint4 xv = reinterpret_cast<const uint4*>(x)[idx];
  const uint4 bv = reinterpret_cast<const uint4*>(bias)[col8];
  const auto* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
  const auto* bb = reinterpret_cast<const __nv_bfloat162*>(&bv);
  uint4 ov;
  auto* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 xf = __bfloat1622float2(xb[j]);
    const float2 bf = __bfloat1622float2(bb[j]);
    ob[j] = __floats2bfloat162_rn(xf.x + bf.x, xf.y + bf.y);
  }
  reinterpret_cast<uint4*>(x)[idx] = ov;
}

__global__ void omni_bias_add_inplace_scalar_kernel(__nv_bfloat16* __restrict__ x,
                                                    const __nv_bfloat16* __restrict__ bias,
                                                    std::uint32_t rows, std::uint32_t dim) {
  atlas_pdl_enter();
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(rows) * dim;
  if (idx >= total) return;
  const std::uint32_t col = static_cast<std::uint32_t>(idx % dim);
  x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + __bfloat162float(bias[col]));
}

// ── 2. Bias + GELU (exact erff or gelu_pytorch_tanh) ────────────────────────
__global__ void omni_bias_gelu_bf16_kernel(__nv_bfloat16* __restrict__ x,
                                           const __nv_bfloat16* __restrict__ bias,
                                           std::uint32_t rows, std::uint32_t dim,
                                           bool tanh_approx) {
  atlas_pdl_enter();
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(rows) * dim;
  if (idx >= total) return;
  const std::uint32_t col = static_cast<std::uint32_t>(idx % dim);
  float v = __bfloat162float(x[idx]);
  if (bias != nullptr) v += __bfloat162float(bias[col]);
  float y;
  if (tanh_approx) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
    y = 0.5f * v * (1.0f + tanhf(inner));
  } else {
    y = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
  }
  x[idx] = __float2bfloat16_rn(y);
}

// ── 3. Bias + ReLU ──────────────────────────────────────────────────────────
__global__ void omni_bias_relu_bf16_kernel(__nv_bfloat16* __restrict__ x,
                                           const __nv_bfloat16* __restrict__ bias,
                                           std::uint32_t rows, std::uint32_t dim) {
  atlas_pdl_enter();
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(rows) * dim;
  if (idx >= total) return;
  const std::uint32_t col = static_cast<std::uint32_t>(idx % dim);
  float v = __bfloat162float(x[idx]);
  if (bias != nullptr) v += __bfloat162float(bias[col]);
  x[idx] = __float2bfloat16_rn(fmaxf(0.0f, v));
}

// ── 4. Bias + Residual Add (`resid += x + bias`) ────────────────────────────
__global__ void omni_bias_add_residual_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                                   const __nv_bfloat16* __restrict__ bias,
                                                   __nv_bfloat16* __restrict__ resid,
                                                   std::uint32_t rows, std::uint32_t dim) {
  atlas_pdl_enter();
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(rows) * dim;
  if (idx >= total) return;
  const std::uint32_t col = static_cast<std::uint32_t>(idx % dim);
  float v = __bfloat162float(x[idx]);
  if (bias != nullptr) v += __bfloat162float(bias[col]);
  resid[idx] = __float2bfloat16_rn(__bfloat162float(resid[idx]) + v);
}

// ── 5. Whisper Conv1d (kernel=3, pad=1, stride=1 or 2) + exact GELU ─────────
// Input: `[c_in, t_in]`, Weight: `[c_out, c_in, 3]`, Bias: `[c_out]`, Output: `[c_out, t_out]`.
__global__ void omni_whisper_conv1d_gelu_kernel(const __nv_bfloat16* __restrict__ in,
                                                const __nv_bfloat16* __restrict__ w,
                                                const __nv_bfloat16* __restrict__ b,
                                                __nv_bfloat16* __restrict__ out,
                                                std::uint32_t c_in, std::uint32_t c_out,
                                                std::uint32_t t_in, std::uint32_t t_out,
                                                std::uint32_t stride) {
  atlas_pdl_enter();
  const std::uint32_t ot = blockIdx.x;
  const std::uint32_t oc = blockIdx.y;
  if (ot >= t_out || oc >= c_out) return;

  const int center = static_cast<int>(ot * stride);
  const __nv_bfloat16* w_oc = w + static_cast<std::size_t>(oc) * c_in * 3u;
  float sum = 0.0f;
  for (std::uint32_t ic = threadIdx.x; ic < c_in; ic += blockDim.x) {
    const __nv_bfloat16* w_row = w_oc + static_cast<std::size_t>(ic) * 3u;
    const __nv_bfloat16* in_c = in + static_cast<std::size_t>(ic) * t_in;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int it = center + k - 1;
      if (it >= 0 && it < static_cast<int>(t_in)) {
        sum = fmaf(__bfloat162float(in_c[it]), __bfloat162float(w_row[k]), sum);
      }
    }
  }
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
  }
  __shared__ float s_red[4];
  if (lane == 0u) s_red[warp] = sum;
  __syncthreads();
  if (threadIdx.x == 0u) {
    float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    if (b != nullptr) tot += __bfloat162float(b[oc]);
    const float y = 0.5f * tot * (1.0f + erff(tot * 0.7071067811865475f));
    out[static_cast<std::size_t>(oc) * t_out + ot] = __float2bfloat16_rn(y);
  }
}

// ── 5b. Pure-GPU Whisper Transpose + Position Embedding Add ─────────────────
// `[d_model, t_enc] -> [t_enc, d_model] + embed_pos[(past + t) % max_pos, c]`
__global__ void omni_whisper_transpose_pos_add_kernel(const __nv_bfloat16* __restrict__ conv2,
                                                      const __nv_bfloat16* __restrict__ embed_pos,
                                                      __nv_bfloat16* __restrict__ out,
                                                      std::uint32_t t_enc, std::uint32_t d_model,
                                                      std::uint32_t past_frames,
                                                      std::uint32_t max_pos) {
  atlas_pdl_enter();
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t t = blockIdx.y;
  if (c >= d_model || t >= t_enc) return;
  const std::uint32_t pos_idx = (past_frames + t) % max_pos;
  const float cv = __bfloat162float(conv2[static_cast<std::size_t>(c) * t_enc + t]);
  const float pv = __bfloat162float(embed_pos[static_cast<std::size_t>(pos_idx) * d_model + c]);
  out[static_cast<std::size_t>(t) * d_model + c] = __float2bfloat16_rn(cv + pv);
}

// ── 5c. Pure-GPU MiniCPMV4_7 SigLIP Nearest Position Embedding Add ──────────
// Exact GPU port of `get_vision_nearest_position_ids(target_sizes, side=70)`!
__global__ void omni_siglip_nearest_pos_embed_add_kernel(__nv_bfloat16* __restrict__ h,
                                                         const __nv_bfloat16* __restrict__ pos_emb,
                                                         std::uint32_t ph, std::uint32_t pw,
                                                         std::uint32_t hidden, std::uint32_t side) {
  atlas_pdl_enter();
  const std::uint32_t tok = blockIdx.y;
  if (tok >= ph * pw) return;
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= hidden) return;

  const std::uint32_t r = tok / pw;
  const std::uint32_t col = tok % pw;
  const float step = 1.0f / static_cast<float>(side);

  // Match `torch.bucketize(arange(L)/L, arange(1/side, 1.0, 1/side), right=True)` exactly
  const float fh = static_cast<float>(r) / static_cast<float>(ph);
  const float fw = static_cast<float>(col) / static_cast<float>(pw);
  int bh = min(static_cast<int>(side) - 1, static_cast<int>(fh * static_cast<float>(side)));
  while (bh + 1 < static_cast<int>(side) && static_cast<float>(bh + 1) * step <= fh) ++bh;
  while (bh > 0 && static_cast<float>(bh) * step > fh) --bh;
  int bw = min(static_cast<int>(side) - 1, static_cast<int>(fw * static_cast<float>(side)));
  while (bw + 1 < static_cast<int>(side) && static_cast<float>(bw + 1) * step <= fw) ++bw;
  while (bw > 0 && static_cast<float>(bw) * step > fw) --bw;

  const std::size_t pid = static_cast<std::size_t>(bh) * side + static_cast<std::size_t>(bw);
  const std::size_t hoff = static_cast<std::size_t>(tok) * hidden + c;
  h[hoff] = __float2bfloat16_rn(__bfloat162float(h[hoff]) +
                                __bfloat162float(pos_emb[pid * hidden + c]));
}

// ── 5d. Exact 2x2 Window Reorder (`[ph, pw, dim]` -> `[mh*mw, 4, dim]`) ─────
__global__ void omni_vit_window_2x2_reorder_kernel(const __nv_bfloat16* __restrict__ in,
                                                   __nv_bfloat16* __restrict__ out,
                                                   std::uint32_t ph, std::uint32_t pw,
                                                   std::uint32_t dim) {
  atlas_pdl_enter();
  const std::uint32_t mw = pw >> 1;
  const std::uint32_t n_win = (ph >> 1) * mw;
  const std::uint32_t w_idx = blockIdx.y;
  if (w_idx >= n_win) return;
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= dim) return;

  const std::uint32_t wr = w_idx / mw;
  const std::uint32_t wc = w_idx % mw;
  const std::size_t dst_base = static_cast<std::size_t>(w_idx) * 4u * dim;
  out[dst_base + 0u * dim + c] =
      in[(static_cast<std::size_t>(2u * wr + 0u) * pw + (2u * wc + 0u)) * dim + c];
  out[dst_base + 1u * dim + c] =
      in[(static_cast<std::size_t>(2u * wr + 0u) * pw + (2u * wc + 1u)) * dim + c];
  out[dst_base + 2u * dim + c] =
      in[(static_cast<std::size_t>(2u * wr + 1u) * pw + (2u * wc + 0u)) * dim + c];
  out[dst_base + 3u * dim + c] =
      in[(static_cast<std::size_t>(2u * wr + 1u) * pw + (2u * wc + 1u)) * dim + c];
}

// ── 5e. Exact 4-Token Window Self-Attention (`MiniCPMV4_7ViTWindowAttentionMerger`) ─
// Grid: (num_windows, n_heads, 1), Block: (128, 1, 1) -> 4 warps = 4 tokens in window!
// Supports any `hd <= 96` (SigLIP `hd = 72`).
__global__ void __launch_bounds__(128) omni_vit_window4_mha_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V, __nv_bfloat16* __restrict__ O, std::uint32_t num_windows,
    std::uint32_t n_heads, std::uint32_t hd, float scale) {
  atlas_pdl_enter();
  const std::uint32_t w = blockIdx.x;
  const std::uint32_t h = blockIdx.y;
  if (w >= num_windows || h >= n_heads) return;

  const std::uint32_t t = threadIdx.x >> 5;   // 0..3 (token inside 2x2 window)
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::size_t base = (static_cast<std::size_t>(w * 4u + t) * n_heads + h) * hd;

  __shared__ float sK[4][96];
  __shared__ float sV[4][96];

  float q0 = (lane < hd) ? __bfloat162float(Q[base + lane]) * scale : 0.0f;
  float q1 = (lane + 32u < hd) ? __bfloat162float(Q[base + lane + 32u]) * scale : 0.0f;
  float q2 = (lane + 64u < hd) ? __bfloat162float(Q[base + lane + 64u]) * scale : 0.0f;

  if (lane < hd) {
    sK[t][lane] = __bfloat162float(K[base + lane]);
    sV[t][lane] = __bfloat162float(V[base + lane]);
  }
  if (lane + 32u < hd) {
    sK[t][lane + 32u] = __bfloat162float(K[base + lane + 32u]);
    sV[t][lane + 32u] = __bfloat162float(V[base + lane + 32u]);
  }
  if (lane + 64u < hd) {
    sK[t][lane + 64u] = __bfloat162float(K[base + lane + 64u]);
    sV[t][lane + 64u] = __bfloat162float(V[base + lane + 64u]);
  }
  __syncthreads();

  float scores[4];
  float smax = -1e30f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float dot = 0.0f;
    if (lane < hd) dot = fmaf(q0, sK[j][lane], dot);
    if (lane + 32u < hd) dot = fmaf(q1, sK[j][lane + 32u], dot);
    if (lane + 64u < hd) dot = fmaf(q2, sK[j][lane + 64u], dot);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    scores[j] = dot;
    smax = fmaxf(smax, dot);
  }
  float p[4];
  float psum = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    p[j] = __expf(scores[j] - smax);
    psum += p[j];
  }
  const float inv_p = 1.0f / psum;
#pragma unroll
  for (int j = 0; j < 4; ++j) p[j] *= inv_p;

  if (lane < hd) {
    float o0 = p[0] * sV[0][lane] + p[1] * sV[1][lane] + p[2] * sV[2][lane] + p[3] * sV[3][lane];
    O[base + lane] = __float2bfloat16_rn(o0);
  }
  if (lane + 32u < hd) {
    float o1 = p[0] * sV[0][lane + 32u] + p[1] * sV[1][lane + 32u] + p[2] * sV[2][lane + 32u] +
               p[3] * sV[3][lane + 32u];
    O[base + lane + 32u] = __float2bfloat16_rn(o1);
  }
  if (lane + 64u < hd) {
    float o2 = p[0] * sV[0][lane + 64u] + p[1] * sV[1][lane + 64u] + p[2] * sV[2][lane + 64u] +
               p[3] * sV[3][lane + 64u];
    O[base + lane + 64u] = __float2bfloat16_rn(o2);
  }
}

// ── 5f. Fused `out[w, c] = x[w, c] + bias[c] + mean_4(win_resid[4*w..4*w+3, c])` ─
__global__ void omni_vit_window4_mean_add_kernel(const __nv_bfloat16* __restrict__ x,
                                                 const __nv_bfloat16* __restrict__ bias,
                                                 const __nv_bfloat16* __restrict__ win_resid,
                                                 __nv_bfloat16* __restrict__ out,
                                                 std::uint32_t num_windows, std::uint32_t dim) {
  atlas_pdl_enter();
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t w = blockIdx.y;
  if (c >= dim || w >= num_windows) return;
  const std::size_t w4 = static_cast<std::size_t>(w) * 4u * dim + c;
  const float mean_r = 0.25f * (__bfloat162float(win_resid[w4 + 0u * dim]) +
                                __bfloat162float(win_resid[w4 + 1u * dim]) +
                                __bfloat162float(win_resid[w4 + 2u * dim]) +
                                __bfloat162float(win_resid[w4 + 3u * dim]));
  const float xv = __bfloat162float(x[static_cast<std::size_t>(w) * dim + c]);
  const float bv = (bias != nullptr) ? __bfloat162float(bias[c]) : 0.0f;
  out[static_cast<std::size_t>(w) * dim + c] = __float2bfloat16_rn(xv + bv + mean_r);
}

// ── 6. Warp-Tiled FlashAttention-2 (HD=64 Whisper/TTS & HD=72 SigLIP) ───────
// 4 warps (128 threads) per CTA: each warp owns 1 Q token, sharing a 16-row SMEM K/V tile
// across all 4 warps -> 4x lower KV bandwidth, ZERO __syncthreads inside dot/softmax!
// Supports:
//   - `causal == true`: TTS causal attention (`k <= (kv_len - q_len) + qr`)
//   - `chunk_size > 0`: Whisper offline 1.0s causal chunk mask (`k < ((qr/chunk)+1)*chunk`)
//   - both false/0    : Full bidirectional Vision & streaming Whisper!
constexpr std::uint32_t kOmniKvTile = 16u;

__global__ void __launch_bounds__(128) omni_full_mha_bf16_tiled_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V, __nv_bfloat16* __restrict__ O, std::uint32_t q_len,
    std::uint32_t kv_len, std::uint32_t n_heads, std::uint32_t hd, float scale, bool causal,
    std::uint32_t chunk_size) {
  atlas_pdl_enter();
  const std::uint32_t q_base = blockIdx.x * 4u;
  const std::uint32_t h = blockIdx.y;
  if (q_base >= q_len || h >= n_heads) return;

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t qr = q_base + warp;
  const bool valid_q = (qr < q_len);

  const std::uint32_t d0 = lane;
  const std::uint32_t d1 = lane + 32u;
  const std::uint32_t d2 = lane + 64u;
  const bool v0 = (d0 < hd);
  const bool v1 = (d1 < hd);
  const bool v2 = (d2 < hd);

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
  const std::size_t q_off = (static_cast<std::size_t>(qr) * n_heads + h) * hd;
  if (valid_q) {
    if (v0) q0 = __bfloat162float(Q[q_off + d0]) * scale;
    if (v1) q1 = __bfloat162float(Q[q_off + d1]) * scale;
    if (v2) q2 = __bfloat162float(Q[q_off + d2]) * scale;
  }

  auto compute_k_limit = [&](std::uint32_t row) -> std::uint32_t {
    if (causal) {
      return min(kv_len, (kv_len >= q_len ? (kv_len - q_len) : 0u) + row + 1u);
    }
    if (chunk_size > 0u) {
      return min(kv_len, ((row / chunk_size) + 1u) * chunk_size);
    }
    return kv_len;
  };
  const std::uint32_t my_k_lim = valid_q ? compute_k_limit(qr) : 0u;
  const std::uint32_t cta_k_lim = compute_k_limit(min(q_len - 1u, q_base + 3u));

  __shared__ __nv_bfloat16 sK[kOmniKvTile][96];
  __shared__ __nv_bfloat16 sV[kOmniKvTile][96];

  float m = -1e30f;
  float l = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;

  for (std::uint32_t kb = 0u; kb < cta_k_lim; kb += kOmniKvTile) {
    const std::uint32_t tcnt = min(kOmniKvTile, cta_k_lim - kb);
    // 4 warps cooperatively load `tcnt` K & V rows (4 rows per warp)
    for (std::uint32_t tk = warp; tk < tcnt; tk += 4u) {
      const std::size_t kv_off = (static_cast<std::size_t>(kb + tk) * n_heads + h) * hd;
      if (v0) {
        sK[tk][d0] = K[kv_off + d0];
        sV[tk][d0] = V[kv_off + d0];
      }
      if (v1) {
        sK[tk][d1] = K[kv_off + d1];
        sV[tk][d1] = V[kv_off + d1];
      }
      if (v2) {
        sK[tk][d2] = K[kv_off + d2];
        sV[tk][d2] = V[kv_off + d2];
      }
    }
    __syncthreads();

    if (valid_q && kb < my_k_lim) {
      const std::uint32_t row_tcnt = min(tcnt, my_k_lim - kb);
      for (std::uint32_t tk = 0u; tk < row_tcnt; ++tk) {
        float dot = 0.0f;
        if (v0) dot = fmaf(q0, __bfloat162float(sK[tk][d0]), dot);
        if (v1) dot = fmaf(q1, __bfloat162float(sK[tk][d1]), dot);
        if (v2) dot = fmaf(q2, __bfloat162float(sK[tk][d2]), dot);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);

        const float m_new = fmaxf(m, dot);
        const float e_old = (m > -1e29f) ? __expf(m - m_new) : 0.0f;
        const float p = __expf(dot - m_new);
        l = l * e_old + p;
        m = m_new;

        if (v0) acc0 = fmaf(acc0, e_old, p * __bfloat162float(sV[tk][d0]));
        if (v1) acc1 = fmaf(acc1, e_old, p * __bfloat162float(sV[tk][d1]));
        if (v2) acc2 = fmaf(acc2, e_old, p * __bfloat162float(sV[tk][d2]));
      }
    }
    __syncthreads();
  }

  if (valid_q) {
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    if (v0) O[q_off + d0] = __float2bfloat16_rn(acc0 * inv_l);
    if (v1) O[q_off + d1] = __float2bfloat16_rn(acc1 * inv_l);
    if (v2) O[q_off + d2] = __float2bfloat16_rn(acc2 * inv_l);
  }
}

// ── 7. AvgPool1d (stride = kernel = step, e.g. 5) ───────────────────────────
__global__ void omni_avg_pool1d_bf16_kernel(const __nv_bfloat16* __restrict__ in,
                                            __nv_bfloat16* __restrict__ out, std::uint32_t t_out,
                                            std::uint32_t dim, std::uint32_t step) {
  atlas_pdl_enter();
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t ot = blockIdx.y;
  if (c >= dim || ot >= t_out) return;
  float sum = 0.0f;
  const std::uint32_t t0 = ot * step;
  for (std::uint32_t k = 0u; k < step; ++k) {
    sum += __bfloat162float(in[static_cast<std::size_t>(t0 + k) * dim + c]);
  }
  out[static_cast<std::size_t>(ot) * dim + c] =
      __float2bfloat16_rn(sum / static_cast<float>(step));
}

// ── 8. 2x2 Spatial Merge (`[h, w, dim]` -> `[(h/2)*(w/2), 4*dim]`) ──────────
__global__ void omni_spatial_merge_2x2_bf16_kernel(const __nv_bfloat16* __restrict__ in,
                                                   __nv_bfloat16* __restrict__ out,
                                                   std::uint32_t h, std::uint32_t w,
                                                   std::uint32_t dim) {
  atlas_pdl_enter();
  const std::uint32_t mh = h >> 1;
  const std::uint32_t mw = w >> 1;
  const std::uint32_t out_tok = blockIdx.y;
  if (out_tok >= mh * mw) return;
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= dim) return;

  const std::uint32_t r = out_tok / mw;
  const std::uint32_t col = out_tok % mw;
  const std::size_t dst_base = static_cast<std::size_t>(out_tok) * (4u * dim);
  out[dst_base + 0u * dim + c] =
      in[(static_cast<std::size_t>(2u * r + 0u) * w + (2u * col + 0u)) * dim + c];
  out[dst_base + 1u * dim + c] =
      in[(static_cast<std::size_t>(2u * r + 0u) * w + (2u * col + 1u)) * dim + c];
  out[dst_base + 2u * dim + c] =
      in[(static_cast<std::size_t>(2u * r + 1u) * w + (2u * col + 0u)) * dim + c];
  out[dst_base + 3u * dim + c] =
      in[(static_cast<std::size_t>(2u * r + 1u) * w + (2u * col + 1u)) * dim + c];
}

// ── 9. Plain RMSNorm (`x * inv_rms * w`, NO +1 offset; for Llama TTS & DSpark) ─
__global__ void omni_rms_norm_plain_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                                const __nv_bfloat16* __restrict__ w,
                                                __nv_bfloat16* __restrict__ out, std::uint32_t dim,
                                                float eps) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;
  const __nv_bfloat16* xr = x + static_cast<std::size_t>(r) * dim;
  __nv_bfloat16* yr = out + static_cast<std::size_t>(r) * dim;

  float sq = 0.0f;
  for (std::uint32_t c = tid; c < dim; c += blockDim.x) {
    const float v = __bfloat162float(xr[c]);
    sq += v * v;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
  }
  __shared__ float s_red[8];
  __shared__ float s_inv;
  if (lane == 0u) s_red[warp] = sq;
  __syncthreads();
  if (tid == 0u) {
    float tot = 0.0f;
    for (int k = 0; k < 8; ++k) tot += s_red[k];
    s_inv = rsqrtf(tot / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
  for (std::uint32_t c = tid; c < dim; c += blockDim.x) {
    yr[c] = __float2bfloat16_rn(__bfloat162float(xr[c]) * inv * __bfloat162float(w[c]));
  }
}

// ── 10. L2 Row Norm (`x[r] /= max(||x[r]||_2, 1e-12)`) ──────────────────────
__global__ void omni_l2_norm_rows_bf16_kernel(__nv_bfloat16* __restrict__ x, std::uint32_t dim) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;
  __nv_bfloat16* xr = x + static_cast<std::size_t>(r) * dim;

  float sq = 0.0f;
  for (std::uint32_t c = tid; c < dim; c += blockDim.x) {
    const float v = __bfloat162float(xr[c]);
    sq += v * v;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
  }
  __shared__ float s_red[8];
  __shared__ float s_inv;
  if (lane == 0u) s_red[warp] = sq;
  __syncthreads();
  if (tid == 0u) {
    float tot = 0.0f;
    for (int k = 0; k < 8; ++k) tot += s_red[k];
    s_inv = 1.0f / fmaxf(sqrtf(tot), 1e-12f);
  }
  __syncthreads();
  const float inv = s_inv;
  for (std::uint32_t c = tid; c < dim; c += blockDim.x) {
    xr[c] = __float2bfloat16_rn(__bfloat162float(xr[c]) * inv);
  }
}

// ── 11. Standard Llama NeoX RoPE (`hd=64` for MiniCPMTTS) ───────────────────
__global__ void omni_llama_rope_bf16_kernel(__nv_bfloat16* __restrict__ q,
                                            __nv_bfloat16* __restrict__ k,
                                            std::uint32_t start_pos, std::uint32_t rows,
                                            std::uint32_t nq, std::uint32_t nkv, std::uint32_t hd,
                                            float theta) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t j = threadIdx.x;
  const std::uint32_t half = hd >> 1;
  if (r >= rows || j >= half) return;

  const float pos = static_cast<float>(start_pos + r);
  const float freq =
      static_cast<float>(1.0 / pow(static_cast<double>(theta),
                                   2.0 * static_cast<double>(j) / static_cast<double>(hd)));
  float sv, cv;
  sincosf(pos * freq, &sv, &cv);

  if (h < nq && q != nullptr) {
    __nv_bfloat16* p = q + (static_cast<std::size_t>(r) * nq + h) * hd;
    const float x0 = __bfloat162float(p[j]);
    const float x1 = __bfloat162float(p[j + half]);
    p[j] = __float2bfloat16_rn(x0 * cv - x1 * sv);
    p[j + half] = __float2bfloat16_rn(x1 * cv + x0 * sv);
  }
  if (h < nkv && k != nullptr) {
    __nv_bfloat16* p = k + (static_cast<std::size_t>(r) * nkv + h) * hd;
    const float x0 = __bfloat162float(p[j]);
    const float x1 = __bfloat162float(p[j + half]);
    p[j] = __float2bfloat16_rn(x0 * cv - x1 * sv);
    p[j + half] = __float2bfloat16_rn(x1 * cv + x0 * sv);
  }
}

// ── 12. SwiGLU (`silu(gate) * up`) ──────────────────────────────────────────
__global__ void omni_swiglu_bf16_kernel(const __nv_bfloat16* __restrict__ gate,
                                        const __nv_bfloat16* __restrict__ up,
                                        __nv_bfloat16* __restrict__ out,
                                        std::uint32_t total_elems) {
  atlas_pdl_enter();
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total_elems) return;
  const float g = __bfloat162float(gate[i]);
  const float u = __bfloat162float(up[i]);
  out[i] = __float2bfloat16_rn((g / (1.0f + __expf(-g))) * u);
}

// ── 13. CUDA-Graph-Safe TTS K=1 RoPE + KV Cache Scatter ─────────────────────
__global__ void omni_tts_decode_rope_cache_kernel(__nv_bfloat16* __restrict__ q,
                                                  const __nv_bfloat16* __restrict__ k_in,
                                                  const __nv_bfloat16* __restrict__ v_in,
                                                  __nv_bfloat16* __restrict__ k_cache,
                                                  __nv_bfloat16* __restrict__ v_cache,
                                                  const std::uint32_t* __restrict__ d_pos,
                                                  std::uint32_t n_heads, std::uint32_t hd,
                                                  float theta) {
  atlas_pdl_enter();
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t j = threadIdx.x;
  const std::uint32_t half = hd >> 1;
  if (h >= n_heads || j >= half) return;

  const std::uint32_t pos = *d_pos;
  const float freq =
      static_cast<float>(1.0 / pow(static_cast<double>(theta),
                                   2.0 * static_cast<double>(j) / static_cast<double>(hd)));
  float sv, cv;
  sincosf(static_cast<float>(pos) * freq, &sv, &cv);

  const std::size_t in_off = static_cast<std::size_t>(h) * hd;
  const std::size_t cache_off = (static_cast<std::size_t>(pos) * n_heads + h) * hd;

  const float q0 = __bfloat162float(q[in_off + j]);
  const float q1 = __bfloat162float(q[in_off + j + half]);
  q[in_off + j] = __float2bfloat16_rn(q0 * cv - q1 * sv);
  q[in_off + j + half] = __float2bfloat16_rn(q1 * cv + q0 * sv);

  const float k0 = __bfloat162float(k_in[in_off + j]);
  const float k1 = __bfloat162float(k_in[in_off + j + half]);
  k_cache[cache_off + j] = __float2bfloat16_rn(k0 * cv - k1 * sv);
  k_cache[cache_off + j + half] = __float2bfloat16_rn(k1 * cv + k0 * sv);

  v_cache[cache_off + j] = v_in[in_off + j];
  v_cache[cache_off + j + half] = v_in[in_off + j + half];
}

// ── 14. CUDA-Graph-Safe TTS K=1 Multi-Warp Decode Attention (`hd = 64`) ─────
// Grid: (n_heads=12, 1, 1), Block: (128, 1, 1) -> 4 warps split `[0..kv_len)` and reduce in SMEM!
__global__ void __launch_bounds__(128) omni_tts_decode_mha_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache, __nv_bfloat16* __restrict__ O,
    const std::uint32_t* __restrict__ d_pos, std::uint32_t n_heads, std::uint32_t hd, float scale) {
  atlas_pdl_enter();
  const std::uint32_t h = blockIdx.x;
  if (h >= n_heads) return;
  const std::uint32_t warp = threadIdx.x >> 5;  // 0..3
  const std::uint32_t lane = threadIdx.x & 31u; // 0..31 -> 2 dims per lane = 64
  const std::uint32_t kv_len = *d_pos + 1u;

  const std::size_t q_off = static_cast<std::size_t>(h) * hd;
  const float q0 = (lane < hd) ? __bfloat162float(Q[q_off + lane]) * scale : 0.0f;
  const float q1 = (lane + 32u < hd) ? __bfloat162float(Q[q_off + lane + 32u]) * scale : 0.0f;

  float m = -1e30f;
  float l = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f;

  for (std::uint32_t kt = warp; kt < kv_len; kt += 4u) {
    const std::size_t kv_off = (static_cast<std::size_t>(kt) * n_heads + h) * hd;
    float dot = 0.0f;
    if (lane < hd) dot = fmaf(q0, __bfloat162float(K_cache[kv_off + lane]), dot);
    if (lane + 32u < hd) dot = fmaf(q1, __bfloat162float(K_cache[kv_off + lane + 32u]), dot);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    const float m_new = fmaxf(m, dot);
    const float e_old = (m > -1e29f) ? __expf(m - m_new) : 0.0f;
    const float p = __expf(dot - m_new);
    l = l * e_old + p;
    m = m_new;
    if (lane < hd) acc0 = fmaf(acc0, e_old, p * __bfloat162float(V_cache[kv_off + lane]));
    if (lane + 32u < hd) acc1 = fmaf(acc1, e_old, p * __bfloat162float(V_cache[kv_off + lane + 32u]));
  }

  __shared__ float sm_m[4];
  __shared__ float sm_l[4];
  __shared__ float sm_o[4][64];
  if (lane == 0u) {
    sm_m[warp] = m;
    sm_l[warp] = l;
  }
  if (lane < hd) sm_o[warp][lane] = acc0;
  if (lane + 32u < hd) sm_o[warp][lane + 32u] = acc1;
  __syncthreads();

  if (warp == 0u) {
    const float gm = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float gl = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (sm_l[w] > 0.0f) {
        const float wt = __expf(sm_m[w] - gm);
        gl += sm_l[w] * wt;
        if (lane < hd) o0 += sm_o[w][lane] * wt;
        if (lane + 32u < hd) o1 += sm_o[w][lane + 32u] * wt;
      }
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    if (lane < hd) O[q_off + lane] = __float2bfloat16_rn(o0 * inv_l);
    if (lane + 32u < hd) O[q_off + lane + 32u] = __float2bfloat16_rn(o1 * inv_l);
  }
}

// ── 15. Single-CTA GPU Argmax over BF16 logits (for CUDA-graphed TTS) ───────
__global__ void omni_argmax_bf16_u32_kernel(const __nv_bfloat16* __restrict__ logits,
                                            std::uint32_t* __restrict__ out_tok,
                                            std::uint32_t vocab_size) {
  atlas_pdl_enter();
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;

  float bv = -FLT_MAX;
  std::uint32_t bi = 0u;
  for (std::uint32_t i = tid; i < vocab_size; i += blockDim.x) {
    const float v = __bfloat162float(logits[i]);
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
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
  __shared__ float sv[8];
  __shared__ std::uint32_t si[8];
  if (lane == 0u) {
    sv[warp] = bv;
    si[warp] = bi;
  }
  __syncthreads();
  if (tid == 0u) {
    float mv = -FLT_MAX;
    std::uint32_t mi = 0u;
    for (int w = 0; w < 8; ++w) {
      if (sv[w] > mv || (sv[w] == mv && si[w] < mi)) {
        mv = sv[w];
        mi = si[w];
      }
    }
    *out_tok = mi;
  }
}

}  // namespace

void launch_layer_norm_bf16(const void* x_bf16, const void* w_bf16, const void* b_bf16,
                            void* out_bf16, std::uint32_t rows, std::uint32_t dim, float eps,
                            void* stream) {
  if (rows == 0u || dim == 0u) return;
  launch_pdl(omni_layer_norm_bf16_kernel, dim3(rows, 1u, 1u), dim3(256u, 1u, 1u), 0u,
             static_cast<cudaStream_t>(stream), static_cast<const __nv_bfloat16*>(x_bf16),
             static_cast<const __nv_bfloat16*>(w_bf16), static_cast<const __nv_bfloat16*>(b_bf16),
             static_cast<__nv_bfloat16*>(out_bf16), dim, eps);
}

void launch_bias_add_inplace_bf16(void* x_bf16, const void* bias_bf16, std::uint32_t rows,
                                  std::uint32_t dim, void* stream) {
  if (rows == 0u || dim == 0u || bias_bf16 == nullptr) return;
  auto s = static_cast<cudaStream_t>(stream);
  if ((dim & 7u) == 0u && (reinterpret_cast<std::uintptr_t>(x_bf16) & 15u) == 0u &&
      (reinterpret_cast<std::uintptr_t>(bias_bf16) & 15u) == 0u) {
    const std::uint32_t dim8 = dim >> 3;
    const std::size_t total8 = static_cast<std::size_t>(rows) * dim8;
    launch_pdl(omni_bias_add_inplace_vec8_kernel, dim3(static_cast<unsigned>((total8 + 255u) / 256u)),
               dim3(256u), 0u, s, static_cast<__nv_bfloat16*>(x_bf16),
               static_cast<const __nv_bfloat16*>(bias_bf16), rows, dim8);
  } else {
    const std::size_t total = static_cast<std::size_t>(rows) * dim;
    launch_pdl(omni_bias_add_inplace_scalar_kernel,
               dim3(static_cast<unsigned>((total + 255u) / 256u)), dim3(256u), 0u, s,
               static_cast<__nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(bias_bf16),
               rows, dim);
  }
}

void launch_bias_gelu_bf16(void* x_bf16, const void* bias_bf16, std::uint32_t rows,
                           std::uint32_t dim, bool tanh_approx, void* stream) {
  const std::size_t total = static_cast<std::size_t>(rows) * dim;
  if (total == 0u) return;
  launch_pdl(omni_bias_gelu_bf16_kernel, dim3(static_cast<unsigned>((total + 255u) / 256u)),
             dim3(256u), 0u, static_cast<cudaStream_t>(stream), static_cast<__nv_bfloat16*>(x_bf16),
             static_cast<const __nv_bfloat16*>(bias_bf16), rows, dim, tanh_approx);
}

void launch_bias_relu_bf16(void* x_bf16, const void* bias_bf16, std::uint32_t rows,
                           std::uint32_t dim, void* stream) {
  const std::size_t total = static_cast<std::size_t>(rows) * dim;
  if (total == 0u) return;
  launch_pdl(omni_bias_relu_bf16_kernel, dim3(static_cast<unsigned>((total + 255u) / 256u)),
             dim3(256u), 0u, static_cast<cudaStream_t>(stream), static_cast<__nv_bfloat16*>(x_bf16),
             static_cast<const __nv_bfloat16*>(bias_bf16), rows, dim);
}

void launch_bias_add_residual_bf16(const void* x_bf16, const void* bias_bf16, void* resid_bf16,
                                   std::uint32_t rows, std::uint32_t dim, void* stream) {
  const std::size_t total = static_cast<std::size_t>(rows) * dim;
  if (total == 0u) return;
  launch_pdl(omni_bias_add_residual_bf16_kernel, dim3(static_cast<unsigned>((total + 255u) / 256u)),
             dim3(256u), 0u, static_cast<cudaStream_t>(stream),
             static_cast<const __nv_bfloat16*>(x_bf16),
             static_cast<const __nv_bfloat16*>(bias_bf16), static_cast<__nv_bfloat16*>(resid_bf16),
             rows, dim);
}

void launch_whisper_conv1d_gelu(const void* in_bf16, const void* w_bf16, const void* b_bf16,
                                void* out_bf16, std::uint32_t c_in, std::uint32_t c_out,
                                std::uint32_t t_in, std::uint32_t stride, void* stream) {
  if (t_in == 0u || c_out == 0u) return;
  const std::uint32_t t_out = (t_in + stride - 1u) / stride;
  launch_pdl(omni_whisper_conv1d_gelu_kernel, dim3(t_out, c_out, 1u), dim3(128u, 1u, 1u), 0u,
             static_cast<cudaStream_t>(stream), static_cast<const __nv_bfloat16*>(in_bf16),
             static_cast<const __nv_bfloat16*>(w_bf16), static_cast<const __nv_bfloat16*>(b_bf16),
             static_cast<__nv_bfloat16*>(out_bf16), c_in, c_out, t_in, t_out, stride);
}

void launch_whisper_transpose_pos_add_bf16(const void* conv2_bf16, const void* embed_pos_bf16,
                                           void* out_bf16, std::uint32_t t_enc,
                                           std::uint32_t d_model, std::uint32_t past_frames,
                                           std::uint32_t max_pos, void* stream) {
  if (t_enc == 0u || d_model == 0u) return;
  launch_pdl(omni_whisper_transpose_pos_add_kernel, dim3((d_model + 255u) / 256u, t_enc, 1u),
             dim3(256u), 0u, static_cast<cudaStream_t>(stream),
             static_cast<const __nv_bfloat16*>(conv2_bf16),
             static_cast<const __nv_bfloat16*>(embed_pos_bf16),
             static_cast<__nv_bfloat16*>(out_bf16), t_enc, d_model, past_frames, max_pos);
}

void launch_siglip_nearest_pos_embed_add_bf16(void* h_bf16, const void* pos_emb_bf16,
                                              std::uint32_t ph, std::uint32_t pw,
                                              std::uint32_t hidden, std::uint32_t side,
                                              void* stream) {
  if (ph == 0u || pw == 0u || hidden == 0u) return;
  launch_pdl(omni_siglip_nearest_pos_embed_add_kernel, dim3((hidden + 255u) / 256u, ph * pw, 1u),
             dim3(256u), 0u, static_cast<cudaStream_t>(stream), static_cast<__nv_bfloat16*>(h_bf16),
             static_cast<const __nv_bfloat16*>(pos_emb_bf16), ph, pw, hidden, side);
}

void launch_vit_window_2x2_reorder_bf16(const void* in_bf16, void* out_bf16, std::uint32_t ph,
                                        std::uint32_t pw, std::uint32_t dim, void* stream) {
  const std::uint32_t n_win = (ph >> 1) * (pw >> 1);
  if (n_win == 0u || dim == 0u) return;
  launch_pdl(omni_vit_window_2x2_reorder_kernel, dim3((dim + 255u) / 256u, n_win, 1u), dim3(256u),
             0u, static_cast<cudaStream_t>(stream), static_cast<const __nv_bfloat16*>(in_bf16),
             static_cast<__nv_bfloat16*>(out_bf16), ph, pw, dim);
}

void launch_vit_window4_mha_bf16(const void* q_bf16, const void* k_bf16, const void* v_bf16,
                                 void* out_bf16, std::uint32_t num_windows, std::uint32_t n_heads,
                                 std::uint32_t hd, void* stream) {
  if (num_windows == 0u || n_heads == 0u) return;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  launch_pdl(omni_vit_window4_mha_bf16_kernel, dim3(num_windows, n_heads, 1u), dim3(128u, 1u, 1u),
             0u, static_cast<cudaStream_t>(stream), static_cast<const __nv_bfloat16*>(q_bf16),
             static_cast<const __nv_bfloat16*>(k_bf16), static_cast<const __nv_bfloat16*>(v_bf16),
             static_cast<__nv_bfloat16*>(out_bf16), num_windows, n_heads, hd, scale);
}

void launch_vit_window4_mean_add_bf16(const void* x_bf16, const void* bias_bf16,
                                      const void* win_resid_bf16, void* out_bf16,
                                      std::uint32_t num_windows, std::uint32_t dim, void* stream) {
  if (num_windows == 0u || dim == 0u) return;
  launch_pdl(omni_vit_window4_mean_add_kernel, dim3((dim + 255u) / 256u, num_windows, 1u),
             dim3(256u), 0u, static_cast<cudaStream_t>(stream),
             static_cast<const __nv_bfloat16*>(x_bf16),
             static_cast<const __nv_bfloat16*>(bias_bf16),
             static_cast<const __nv_bfloat16*>(win_resid_bf16),
             static_cast<__nv_bfloat16*>(out_bf16), num_windows, dim);
}

void launch_full_mha_bf16(const void* q_bf16, const void* k_bf16, const void* v_bf16,
                          void* out_bf16, std::uint32_t q_len, std::uint32_t kv_len,
                          std::uint32_t n_heads, std::uint32_t hd, bool causal, void* stream,
                          std::uint32_t chunk_size) {
  if (q_len == 0u || kv_len == 0u) return;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  launch_pdl(omni_full_mha_bf16_tiled_kernel, dim3((q_len + 3u) / 4u, n_heads, 1u),
             dim3(128u, 1u, 1u), 0u, static_cast<cudaStream_t>(stream),
             static_cast<const __nv_bfloat16*>(q_bf16), static_cast<const __nv_bfloat16*>(k_bf16),
             static_cast<const __nv_bfloat16*>(v_bf16), static_cast<__nv_bfloat16*>(out_bf16),
             q_len, kv_len, n_heads, hd, scale, causal, chunk_size);
}

void launch_avg_pool1d_bf16(const void* in_bf16, void* out_bf16, std::uint32_t t_in,
                            std::uint32_t dim, std::uint32_t step, void* stream) {
  if (step == 0u || t_in < step) return;
  const std::uint32_t t_out = t_in / step;
  launch_pdl(omni_avg_pool1d_bf16_kernel, dim3((dim + 255u) / 256u, t_out, 1u), dim3(256u), 0u,
             static_cast<cudaStream_t>(stream), static_cast<const __nv_bfloat16*>(in_bf16),
             static_cast<__nv_bfloat16*>(out_bf16), t_out, dim, step);
}

void launch_spatial_merge_2x2_bf16(const void* in_bf16, void* out_bf16, std::uint32_t h,
                                   std::uint32_t w, std::uint32_t dim, void* stream) {
  const std::uint32_t mh = h >> 1;
  const std::uint32_t mw = w >> 1;
  if (mh == 0u || mw == 0u) return;
  launch_pdl(omni_spatial_merge_2x2_bf16_kernel, dim3((dim + 255u) / 256u, mh * mw, 1u), dim3(256u),
             0u, static_cast<cudaStream_t>(stream), static_cast<const __nv_bfloat16*>(in_bf16),
             static_cast<__nv_bfloat16*>(out_bf16), h, w, dim);
}

void launch_rms_norm_plain_bf16(const void* x_bf16, const void* w_bf16, void* out_bf16,
                                std::uint32_t rows, std::uint32_t dim, float eps, void* stream) {
  if (rows == 0u || dim == 0u) return;
  launch_pdl(omni_rms_norm_plain_bf16_kernel, dim3(rows, 1u, 1u), dim3(256u, 1u, 1u), 0u,
             static_cast<cudaStream_t>(stream), static_cast<const __nv_bfloat16*>(x_bf16),
             static_cast<const __nv_bfloat16*>(w_bf16), static_cast<__nv_bfloat16*>(out_bf16), dim,
             eps);
}

void launch_l2_norm_rows_bf16(void* x_bf16, std::uint32_t rows, std::uint32_t dim, void* stream) {
  if (rows == 0u || dim == 0u) return;
  launch_pdl(omni_l2_norm_rows_bf16_kernel, dim3(rows, 1u, 1u), dim3(256u, 1u, 1u), 0u,
             static_cast<cudaStream_t>(stream), static_cast<__nv_bfloat16*>(x_bf16), dim);
}

void launch_llama_rope_bf16(void* q_bf16, void* k_bf16, std::uint32_t start_pos,
                            std::uint32_t rows, std::uint32_t nq, std::uint32_t nkv,
                            std::uint32_t hd, float theta, void* stream) {
  if (rows == 0u) return;
  const std::uint32_t max_h = std::max(nq, nkv);
  launch_pdl(omni_llama_rope_bf16_kernel, dim3(max_h, rows, 1u), dim3(hd >> 1, 1u, 1u), 0u,
             static_cast<cudaStream_t>(stream), static_cast<__nv_bfloat16*>(q_bf16),
             static_cast<__nv_bfloat16*>(k_bf16), start_pos, rows, nq, nkv, hd, theta);
}

void launch_swiglu_bf16(const void* gate_bf16, const void* up_bf16, void* out_bf16,
                        std::uint32_t total_elems, void* stream) {
  if (total_elems == 0u) return;
  launch_pdl(omni_swiglu_bf16_kernel, dim3((total_elems + 255u) / 256u), dim3(256u), 0u,
             static_cast<cudaStream_t>(stream), static_cast<const __nv_bfloat16*>(gate_bf16),
             static_cast<const __nv_bfloat16*>(up_bf16), static_cast<__nv_bfloat16*>(out_bf16),
             total_elems);
}

void launch_tts_decode_rope_cache_bf16(void* q_bf16, const void* k_in_bf16, const void* v_in_bf16,
                                       void* k_cache_bf16, void* v_cache_bf16,
                                       const std::uint32_t* d_pos, std::uint32_t n_heads,
                                       std::uint32_t hd, float theta, void* stream) {
  launch_pdl(omni_tts_decode_rope_cache_kernel, dim3(n_heads, 1u, 1u), dim3(hd >> 1, 1u, 1u), 0u,
             static_cast<cudaStream_t>(stream), static_cast<__nv_bfloat16*>(q_bf16),
             static_cast<const __nv_bfloat16*>(k_in_bf16),
             static_cast<const __nv_bfloat16*>(v_in_bf16),
             static_cast<__nv_bfloat16*>(k_cache_bf16), static_cast<__nv_bfloat16*>(v_cache_bf16),
             d_pos, n_heads, hd, theta);
}

void launch_tts_decode_mha_bf16(const void* q_bf16, const void* k_cache_bf16,
                                const void* v_cache_bf16, void* out_bf16,
                                const std::uint32_t* d_pos, std::uint32_t n_heads,
                                std::uint32_t hd, void* stream) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  launch_pdl(omni_tts_decode_mha_bf16_kernel, dim3(n_heads, 1u, 1u), dim3(128u, 1u, 1u), 0u,
             static_cast<cudaStream_t>(stream), static_cast<const __nv_bfloat16*>(q_bf16),
             static_cast<const __nv_bfloat16*>(k_cache_bf16),
             static_cast<const __nv_bfloat16*>(v_cache_bf16),
             static_cast<__nv_bfloat16*>(out_bf16), d_pos, n_heads, hd, scale);
}

void launch_argmax_bf16_u32(const void* logits_bf16, std::uint32_t* d_out_tok,
                            std::uint32_t vocab_size, void* stream) {
  if (vocab_size == 0u) return;
  launch_pdl(omni_argmax_bf16_u32_kernel, dim3(1u), dim3(256u), 0u,
             static_cast<cudaStream_t>(stream), static_cast<const __nv_bfloat16*>(logits_bf16),
             d_out_tok, vocab_size);
}

}  // namespace glitter::minicpmo
