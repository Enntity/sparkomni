// SPDX-License-Identifier: Apache-2.0
#include "kernels_minicpmo.hpp"
#include "pdl_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cstdlib>
#include <cstring>

#ifndef C8_H
#define C8_H 2048u
#endif
#ifndef C8_I
#define C8_I 512u
#endif

// Symbol-scope Atlas MoE kernels so `libglitter_sparkle_minicpmo` never collides with
// `libglitter_sparkle_sparkqwen` when both are loaded into the same Glitter server.
#define moe_w4a4_quant_input minicpmo_moe_w4a4_quant_input
#define moe_w4a4_gate_up_silu minicpmo_moe_w4a4_gate_up_silu
#define moe_w4a4_gate_up_silu_tiled minicpmo_moe_w4a4_gate_up_silu_tiled
#define moe_w4a4_down minicpmo_moe_w4a4_down
#define moe_w4a4_down_tiled minicpmo_moe_w4a4_down_tiled
#define moe_w4a4_init_shared_out minicpmo_moe_w4a4_init_shared_out
#define moe_w4a4_down_scatter minicpmo_moe_w4a4_down_scatter
#define moe_q38_unpermute_blend minicpmo_moe_q38_unpermute_blend
#define qwen4exp_moe_c8_tc3_plan minicpmo_moe_c8_tc3_plan
#define qwen4exp_moe_c8_tc3 minicpmo_moe_c8_tc3
#define qwen4exp_moe_c8_tc3_nc minicpmo_moe_c8_tc3_nc
#define qwen4_moe_c8_tc3_plan128 minicpmo_moe_c8_tc3_plan128

#include "kernels/moe_prefill_w4a4.cu"
#include "kernels/moe_q38_unpermute_blend.cu"
#include "kernels/qwen4exp_moe_c8_tc3.cu"
#undef TC3_RMAX
#undef TC3_WS_DONE
#undef TC3_UMAX
#include "kernels/qwen4_moe_tc3_plan128.cu"

namespace glitter::minicpmo {
namespace {

// Fast 1-thread-per-expert register-resident exact Qwen3.5 MoE router for E <= 256 (`E == 256`):
//   1. Softmax over ALL `num_experts` (256) FIRST.
//   2. Pick top-K (8) with lower expert index breaking ties.
//   3. Normalize top-K weights by their sum (`norm_topk_prob = true`).
__global__ void __launch_bounds__(256) minicpmo_router_softmax_topk_kernel(
    const float* __restrict__ logits, std::uint32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights, std::uint32_t num_experts, std::uint32_t top_k) {
  atlas_pdl_enter();
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;
  const float* row = logits + static_cast<std::size_t>(t) * num_experts;

  __shared__ float s_red[8];
  __shared__ float s_red_sum[8];
  __shared__ float s_row_max;
  __shared__ float s_inv_sum;
  __shared__ float s_best_v[8];
  __shared__ std::uint32_t s_best_i[8];
  __shared__ std::uint32_t s_pick_id[16];
  __shared__ float s_pick_val[16];

  if (num_experts <= 256u) {
    // Fast register-resident path: each thread holds its own expert's logit/prob in a register!
    const bool valid = (tid < num_experts);
    const float raw = valid ? row[tid] : -FLT_MAX;

    float mx = raw;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0u) s_red[warp] = mx;
    __syncthreads();
    if (tid < 8u) {
      float v = s_red[tid];
      v = fmaxf(v, __shfl_xor_sync(0xFFu, v, 4));
      v = fmaxf(v, __shfl_xor_sync(0xFFu, v, 2));
      v = fmaxf(v, __shfl_xor_sync(0xFFu, v, 1));
      if (tid == 0u) s_row_max = v;
    }
    __syncthreads();
    const float row_max = s_row_max;

    float p = valid ? __expf(raw - row_max) : 0.0f;
    float sm = p;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor_sync(0xFFFFFFFFu, sm, off);
    if (lane == 0u) s_red_sum[warp] = sm;
    __syncthreads();
    if (tid < 8u) {
      float v = s_red_sum[tid];
      v += __shfl_xor_sync(0xFFu, v, 4);
      v += __shfl_xor_sync(0xFFu, v, 2);
      v += __shfl_xor_sync(0xFFu, v, 1);
      if (tid == 0u) s_inv_sum = (v > 0.0f) ? (1.0f / v) : 0.0f;
    }
    __syncthreads();
    p = valid ? (p * s_inv_sum) : -FLT_MAX;

    if (top_k <= 8u) {
      // Fast 1-sync warp-level top-K: each of the 8 warps extracts its own top-K in registers
      // (zero __syncthreads!), then warp 0 merges the 8*top_k <= 64 candidates in 1 pass!
      __shared__ float s_cand_v[64];
      __shared__ std::uint32_t s_cand_i[64];
      float my_p = p;
      for (std::uint32_t k = 0u; k < top_k; ++k) {
        float bv = my_p;
        std::uint32_t bi = tid;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
          const std::uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
          if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
          }
        }
        const std::uint32_t win_id = __shfl_sync(0xFFFFFFFFu, bi, 0);
        if (lane == 0u) {
          s_cand_v[warp * top_k + k] = bv;
          s_cand_i[warp * top_k + k] = win_id;
        }
        if (tid == win_id) my_p = -FLT_MAX;
      }
      __syncthreads();
      if (warp == 0u) {
        const std::uint32_t n_cand = 8u * top_k;
        float v0 = (lane < n_cand) ? s_cand_v[lane] : -FLT_MAX;
        std::uint32_t i0 = (lane < n_cand) ? s_cand_i[lane] : 0xFFFFFFFFu;
        float v1 = (lane + 32u < n_cand) ? s_cand_v[lane + 32u] : -FLT_MAX;
        std::uint32_t i1 = (lane + 32u < n_cand) ? s_cand_i[lane + 32u] : 0xFFFFFFFFu;
        float top_sum = 0.0f;
        for (std::uint32_t k = 0u; k < top_k; ++k) {
          float bv = v0;
          std::uint32_t bi = i0;
          if (v1 > bv || (v1 == bv && i1 < bi)) {
            bv = v1;
            bi = i1;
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
          const std::uint32_t win_id = __shfl_sync(0xFFFFFFFFu, bi, 0);
          const float win_v = __shfl_sync(0xFFFFFFFFu, bv, 0);
          if (lane == 0u) {
            s_pick_id[k] = win_id;
            s_pick_val[k] = win_v;
            top_sum += win_v;
          }
          if (i0 == win_id) v0 = -FLT_MAX;
          if (i1 == win_id) v1 = -FLT_MAX;
        }
        if (lane == 0u) {
          const float inv =
              (top_sum > 0.0f) ? (1.0f / top_sum) : (1.0f / static_cast<float>(top_k));
          const std::size_t out_off = static_cast<std::size_t>(t) * top_k;
          for (std::uint32_t k = 0u; k < top_k; ++k) {
            topk_ids[out_off + k] = s_pick_id[k];
            topk_weights[out_off + k] = s_pick_val[k] * inv;
          }
        }
      }
      return;
    }

    for (std::uint32_t k = 0u; k < top_k; ++k) {
      float bv = p;
      std::uint32_t bi = tid;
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
        s_best_v[warp] = bv;
        s_best_i[warp] = bi;
      }
      __syncthreads();
      if (tid == 0u) {
        float mv = -FLT_MAX;
        std::uint32_t mi = 0xFFFFFFFFu;
        for (int w = 0; w < 8; ++w) {
          if (s_best_v[w] > mv || (s_best_v[w] == mv && s_best_i[w] < mi)) {
            mv = s_best_v[w];
            mi = s_best_i[w];
          }
        }
        s_pick_id[k] = mi;
        s_pick_val[k] = mv;
      }
      __syncthreads();
      if (tid == s_pick_id[k]) p = -FLT_MAX;
    }

    if (tid == 0u) {
      float top_sum = 0.0f;
      for (std::uint32_t k = 0u; k < top_k; ++k) top_sum += s_pick_val[k];
      const float inv = (top_sum > 0.0f) ? (1.0f / top_sum) : (1.0f / static_cast<float>(top_k));
      const std::size_t out_off = static_cast<std::size_t>(t) * top_k;
      for (std::uint32_t k = 0u; k < top_k; ++k) {
        topk_ids[out_off + k] = s_pick_id[k];
        topk_weights[out_off + k] = s_pick_val[k] * inv;
      }
    }
    return;
  }

  // Generic fallback for > 256 experts
  __shared__ float s_probs[512];
  __shared__ float s_max;
  __shared__ float s_sum;
  float local_max = -FLT_MAX;
  for (std::uint32_t e = tid; e < num_experts; e += blockDim.x) local_max = fmaxf(local_max, row[e]);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFu, local_max, off));
  if (lane == 0u) s_red[warp] = local_max;
  __syncthreads();
  if (tid == 0u) {
    float mx = -FLT_MAX;
    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
    s_max = mx;
  }
  __syncthreads();
  const float mx = s_max;
  float local_sum = 0.0f;
  for (std::uint32_t e = tid; e < num_experts; e += blockDim.x) {
    const float pv = expf(row[e] - mx);
    s_probs[e] = pv;
    local_sum += pv;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_down_sync(0xFFFFFFFFu, local_sum, off);
  if (lane == 0u) s_red[warp] = local_sum;
  __syncthreads();
  if (tid == 0u) {
    float sm = 0.0f;
    for (int w = 0; w < 8; ++w) sm += s_red[w];
    s_sum = sm;
  }
  __syncthreads();
  const float inv_sum = (s_sum > 0.0f) ? (1.0f / s_sum) : 0.0f;
  for (std::uint32_t e = tid; e < num_experts; e += blockDim.x) s_probs[e] *= inv_sum;
  __syncthreads();
  for (std::uint32_t k = 0u; k < top_k; ++k) {
    float bv = -FLT_MAX;
    std::uint32_t bi = 0xFFFFFFFFu;
    for (std::uint32_t e = tid; e < num_experts; e += blockDim.x) {
      const float v = s_probs[e];
      if (v > bv || (v == bv && e < bi)) {
        bv = v;
        bi = e;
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
      s_best_v[warp] = bv;
      s_best_i[warp] = bi;
    }
    __syncthreads();
    if (tid == 0u) {
      float mv = -FLT_MAX;
      std::uint32_t mi = 0xFFFFFFFFu;
      for (int w = 0; w < 8; ++w) {
        if (s_best_v[w] > mv || (s_best_v[w] == mv && s_best_i[w] < mi)) {
          mv = s_best_v[w];
          mi = s_best_i[w];
        }
      }
      s_pick_id[k] = mi;
      s_pick_val[k] = mv;
      if (mi < num_experts) s_probs[mi] = -FLT_MAX;
    }
    __syncthreads();
  }
  if (tid == 0u) {
    float top_sum = 0.0f;
    for (std::uint32_t k = 0u; k < top_k; ++k) top_sum += s_pick_val[k];
    const float inv = (top_sum > 0.0f) ? (1.0f / top_sum) : (1.0f / static_cast<float>(top_k));
    const std::size_t out_off = static_cast<std::size_t>(t) * top_k;
    for (std::uint32_t k = 0u; k < top_k; ++k) {
      topk_ids[out_off + k] = s_pick_id[k];
      topk_weights[out_off + k] = s_pick_val[k] * inv;
    }
  }
}

__global__ void minicpmo_moe_count_sort_kernel(const std::uint32_t* __restrict__ topk_ids,
                                               int* __restrict__ expert_offsets,
                                               int* __restrict__ sorted_token_ids,
                                               int* __restrict__ token_to_perm,
                                               std::uint32_t* __restrict__ tile_desc_opt,
                                               std::uint32_t* __restrict__ tile_cnt_opt,
                                               std::uint32_t num_tokens, std::uint32_t num_experts,
                                               std::uint32_t top_k) {
  atlas_pdl_enter();
  __shared__ unsigned int s_cnt[512];
  __shared__ unsigned int s_cur[512];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t slots = num_tokens * top_k;
  for (std::uint32_t e = tid; e < num_experts; e += blockDim.x) {
    s_cnt[e] = 0u;
  }
  __syncthreads();

  for (std::uint32_t s = tid; s < slots; s += blockDim.x) {
    const std::uint32_t e = topk_ids[s];
    if (e < num_experts) atomicAdd(&s_cnt[e], 1u);
  }
  __syncthreads();

  if (tid == 0u) {
    unsigned int acc = 0u;
    for (std::uint32_t e = 0u; e < num_experts; ++e) {
      s_cur[e] = acc;
      expert_offsets[e] = static_cast<int>(acc);
      acc += s_cnt[e];
    }
    expert_offsets[num_experts] = static_cast<int>(acc);

    if (tile_desc_opt != nullptr && tile_cnt_opt != nullptr) {
      // Emit compact non-empty (expert, m0_tile) work descriptors:
      // multi-tile heavy experts FIRST (grouped by expert for L2 weight reuse & zero straggler),
      // then single-tile experts SECOND!
      std::uint32_t nt = 0u;
      for (std::uint32_t e = 0u; e < num_experts; ++e) {
        const std::uint32_t c = s_cnt[e];
        if (c > W4_BM) {
          const std::uint32_t t_e = (c + W4_BM - 1u) / W4_BM;
          for (std::uint32_t ti = 0u; ti < t_e; ++ti) {
            tile_desc_opt[nt++] = (e << 16) | ti;
          }
        }
      }
      for (std::uint32_t e = 0u; e < num_experts; ++e) {
        const std::uint32_t c = s_cnt[e];
        if (c > 0u && c <= W4_BM) {
          tile_desc_opt[nt++] = (e << 16);
        }
      }
      tile_cnt_opt[0] = nt;
    }
  }
  __syncthreads();

  for (std::uint32_t s = tid; s < slots; s += blockDim.x) {
    const std::uint32_t e = topk_ids[s];
    if (e < num_experts) {
      const unsigned int pos = atomicAdd(&s_cur[e], 1u);
      sorted_token_ids[pos] = static_cast<int>(s / top_k);
      token_to_perm[s] = static_cast<int>(pos);
    } else {
      token_to_perm[s] = 0;
    }
  }
}

__device__ __forceinline__ std::size_t moe_sf_swz_off(unsigned int r, unsigned int kb,
                                                      unsigned int k_pad) {
  return (static_cast<std::size_t>(r >> 7) * (k_pad >> 2) + (kb >> 2)) * 512u + (r & 31u) * 16u +
         ((r >> 5) & 3u) * 4u + (kb & 3u);
}

// Super-fused prefill MoE epilogue for H == 2048:
//   1. Shared expert sigmoid gate + weighted top-K unpermute reduction + shared blend
//   2. Residual add straight into `hidden_inout` (eliminates `d_sub_out_` 1.28 GB round-trip!)
//   3. Optional DSpark tap store straight into `dspark_taps[(tok * num_taps + tap_slot) * H]`
//   4. Optional NEXT layer offset-1 RMSNorm `(1 + w)` + NVFP4 quant + 128x4 swz scales
//      (and skips writing `next_normed` when `nullptr`, e.g. before FullAttn layers!)
// Grid: (m_pad or num_tokens, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) minicpmo_moe_unpermute_blend_resid_norm_fp4_kernel(
    const __nv_bfloat16* __restrict__ expert_output,  // [slots, 2048]
    const int* __restrict__ token_to_perm,            // [tokens, topk]
    const int* __restrict__ topk_ids,                 // [tokens, topk]
    const float* __restrict__ topk_weights,           // [tokens, topk]
    const __nv_bfloat16* __restrict__ shared_out,     // [tokens, 2048]
    const __nv_bfloat16* __restrict__ normed,         // [tokens, 2048]
    const __nv_bfloat16* __restrict__ shared_gate_w,  // [2048]
    __nv_bfloat16* __restrict__ hidden_inout,         // [tokens, 2048]
    __nv_bfloat16* __restrict__ dspark_taps_opt,      // [tokens, num_taps, 2048] or nullptr
    std::uint32_t tap_slot, std::uint32_t num_taps,
    const __nv_bfloat16* __restrict__ next_norm_w,    // [2048] or nullptr
    __nv_bfloat16* __restrict__ next_normed_opt,      // [tokens, 2048] or nullptr
    std::uint8_t* __restrict__ next_fp4_q_opt,        // [tokens, 1024] or nullptr
    std::uint8_t* __restrict__ next_sf_swz_opt,       // swizzled [m_pad, 128] or nullptr
    std::uint32_t num_tokens, std::uint32_t top_k, float rms_eps, float inv_g_a) {
  atlas_pdl_enter();
  const std::uint32_t token = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;

  if (token >= num_tokens) {
    if (next_sf_swz_opt != nullptr) {
      const std::uint32_t kb = tid >> 1;
      if ((lane & 7u) == 0u && kb < 128u) {
        *reinterpret_cast<std::uint32_t*>(next_sf_swz_opt + moe_sf_swz_off(token, kb, 128u)) = 0u;
      }
    }
    return;
  }

  constexpr std::uint32_t H = 2048u;
  const std::uint32_t c = tid * 8u;
  const std::size_t row_off = static_cast<std::size_t>(token) * H + c;
  __shared__ float s_red_gate[8];
  __shared__ float s_gate_scale;
  __shared__ float s_red_rms[8];
  __shared__ float s_inv_rms;

  // 1. Shared expert sigmoid gate.
  float scale = 1.0f;
  if (shared_gate_w != nullptr) {
    const uint4 nraw = *reinterpret_cast<const uint4*>(normed + row_off);
    const uint4 graw = *reinterpret_cast<const uint4*>(shared_gate_w + c);
    const auto* nb = reinterpret_cast<const __nv_bfloat162*>(&nraw);
    const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&graw);
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 nf = __bfloat1622float2(nb[j]);
      const float2 gf = __bfloat1622float2(gb[j]);
      dot += nf.x * gf.x + nf.y * gf.y;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    if (lane == 0u) s_red_gate[warp] = dot;
    __syncthreads();
    if (tid < 8u) {
      float tot = s_red_gate[tid];
      tot += __shfl_xor_sync(0xFFu, tot, 4);
      tot += __shfl_xor_sync(0xFFu, tot, 2);
      tot += __shfl_xor_sync(0xFFu, tot, 1);
      if (tid == 0u) s_gate_scale = 1.0f / (1.0f + __expf(-tot));
    }
    __syncthreads();
    scale = s_gate_scale;
  }

  // 2. Weighted top-K routed expert unpermute reduction.
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (std::uint32_t k = 0u; k < top_k; ++k) {
    const std::size_t slot = static_cast<std::size_t>(token) * top_k + k;
    const int perm_row = token_to_perm[slot];
    const float w = topk_weights[slot];
    const uint4 raw =
        *reinterpret_cast<const uint4*>(expert_output + static_cast<std::size_t>(perm_row) * H + c);
    const auto* eb = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 ef = __bfloat1622float2(eb[j]);
      acc[2 * j] += w * ef.x;
      acc[2 * j + 1] += w * ef.y;
    }
  }

  // 3. Blend shared expert + add residual directly into `hidden_inout`.
  const uint4 sraw = *reinterpret_cast<const uint4*>(shared_out + row_off);
  const uint4 hraw = *reinterpret_cast<const uint4*>(hidden_inout + row_off);
  const auto* sb = reinterpret_cast<const __nv_bfloat162*>(&sraw);
  const auto* hb = reinterpret_cast<const __nv_bfloat162*>(&hraw);

  uint4 h_new_v;
  auto* hnb = reinterpret_cast<__nv_bfloat162*>(&h_new_v);
  float hf[8];
  float sq = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float r0 = __bfloat162float(__float2bfloat16(acc[2 * j]));
    const float r1 = __bfloat162float(__float2bfloat16(acc[2 * j + 1]));
    const float2 sf = __bfloat1622float2(sb[j]);
    const float2 h_old = __bfloat1622float2(hb[j]);
    const __nv_bfloat162 moe2 = __floats2bfloat162_rn(r0 + scale * sf.x, r1 + scale * sf.y);
    const float2 mf = __bfloat1622float2(moe2);
    const __nv_bfloat162 sum2 = __floats2bfloat162_rn(h_old.x + mf.x, h_old.y + mf.y);
    hnb[j] = sum2;
    const float2 fsum = __bfloat1622float2(sum2);
    hf[2 * j] = fsum.x;
    hf[2 * j + 1] = fsum.y;
    sq += fsum.x * fsum.x + fsum.y * fsum.y;
  }
  *reinterpret_cast<uint4*>(hidden_inout + row_off) = h_new_v;

  // 4. Optional DSpark tap write.
  if (dspark_taps_opt != nullptr) {
    const std::size_t tap_off =
        (static_cast<std::size_t>(token) * num_taps + tap_slot) * H + c;
    *reinterpret_cast<uint4*>(dspark_taps_opt + tap_off) = h_new_v;
  }

  // 5. Optional next-layer offset-1 RMSNorm + NVFP4 swizzled quant straight from registers!
  if (next_norm_w == nullptr) return;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  if (lane == 0u) s_red_rms[warp] = sq;
  __syncthreads();
  if (tid < 8u) {
    float tot = s_red_rms[tid];
    tot += __shfl_xor_sync(0xFFu, tot, 4);
    tot += __shfl_xor_sync(0xFFu, tot, 2);
    tot += __shfl_xor_sync(0xFFu, tot, 1);
    if (tid == 0u) s_inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + rms_eps);
  }
  __syncthreads();
  const float inv_rms = s_inv_rms;

  const uint4 nwr = *reinterpret_cast<const uint4*>(next_norm_w + c);
  const auto* nwb = reinterpret_cast<const __nv_bfloat162*>(&nwr);
  uint4 norm_v;
  auto* ob = reinterpret_cast<__nv_bfloat162*>(&norm_v);
  float y[8];
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 wf = __bfloat1622float2(nwb[j]);
    const __nv_bfloat162 b2 =
        __floats2bfloat162_rn(hf[2 * j] * inv_rms * (1.0f + wf.x),
                              hf[2 * j + 1] * inv_rms * (1.0f + wf.y));
    ob[j] = b2;
    const float2 f2 = __bfloat1622float2(b2);
    y[2 * j] = f2.x;
    y[2 * j + 1] = f2.y;
    amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
  }
  if (next_normed_opt != nullptr) {
    *reinterpret_cast<uint4*>(next_normed_opt + row_off) = norm_v;
  }
  if (next_fp4_q_opt != nullptr && next_sf_swz_opt != nullptr) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    const float inv_g6 = inv_g_a * (1.0f / 6.0f);
    const float g_a = __frcp_rn(inv_g_a);
    __nv_fp8_e4m3 f8(amax * inv_g6);
    const unsigned int s0 = static_cast<unsigned int>(f8.__x);
    const float dec = __fmul_rn(static_cast<float>(f8), g_a);
    const float inv = (dec > 0.0f) ? __frcp_rn(dec) : 0.0f;
    unsigned int packed = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      unsigned int b;
      asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
          : "=r"(b)
          : "f"(__fmul_rn(y[2 * k], inv)), "f"(__fmul_rn(y[2 * k + 1], inv)));
      packed |= b << (8 * k);
    }
    reinterpret_cast<std::uint32_t*>(
        next_fp4_q_opt + static_cast<std::size_t>(token) * 1024u)[tid] = packed;
    const unsigned int s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
    const unsigned int s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 4);
    const unsigned int s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 6);
    const std::uint32_t kb = tid >> 1;
    if ((lane & 7u) == 0u) {
      const std::uint32_t sw = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
      *reinterpret_cast<std::uint32_t*>(next_sf_swz_opt + moe_sf_swz_off(token, kb, 128u)) = sw;
    }
  }
}

// Super-fused MoE epilogue for decode/verify (`K=1..64`):
//   1. Shared expert sigmoid gate = `sigmoid(dot(normed, shared_gate_w))`.
//   2. Weighted top-8 slot reduction (`routed_slots`) + `scale * shared_out`.
//   3. Residual add straight into `hidden_inout`: `h = hidden_inout + moe_out`.
//   4. Optional DSpark tap store (`dspark_tap_out_opt = h`).
//   5. Optional NEXT layer's Qwen3.5 offset-1 RMSNorm `(1 + w)` straight into `next_normed_out_opt`!
// Eliminates 3 launches + 3 DRAM round-trips of `hidden` per layer (120 launches/step!).
// Grid: (num_rows, 1, 1), Block: (hidden / 8, 1, 1) -> 256 threads for H=2048.
__global__ void minicpmo_moe_tc3_blend_resid_tap_norm_kernel(
    const __nv_bfloat16* __restrict__ routed_slots,  // [T * top_k, H]
    const float* __restrict__ topk_weights,          // [T, top_k]
    const __nv_bfloat16* __restrict__ shared_out,    // [T, H]
    const __nv_bfloat16* __restrict__ normed,        // [T, H]
    const __nv_bfloat16* __restrict__ shared_gate_w, // [H]
    __nv_bfloat16* __restrict__ hidden_inout,        // [T, H]
    __nv_bfloat16* __restrict__ dspark_tap_out,      // [T, H] or nullptr
    const __nv_bfloat16* __restrict__ next_norm_w,   // [H] or nullptr
    __nv_bfloat16* __restrict__ next_normed_out,     // [T, H] or nullptr
    std::uint32_t hidden, std::uint32_t top_k, float rms_eps) {
  atlas_pdl_enter();
  const std::uint32_t token = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t c = tid * 8u;
  if (c >= hidden) return;

  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t nwarps = blockDim.x >> 5;

  __shared__ float s_red[32];
  __shared__ float s_scale;
  __shared__ float s_inv_rms;

  // 1. Shared expert sigmoid gate.
  if (shared_gate_w != nullptr) {
    const uint4 nr =
        *reinterpret_cast<const uint4*>(normed + static_cast<std::size_t>(token) * hidden + c);
    const uint4 gr = *reinterpret_cast<const uint4*>(shared_gate_w + c);
    const unsigned int nw[4] = {nr.x, nr.y, nr.z, nr.w};
    const unsigned int gw[4] = {gr.x, gr.y, gr.z, gr.w};
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw[j]));
      const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[j]));
      dot += nf.x * gf.x + nf.y * gf.y;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
    }
    if (lane == 0u) s_red[warp] = dot;
    __syncthreads();
    if (tid == 0u) {
      float tot = 0.0f;
      for (std::uint32_t w = 0u; w < nwarps; ++w) tot += s_red[w];
      s_scale = 1.0f / (1.0f + expf(-tot));
    }
    __syncthreads();
  } else {
    if (tid == 0u) s_scale = 1.0f;
    __syncthreads();
  }
  const float scale = s_scale;

  // 2. Weighted top-K routed expert reduction.
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (std::uint32_t k = 0u; k < top_k; ++k) {
    const std::size_t slot = static_cast<std::size_t>(token) * top_k + k;
    const float w = topk_weights[slot];
    const uint4 rr = *reinterpret_cast<const uint4*>(routed_slots + slot * hidden + c);
    const unsigned int rw[4] = {rr.x, rr.y, rr.z, rr.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 ef = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw[j]));
      acc[2 * j] += w * ef.x;
      acc[2 * j + 1] += w * ef.y;
    }
  }

  // 3. Blend shared expert + add residual into `hidden_inout`.
  const std::size_t row_off = static_cast<std::size_t>(token) * hidden + c;
  const uint4 sr = *reinterpret_cast<const uint4*>(shared_out + row_off);
  const uint4 hr = *reinterpret_cast<const uint4*>(hidden_inout + row_off);
  const unsigned int sw[4] = {sr.x, sr.y, sr.z, sr.w};
  const unsigned int hw[4] = {hr.x, hr.y, hr.z, hr.w};

  uint4 h_new_v;
  unsigned int* hnw = reinterpret_cast<unsigned int*>(&h_new_v);
  float hf[8];
  float sq = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float r0 = __bfloat162float(__float2bfloat16_rn(acc[2 * j]));
    const float r1 = __bfloat162float(__float2bfloat16_rn(acc[2 * j + 1]));
    const float2 sf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sw[j]));
    const float2 h_old = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hw[j]));
    const __nv_bfloat162 moe2 = __floats2bfloat162_rn(r0 + scale * sf.x, r1 + scale * sf.y);
    const float2 mf = __bfloat1622float2(moe2);
    const __nv_bfloat162 sum2 = __floats2bfloat162_rn(h_old.x + mf.x, h_old.y + mf.y);
    hnw[j] = *reinterpret_cast<const unsigned int*>(&sum2);
    const float2 fsum = __bfloat1622float2(sum2);
    hf[2 * j] = fsum.x;
    hf[2 * j + 1] = fsum.y;
    sq += fsum.x * fsum.x + fsum.y * fsum.y;
  }

  *reinterpret_cast<uint4*>(hidden_inout + row_off) = h_new_v;

  // 4. Optional DSpark tap store (post-layer residual output).
  if (dspark_tap_out != nullptr) {
    *reinterpret_cast<uint4*>(dspark_tap_out + row_off) = h_new_v;
  }

  // 5. Optional next-layer offset-1 RMSNorm `(1 + w)`.
  if (next_norm_w != nullptr && next_normed_out != nullptr) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    }
    if (lane == 0u) s_red[warp] = sq;
    __syncthreads();
    if (tid == 0u) {
      float tot = 0.0f;
      for (std::uint32_t w = 0u; w < nwarps; ++w) tot += s_red[w];
      s_inv_rms = rsqrtf(tot / static_cast<float>(hidden) + rms_eps);
    }
    __syncthreads();
    const float inv_rms = s_inv_rms;
    const uint4 nwr = *reinterpret_cast<const uint4*>(next_norm_w + c);
    const unsigned int nww[4] = {nwr.x, nwr.y, nwr.z, nwr.w};
    uint4 out_v;
    unsigned int* ow = reinterpret_cast<unsigned int*>(&out_v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nww[j]));
      const __nv_bfloat162 p =
          __floats2bfloat162_rn(hf[2 * j] * inv_rms * (1.0f + wf.x),
                                hf[2 * j + 1] * inv_rms * (1.0f + wf.y));
      ow[j] = *reinterpret_cast<const unsigned int*>(&p);
    }
    *reinterpret_cast<uint4*>(next_normed_out + row_off) = out_v;
  }
}

}  // namespace

void launch_moe_router_softmax_topk(const float* logits_f32, std::uint32_t* topk_ids,
                                    float* topk_weights, std::uint32_t num_tokens,
                                    std::uint32_t num_experts, std::uint32_t top_k, void* stream) {
  if (num_tokens == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  launch_pdl(minicpmo_router_softmax_topk_kernel, dim3(num_tokens, 1u, 1u), dim3(256u, 1u, 1u), 0u,
             s, logits_f32, topk_ids, topk_weights, num_experts, top_k);
}

void launch_moe_prefill_w4a4(const void* normed_bf16, const std::uint32_t* topk_ids,
                             const float* topk_weights, const void* shared_out_bf16,
                             const void* shared_gate_w_bf16, const MoeRoutedLayerPtrs& routed,
                             void* output_bf16, std::uint8_t* a_q_buf, std::uint8_t* a_sc_buf,
                             std::uint8_t* act_q_buf, std::uint8_t* act_sc_buf,
                             void* expert_down_bf16, int* expert_offsets, int* sorted_token_ids,
                             int* token_to_perm, std::uint32_t num_tokens,
                             std::uint32_t num_experts, std::uint32_t top_k, std::uint32_t hidden,
                             std::uint32_t inter, void* stream, bool a_already_quantized,
                             std::uint32_t* tile_desc_buf, std::uint32_t* tile_cnt_buf,
                             void* hidden_inout_bf16, void* dspark_taps_bf16,
                             std::uint32_t tap_slot, std::uint32_t num_taps,
                             const void* next_norm_w, void* next_normed_bf16_opt,
                             std::uint8_t* next_fp4_q_opt, std::uint8_t* next_sf_swz_opt,
                             float rms_eps, float next_inv_g_a) {
  if (num_tokens == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);

  // Sequential expert-order launch preserves linear DRAM/L2 streaming across all 256 experts!
  // Size `row_tiles` to actual avg tiles/expert + headroom (avoids launching 8x empty CTAs at 1K).
  const std::uint32_t avg_tiles =
      ((num_tokens * top_k) + num_experts * W4_BM - 1u) / (num_experts * W4_BM);
  const std::uint32_t row_tiles = std::clamp(avg_tiles + 1u, 1u, 8u);
  (void)tile_desc_buf;
  (void)tile_cnt_buf;

  // 1. Counting sort routed assignments by expert ID.
  launch_pdl(minicpmo_moe_count_sort_kernel, dim3(1u, 1u, 1u), dim3(1024u, 1u, 1u), 0u, s, topk_ids,
             expert_offsets, sorted_token_ids, token_to_perm,
             static_cast<std::uint32_t*>(nullptr), static_cast<std::uint32_t*>(nullptr), num_tokens,
             num_experts, top_k);

  // 2. Quantize input [num_tokens, H] BF16 -> NVFP4 under layer global scale g1 (skipped if fused!).
  if (!a_already_quantized) {
    const std::uint32_t a_groups = num_tokens * (hidden >> 4);
    minicpmo_moe_w4a4_quant_input<<<(a_groups + 255u) / 256u, 256u, 0, s>>>(
        static_cast<const __nv_bfloat16*>(normed_bf16), a_q_buf, a_sc_buf, routed.input_g1,
        a_groups);
  }

  // 3. Fused W4A4 gate + up + SiLU -> NVFP4 intermediate [slots, I/2] + [slots, I/16].
  minicpmo_moe_w4a4_gate_up_silu<<<dim3(inter / 64u, row_tiles, num_experts), 256u, 0, s>>>(
      a_q_buf, a_sc_buf, reinterpret_cast<const unsigned long long*>(routed.gate_q_ptrs),
      reinterpret_cast<const unsigned long long*>(routed.gate_sc_ptrs), routed.gate_alpha,
      reinterpret_cast<const unsigned long long*>(routed.up_q_ptrs),
      reinterpret_cast<const unsigned long long*>(routed.up_sc_ptrs), routed.up_alpha,
      routed.act_gscale, act_q_buf, act_sc_buf, expert_offsets, sorted_token_ids, num_experts,
      inter, hidden);

  // 4-5. W4A4 down projection + fused unpermute/blend/resid/next-norm/fp4-quant!
  static const bool allow_scatter = []() {
    const char* e = std::getenv("GLITTER_MINICPMO_W4A4_SCATTER");
    return (e && std::strcmp(e, "1") == 0);
  }();
  if (allow_scatter && hidden_inout_bf16 == nullptr && (hidden % 128u == 0u)) {
    if (shared_out_bf16 != nullptr) {
      minicpmo_moe_w4a4_init_shared_out<<<num_tokens, 256u, 0, s>>>(
          static_cast<__nv_bfloat16*>(output_bf16),
          static_cast<const __nv_bfloat16*>(shared_out_bf16),
          static_cast<const __nv_bfloat16*>(normed_bf16),
          static_cast<const __nv_bfloat16*>(shared_gate_w_bf16), hidden, num_tokens);
    } else {
      cudaMemsetAsync(output_bf16, 0, static_cast<std::size_t>(num_tokens) * hidden * 2u, s);
    }
    minicpmo_moe_w4a4_down_scatter<<<dim3(hidden / 128u, row_tiles, num_experts), 256u, 0, s>>>(
        act_q_buf, act_sc_buf, reinterpret_cast<const unsigned long long*>(routed.down_q_ptrs),
        reinterpret_cast<const unsigned long long*>(routed.down_sc_ptrs), routed.down_alpha,
        static_cast<__nv_bfloat16*>(output_bf16), expert_offsets, sorted_token_ids,
        reinterpret_cast<const int*>(topk_ids), topk_weights, num_experts, top_k, hidden, inter);
  } else {
    minicpmo_moe_w4a4_down<<<dim3(hidden / 128u, row_tiles, num_experts), 256u, 0, s>>>(
        act_q_buf, act_sc_buf, reinterpret_cast<const unsigned long long*>(routed.down_q_ptrs),
        reinterpret_cast<const unsigned long long*>(routed.down_sc_ptrs), routed.down_alpha,
        static_cast<__nv_bfloat16*>(expert_down_bf16), expert_offsets, num_experts, hidden, inter);

    if (hidden_inout_bf16 != nullptr && hidden == 2048u) {
      const std::uint32_t grid_m =
          (next_sf_swz_opt != nullptr) ? ((num_tokens + 127u) & ~127u) : num_tokens;
      launch_pdl(minicpmo_moe_unpermute_blend_resid_norm_fp4_kernel, dim3(grid_m, 1u, 1u),
                 dim3(256u, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(expert_down_bf16),
                 token_to_perm, reinterpret_cast<const int*>(topk_ids), topk_weights,
                 static_cast<const __nv_bfloat16*>(shared_out_bf16),
                 static_cast<const __nv_bfloat16*>(normed_bf16),
                 static_cast<const __nv_bfloat16*>(shared_gate_w_bf16),
                 static_cast<__nv_bfloat16*>(hidden_inout_bf16),
                 static_cast<__nv_bfloat16*>(dspark_taps_bf16), tap_slot, num_taps,
                 static_cast<const __nv_bfloat16*>(next_norm_w),
                 static_cast<__nv_bfloat16*>(next_normed_bf16_opt), next_fp4_q_opt,
                 next_sf_swz_opt, num_tokens, top_k, rms_eps, next_inv_g_a);
    } else {
      minicpmo_moe_q38_unpermute_blend<<<num_tokens, hidden / 8u, 0, s>>>(
          static_cast<const __nv_bfloat16*>(expert_down_bf16),
          static_cast<__nv_bfloat16*>(output_bf16), token_to_perm,
          reinterpret_cast<const int*>(topk_ids), topk_weights,
          static_cast<const __nv_bfloat16*>(shared_out_bf16),
          static_cast<const __nv_bfloat16*>(normed_bf16),
          static_cast<const __nv_bfloat16*>(shared_gate_w_bf16), hidden, num_tokens, top_k, 0u,
          num_experts);
    }
  }
}

// ── Dedicated K=1 Fused W4A16 MoE GEMV + Shared Expert (Zero plan128, Zero TC3 spin-wait!) ──
// Exact bit-level E2M1x2 -> FP32*2^-14 decode (0 LUT, 0 SMEM, exact for all 16 codes).
__device__ __forceinline__ float2 k1_e2m1x2_raw(unsigned int b) {
  const unsigned int lo = ((b & 8u) << 12) | ((b & 7u) << 9);
  const unsigned int hi = ((b & 0x80u) << 24) | ((b & 0x70u) << 21);
  const unsigned int raw = lo | hi;
  return __half22float2(*reinterpret_cast<const __half2*>(&raw));
}

__device__ __forceinline__ uint4 k1_ld_ca16(const void* p) {
  uint4 v;
  asm volatile("ld.global.ca.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint2 k1_ld_ca8(const void* p) {
  uint2 v;
  asm volatile("ld.global.ca.L2::256B.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

__device__ __forceinline__ unsigned int k1_ld_ca32(const void* p) {
  unsigned int v;
  asm volatile("ld.global.ca.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

// Dot 16 E2M1 weights (8 packed bytes in `w0, w1`) against 16 BF16 activations (`s_a + k0`) * E4M3 scale.
__device__ __forceinline__ float k1_dot16_nvfp4(unsigned int w0, unsigned int w1,
                                                unsigned char sc_byte,
                                                const __nv_bfloat16* s_a_ptr) {
  const uint4 a0 = *reinterpret_cast<const uint4*>(s_a_ptr);
  const uint4 a1 = *reinterpret_cast<const uint4*>(s_a_ptr + 8);
  const auto* ab0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
  const auto* ab1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 wf = k1_e2m1x2_raw((w0 >> (8 * i)) & 0xFFu);
    const float2 af = __bfloat1622float2(ab0[i]);
    sum = fmaf(wf.x, af.x, fmaf(wf.y, af.y, sum));
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 wf = k1_e2m1x2_raw((w1 >> (8 * i)) & 0xFFu);
    const float2 af = __bfloat1622float2(ab1[i]);
    sum = fmaf(wf.x, af.x, fmaf(wf.y, af.y, sum));
  }
  return sum * c8_dec_e4m3(sc_byte);
}

// Dot 32 E2M1 weights (16 packed bytes in `w`) against 32 BF16 activations (`s_a_ptr`) with
// 2 E4M3 scales packed in `sc16` (1-instruction hardware FP8x2 decode).
__device__ __forceinline__ float k1_dot32_nvfp4(uint4 w, unsigned short sc16,
                                                const __nv_bfloat16* s_a_ptr) {
  const __half2_raw sh =
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(sc16), __NV_E4M3);
  const float2 sc = __half22float2(__half2(sh));
  auto dot16 = [&](unsigned int w0, unsigned int w1, const __nv_bfloat16* ap) -> float {
    const uint4 a0 = *reinterpret_cast<const uint4*>(ap);
    const uint4 a1 = *reinterpret_cast<const uint4*>(ap + 8);
    const auto* ab0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
    const auto* ab1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 wf = k1_e2m1x2_raw((w0 >> (8 * i)) & 0xFFu);
      const float2 af = __bfloat1622float2(ab0[i]);
      s = fmaf(wf.x, af.x, fmaf(wf.y, af.y, s));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 wf = k1_e2m1x2_raw((w1 >> (8 * i)) & 0xFFu);
      const float2 af = __bfloat1622float2(ab1[i]);
      s = fmaf(wf.x, af.x, fmaf(wf.y, af.y, s));
    }
    return s;
  };
  return dot16(w.x, w.y, s_a_ptr) * sc.x + dot16(w.z, w.w, s_a_ptr + 16) * sc.y;
}

// Kernel 0 (K=1, H=2048, E=256, top_k=8):
//   Single-launch fused 128-CTA Router BF16 GEMV + Softmax + Top-8 (cuts 40 launches/token!).
//   2 experts/CTA, 2 warps/expert (512 warps = 10.7 warps/SM -> high LPDDR5X MLP!), and the last
//   CTA resets `*done_cnt = 0` and runs exact softmax + top-8!
__global__ void __launch_bounds__(128, 4) minicpmo_router_k1_gemv_softmax_topk_kernel(
    const __nv_bfloat16* __restrict__ normed, const __nv_bfloat16* __restrict__ router_w,
    float* __restrict__ logits_scratch, std::uint32_t* __restrict__ done_cnt,
    std::uint32_t* __restrict__ topk_ids, float* __restrict__ topk_weights) {
  atlas_pdl_enter();
  constexpr std::uint32_t H = 2048u;

  __shared__ __align__(16) __nv_bfloat16 s_a[H];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;

  const auto* a4 = reinterpret_cast<const uint4*>(normed);
  auto* sa4 = reinterpret_cast<uint4*>(s_a);
  sa4[tid] = __ldg(&a4[tid]);
  sa4[tid + 128u] = __ldg(&a4[tid + 128u]);
  __syncthreads();

  const std::uint32_t e = blockIdx.x * 2u + (warp >> 1);
  const std::uint32_t sub = warp & 1u;  // 2 warps split K=2048 -> 1024 each (4 uint4/lane)
  const auto* w4 = reinterpret_cast<const uint4*>(router_w + static_cast<std::size_t>(e) * H) +
                   sub * 128u;
  const uint4* sa_sub = sa4 + sub * 128u;

  uint4 cur_w = k1_ld_ca16(w4 + lane);
  float sum = 0.0f;
#pragma unroll
  for (std::uint32_t step = 0u; step < 4u; ++step) {
    const std::uint32_t i = step * 32u + lane;
    uint4 nxt_w{};
    if (step + 1u < 4u) nxt_w = k1_ld_ca16(w4 + i + 32u);
    const uint4 av = sa_sub[i];
    const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&cur_w);
    const auto* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 wf = __bfloat1622float2(wb[j]);
      const float2 af = __bfloat1622float2(ab[j]);
      sum = fmaf(wf.x, af.x, fmaf(wf.y, af.y, sum));
    }
    cur_w = nxt_w;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
  __shared__ float s_part[4];
  if (lane == 0u) s_part[warp] = sum;
  __syncthreads();
  if (sub == 0u && lane == 0u) logits_scratch[e] = s_part[warp] + s_part[warp + 1u];

  __syncthreads();
  __threadfence();
  __shared__ int s_is_last;
  if (tid == 0u) {
    const std::uint32_t prev = atomicAdd(done_cnt, 1u);
    const int last = (prev == gridDim.x - 1u) ? 1 : 0;
    if (last) *done_cnt = 0u;
    s_is_last = last;
  }
  __syncthreads();
  if (!s_is_last) return;

  // Last CTA: exact softmax over all 256 logits (2 experts per thread across 128 threads) + top-8!
  const std::uint32_t e0 = tid;
  const std::uint32_t e1 = tid + 128u;
  const float r0 = logits_scratch[e0];
  const float r1 = logits_scratch[e1];

  float mx = fmaxf(r0, r1);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
  __shared__ float s_red_mx[4];
  __shared__ float s_row_max;
  __shared__ float s_red_sm[4];
  __shared__ float s_inv_sum;
  if (lane == 0u) s_red_mx[warp] = mx;
  __syncthreads();
  if (tid < 4u) {
    float v = s_red_mx[tid];
    v = fmaxf(v, __shfl_xor_sync(0xFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFu, v, 1));
    if (tid == 0u) s_row_max = v;
  }
  __syncthreads();
  const float row_max = s_row_max;

  float p0 = __expf(r0 - row_max);
  float p1 = __expf(r1 - row_max);
  float sm = p0 + p1;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor_sync(0xFFFFFFFFu, sm, off);
  if (lane == 0u) s_red_sm[warp] = sm;
  __syncthreads();
  if (tid < 4u) {
    float v = s_red_sm[tid];
    v += __shfl_xor_sync(0xFu, v, 2);
    v += __shfl_xor_sync(0xFu, v, 1);
    if (tid == 0u) s_inv_sum = (v > 0.0f) ? (1.0f / v) : 0.0f;
  }
  __syncthreads();
  const float inv_s = s_inv_sum;
  p0 *= inv_s;
  p1 *= inv_s;

  // Each of 4 warps extracts its top-8 from its 64 experts -> 32 candidates total -> warp 0 top-8!
  __shared__ float s_cv[32];
  __shared__ std::uint32_t s_ci[32];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float bv = p0;
    std::uint32_t bi = e0;
    if (p1 > bv || (p1 == bv && e1 < bi)) {
      bv = p1;
      bi = e1;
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
    const std::uint32_t wid = __shfl_sync(0xFFFFFFFFu, bi, 0);
    if (lane == 0u) {
      s_cv[warp * 8u + k] = bv;
      s_ci[warp * 8u + k] = wid;
    }
    if (e0 == wid) p0 = -FLT_MAX;
    if (e1 == wid) p1 = -FLT_MAX;
  }
  __syncthreads();

  if (warp == 0u) {
    float v = s_cv[lane];
    std::uint32_t id = s_ci[lane];
    __shared__ std::uint32_t s_pid[8];
    __shared__ float s_pval[8];
    float tsum = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float bv = v;
      std::uint32_t bi = id;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const std::uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      const std::uint32_t wid = __shfl_sync(0xFFFFFFFFu, bi, 0);
      const float wv = __shfl_sync(0xFFFFFFFFu, bv, 0);
      if (lane == 0u) {
        s_pid[k] = wid;
        s_pval[k] = wv;
        tsum += wv;
      }
      if (id == wid) v = -FLT_MAX;
    }
    const float inv_t = (tsum > 0.0f) ? (1.0f / tsum) : 0.0f;
    const float inv_t_b = __shfl_sync(0xFFFFFFFFu, inv_t, 0);
    if (lane < 8u) {
      topk_ids[lane] = s_pid[lane];
      topk_weights[lane] = s_pval[lane] * inv_t_b;
    }
  }
}

// Kernel 1 (K=1, H=2048, I=512, top_k=8 + 1 shared = 9 experts):
//   Grid: (64, 9, 1) = 576 CTAs (high LPDDR5X MLP: 48 warps/SM, exact 12 waves!), Block: (128, 1, 1).
//   100% coalesced 512B contiguous `lane*16` uint4 weight loads + 64B coalesced ushort scale loads,
//   2 rows/warp with full double-buffered prefetch across both rows and both K-halves!
__global__ void __launch_bounds__(128, 4) minicpmo_moe_k1_gate_up_silu_kernel(
    const __nv_bfloat16* __restrict__ normed,          // [2048]
    const std::uint32_t* __restrict__ topk_ids,        // [8]
    const unsigned long long* __restrict__ gate_q_ptrs,
    const unsigned long long* __restrict__ gate_s_ptrs,
    const float* __restrict__ gate_s2_vals,
    const unsigned long long* __restrict__ up_q_ptrs,
    const unsigned long long* __restrict__ up_s_ptrs,
    const float* __restrict__ up_s2_vals,
    const unsigned char* __restrict__ sh_gate_q, const unsigned char* __restrict__ sh_gate_s,
    float sh_gate_s2, const unsigned char* __restrict__ sh_up_q,
    const unsigned char* __restrict__ sh_up_s, float sh_up_s2,
    const __nv_bfloat16* __restrict__ sh_gate_w,       // [2048] or nullptr
    float* __restrict__ d_sh_sig_out,                  // [1]
    __nv_bfloat16* __restrict__ act_out) {             // [9, 512]
  atlas_pdl_enter();
  constexpr std::uint32_t H = 2048u;
  constexpr std::uint32_t I = 512u;

  __shared__ __align__(16) __nv_bfloat16 s_a[H];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;

  {
    const auto* src = reinterpret_cast<const uint4*>(normed);
    auto* dst = reinterpret_cast<uint4*>(s_a);
    dst[tid] = __ldg(&src[tid]);
    dst[tid + 128u] = __ldg(&src[tid + 128u]);
  }
  __syncthreads();

  const std::uint32_t s = blockIdx.y;  // 0..7 routed, 8 shared
  const bool is_sh = (s == 8u);

  if (is_sh && blockIdx.x == 0u) {
    float dot = 0.0f;
    if (sh_gate_w != nullptr) {
      const auto* av = reinterpret_cast<const uint4*>(s_a);
      const auto* gv = reinterpret_cast<const uint4*>(sh_gate_w);
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const uint4 a = av[tid + c * 128u];
        const uint4 g = __ldg(&gv[tid + c * 128u]);
        const auto* ab = reinterpret_cast<const __nv_bfloat162*>(&a);
        const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&g);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 af = __bfloat1622float2(ab[j]);
          const float2 gf = __bfloat1622float2(gb[j]);
          dot = fmaf(af.x, gf.x, fmaf(af.y, gf.y, dot));
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    __shared__ float s_sh[4];
    if (lane == 0u) s_sh[warp] = dot;
    __syncthreads();
    if (tid == 0u) {
      const float tot = (s_sh[0] + s_sh[1]) + (s_sh[2] + s_sh[3]);
      d_sh_sig_out[0] = (sh_gate_w != nullptr) ? (1.0f / (1.0f + __expf(-tot))) : 1.0f;
    }
  }

  const std::uint32_t e = is_sh ? 0u : topk_ids[s];
  const unsigned char* gq = is_sh ? sh_gate_q : reinterpret_cast<const unsigned char*>(gate_q_ptrs[e]);
  const unsigned short* gs =
      reinterpret_cast<const unsigned short*>(is_sh ? sh_gate_s : reinterpret_cast<const unsigned char*>(gate_s_ptrs[e]));
  const float gs2 = (is_sh ? sh_gate_s2 : gate_s2_vals[e]) * 16384.0f;
  const unsigned char* uq = is_sh ? sh_up_q : reinterpret_cast<const unsigned char*>(up_q_ptrs[e]);
  const unsigned short* us =
      reinterpret_cast<const unsigned short*>(is_sh ? sh_up_s : reinterpret_cast<const unsigned char*>(up_s_ptrs[e]));
  const float us2 = (is_sh ? sh_up_s2 : up_s2_vals[e]) * 16384.0f;

  // Each CTA owns 8 rows; each of 4 warps owns 2 rows with full 100% coalesced 512B prefetch!
  const std::uint32_t n0 = blockIdx.x * 8u + warp * 2u;
  const std::uint32_t n1 = n0 + 1u;
  const __nv_bfloat16* ap0 = s_a + lane * 32u;
  const __nv_bfloat16* ap1 = s_a + 1024u + lane * 32u;

  uint4 g0_0 = k1_ld_ca16(gq + static_cast<std::size_t>(n0) * 1024u + lane * 16u);
  unsigned short gs0_0 = __ldg(gs + static_cast<std::size_t>(n0) * 64u + lane);
  uint4 u0_0 = k1_ld_ca16(uq + static_cast<std::size_t>(n0) * 1024u + lane * 16u);
  unsigned short us0_0 = __ldg(us + static_cast<std::size_t>(n0) * 64u + lane);

  uint4 g0_1 = k1_ld_ca16(gq + static_cast<std::size_t>(n0) * 1024u + 512u + lane * 16u);
  unsigned short gs0_1 = __ldg(gs + static_cast<std::size_t>(n0) * 64u + 32u + lane);
  uint4 u0_1 = k1_ld_ca16(uq + static_cast<std::size_t>(n0) * 1024u + 512u + lane * 16u);
  unsigned short us0_1 = __ldg(us + static_cast<std::size_t>(n0) * 64u + 32u + lane);

  uint4 g1_0 = k1_ld_ca16(gq + static_cast<std::size_t>(n1) * 1024u + lane * 16u);
  unsigned short gs1_0 = __ldg(gs + static_cast<std::size_t>(n1) * 64u + lane);
  uint4 u1_0 = k1_ld_ca16(uq + static_cast<std::size_t>(n1) * 1024u + lane * 16u);
  unsigned short us1_0 = __ldg(us + static_cast<std::size_t>(n1) * 64u + lane);

  uint4 g1_1 = k1_ld_ca16(gq + static_cast<std::size_t>(n1) * 1024u + 512u + lane * 16u);
  unsigned short gs1_1 = __ldg(gs + static_cast<std::size_t>(n1) * 64u + 32u + lane);
  uint4 u1_1 = k1_ld_ca16(uq + static_cast<std::size_t>(n1) * 1024u + 512u + lane * 16u);
  unsigned short us1_1 = __ldg(us + static_cast<std::size_t>(n1) * 64u + 32u + lane);

  auto finish = [&](std::uint32_t n, uint4 gw0, unsigned short gsc0, uint4 gw1, unsigned short gsc1,
                    uint4 uw0, unsigned short usc0, uint4 uw1, unsigned short usc1) {
    float dg = k1_dot32_nvfp4(gw0, gsc0, ap0) + k1_dot32_nvfp4(gw1, gsc1, ap1);
    float du = k1_dot32_nvfp4(uw0, usc0, ap0) + k1_dot32_nvfp4(uw1, usc1, ap1);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dg += __shfl_xor_sync(0xFFFFFFFFu, dg, off);
      du += __shfl_xor_sync(0xFFFFFFFFu, du, off);
    }
    if (lane == 0u) {
      const float gval = __bfloat162float(__float2bfloat16_rn(dg * gs2));
      const float uval = __bfloat162float(__float2bfloat16_rn(du * us2));
      const float silu = gval / (1.0f + __expf(-gval));
      act_out[static_cast<std::size_t>(s) * I + n] = __float2bfloat16_rn(silu * uval);
    }
  };
  finish(n0, g0_0, gs0_0, g0_1, gs0_1, u0_0, us0_0, u0_1, us0_1);
  finish(n1, g1_0, gs1_0, g1_1, gs1_1, u1_0, us1_0, u1_1, us1_1);
}

// Kernel 2 (K=1, H=2048, I=512, 9 experts):
//   Super-fused Down Projection + Weighted Top-8 Reduce + Shared Sigmoid Blend + Residual Add
//   + Optional Direct DSpark Tap Store (ZERO tc3_slots / shared_out DRAM!).
//   Grid: (256, 1, 1), Block: (256, 1, 1) (8 warps/CTA = 2048 warps = 42.7 warps/SM -> max LPDDR5X MLP!).
__global__ void __launch_bounds__(256, 2) minicpmo_moe_k1_down_blend_resid_kernel(
    const __nv_bfloat16* __restrict__ act_in,          // [9, 512]
    const std::uint32_t* __restrict__ topk_ids,        // [8]
    const float* __restrict__ topk_weights,            // [8]
    const float* __restrict__ d_sh_sig,                // [1]
    const unsigned long long* __restrict__ down_q_ptrs,
    const unsigned long long* __restrict__ down_s_ptrs,
    const float* __restrict__ down_s2_vals,
    const unsigned char* __restrict__ sh_down_q, const unsigned char* __restrict__ sh_down_s,
    float sh_down_s2, __nv_bfloat16* __restrict__ hidden_inout,
    __nv_bfloat16* __restrict__ dspark_tap_out) {
  atlas_pdl_enter();
  constexpr std::uint32_t I = 512u;

  __shared__ __align__(16) __nv_bfloat16 s_act[9][I];
  __shared__ const unsigned char* s_dq[9];
  __shared__ const unsigned char* s_ds[9];
  __shared__ float s_s2[9];
  __shared__ float s_wt[9];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;

  const auto* src_act = reinterpret_cast<const uint4*>(act_in);
  auto* dst_act = reinterpret_cast<uint4*>(&s_act[0][0]);
  for (std::uint32_t i = tid; i < 9u * (I >> 3); i += 256u) {
    dst_act[i] = __ldg(&src_act[i]);
  }
  if (tid < 9u) {
    if (tid < 8u) {
      const std::uint32_t e = topk_ids[tid];
      s_dq[tid] = reinterpret_cast<const unsigned char*>(down_q_ptrs[e]);
      s_ds[tid] = reinterpret_cast<const unsigned char*>(down_s_ptrs[e]);
      s_s2[tid] = down_s2_vals[e] * 16384.0f;
      s_wt[tid] = topk_weights[tid];
    } else {
      s_dq[8] = sh_down_q;
      s_ds[8] = sh_down_s;
      s_s2[8] = sh_down_s2 * 16384.0f;
      s_wt[8] = d_sh_sig[0];
    }
  }
  __syncthreads();

  const std::uint32_t col = blockIdx.x * 8u + warp;
  const std::size_t q_off = static_cast<std::size_t>(col) * (I >> 1) + lane * 8u;
  const std::size_t s_off = static_cast<std::size_t>(col) * (I >> 4) + lane;
  uint2 cur_w = k1_ld_ca8(s_dq[0] + q_off);
  unsigned char cur_sc = __ldg(s_ds[0] + s_off);
  float routed_acc = 0.0f;
  float sh_val = 0.0f;

#pragma unroll
  for (int s = 0; s < 9; ++s) {
    uint2 nxt_w{};
    unsigned char nxt_sc = 0;
    if (s + 1 < 9) {
      nxt_w = k1_ld_ca8(s_dq[s + 1] + q_off);
      nxt_sc = __ldg(s_ds[s + 1] + s_off);
    }
    float d = k1_dot16_nvfp4(cur_w.x, cur_w.y, cur_sc, &s_act[s][lane * 16u]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, off);
    if (lane == 0u) {
      const float v = __bfloat162float(__float2bfloat16_rn(d * s_s2[s]));
      if (s < 8) routed_acc += s_wt[s] * v;
      else sh_val = s_wt[8] * v;
    }
    cur_w = nxt_w;
    cur_sc = nxt_sc;
  }

  if (lane == 0u) {
    const float routed_bf = __bfloat162float(__float2bfloat16_rn(routed_acc));
    const float moe_bf = __bfloat162float(__float2bfloat16_rn(routed_bf + sh_val));
    const float h_old = __bfloat162float(hidden_inout[col]);
    const __nv_bfloat16 h_new = __float2bfloat16_rn(h_old + moe_bf);
    hidden_inout[col] = h_new;
    if (dspark_tap_out != nullptr) dspark_tap_out[col] = h_new;
  }
}

void launch_moe_router_k1_fused(const void* normed_bf16, const void* router_w_bf16,
                                float* logits_scratch, std::uint32_t* done_cnt,
                                std::uint32_t* topk_ids, float* topk_weights, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  launch_pdl(minicpmo_router_k1_gemv_softmax_topk_kernel, dim3(128u, 1u, 1u), dim3(128u, 1u, 1u),
             0u, s, static_cast<const __nv_bfloat16*>(normed_bf16),
             static_cast<const __nv_bfloat16*>(router_w_bf16), logits_scratch, done_cnt, topk_ids,
             topk_weights);
}

void launch_moe_decode_tc3_fused(
    const void* normed_bf16, const std::uint32_t* topk_ids, const float* topk_weights,
    const MoeRoutedLayerPtrs& routed, const Nvfp4LinearView& sh_gate, const Nvfp4LinearView& sh_up,
    const Nvfp4LinearView& sh_down, const void* shared_gate_w_bf16, std::uint32_t* tc3_ws,
    void* tc3_act_bf16, void* tc3_slots_bf16, void* shared_out_bf16, void* hidden_inout_bf16,
    void* dspark_tap_out_opt, const void* next_norm_w_opt, void* next_normed_out_opt,
    std::uint32_t num_rows, std::uint32_t top_k, std::uint32_t hidden, float rms_eps,
    void* stream) {
  if (num_rows == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);

  static const bool allow_k1_gemv = []() {
    const char* e = std::getenv("GLITTER_MINICPMO_MOE_K1");
    return !(e && std::strcmp(e, "0") == 0);
  }();
  if (allow_k1_gemv && num_rows == 1u && hidden == 2048u && top_k == 8u && sh_gate.q != nullptr &&
      sh_up.q != nullptr && sh_down.q != nullptr) {
    float* d_sh_sig = reinterpret_cast<float*>(tc3_ws);
    launch_pdl(minicpmo_moe_k1_gate_up_silu_kernel, dim3(64u, 9u, 1u), dim3(128u, 1u, 1u), 0u, s,
               static_cast<const __nv_bfloat16*>(normed_bf16), topk_ids,
               reinterpret_cast<const unsigned long long*>(routed.gate_q_ptrs),
               reinterpret_cast<const unsigned long long*>(routed.gate_sc_ptrs), routed.gate_s2,
               reinterpret_cast<const unsigned long long*>(routed.up_q_ptrs),
               reinterpret_cast<const unsigned long long*>(routed.up_sc_ptrs), routed.up_s2,
               sh_gate.q, sh_gate.s, sh_gate.s2, sh_up.q, sh_up.s, sh_up.s2,
               static_cast<const __nv_bfloat16*>(shared_gate_w_bf16), d_sh_sig,
               static_cast<__nv_bfloat16*>(tc3_act_bf16));

    launch_pdl(minicpmo_moe_k1_down_blend_resid_kernel, dim3(256u, 1u, 1u), dim3(256u, 1u, 1u), 0u,
               s, static_cast<const __nv_bfloat16*>(tc3_act_bf16), topk_ids, topk_weights, d_sh_sig,
               reinterpret_cast<const unsigned long long*>(routed.down_q_ptrs),
               reinterpret_cast<const unsigned long long*>(routed.down_sc_ptrs), routed.down_s2,
               sh_down.q, sh_down.s, sh_down.s2, static_cast<__nv_bfloat16*>(hidden_inout_bf16),
               static_cast<__nv_bfloat16*>(dspark_tap_out_opt));

    if (next_norm_w_opt != nullptr && next_normed_out_opt != nullptr) {
      launch_rms_norm_offset(hidden_inout_bf16, next_norm_w_opt, next_normed_out_opt, 1u, hidden,
                             rms_eps, stream);
    }
    return;
  }

  constexpr std::uint32_t kTc3PersistentCtas = 96u;  // 2 CTAs/SM across GB10's 48 SMs

  // Persistent TC3 fuses ALL 8 routed experts + shared expert gate/up/SiLU/down in ONE launch!
  const unsigned int has_shared = (num_rows <= 64u && sh_gate.q != nullptr) ? 1u : 0u;
  launch_pdl(minicpmo_moe_c8_tc3_plan128, dim3(1u, 1u, 1u), dim3(1024u, 1u, 1u), 0u, s, topk_ids,
             reinterpret_cast<const unsigned long long*>(routed.gate_q_ptrs), tc3_ws, top_k,
             num_rows, has_shared);

  launch_pdl(minicpmo_moe_c8_tc3_nc, dim3(kTc3PersistentCtas, 1u, 1u), dim3(256u, 1u, 1u), 0u, s,
             static_cast<const __nv_bfloat16*>(normed_bf16),
             reinterpret_cast<const unsigned long long*>(routed.gate_q_ptrs),
             reinterpret_cast<const unsigned long long*>(routed.gate_sc_ptrs), routed.gate_s2,
             reinterpret_cast<const unsigned long long*>(routed.up_q_ptrs),
             reinterpret_cast<const unsigned long long*>(routed.up_sc_ptrs), routed.up_s2,
             reinterpret_cast<const unsigned long long*>(routed.down_q_ptrs),
             reinterpret_cast<const unsigned long long*>(routed.down_sc_ptrs), routed.down_s2,
             has_shared ? sh_gate.q : nullptr, has_shared ? sh_gate.s : nullptr, sh_gate.s2,
             has_shared ? sh_up.q : nullptr, has_shared ? sh_up.s : nullptr, sh_up.s2,
             has_shared ? sh_down.q : nullptr, has_shared ? sh_down.s : nullptr, sh_down.s2, tc3_ws,
             static_cast<__nv_bfloat16*>(tc3_act_bf16), static_cast<__nv_bfloat16*>(tc3_slots_bf16),
             has_shared ? static_cast<__nv_bfloat16*>(shared_out_bf16) : nullptr, top_k, num_rows);

  launch_pdl(minicpmo_moe_tc3_blend_resid_tap_norm_kernel, dim3(num_rows, 1u, 1u),
             dim3(hidden / 8u, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(tc3_slots_bf16),
             topk_weights, static_cast<const __nv_bfloat16*>(shared_out_bf16),
             static_cast<const __nv_bfloat16*>(normed_bf16),
             static_cast<const __nv_bfloat16*>(shared_gate_w_bf16),
             static_cast<__nv_bfloat16*>(hidden_inout_bf16),
             static_cast<__nv_bfloat16*>(dspark_tap_out_opt),
             static_cast<const __nv_bfloat16*>(next_norm_w_opt),
             static_cast<__nv_bfloat16*>(next_normed_out_opt), hidden, top_k, rms_eps);
}

}  // namespace glitter::minicpmo
