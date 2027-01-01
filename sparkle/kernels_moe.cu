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
#define moe_w4a4_gate_up_silu_bm128_bn256_tiled minicpmo_moe_w4a4_gate_up_silu_bm128_bn256_tiled
#define moe_w4a4_down_bm128_bn256_tiled minicpmo_moe_w4a4_down_bm128_bn256_tiled
#define moe_w4a4_down_int8_tiled minicpmo_moe_w4a4_down_int8_tiled
#define moe_w4a4_down_fp8_g16_tiled minicpmo_moe_w4a4_down_fp8_g16_tiled
#define moe_w4a4_down_fp8_g64_tiled minicpmo_moe_w4a4_down_fp8_g64_tiled
#define moe_w4a4_sh_gate_up_silu minicpmo_moe_w4a4_sh_gate_up_silu
#define moe_w4a4_sh_down_bf16_128_2bar minicpmo_moe_w4a4_sh_down_bf16_128_2bar
#define moe_w4a4_sh_down_int8_g16_128_2bar minicpmo_moe_w4a4_sh_down_int8_g16_128_2bar
#define moe_w4a4_dense_128x128_2bar_g0 minicpmo_moe_w4a4_dense_128x128_2bar_g0
#define moe_w4a4_dense_128x128_2bar_g8 minicpmo_moe_w4a4_dense_128x128_2bar_g8
#define moe_w4a4_dense_128x128_2bar_g8_resid minicpmo_moe_w4a4_dense_128x128_2bar_g8_resid
#define moe_w4a4_dense_128x128_2bar_hm_i8 minicpmo_moe_w4a4_dense_128x128_2bar_hm_i8
#define moe_w4a4_dense_128x128_2bar_hm_qkv_bf16_z_i8 minicpmo_moe_w4a4_dense_128x128_2bar_hm_qkv_bf16_z_i8
#define moe_w4a4_down_int6_g16_2bar_tiled minicpmo_moe_w4a4_down_int6_g16_2bar_tiled
#define moe_w4a4_sh_down_fp8_g64 minicpmo_moe_w4a4_sh_down_fp8_g64
#define moe_q38_unpermute_blend minicpmo_moe_q38_unpermute_blend
#define qwen4exp_moe_c8_tc3_plan minicpmo_moe_c8_tc3_plan
#define qwen4exp_moe_c8_tc3 minicpmo_moe_c8_tc3
#define qwen4exp_moe_c8_tc3_nc minicpmo_moe_c8_tc3_nc
#define qwen4exp_moe_c8_tc3_nc_m8 minicpmo_moe_c8_tc3_nc_m8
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

// ── Wave P6-2A 48-CTA Parallel Histogram + Strict Descending Expert Sort + 48-CTA Scatter ──
// Replaces 1-CTA count_sort (6.02 ms -> ~0.4 ms across 40L!) AND emits tile_desc_128 sorted
// strictly descending by expert row count M_e (-8 ms in gate_up via wave-tail elimination!).
// Reuses the first 48 * 256 * 4 = 49,152 B of `expert_down_bf16` (idle before down GEMM).
static constexpr std::uint32_t kMoeSortCtas = 48u;

__global__ void __launch_bounds__(256) minicpmo_moe_hist48_kernel(
    const std::uint32_t* __restrict__ topk_ids, unsigned int* __restrict__ block_hist,
    std::uint32_t slots, std::uint32_t num_experts) {
  atlas_pdl_enter();
  __shared__ unsigned int s_cnt[256];
  const std::uint32_t b = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  s_cnt[tid] = 0u;
  __syncthreads();

  const std::uint32_t per = (slots + kMoeSortCtas - 1u) / kMoeSortCtas;
  const std::uint32_t s0 = b * per;
  const std::uint32_t s1 = min(slots, s0 + per);
  for (std::uint32_t s = s0 + tid; s < s1; s += 256u) {
    const std::uint32_t e = topk_ids[s];
    if (e < num_experts) atomicAdd(&s_cnt[e], 1u);
  }
  __syncthreads();
  block_hist[b * 256u + tid] = s_cnt[tid];
}

__global__ void __launch_bounds__(256) minicpmo_moe_prefix_desc_tiles_kernel(
    unsigned int* __restrict__ block_hist, int* __restrict__ expert_offsets,
    std::uint32_t* __restrict__ tile_desc_128_opt, std::uint32_t* __restrict__ tile_cnt_opt,
    std::uint32_t num_experts) {
  atlas_pdl_enter();
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;

  unsigned int my_cnt = 0u;
  if (tid < num_experts) {
#pragma unroll 4
    for (std::uint32_t b = 0u; b < kMoeSortCtas; ++b) {
      const unsigned int c = block_hist[b * 256u + tid];
      block_hist[b * 256u + tid] = my_cnt;
      my_cnt += c;
    }
  }

  // Parallel 256-element exclusive prefix sum across experts (8 warps)
  unsigned int wscan = my_cnt;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const unsigned int v = __shfl_up_sync(0xFFFFFFFFu, wscan, off);
    if (lane >= static_cast<std::uint32_t>(off)) wscan += v;
  }
  __shared__ unsigned int s_wsum[8];
  if (lane == 31u) s_wsum[warp] = wscan;
  __syncthreads();
  if (tid < 8u) {
    unsigned int v = s_wsum[tid];
    const unsigned int v1 = __shfl_up_sync(0xFFu, v, 1);
    if (tid >= 1u) v += v1;
    const unsigned int v2 = __shfl_up_sync(0xFFu, v, 2);
    if (tid >= 2u) v += v2;
    const unsigned int v4 = __shfl_up_sync(0xFFu, v, 4);
    if (tid >= 4u) v += v4;
    s_wsum[tid] = v;
  }
  __syncthreads();
  const unsigned int wbase = (warp > 0u) ? s_wsum[warp - 1u] : 0u;
  const unsigned int excl_off = wbase + wscan - my_cnt;

  if (tid < num_experts) {
    expert_offsets[tid] = static_cast<int>(excl_off);
    if (tid + 1u == num_experts) expert_offsets[num_experts] = static_cast<int>(excl_off + my_cnt);
#pragma unroll 4
    for (std::uint32_t b = 0u; b < kMoeSortCtas; ++b) {
      block_hist[b * 256u + tid] += excl_off;
    }
  }

  if (tile_desc_128_opt == nullptr || tile_cnt_opt == nullptr) return;

  // Strict descending sort of 256 experts by row count `my_cnt` (tie-break: lower expert id)
  __shared__ unsigned int s_key[256];
  s_key[tid] = (tid < num_experts && my_cnt > 0u) ? ((my_cnt << 8) | (255u - tid)) : 0u;
  __syncthreads();

  for (unsigned int sz = 2u; sz <= 256u; sz <<= 1) {
    for (unsigned int st = sz >> 1; st > 0u; st >>= 1) {
      const unsigned int partner = tid ^ st;
      if (partner > tid) {
        const bool desc = ((tid & sz) == 0u);
        const unsigned int a = s_key[tid];
        const unsigned int b = s_key[partner];
        if (desc ? (a < b) : (a > b)) {
          s_key[tid] = b;
          s_key[partner] = a;
        }
      }
      __syncthreads();
    }
  }

  const unsigned int sorted_k = s_key[tid];
  const unsigned int sorted_cnt = sorted_k >> 8;
  const unsigned int sorted_e = 255u - (sorted_k & 255u);
  const unsigned int my_tiles = (sorted_cnt > 0u) ? ((sorted_cnt + 127u) >> 7) : 0u;

  unsigned int tscan = my_tiles;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const unsigned int v = __shfl_up_sync(0xFFFFFFFFu, tscan, off);
    if (lane >= static_cast<std::uint32_t>(off)) tscan += v;
  }
  if (lane == 31u) s_wsum[warp] = tscan;
  __syncthreads();
  if (tid < 8u) {
    unsigned int v = s_wsum[tid];
    const unsigned int v1 = __shfl_up_sync(0xFFu, v, 1);
    if (tid >= 1u) v += v1;
    const unsigned int v2 = __shfl_up_sync(0xFFu, v, 2);
    if (tid >= 2u) v += v2;
    const unsigned int v4 = __shfl_up_sync(0xFFu, v, 4);
    if (tid >= 4u) v += v4;
    s_wsum[tid] = v;
  }
  __syncthreads();
  const unsigned int tbase = (warp > 0u) ? s_wsum[warp - 1u] : 0u;
  const unsigned int t_off = tbase + tscan - my_tiles;
  if (tid == 255u) tile_cnt_opt[1] = tbase + tscan;

  for (unsigned int ti = 0u; ti < my_tiles; ++ti) {
    tile_desc_128_opt[t_off + ti] = (sorted_e << 16) | ti;
  }
}

__global__ void __launch_bounds__(256) minicpmo_moe_scatter48_kernel(
    const std::uint32_t* __restrict__ topk_ids, const unsigned int* __restrict__ block_hist,
    int* __restrict__ sorted_token_ids, int* __restrict__ token_to_perm, std::uint32_t slots,
    std::uint32_t num_experts, std::uint32_t top_k) {
  atlas_pdl_enter();
  __shared__ unsigned int s_cur[256];
  const std::uint32_t b = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  s_cur[tid] = block_hist[b * 256u + tid];
  __syncthreads();

  const std::uint32_t per = (slots + kMoeSortCtas - 1u) / kMoeSortCtas;
  const std::uint32_t s0 = b * per;
  const std::uint32_t s1 = min(slots, s0 + per);
  for (std::uint32_t s = s0 + tid; s < s1; s += 256u) {
    const std::uint32_t e = topk_ids[s];
    if (e < num_experts) {
      const unsigned int pos = atomicAdd(&s_cur[e], 1u);
      sorted_token_ids[pos] = static_cast<int>(s / top_k);
      if (token_to_perm != nullptr) token_to_perm[s] = static_cast<int>(pos);
    } else if (token_to_perm != nullptr) {
      token_to_perm[s] = 0;
    }
  }
}

__global__ void minicpmo_moe_count_sort_kernel(const std::uint32_t* __restrict__ topk_ids,
                                               const float* __restrict__ topk_weights_opt,
                                               int* __restrict__ expert_offsets,
                                               int* __restrict__ sorted_token_ids,
                                               int* __restrict__ token_to_perm,
                                               float* __restrict__ sorted_weights_opt,
                                               std::uint32_t* __restrict__ tile_desc_64_opt,
                                               std::uint32_t* __restrict__ tile_desc_128_opt,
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

    if (tile_cnt_opt != nullptr) {
      if (tile_desc_64_opt != nullptr) {
        std::uint32_t nt64 = 0u;
        for (std::uint32_t e = 0u; e < num_experts; ++e) {
          const std::uint32_t c = s_cnt[e];
          if (c > 64u) {
            const std::uint32_t t_e = (c + 63u) >> 6;
            for (std::uint32_t ti = 0u; ti < t_e; ++ti) tile_desc_64_opt[nt64++] = (e << 16) | ti;
          }
        }
        for (std::uint32_t e = 0u; e < num_experts; ++e) {
          const std::uint32_t c = s_cnt[e];
          if (c > 0u && c <= 64u) tile_desc_64_opt[nt64++] = (e << 16);
        }
        tile_cnt_opt[0] = nt64;
      }
      if (tile_desc_128_opt != nullptr) {
        std::uint32_t nt128 = 0u;
        for (std::uint32_t e = 0u; e < num_experts; ++e) {
          const std::uint32_t c = s_cnt[e];
          if (c > 128u) {
            const std::uint32_t t_e = (c + 127u) >> 7;
            for (std::uint32_t ti = 0u; ti < t_e; ++ti) tile_desc_128_opt[nt128++] = (e << 16) | ti;
          }
        }
        for (std::uint32_t e = 0u; e < num_experts; ++e) {
          const std::uint32_t c = s_cnt[e];
          if (c > 0u && c <= 128u) tile_desc_128_opt[nt128++] = (e << 16);
        }
        tile_cnt_opt[1] = nt128;
      }
    }
  }
  __syncthreads();

  for (std::uint32_t s = tid; s < slots; s += blockDim.x) {
    const std::uint32_t e = topk_ids[s];
    if (e < num_experts) {
      const unsigned int pos = atomicAdd(&s_cur[e], 1u);
      sorted_token_ids[pos] = static_cast<int>(s / top_k);
      if (sorted_weights_opt != nullptr && topk_weights_opt != nullptr) {
        sorted_weights_opt[pos] = topk_weights_opt[s];
      } else if (token_to_perm != nullptr) {
        token_to_perm[s] = static_cast<int>(pos);
      }
    } else if (sorted_weights_opt == nullptr && token_to_perm != nullptr) {
      token_to_perm[s] = 0;
    }
  }
}

__device__ __forceinline__ std::size_t moe_sf_swz_off(unsigned int r, unsigned int kb,
                                                      unsigned int k_pad) {
  return (static_cast<std::size_t>(r >> 7) * (k_pad >> 2) + (kb >> 2)) * 512u + (r & 31u) * 16u +
         ((r >> 5) & 3u) * 4u + (kb & 3u);
}

__device__ __forceinline__ unsigned int moe_f32_to_e4m3_fast(float v, float& decoded_out) {
  unsigned short h8;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h8) : "f"(0.0f), "f"(v));
  unsigned int f16x2;
  asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(h8));
  decoded_out = __half2float(__ushort_as_half(static_cast<unsigned short>(f16x2 & 0xFFFFu)));
  return static_cast<unsigned int>(h8 & 0xFFu);
}

// ── Wave P6-3 SM121 NVFP4 `m16n8k64` (472-TFLOPs!) BM=128, BN=256, BK=128 Fused Router ──
// Reads ALREADY-QUANTIZED `d_act_fp4_` + `d_moe_a_sc_` (18.9 MB L2-hot, skips 33.6 MB FP8 write
// in `pnorm`!) against per-row-s2 NVFP4 router weights (288 KB/L). Kill-switch: NVFP4_ROUTER=0.
struct __align__(16) FusedRouterNvfp4Smem {
  union {
    struct {
      unsigned char a[2][128][64];     // 16,384 B
      unsigned char b[2][256][64];     // 32,768 B
      unsigned char as[2][128][8];     //  2,048 B
      unsigned char bs[2][256][8];     //  4,096 B
    } g;                               // 55,296 B
    struct {
      float logits[64][256];           // 65,536 B
      float pick_v[16][8];             //    512 B
    } ep;                              // 66,048 B
  } u;
  float w_alpha[256];                  //  1,024 B -> Total = 67,072 B <= 101,376 B!
};
static_assert(sizeof(FusedRouterNvfp4Smem) <= 101376u, "FusedRouterNvfp4Smem fits 99 KB SM121 SMEM");

__global__ void __launch_bounds__(512, 1) minicpmo_fused_router_nvfp4_gemm_softmax_topk_kernel(
    const std::uint8_t* __restrict__ A,         // [num_tokens, 1024] nvfp4
    const std::uint8_t* __restrict__ As,        // [num_tokens, 128] linear ue4m3
    const std::uint8_t* __restrict__ W,         // [256, 1024] nvfp4
    const std::uint8_t* __restrict__ Ws,        // [256, 128] linear ue4m3
    const float* __restrict__ W_s2,             // [256] per-row s2
    const float a_g_scale,                      // kW4A4ActG
    std::uint32_t* __restrict__ topk_ids,       // [num_tokens, 8]
    float* __restrict__ topk_weights,           // [num_tokens, 8]
    std::uint32_t num_tokens) {
  atlas_pdl_enter();
  const std::uint32_t t0 = blockIdx.x * 128u;
  if (t0 >= num_tokens) return;
  const unsigned int count = (num_tokens - t0 < 128u) ? (num_tokens - t0) : 128u;

  extern __shared__ __align__(16) unsigned char raw_rtr_fp4_smem[];
  auto& sm = *reinterpret_cast<FusedRouterNvfp4Smem*>(raw_rtr_fp4_smem);

  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int q = lane >> 2;
  const unsigned int c = lane & 3u;
  const unsigned int wm = warp & 1u;
  const unsigned int wn = warp >> 1;

  if (tid < 256u) sm.w_alpha[tid] = W_s2[tid] * a_g_scale;

  const unsigned long long pol_en = w4_pol_en();
  const unsigned long long pol_el = w4_pol_el();

  const unsigned int a_r = tid >> 2, a_j = tid & 3u;
  const bool a_ok = (a_r < count);
  const unsigned char* a_src = A + static_cast<std::size_t>(t0 + (a_ok ? a_r : 0u)) * 1024u + 16u * a_j;
  const unsigned int a_off = a_r * 64u + 16u * w4_swz(a_r, a_j);

  const unsigned int b0_col = tid >> 2, b0_j = tid & 3u;
  const unsigned char* b0_src = W + static_cast<std::size_t>(b0_col) * 1024u + 16u * b0_j;
  const unsigned int b0_off = b0_col * 64u + 16u * w4_swz(b0_col, b0_j);

  const unsigned int b1_col = (512u + tid) >> 2, b1_j = tid & 3u;
  const unsigned char* b1_src = W + static_cast<std::size_t>(b1_col) * 1024u + 16u * b1_j;
  const unsigned int b1_off = b1_col * 64u + 16u * w4_swz(b1_col, b1_j);

  const bool is_as = (tid < 128u);
  const bool as_ok = (tid < count);
  const bool is_bs = (tid >= 128u && tid < 384u);
  const unsigned int bs_col = tid - 128u;
  const unsigned char* s_src = is_as
      ? (As + static_cast<std::size_t>(t0 + (as_ok ? tid : 0u)) * 128u)
      : (Ws + static_cast<std::size_t>(bs_col) * 128u);

  auto issue = [&](unsigned int s, unsigned int buf) __attribute__((always_inline)) {
    const unsigned int kb = s * 64u;
    w4_cp16(&sm.u.g.a[buf][0][0] + a_off, a_src + kb, a_ok, pol_en);
    w4_cp16(&sm.u.g.b[buf][0][0] + b0_off, b0_src + kb, true, pol_el);
    w4_cp16(&sm.u.g.b[buf][0][0] + b1_off, b1_src + kb, true, pol_el);
    if (is_as) w4_cps<8>(&sm.u.g.as[buf][tid][0], s_src + s * 8u, as_ok);
    else if (is_bs) w4_cps<8>(&sm.u.g.bs[buf][bs_col][0], s_src + s * 8u, true);
    asm volatile("cp.async.commit_group;");
  };

  float acc[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

  const unsigned int mp = lane >> 3;
  const unsigned int nl0 = wn * 32u + (mp >> 1) * 8u + (lane & 7u);
  const unsigned int nl1 = nl0 + 16u;
  const unsigned int rl_base = wm * 64u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
  const unsigned int ra_base = wm * 64u + q + 8u * (c & 1u);

  issue(0u, 0u);
  for (unsigned int s = 0u; s < 16u; ++s) {
    const unsigned int buf = s & 1u;
    if (s + 1u < 16u) issue(s + 1u, buf ^ 1u);
    else asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 1;");
    __syncthreads();

#pragma unroll
    for (unsigned int kk = 0u; kk < 2u; ++kk) {
      const unsigned int j0 = 2u * kk, j1 = j0 + 1u, sk = 4u * kk;
      const unsigned int jb = (mp & 1u) ? j1 : j0;
      const unsigned int ja = (lane >> 4) ? j1 : j0;
      unsigned int b[4][2], sfb[4];
      w4_ldsm_x4(&sm.u.g.b[buf][nl0][16u * w4_swz(nl0, jb)], b[0][0], b[0][1], b[1][0], b[1][1]);
      w4_ldsm_x4(&sm.u.g.b[buf][nl1][16u * w4_swz(nl1, jb)], b[2][0], b[2][1], b[3][0], b[3][1]);
#pragma unroll
      for (unsigned int j = 0u; j < 4u; ++j) {
        sfb[j] = *reinterpret_cast<const unsigned int*>(&sm.u.g.bs[buf][wn * 32u + j * 8u + q][sk]);
      }
      unsigned int a0, a1, a2, a3, sfa;
      w4_ldsm_x4(&sm.u.g.a[buf][rl_base][16u * w4_swz(rl_base, ja)], a0, a1, a2, a3);
      sfa = *reinterpret_cast<const unsigned int*>(&sm.u.g.as[buf][ra_base][sk]);
#pragma unroll
      for (unsigned int mt = 0u; mt < 4u; ++mt) {
        unsigned int na0, na1, na2, na3, nsfa;
        if (mt + 1u < 4u) {
          const unsigned int nrl = rl_base + (mt + 1u) * 16u;
          w4_ldsm_x4(&sm.u.g.a[buf][nrl][16u * w4_swz(nrl, ja)], na0, na1, na2, na3);
          nsfa = *reinterpret_cast<const unsigned int*>(&sm.u.g.as[buf][ra_base + (mt + 1u) * 16u][sk]);
        }
#pragma unroll
        for (unsigned int j = 0u; j < 4u; ++j) {
          w4_mma(acc[mt * 4u + j], a0, a1, a2, a3, b[j][0], b[j][1], sfa, sfb[j]);
        }
        a0 = na0; a1 = na1; a2 = na2; a3 = na3; sfa = nsfa;
      }
    }
    __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;");

#pragma unroll
  for (unsigned int pass = 0u; pass < 2u; ++pass) {
    __syncthreads();
    if (wm == pass) {
#pragma unroll
      for (unsigned int mt = 0u; mt < 4u; ++mt) {
        const unsigned int r_row = mt * 16u + q;
#pragma unroll
        for (unsigned int j = 0u; j < 4u; ++j) {
          const unsigned int c0 = wn * 32u + j * 8u + 2u * c;
          const float al0 = sm.w_alpha[c0];
          const float al1 = sm.w_alpha[c0 + 1u];
          sm.u.ep.logits[r_row][c0] = acc[mt * 4u + j][0] * al0;
          sm.u.ep.logits[r_row][c0 + 1u] = acc[mt * 4u + j][1] * al1;
          sm.u.ep.logits[r_row + 8u][c0] = acc[mt * 4u + j][2] * al0;
          sm.u.ep.logits[r_row + 8u][c0 + 1u] = acc[mt * 4u + j][3] * al1;
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (unsigned int ri = 0u; ri < 4u; ++ri) {
      const unsigned int r = warp * 4u + ri;
      const unsigned int tok = t0 + pass * 64u + r;
      if (tok >= num_tokens) break;
      const float4 v0 = *reinterpret_cast<const float4*>(&sm.u.ep.logits[r][lane * 8u]);
      const float4 v1 = *reinterpret_cast<const float4*>(&sm.u.ep.logits[r][lane * 8u + 4u]);
      float vals[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
      float mx = fmaxf(fmaxf(fmaxf(vals[0], vals[1]), fmaxf(vals[2], vals[3])),
                       fmaxf(fmaxf(vals[4], vals[5]), fmaxf(vals[6], vals[7])));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));

      float sm_v = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        vals[j] = __expf(vals[j] - mx);
        sm_v += vals[j];
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) sm_v += __shfl_xor_sync(0xFFFFFFFFu, sm_v, off);
      const float inv_sm = (sm_v > 0.0f) ? (1.0f / sm_v) : 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) vals[j] *= inv_sm;

      const std::size_t out_off = static_cast<std::size_t>(tok) * 8u;
      float top_sum = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float bv = vals[0];
        unsigned int bi = lane * 8u;
#pragma unroll
        for (int j = 1; j < 8; ++j) {
          if (vals[j] > bv) {
            bv = vals[j];
            bi = lane * 8u + static_cast<unsigned int>(j);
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
        const unsigned int win_id = __shfl_sync(0xFFFFFFFFu, bi, 0);
        const float win_v = __shfl_sync(0xFFFFFFFFu, bv, 0);
        if (lane == 0u) {
          topk_ids[out_off + k] = win_id;
          sm.u.ep.pick_v[warp][k] = win_v;
          top_sum += win_v;
        }
        if ((win_id >> 3) == lane) {
          const unsigned int sub_j = win_id & 7u;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            if (static_cast<unsigned int>(j) == sub_j) vals[j] = -FLT_MAX;
          }
        }
      }
      if (lane == 0u) {
        const float inv = (top_sum > 0.0f) ? (1.0f / top_sum) : 0.125f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          topk_weights[out_off + k] = sm.u.ep.pick_v[warp][k] * inv;
        }
      }
    }
  }
}

// ── Wave P6-2B SM121 FP8 `m16n8k32` (254-TFLOPs!) BM=128, BN=256, BK=128 Fused Router ──
// Reads 32 MB FP8 `A` + 512 KB FP8 `W` (2x lower DRAM, 2x higher TC rate, half K-stages!).
struct __align__(16) FusedRouterFp8Smem {
  union {
    struct {
      unsigned char a[2][128][128];    // 32,768 B (XOR-swz: c16 ^ ((r & 7) << 4))
      unsigned char w[2][256][128];    // 65,536 B (XOR-swz: c16 ^ ((r & 7) << 4))
    } g;                               // 98,304 B
    struct {
      float logits[64][256];           // 65,536 B
      float pick_v[16][8];             //    512 B
    } ep;
  } u;
  float a_sc[128];                     //    512 B
  float w_sc[256];                     //  1,024 B -> Total = 99,840 B <= 101,376 B!
};
static_assert(sizeof(FusedRouterFp8Smem) <= 101376u, "FusedRouterFp8Smem fits 99 KB SM121 SMEM");

__global__ void __launch_bounds__(512, 1) minicpmo_fused_router_fp8_gemm_softmax_topk_kernel(
    const std::uint8_t* __restrict__ A,         // [num_tokens, 2048] fp8 e4m3
    const float* __restrict__ A_sc,             // [num_tokens]
    const std::uint8_t* __restrict__ W,         // [256, 2048] fp8 e4m3
    const float* __restrict__ W_sc,             // [256]
    std::uint32_t* __restrict__ topk_ids,       // [num_tokens, 8]
    float* __restrict__ topk_weights,           // [num_tokens, 8]
    std::uint32_t num_tokens) {
  atlas_pdl_enter();
  const std::uint32_t t0 = blockIdx.x * 128u;
  if (t0 >= num_tokens) return;

  extern __shared__ __align__(16) unsigned char raw_rtr_fp8_smem[];
  auto& sm = *reinterpret_cast<FusedRouterFp8Smem*>(raw_rtr_fp8_smem);

  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int grp = lane >> 2;
  const unsigned int q = lane & 3u;
  const unsigned int wm = warp & 3u;
  const unsigned int wn = warp >> 2;

  if (tid < 128u) sm.a_sc[tid] = (t0 + tid < num_tokens) ? A_sc[t0 + tid] : 0.0f;
  if (tid < 256u) sm.w_sc[tid] = W_sc[tid];

  auto cp16_cg = [](void* dst, const void* src, bool ok) {
    const unsigned int d = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(d), "l"(src), "r"(ok ? 16 : 0));
  };
  auto cp16_ca = [](void* dst, const void* src) {
    const unsigned int d = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
  };

  // Wave P6-4: Hoist ALL base pointers & SMEM byte offsets out of the K-loop + 2bar overlap!
  const unsigned int r_c0 = tid >> 3, c16_c = (tid & 7u) << 4;
  const unsigned int r_c1 = r_c0 + 64u;
  const bool a_ok0 = (t0 + r_c0 < num_tokens);
  const bool a_ok1 = (t0 + r_c1 < num_tokens);
  const std::uint8_t* a0_src = A + static_cast<std::size_t>(a_ok0 ? (t0 + r_c0) : 0u) * 2048u + c16_c;
  const std::uint8_t* a1_src = A + static_cast<std::size_t>(a_ok1 ? (t0 + r_c1) : 0u) * 2048u + c16_c;
  const unsigned int a0_off = r_c0 * 128u + (c16_c ^ ((r_c0 & 7u) << 4));
  const unsigned int a1_off = r_c1 * 128u + (c16_c ^ ((r_c1 & 7u) << 4));
  const unsigned int e0 = r_c0, e1 = r_c0 + 64u, e2 = r_c0 + 128u, e3 = r_c0 + 192u;
  const std::uint8_t* w0_src = W + static_cast<std::size_t>(e0) * 2048u + c16_c;
  const std::uint8_t* w1_src = W + static_cast<std::size_t>(e1) * 2048u + c16_c;
  const std::uint8_t* w2_src = W + static_cast<std::size_t>(e2) * 2048u + c16_c;
  const std::uint8_t* w3_src = W + static_cast<std::size_t>(e3) * 2048u + c16_c;
  const unsigned int w0_off = e0 * 128u + (c16_c ^ ((e0 & 7u) << 4));
  const unsigned int w1_off = e1 * 128u + (c16_c ^ ((e1 & 7u) << 4));
  const unsigned int w2_off = e2 * 128u + (c16_c ^ ((e2 & 7u) << 4));
  const unsigned int w3_off = e3 * 128u + (c16_c ^ ((e3 & 7u) << 4));

  auto issue = [&](int s, int buf) __attribute__((always_inline)) {
    const unsigned int kb = static_cast<unsigned int>(s) * 128u;
    cp16_cg(&sm.u.g.a[buf][0][0] + a0_off, a0_src + kb, a_ok0);
    cp16_cg(&sm.u.g.a[buf][0][0] + a1_off, a1_src + kb, a_ok1);
    cp16_ca(&sm.u.g.w[buf][0][0] + w0_off, w0_src + kb);
    cp16_ca(&sm.u.g.w[buf][0][0] + w1_off, w1_src + kb);
    cp16_ca(&sm.u.g.w[buf][0][0] + w2_off, w2_src + kb);
    cp16_ca(&sm.u.g.w[buf][0][0] + w3_off, w3_src + kb);
    asm volatile("cp.async.commit_group;\n" ::);
  };

  float acc[2][8][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
    }
  }

  const unsigned int r_a0 = wm * 32u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
  const unsigned int r_a1 = r_a0 + 16u;
  const unsigned int a_swz = (r_a0 & 7u) << 4;
  const unsigned int x4_r = (lane & 7u) + ((lane >> 4) << 3);
  const unsigned int x4_c = ((lane >> 3) & 1u) << 4;
  const unsigned int b_swz = (x4_r & 7u) << 4;
  const unsigned int b_row_base = wn * 64u + x4_r;

  issue(0, 0);
  for (int s = 0; s < 16; ++s) {
    const int buf = s & 1;
    if (s + 1 < 16) issue(s + 1, buf ^ 1);
    else asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 1;\n" ::);
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const unsigned int k0 = static_cast<unsigned int>(kk) * 32u;
      const unsigned int c_a = (k0 + 16u * (lane >> 4)) ^ a_swz;
      unsigned int a00, a01, a02, a03, a10, a11, a12, a13;
      const unsigned int addr_a0 =
          static_cast<unsigned int>(__cvta_generic_to_shared(&sm.u.g.a[buf][r_a0][c_a]));
      const unsigned int addr_a1 =
          static_cast<unsigned int>(__cvta_generic_to_shared(&sm.u.g.a[buf][r_a1][c_a]));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a00), "=r"(a01), "=r"(a02), "=r"(a03) : "r"(addr_a0));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a10), "=r"(a11), "=r"(a12), "=r"(a13) : "r"(addr_a1));
      const unsigned int c_b = (k0 + x4_c) ^ b_swz;
      unsigned int b0, b1, b2, b3;
      {
        const unsigned int addr_b0 =
            static_cast<unsigned int>(__cvta_generic_to_shared(&sm.u.g.w[buf][b_row_base][c_b]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr_b0));
      }
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        unsigned int nb0, nb1, nb2, nb3;
        if (np + 1 < 4) {
          const unsigned int r_bn = b_row_base + static_cast<unsigned int>(np + 1) * 16u;
          const unsigned int addr_bn =
              static_cast<unsigned int>(__cvta_generic_to_shared(&sm.u.g.w[buf][r_bn][c_b]));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                       : "=r"(nb0), "=r"(nb1), "=r"(nb2), "=r"(nb3) : "r"(addr_bn));
        }
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(acc[0][2 * np][0]), "+f"(acc[0][2 * np][1]),
              "+f"(acc[0][2 * np][2]), "+f"(acc[0][2 * np][3])
            : "r"(a00), "r"(a01), "r"(a02), "r"(a03), "r"(b0), "r"(b1));
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(acc[1][2 * np][0]), "+f"(acc[1][2 * np][1]),
              "+f"(acc[1][2 * np][2]), "+f"(acc[1][2 * np][3])
            : "r"(a10), "r"(a11), "r"(a12), "r"(a13), "r"(b0), "r"(b1));
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(acc[0][2 * np + 1][0]), "+f"(acc[0][2 * np + 1][1]),
              "+f"(acc[0][2 * np + 1][2]), "+f"(acc[0][2 * np + 1][3])
            : "r"(a00), "r"(a01), "r"(a02), "r"(a03), "r"(b2), "r"(b3));
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(acc[1][2 * np + 1][0]), "+f"(acc[1][2 * np + 1][1]),
              "+f"(acc[1][2 * np + 1][2]), "+f"(acc[1][2 * np + 1][3])
            : "r"(a10), "r"(a11), "r"(a12), "r"(a13), "r"(b2), "r"(b3));
        b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
      }
    }
    __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;\n" ::);

#pragma unroll
  for (unsigned int pass = 0u; pass < 2u; ++pass) {
    __syncthreads();
    if ((wm >> 1) == pass) {
      const unsigned int local_r_base = (wm & 1u) * 32u;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const unsigned int r_row = local_r_base + static_cast<unsigned int>(mt) * 16u + grp;
        const float as0 = sm.a_sc[pass * 64u + r_row];
        const float as1 = sm.a_sc[pass * 64u + r_row + 8u];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const unsigned int c0 = wn * 64u + static_cast<unsigned int>(nt) * 8u + 2u * q;
          const float ws0 = sm.w_sc[c0];
          const float ws1 = sm.w_sc[c0 + 1u];
          sm.u.ep.logits[r_row][c0] = acc[mt][nt][0] * as0 * ws0;
          sm.u.ep.logits[r_row][c0 + 1u] = acc[mt][nt][1] * as0 * ws1;
          sm.u.ep.logits[r_row + 8u][c0] = acc[mt][nt][2] * as1 * ws0;
          sm.u.ep.logits[r_row + 8u][c0 + 1u] = acc[mt][nt][3] * as1 * ws1;
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (unsigned int ri = 0u; ri < 4u; ++ri) {
      const unsigned int r = warp * 4u + ri;
      const unsigned int tok = t0 + pass * 64u + r;
      if (tok >= num_tokens) break;
      const float4 v0 = *reinterpret_cast<const float4*>(&sm.u.ep.logits[r][lane * 8u]);
      const float4 v1 = *reinterpret_cast<const float4*>(&sm.u.ep.logits[r][lane * 8u + 4u]);
      float vals[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
      float mx = fmaxf(fmaxf(fmaxf(vals[0], vals[1]), fmaxf(vals[2], vals[3])),
                       fmaxf(fmaxf(vals[4], vals[5]), fmaxf(vals[6], vals[7])));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));

      float sm_v = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        vals[j] = __expf(vals[j] - mx);
        sm_v += vals[j];
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) sm_v += __shfl_xor_sync(0xFFFFFFFFu, sm_v, off);
      const float inv_sm = (sm_v > 0.0f) ? (1.0f / sm_v) : 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) vals[j] *= inv_sm;

      const std::size_t out_off = static_cast<std::size_t>(tok) * 8u;
      float top_sum = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float bv = vals[0];
        unsigned int bi = lane * 8u;
#pragma unroll
        for (int j = 1; j < 8; ++j) {
          if (vals[j] > bv) {
            bv = vals[j];
            bi = lane * 8u + static_cast<unsigned int>(j);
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
        const unsigned int win_id = __shfl_sync(0xFFFFFFFFu, bi, 0);
        const float win_v = __shfl_sync(0xFFFFFFFFu, bv, 0);
        if (lane == 0u) {
          topk_ids[out_off + k] = win_id;
          sm.u.ep.pick_v[warp][k] = win_v;
          top_sum += win_v;
        }
        if ((win_id >> 3) == lane) {
          const unsigned int sub_j = win_id & 7u;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            if (static_cast<unsigned int>(j) == sub_j) vals[j] = -FLT_MAX;
          }
        }
      }
      if (lane == 0u) {
        const float inv = (top_sum > 0.0f) ? (1.0f / top_sum) : 0.125f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          topk_weights[out_off + k] = sm.u.ep.pick_v[warp][k] * inv;
        }
      }
    }
  }
}

// ── High-Intensity BM=128, BN=256, BK=64 XOR-Swizzled Fused Router + Softmax + Top-8 ──
// 16 warps (512 thr), 98,304 B dynamic SMEM (0 bank conflicts!), 4x lower W L2 traffic,
// 2x B fragment reuse, STACK:0, zero d_router_logits_ DRAM!
struct __align__(16) FusedRouter128Smem {
  union {
    struct {
      __nv_bfloat16 a[2][128][64];     // 32,768 B (XOR-swz: c8 ^ ((r & 7) << 3))
      __nv_bfloat16 w[2][256][64];     // 65,536 B (XOR-swz: c8 ^ ((r & 7) << 3))
    } g;                               // 98,304 B <= 99 KB SM121 dynamic SMEM!
    struct {
      float logits[64][256];           // 65,536 B (epilogue: 2 passes x 64 rows!)
      float pick_v[16][8];             //    512 B (zero stack spill!)
    } ep;
  } u;
};
static_assert(sizeof(FusedRouter128Smem) <= 101376u, "FusedRouter128Smem fits 99 KB SM121 SMEM");

__device__ __forceinline__ unsigned int rtr_swz64(unsigned int r, unsigned int c) {
  return c ^ ((r & 7u) << 3);
}

__global__ void __launch_bounds__(512, 1) minicpmo_fused_router_gemm_softmax_topk_kernel(
    const __nv_bfloat16* __restrict__ A,        // [num_tokens, 2048]
    const __nv_bfloat16* __restrict__ W,        // [256, 2048]
    std::uint32_t* __restrict__ topk_ids,       // [num_tokens, 8]
    float* __restrict__ topk_weights,           // [num_tokens, 8]
    std::uint32_t num_tokens) {
  atlas_pdl_enter();
  const std::uint32_t t0 = blockIdx.x * 128u;
  if (t0 >= num_tokens) return;

  extern __shared__ __align__(16) unsigned char raw_rtr_smem[];
  auto& sm = *reinterpret_cast<FusedRouter128Smem*>(raw_rtr_smem);

  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int grp = lane >> 2;
  const unsigned int q = lane & 3u;
  const unsigned int wm = warp & 3u;     // 0..3 -> 32 tokens/warp (2 M-tiles)
  const unsigned int wn = warp >> 2;     // 0..3 -> 64 experts/warp (8 N-tiles)

  auto cp16 = [](void* dst, const void* src, bool ok) {
    const unsigned int d = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(d), "l"(src), "r"(ok ? 16 : 0));
  };
  auto issue = [&](int s, int buf) {
    const unsigned int kb = static_cast<unsigned int>(s) * 64u;
#pragma unroll
    for (unsigned int p = 0u; p < 2u; ++p) {
      const unsigned int idx = p * 512u + tid;
      const unsigned int r = idx >> 3;
      const unsigned int c8 = (idx & 7u) * 8u;
      const bool ok = (t0 + r < num_tokens);
      cp16(&sm.u.g.a[buf][r][rtr_swz64(r, c8)],
           A + static_cast<std::size_t>(ok ? (t0 + r) : 0u) * 2048u + kb + c8, ok);
    }
#pragma unroll
    for (unsigned int p = 0u; p < 4u; ++p) {
      const unsigned int idx = p * 512u + tid;
      const unsigned int e = idx >> 3;
      const unsigned int c8 = (idx & 7u) * 8u;
      cp16(&sm.u.g.w[buf][e][rtr_swz64(e, c8)], W + static_cast<std::size_t>(e) * 2048u + kb + c8,
           true);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  float acc[2][8][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
    }
  }

  issue(0, 0);
  for (int s = 0; s < 32; ++s) {
    const int buf = s & 1;
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    if (s + 1 < 32) issue(s + 1, buf ^ 1);

#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const unsigned int k0 = static_cast<unsigned int>(kk) * 16u;
      const unsigned int kc_a = k0 + 8u * (lane >> 4);
      const unsigned int kc_b = k0 + 8u * ((lane >> 3) & 1u);
      const unsigned int r_a0 = wm * 32u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
      const unsigned int r_a1 = r_a0 + 16u;
      unsigned int a00, a01, a02, a03, a10, a11, a12, a13;
      const unsigned int addr_a0 = static_cast<unsigned int>(
          __cvta_generic_to_shared(&sm.u.g.a[buf][r_a0][rtr_swz64(r_a0, kc_a)]));
      const unsigned int addr_a1 = static_cast<unsigned int>(
          __cvta_generic_to_shared(&sm.u.g.a[buf][r_a1][rtr_swz64(r_a1, kc_a)]));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a00), "=r"(a01), "=r"(a02), "=r"(a03) : "r"(addr_a0));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a10), "=r"(a11), "=r"(a12), "=r"(a13) : "r"(addr_a1));
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const unsigned int r_b = wn * 64u + static_cast<unsigned int>(nt) * 8u + (lane & 7u);
        const unsigned int addr_b = static_cast<unsigned int>(
            __cvta_generic_to_shared(&sm.u.g.w[buf][r_b][rtr_swz64(r_b, kc_b)]));
        unsigned int b0, b1;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b0), "=r"(b1) : "r"(addr_b));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(acc[0][nt][0]), "+f"(acc[0][nt][1]), "+f"(acc[0][nt][2]), "+f"(acc[0][nt][3])
            : "r"(a00), "r"(a01), "r"(a02), "r"(a03), "r"(b0), "r"(b1));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(acc[1][nt][0]), "+f"(acc[1][nt][1]), "+f"(acc[1][nt][2]), "+f"(acc[1][nt][3])
            : "r"(a10), "r"(a11), "r"(a12), "r"(a13), "r"(b0), "r"(b1));
      }
    }
  }

  // 2-pass epilogue (64 rows/pass): pass 0 = wm 0..1 (rows 0..63), pass 1 = wm 2..3 (rows 64..127)
#pragma unroll
  for (unsigned int pass = 0u; pass < 2u; ++pass) {
    __syncthreads();
    if ((wm >> 1) == pass) {
      const unsigned int local_r_base = (wm & 1u) * 32u;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const unsigned int r_row = local_r_base + static_cast<unsigned int>(mt) * 16u + grp;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const unsigned int c0 = wn * 64u + static_cast<unsigned int>(nt) * 8u + 2u * q;
          sm.u.ep.logits[r_row][c0] = acc[mt][nt][0];
          sm.u.ep.logits[r_row][c0 + 1u] = acc[mt][nt][1];
          sm.u.ep.logits[r_row + 8u][c0] = acc[mt][nt][2];
          sm.u.ep.logits[r_row + 8u][c0 + 1u] = acc[mt][nt][3];
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (unsigned int ri = 0u; ri < 4u; ++ri) {
      const unsigned int r = warp * 4u + ri;
      const unsigned int tok = t0 + pass * 64u + r;
      if (tok >= num_tokens) break;
      const float4 v0 = *reinterpret_cast<const float4*>(&sm.u.ep.logits[r][lane * 8u]);
      const float4 v1 = *reinterpret_cast<const float4*>(&sm.u.ep.logits[r][lane * 8u + 4u]);
      float vals[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
      float mx = fmaxf(fmaxf(fmaxf(vals[0], vals[1]), fmaxf(vals[2], vals[3])),
                       fmaxf(fmaxf(vals[4], vals[5]), fmaxf(vals[6], vals[7])));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));

      float sm_v = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        vals[j] = __expf(vals[j] - mx);
        sm_v += vals[j];
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) sm_v += __shfl_xor_sync(0xFFFFFFFFu, sm_v, off);
      const float inv_sm = (sm_v > 0.0f) ? (1.0f / sm_v) : 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) vals[j] *= inv_sm;

      const std::size_t out_off = static_cast<std::size_t>(tok) * 8u;
      float top_sum = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float bv = vals[0];
        unsigned int bi = lane * 8u;
#pragma unroll
        for (int j = 1; j < 8; ++j) {
          if (vals[j] > bv) {
            bv = vals[j];
            bi = lane * 8u + static_cast<unsigned int>(j);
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
        const unsigned int win_id = __shfl_sync(0xFFFFFFFFu, bi, 0);
        const float win_v = __shfl_sync(0xFFFFFFFFu, bv, 0);
        if (lane == 0u) {
          topk_ids[out_off + k] = win_id;
          sm.u.ep.pick_v[warp][k] = win_v;
          top_sum += win_v;
        }
        if ((win_id >> 3) == lane) {
          const unsigned int sub_j = win_id & 7u;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            if (static_cast<unsigned int>(j) == sub_j) vals[j] = -FLT_MAX;
          }
        }
      }
      if (lane == 0u) {
        const float inv = (top_sum > 0.0f) ? (1.0f / top_sum) : 0.125f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          topk_weights[out_off + k] = sm.u.ep.pick_v[warp][k] * inv;
        }
      }
    }
  }
}

// Super-fused INT8-16 prefill MoE epilogue for H == 2048 (-44% DRAM vs BF16, 100% bit-deterministic!)

// ── SM121 Native MXFP8 (E4M3 x E4M3 + UE8M0 block-32 scales) 128x128 2-bar Streaming GEMM ──
struct __align__(16) DenseMx8Smem {
  unsigned char a[2][128][64];
  unsigned char b[2][128][64];
  unsigned char as[2][128][4];
  unsigned char bs[2][128][4];
};

__device__ __forceinline__ unsigned int mx8_swz(unsigned int r, unsigned int j) {
  return j ^ ((r >> 1) & 3u);
}
__device__ __forceinline__ unsigned long long mx8_pol_el() {
  unsigned long long p = 0ull;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void mx8_cp16(void* dst, const void* src, bool pred,
                                         unsigned long long pol) {
  unsigned int d = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
  asm volatile("{ .reg .u32 t; mov.u32 t, %%tid.x; shr.u32 t, t, 20; add.u32 %0, %0, t; }"
               : "+r"(d));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
               :: "r"(d), "l"(src), "r"(pred ? 16u : 0u), "l"(pol));
}
__device__ __forceinline__ void mx8_cp4(void* dst, const void* src, bool pred) {
  const unsigned int d = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
               :: "r"(d), "l"(src), "r"(pred ? 4u : 0u));
}
__device__ __forceinline__ void mx8_ldsm_x4(const void* row, unsigned int& r0, unsigned int& r1,
                                            unsigned int& r2, unsigned int& r3) {
  const unsigned int a = static_cast<unsigned int>(__cvta_generic_to_shared(row));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mx8_mma(float (&c)[4], unsigned int a0, unsigned int a1,
                                        unsigned int a2, unsigned int a3, unsigned int b0,
                                        unsigned int b1, unsigned int sfa, unsigned int sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{0,0},{%11},{0,0};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
__global__ void __launch_bounds__(256, 2) minicpmo_moe_mx8_sh_down_int8_g16_128_2bar(
    const std::uint8_t* __restrict__ A, const std::uint8_t* __restrict__ As,
    const std::uint8_t* __restrict__ B, const std::uint8_t* __restrict__ Bs,
    const float* __restrict__ sh_scale_opt,
    signed char* __restrict__ C_q, __half* __restrict__ C_sc,
    std::uint32_t M, std::uint32_t N, std::uint32_t K) {
  const unsigned int m0 = blockIdx.y * 128u;
  if (m0 >= M) return;
  const unsigned int n0 = blockIdx.x * 128u;
  const unsigned int count = (M - m0 < 128u) ? (M - m0) : 128u;
  __shared__ __align__(16) DenseMx8Smem sm;
  const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
  const unsigned int steps = K >> 6, ks = K >> 5;
  const unsigned long long pel = mx8_pol_el();

  const unsigned int r0 = tid >> 2, j = tid & 3u, r1 = r0 + 64u;
  const bool ok0 = (r0 < count), ok1 = (r1 < count);
  const unsigned char* a0_src = A + static_cast<std::size_t>(m0 + (ok0 ? r0 : 0u)) * K + 16u * j;
  const unsigned char* a1_src = A + static_cast<std::size_t>(m0 + (ok1 ? r1 : 0u)) * K + 16u * j;
  const unsigned int a0_off = r0 * 64u + 16u * mx8_swz(r0, j);
  const unsigned int a1_off = r1 * 64u + 16u * mx8_swz(r1, j);
  const unsigned char* b0_src = B + static_cast<std::size_t>(n0 + r0) * K + 16u * j;
  const unsigned char* b1_src = B + static_cast<std::size_t>(n0 + r1) * K + 16u * j;
  const bool is_as = (tid < 128u);
  const unsigned int sr = tid & 127u;
  const bool s_ok = is_as ? (sr < count) : true;
  const unsigned char* s_row_ptr = is_as
      ? (As + static_cast<std::size_t>(m0 + (s_ok ? sr : 0u)) * ks)
      : (Bs + static_cast<std::size_t>(n0 + sr) * ks);

  auto issue = [&](unsigned int s, unsigned int buf) __attribute__((always_inline)) {
    const unsigned int kb = s * 64u;
    mx8_cp16(&sm.a[buf][0][0] + a0_off, a0_src + kb, ok0, pel);
    mx8_cp16(&sm.a[buf][0][0] + a1_off, a1_src + kb, ok1, pel);
    mx8_cp16(&sm.b[buf][0][0] + a0_off, b0_src + kb, true, pel);
    mx8_cp16(&sm.b[buf][0][0] + a1_off, b1_src + kb, true, pel);
    if ((s & 1u) == 0u) {
      const unsigned int sb = (s >> 1) & 1u;
      mx8_cp4(is_as ? &sm.as[sb][sr][0] : &sm.bs[sb][sr][0], s_row_ptr + (s >> 1) * 4u, s_ok);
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
  const unsigned int nc0 = wn * 16u + q, nc1 = nc0 + 8u, nc2 = 64u + nc0, nc3 = 64u + nc1;

  issue(0u, 0u);
  for (unsigned int s = 0u; s < steps; ++s) {
    const unsigned int buf = s & 1u;
    if (s + 1u < steps) issue(s + 1u, buf ^ 1u);
    else asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 1;");
    __syncthreads();
    const unsigned int sb = (s >> 1) & 1u;
#pragma unroll
    for (unsigned int kk = 0u; kk < 2u; ++kk) {
      const unsigned int j0 = 2u * kk, j1 = j0 + 1u;
      const unsigned int sk = 2u * (s & 1u) + kk;
      const unsigned int jb = (mp & 1u) ? j1 : j0, ja = (lane >> 4) ? j1 : j0;
      unsigned int b[4][2], sfb[4];
      mx8_ldsm_x4(&sm.b[buf][n0l][16u * mx8_swz(n0l, jb)], b[0][0], b[0][1], b[1][0], b[1][1]);
      mx8_ldsm_x4(&sm.b[buf][n1l][16u * mx8_swz(n1l, jb)], b[2][0], b[2][1], b[3][0], b[3][1]);
      sfb[0] = sm.bs[sb][nc0][sk]; sfb[1] = sm.bs[sb][nc1][sk];
      sfb[2] = sm.bs[sb][nc2][sk]; sfb[3] = sm.bs[sb][nc3][sk];
      unsigned int a0, a1, a2, a3, sfa;
      mx8_ldsm_x4(&sm.a[buf][rl_base][16u * mx8_swz(rl_base, ja)], a0, a1, a2, a3);
      sfa = sm.as[sb][ra_base][sk];
#pragma unroll
      for (unsigned int mt = 0u; mt < 4u; ++mt) {
        unsigned int na0, na1, na2, na3, nsfa;
        if (mt < 3u) {
          const unsigned int nrl = rl_base + (mt + 1u) * 16u;
          mx8_ldsm_x4(&sm.a[buf][nrl][16u * mx8_swz(nrl, ja)], na0, na1, na2, na3);
          nsfa = sm.as[sb][ra_base + (mt + 1u) * 16u][sk];
        }
#pragma unroll
        for (unsigned int j2 = 0u; j2 < 4u; ++j2)
          mx8_mma(acc[mt * 4u + j2], a0, a1, a2, a3, b[j2][0], b[j2][1], sfa, sfb[j2]);
        a0 = na0; a1 = na1; a2 = na2; a3 = na3; sfa = nsfa;
      }
    }
    __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;");

  signed char* sq = reinterpret_cast<signed char*>(&sm.a[0][0][0]);
  __half* ss = reinterpret_cast<__half*>(&sm.b[0][0][0]);
  float* s_rs = reinterpret_cast<float*>(&sm.as[0][0][0]);
  if (tid < 128u) s_rs[tid] = (sh_scale_opt != nullptr && tid < count) ? sh_scale_opt[m0 + tid] : 1.0f;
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
        const float v0 = acc[mt * 4u + half * 2u + 0u][2u * h + 0u];
        const float v1 = acc[mt * 4u + half * 2u + 0u][2u * h + 1u];
        const float v2 = acc[mt * 4u + half * 2u + 1u][2u * h + 0u];
        const float v3 = acc[mt * 4u + half * 2u + 1u][2u * h + 1u];
        float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
        const __half sh = __float2half_rn(am * fabsf(ra) * (1.0f / 127.0f));
        const float dec = __half2float(sh);
        const float sqf = (dec > 0.0f) ? __fmul_rn(ra, __frcp_rn(dec)) : 0.0f;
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
#pragma unroll
  for (unsigned int p = 0u; p < 4u; ++p) {
    const unsigned int idx = p * 256u + tid;
    const unsigned int lr = idx >> 3, c16 = (idx & 7u) * 16u;
    if (lr < count) {
      const uint4 v = *reinterpret_cast<const uint4*>(sq + lr * 128u + c16);
      void* dst = C_q + static_cast<std::size_t>(m0 + lr) * N + n0 + c16;
      asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                   :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
    }
  }
  if (tid < count) {
    const uint4 sv = *reinterpret_cast<const uint4*>(ss + tid * 8u);
    void* sdst = C_sc + static_cast<std::size_t>(m0 + tid) * (N >> 4) + (n0 >> 4);
    asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(sdst), "r"(sv.x), "r"(sv.y), "r"(sv.z), "r"(sv.w));
  }
}

__device__ __forceinline__ unsigned char moe_mx8_ue8m0(float amax, float& inv_s) {
  if (!(amax > 0.0f)) { inv_s = 0.0f; return 127u; }
  const unsigned int u = __float_as_uint(amax * (1.0f / 448.0f));
  unsigned int eb = ((u + 0x007FFFFFu) >> 23) & 0xFFu;
  if (eb < 1u) eb = 1u;
  if (eb > 253u) eb = 253u;
  inv_s = __uint_as_float((254u - eb) << 23);
  return static_cast<unsigned char>(eb);
}
__device__ __forceinline__ unsigned int moe_pack4_e4m3(float a0, float a1, float a2, float a3) {
  unsigned short h0, h1;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h0) : "f"(a1), "f"(a0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h1) : "f"(a3), "f"(a2));
  return static_cast<unsigned int>(h0) | (static_cast<unsigned int>(h1) << 16);
}

__global__ void __launch_bounds__(256) minicpmo_moe_unpermute_blend_int8_resid_norm_fp4_kernel(
    const signed char* __restrict__ expert_q,         // [slots, 2048] int8
    const __half* __restrict__ expert_sc,             // [slots, 128] fp16
    const int* __restrict__ token_to_perm,            // [tokens, topk]
    const float* __restrict__ topk_weights,           // [tokens, topk]
    const __nv_bfloat16* __restrict__ shared_out,     // [tokens, 2048]
    const __nv_bfloat16* __restrict__ normed,         // [tokens, 2048]
    const __nv_bfloat16* __restrict__ shared_gate_w,  // [2048]
    const float* __restrict__ precomp_sh_scale_opt,   // [tokens] or nullptr
    __nv_bfloat16* __restrict__ hidden_inout,         // [tokens, 2048]
    __nv_bfloat16* __restrict__ dspark_taps_opt,      // [tokens, num_taps, 2048] or nullptr
    std::uint32_t tap_slot, std::uint32_t num_taps,
    const __nv_bfloat16* __restrict__ next_norm_w,    // [2048] or nullptr
    __nv_bfloat16* __restrict__ next_normed_opt,      // [tokens, 2048] or nullptr
    std::uint8_t* __restrict__ next_fp4_q_opt,        // [tokens, 1024] or nullptr
    std::uint8_t* __restrict__ next_sf_swz_opt,       // swizzled [m_pad, 128] or nullptr
    std::uint32_t num_tokens, std::uint32_t top_k, float rms_eps, float inv_g_a,
    bool next_is_mx8 = false) {
  atlas_pdl_enter();
  const std::uint32_t token = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;

  if (token >= num_tokens) {
    if (next_sf_swz_opt != nullptr) {
      if (next_is_mx8) {
        const std::uint32_t kb = tid >> 2;
        if ((lane & 15u) == 0u && kb < 64u) {
          *reinterpret_cast<std::uint32_t*>(next_sf_swz_opt + moe_sf_swz_off(token, kb, 64u)) = 0u;
        }
      } else {
        const std::uint32_t kb = tid >> 1;
        if ((lane & 7u) == 0u && kb < 128u) {
          *reinterpret_cast<std::uint32_t*>(next_sf_swz_opt + moe_sf_swz_off(token, kb, 128u)) = 0u;
        }
      }
    }
    return;
  }

  constexpr std::uint32_t H = 2048u;
  const std::uint32_t c = tid * 8u;
  const std::size_t row_off = static_cast<std::size_t>(token) * H + c;
  __shared__ float s_red[8];
  __shared__ float s_scalar;

  float scale = 1.0f;
  if (precomp_sh_scale_opt != nullptr) {
    scale = precomp_sh_scale_opt[token];
  } else if (shared_gate_w != nullptr) {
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
    if (lane == 0u) s_red[warp] = dot;
    __syncthreads();
    if (tid < 8u) {
      float tot = s_red[tid];
      tot += __shfl_xor_sync(0xFFu, tot, 4);
      tot += __shfl_xor_sync(0xFFu, tot, 2);
      tot += __shfl_xor_sync(0xFFu, tot, 1);
      if (tid == 0u) s_scalar = 1.0f / (1.0f + __expf(-tot));
    }
    __syncthreads();
    scale = s_scalar;
  }

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const std::uint32_t blk16 = tid >> 1;
  for (std::uint32_t k = 0u; k < top_k; ++k) {
    const std::size_t slot = static_cast<std::size_t>(token) * top_k + k;
    const int perm_row = token_to_perm[slot];
    const float ws =
        topk_weights[slot] * __half2float(expert_sc[static_cast<std::size_t>(perm_row) * 128u + blk16]);
    const uint2 raw =
        *reinterpret_cast<const uint2*>(expert_q + static_cast<std::size_t>(perm_row) * H + c);
    const unsigned int x0 = raw.x, x1 = raw.y;
    acc[0] = fmaf(static_cast<float>(static_cast<signed char>(x0 & 0xFFu)), ws, acc[0]);
    acc[1] = fmaf(static_cast<float>(static_cast<signed char>((x0 >> 8) & 0xFFu)), ws, acc[1]);
    acc[2] = fmaf(static_cast<float>(static_cast<signed char>((x0 >> 16) & 0xFFu)), ws, acc[2]);
    acc[3] = fmaf(static_cast<float>(static_cast<signed char>((x0 >> 24) & 0xFFu)), ws, acc[3]);
    acc[4] = fmaf(static_cast<float>(static_cast<signed char>(x1 & 0xFFu)), ws, acc[4]);
    acc[5] = fmaf(static_cast<float>(static_cast<signed char>((x1 >> 8) & 0xFFu)), ws, acc[5]);
    acc[6] = fmaf(static_cast<float>(static_cast<signed char>((x1 >> 16) & 0xFFu)), ws, acc[6]);
    acc[7] = fmaf(static_cast<float>(static_cast<signed char>((x1 >> 24) & 0xFFu)), ws, acc[7]);
  }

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

  if (dspark_taps_opt != nullptr) {
    const std::size_t tap_off = (static_cast<std::size_t>(token) * num_taps + tap_slot) * H + c;
    *reinterpret_cast<uint4*>(dspark_taps_opt + tap_off) = h_new_v;
  }

  if (next_norm_w == nullptr) return;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  if (lane == 0u) s_red[warp] = sq;
  __syncthreads();
  if (tid < 8u) {
    float tot = s_red[tid];
    tot += __shfl_xor_sync(0xFFu, tot, 4);
    tot += __shfl_xor_sync(0xFFu, tot, 2);
    tot += __shfl_xor_sync(0xFFu, tot, 1);
    if (tid == 0u) s_scalar = rsqrtf(tot * (1.0f / 2048.0f) + rms_eps);
  }
  __syncthreads();
  const float inv_rms = s_scalar;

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
  if (next_fp4_q_opt != nullptr && next_sf_swz_opt != nullptr && next_is_mx8) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    float inv_s;
    const unsigned char eb = moe_mx8_ue8m0(amax, inv_s);
    const unsigned int p0 = moe_pack4_e4m3(y[0]*inv_s, y[1]*inv_s, y[2]*inv_s, y[3]*inv_s);
    const unsigned int p1 = moe_pack4_e4m3(y[4]*inv_s, y[5]*inv_s, y[6]*inv_s, y[7]*inv_s);
    reinterpret_cast<uint2*>(next_fp4_q_opt + static_cast<std::size_t>(token) * 2048u)[tid] = make_uint2(p0, p1);
    const unsigned int eb_u = eb;
    const unsigned int e1 = __shfl_down_sync(0xFFFFFFFFu, eb_u, 4);
    const unsigned int e2 = __shfl_down_sync(0xFFFFFFFFu, eb_u, 8);
    const unsigned int e3 = __shfl_down_sync(0xFFFFFFFFu, eb_u, 12);
    if ((lane & 15u) == 0u) {
      const std::uint32_t sw = eb_u | (e1 << 8) | (e2 << 16) | (e3 << 24);
      *reinterpret_cast<std::uint32_t*>(next_sf_swz_opt + moe_sf_swz_off(token, tid >> 2, 64u)) = sw;
    }
  } else if (next_fp4_q_opt != nullptr && next_sf_swz_opt != nullptr) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    const float inv_g6 = inv_g_a * (1.0f / 6.0f);
    const float g_a = __frcp_rn(inv_g_a);
    float f8_val;
    const unsigned int s0 = moe_f32_to_e4m3_fast(amax * inv_g6, f8_val);
    const float dec = __fmul_rn(f8_val, g_a);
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

// Super-fused FP8 E4M3 (g16 or g64, plus optional FP8-g64 pre-scaled shared_out!) MoE epilogue
template <bool G64, bool SH_FP8>
__global__ void __launch_bounds__(256) minicpmo_moe_unpermute_blend_fp8_resid_norm_fp4_kernel(
    const unsigned char* __restrict__ expert_q,       // [slots, 2048] fp8 e4m3
    const __half* __restrict__ expert_sc,             // [slots, 128 or 32] fp16
    const int* __restrict__ token_to_perm,            // [tokens, topk]
    const float* __restrict__ topk_weights,           // [tokens, topk]
    const void* __restrict__ shared_out_raw,          // [tokens, 2048] bf16 OR fp8 + fp16 sc
    const __nv_bfloat16* __restrict__ normed,         // [tokens, 2048]
    const __nv_bfloat16* __restrict__ shared_gate_w,  // [2048]
    const float* __restrict__ precomp_sh_scale_opt,   // [tokens] or nullptr
    __nv_bfloat16* __restrict__ hidden_inout,         // [tokens, 2048]
    __nv_bfloat16* __restrict__ dspark_taps_opt,      // [tokens, num_taps, 2048] or nullptr
    std::uint32_t tap_slot, std::uint32_t num_taps,
    const __nv_bfloat16* __restrict__ next_norm_w,    // [2048] or nullptr
    __nv_bfloat16* __restrict__ next_normed_opt,      // [tokens, 2048] or nullptr
    std::uint8_t* __restrict__ next_fp4_q_opt,        // [tokens, 1024] or nullptr
    std::uint8_t* __restrict__ next_sf_swz_opt,       // swizzled [m_pad, 128] or nullptr
    std::uint32_t num_tokens, std::uint32_t top_k, float rms_eps, float inv_g_a,
    bool next_is_mx8 = false) {
  atlas_pdl_enter();
  const std::uint32_t token = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;

  if (token >= num_tokens) {
    if (next_sf_swz_opt != nullptr) {
      if (next_is_mx8) {
        const std::uint32_t kb = tid >> 2;
        if ((lane & 15u) == 0u && kb < 64u) {
          *reinterpret_cast<std::uint32_t*>(next_sf_swz_opt + moe_sf_swz_off(token, kb, 64u)) = 0u;
        }
      } else {
        const std::uint32_t kb = tid >> 1;
        if ((lane & 7u) == 0u && kb < 128u) {
          *reinterpret_cast<std::uint32_t*>(next_sf_swz_opt + moe_sf_swz_off(token, kb, 128u)) = 0u;
        }
      }
    }
    return;
  }

  constexpr std::uint32_t H = 2048u;
  const std::uint32_t c = tid * 8u;
  const std::size_t row_off = static_cast<std::size_t>(token) * H + c;
  __shared__ float s_red[8];
  __shared__ float s_scalar;

  float scale = 1.0f;
  if constexpr (!SH_FP8) {
    if (precomp_sh_scale_opt != nullptr) {
      scale = precomp_sh_scale_opt[token];
    } else if (shared_gate_w != nullptr) {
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
      if (lane == 0u) s_red[warp] = dot;
      __syncthreads();
      if (tid < 8u) {
        float tot = s_red[tid];
        tot += __shfl_xor_sync(0xFFu, tot, 4);
        tot += __shfl_xor_sync(0xFFu, tot, 2);
        tot += __shfl_xor_sync(0xFFu, tot, 1);
        if (tid == 0u) s_scalar = 1.0f / (1.0f + __expf(-tot));
      }
      __syncthreads();
      scale = s_scalar;
    }
  }

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  constexpr std::uint32_t kScStride = G64 ? 32u : 128u;
  const std::uint32_t blk_sc = G64 ? (tid >> 3) : (tid >> 1);
  auto dec2 = [](unsigned short h2) -> float2 {
    unsigned int f16x2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(h2));
    return __half22float2(*reinterpret_cast<const __half2*>(&f16x2));
  };
  auto ld_cs_u2 = [](const void* ptr) -> uint2 {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
  };
  if (top_k > 0u) {
    const std::size_t base_slot = static_cast<std::size_t>(token) * top_k;
    int cur_perm = __ldg(token_to_perm + base_slot);
    float cur_w = __ldg(topk_weights + base_slot);
    uint2 cur_raw = ld_cs_u2(expert_q + static_cast<std::size_t>(cur_perm) * H + c);
    __half cur_sc = __ldg(expert_sc + static_cast<std::size_t>(cur_perm) * kScStride + blk_sc);
    for (std::uint32_t k = 0u; k < top_k; ++k) {
      uint2 nxt_raw{};
      __half nxt_sc{};
      float nxt_w = 0.0f;
      if (k + 1u < top_k) {
        const int nxt_perm = __ldg(token_to_perm + base_slot + k + 1u);
        nxt_w = __ldg(topk_weights + base_slot + k + 1u);
        nxt_raw = ld_cs_u2(expert_q + static_cast<std::size_t>(nxt_perm) * H + c);
        nxt_sc = __ldg(expert_sc + static_cast<std::size_t>(nxt_perm) * kScStride + blk_sc);
      }
      const float ws = cur_w * __half2float(cur_sc);
      const float2 f0 = dec2(static_cast<unsigned short>(cur_raw.x & 0xFFFFu));
      const float2 f1 = dec2(static_cast<unsigned short>(cur_raw.x >> 16));
      const float2 f2 = dec2(static_cast<unsigned short>(cur_raw.y & 0xFFFFu));
      const float2 f3 = dec2(static_cast<unsigned short>(cur_raw.y >> 16));
      acc[0] = fmaf(f0.x, ws, acc[0]);
      acc[1] = fmaf(f0.y, ws, acc[1]);
      acc[2] = fmaf(f1.x, ws, acc[2]);
      acc[3] = fmaf(f1.y, ws, acc[3]);
      acc[4] = fmaf(f2.x, ws, acc[4]);
      acc[5] = fmaf(f2.y, ws, acc[5]);
      acc[6] = fmaf(f3.x, ws, acc[6]);
      acc[7] = fmaf(f3.y, ws, acc[7]);
      cur_raw = nxt_raw;
      cur_sc = nxt_sc;
      cur_w = nxt_w;
    }
  }

  float sh_vals[8];
  if constexpr (SH_FP8) {
    const auto* sh_q = static_cast<const unsigned char*>(shared_out_raw);
    const auto* sh_sc = reinterpret_cast<const __half*>(sh_q + static_cast<std::size_t>(num_tokens) * H);
    const uint2 sq = ld_cs_u2(sh_q + row_off);
    const float ss = __half2float(__ldg(sh_sc + static_cast<std::size_t>(token) * 32u + (tid >> 3)));
    const float2 f0 = dec2(static_cast<unsigned short>(sq.x & 0xFFFFu));
    const float2 f1 = dec2(static_cast<unsigned short>(sq.x >> 16));
    const float2 f2 = dec2(static_cast<unsigned short>(sq.y & 0xFFFFu));
    const float2 f3 = dec2(static_cast<unsigned short>(sq.y >> 16));
    sh_vals[0] = f0.x * ss; sh_vals[1] = f0.y * ss;
    sh_vals[2] = f1.x * ss; sh_vals[3] = f1.y * ss;
    sh_vals[4] = f2.x * ss; sh_vals[5] = f2.y * ss;
    sh_vals[6] = f3.x * ss; sh_vals[7] = f3.y * ss;
  } else {
    const auto* shared_out = static_cast<const __nv_bfloat16*>(shared_out_raw);
    const uint4 sraw = *reinterpret_cast<const uint4*>(shared_out + row_off);
    const auto* sb = reinterpret_cast<const __nv_bfloat162*>(&sraw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 sf = __bfloat1622float2(sb[j]);
      sh_vals[2 * j] = scale * sf.x;
      sh_vals[2 * j + 1] = scale * sf.y;
    }
  }

  uint4 hraw;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(hraw.x), "=r"(hraw.y), "=r"(hraw.z), "=r"(hraw.w)
               : "l"(hidden_inout + row_off));
  const auto* hb = reinterpret_cast<const __nv_bfloat162*>(&hraw);

  uint4 h_new_v;
  auto* hnb = reinterpret_cast<__nv_bfloat162*>(&h_new_v);
  float hf[8];
  float sq = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float r0 = __bfloat162float(__float2bfloat16(acc[2 * j]));
    const float r1 = __bfloat162float(__float2bfloat16(acc[2 * j + 1]));
    const float2 h_old = __bfloat1622float2(hb[j]);
    const __nv_bfloat162 moe2 = __floats2bfloat162_rn(r0 + sh_vals[2 * j], r1 + sh_vals[2 * j + 1]);
    const float2 mf = __bfloat1622float2(moe2);
    const __nv_bfloat162 sum2 = __floats2bfloat162_rn(h_old.x + mf.x, h_old.y + mf.y);
    hnb[j] = sum2;
    const float2 fsum = __bfloat1622float2(sum2);
    hf[2 * j] = fsum.x;
    hf[2 * j + 1] = fsum.y;
    sq += fsum.x * fsum.x + fsum.y * fsum.y;
  }
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(hidden_inout + row_off), "r"(h_new_v.x), "r"(h_new_v.y), "r"(h_new_v.z), "r"(h_new_v.w));

  if (dspark_taps_opt != nullptr) {
    const std::size_t tap_off = (static_cast<std::size_t>(token) * num_taps + tap_slot) * H + c;
    *reinterpret_cast<uint4*>(dspark_taps_opt + tap_off) = h_new_v;
  }

  if (next_norm_w == nullptr) return;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  if (lane == 0u) s_red[warp] = sq;
  __syncthreads();
  if (tid < 8u) {
    float tot = s_red[tid];
    tot += __shfl_xor_sync(0xFFu, tot, 4);
    tot += __shfl_xor_sync(0xFFu, tot, 2);
    tot += __shfl_xor_sync(0xFFu, tot, 1);
    if (tid == 0u) s_scalar = rsqrtf(tot * (1.0f / 2048.0f) + rms_eps);
  }
  __syncthreads();
  const float inv_rms = s_scalar;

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
  if (next_fp4_q_opt != nullptr && next_sf_swz_opt != nullptr && next_is_mx8) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    float inv_s;
    const unsigned char eb = moe_mx8_ue8m0(amax, inv_s);
    const unsigned int p0 = moe_pack4_e4m3(y[0]*inv_s, y[1]*inv_s, y[2]*inv_s, y[3]*inv_s);
    const unsigned int p1 = moe_pack4_e4m3(y[4]*inv_s, y[5]*inv_s, y[6]*inv_s, y[7]*inv_s);
    reinterpret_cast<uint2*>(next_fp4_q_opt + static_cast<std::size_t>(token) * 2048u)[tid] = make_uint2(p0, p1);
    const unsigned int eb_u = eb;
    const unsigned int e1 = __shfl_down_sync(0xFFFFFFFFu, eb_u, 4);
    const unsigned int e2 = __shfl_down_sync(0xFFFFFFFFu, eb_u, 8);
    const unsigned int e3 = __shfl_down_sync(0xFFFFFFFFu, eb_u, 12);
    if ((lane & 15u) == 0u) {
      const std::uint32_t sw = eb_u | (e1 << 8) | (e2 << 16) | (e3 << 24);
      *reinterpret_cast<std::uint32_t*>(next_sf_swz_opt + moe_sf_swz_off(token, tid >> 2, 64u)) = sw;
    }
  } else if (next_fp4_q_opt != nullptr && next_sf_swz_opt != nullptr) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    const float inv_g6 = inv_g_a * (1.0f / 6.0f);
    const float g_a = __frcp_rn(inv_g_a);
    float f8_val;
    const unsigned int s0 = moe_f32_to_e4m3_fast(amax * inv_g6, f8_val);
    const float dec = __fmul_rn(f8_val, g_a);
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

// Wave P6-4: Super-fused 128-thread INT6-g16 MoE epilogue (1 thread = 16 cols = 1 NVFP4 block!)
// Reads 1536 B/row (96x coalesced `ld.global.cs.v4.u32` via 1-buf `s_row[384]`) + 256 B FP16 scales
// (`-15.2%` DRAM vs FP8-g64, `-8.4 ms` across 40L!), blends exact BF16 `shared_out` (prescaled or
// gated), adds residual to `hidden_inout`, stores DSpark tap, and computes next-layer RMSNorm+NVFP4
// with ZERO intra-group shuffles!
__device__ __forceinline__ int moe_sxt6(unsigned int v) {
  return static_cast<int>(v << 26) >> 26;
}

template <bool SH_PRESCALED, bool SH_INT8 = false>
__global__ void __launch_bounds__(128) minicpmo_moe_unpermute_blend_int6_g16_resid_norm_fp4_kernel(
    const unsigned int* __restrict__ expert_q32,      // [slots, 384] u32 (1536 B/row)
    const __half* __restrict__ expert_sc,             // [slots, 128] fp16 (256 B/row)
    const int* __restrict__ token_to_perm,            // [tokens, topk]
    const float* __restrict__ topk_weights,           // [tokens, topk]
    const void* __restrict__ shared_out,              // [tokens, 2048] bf16 OR int8-g16 + fp16 scales
    const __nv_bfloat16* __restrict__ normed,         // [tokens, 2048]
    const __nv_bfloat16* __restrict__ shared_gate_w,  // [2048]
    const float* __restrict__ precomp_sh_scale_opt,   // [tokens] or nullptr
    __nv_bfloat16* __restrict__ hidden_inout,         // [tokens, 2048]
    __nv_bfloat16* __restrict__ dspark_taps_opt,      // [tokens, num_taps, 2048] or nullptr
    std::uint32_t tap_slot, std::uint32_t num_taps,
    const __nv_bfloat16* __restrict__ next_norm_w,    // [2048] or nullptr
    __nv_bfloat16* __restrict__ next_normed_opt,      // [tokens, 2048] or nullptr
    std::uint8_t* __restrict__ next_fp4_q_opt,        // [tokens, 1024] or nullptr
    std::uint8_t* __restrict__ next_sf_swz_opt,       // swizzled [m_pad, 128] or nullptr
    std::uint32_t num_tokens, std::uint32_t top_k, float rms_eps, float inv_g_a,
    bool next_is_mx8 = false) {
  atlas_pdl_enter();
  const std::uint32_t token = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;

  if (token >= num_tokens) {
    if (next_sf_swz_opt != nullptr) {
      if (next_is_mx8) {
        if ((lane & 7u) == 0u) {
          *reinterpret_cast<std::uint32_t*>(next_sf_swz_opt + moe_sf_swz_off(token, tid >> 1, 64u)) = 0u;
        }
      } else if ((lane & 3u) == 0u) {
        *reinterpret_cast<std::uint32_t*>(next_sf_swz_opt + moe_sf_swz_off(token, tid, 128u)) = 0u;
      }
    }
    return;
  }

  constexpr std::uint32_t H = 2048u;
  const std::uint32_t c = tid * 16u;
  const std::size_t row_off = static_cast<std::size_t>(token) * H + c;
  __shared__ unsigned int s_row[384];
  __shared__ float s_red[4];
  __shared__ float s_scalar;

  float scale = 1.0f;
  if constexpr (!SH_PRESCALED) {
    if (precomp_sh_scale_opt != nullptr) {
      scale = precomp_sh_scale_opt[token];
    } else if (shared_gate_w != nullptr) {
      const uint4 nr0 = *reinterpret_cast<const uint4*>(normed + row_off);
      const uint4 nr1 = *reinterpret_cast<const uint4*>(normed + row_off + 8u);
      const uint4 gr0 = *reinterpret_cast<const uint4*>(shared_gate_w + c);
      const uint4 gr1 = *reinterpret_cast<const uint4*>(shared_gate_w + c + 8u);
      const auto* nb0 = reinterpret_cast<const __nv_bfloat162*>(&nr0);
      const auto* nb1 = reinterpret_cast<const __nv_bfloat162*>(&nr1);
      const auto* gb0 = reinterpret_cast<const __nv_bfloat162*>(&gr0);
      const auto* gb1 = reinterpret_cast<const __nv_bfloat162*>(&gr1);
      float dot = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 n0 = __bfloat1622float2(nb0[j]), g0 = __bfloat1622float2(gb0[j]);
        const float2 n1 = __bfloat1622float2(nb1[j]), g1 = __bfloat1622float2(gb1[j]);
        dot += n0.x * g0.x + n0.y * g0.y + n1.x * g1.x + n1.y * g1.y;
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
      if (lane == 0u) s_red[warp] = dot;
      __syncthreads();
      if (tid < 4u) {
        float tot = s_red[tid];
        tot += __shfl_xor_sync(0xFu, tot, 2);
        tot += __shfl_xor_sync(0xFu, tot, 1);
        if (tid == 0u) s_scalar = 1.0f / (1.0f + __expf(-tot));
      }
      __syncthreads();
      scale = s_scalar;
    }
  }

  float acc[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
                   0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const std::size_t base_slot = static_cast<std::size_t>(token) * top_k;
  for (std::uint32_t k = 0u; k < top_k; ++k) {
    const int pr = __ldg(token_to_perm + base_slot + k);
    const float w = __ldg(topk_weights + base_slot + k);
    if (tid < 96u) {
      uint4 v;
      const void* ptr = reinterpret_cast<const uint4*>(expert_q32 + static_cast<std::size_t>(pr) * 384u) + tid;
      asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
      reinterpret_cast<uint4*>(s_row)[tid] = v;
    }
    const float ws = w * __half2float(__ldg(expert_sc + static_cast<std::size_t>(pr) * 128u + tid));
    __syncthreads();
    const unsigned int w0 = s_row[tid * 3u + 0u];
    const unsigned int w1 = s_row[tid * 3u + 1u];
    const unsigned int w2 = s_row[tid * 3u + 2u];
    acc[0]  = fmaf(static_cast<float>(moe_sxt6(w0)), ws, acc[0]);
    acc[1]  = fmaf(static_cast<float>(moe_sxt6(w0 >> 6)), ws, acc[1]);
    acc[2]  = fmaf(static_cast<float>(moe_sxt6(w0 >> 12)), ws, acc[2]);
    acc[3]  = fmaf(static_cast<float>(moe_sxt6(w0 >> 18)), ws, acc[3]);
    acc[4]  = fmaf(static_cast<float>(moe_sxt6(w0 >> 24)), ws, acc[4]);
    acc[5]  = fmaf(static_cast<float>(moe_sxt6((w0 >> 30) | (w1 << 2))), ws, acc[5]);
    acc[6]  = fmaf(static_cast<float>(moe_sxt6(w1 >> 4)), ws, acc[6]);
    acc[7]  = fmaf(static_cast<float>(moe_sxt6(w1 >> 10)), ws, acc[7]);
    acc[8]  = fmaf(static_cast<float>(moe_sxt6(w1 >> 16)), ws, acc[8]);
    acc[9]  = fmaf(static_cast<float>(moe_sxt6(w1 >> 22)), ws, acc[9]);
    acc[10] = fmaf(static_cast<float>(moe_sxt6((w1 >> 28) | (w2 << 4))), ws, acc[10]);
    acc[11] = fmaf(static_cast<float>(moe_sxt6(w2 >> 2)), ws, acc[11]);
    acc[12] = fmaf(static_cast<float>(moe_sxt6(w2 >> 8)), ws, acc[12]);
    acc[13] = fmaf(static_cast<float>(moe_sxt6(w2 >> 14)), ws, acc[13]);
    acc[14] = fmaf(static_cast<float>(moe_sxt6(w2 >> 20)), ws, acc[14]);
    acc[15] = fmaf(static_cast<float>(moe_sxt6(w2 >> 26)), ws, acc[15]);
    __syncthreads();
  }

  uint4 hr0, hr1;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(hr0.x), "=r"(hr0.y), "=r"(hr0.z), "=r"(hr0.w) : "l"(hidden_inout + row_off));
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(hr1.x), "=r"(hr1.y), "=r"(hr1.z), "=r"(hr1.w) : "l"(hidden_inout + row_off + 8u));

  uint4 h_new0, h_new1;
  float hf[16];
  float sq = 0.0f;
  if constexpr (SH_INT8) {
    const auto* sh_q = static_cast<const signed char*>(shared_out);
    const auto* sh_sc = reinterpret_cast<const __half*>(
        sh_q + static_cast<std::size_t>(num_tokens) * H);
    uint4 sq_v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(sq_v.x), "=r"(sq_v.y), "=r"(sq_v.z), "=r"(sq_v.w)
                 : "l"(sh_q + row_off));
    const float sh_s_raw =
        __half2float(__ldg(sh_sc + static_cast<std::size_t>(token) * 128u + tid));
    const float sh_s = SH_PRESCALED ? sh_s_raw : (scale * sh_s_raw);
    const auto* qb = reinterpret_cast<const signed char*>(&sq_v);
    auto blend_half_i8 = [&](uint4 hraw, uint4& h_out, int off) __attribute__((always_inline)) {
      const auto* hb = reinterpret_cast<const __nv_bfloat162*>(&hraw);
      auto* hnb = reinterpret_cast<__nv_bfloat162*>(&h_out);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float r0 = __bfloat162float(__float2bfloat16(acc[off + 2 * j]));
        const float r1 = __bfloat162float(__float2bfloat16(acc[off + 2 * j + 1]));
        const float sh0 = static_cast<float>(qb[off + 2 * j]) * sh_s;
        const float sh1 = static_cast<float>(qb[off + 2 * j + 1]) * sh_s;
        const float2 ho = __bfloat1622float2(hb[j]);
        const __nv_bfloat162 moe2 = __floats2bfloat162_rn(r0 + sh0, r1 + sh1);
        const float2 mf = __bfloat1622float2(moe2);
        const __nv_bfloat162 sum2 = __floats2bfloat162_rn(ho.x + mf.x, ho.y + mf.y);
        hnb[j] = sum2;
        const float2 fsum = __bfloat1622float2(sum2);
        hf[off + 2 * j] = fsum.x;
        hf[off + 2 * j + 1] = fsum.y;
        sq += fsum.x * fsum.x + fsum.y * fsum.y;
      }
    };
    blend_half_i8(hr0, h_new0, 0);
    blend_half_i8(hr1, h_new1, 8);
  } else {
    const auto* shared_bf16 = static_cast<const __nv_bfloat16*>(shared_out);
    uint4 sr0, sr1;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(sr0.x), "=r"(sr0.y), "=r"(sr0.z), "=r"(sr0.w) : "l"(shared_bf16 + row_off));
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(sr1.x), "=r"(sr1.y), "=r"(sr1.z), "=r"(sr1.w) : "l"(shared_bf16 + row_off + 8u));
    auto blend_half = [&](uint4 sraw, uint4 hraw, uint4& h_out, int off) __attribute__((always_inline)) {
      const auto* sb = reinterpret_cast<const __nv_bfloat162*>(&sraw);
      const auto* hb = reinterpret_cast<const __nv_bfloat162*>(&hraw);
      auto* hnb = reinterpret_cast<__nv_bfloat162*>(&h_out);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float r0 = __bfloat162float(__float2bfloat16(acc[off + 2 * j]));
        const float r1 = __bfloat162float(__float2bfloat16(acc[off + 2 * j + 1]));
        const float2 sf = __bfloat1622float2(sb[j]);
        const float2 ho = __bfloat1622float2(hb[j]);
        const float sh0 = SH_PRESCALED ? sf.x : (scale * sf.x);
        const float sh1 = SH_PRESCALED ? sf.y : (scale * sf.y);
        const __nv_bfloat162 moe2 = __floats2bfloat162_rn(r0 + sh0, r1 + sh1);
        const float2 mf = __bfloat1622float2(moe2);
        const __nv_bfloat162 sum2 = __floats2bfloat162_rn(ho.x + mf.x, ho.y + mf.y);
        hnb[j] = sum2;
        const float2 fsum = __bfloat1622float2(sum2);
        hf[off + 2 * j] = fsum.x;
        hf[off + 2 * j + 1] = fsum.y;
        sq += fsum.x * fsum.x + fsum.y * fsum.y;
      }
    };
    blend_half(sr0, hr0, h_new0, 0);
    blend_half(sr1, hr1, h_new1, 8);
  }
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(hidden_inout + row_off), "r"(h_new0.x), "r"(h_new0.y), "r"(h_new0.z), "r"(h_new0.w));
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(hidden_inout + row_off + 8u), "r"(h_new1.x), "r"(h_new1.y), "r"(h_new1.z), "r"(h_new1.w));

  if (dspark_taps_opt != nullptr) {
    const std::size_t tap_off = (static_cast<std::size_t>(token) * num_taps + tap_slot) * H + c;
    *reinterpret_cast<uint4*>(dspark_taps_opt + tap_off) = h_new0;
    *reinterpret_cast<uint4*>(dspark_taps_opt + tap_off + 8u) = h_new1;
  }

  if (next_norm_w == nullptr) return;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  if (lane == 0u) s_red[warp] = sq;
  __syncthreads();
  if (tid < 4u) {
    float tot = s_red[tid];
    tot += __shfl_xor_sync(0xFu, tot, 2);
    tot += __shfl_xor_sync(0xFu, tot, 1);
    if (tid == 0u) s_scalar = rsqrtf(tot * (1.0f / 2048.0f) + rms_eps);
  }
  __syncthreads();
  const float inv_rms = s_scalar;

  const uint4 nwr0 = *reinterpret_cast<const uint4*>(next_norm_w + c);
  const uint4 nwr1 = *reinterpret_cast<const uint4*>(next_norm_w + c + 8u);
  const auto* nwb0 = reinterpret_cast<const __nv_bfloat162*>(&nwr0);
  const auto* nwb1 = reinterpret_cast<const __nv_bfloat162*>(&nwr1);
  uint4 norm_v0, norm_v1;
  auto* ob0 = reinterpret_cast<__nv_bfloat162*>(&norm_v0);
  auto* ob1 = reinterpret_cast<__nv_bfloat162*>(&norm_v1);
  float y[16];
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 w0 = __bfloat1622float2(nwb0[j]);
    const float2 w1 = __bfloat1622float2(nwb1[j]);
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(hf[2 * j] * inv_rms * (1.0f + w0.x),
                                                    hf[2 * j + 1] * inv_rms * (1.0f + w0.y));
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(hf[8 + 2 * j] * inv_rms * (1.0f + w1.x),
                                                    hf[8 + 2 * j + 1] * inv_rms * (1.0f + w1.y));
    ob0[j] = b0;
    ob1[j] = b1;
    const float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
    y[2 * j] = f0.x; y[2 * j + 1] = f0.y;
    y[8 + 2 * j] = f1.x; y[8 + 2 * j + 1] = f1.y;
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
  }
  if (next_normed_opt != nullptr) {
    *reinterpret_cast<uint4*>(next_normed_opt + row_off) = norm_v0;
    *reinterpret_cast<uint4*>(next_normed_opt + row_off + 8u) = norm_v1;
  }
  if (next_fp4_q_opt != nullptr && next_sf_swz_opt != nullptr && next_is_mx8) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    float inv_s;
    const unsigned char eb = moe_mx8_ue8m0(amax, inv_s);
    const unsigned int p0 = moe_pack4_e4m3(y[0]*inv_s, y[1]*inv_s, y[2]*inv_s, y[3]*inv_s);
    const unsigned int p1 = moe_pack4_e4m3(y[4]*inv_s, y[5]*inv_s, y[6]*inv_s, y[7]*inv_s);
    const unsigned int p2 = moe_pack4_e4m3(y[8]*inv_s, y[9]*inv_s, y[10]*inv_s, y[11]*inv_s);
    const unsigned int p3 = moe_pack4_e4m3(y[12]*inv_s, y[13]*inv_s, y[14]*inv_s, y[15]*inv_s);
    reinterpret_cast<uint4*>(next_fp4_q_opt + static_cast<std::size_t>(token) * 2048u)[tid] = make_uint4(p0, p1, p2, p3);
    const unsigned int eb_u = eb;
    const unsigned int e1 = __shfl_down_sync(0xFFFFFFFFu, eb_u, 2);
    const unsigned int e2 = __shfl_down_sync(0xFFFFFFFFu, eb_u, 4);
    const unsigned int e3 = __shfl_down_sync(0xFFFFFFFFu, eb_u, 6);
    if ((lane & 7u) == 0u) {
      const std::uint32_t sw = eb_u | (e1 << 8) | (e2 << 16) | (e3 << 24);
      *reinterpret_cast<std::uint32_t*>(next_sf_swz_opt + moe_sf_swz_off(token, tid >> 1, 64u)) = sw;
    }
  } else if (next_fp4_q_opt != nullptr && next_sf_swz_opt != nullptr) {
    const float inv_g6 = inv_g_a * (1.0f / 6.0f);
    const float g_a = __frcp_rn(inv_g_a);
    float f8_val;
    const unsigned int s0 = moe_f32_to_e4m3_fast(amax * inv_g6, f8_val);
    const float dec = __fmul_rn(f8_val, g_a);
    const float inv = (dec > 0.0f) ? __frcp_rn(dec) : 0.0f;
    unsigned int p_lo = 0u, p_hi = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      unsigned int b0, b1;
      asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
          : "=r"(b0)
          : "f"(__fmul_rn(y[2 * k], inv)), "f"(__fmul_rn(y[2 * k + 1], inv)));
      asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
          : "=r"(b1)
          : "f"(__fmul_rn(y[8 + 2 * k], inv)), "f"(__fmul_rn(y[8 + 2 * k + 1], inv)));
      p_lo |= b0 << (8 * k);
      p_hi |= b1 << (8 * k);
    }
    reinterpret_cast<uint2*>(next_fp4_q_opt + static_cast<std::size_t>(token) * 1024u)[tid] =
        make_uint2(p_lo, p_hi);
    const unsigned int s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 1);
    const unsigned int s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
    const unsigned int s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 3);
    if ((lane & 3u) == 0u) {
      const std::uint32_t sw = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
      *reinterpret_cast<std::uint32_t*>(next_sf_swz_opt + moe_sf_swz_off(token, tid, 128u)) = sw;
    }
  }
}

void ensure_moe_w4a4_smem_attrs() {
  static bool done = false;
  if (done) return;
  done = true;
  (void)cudaFuncSetAttribute(minicpmo_moe_w4a4_gate_up_silu_bm128_bn256_tiled,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(sizeof(W4GateUpBN256Smem)));
  (void)cudaFuncSetAttribute(minicpmo_moe_w4a4_down_bm128_bn256_tiled,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(sizeof(W4DownBN256Smem)));
  (void)cudaFuncSetAttribute(minicpmo_moe_w4a4_sh_gate_up_silu,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(sizeof(W4DownBN256Smem)));
  (void)cudaFuncSetAttribute(minicpmo_fused_router_gemm_softmax_topk_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(sizeof(FusedRouter128Smem)));
  (void)cudaFuncSetAttribute(minicpmo_fused_router_fp8_gemm_softmax_topk_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(sizeof(FusedRouterFp8Smem)));
  (void)cudaFuncSetAttribute(minicpmo_fused_router_nvfp4_gemm_softmax_topk_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(sizeof(FusedRouterNvfp4Smem)));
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
    const float* __restrict__ precomp_sh_scale_opt,   // [tokens] or nullptr
    __nv_bfloat16* __restrict__ hidden_inout,         // [tokens, 2048]
    __nv_bfloat16* __restrict__ dspark_taps_opt,      // [tokens, num_taps, 2048] or nullptr
    std::uint32_t tap_slot, std::uint32_t num_taps,
    const __nv_bfloat16* __restrict__ next_norm_w,    // [2048] or nullptr
    __nv_bfloat16* __restrict__ next_normed_opt,      // [tokens, 2048] or nullptr
    std::uint8_t* __restrict__ next_fp4_q_opt,        // [tokens, 1024] or nullptr
    std::uint8_t* __restrict__ next_sf_swz_opt,       // swizzled [m_pad, 128] or nullptr
    std::uint32_t num_tokens, std::uint32_t top_k, float rms_eps, float inv_g_a,
    bool next_is_mx8 = false) {
  atlas_pdl_enter();
  const std::uint32_t token = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;

  if (token >= num_tokens) {
    if (next_sf_swz_opt != nullptr) {
      if (next_is_mx8) {
        const std::uint32_t kb = tid >> 2;
        if ((lane & 15u) == 0u && kb < 64u) {
          *reinterpret_cast<std::uint32_t*>(next_sf_swz_opt + moe_sf_swz_off(token, kb, 64u)) = 0u;
        }
      } else {
        const std::uint32_t kb = tid >> 1;
        if ((lane & 7u) == 0u && kb < 128u) {
          *reinterpret_cast<std::uint32_t*>(next_sf_swz_opt + moe_sf_swz_off(token, kb, 128u)) = 0u;
        }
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
  if (precomp_sh_scale_opt != nullptr) {
    scale = precomp_sh_scale_opt[token];
  } else if (shared_gate_w != nullptr) {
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
  if (next_fp4_q_opt != nullptr && next_sf_swz_opt != nullptr && next_is_mx8) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    float inv_s;
    const unsigned char eb = moe_mx8_ue8m0(amax, inv_s);
    const unsigned int p0 = moe_pack4_e4m3(y[0]*inv_s, y[1]*inv_s, y[2]*inv_s, y[3]*inv_s);
    const unsigned int p1 = moe_pack4_e4m3(y[4]*inv_s, y[5]*inv_s, y[6]*inv_s, y[7]*inv_s);
    reinterpret_cast<uint2*>(next_fp4_q_opt + static_cast<std::size_t>(token) * 2048u)[tid] = make_uint2(p0, p1);
    const unsigned int eb_u = eb;
    const unsigned int e1 = __shfl_down_sync(0xFFFFFFFFu, eb_u, 4);
    const unsigned int e2 = __shfl_down_sync(0xFFFFFFFFu, eb_u, 8);
    const unsigned int e3 = __shfl_down_sync(0xFFFFFFFFu, eb_u, 12);
    if ((lane & 15u) == 0u) {
      const std::uint32_t sw = eb_u | (e1 << 8) | (e2 << 16) | (e3 << 24);
      *reinterpret_cast<std::uint32_t*>(next_sf_swz_opt + moe_sf_swz_off(token, tid >> 2, 64u)) = sw;
    }
  } else if (next_fp4_q_opt != nullptr && next_sf_swz_opt != nullptr) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    const float inv_g6 = inv_g_a * (1.0f / 6.0f);
    const float g_a = __frcp_rn(inv_g_a);
    float f8_val;
    const unsigned int s0 = moe_f32_to_e4m3_fast(amax * inv_g6, f8_val);
    const float dec = __fmul_rn(f8_val, g_a);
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
    __nv_bfloat16* __restrict__ dspark_tap_out,      // [T, tap_row_stride] or nullptr
    const __nv_bfloat16* __restrict__ next_norm_w,   // [H] or nullptr
    __nv_bfloat16* __restrict__ next_normed_out,     // [T, H] or nullptr
    std::uint32_t hidden, std::uint32_t top_k, float rms_eps, std::uint32_t tap_row_stride) {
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

  // 2. Weighted top-K routed expert reduction (unrolled 8-way L2 load hiding for top_k == 8!).
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (top_k == 8u) {
    uint4 rrv[8];
    float ww[8];
    const std::size_t slot0 = static_cast<std::size_t>(token) * 8u;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      ww[k] = __ldg(&topk_weights[slot0 + static_cast<std::size_t>(k)]);
      rrv[k] = __ldg(reinterpret_cast<const uint4*>(
          routed_slots + (slot0 + static_cast<std::size_t>(k)) * hidden + c));
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float w = ww[k];
      const unsigned int rw[4] = {rrv[k].x, rrv[k].y, rrv[k].z, rrv[k].w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 ef = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw[j]));
        acc[2 * j] = fmaf(w, ef.x, acc[2 * j]);
        acc[2 * j + 1] = fmaf(w, ef.y, acc[2 * j + 1]);
      }
    }
  } else {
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

  // 4. Optional DSpark tap store (post-layer residual output, strided directly into 5*H slot!).
  if (dspark_tap_out != nullptr) {
    const std::size_t tap_off = static_cast<std::size_t>(token) * tap_row_stride + c;
    *reinterpret_cast<uint4*>(dspark_tap_out + tap_off) = h_new_v;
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

void launch_moe_router_fused_prefill(const void* normed_bf16, const void* router_w_bf16,
                                     std::uint32_t* topk_ids, float* topk_weights,
                                     std::uint32_t num_tokens, void* stream) {
  if (num_tokens == 0u) return;
  ensure_moe_w4a4_smem_attrs();
  auto s = static_cast<cudaStream_t>(stream);
  launch_pdl(minicpmo_fused_router_gemm_softmax_topk_kernel, dim3((num_tokens + 127u) / 128u, 1u, 1u),
             dim3(512u, 1u, 1u), sizeof(FusedRouter128Smem), s,
             static_cast<const __nv_bfloat16*>(normed_bf16),
             static_cast<const __nv_bfloat16*>(router_w_bf16), topk_ids, topk_weights, num_tokens);
}

void launch_moe_router_fused_fp8_prefill(const std::uint8_t* normed_fp8, const float* normed_sc,
                                         const std::uint8_t* router_w_fp8,
                                         const float* router_w_sc, std::uint32_t* topk_ids,
                                         float* topk_weights, std::uint32_t num_tokens,
                                         void* stream) {
  if (num_tokens == 0u) return;
  ensure_moe_w4a4_smem_attrs();
  auto s = static_cast<cudaStream_t>(stream);
  launch_pdl(minicpmo_fused_router_fp8_gemm_softmax_topk_kernel,
             dim3((num_tokens + 127u) / 128u, 1u, 1u), dim3(512u, 1u, 1u),
             sizeof(FusedRouterFp8Smem), s, normed_fp8, normed_sc, router_w_fp8, router_w_sc,
             topk_ids, topk_weights, num_tokens);
}

void launch_moe_router_fused_nvfp4_prefill(const std::uint8_t* a_fp4, const std::uint8_t* a_sc_lin,
                                           const std::uint8_t* router_w_q,
                                           const std::uint8_t* router_w_s,
                                           const float* router_w_s2, float a_g_scale,
                                           std::uint32_t* topk_ids, float* topk_weights,
                                           std::uint32_t num_tokens, void* stream) {
  if (num_tokens == 0u) return;
  ensure_moe_w4a4_smem_attrs();
  auto s = static_cast<cudaStream_t>(stream);
  launch_pdl(minicpmo_fused_router_nvfp4_gemm_softmax_topk_kernel,
             dim3((num_tokens + 127u) / 128u, 1u, 1u), dim3(512u, 1u, 1u),
             sizeof(FusedRouterNvfp4Smem), s, a_fp4, a_sc_lin, router_w_q, router_w_s, router_w_s2,
             a_g_scale, topk_ids, topk_weights, num_tokens);
}

void launch_dense_w4a4_streaming_bf16(const std::uint8_t* a_fp4, const std::uint8_t* a_sf_swz,
                                      float a_g_scale, const Nvfp4LinearView& w, void* out_bf16,
                                      std::uint32_t M, bool add_resid, void* stream) {
  if (M == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t m_tiles = (M + 127u) >> 7;
  const std::uint32_t n_tiles = w.N >> 7;
  const float alpha = w.s2 * a_g_scale;
  if (add_resid) {
    const std::uint32_t gy = ((m_tiles + 7u) / 8u) * 8u;
    minicpmo_moe_w4a4_dense_128x128_2bar_g8_resid<<<dim3(n_tiles, gy, 1u), 256u, 0u, s>>>(
        a_fp4, a_sf_swz, w.q, w.s_swz, alpha, static_cast<__nv_bfloat16*>(out_bf16), M, w.N, w.K);
  } else if (w.N <= 4096u) {
    const std::uint32_t gy = ((m_tiles + 7u) / 8u) * 8u;
    minicpmo_moe_w4a4_dense_128x128_2bar_g8<<<dim3(n_tiles, gy, 1u), 256u, 0u, s>>>(
        a_fp4, a_sf_swz, w.q, w.s_swz, alpha, static_cast<__nv_bfloat16*>(out_bf16), M, w.N, w.K);
  } else {
    minicpmo_moe_w4a4_dense_128x128_2bar_g0<<<dim3(n_tiles, m_tiles, 1u), 256u, 0u, s>>>(
        a_fp4, a_sf_swz, w.q, w.s_swz, alpha, static_cast<__nv_bfloat16*>(out_bf16), M, w.N, w.K);
  }
}


void launch_moe_sh_down_mxfp8_int8_g16(const std::uint8_t* act_q, const std::uint8_t* act_sc_lin,
                                       const Nvfp4LinearView& sh_down,
                                       const float* precomp_sh_scale_opt, void* sh_out_int8_buf,
                                       std::uint32_t M, void* stream) {
  if (M == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t m_tiles = (M + 127u) >> 7;
  auto* c_q = static_cast<signed char*>(sh_out_int8_buf);
  auto* c_sc = reinterpret_cast<__half*>(c_q + static_cast<std::size_t>(M) * sh_down.N);
  minicpmo_moe_mx8_sh_down_int8_g16_128_2bar<<<dim3(sh_down.N >> 7, m_tiles, 1u), 256u, 0u, s>>>(
      act_q, act_sc_lin, sh_down.mx8_q, sh_down.mx8_sc, precomp_sh_scale_opt, c_q, c_sc, M,
      sh_down.N, sh_down.K);
}

void launch_gdn_qkvz_w4a4_hm_i8(const std::uint8_t* a_fp4, const std::uint8_t* a_sf_swz,
                                float a_g_scale, const Nvfp4LinearView& w, void* out_q_i8,
                                void* out_sc_f16, std::uint32_t M, void* stream) {
  if (M == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t m_tiles = (M + 127u) >> 7;
  const std::uint32_t n_tiles = w.N >> 7;
  const float alpha = w.s2 * a_g_scale;
  minicpmo_moe_w4a4_dense_128x128_2bar_hm_i8<<<dim3(n_tiles, m_tiles, 1u), 256u, 0u, s>>>(
      a_fp4, a_sf_swz, w.q, w.s_swz, alpha, static_cast<signed char*>(out_q_i8),
      static_cast<__half*>(out_sc_f16), M, w.N, w.K);
}

void launch_gdn_qkvz_w4a4_hm_qkv_bf16_z_i8(const std::uint8_t* a_fp4,
                                           const std::uint8_t* a_sf_swz, float a_g_scale,
                                           const Nvfp4LinearView& w, void* out_qkv_bf16,
                                           void* out_z_q_i8, void* out_z_sc_f16, std::uint32_t M,
                                           std::uint32_t qkv_heads, void* stream) {
  if (M == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t m_tiles = (M + 127u) >> 7;
  const std::uint32_t n_tiles = w.N >> 7;
  const float alpha = w.s2 * a_g_scale;
  minicpmo_moe_w4a4_dense_128x128_2bar_hm_qkv_bf16_z_i8<<<dim3(n_tiles, m_tiles, 1u), 256u, 0u,
                                                          s>>>(
      a_fp4, a_sf_swz, w.q, w.s_swz, alpha, static_cast<__nv_bfloat16*>(out_qkv_bf16),
      static_cast<signed char*>(out_z_q_i8), static_cast<__half*>(out_z_sc_f16), M, w.N, w.K,
      qkv_heads);
}

bool moe_prefill_uses_int6_g16(std::uint32_t num_tokens, std::uint32_t hidden,
                               std::uint32_t inter) {
  static const bool allow_bn256 = []() -> bool {
    const char* e = std::getenv("GLITTER_MINICPMO_W4A4_BN256");
    return !(e && std::strcmp(e, "0") == 0);
  }();
  static const bool allow_down_int8 = []() -> bool {
    const char* e = std::getenv("GLITTER_MINICPMO_MOE_DOWN_INT8");
    return (e && std::strcmp(e, "1") == 0);
  }();
  static const bool allow_down_fp8 = []() -> bool {
    const char* e = std::getenv("GLITTER_MINICPMO_MOE_DOWN_FP8");
    return !(e && std::strcmp(e, "0") == 0);
  }();
  static const bool allow_down_int6 = []() -> bool {
    const char* e = std::getenv("GLITTER_MINICPMO_MOE_DOWN_INT6");
    return !(e && std::strcmp(e, "0") == 0);
  }();
  return allow_bn256 && (!allow_down_int8) && allow_down_fp8 && allow_down_int6 &&
         (hidden == 2048u) && (inter == 512u) && (num_tokens >= 256u);
}

void launch_moe_shared_prefill_w4a4_bf16(const std::uint8_t* a_fp4, const std::uint8_t* a_sc_lin,
                                         float a_g_scale, float act_inv_g,
                                         const Nvfp4LinearView& sh_gate,
                                         const Nvfp4LinearView& sh_up,
                                         const Nvfp4LinearView& sh_down,
                                         const float* precomp_sh_scale_opt,
                                         std::uint8_t* act_q_scratch,
                                         std::uint8_t* act_sc_scratch, void* sh_out_bf16_buf,
                                         std::uint32_t num_tokens, void* stream, bool sh_int8) {
  if (num_tokens == 0u) return;
  ensure_moe_w4a4_smem_attrs();
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t m_tiles = (num_tokens + 127u) / 128u;
  const std::uint32_t I = sh_gate.N;
  const std::uint32_t H = sh_gate.K;
  minicpmo_moe_w4a4_sh_gate_up_silu<<<dim3(I / 128u, m_tiles, 1u), 512u, sizeof(W4DownBN256Smem),
                                      s>>>(
      a_fp4, a_sc_lin, sh_gate.q, sh_gate.s, sh_gate.s2 * a_g_scale, sh_up.q, sh_up.s,
      sh_up.s2 * a_g_scale, act_inv_g, act_q_scratch, act_sc_scratch, num_tokens, I, H);
  if (sh_int8) {
    auto* c_q = static_cast<signed char*>(sh_out_bf16_buf);
    auto* c_sc = reinterpret_cast<__half*>(c_q + static_cast<std::size_t>(num_tokens) * H);
    minicpmo_moe_w4a4_sh_down_int8_g16_128_2bar<<<dim3(H / 128u, m_tiles, 1u), 256u, 0u, s>>>(
        act_q_scratch, act_sc_scratch, sh_down.q, sh_down.s, sh_down.s2 * (1.0f / act_inv_g),
        precomp_sh_scale_opt, c_q, c_sc, num_tokens, H, I);
  } else {
    minicpmo_moe_w4a4_sh_down_bf16_128_2bar<<<dim3(H / 128u, m_tiles, 1u), 256u, 0u, s>>>(
        act_q_scratch, act_sc_scratch, sh_down.q, sh_down.s, sh_down.s2 * (1.0f / act_inv_g),
        precomp_sh_scale_opt, static_cast<__nv_bfloat16*>(sh_out_bf16_buf), num_tokens, H, I);
  }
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
                             float rms_eps, float next_inv_g_a,
                             const float* precomp_sh_scale_opt, bool shared_out_prescaled,
                             bool shared_out_is_int8, void* wait_event_before_unperm, bool next_is_mx8) {
  if (num_tokens == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);

  // 100%-Bit-Exact 16-warp BM128/BN256 gate_up + down (zero atomics, st.global.cs streaming!)
  static const bool allow_bn256 = []() -> bool {
    const char* e = std::getenv("GLITTER_MINICPMO_W4A4_BN256");
    return !(e && std::strcmp(e, "0") == 0);
  }();

  const bool do_bn256 = allow_bn256 && (hidden == 2048u) && (inter == 512u) &&
                        (tile_desc_buf != nullptr) && (tile_cnt_buf != nullptr) &&
                        (num_tokens >= 256u);
  if (do_bn256) ensure_moe_w4a4_smem_attrs();

  const std::uint32_t max_tiles_128 = num_experts + ((num_tokens * top_k) >> 7) + 1u;

  // 1. Counting sort routed assignments by expert ID + strict-descending BM=128 tile descriptors.
  if (do_bn256 && num_experts <= 256u && expert_down_bf16 != nullptr) {
    const std::uint32_t slots = num_tokens * top_k;
    auto* block_hist = reinterpret_cast<unsigned int*>(expert_down_bf16);
    launch_pdl(minicpmo_moe_hist48_kernel, dim3(kMoeSortCtas, 1u, 1u), dim3(256u, 1u, 1u), 0u, s,
               topk_ids, block_hist, slots, num_experts);
    launch_pdl(minicpmo_moe_prefix_desc_tiles_kernel, dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), 0u, s,
               block_hist, expert_offsets, tile_desc_buf, tile_cnt_buf, num_experts);
    launch_pdl(minicpmo_moe_scatter48_kernel, dim3(kMoeSortCtas, 1u, 1u), dim3(256u, 1u, 1u), 0u, s,
               topk_ids, block_hist, sorted_token_ids, token_to_perm, slots, num_experts, top_k);
  } else {
    launch_pdl(minicpmo_moe_count_sort_kernel, dim3(1u, 1u, 1u), dim3(1024u, 1u, 1u), 0u, s,
               topk_ids, static_cast<const float*>(nullptr), expert_offsets, sorted_token_ids,
               token_to_perm, static_cast<float*>(nullptr), static_cast<std::uint32_t*>(nullptr),
               do_bn256 ? tile_desc_buf : nullptr, do_bn256 ? tile_cnt_buf : nullptr, num_tokens,
               num_experts, top_k);
  }

  // 2. Quantize input [num_tokens, H] BF16 -> NVFP4 under layer global scale g1 (skipped if fused!).
  if (!a_already_quantized) {
    const std::uint32_t a_groups = num_tokens * (hidden >> 4);
    minicpmo_moe_w4a4_quant_input<<<(a_groups + 255u) / 256u, 256u, 0, s>>>(
        static_cast<const __nv_bfloat16*>(normed_bf16), a_q_buf, a_sc_buf, routed.input_g1,
        a_groups);
  }

  const std::uint32_t avg_tiles =
      ((num_tokens * top_k) + num_experts * W4_BM - 1u) / (num_experts * W4_BM);
  const std::uint32_t row_tiles = std::clamp(avg_tiles + 1u, 1u, 8u);

  // 3. Fused W4A4 gate + up + SiLU -> NVFP4 intermediate [slots, I/2] + [slots, I/16].
  if (do_bn256) {
    const std::uint32_t gate_up_gy = (max_tiles_128 + 7u) & ~7u;
    minicpmo_moe_w4a4_gate_up_silu_bm128_bn256_tiled<<<dim3(inter / 128u, gate_up_gy, 1u), 512u,
                                                       sizeof(W4GateUpBN256Smem), s>>>(
        a_q_buf, a_sc_buf, reinterpret_cast<const unsigned long long*>(routed.gate_q_ptrs),
        reinterpret_cast<const unsigned long long*>(routed.gate_sc_ptrs), routed.gate_alpha,
        reinterpret_cast<const unsigned long long*>(routed.up_q_ptrs),
        reinterpret_cast<const unsigned long long*>(routed.up_sc_ptrs), routed.up_alpha,
        routed.act_gscale, act_q_buf, act_sc_buf, expert_offsets, sorted_token_ids, tile_desc_buf,
        tile_cnt_buf + 1u, inter, hidden);
  } else {
    minicpmo_moe_w4a4_gate_up_silu<<<dim3(inter / 64u, row_tiles, num_experts), 256u, 0, s>>>(
        a_q_buf, a_sc_buf, reinterpret_cast<const unsigned long long*>(routed.gate_q_ptrs),
        reinterpret_cast<const unsigned long long*>(routed.gate_sc_ptrs), routed.gate_alpha,
        reinterpret_cast<const unsigned long long*>(routed.up_q_ptrs),
        reinterpret_cast<const unsigned long long*>(routed.up_sc_ptrs), routed.up_alpha,
        routed.act_gscale, act_q_buf, act_sc_buf, expert_offsets, sorted_token_ids, num_experts,
        inter, hidden);
  }

  // 4-5. Wave P6-4: 100%-Bit-Deterministic INT6-g16 (default ON, 1.75 KB/row, -10.7 ms vs FP8-g64!)
  //      with FP8-g64 (`GLITTER_MINICPMO_MOE_DOWN_INT6=0`), BF16 (`MOE_DOWN_FP8=0`), and INT8!
  static const bool allow_down_int8 = []() -> bool {
    const char* e = std::getenv("GLITTER_MINICPMO_MOE_DOWN_INT8");
    return (e && std::strcmp(e, "1") == 0);
  }();
  static const bool allow_down_fp8 = []() -> bool {
    const char* e = std::getenv("GLITTER_MINICPMO_MOE_DOWN_FP8");
    return !(e && std::strcmp(e, "0") == 0);
  }();
  static const bool allow_down_int6 = []() -> bool {
    const char* e = std::getenv("GLITTER_MINICPMO_MOE_DOWN_INT6");
    return !(e && std::strcmp(e, "0") == 0);
  }();
  const bool do_down_int8 = allow_down_int8 && do_bn256 && (hidden_inout_bf16 != nullptr) &&
                            (hidden == 2048u);
  const bool do_down_int6 = (!do_down_int8) && allow_down_fp8 && allow_down_int6 && do_bn256 &&
                            (hidden_inout_bf16 != nullptr) && (hidden == 2048u);
  const bool do_down_fp8 = (!do_down_int8) && (!do_down_int6) && allow_down_fp8 && do_bn256 &&
                           (hidden_inout_bf16 != nullptr) && (hidden == 2048u);

  // If `shared_out_bf16` is already prescaled by `sigmoid(shared_gate)`, pass nullptr for
  // gate weights & scale so fallback unpermute paths (`FP8`/`INT8`/`BF16`) use `scale = 1.0f`!
  const void* eff_sh_gate_w = shared_out_prescaled ? nullptr : shared_gate_w_bf16;
  const float* eff_sh_scale = shared_out_prescaled ? nullptr : precomp_sh_scale_opt;

  if (do_down_int6) {
    const std::size_t slots = static_cast<std::size_t>(num_tokens) * top_k;
    auto* c_q = static_cast<unsigned char*>(expert_down_bf16);
    auto* c_sc = reinterpret_cast<__half*>(c_q + slots * ((hidden * 3u) >> 2));
    const std::uint32_t grid_m =
        (next_sf_swz_opt != nullptr) ? ((num_tokens + 127u) & ~127u) : num_tokens;
    const std::uint32_t down_i6_gy = ((max_tiles_128 + 11u) / 12u) * 12u;
    minicpmo_moe_w4a4_down_int6_g16_2bar_tiled<<<dim3(hidden / 128u, down_i6_gy, 1u), 256u, 0u,
                                                 s>>>(
        act_q_buf, act_sc_buf, reinterpret_cast<const unsigned long long*>(routed.down_q_ptrs),
        reinterpret_cast<const unsigned long long*>(routed.down_sc_ptrs), routed.down_alpha, c_q,
        c_sc, expert_offsets, tile_desc_buf, tile_cnt_buf + 1u, hidden, inter);
    if (wait_event_before_unperm != nullptr) {
      cudaStreamWaitEvent(s, static_cast<cudaEvent_t>(wait_event_before_unperm), 0u);
    }
    if (shared_out_prescaled && shared_out_is_int8) {
      launch_pdl(minicpmo_moe_unpermute_blend_int6_g16_resid_norm_fp4_kernel<true, true>,
                 dim3(grid_m, 1u, 1u), dim3(128u, 1u, 1u), 0u, s,
                 reinterpret_cast<const unsigned int*>(c_q), c_sc, token_to_perm, topk_weights,
                 shared_out_bf16, static_cast<const __nv_bfloat16*>(normed_bf16),
                 static_cast<const __nv_bfloat16*>(nullptr), static_cast<const float*>(nullptr),
                 static_cast<__nv_bfloat16*>(hidden_inout_bf16),
                 static_cast<__nv_bfloat16*>(dspark_taps_bf16), tap_slot, num_taps,
                 static_cast<const __nv_bfloat16*>(next_norm_w),
                 static_cast<__nv_bfloat16*>(next_normed_bf16_opt), next_fp4_q_opt,
                 next_sf_swz_opt, num_tokens, top_k, rms_eps, next_inv_g_a, next_is_mx8);
    } else if (shared_out_prescaled) {
      launch_pdl(minicpmo_moe_unpermute_blend_int6_g16_resid_norm_fp4_kernel<true, false>,
                 dim3(grid_m, 1u, 1u), dim3(128u, 1u, 1u), 0u, s,
                 reinterpret_cast<const unsigned int*>(c_q), c_sc, token_to_perm, topk_weights,
                 shared_out_bf16, static_cast<const __nv_bfloat16*>(normed_bf16),
                 static_cast<const __nv_bfloat16*>(nullptr), static_cast<const float*>(nullptr),
                 static_cast<__nv_bfloat16*>(hidden_inout_bf16),
                 static_cast<__nv_bfloat16*>(dspark_taps_bf16), tap_slot, num_taps,
                 static_cast<const __nv_bfloat16*>(next_norm_w),
                 static_cast<__nv_bfloat16*>(next_normed_bf16_opt), next_fp4_q_opt,
                 next_sf_swz_opt, num_tokens, top_k, rms_eps, next_inv_g_a, next_is_mx8);
    } else {
      launch_pdl(minicpmo_moe_unpermute_blend_int6_g16_resid_norm_fp4_kernel<false, false>,
                 dim3(grid_m, 1u, 1u), dim3(128u, 1u, 1u), 0u, s,
                 reinterpret_cast<const unsigned int*>(c_q), c_sc, token_to_perm, topk_weights,
                 shared_out_bf16, static_cast<const __nv_bfloat16*>(normed_bf16),
                 static_cast<const __nv_bfloat16*>(eff_sh_gate_w), eff_sh_scale,
                 static_cast<__nv_bfloat16*>(hidden_inout_bf16),
                 static_cast<__nv_bfloat16*>(dspark_taps_bf16), tap_slot, num_taps,
                 static_cast<const __nv_bfloat16*>(next_norm_w),
                 static_cast<__nv_bfloat16*>(next_normed_bf16_opt), next_fp4_q_opt,
                 next_sf_swz_opt, num_tokens, top_k, rms_eps, next_inv_g_a, next_is_mx8);
    }
    return;
  }

  if (do_down_fp8) {
    static const bool allow_down_fp8_g64 = []() -> bool {
      const char* e = std::getenv("GLITTER_MINICPMO_MOE_DOWN_FP8_G64");
      return !(e && std::strcmp(e, "0") == 0);
    }();
    const std::size_t slots = static_cast<std::size_t>(num_tokens) * top_k;
    auto* c_q = static_cast<unsigned char*>(expert_down_bf16);
    auto* c_sc = reinterpret_cast<__half*>(c_q + slots * hidden);
    const std::uint32_t grid_m =
        (next_sf_swz_opt != nullptr) ? ((num_tokens + 127u) & ~127u) : num_tokens;
    if (allow_down_fp8_g64) {
      minicpmo_moe_w4a4_down_fp8_g64_tiled<<<dim3(hidden / 128u, max_tiles_128, 1u), 256u, 0u, s>>>(
          act_q_buf, act_sc_buf, reinterpret_cast<const unsigned long long*>(routed.down_q_ptrs),
          reinterpret_cast<const unsigned long long*>(routed.down_sc_ptrs), routed.down_alpha, c_q,
          c_sc, expert_offsets, tile_desc_buf, tile_cnt_buf + 1u, hidden, inter);
      if (wait_event_before_unperm != nullptr) {
        cudaStreamWaitEvent(s, static_cast<cudaEvent_t>(wait_event_before_unperm), 0u);
      }
      launch_pdl(minicpmo_moe_unpermute_blend_fp8_resid_norm_fp4_kernel<true, false>,
                 dim3(grid_m, 1u, 1u), dim3(256u, 1u, 1u), 0u, s, c_q, c_sc, token_to_perm,
                 topk_weights, shared_out_bf16, static_cast<const __nv_bfloat16*>(normed_bf16),
                 static_cast<const __nv_bfloat16*>(eff_sh_gate_w), eff_sh_scale,
                 static_cast<__nv_bfloat16*>(hidden_inout_bf16),
                 static_cast<__nv_bfloat16*>(dspark_taps_bf16), tap_slot, num_taps,
                 static_cast<const __nv_bfloat16*>(next_norm_w),
                 static_cast<__nv_bfloat16*>(next_normed_bf16_opt), next_fp4_q_opt,
                 next_sf_swz_opt, num_tokens, top_k, rms_eps, next_inv_g_a, next_is_mx8);
    } else {
      minicpmo_moe_w4a4_down_fp8_g16_tiled<<<dim3(hidden / 128u, max_tiles_128, 1u), 256u, 0u, s>>>(
          act_q_buf, act_sc_buf, reinterpret_cast<const unsigned long long*>(routed.down_q_ptrs),
          reinterpret_cast<const unsigned long long*>(routed.down_sc_ptrs), routed.down_alpha, c_q,
          c_sc, expert_offsets, tile_desc_buf, tile_cnt_buf + 1u, hidden, inter);
      if (wait_event_before_unperm != nullptr) {
        cudaStreamWaitEvent(s, static_cast<cudaEvent_t>(wait_event_before_unperm), 0u);
      }
      launch_pdl(minicpmo_moe_unpermute_blend_fp8_resid_norm_fp4_kernel<false, false>,
                 dim3(grid_m, 1u, 1u), dim3(256u, 1u, 1u), 0u, s, c_q, c_sc, token_to_perm,
                 topk_weights, shared_out_bf16, static_cast<const __nv_bfloat16*>(normed_bf16),
                 static_cast<const __nv_bfloat16*>(eff_sh_gate_w), eff_sh_scale,
                 static_cast<__nv_bfloat16*>(hidden_inout_bf16),
                 static_cast<__nv_bfloat16*>(dspark_taps_bf16), tap_slot, num_taps,
                 static_cast<const __nv_bfloat16*>(next_norm_w),
                 static_cast<__nv_bfloat16*>(next_normed_bf16_opt), next_fp4_q_opt,
                 next_sf_swz_opt, num_tokens, top_k, rms_eps, next_inv_g_a, next_is_mx8);
    }
    return;
  }

  if (do_down_int8) {
    const std::size_t slots = static_cast<std::size_t>(num_tokens) * top_k;
    auto* c_q = static_cast<signed char*>(expert_down_bf16);
    auto* c_sc = reinterpret_cast<__half*>(c_q + slots * hidden);
    minicpmo_moe_w4a4_down_int8_tiled<<<dim3(hidden / 128u, max_tiles_128, 1u), 256u, 0u, s>>>(
        act_q_buf, act_sc_buf, reinterpret_cast<const unsigned long long*>(routed.down_q_ptrs),
        reinterpret_cast<const unsigned long long*>(routed.down_sc_ptrs), routed.down_alpha, c_q,
        c_sc, expert_offsets, tile_desc_buf, tile_cnt_buf + 1u, hidden, inter);
    if (wait_event_before_unperm != nullptr) {
      cudaStreamWaitEvent(s, static_cast<cudaEvent_t>(wait_event_before_unperm), 0u);
    }
    const std::uint32_t grid_m =
        (next_sf_swz_opt != nullptr) ? ((num_tokens + 127u) & ~127u) : num_tokens;
    launch_pdl(minicpmo_moe_unpermute_blend_int8_resid_norm_fp4_kernel, dim3(grid_m, 1u, 1u),
               dim3(256u, 1u, 1u), 0u, s, c_q, c_sc, token_to_perm, topk_weights,
               static_cast<const __nv_bfloat16*>(shared_out_bf16),
               static_cast<const __nv_bfloat16*>(normed_bf16),
               static_cast<const __nv_bfloat16*>(eff_sh_gate_w), eff_sh_scale,
               static_cast<__nv_bfloat16*>(hidden_inout_bf16),
               static_cast<__nv_bfloat16*>(dspark_taps_bf16), tap_slot, num_taps,
               static_cast<const __nv_bfloat16*>(next_norm_w),
               static_cast<__nv_bfloat16*>(next_normed_bf16_opt), next_fp4_q_opt, next_sf_swz_opt,
               num_tokens, top_k, rms_eps, next_inv_g_a, next_is_mx8);
    return;
  }

  if (do_bn256) {
    minicpmo_moe_w4a4_down_tiled<<<dim3(hidden / 128u, max_tiles_128, 1u), 256u, 0u, s>>>(
        act_q_buf, act_sc_buf, reinterpret_cast<const unsigned long long*>(routed.down_q_ptrs),
        reinterpret_cast<const unsigned long long*>(routed.down_sc_ptrs), routed.down_alpha,
        static_cast<__nv_bfloat16*>(expert_down_bf16), expert_offsets, tile_desc_buf,
        tile_cnt_buf + 1u, hidden, inter);
  } else {
    minicpmo_moe_w4a4_down<<<dim3(hidden / 128u, row_tiles, num_experts), 256u, 0, s>>>(
        act_q_buf, act_sc_buf, reinterpret_cast<const unsigned long long*>(routed.down_q_ptrs),
        reinterpret_cast<const unsigned long long*>(routed.down_sc_ptrs), routed.down_alpha,
        static_cast<__nv_bfloat16*>(expert_down_bf16), expert_offsets, num_experts, hidden, inter);
  }
  if (wait_event_before_unperm != nullptr) {
    cudaStreamWaitEvent(s, static_cast<cudaEvent_t>(wait_event_before_unperm), 0u);
  }

  if (hidden_inout_bf16 != nullptr && hidden == 2048u) {
    const std::uint32_t grid_m =
        (next_sf_swz_opt != nullptr) ? ((num_tokens + 127u) & ~127u) : num_tokens;
    launch_pdl(minicpmo_moe_unpermute_blend_resid_norm_fp4_kernel, dim3(grid_m, 1u, 1u),
               dim3(256u, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(expert_down_bf16),
               token_to_perm, reinterpret_cast<const int*>(topk_ids), topk_weights,
               static_cast<const __nv_bfloat16*>(shared_out_bf16),
               static_cast<const __nv_bfloat16*>(normed_bf16),
               static_cast<const __nv_bfloat16*>(eff_sh_gate_w), eff_sh_scale,
               static_cast<__nv_bfloat16*>(hidden_inout_bf16),
               static_cast<__nv_bfloat16*>(dspark_taps_bf16), tap_slot, num_taps,
               static_cast<const __nv_bfloat16*>(next_norm_w),
               static_cast<__nv_bfloat16*>(next_normed_bf16_opt), next_fp4_q_opt, next_sf_swz_opt,
               num_tokens, top_k, rms_eps, next_inv_g_a, next_is_mx8);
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
  if (sub == 0u && lane == 0u) {
    const float lv = s_part[warp] + s_part[warp + 1u];
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(logits_scratch + e), "f"(lv) : "memory");
  }

  __syncthreads();
  __threadfence();
  __shared__ int s_is_last;
  if (tid == 0u) {
    unsigned int prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev) : "l"(done_cnt) : "memory");
    const int last = (prev == gridDim.x - 1u) ? 1 : 0;
    if (last) {
      asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(done_cnt) : "memory");
    }
    s_is_last = last;
  }
  __syncthreads();
  if (!s_is_last) return;

  // Last CTA: exact softmax over all 256 logits (2 experts per thread across 128 threads) + top-8!
  const std::uint32_t e0 = tid;
  const std::uint32_t e1 = tid + 128u;
  const float r0 = __ldcg(&logits_scratch[e0]);
  const float r1 = __ldcg(&logits_scratch[e1]);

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

  // Wave D2: Pipelined 1-half-ahead prefetch across n0 & n1 (cuts live weight regs 2x -> 4+ CTAs/SM!).
  const std::uint32_t n0 = blockIdx.x * 8u + warp * 2u;
  const std::uint32_t n1 = n0 + 1u;
  const __nv_bfloat16* ap0 = s_a + lane * 32u;
  const __nv_bfloat16* ap1 = s_a + 1024u + lane * 32u;

  uint4 gw0 = k1_ld_ca16(gq + static_cast<std::size_t>(n0) * 1024u + lane * 16u);
  unsigned short gsc0 = __ldg(gs + static_cast<std::size_t>(n0) * 64u + lane);
  uint4 uw0 = k1_ld_ca16(uq + static_cast<std::size_t>(n0) * 1024u + lane * 16u);
  unsigned short usc0 = __ldg(us + static_cast<std::size_t>(n0) * 64u + lane);

  uint4 gw1 = k1_ld_ca16(gq + static_cast<std::size_t>(n0) * 1024u + 512u + lane * 16u);
  unsigned short gsc1 = __ldg(gs + static_cast<std::size_t>(n0) * 64u + 32u + lane);
  uint4 uw1 = k1_ld_ca16(uq + static_cast<std::size_t>(n0) * 1024u + 512u + lane * 16u);
  unsigned short usc1 = __ldg(us + static_cast<std::size_t>(n0) * 64u + 32u + lane);

  float dg0 = k1_dot32_nvfp4(gw0, gsc0, ap0);
  float du0 = k1_dot32_nvfp4(uw0, usc0, ap0);

  gw0 = k1_ld_ca16(gq + static_cast<std::size_t>(n1) * 1024u + lane * 16u);
  gsc0 = __ldg(gs + static_cast<std::size_t>(n1) * 64u + lane);
  uw0 = k1_ld_ca16(uq + static_cast<std::size_t>(n1) * 1024u + lane * 16u);
  usc0 = __ldg(us + static_cast<std::size_t>(n1) * 64u + lane);

  dg0 += k1_dot32_nvfp4(gw1, gsc1, ap1);
  du0 += k1_dot32_nvfp4(uw1, usc1, ap1);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    dg0 += __shfl_xor_sync(0xFFFFFFFFu, dg0, off);
    du0 += __shfl_xor_sync(0xFFFFFFFFu, du0, off);
  }
  if (lane == 0u) {
    const float gval = __bfloat162float(__float2bfloat16_rn(dg0 * gs2));
    const float uval = __bfloat162float(__float2bfloat16_rn(du0 * us2));
    const float silu = gval / (1.0f + __expf(-gval));
    act_out[static_cast<std::size_t>(s) * I + n0] = __float2bfloat16_rn(silu * uval);
  }

  gw1 = k1_ld_ca16(gq + static_cast<std::size_t>(n1) * 1024u + 512u + lane * 16u);
  gsc1 = __ldg(gs + static_cast<std::size_t>(n1) * 64u + 32u + lane);
  uw1 = k1_ld_ca16(uq + static_cast<std::size_t>(n1) * 1024u + 512u + lane * 16u);
  usc1 = __ldg(us + static_cast<std::size_t>(n1) * 64u + 32u + lane);

  float dg1 = k1_dot32_nvfp4(gw0, gsc0, ap0) + k1_dot32_nvfp4(gw1, gsc1, ap1);
  float du1 = k1_dot32_nvfp4(uw0, usc0, ap0) + k1_dot32_nvfp4(uw1, usc1, ap1);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    dg1 += __shfl_xor_sync(0xFFFFFFFFu, dg1, off);
    du1 += __shfl_xor_sync(0xFFFFFFFFu, du1, off);
  }
  if (lane == 0u) {
    const float gval = __bfloat162float(__float2bfloat16_rn(dg1 * gs2));
    const float uval = __bfloat162float(__float2bfloat16_rn(du1 * us2));
    const float silu = gval / (1.0f + __expf(-gval));
    act_out[static_cast<std::size_t>(s) * I + n1] = __float2bfloat16_rn(silu * uval);
  }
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

// ── Wave D1: Single-Launch Fused FP8 MoE Router (K=1..16, 21 MB total across 40L -> ~0.11 ms!) ──
namespace {

template <bool HI>
__device__ __forceinline__ unsigned int rtr_fp8_pair(unsigned int w) {
  const unsigned int x = __byte_perm(w, 0u, HI ? 0x4342u : 0x4140u);
  unsigned int d;
  const unsigned int a = ((x << 8) & 0x80008000u) | ((x << 4) & 0x07F007F0u);
  const unsigned int s = 0x77807780u;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(s));
  return d;
}

__device__ __forceinline__ void rtr_mma(float (&c)[4], unsigned int a0, unsigned int a1,
                                        unsigned int a2, unsigned int a3, unsigned int b0,
                                        unsigned int b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// K=1: 128 CTAs x 128 threads (2 experts/CTA, 2 warps/expert -> 512 warps, 512B coalesced bursts).
__global__ void __launch_bounds__(128, 4) minicpmo_router_fp8_k1_fused_kernel(
    const __nv_bfloat16* __restrict__ normed, const std::uint8_t* __restrict__ router_w_fp8,
    const float* __restrict__ router_w_sc, float* __restrict__ logits_scratch,
    std::uint32_t* __restrict__ done_cnt, std::uint32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights) {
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
  const std::uint32_t sub = warp & 1u;  // 2 warps split K=2048 -> 1024 FP8 weights (2 uint4/lane)
  const auto* w4 =
      reinterpret_cast<const uint4*>(router_w_fp8 + static_cast<std::size_t>(e) * H) + sub * 64u;
  const uint4* sa_sub = sa4 + sub * 128u;

  uint4 w_cur = k1_ld_ca16(w4 + lane);
  uint4 w_nxt = k1_ld_ca16(w4 + 32u + lane);
  float sum = 0.0f;

  auto acc16 = [&](uint4 wv, const uint4* ap) {
    const uint4 a0 = ap[0];
    const uint4 a1 = ap[1];
    const auto* ab0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
    const auto* ab1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
    const unsigned int ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(
          static_cast<__nv_fp8x2_storage_t>(ws[g] & 0xFFFFu), __NV_E4M3);
      const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(
          static_cast<__nv_fp8x2_storage_t>(ws[g] >> 16u), __NV_E4M3);
      const float2 wf0 = __half22float2(__half2(h0));
      const float2 wf1 = __half22float2(__half2(h1));
      const float2 af0 = __bfloat1622float2(ab0[2 * g]);
      const float2 af1 = __bfloat1622float2(ab0[2 * g + 1]);
      sum = fmaf(wf0.x, af0.x, fmaf(wf0.y, af0.y, fmaf(wf1.x, af1.x, fmaf(wf1.y, af1.y, sum))));
    }
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(
          static_cast<__nv_fp8x2_storage_t>(ws[2 + g] & 0xFFFFu), __NV_E4M3);
      const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(
          static_cast<__nv_fp8x2_storage_t>(ws[2 + g] >> 16u), __NV_E4M3);
      const float2 wf0 = __half22float2(__half2(h0));
      const float2 wf1 = __half22float2(__half2(h1));
      const float2 af0 = __bfloat1622float2(ab1[2 * g]);
      const float2 af1 = __bfloat1622float2(ab1[2 * g + 1]);
      sum = fmaf(wf0.x, af0.x, fmaf(wf0.y, af0.y, fmaf(wf1.x, af1.x, fmaf(wf1.y, af1.y, sum))));
    }
  };
  acc16(w_cur, sa_sub + lane * 2u);
  acc16(w_nxt, sa_sub + (32u + lane) * 2u);

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
  __shared__ float s_part[4];
  if (lane == 0u) s_part[warp] = sum;
  __syncthreads();
  if (sub == 0u && lane == 0u) {
    const float lv = (s_part[warp] + s_part[warp + 1u]) * __ldg(router_w_sc + e);
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(logits_scratch + e), "f"(lv) : "memory");
  }

  __syncthreads();
  __threadfence();
  __shared__ int s_is_last;
  if (tid == 0u) {
    unsigned int prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev) : "l"(done_cnt) : "memory");
    const int last = (prev == gridDim.x - 1u) ? 1 : 0;
    if (last) {
      asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(done_cnt) : "memory");
    }
    s_is_last = last;
  }
  __syncthreads();
  if (!s_is_last) return;

  const std::uint32_t e0 = tid;
  const std::uint32_t e1 = tid + 128u;
  const float r0 = __ldcg(&logits_scratch[e0]);
  const float r1 = __ldcg(&logits_scratch[e1]);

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

// K=2..16: 64-CTA (16 expert tiles x 4 K-splits) Tensor-Core `m16n8k16` FP8 Router + Softmax + Top-8!
template <int NT>
__global__ void __launch_bounds__(128, 4) minicpmo_router_fp8_m16_fused_kernel(
    const __nv_bfloat16* __restrict__ normed, const std::uint8_t* __restrict__ router_w_fp8,
    const float* __restrict__ router_w_sc, float* __restrict__ logits_partial,
    std::uint32_t* __restrict__ done_cnt, std::uint32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights, std::uint32_t M) {
  atlas_pdl_enter();
  constexpr std::uint32_t H = 2048u;
  constexpr std::uint32_t E = 256u;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t g = lane >> 2;
  const std::uint32_t c = lane & 3u;

  const std::uint32_t et = blockIdx.x >> 2;  // 0..15 (16 experts/tile)
  const std::uint32_t sp = blockIdx.x & 3u;  // 0..3  (512 K/split)
  const std::uint32_t e0 = et * 16u + g;
  const std::uint32_t e1 = e0 + 8u;
  const std::uint32_t kb = sp * 512u + warp * 128u + 32u * c;

  const std::uint8_t* w0p = router_w_fp8 + static_cast<std::size_t>(e0) * H + kb;
  const std::uint8_t* w1p = router_w_fp8 + static_cast<std::size_t>(e1) * H + kb;
  const uint4 w0_0 = k1_ld_ca16(w0p);
  const uint4 w0_1 = k1_ld_ca16(w0p + 16u);
  const uint4 w1_0 = k1_ld_ca16(w1p);
  const uint4 w1_1 = k1_ld_ca16(w1p + 16u);

  const unsigned int w0[8] = {w0_0.x, w0_0.y, w0_0.z, w0_0.w, w0_1.x, w0_1.y, w0_1.z, w0_1.w};
  const unsigned int w1[8] = {w1_0.x, w1_0.y, w1_0.z, w1_0.w, w1_1.x, w1_1.y, w1_1.z, w1_1.w};

  uint4 x[NT][4];
#pragma unroll
  for (int tt = 0; tt < NT; ++tt) {
    const std::uint32_t row = 8u * tt + g;
    if (row < M) {
      const __nv_bfloat16* ap = normed + static_cast<std::size_t>(row) * H + kb;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        x[tt][i] = __ldg(reinterpret_cast<const uint4*>(ap + 8 * i));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) x[tt][i] = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  float acc[NT][4];
#pragma unroll
  for (int tt = 0; tt < NT; ++tt) acc[tt][0] = acc[tt][1] = acc[tt][2] = acc[tt][3] = 0.0f;

#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const unsigned int a0 = rtr_fp8_pair<false>(w0[j]);
    const unsigned int a2 = rtr_fp8_pair<true>(w0[j]);
    const unsigned int a1 = rtr_fp8_pair<false>(w1[j]);
    const unsigned int a3 = rtr_fp8_pair<true>(w1[j]);
#pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
      const unsigned int b0 = (j & 1) ? x[tt][j >> 1].z : x[tt][j >> 1].x;
      const unsigned int b1 = (j & 1) ? x[tt][j >> 1].w : x[tt][j >> 1].y;
      rtr_mma(acc[tt], a0, a1, a2, a3, b0, b1);
    }
  }

  __shared__ float s_red[4][4 * NT][32];
#pragma unroll
  for (int tt = 0; tt < NT; ++tt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) s_red[warp][4 * tt + i][lane] = acc[tt][i];
  }
  __syncthreads();
  if (warp == 0u) {
#pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const std::uint32_t e = (i < 2) ? e0 : e1;
        const std::uint32_t m = 8u * tt + 2u * c + (i & 1u);
        if (m < M) {
          const float v = ((s_red[0][4 * tt + i][lane] + s_red[1][4 * tt + i][lane]) +
                           (s_red[2][4 * tt + i][lane] + s_red[3][4 * tt + i][lane])) * 256.0f;
          asm volatile("st.global.cg.f32 [%0], %1;"
                       :: "l"(logits_partial + (static_cast<std::size_t>(sp * M + m) * E) + e), "f"(v)
                       : "memory");
        }
      }
    }
  }

  __syncthreads();
  __threadfence();
  __shared__ int s_is_last;
  if (tid == 0u) {
    unsigned int prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev) : "l"(done_cnt) : "memory");
    const int last = (prev == gridDim.x - 1u) ? 1 : 0;
    if (last) {
      asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(done_cnt) : "memory");
    }
    s_is_last = last;
  }
  __syncthreads();
  if (!s_is_last) return;

  // Last CTA: 4 warps handle rows `m = warp, warp+4, ...` in parallel (zero __syncthreads!).
  float wsc[8];
  const float4 sc0 = *reinterpret_cast<const float4*>(router_w_sc + lane * 8u);
  const float4 sc1 = *reinterpret_cast<const float4*>(router_w_sc + lane * 8u + 4u);
  wsc[0] = sc0.x; wsc[1] = sc0.y; wsc[2] = sc0.z; wsc[3] = sc0.w;
  wsc[4] = sc1.x; wsc[5] = sc1.y; wsc[6] = sc1.z; wsc[7] = sc1.w;

  __shared__ float s_pick_v[4][8];
  for (std::uint32_t m = warp; m < M; m += 4u) {
    const float* p0 = logits_partial + static_cast<std::size_t>(0u * M + m) * E + lane * 8u;
    const float* p1 = logits_partial + static_cast<std::size_t>(1u * M + m) * E + lane * 8u;
    const float* p2 = logits_partial + static_cast<std::size_t>(2u * M + m) * E + lane * 8u;
    const float* p3 = logits_partial + static_cast<std::size_t>(3u * M + m) * E + lane * 8u;
    const float4 v00 = __ldcg(reinterpret_cast<const float4*>(p0));
    const float4 v01 = __ldcg(reinterpret_cast<const float4*>(p0 + 4u));
    const float4 v10 = __ldcg(reinterpret_cast<const float4*>(p1));
    const float4 v11 = __ldcg(reinterpret_cast<const float4*>(p1 + 4u));
    const float4 v20 = __ldcg(reinterpret_cast<const float4*>(p2));
    const float4 v21 = __ldcg(reinterpret_cast<const float4*>(p2 + 4u));
    const float4 v30 = __ldcg(reinterpret_cast<const float4*>(p3));
    const float4 v31 = __ldcg(reinterpret_cast<const float4*>(p3 + 4u));
    float vals[8] = {
        ((v00.x + v10.x) + (v20.x + v30.x)) * wsc[0],
        ((v00.y + v10.y) + (v20.y + v30.y)) * wsc[1],
        ((v00.z + v10.z) + (v20.z + v30.z)) * wsc[2],
        ((v00.w + v10.w) + (v20.w + v30.w)) * wsc[3],
        ((v01.x + v11.x) + (v21.x + v31.x)) * wsc[4],
        ((v01.y + v11.y) + (v21.y + v31.y)) * wsc[5],
        ((v01.z + v11.z) + (v21.z + v31.z)) * wsc[6],
        ((v01.w + v11.w) + (v21.w + v31.w)) * wsc[7],
    };
    float mx = fmaxf(fmaxf(fmaxf(vals[0], vals[1]), fmaxf(vals[2], vals[3])),
                     fmaxf(fmaxf(vals[4], vals[5]), fmaxf(vals[6], vals[7])));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    float sm = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      vals[j] = __expf(vals[j] - mx);
      sm += vals[j];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor_sync(0xFFFFFFFFu, sm, off);
    const float inv_sm = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) vals[j] *= inv_sm;

    const std::size_t out_off = static_cast<std::size_t>(m) * 8u;
    float top_sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float bv = vals[0];
      std::uint32_t bi = lane * 8u;
#pragma unroll
      for (int j = 1; j < 8; ++j) {
        if (vals[j] > bv) {
          bv = vals[j];
          bi = lane * 8u + static_cast<std::uint32_t>(j);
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
      const std::uint32_t win_id = __shfl_sync(0xFFFFFFFFu, bi, 0);
      const float win_v = __shfl_sync(0xFFFFFFFFu, bv, 0);
      if (lane == 0u) {
        topk_ids[out_off + k] = win_id;
        s_pick_v[warp][k] = win_v;
        top_sum += win_v;
      }
      if ((win_id >> 3) == lane) {
        const std::uint32_t sub_j = win_id & 7u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (static_cast<std::uint32_t>(j) == sub_j) vals[j] = -FLT_MAX;
        }
      }
    }
    if (lane == 0u) {
      const float inv = (top_sum > 0.0f) ? (1.0f / top_sum) : 0.125f;
#pragma unroll
      for (int k = 0; k < 8; ++k) topk_weights[out_off + k] = s_pick_v[warp][k] * inv;
    }
  }
}

// Wave D3: Single-Launch 100% Exact BF16 Tensor-Core `m16n8k16` Split-K=4 MoE Router + Softmax + Top-8!
// ZERO router quantization (100% exact BF16 weights -> preserves exact target routing & DSpark acceptance!),
// 100%-coalesced 256B `s_w[16][512]` SMEM load (eliminates 4x cache-line waste -> ~0.18 ms across 40L!).
// Wave D8-B: Single-Launch Fused Grid(128) Split-K=8 BF16 Router GEMM + Last-CTA Parallel
// Softmax + Top-8 + TC3 Plan! Kills 40 separate `topk_plan256` launches per verify step!
template <int NT>
__global__ void __launch_bounds__(128, 6) minicpmo_router_bf16_sk8_gemm_kernel(
    const __nv_bfloat16* __restrict__ normed, const __nv_bfloat16* __restrict__ router_w,
    float* __restrict__ logits_partial, std::uint32_t* __restrict__ done_cnt,
    std::uint32_t* __restrict__ topk_ids, float* __restrict__ topk_weights,
    std::uint32_t* __restrict__ tc3_ws, std::uint32_t M, std::uint32_t has_shared) {
  atlas_pdl_enter();
  constexpr std::uint32_t H = 2048u;
  constexpr std::uint32_t E = 256u;
  constexpr std::uint32_t TOPK = 8u;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t g = lane >> 2;
  const std::uint32_t c = lane & 3u;

  const std::uint32_t et = blockIdx.x >> 3;  // 0..15 (16 experts/tile)
  const std::uint32_t sp = blockIdx.x & 7u;  // 0..7  (256 K/split)
  const std::uint32_t e_base = et * 16u;
  const std::uint32_t e0 = e_base + g;
  const std::uint32_t e1 = e0 + 8u;
  const std::uint32_t k_split = sp * 256u;

  __shared__ __align__(16) union {
    struct {
      __nv_bfloat16 w[16][264];
      float red[4][4 * NT][32];
    } g;
    struct {
      std::uint32_t cnt[256];
      std::uint32_t off[256];
      std::uint32_t slot_exp[128];
      std::uint32_t slot_at[128];
      std::uint32_t pwsum[4];
      std::uint32_t bucket[20];
      std::uint32_t base[20];
      std::uint32_t total_u;
    } p;
  } sm;

  // 100% coalesced load of 16 experts x 256 BF16 = 8 KB (512 uint4s = 4 per thread!)
  {
    const std::uint32_t w_row = tid >> 3;  // 0..15
    const std::uint32_t w_c8 = tid & 7u;   // 0..7
    const auto* wsrc = reinterpret_cast<const uint4*>(
        router_w + static_cast<std::size_t>(e_base + w_row) * H + k_split);
    auto* wdst = reinterpret_cast<uint4*>(&sm.g.w[w_row][0]);
#pragma unroll
    for (std::uint32_t it = 0u; it < 4u; ++it) {
      wdst[it * 8u + w_c8] = k1_ld_ca16(wsrc + it * 8u + w_c8);
    }
  }
  __syncthreads();

  const std::uint32_t k_warp = warp * 64u;
  const __nv_bfloat16* ap[NT];
  bool a_ok[NT];
#pragma unroll
  for (int tt = 0; tt < NT; ++tt) {
    const std::uint32_t row = 8u * tt + g;
    a_ok[tt] = (row < M);
    ap[tt] = normed + static_cast<std::size_t>(a_ok[tt] ? row : 0u) * H + k_split + k_warp;
  }

  float acc[NT][4];
#pragma unroll
  for (int tt = 0; tt < NT; ++tt) acc[tt][0] = acc[tt][1] = acc[tt][2] = acc[tt][3] = 0.0f;

#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const std::uint32_t kl = k_warp + static_cast<std::uint32_t>(kk) * 16u;
    const std::uint32_t a0 = *reinterpret_cast<const unsigned int*>(&sm.g.w[g][kl + 2u * c]);
    const std::uint32_t a1 = *reinterpret_cast<const unsigned int*>(&sm.g.w[g + 8u][kl + 2u * c]);
    const std::uint32_t a2 = *reinterpret_cast<const unsigned int*>(&sm.g.w[g][kl + 8u + 2u * c]);
    const std::uint32_t a3 =
        *reinterpret_cast<const unsigned int*>(&sm.g.w[g + 8u][kl + 8u + 2u * c]);
    const std::uint32_t ak = static_cast<std::uint32_t>(kk) * 16u;
#pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
      const unsigned int b0 =
          a_ok[tt] ? __ldg(reinterpret_cast<const unsigned int*>(ap[tt] + ak + 2u * c)) : 0u;
      const unsigned int b1 =
          a_ok[tt] ? __ldg(reinterpret_cast<const unsigned int*>(ap[tt] + ak + 8u + 2u * c)) : 0u;
      rtr_mma(acc[tt], a0, a1, a2, a3, b0, b1);
    }
  }

#pragma unroll
  for (int tt = 0; tt < NT; ++tt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) sm.g.red[warp][4 * tt + i][lane] = acc[tt][i];
  }
  __syncthreads();
  if (warp == 0u) {
#pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const std::uint32_t e = (i < 2) ? e0 : e1;
        const std::uint32_t m = 8u * tt + 2u * c + (i & 1u);
        if (m < M) {
          const float v = (sm.g.red[0][4 * tt + i][lane] + sm.g.red[1][4 * tt + i][lane]) +
                          (sm.g.red[2][4 * tt + i][lane] + sm.g.red[3][4 * tt + i][lane]);
          float* dst = logits_partial + (static_cast<std::size_t>(sp * M + m) * E) + e;
          asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(dst), "f"(v) : "memory");
        }
      }
    }
  }

  __syncthreads();
  __threadfence();
  __shared__ int s_is_last;
  if (tid == 0u) {
    unsigned int prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev)
                 : "l"(done_cnt)
                 : "memory");
    const int last = (prev == gridDim.x - 1u) ? 1 : 0;
    if (last) {
      asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(done_cnt) : "memory");
    }
    s_is_last = last;
  }
  __syncthreads();
  if (!s_is_last) return;

  // Last CTA: 4 parallel warps (1 warp/row, ZERO CTA barriers in M-loop!) + fused TC3 plan!
  sm.p.cnt[tid] = 0u;
  sm.p.cnt[tid + 128u] = 0u;
  if (tid < 20u) sm.p.bucket[tid] = 0u;
  __syncthreads();

  auto ld_cg_f4 = [](const float* p) -> float4 {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
  };

  for (std::uint32_t m = warp; m < M; m += 4u) {
    float vals[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (std::uint32_t s_i = 0u; s_i < 8u; ++s_i) {
      const float* pp = logits_partial + static_cast<std::size_t>(s_i * M + m) * E + lane * 8u;
      const float4 v0 = ld_cg_f4(pp);
      const float4 v1 = ld_cg_f4(pp + 4u);
      vals[0] += v0.x; vals[1] += v0.y; vals[2] += v0.z; vals[3] += v0.w;
      vals[4] += v1.x; vals[5] += v1.y; vals[6] += v1.z; vals[7] += v1.w;
    }

    float mx = fmaxf(fmaxf(fmaxf(vals[0], vals[1]), fmaxf(vals[2], vals[3])),
                     fmaxf(fmaxf(vals[4], vals[5]), fmaxf(vals[6], vals[7])));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    float sm_v = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      vals[j] = __expf(vals[j] - mx);
      sm_v += vals[j];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sm_v += __shfl_xor_sync(0xFFFFFFFFu, sm_v, off);
    const float inv_sm = (sm_v > 0.0f) ? (1.0f / sm_v) : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) vals[j] *= inv_sm;

    const std::uint32_t slot0 = m * TOPK;
    float pick_v[8];
    float top_sum = 0.0f;
#pragma unroll
    for (std::uint32_t k = 0u; k < TOPK; ++k) {
      float bv = vals[0];
      std::uint32_t bi = lane * 8u;
#pragma unroll
      for (int j = 1; j < 8; ++j) {
        if (vals[j] > bv) {
          bv = vals[j];
          bi = lane * 8u + static_cast<std::uint32_t>(j);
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
      const std::uint32_t win_id = __shfl_sync(0xFFFFFFFFu, bi, 0);
      const float win_v = __shfl_sync(0xFFFFFFFFu, bv, 0);
      if (lane == 0u) {
        topk_ids[slot0 + k] = win_id;
        sm.p.slot_exp[slot0 + k] = win_id;
        sm.p.slot_at[slot0 + k] = atomicAdd(&sm.p.cnt[win_id], 1u);
        pick_v[k] = win_v;
        top_sum += win_v;
      }
      if ((win_id >> 3) == lane) {
        const std::uint32_t sub_j = win_id & 7u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (static_cast<std::uint32_t>(j) == sub_j) vals[j] = -FLT_MAX;
        }
      }
    }
    if (lane == 0u) {
      const float inv = (top_sum > 0.0f) ? (1.0f / top_sum) : 0.125f;
#pragma unroll
      for (std::uint32_t k = 0u; k < TOPK; ++k) topk_weights[slot0 + k] = pick_v[k] * inv;
    }
  }

  if (tc3_ws == nullptr) return;
  __syncthreads();

  // 4-warp exclusive prefix sum over 256 experts (2 consecutive experts per thread!)
  const std::uint32_t pe0 = tid * 2u;
  const std::uint32_t pe1 = pe0 + 1u;
  const std::uint32_t c0 = sm.p.cnt[pe0];
  const std::uint32_t c1 = sm.p.cnt[pe1];
  const std::uint32_t psum = c0 + c1;
  std::uint32_t incl = psum;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const std::uint32_t n = __shfl_up_sync(0xFFFFFFFFu, incl, off);
    if (lane >= static_cast<std::uint32_t>(off)) incl += n;
  }
  if (lane == 31u) sm.p.pwsum[warp] = incl;
  __syncthreads();
  if (tid < 4u) {
    std::uint32_t wv = sm.p.pwsum[tid];
    const std::uint32_t w1 = __shfl_up_sync(0xFu, wv, 1);
    if (tid >= 1u) wv += w1;
    const std::uint32_t w2 = __shfl_up_sync(0xFu, wv, 2);
    if (tid >= 2u) wv += w2;
    sm.p.pwsum[tid] = wv;
  }
  __syncthreads();
  const std::uint32_t wbase = (warp > 0u) ? sm.p.pwsum[warp - 1u] : 0u;
  const std::uint32_t off0 = wbase + incl - psum;
  const std::uint32_t off1 = off0 + c0;
  sm.p.off[pe0] = off0;
  sm.p.off[pe1] = off1;

  if (c0 > 0u) atomicAdd(&sm.p.bucket[c0], 1u);
  if (c1 > 0u) atomicAdd(&sm.p.bucket[c1], 1u);
  if (tid == 0u && has_shared != 0u) atomicAdd(&sm.p.bucket[M], 1u);
  __syncthreads();

  const std::uint32_t slots = M * TOPK;
  if (tid < slots) {
    tc3_ws[C8_WS_ROWS + sm.p.off[sm.p.slot_exp[tid]] + sm.p.slot_at[tid]] = tid;
  }
  if (tid == 0u) {
    std::uint32_t b = 0u;
    for (std::uint32_t n = M; n >= 1u; --n) {
      sm.p.base[n] = b;
      b += sm.p.bucket[n];
      sm.p.bucket[n] = 0u;
    }
    tc3_ws[0] = b;
    tc3_ws[1] = 0u;
    tc3_ws[2] = b;
    sm.p.total_u = b;
  }
  __syncthreads();

  if (c0 > 0u) {
    const std::uint32_t pos = sm.p.base[c0] + atomicAdd(&sm.p.bucket[c0], 1u);
    std::uint32_t* u = tc3_ws + C8_WS_UNITS + 3u * pos;
    u[0] = pe0;
    u[1] = off0;
    u[2] = c0;
  }
  if (c1 > 0u) {
    const std::uint32_t pos = sm.p.base[c1] + atomicAdd(&sm.p.bucket[c1], 1u);
    std::uint32_t* u = tc3_ws + C8_WS_UNITS + 3u * pos;
    u[0] = pe1;
    u[1] = off1;
    u[2] = c1;
  }
  if (tid == 0u && has_shared != 0u) {
    const std::uint32_t pos = sm.p.base[M] + atomicAdd(&sm.p.bucket[M], 1u);
    std::uint32_t* u = tc3_ws + C8_WS_UNITS + 3u * pos;
    u[0] = C8_SHARED;
    u[1] = 0u;
    u[2] = M;
  }
  const std::uint32_t tot_u = sm.p.total_u;
  if (tid < tot_u) tc3_ws[TC3_WS_DONE + tid] = 0u;
  if (tid + 128u < tot_u) tc3_ws[TC3_WS_DONE + tid + 128u] = 0u;
}

// Wave D11-3: Wave-Balanced Single-Launch Split-K=1 Grid(48), Block(192) (EXACT 1 CTA/SM across
// GB10's 48 SMs, 5-6 warps = 1 warp/expert, ZERO 2nd-wave tail!) + Last-CTA Softmax+Top8+TC3 Plan!
__global__ void __launch_bounds__(192, 4) minicpmo_router_bf16_sk1_gemv_kernel(
    const __nv_bfloat16* __restrict__ normed, const __nv_bfloat16* __restrict__ router_w,
    float* __restrict__ logits_buf, std::uint32_t* __restrict__ done_cnt,
    std::uint32_t* __restrict__ topk_ids, float* __restrict__ topk_weights,
    std::uint32_t* __restrict__ tc3_ws, std::uint32_t M, std::uint32_t has_shared) {
  atlas_pdl_enter();
  constexpr std::uint32_t H = 2048u;
  constexpr std::uint32_t E = 256u;
  constexpr std::uint32_t TOPK = 8u;
  constexpr std::uint32_t N_U4 = H >> 3;  // 256 uint4s -> 8 per lane
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;

  // Partition 256 experts evenly across 48 CTAs: CTAs 0..15 own 6 experts, CTAs 16..47 own 5!
  const std::uint32_t e_start = blockIdx.x * 5u + min(blockIdx.x, 16u);
  const std::uint32_t e_cnt = 5u + ((blockIdx.x < 16u) ? 1u : 0u);

  if (warp < e_cnt) {
    const std::uint32_t e = e_start + warp;
    const auto* w4 = reinterpret_cast<const uint4*>(router_w + static_cast<std::size_t>(e) * H);
    const auto* a4 = reinterpret_cast<const uint4*>(normed);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 cur_w = k1_ld_ca16(w4 + lane);
#pragma unroll
    for (std::uint32_t it = 0u; it < 8u; ++it) {
      const std::uint32_t kv = it * 32u + lane;
      uint4 nxt_w{};
      if (it + 1u < 8u) nxt_w = k1_ld_ca16(w4 + kv + 32u);
      const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&cur_w);
      float2 wf[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wb[j]);
#pragma unroll
      for (std::uint32_t m = 0u; m < 8u; ++m) {
        if (m < M) {
          const uint4 av = __ldg(&a4[static_cast<std::size_t>(m) * N_U4 + kv]);
          const auto* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
          float s = acc[m];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 af = __bfloat1622float2(ab[j]);
            s = fmaf(wf[j].x, af.x, fmaf(wf[j].y, af.y, s));
          }
          acc[m] = s;
        }
      }
      cur_w = nxt_w;
    }

#pragma unroll
    for (std::uint32_t m = 0u; m < 8u; ++m) {
      if (m < M) {
        float s = acc[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
        if (lane == 0u) {
          float* dst = logits_buf + static_cast<std::size_t>(m) * E + e;
          asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(dst), "f"(s) : "memory");
        }
      }
    }
  }

  __syncthreads();
  __threadfence();
  __shared__ int s_is_last;
  if (tid == 0u) {
    unsigned int prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev)
                 : "l"(done_cnt)
                 : "memory");
    const int last = (prev == gridDim.x - 1u) ? 1 : 0;
    if (last) {
      asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(done_cnt) : "memory");
    }
    s_is_last = last;
  }
  __syncthreads();
  if (!s_is_last) return;

  __shared__ struct {
    std::uint32_t cnt[256];
    std::uint32_t off[256];
    std::uint32_t slot_exp[128];
    std::uint32_t slot_at[128];
    std::uint32_t pwsum[4];
    std::uint32_t bucket[20];
    std::uint32_t base[20];
    std::uint32_t total_u;
  } p;

  if (tid < 128u) {
    p.cnt[tid] = 0u;
    p.cnt[tid + 128u] = 0u;
  }
  if (tid < 20u) p.bucket[tid] = 0u;
  __syncthreads();

  auto ld_cg_f4 = [](const float* ptr) -> float4 {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
  };

  for (std::uint32_t m = warp; m < M; m += 6u) {
    const float* pp = logits_buf + static_cast<std::size_t>(m) * E + lane * 8u;
    const float4 v0 = ld_cg_f4(pp);
    const float4 v1 = ld_cg_f4(pp + 4u);
    float vals[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

    float mx = fmaxf(fmaxf(fmaxf(vals[0], vals[1]), fmaxf(vals[2], vals[3])),
                     fmaxf(fmaxf(vals[4], vals[5]), fmaxf(vals[6], vals[7])));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    float sm_v = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      vals[j] = __expf(vals[j] - mx);
      sm_v += vals[j];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sm_v += __shfl_xor_sync(0xFFFFFFFFu, sm_v, off);
    const float inv_sm = (sm_v > 0.0f) ? (1.0f / sm_v) : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) vals[j] *= inv_sm;

    const std::uint32_t slot0 = m * TOPK;
    float pick_v[8];
    float top_sum = 0.0f;
#pragma unroll
    for (std::uint32_t k = 0u; k < TOPK; ++k) {
      float bv = vals[0];
      std::uint32_t bi = lane * 8u;
#pragma unroll
      for (int j = 1; j < 8; ++j) {
        if (vals[j] > bv) {
          bv = vals[j];
          bi = lane * 8u + static_cast<std::uint32_t>(j);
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
      const std::uint32_t win_id = __shfl_sync(0xFFFFFFFFu, bi, 0);
      const float win_v = __shfl_sync(0xFFFFFFFFu, bv, 0);
      if (lane == 0u) {
        topk_ids[slot0 + k] = win_id;
        p.slot_exp[slot0 + k] = win_id;
        p.slot_at[slot0 + k] = atomicAdd(&p.cnt[win_id], 1u);
        pick_v[k] = win_v;
        top_sum += win_v;
      }
      if ((win_id >> 3) == lane) {
        const std::uint32_t sub_j = win_id & 7u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (static_cast<std::uint32_t>(j) == sub_j) vals[j] = -FLT_MAX;
        }
      }
    }
    if (lane == 0u) {
      const float inv = (top_sum > 0.0f) ? (1.0f / top_sum) : 0.125f;
#pragma unroll
      for (std::uint32_t k = 0u; k < TOPK; ++k) topk_weights[slot0 + k] = pick_v[k] * inv;
    }
  }

  if (tc3_ws == nullptr) return;
  __syncthreads();

  const std::uint32_t pe0 = tid * 2u;
  const std::uint32_t pe1 = pe0 + 1u;
  std::uint32_t c0 = 0u, c1 = 0u, psum = 0u, incl = 0u;
  if (tid < 128u) {
    c0 = p.cnt[pe0];
    c1 = p.cnt[pe1];
    psum = c0 + c1;
    incl = psum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const std::uint32_t n = __shfl_up_sync(0xFFFFFFFFu, incl, off);
      if (lane >= static_cast<std::uint32_t>(off)) incl += n;
    }
    if (lane == 31u) p.pwsum[warp] = incl;
  }
  __syncthreads();
  if (tid < 4u) {
    std::uint32_t wv = p.pwsum[tid];
    const std::uint32_t w1 = __shfl_up_sync(0xFu, wv, 1);
    if (tid >= 1u) wv += w1;
    const std::uint32_t w2 = __shfl_up_sync(0xFu, wv, 2);
    if (tid >= 2u) wv += w2;
    p.pwsum[tid] = wv;
  }
  __syncthreads();
  std::uint32_t off0 = 0u, off1 = 0u;
  if (tid < 128u) {
    const std::uint32_t wbase = (warp > 0u) ? p.pwsum[warp - 1u] : 0u;
    off0 = wbase + incl - psum;
    off1 = off0 + c0;
    p.off[pe0] = off0;
    p.off[pe1] = off1;
    if (c0 > 0u) atomicAdd(&p.bucket[c0], 1u);
    if (c1 > 0u) atomicAdd(&p.bucket[c1], 1u);
  }
  if (tid == 0u && has_shared != 0u) atomicAdd(&p.bucket[M], 1u);
  __syncthreads();

  const std::uint32_t slots = M * TOPK;
  if (tid < slots) {
    tc3_ws[C8_WS_ROWS + p.off[p.slot_exp[tid]] + p.slot_at[tid]] = tid;
  }
  if (tid == 0u) {
    std::uint32_t b = 0u;
    for (std::uint32_t n = M; n >= 1u; --n) {
      p.base[n] = b;
      b += p.bucket[n];
      p.bucket[n] = 0u;
    }
    tc3_ws[0] = b;
    tc3_ws[1] = 0u;
    tc3_ws[2] = b;
    p.total_u = b;
  }
  __syncthreads();

  if (tid < 128u) {
    if (c0 > 0u) {
      const std::uint32_t pos = p.base[c0] + atomicAdd(&p.bucket[c0], 1u);
      std::uint32_t* u = tc3_ws + C8_WS_UNITS + 3u * pos;
      u[0] = pe0;
      u[1] = off0;
      u[2] = c0;
    }
    if (c1 > 0u) {
      const std::uint32_t pos = p.base[c1] + atomicAdd(&p.bucket[c1], 1u);
      std::uint32_t* u = tc3_ws + C8_WS_UNITS + 3u * pos;
      u[0] = pe1;
      u[1] = off1;
      u[2] = c1;
    }
  }
  if (tid == 0u && has_shared != 0u) {
    const std::uint32_t pos = p.base[M] + atomicAdd(&p.bucket[M], 1u);
    std::uint32_t* u = tc3_ws + C8_WS_UNITS + 3u * pos;
    u[0] = C8_SHARED;
    u[1] = 0u;
    u[2] = M;
  }
  const std::uint32_t tot_u = p.total_u;
  if (tid < tot_u) tc3_ws[TC3_WS_DONE + tid] = 0u;
  if (tid + 192u < tot_u) tc3_ws[TC3_WS_DONE + tid + 192u] = 0u;
}

}  // namespace

void launch_moe_router_bf16_fused(const void* normed_bf16, const void* router_w_bf16,
                                  float* logits_scratch, std::uint32_t* done_cnt,
                                  std::uint32_t* topk_ids, float* topk_weights,
                                  std::uint32_t num_rows, void* stream,
                                  std::uint32_t* tc3_ws_opt, bool tc3_has_shared) {
  if (num_rows == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  static const bool use_sk1 = []() {
    const char* e = std::getenv("GLITTER_MINICPMO_ROUTER_SK1");
    return !(e && std::strcmp(e, "0") == 0);
  }();
  if (use_sk1 && num_rows <= 8u) {
    launch_pdl(minicpmo_router_bf16_sk1_gemv_kernel, dim3(48u, 1u, 1u), dim3(192u, 1u, 1u), 0u, s,
               static_cast<const __nv_bfloat16*>(normed_bf16),
               static_cast<const __nv_bfloat16*>(router_w_bf16), logits_scratch, done_cnt, topk_ids,
               topk_weights, tc3_ws_opt, num_rows, tc3_has_shared ? 1u : 0u);
    return;
  }
  if (num_rows == 1u) {
    launch_pdl(minicpmo_router_k1_gemv_softmax_topk_kernel, dim3(128u, 1u, 1u), dim3(128u, 1u, 1u),
               0u, s, static_cast<const __nv_bfloat16*>(normed_bf16),
               static_cast<const __nv_bfloat16*>(router_w_bf16), logits_scratch, done_cnt, topk_ids,
               topk_weights);
    return;
  }
  if (num_rows <= 8u) {
    launch_pdl(minicpmo_router_bf16_sk8_gemm_kernel<1>, dim3(128u, 1u, 1u), dim3(128u, 1u, 1u), 0u,
               s, static_cast<const __nv_bfloat16*>(normed_bf16),
               static_cast<const __nv_bfloat16*>(router_w_bf16), logits_scratch, done_cnt, topk_ids,
               topk_weights, tc3_ws_opt, num_rows, tc3_has_shared ? 1u : 0u);
  } else {
    launch_pdl(minicpmo_router_bf16_sk8_gemm_kernel<2>, dim3(128u, 1u, 1u), dim3(128u, 1u, 1u), 0u,
               s, static_cast<const __nv_bfloat16*>(normed_bf16),
               static_cast<const __nv_bfloat16*>(router_w_bf16), logits_scratch, done_cnt, topk_ids,
               topk_weights, tc3_ws_opt, num_rows, tc3_has_shared ? 1u : 0u);
  }
}

void launch_moe_router_fp8_fused(const void* normed_bf16, const std::uint8_t* router_w_fp8,
                                 const float* router_w_sc, float* logits_scratch,
                                 std::uint32_t* done_cnt, std::uint32_t* topk_ids,
                                 float* topk_weights, std::uint32_t num_rows, void* stream) {
  if (num_rows == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  if (num_rows == 1u) {
    launch_pdl(minicpmo_router_fp8_k1_fused_kernel, dim3(128u, 1u, 1u), dim3(128u, 1u, 1u), 0u, s,
               static_cast<const __nv_bfloat16*>(normed_bf16), router_w_fp8, router_w_sc,
               logits_scratch, done_cnt, topk_ids, topk_weights);
    return;
  }
  if (num_rows <= 8u) {
    launch_pdl(minicpmo_router_fp8_m16_fused_kernel<1>, dim3(64u, 1u, 1u), dim3(128u, 1u, 1u), 0u,
               s, static_cast<const __nv_bfloat16*>(normed_bf16), router_w_fp8, router_w_sc,
               logits_scratch, done_cnt, topk_ids, topk_weights, num_rows);
  } else {
    launch_pdl(minicpmo_router_fp8_m16_fused_kernel<2>, dim3(64u, 1u, 1u), dim3(128u, 1u, 1u), 0u,
               s, static_cast<const __nv_bfloat16*>(normed_bf16), router_w_fp8, router_w_sc,
               logits_scratch, done_cnt, topk_ids, topk_weights, num_rows);
  }
}

void launch_moe_decode_tc3_fused(
    const void* normed_bf16, const std::uint32_t* topk_ids, const float* topk_weights,
    const MoeRoutedLayerPtrs& routed, const Nvfp4LinearView& sh_gate, const Nvfp4LinearView& sh_up,
    const Nvfp4LinearView& sh_down, const void* shared_gate_w_bf16, std::uint32_t* tc3_ws,
    void* tc3_act_bf16, void* tc3_slots_bf16, void* shared_out_bf16, void* hidden_inout_bf16,
    void* dspark_tap_out_opt, const void* next_norm_w_opt, void* next_normed_out_opt,
    std::uint32_t num_rows, std::uint32_t top_k, std::uint32_t hidden, float rms_eps,
    void* stream, std::uint32_t dspark_tap_row_stride, bool plan_already_built) {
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

  static const std::uint32_t kTc3CtasM8 = []() -> std::uint32_t {
    const char* e = std::getenv("GLITTER_MINICPMO_TC3_CTAS");
    if (e && *e) return std::clamp<std::uint32_t>(static_cast<std::uint32_t>(std::atoi(e)), 48u, 256u);
    return 144u;  // 3 CTAs/SM across GB10's 48 SMs (4.1 KB SMEM SMALL_M!)
  }();
  constexpr std::uint32_t kTc3PersistentCtas = 96u;  // 2 CTAs/SM across GB10's 48 SMs

  // Persistent TC3 fuses ALL 8 routed experts + shared expert gate/up/SiLU/down in ONE launch!
  const unsigned int has_shared = (num_rows <= 64u && sh_gate.q != nullptr) ? 1u : 0u;
  if (!plan_already_built) {
    launch_pdl(minicpmo_moe_c8_tc3_plan128, dim3(1u, 1u, 1u), dim3(1024u, 1u, 1u), 0u, s, topk_ids,
               reinterpret_cast<const unsigned long long*>(routed.gate_q_ptrs), tc3_ws, top_k,
               num_rows, has_shared);
  }

  if (num_rows <= 8u && top_k <= 8u) {
    launch_pdl(minicpmo_moe_c8_tc3_nc_m8, dim3(kTc3CtasM8, 1u, 1u), dim3(256u, 1u, 1u), 0u, s,
               static_cast<const __nv_bfloat16*>(normed_bf16),
               reinterpret_cast<const unsigned long long*>(routed.gate_q_ptrs),
               reinterpret_cast<const unsigned long long*>(routed.gate_sc_ptrs), routed.gate_s2,
               reinterpret_cast<const unsigned long long*>(routed.up_q_ptrs),
               reinterpret_cast<const unsigned long long*>(routed.up_sc_ptrs), routed.up_s2,
               reinterpret_cast<const unsigned long long*>(routed.down_q_ptrs),
               reinterpret_cast<const unsigned long long*>(routed.down_sc_ptrs), routed.down_s2,
               has_shared ? sh_gate.q : nullptr, has_shared ? sh_gate.s : nullptr, sh_gate.s2,
               has_shared ? sh_up.q : nullptr, has_shared ? sh_up.s : nullptr, sh_up.s2,
               has_shared ? sh_down.q : nullptr, has_shared ? sh_down.s : nullptr, sh_down.s2,
               tc3_ws, static_cast<__nv_bfloat16*>(tc3_act_bf16),
               static_cast<__nv_bfloat16*>(tc3_slots_bf16),
               has_shared ? static_cast<__nv_bfloat16*>(shared_out_bf16) : nullptr, top_k,
               num_rows);
  } else {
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
               has_shared ? sh_down.q : nullptr, has_shared ? sh_down.s : nullptr, sh_down.s2,
               tc3_ws, static_cast<__nv_bfloat16*>(tc3_act_bf16),
               static_cast<__nv_bfloat16*>(tc3_slots_bf16),
               has_shared ? static_cast<__nv_bfloat16*>(shared_out_bf16) : nullptr, top_k,
               num_rows);
  }

  const std::uint32_t eff_tap_stride = (dspark_tap_row_stride > 0u) ? dspark_tap_row_stride : hidden;
  launch_pdl(minicpmo_moe_tc3_blend_resid_tap_norm_kernel, dim3(num_rows, 1u, 1u),
             dim3(hidden / 8u, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(tc3_slots_bf16),
             topk_weights, static_cast<const __nv_bfloat16*>(shared_out_bf16),
             static_cast<const __nv_bfloat16*>(normed_bf16),
             static_cast<const __nv_bfloat16*>(shared_gate_w_bf16),
             static_cast<__nv_bfloat16*>(hidden_inout_bf16),
             static_cast<__nv_bfloat16*>(dspark_tap_out_opt),
             static_cast<const __nv_bfloat16*>(next_norm_w_opt),
             static_cast<__nv_bfloat16*>(next_normed_out_opt), hidden, top_k, rms_eps,
             eff_tap_stride);
}

}  // namespace glitter::minicpmo
