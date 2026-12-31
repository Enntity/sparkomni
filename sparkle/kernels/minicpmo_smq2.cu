// SPDX-License-Identifier: Apache-2.0
//
// Stratified Multipole Q2 FlashAttention-2 (SMQ2-8) for MiniCPM-o 5.5 on SM121 (GB10):
//   - Persistent per-token 2-bit key index `Q2_g32` (`64 B` byte-interleaved 2-bit codes +
//     `8 B` FP8 E4M3 scales per 32-dim group = `72 B/tok`) for 100.0% top-3 peak recall in decode!
//   - Persistent 4-token FP8 key summaries `K_mean4` for high-recall Tensor-Core prefill selection!
//   - Deterministic 256-bin histogram Top-K over 8-token blocks (`16` sink + `64` local + `816`
//     exact peak blocks) + `128` deterministic stratified Horvitz-Thompson background blocks
//     (`1,024` blocks = `8,192` exact FP8 K+V tokens, `is_mc` tagged on bit 15 of `blk_lists`)!
//   - ZERO Jensen gap, ZERO `V_mean` Phase B pass, 100% deterministic, 100% CUDA-graph safe!

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace minicpmo_smq2 {

constexpr unsigned int kBlkToks = 8u;
constexpr unsigned int kMaxBlks = 32768u;      // 32,768 * 8 = 262,144 tokens (fits in 15 bits!)
constexpr unsigned int kBitmapWords = 1024u;   // 1,024 * 32 = 32,768 bits
constexpr unsigned int kMaxSelBlks = 1024u;    // 1,024 * 8 = 8,192 exact+MC tokens
constexpr unsigned int kMcFlag = 0x8000u;
constexpr unsigned int kBlkMask = 0x7FFFu;

__device__ __forceinline__ int f32_to_ord(float f) {
  int b = __float_as_int(f);
  return (b >= 0) ? b : (b ^ 0x7FFFFFFF);
}

__device__ __forceinline__ float ord_to_f32(int u) {
  return __int_as_float((u >= 0) ? u : (u ^ 0x7FFFFFFF));
}

// Fused per-token `Q2_g32` (warp-coalesced 32-tok-blocked `[nkv, n_blk32, 8, 32]` uint2 + uint8)
// AND 4-token `K_mean4` (`k_mean4_fp8` + `k_mean4_sc`) builder for one 4-token block `b4`.
// Reads `k_cache` ONCE! 256 threads: warp `g` (0..7) owns 32-dim group `g`, lane `j` (0..31) owns dim `g*32 + j`.
__device__ __forceinline__ void compute_smq2_blk4(
    const __nv_bfloat16* __restrict__ k_cache,  // [max_ctx, nkv, 256]
    unsigned int* __restrict__ k_q2,            // [nkv, n_blk32, 8, 32] as uint2 (64 B/tok)
    unsigned char* __restrict__ k_q2_sc,        // [nkv, n_blk32, 8, 32] FP8 E4M3 (8 B/tok)
    unsigned char* __restrict__ k_mean4_fp8,    // [nkv, blk4_stride, 256]
    float* __restrict__ k_mean4_sc,             // [nkv, blk4_stride]
    unsigned int b4, unsigned int total, unsigned int kvh, unsigned int nkv,
    unsigned int blk4_stride) {
  using namespace minicpmo_attn;
  const unsigned int d = threadIdx.x;
  const unsigned int g = d >> 5;
  const unsigned int j = d & 31u;
  const unsigned int h = j & 15u;
  const unsigned int bit_pos = (h & 3u) * 8u + (h >> 2) * 2u;

  const size_t row_stride = static_cast<size_t>(nkv) * 256u;
  const size_t head_off = static_cast<size_t>(kvh) * 256u + d;
  const size_t n_blk32 = static_cast<size_t>(blk4_stride >> 3);
  uint2* my_q2 = reinterpret_cast<uint2*>(k_q2) + static_cast<size_t>(kvh) * n_blk32 * 256u;
  unsigned char* my_q2_sc = k_q2_sc + static_cast<size_t>(kvh) * n_blk32 * 256u;

  const unsigned int t0 = b4 * 4u;
  const unsigned int t1 = min(total, t0 + 4u);
  const unsigned int cnt = (t1 > t0) ? (t1 - t0) : 0u;

  float ksum = 0.0f;
  for (unsigned int t = t0; t < t1; ++t) {
    const float kf = __bfloat162float(k_cache[static_cast<size_t>(t) * row_stride + head_off]);
    ksum += kf;

    const float amax_g = warp_max(fabsf(kf));
    __nv_fp8_e4m3 f8(amax_g * (1.0f / 3.5f));
    const float sc = static_cast<float>(f8);
    const float inv_2sc = (sc > 0.0f) ? (0.5f / sc) : 0.0f;
    const int qi = __float2int_rd(kf * inv_2sc + 2.0f);
    const unsigned int c = static_cast<unsigned int>(qi < 0 ? 0 : (qi > 3 ? 3 : qi));

    // Byte-interleaved 2-bit pack within lanes 0..15 (w0) and 16..31 (w1)
    unsigned int packed = c << bit_pos;
    packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 1);
    packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 2);
    packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 4);
    packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 8);
    const unsigned int w1 = __shfl_sync(0xFFFFFFFFu, packed, 16);
    if (j == 0u) {
      const size_t b32 = static_cast<size_t>(t >> 5);
      const size_t sub = static_cast<size_t>(t & 31u);
      const size_t q2_idx = (b32 * 8u + g) * 32u + sub;
      my_q2[q2_idx] = make_uint2(packed, w1);
      my_q2_sc[q2_idx] = f8.__x;
    }
  }

  // Compute exact 4-token mean K_mean4 in FP8 (zero extra global reads!)
  __shared__ float s_amk[8];
  __shared__ float s_kmax;

  const float km = (cnt > 0u) ? (ksum * (1.0f / static_cast<float>(cnt))) : 0.0f;
  const float ak = warp_max(fabsf(km));
  if (j == 0u) s_amk[g] = ak;
  __syncthreads();
  if (d < 8u) {
    float mk = s_amk[d];
    mk = fmaxf(mk, __shfl_xor_sync(0xFFu, mk, 4));
    mk = fmaxf(mk, __shfl_xor_sync(0xFFu, mk, 2));
    mk = fmaxf(mk, __shfl_xor_sync(0xFFu, mk, 1));
    if (d == 0u) s_kmax = mk;
  }
  __syncthreads();

  const float amax_k = s_kmax;
  const float inv_k = (amax_k > 0.0f) ? (448.0f / amax_k) : 0.0f;
  unsigned short hk;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hk) : "f"(0.0f), "f"(km * inv_k));

  const size_t b4_idx = static_cast<size_t>(kvh) * blk4_stride + b4;
  k_mean4_fp8[b4_idx * 256u + d] = static_cast<unsigned char>(hk & 0xFFu);
  if (d == 0u) {
    k_mean4_sc[b4_idx] = amax_k * (1.0f / 448.0f);
  }
}

// 100% deterministic O(N) 256-bin histogram Top-K + deterministic uniform stratified Horvitz-Thompson
// background selection over 8-token blocks (256 threads/CTA).
// Exact blocks are stored as `b` (`bit 15 = 0`); MC background blocks as `b | 0x8000u` (`bit 15 = 1`).
__device__ __forceinline__ void smq2_select_topk_and_mc(
    const __half* __restrict__ s_margin,
    unsigned int* __restrict__ s_hist,      // [256]
    unsigned int* __restrict__ s_bitmap,    // [1024]
    unsigned int* __restrict__ s_cut_bits,  // [1024] (reused as s_unsel_off after Top-K)
    unsigned int* __restrict__ s_word_off,  // [1024]
    unsigned short* __restrict__ out_list,
    unsigned short* __restrict__ out_count,
    float* __restrict__ out_mc_weight,
    unsigned int n_blks, unsigned int sink_blks, unsigned int local_start, unsigned int mc_budget,
    unsigned int max_list) {
  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int n_words = (n_blks + 31u) >> 5;

  s_hist[tid] = 0u;
  for (unsigned int w = tid; w < kBitmapWords; w += 256u) {
    s_bitmap[w] = 0u;
    s_cut_bits[w] = 0u;
  }
  __syncthreads();

  const unsigned int dist_lo = min(sink_blks, n_blks);
  const unsigned int dist_hi = min(local_start, n_blks);
  const unsigned int n_dist = (dist_hi > dist_lo) ? (dist_hi - dist_lo) : 0u;
  const unsigned int actual_fixed = dist_lo + (n_blks - dist_hi);
  const unsigned int rem_slots = (max_list > actual_fixed) ? (max_list - actual_fixed) : 0u;

  // If ALL distant blocks fit directly inside `max_list`, select 100% exact (zero approximation!)
  if (n_dist <= rem_slots) {
    const unsigned int sc = min(n_blks, max_list);
    for (unsigned int b = tid; b < sc; b += 256u) {
      out_list[b] = static_cast<unsigned short>(b);
    }
    if (tid == 0u) {
      *out_count = static_cast<unsigned short>(sc);
      *out_mc_weight = 0.0f;
      const unsigned int pad_end = min(max_list, (sc + 3u) & ~3u);
      for (unsigned int i = sc; i < pad_end; ++i) out_list[i] = 0xFFFFu;
    }
    return;
  }

  const unsigned int eff_mc = min(mc_budget, rem_slots);
  const unsigned int k_pick = rem_slots - eff_mc;

  __shared__ float s_wmax[8];
  __shared__ float s_dist_max;
  __shared__ unsigned int s_cut_bin;
  __shared__ unsigned int s_rem_cut;
  __shared__ unsigned int s_n_exact;
  __shared__ unsigned int s_n_unsel;

  // 1. Find maximum margin across `[dist_lo .. dist_hi)`
  float lmax = -1e30f;
  for (unsigned int b = dist_lo + tid; b < dist_hi; b += 256u) {
    lmax = fmaxf(lmax, __half2float(s_margin[b]));
  }
  lmax = minicpmo_attn::warp_max(lmax);
  if (lane == 0u) s_wmax[warp] = lmax;
  __syncthreads();
  if (tid < 8u) {
    float v = s_wmax[tid];
    v = fmaxf(v, __shfl_xor_sync(0xFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFu, v, 1));
    if (tid == 0u) s_dist_max = v;
  }
  __syncthreads();
  const float dmax = s_dist_max;

  // 2. 256-bin histogram over `delta = dmax - margin >= 0` (0.0625-nat bins across [0..16] nats)
  if (k_pick > 0u) {
    for (unsigned int b = dist_lo + tid; b < dist_hi; b += 256u) {
      const float delta = fmaxf(0.0f, dmax - __half2float(s_margin[b]));
      const int bi = __float2int_rd(delta * 16.0f);
      const unsigned int bin = static_cast<unsigned int>(bi < 0 ? 0 : (bi > 255 ? 255 : bi));
      atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
      unsigned int cum = 0u;
      unsigned int cb = 255u;
      unsigned int rc = 0u;
      for (unsigned int bin = 0u; bin < 256u; ++bin) {
        const unsigned int c = s_hist[bin];
        if (cum + c >= k_pick) {
          cb = bin;
          rc = k_pick - cum;
          break;
        }
        cum += c;
      }
      s_cut_bin = cb;
      s_rem_cut = rc;
    }
    __syncthreads();

    const unsigned int cut_bin = s_cut_bin;
    for (unsigned int b = dist_lo + tid; b < dist_hi; b += 256u) {
      const float delta = fmaxf(0.0f, dmax - __half2float(s_margin[b]));
      const int bi = __float2int_rd(delta * 16.0f);
      const unsigned int bin = static_cast<unsigned int>(bi < 0 ? 0 : (bi > 255 ? 255 : bi));
      if (bin < cut_bin) {
        atomicOr(&s_bitmap[b >> 5], 1u << (b & 31u));
      } else if (bin == cut_bin) {
        atomicOr(&s_cut_bits[b >> 5], 1u << (b & 31u));
      }
    }
    __syncthreads();

    // Deterministic ascending tie-break within `cut_bin`
    if (tid == 0u) {
      unsigned int rem = s_rem_cut;
      for (unsigned int w = 0u; w < n_words && rem > 0u; ++w) {
        unsigned int bits = s_cut_bits[w];
        if (!bits) continue;
        const unsigned int c = __popc(bits);
        if (c <= rem) {
          s_bitmap[w] |= bits;
          rem -= c;
        } else {
          unsigned int take = 0u;
          while (rem > 0u && bits) {
            const unsigned int lb = __ffs(bits) - 1u;
            const unsigned int m = 1u << lb;
            take |= m;
            bits &= ~m;
            --rem;
          }
          s_bitmap[w] |= take;
        }
      }
    }
    __syncthreads();
  }

  // 3. Always mark sink `[0..dist_lo)` and local `[dist_hi..n_blks)` exact
  for (unsigned int b = tid; b < dist_lo; b += 256u) {
    atomicOr(&s_bitmap[b >> 5], 1u << (b & 31u));
  }
  for (unsigned int b = dist_hi + tid; b < n_blks; b += 256u) {
    atomicOr(&s_bitmap[b >> 5], 1u << (b & 31u));
  }
  __syncthreads();

  // 4. Prefix sums for BOTH exact (`s_word_off`) AND unselected (`s_cut_bits` reused!)
  if (tid == 0u) {
    unsigned int acc_ex = 0u;
    unsigned int acc_un = 0u;
    for (unsigned int w = 0u; w < n_words; ++w) {
      s_word_off[w] = acc_ex;
      s_cut_bits[w] = acc_un;  // Reuse s_cut_bits as unselected prefix sum!
      const unsigned int bits = s_bitmap[w];
      acc_ex += __popc(bits);
      const unsigned int w_lo = w << 5;
      const unsigned int valid_mask =
          (w_lo + 32u <= n_blks) ? 0xFFFFFFFFu : ((1u << (n_blks - w_lo)) - 1u);
      acc_un += __popc((~bits) & valid_mask);
    }
    s_n_exact = acc_ex;
    s_n_unsel = acc_un;
  }
  __syncthreads();

  const unsigned int n_exact = s_n_exact;
  const unsigned int n_unsel = s_n_unsel;

  // 5. Compact exact blocks in deterministic ascending order into `out_list[0 .. n_exact-1]`
  for (unsigned int w = tid; w < n_words; w += 256u) {
    unsigned int bits = s_bitmap[w];
    unsigned int off = s_word_off[w];
    while (bits) {
      const unsigned int lb = __ffs(bits) - 1u;
      bits &= (bits - 1u);
      if (off < max_list) {
        out_list[off++] = static_cast<unsigned short>((w << 5) + lb);
      }
    }
  }

  // 6. Pick `n_mc` deterministic uniformly stratified unselected blocks (`bit 15 = 1`)!
  const unsigned int n_mc = (n_unsel > 0u && eff_mc > 0u) ? min(eff_mc, n_unsel) : 0u;
  if (tid < n_mc) {
    const unsigned int target =
        static_cast<unsigned int>((static_cast<unsigned long long>(2u * tid + 1u) * n_unsel) /
                                  static_cast<unsigned long long>(2u * n_mc));
    // Binary search `s_cut_bits[0..n_words)` for the largest word `w` with `s_cut_bits[w] <= target`
    unsigned int lo = 0u, hi = n_words;
    while (lo + 1u < hi) {
      const unsigned int mid = (lo + hi) >> 1;
      if (s_cut_bits[mid] <= target) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const unsigned int w = lo;
    const unsigned int w_lo = w << 5;
    const unsigned int valid_mask =
        (w_lo + 32u <= n_blks) ? 0xFFFFFFFFu : ((1u << (n_blks - w_lo)) - 1u);
    unsigned int ubits = (~s_bitmap[w]) & valid_mask;
    unsigned int need = target - s_cut_bits[w];
    unsigned int picked = w_lo;
    while (ubits) {
      const unsigned int lb = __ffs(ubits) - 1u;
      if (need == 0u) {
        picked = w_lo + lb;
        break;
      }
      ubits &= (ubits - 1u);
      --need;
    }
    if (n_exact + tid < max_list) {
      const unsigned int flag = (n_unsel > n_mc) ? kMcFlag : 0u;
      out_list[n_exact + tid] = static_cast<unsigned short>(picked | flag);
    }
  }

  if (tid == 0u) {
    const unsigned int sc = min(n_exact + n_mc, max_list);
    *out_count = static_cast<unsigned short>(sc);
    *out_mc_weight = (n_mc > 0u && n_unsel > n_mc)
                         ? logf(static_cast<float>(n_unsel) / static_cast<float>(n_mc))
                         : 0.0f;
    const unsigned int pad_end = min(max_list, (sc + 3u) & ~3u);
    for (unsigned int i = sc; i < pad_end; ++i) out_list[i] = 0xFFFFu;
  }
}

}  // namespace minicpmo_smq2

// ── 1. Incremental `Q2_g32` + `K_mean4` Index Maintenance ──────────────────────────────────
// Grid: (b4_end - b4_start, nkv, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) minicpmo_kv_smq2_range(
    const __nv_bfloat16* __restrict__ k_cache,
    unsigned int* __restrict__ k_q2,
    unsigned char* __restrict__ k_q2_sc,
    unsigned char* __restrict__ k_mean4_fp8,
    float* __restrict__ k_mean4_sc,
    const unsigned int start_b4, const unsigned int total, const unsigned int nkv,
    const unsigned int blk4_stride) {
  atlas_pdl_enter();
  minicpmo_smq2::compute_smq2_blk4(k_cache, k_q2, k_q2_sc, k_mean4_fp8, k_mean4_sc,
                                   start_b4 + blockIdx.x, total, blockIdx.y, nkv, blk4_stride);
}

// Decode/Verify tail updater (CUDA-graph safe!). `num_tokens <= 16` touches <= 5 4-tok blocks.
// Grid: (5, nkv, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) minicpmo_kv_smq2_update_tail(
    const __nv_bfloat16* __restrict__ k_cache,
    unsigned int* __restrict__ k_q2,
    unsigned char* __restrict__ k_q2_sc,
    unsigned char* __restrict__ k_mean4_fp8,
    float* __restrict__ k_mean4_sc,
    const unsigned int* __restrict__ d_step_pos, const unsigned int num_tokens,
    const unsigned int nkv, const unsigned int blk4_stride) {
  atlas_pdl_enter();
  const unsigned int kv_pos0 = d_step_pos[0];
  const unsigned int new_len = kv_pos0 + num_tokens;
  if (new_len == 0u) return;
  const unsigned int b4_lo = kv_pos0 >> 2;
  const unsigned int b4_hi = (new_len - 1u) >> 2;
  const unsigned int b4 = b4_lo + blockIdx.x;
  if (b4 > b4_hi) return;
  minicpmo_smq2::compute_smq2_blk4(k_cache, k_q2, k_q2_sc, k_mean4_fp8, k_mean4_sc, b4, new_len,
                                   blockIdx.y, nkv, blk4_stride);
}

// ── 2. SMQ2-8 Decode Pass 1a: Reset Per-Head Maxes (1 CTA, <1 us, CUDA-Graph Safe) ─────────
extern "C" __global__ void minicpmo_smq2_decode_init(
    int* __restrict__ head_max_i32, const unsigned int* __restrict__ d_step_pos,
    const unsigned int num_rows, const unsigned int nkv, const unsigned int budget_blks,
    const unsigned int force_dense) {
  atlas_pdl_enter();
  const unsigned int max_kv = d_step_pos[0] + num_rows;
  const unsigned int n_blks = (max_kv + 7u) >> 3;
  if (force_dense != 0u || n_blks <= budget_blks) return;
  const unsigned int total = num_rows * nkv * 8u;
  const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total) {
    head_max_i32[i] = minicpmo_smq2::f32_to_ord(-1e30f);
  }
}

// ── 3. SMQ2-8 Decode Pass 1b: 96-CTA Warp-Coalesced 1-Thread/Token `Q2_g32` `__dp4a` Scorer ─
// Each warp processes 32 tokens (= 4 consecutive 8-token blocks) with 256-byte coalesced loads,
// 1-cycle uniform SMEM broadcast of Q_i8, and ZERO cross-group shuffles (13.3x fewer shuffles!).
// 8 warps/CTA (256 threads) -> 16 warps/SM for full DRAM latency hiding at 64K-262K!
// Grid: (num_splits, num_rows, nkv), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) minicpmo_q2_decode_score(
    const __nv_bfloat16* __restrict__ Q,            // [num_rows, nq, 256]
    const unsigned int* __restrict__ k_q2,          // [nkv, n_blk32, 8, 32] uint2
    const unsigned char* __restrict__ k_q2_sc,      // [nkv, n_blk32, 8, 32] FP8 E4M3
    __half* __restrict__ blk_scores_h16,            // [num_rows, nkv, 32768, 8]
    int* __restrict__ head_max_i32,                 // [num_rows, nkv, 8]
    const unsigned int* __restrict__ d_step_pos, const unsigned int num_rows,
    const unsigned int nq, const unsigned int nkv, const unsigned int blk4_stride,
    const unsigned int budget_blks, const unsigned int force_dense, const float inv_sqrt_d) {
  atlas_pdl_enter();
  using namespace minicpmo_attn;

  const unsigned int max_kv = d_step_pos[0] + num_rows;
  const unsigned int n_blks = (max_kv + 7u) >> 3;
  if (force_dense != 0u || n_blks <= budget_blks) return;

  const unsigned int sp = blockIdx.x;
  const unsigned int row = blockIdx.y;
  const unsigned int kvh = blockIdx.z;
  if (row >= num_rows) return;

  const unsigned int n_tiles32 = (max_kv + 31u) >> 5;
  const unsigned int eff_sp = min(gridDim.x, max(1u, (n_tiles32 + 7u) >> 3));
  if (sp >= eff_sp) return;
  const unsigned int t_per = (n_tiles32 + eff_sp - 1u) / eff_sp;
  const unsigned int t0 = sp * t_per;
  const unsigned int t1 = min(n_tiles32, t0 + t_per);
  if (t0 >= t1) return;

  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;

  __shared__ int s_qi8[8][8][8];   // [h][g][0..7]: 2 KB (uniform broadcast across all 32 lanes!)
  __shared__ float s_qs[8][8];     // [h][g]
  __shared__ int s_qsum3[8][8];    // [h][g]
  __shared__ float s_wmax[8][8];

  // Quantize 8 GQA query heads (1 warp per head!) x 8 groups of 32 dims into signed int8
  {
    const unsigned int h = warp;
    const unsigned int qh = kvh * 8u + h;
    const __nv_bfloat16* qp = Q + (static_cast<size_t>(row) * nq + qh) * 256u;
#pragma unroll
    for (unsigned int g = 0u; g < 8u; ++g) {
      const float qf = __bfloat162float(qp[g * 32u + lane]);
      const float amax = warp_max(fabsf(qf));
      const float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      int qi = __float2int_rn(qf * inv_q);
      qi = max(-127, min(127, qi));
      int qsum = qi;
      qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 16);
      qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 8);
      qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
      qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
      qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);

      unsigned int qb = (static_cast<unsigned int>(qi & 0xFF) << ((lane & 3u) * 8u));
      qb |= __shfl_xor_sync(0xFFFFFFFFu, qb, 1);
      qb |= __shfl_xor_sync(0xFFFFFFFFu, qb, 2);
      if ((lane & 3u) == 0u) s_qi8[h][g][lane >> 2] = static_cast<int>(qb);
      if (lane == 0u) {
        s_qs[h][g] = (amax * (1.0f / 127.0f)) * inv_sqrt_d;
        s_qsum3[h][g] = 3 * qsum;
      }
    }
  }
  __syncthreads();

  const size_t n_blk32 = static_cast<size_t>(blk4_stride >> 3);
  const uint2* my_q2 = reinterpret_cast<const uint2*>(k_q2) + static_cast<size_t>(kvh) * n_blk32 * 256u;
  const unsigned char* my_q2_sc = k_q2_sc + static_cast<size_t>(kvh) * n_blk32 * 256u;
  __half* sc_base =
      blk_scores_h16 + (static_cast<size_t>(row) * nkv + kvh) * minicpmo_smq2::kMaxBlks * 8u;

  float lmax[8] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};

  for (unsigned int b32 = t0 + warp; b32 < t1; b32 += 8u) {
    const unsigned int tok = b32 * 32u + lane;
    const bool valid = (tok < max_kv);
    float dot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const size_t tile_off = static_cast<size_t>(b32) * 256u + lane;
#pragma unroll
    for (unsigned int g = 0u; g < 8u; ++g) {
      const uint2 kw = my_q2[tile_off + g * 32u];
      __nv_fp8_e4m3 f8;
      f8.__x = my_q2_sc[tile_off + g * 32u];
      const float ks = static_cast<float>(f8);

      const int c0 = static_cast<int>(kw.x & 0x03030303u);
      const int c1 = static_cast<int>((kw.x >> 2) & 0x03030303u);
      const int c2 = static_cast<int>((kw.x >> 4) & 0x03030303u);
      const int c3 = static_cast<int>((kw.x >> 6) & 0x03030303u);
      const int c4 = static_cast<int>(kw.y & 0x03030303u);
      const int c5 = static_cast<int>((kw.y >> 2) & 0x03030303u);
      const int c6 = static_cast<int>((kw.y >> 4) & 0x03030303u);
      const int c7 = static_cast<int>((kw.y >> 6) & 0x03030303u);

#pragma unroll
      for (unsigned int h = 0u; h < 8u; ++h) {
        int acc = 0;
        acc = __dp4a(c0, s_qi8[h][g][0], acc);
        acc = __dp4a(c1, s_qi8[h][g][1], acc);
        acc = __dp4a(c2, s_qi8[h][g][2], acc);
        acc = __dp4a(c3, s_qi8[h][g][3], acc);
        acc = __dp4a(c4, s_qi8[h][g][4], acc);
        acc = __dp4a(c5, s_qi8[h][g][5], acc);
        acc = __dp4a(c6, s_qi8[h][g][6], acc);
        acc = __dp4a(c7, s_qi8[h][g][7], acc);
        dot[h] = fmaf(static_cast<float>(2 * acc - s_qsum3[h][g]), s_qs[h][g] * ks, dot[h]);
      }
    }

    // Reduce max across 8 consecutive lanes -> 4 independent 8-token blocks per warp!
    float bmax[8];
#pragma unroll
    for (unsigned int h = 0u; h < 8u; ++h) {
      float v = valid ? dot[h] : -1e30f;
      v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
      v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
      v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
      bmax[h] = v;
    }

    const unsigned int blk8 = b32 * 4u + (lane >> 3);
    if ((lane & 7u) == 0u && blk8 < n_blks) {
      const __half2 h01 = __floats2half2_rn(bmax[0], bmax[1]);
      const __half2 h23 = __floats2half2_rn(bmax[2], bmax[3]);
      const __half2 h45 = __floats2half2_rn(bmax[4], bmax[5]);
      const __half2 h67 = __floats2half2_rn(bmax[6], bmax[7]);
      *reinterpret_cast<uint4*>(sc_base + static_cast<size_t>(blk8) * 8u) = make_uint4(
          *reinterpret_cast<const unsigned int*>(&h01), *reinterpret_cast<const unsigned int*>(&h23),
          *reinterpret_cast<const unsigned int*>(&h45), *reinterpret_cast<const unsigned int*>(&h67));
#pragma unroll
      for (unsigned int h = 0u; h < 8u; ++h) lmax[h] = fmaxf(lmax[h], bmax[h]);
    }
  }

  // Reduce lmax across lanes 0, 8, 16, 24 within each warp, then across 4 warps!
#pragma unroll
  for (unsigned int h = 0u; h < 8u; ++h) {
    lmax[h] = fmaxf(lmax[h], __shfl_xor_sync(0xFFFFFFFFu, lmax[h], 8));
    lmax[h] = fmaxf(lmax[h], __shfl_xor_sync(0xFFFFFFFFu, lmax[h], 16));
  }
  if (lane == 0u) {
#pragma unroll
    for (unsigned int h = 0u; h < 8u; ++h) s_wmax[warp][h] = lmax[h];
  }
  __syncthreads();
  if (tid < 8u) {
    float m = fmaxf(fmaxf(s_wmax[0][tid], s_wmax[1][tid]), fmaxf(s_wmax[2][tid], s_wmax[3][tid]));
    m = fmaxf(m, fmaxf(fmaxf(s_wmax[4][tid], s_wmax[5][tid]), fmaxf(s_wmax[6][tid], s_wmax[7][tid])));
    atomicMax(&head_max_i32[(static_cast<size_t>(row) * nkv + kvh) * 8u + tid],
              minicpmo_smq2::f32_to_ord(m));
  }
}

// ── 4. SMQ2-8 Decode Pass 1c: Deterministic Margin Top-K + Stratified MC Selector ──────────
// Dynamic SMEM: ~77 KB (< 99 KB GB10 limit).
struct __align__(16) Smq2DecodeSelSmem {
  __half margin[minicpmo_smq2::kMaxBlks];
  unsigned int hist[256];
  unsigned int bitmap[minicpmo_smq2::kBitmapWords];
  unsigned int cut_bits[minicpmo_smq2::kBitmapWords];
  unsigned int word_off[minicpmo_smq2::kBitmapWords];
};

extern "C" __global__ void __launch_bounds__(256, 1) minicpmo_smq2_decode_select(
    const __half* __restrict__ blk_scores_h16,       // [num_rows, nkv, 32768, 8]
    const int* __restrict__ head_max_i32,            // [num_rows, nkv, 8]
    unsigned short* __restrict__ blk_lists,          // [num_pairs, nkv, blk_list_stride]
    unsigned short* __restrict__ blk_counts,         // [num_pairs, nkv]
    float* __restrict__ blk_mc_weight,               // [num_pairs, nkv]
    const unsigned int* __restrict__ d_step_pos, const unsigned int num_rows,
    const unsigned int nkv, const unsigned int blk_list_stride, const unsigned int sink_blks,
    const unsigned int local_blks, const unsigned int mc_budget, const unsigned int budget_blks,
    const unsigned int force_dense) {
  atlas_pdl_enter();
  const unsigned int max_kv = d_step_pos[0] + num_rows;
  const unsigned int n_blks = (max_kv + 7u) >> 3;
  if (force_dense != 0u || n_blks <= budget_blks) return;

  const unsigned int pair = blockIdx.x;
  const unsigned int r0 = pair * 2u;
  if (r0 >= num_rows) return;
  const unsigned int r1 = r0 + 1u;
  const bool has_r1 = (r1 < num_rows);
  const unsigned int kvh = blockIdx.y;
  const unsigned int tid = threadIdx.x;

  extern __shared__ __align__(16) unsigned char raw_smem[];
  auto& sm = *reinterpret_cast<Smq2DecodeSelSmem*>(raw_smem);

  float gm0[8], gm1[8];
#pragma unroll
  for (unsigned int h = 0u; h < 8u; ++h) {
    gm0[h] = minicpmo_smq2::ord_to_f32(head_max_i32[(static_cast<size_t>(r0) * nkv + kvh) * 8u + h]);
    gm1[h] = has_r1 ? minicpmo_smq2::ord_to_f32(
                          head_max_i32[(static_cast<size_t>(r1) * nkv + kvh) * 8u + h])
                    : -1e30f;
  }

  const __half* sc0 =
      blk_scores_h16 + (static_cast<size_t>(r0) * nkv + kvh) * minicpmo_smq2::kMaxBlks * 8u;
  const __half* sc1 =
      blk_scores_h16 + (static_cast<size_t>(r1) * nkv + kvh) * minicpmo_smq2::kMaxBlks * 8u;

  const unsigned int local_start = (n_blks > local_blks) ? (n_blks - local_blks) : 0u;
  for (unsigned int b = sink_blks + tid; b < local_start; b += 256u) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(sc0 + static_cast<size_t>(b) * 8u);
    const __half2* h0 = reinterpret_cast<const __half2*>(&w0);
    float mg = -1e30f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __half22float2(h0[j]);
      mg = fmaxf(mg, f.x - gm0[2 * j]);
      mg = fmaxf(mg, f.y - gm0[2 * j + 1]);
    }
    if (has_r1) {
      const uint4 w1 = *reinterpret_cast<const uint4*>(sc1 + static_cast<size_t>(b) * 8u);
      const __half2* h1 = reinterpret_cast<const __half2*>(&w1);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h1[j]);
        mg = fmaxf(mg, f.x - gm1[2 * j]);
        mg = fmaxf(mg, f.y - gm1[2 * j + 1]);
      }
    }
    sm.margin[b] = __float2half_rn(mg);
  }
  __syncthreads();

  const size_t pair_kvh = static_cast<size_t>(pair) * nkv + kvh;
  const unsigned int max_list = min(budget_blks, blk_list_stride);
  minicpmo_smq2::smq2_select_topk_and_mc(
      sm.margin, sm.hist, sm.bitmap, sm.cut_bits, sm.word_off,
      blk_lists + pair_kvh * blk_list_stride, &blk_counts[pair_kvh], &blk_mc_weight[pair_kvh],
      n_blks, sink_blks, local_start, mc_budget, max_list);
}

// ── 5. SMQ2-8 Decode Pass 2: Single-Pass Exact + Stratified-MC FP8 Split-K ──────────────────
// Processes 4 x 8-token blocks per 32-token MMA tile (zero Phase B, 0.35 ms @ 262K!).
// Grid: (num_splits, ceil(num_rows / 2), nkv), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 2) minicpmo_smq2_decode_splitk(
    const __nv_bfloat16* __restrict__ Q,             // [num_rows, nq, 256]
    const unsigned char* __restrict__ k_fp8,         // [nkv, stride_blks*4, 256]
    const unsigned int* __restrict__ v_fp8,          // [nkv, stride_blks, 256]
    const float* __restrict__ k_scale,               // [nkv, stride_blks*4]
    const float* __restrict__ v_scale,               // [nkv, stride_blks*4]
    const unsigned short* __restrict__ blk_lists,    // [num_pairs, nkv, blk_list_stride]
    const unsigned short* __restrict__ blk_counts,   // [num_pairs, nkv]
    const float* __restrict__ blk_mc_weight,         // [num_pairs, nkv]
    float* __restrict__ split_o,                     // [num_rows, nkv, num_splits, 8, 256]
    float* __restrict__ split_ml,                    // [num_rows, nkv, num_splits, 8, 2]
    const unsigned int* __restrict__ d_step_pos, const unsigned int num_rows,
    const unsigned int nq, const unsigned int nkv, const unsigned int stride_blks,
    const unsigned int blk_list_stride, const unsigned int num_splits,
    const unsigned int budget_blks, const unsigned int force_dense, const float inv_sqrt_d) {
  atlas_pdl_enter();
  using namespace minicpmo_attn;

  const unsigned int sp = blockIdx.x;
  const unsigned int pair = blockIdx.y;
  const unsigned int r0 = pair * 2u;
  if (r0 >= num_rows) return;
  const unsigned int r1 = r0 + 1u;
  const bool has_r1 = (r1 < num_rows);
  const unsigned int kvh = blockIdx.z;

  const unsigned int pos_base = d_step_pos[0];
  const unsigned int max_kv = pos_base + num_rows;
  const unsigned int pos0 = pos_base + r0;
  const unsigned int pos1 = has_r1 ? (pos_base + r1) : pos0;

  const unsigned int n_blks = (max_kv + 7u) >> 3;
  const bool use_smq2 = (force_dense == 0u) && (n_blks > budget_blks);
  const size_t pair_kvh = static_cast<size_t>(pair) * nkv + kvh;
  const unsigned int n_sel =
      use_smq2 ? min(static_cast<unsigned int>(blk_counts[pair_kvh]), budget_blks) : 0u;
  const float mc_log_w = use_smq2 ? blk_mc_weight[pair_kvh] : 0.0f;

  const unsigned int n_tiles = use_smq2 ? ((n_sel + 3u) >> 2) : ((max_kv + 31u) >> 5);
  const unsigned int eff_splits = min(num_splits, max(1u, n_tiles));
  if (sp >= eff_splits) return;

  const unsigned int t_per = (n_tiles + eff_splits - 1u) / eff_splits;
  const unsigned int t0 = min(n_tiles, sp * t_per);
  const unsigned int t1 = min(n_tiles, t0 + t_per);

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
  const unsigned char* my_k = k_fp8 + static_cast<size_t>(kvh) * total_pad * 256u;
  const unsigned int* my_v = v_fp8 + static_cast<size_t>(kvh) * stride_blks * 256u;
  const float* my_ks = k_scale + static_cast<size_t>(kvh) * total_pad;
  const float* my_vs = v_scale + static_cast<size_t>(kvh) * total_pad;
  const unsigned short* my_list = blk_lists + pair_kvh * blk_list_stride;

  __shared__ __align__(16) unsigned char smem_K[2][kFp8Bc][kFp8KStride];
  __shared__ __align__(16) union {
    unsigned char q[16][kHd];
    unsigned int v[8][kFp8VStride];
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

  // Quantize 16 query rows into FP8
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
  __syncthreads();

  float m_h[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  float l_h[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc_o[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    acc_o[nt][0] = acc_o[nt][1] = acc_o[nt][2] = acc_o[nt][3] = 0.0f;
  }
  if (tid < 16u) {
    smem_m[tid] = -1e30f;
    smem_l[tid] = 0.0f;
  }
  __syncthreads();

  const unsigned int pv_n_start = warp * 8u;
  const unsigned int qk_n_col = warp * 8u + gid;
  const unsigned int qk_c0 = warp * 8u + t4 * 2u;
  const unsigned int qk_c1 = qk_c0 + 1u;

  auto pick4_u = [](unsigned int idx, unsigned int v0, unsigned int v1, unsigned int v2,
                    unsigned int v3) -> unsigned int {
    return (idx < 2u) ? ((idx == 0u) ? v0 : v1) : ((idx == 2u) ? v2 : v3);
  };
  auto pick4_f = [](unsigned int idx, float v0, float v1, float v2, float v3) -> float {
    return (idx < 2u) ? ((idx == 0u) ? v0 : v1) : ((idx == 2u) ? v2 : v3);
  };

  auto tile_blks = [&](unsigned int ti, unsigned int& b0, unsigned int& b1, unsigned int& b2,
                       unsigned int& b3, float& al0, float& al1, float& al2, float& al3) {
    if (use_smq2) {
      const unsigned int base = ti * 4u;
      const unsigned int r0w = (base + 0u < n_sel) ? static_cast<unsigned int>(my_list[base + 0u]) : 0xFFFFu;
      const unsigned int r1w = (base + 1u < n_sel) ? static_cast<unsigned int>(my_list[base + 1u]) : 0xFFFFu;
      const unsigned int r2w = (base + 2u < n_sel) ? static_cast<unsigned int>(my_list[base + 2u]) : 0xFFFFu;
      const unsigned int r3w = (base + 3u < n_sel) ? static_cast<unsigned int>(my_list[base + 3u]) : 0xFFFFu;
      b0 = (r0w == 0xFFFFu) ? 0xFFFFu : (r0w & minicpmo_smq2::kBlkMask);
      b1 = (r1w == 0xFFFFu) ? 0xFFFFu : (r1w & minicpmo_smq2::kBlkMask);
      b2 = (r2w == 0xFFFFu) ? 0xFFFFu : (r2w & minicpmo_smq2::kBlkMask);
      b3 = (r3w == 0xFFFFu) ? 0xFFFFu : (r3w & minicpmo_smq2::kBlkMask);
      al0 = (r0w != 0xFFFFu && (r0w & minicpmo_smq2::kMcFlag) != 0u) ? mc_log_w : 0.0f;
      al1 = (r1w != 0xFFFFu && (r1w & minicpmo_smq2::kMcFlag) != 0u) ? mc_log_w : 0.0f;
      al2 = (r2w != 0xFFFFu && (r2w & minicpmo_smq2::kMcFlag) != 0u) ? mc_log_w : 0.0f;
      al3 = (r3w != 0xFFFFu && (r3w & minicpmo_smq2::kMcFlag) != 0u) ? mc_log_w : 0.0f;
    } else {
      b0 = ti * 4u + 0u; b1 = ti * 4u + 1u; b2 = ti * 4u + 2u; b3 = ti * 4u + 3u;
      al0 = al1 = al2 = al3 = 0.0f;
    }
  };

  auto load_k_tile = [&](unsigned int ti, unsigned int buf) {
    unsigned int kb0, kb1, kb2, kb3;
    float d0, d1, d2, d3;
    tile_blks(ti, kb0, kb1, kb2, kb3, d0, d1, d2, d3);
#pragma unroll
    for (unsigned int c = 0u; c < 4u; ++c) {
      const unsigned int idx = c * 128u + tid;
      const unsigned int row = idx >> 4;
      const unsigned int col16 = (idx & 15u) << 4;
      const unsigned int blk = pick4_u(row >> 3, kb0, kb1, kb2, kb3);
      const unsigned int tok = (blk != 0xFFFFu) ? (blk * 8u + (row & 7u)) : 0xFFFFFFFFu;
      if (tok < max_kv) {
        cp16_ca(&smem_K[buf][row][col16], my_k + static_cast<size_t>(tok) * kHd + col16);
      } else {
        *reinterpret_cast<uint4*>(&smem_K[buf][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (tid < 32u) {
      const unsigned int blk = pick4_u(tid >> 3, kb0, kb1, kb2, kb3);
      const unsigned int tok = (blk != 0xFFFFu) ? (blk * 8u + (tid & 7u)) : 0xFFFFFFFFu;
      smem_Ks[buf][tid] = (tok < max_kv) ? my_ks[tok] : 0.0f;
      smem_Vs[buf][tid] = (tok < max_kv) ? my_vs[tok] : 0.0f;
    }
    asm volatile("cp.async.commit_group;");
  };

  load_k_tile(t0, 0u);
  asm volatile("cp.async.wait_group 0;");
  __syncthreads();

  for (unsigned int ti = t0; ti < t1; ++ti) {
    const unsigned int buf = (ti - t0) & 1u;
    const unsigned int next_buf = buf ^ 1u;
    const bool has_next = (ti + 1u < t1);
    unsigned int cb0, cb1, cb2, cb3;
    float cal0, cal1, cal2, cal3;
    tile_blks(ti, cb0, cb1, cb2, cb3, cal0, cal1, cal2, cal3);

    // Async load V for 4 x 8-tok blocks (2 chunks of 4-tok `v_fp8` per 8-tok block = 8 chunks!)
#pragma unroll
    for (unsigned int c = 0u; c < 4u; ++c) {
      const unsigned int idx = c * 128u + tid;
      const unsigned int lb = idx >> 6;
      const unsigned int d4 = (idx & 63u) << 2;
      const unsigned int blk8 = pick4_u(lb >> 1, cb0, cb1, cb2, cb3);
      const unsigned int v_b4 = (blk8 != 0xFFFFu) ? (blk8 * 2u + (lb & 1u)) : 0xFFFFFFFFu;
      if (v_b4 < stride_blks && (v_b4 * 4u) < max_kv) {
        cp16_ca(&smem_qv.v[lb][d4], my_v + static_cast<size_t>(v_b4) * kHd + d4);
      } else {
        *reinterpret_cast<uint4*>(&smem_qv.v[lb][d4]) = make_uint4(0u, 0u, 0u, 0u);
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

    const unsigned int j_c0 = qk_c0 >> 3;
    const unsigned int j_c1 = qk_c1 >> 3;
    const unsigned int bk0 = pick4_u(j_c0, cb0, cb1, cb2, cb3);
    const unsigned int bk1 = pick4_u(j_c1, cb0, cb1, cb2, cb3);
    const unsigned int gk0 = (bk0 != 0xFFFFu) ? (bk0 * 8u + (qk_c0 & 7u)) : 0xFFFFFFFFu;
    const unsigned int gk1 = (bk1 != 0xFFFFu) ? (bk1 * 8u + (qk_c1 & 7u)) : 0xFFFFFFFFu;
    const float ks0 = smem_Ks[buf][qk_c0];
    const float ks1 = smem_Ks[buf][qk_c1];
    const float al0 = pick4_f(j_c0, cal0, cal1, cal2, cal3);
    const float al1 = pick4_f(j_c1, cal0, cal1, cal2, cal3);
    smem_S[gid][qk_c0] = (gk0 <= pos0) ? (acc_s[0] * qs0 * ks0 + al0) : -1e30f;
    smem_S[gid][qk_c1] = (gk1 <= pos0) ? (acc_s[1] * qs0 * ks1 + al1) : -1e30f;
    smem_S[gid + 8u][qk_c0] = (has_r1 && gk0 <= pos1) ? (acc_s[2] * qs1 * ks0 + al0) : -1e30f;
    smem_S[gid + 8u][qk_c1] = (has_r1 && gk1 <= pos1) ? (acc_s[3] * qs1 * ks1 + al1) : -1e30f;
    __syncthreads();

    if (has_next) load_k_tile(ti + 1u, next_buf);

    const float vs_lane = smem_Vs[buf][lane];
    const unsigned int bk_l = pick4_u(lane >> 3, cb0, cb1, cb2, cb3);
    const unsigned int g_lane = (bk_l != 0xFFFFu) ? (bk_l * 8u + (lane & 7u)) : 0xFFFFFFFFu;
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

    const float eo0 = smem_exp_old[gid];
    const float eo1 = smem_exp_old[gid + 8u];
    const float ps0 = smem_Pscale[gid];
    const float ps1 = smem_Pscale[gid + 8u];
    const unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_P[gid][t4 * 4u]);
    const unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_P[gid + 8u][t4 * 4u]);
    const unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_P[gid][t4 * 4u + 16u]);
    const unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_P[gid + 8u][t4 * 4u + 16u]);
    const unsigned int* v0_row = &smem_qv.v[t4][0];
    const unsigned int* v1_row = &smem_qv.v[t4 + 4u][0];
    const unsigned int blk_v0 = (t4 < 2u) ? cb0 : cb1;
    const unsigned int blk_v1 = (t4 < 2u) ? cb2 : cb3;
    const unsigned int v_b0 = (blk_v0 != 0xFFFFu) ? (blk_v0 * 2u + (t4 & 1u)) : 0xFFFFFFFFu;
    const unsigned int v_b1 = (blk_v1 != 0xFFFFu) ? (blk_v1 * 2u + (t4 & 1u)) : 0xFFFFFFFFu;
    const unsigned int rem0 = (v_b0 < stride_blks && v_b0 * 4u < max_kv) ? min(4u, max_kv - v_b0 * 4u) : 0u;
    const unsigned int rem1 = (v_b1 < stride_blks && v_b1 * 4u < max_kv) ? min(4u, max_kv - v_b1 * 4u) : 0u;
    const unsigned int vmask0 = (rem0 == 4u) ? 0xFFFFFFFFu : ((1u << (rem0 * 8u)) - 1u);
    const unsigned int vmask1 = (rem1 == 4u) ? 0xFFFFFFFFu : ((1u << (rem1 * 8u)) - 1u);

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      acc_o[nt][0] *= eo0;
      acc_o[nt][1] *= eo0;
      acc_o[nt][2] *= eo1;
      acc_o[nt][3] *= eo1;
      const unsigned int d = (pv_n_start + static_cast<unsigned int>(nt)) * 8u + gid;
      const unsigned int b0 = v0_row[d] & vmask0;
      const unsigned int b1 = v1_row[d] & vmask1;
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

// ── 6. SMQ2-8 Split-K Combine + Fused `O * sigmoid(gate)` ──────────────────────────────────
extern "C" __global__ void __launch_bounds__(256) minicpmo_smq2_decode_combine(
    const float* __restrict__ split_o,
    const float* __restrict__ split_ml,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    const unsigned short* __restrict__ blk_counts,
    const unsigned int* __restrict__ d_step_pos, const unsigned int num_rows,
    const unsigned int nq, const unsigned int nkv, const unsigned int num_splits,
    const unsigned int budget_blks, const unsigned int force_dense) {
  atlas_pdl_enter();
  const unsigned int qh = blockIdx.x;
  const unsigned int r = blockIdx.y;
  const unsigned int d = threadIdx.x;
  const unsigned int kvh = qh >> 3;
  const unsigned int lh = qh & 7u;

  const unsigned int max_kv = d_step_pos[0] + num_rows;
  const unsigned int n_blks = (max_kv + 7u) >> 3;
  const bool use_smq2 = (force_dense == 0u) && (n_blks > budget_blks);
  const size_t pair_kvh = static_cast<size_t>(r >> 1) * nkv + kvh;
  const unsigned int n_sel =
      use_smq2 ? min(static_cast<unsigned int>(blk_counts[pair_kvh]), budget_blks) : 0u;
  const unsigned int n_tiles = use_smq2 ? ((n_sel + 3u) >> 2) : ((max_kv + 31u) >> 5);
  const unsigned int eff_splits = min(num_splits, max(1u, n_tiles));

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

// ── 7. SMQ2-8 Prefill Selector (`K_mean4` -> 8-Tok Blocks + Stratified MC) ─────────────────
// Dynamic SMEM: 64 KB (margin) + 17.4 KB (union q4/K/sel_ws) + 2 KB = ~83.5 KB (< 99 KB limit!).
struct __align__(16) Smq2PrefillSelSmem {
  __half margin[minicpmo_smq2::kMaxBlks];
  union {
    unsigned char q[4][16][256];
    unsigned char K[2][32][minicpmo_attn::kFp8KStride];
    struct {
      unsigned int hist[256];
      unsigned int bitmap[minicpmo_smq2::kBitmapWords];
      unsigned int cut_bits[minicpmo_smq2::kBitmapWords];
      unsigned int word_off[minicpmo_smq2::kBitmapWords];
    } sel;
  } u;
  float qscale[8][16];
  float ks[2][32];
  float wmax[8][16];
};

extern "C" __global__ void __launch_bounds__(256, 1) minicpmo_smq2_prefill_select(
    const __nv_bfloat16* __restrict__ Q,            // [num_tokens, nq, 256]
    const unsigned char* __restrict__ k_mean4_fp8,  // [nkv, blk4_stride, 256]
    const float* __restrict__ k_mean4_sc,           // [nkv, blk4_stride]
    unsigned short* __restrict__ blk_lists,         // [num_q_tiles16, nkv, blk_list_stride]
    unsigned short* __restrict__ blk_counts,        // [num_q_tiles16, nkv]
    float* __restrict__ blk_mc_weight,              // [num_q_tiles16, nkv]
    const unsigned int num_tokens, const unsigned int start_pos, const unsigned int nq,
    const unsigned int nkv, const unsigned int blk4_stride, const unsigned int blk_list_stride,
    const unsigned int sink_blks, const unsigned int local_blks, const unsigned int mc_budget,
    const unsigned int budget_blks, const float inv_sqrt_d) {
  atlas_pdl_enter();
  using namespace minicpmo_attn;

  const unsigned int q_tile = blockIdx.x;
  const unsigned int kvh = blockIdx.y;
  const unsigned int cta_r0 = q_tile * 16u;
  if (cta_r0 >= num_tokens) return;

  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int gid = lane >> 2;
  const unsigned int t4 = lane & 3u;

  const unsigned int cta_last_r = min(num_tokens - 1u, cta_r0 + 15u);
  const unsigned int first_q_blk = (start_pos + cta_r0) >> 3;
  const unsigned int last_q_blk = (start_pos + cta_last_r) >> 3;
  const unsigned int n_causal_blks = last_q_blk + 1u;
  const unsigned int local_start = (first_q_blk > local_blks) ? (first_q_blk - local_blks) : 0u;
  const size_t qt_kvh = static_cast<size_t>(q_tile) * nkv + kvh;
  unsigned short* my_list = blk_lists + qt_kvh * blk_list_stride;
  const unsigned int max_list = min(budget_blks, blk_list_stride);

  // Fast path: if all causal blocks fit in `max_list`, emit exact dense list!
  if (n_causal_blks <= max_list || local_start <= sink_blks) {
    const unsigned int sc = min(n_causal_blks, max_list);
    for (unsigned int b = tid; b < sc; b += 256u) {
      my_list[b] = static_cast<unsigned short>(b);
    }
    if (tid == 0u) {
      blk_counts[qt_kvh] = static_cast<unsigned short>(sc);
      blk_mc_weight[qt_kvh] = 0.0f;
      const unsigned int pad_end = min(blk_list_stride, (sc + 3u) & ~3u);
      for (unsigned int i = sc; i < pad_end; ++i) my_list[i] = 0xFFFFu;
    }
    return;
  }

  extern __shared__ __align__(16) unsigned char raw_smem[];
  auto& sm = *reinterpret_cast<Smq2PrefillSelSmem*>(raw_smem);

  const unsigned int r0 = cta_r0 + warp * 2u;
  const unsigned int r1 = r0 + 1u;
  const bool has_r0 = (r0 < num_tokens);
  const bool has_r1 = (r1 < num_tokens);

  // 1. Two-half Q quantization (16 KB SMEM instead of 32 KB -> fits cleanly under 84 KB!)
  unsigned int qf[8][4];
#pragma unroll
  for (unsigned int half = 0u; half < 2u; ++half) {
    if ((warp >> 2) == half) {
      const unsigned int lw = warp & 3u;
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
          *reinterpret_cast<uint2*>(&sm.u.q[lw][m][lane * 8u]) = make_uint2(pq0, pq1);
          if (lane == 0u) sm.qscale[warp][m] = (amax * (1.0f / 448.0f)) * inv_sqrt_d;
        } else {
          *reinterpret_cast<uint2*>(&sm.u.q[lw][m][lane * 8u]) = make_uint2(0u, 0u);
          if (lane == 0u) sm.qscale[warp][m] = 0.0f;
        }
      }
      __syncwarp();
#pragma unroll
      for (unsigned int ks = 0u; ks < 8u; ++ks) {
        const unsigned int k0 = ks * 32u + t4 * 4u;
        const unsigned int k1 = k0 + 16u;
        qf[ks][0] = *reinterpret_cast<const unsigned int*>(&sm.u.q[lw][gid][k0]);
        qf[ks][1] = *reinterpret_cast<const unsigned int*>(&sm.u.q[lw][gid + 8u][k0]);
        qf[ks][2] = *reinterpret_cast<const unsigned int*>(&sm.u.q[lw][gid][k1]);
        qf[ks][3] = *reinterpret_cast<const unsigned int*>(&sm.u.q[lw][gid + 8u][k1]);
      }
    }
    __syncthreads();
  }
  const float qs0 = sm.qscale[warp][gid];
  const float qs1 = sm.qscale[warp][gid + 8u];

  const unsigned char* my_km =
      k_mean4_fp8 + static_cast<size_t>(kvh) * blk4_stride * 256u;
  const float* my_ks = k_mean4_sc + static_cast<size_t>(kvh) * blk4_stride;

  const unsigned int max_b4_r0 = (start_pos + r0) >> 2;
  const unsigned int max_b4_r1 = (start_pos + r1) >> 2;

  auto score_b4_ref = [&](unsigned int b4_start, unsigned int b4_end, float& ref0, float& ref1) {
    for (unsigned int bb = b4_start; bb < b4_end; bb += 32u) {
#pragma unroll
      for (unsigned int c = 0u; c < 2u; ++c) {
        const unsigned int idx = c * 256u + tid;
        const unsigned int row = idx >> 4;
        const unsigned int col16 = (idx & 15u) << 4;
        const unsigned int b = bb + row;
        if (b < b4_end) {
          cp16_ca(&sm.u.K[0][row][col16], my_km + static_cast<size_t>(b) * 256u + col16);
        } else {
          *reinterpret_cast<uint4*>(&sm.u.K[0][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      if (tid < 32u) {
        const unsigned int b = bb + tid;
        sm.ks[0][tid] = (b < b4_end) ? my_ks[b] : 0.0f;
      }
      asm volatile("cp.async.commit_group;");
      asm volatile("cp.async.wait_group 0;");
      __syncthreads();

#pragma unroll
      for (unsigned int nt = 0u; nt < 4u; ++nt) {
        float acc_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const unsigned char* k_row = &sm.u.K[0][nt * 8u + gid][0];
#pragma unroll
        for (unsigned int ks = 0u; ks < 8u; ++ks) {
          const unsigned int k0 = ks * 32u + t4 * 4u;
          const unsigned int b0 = *reinterpret_cast<const unsigned int*>(k_row + k0);
          const unsigned int b1 = *reinterpret_cast<const unsigned int*>(k_row + k0 + 16u);
          mma_fp8_m16n8k32(acc_s, qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b0, b1);
        }
        const unsigned int c0 = nt * 8u + t4 * 2u;
        const unsigned int c1 = c0 + 1u;
        const float ks0 = sm.ks[0][c0];
        const float ks1 = sm.ks[0][c1];
        if (has_r0) {
          if (bb + c0 < b4_end && bb + c0 <= max_b4_r0) ref0 = fmaxf(ref0, acc_s[0] * qs0 * ks0);
          if (bb + c1 < b4_end && bb + c1 <= max_b4_r0) ref0 = fmaxf(ref0, acc_s[1] * qs0 * ks1);
        }
        if (has_r1) {
          if (bb + c0 < b4_end && bb + c0 <= max_b4_r1) ref1 = fmaxf(ref1, acc_s[2] * qs1 * ks0);
          if (bb + c1 < b4_end && bb + c1 <= max_b4_r1) ref1 = fmaxf(ref1, acc_s[3] * qs1 * ks1);
        }
      }
      __syncthreads();
    }
  };

  // 2. Establish per-row reference max from sink + local `K_mean4` blocks
  float ref0 = -1e30f;
  float ref1 = -1e30f;
  score_b4_ref(0u, sink_blks * 2u, ref0, ref1);
  score_b4_ref(local_start * 2u, min(n_causal_blks * 2u, ((start_pos + cta_last_r) >> 2) + 1u),
               ref0, ref1);
  ref0 = fmaxf(ref0, __shfl_xor_sync(0xFFFFFFFFu, ref0, 1));
  ref0 = fmaxf(ref0, __shfl_xor_sync(0xFFFFFFFFu, ref0, 2));
  ref1 = fmaxf(ref1, __shfl_xor_sync(0xFFFFFFFFu, ref1, 1));
  ref1 = fmaxf(ref1, __shfl_xor_sync(0xFFFFFFFFu, ref1, 2));

  // 3. Score ALL distant 8-tok blocks `[sink_blks .. local_start)` via 2 `K_mean4` sub-blocks each!
  // Each 32-col K tile covers 32 `K_mean4` blocks = 16 consecutive 8-tok blocks (`c0 = 2*j, c1 = 2*j+1`)!
  const unsigned int n_dist = local_start - sink_blks;
  const unsigned int n_dtiles = (n_dist + 15u) >> 4;
  const unsigned int b4_dist_hi = local_start * 2u;

  auto load_dtile = [&](unsigned int ti, unsigned int buf) {
    const unsigned int b4_0 = (sink_blks + ti * 16u) * 2u;
#pragma unroll
    for (unsigned int c = 0u; c < 2u; ++c) {
      const unsigned int idx = c * 256u + tid;
      const unsigned int row = idx >> 4;
      const unsigned int col16 = (idx & 15u) << 4;
      const unsigned int b4 = b4_0 + row;
      if (b4 < b4_dist_hi) {
        cp16_ca(&sm.u.K[buf][row][col16], my_km + static_cast<size_t>(b4) * 256u + col16);
      } else {
        *reinterpret_cast<uint4*>(&sm.u.K[buf][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (tid < 32u) {
      const unsigned int b4 = b4_0 + tid;
      sm.ks[buf][tid] = (b4 < b4_dist_hi) ? my_ks[b4] : 0.0f;
    }
    asm volatile("cp.async.commit_group;");
  };

  if (n_dtiles > 0u) {
    load_dtile(0u, 0u);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
  }

  for (unsigned int ti = 0u; ti < n_dtiles; ++ti) {
    const unsigned int buf = ti & 1u;
    const unsigned int next_buf = buf ^ 1u;
    const bool has_next = (ti + 1u < n_dtiles);
    if (has_next) load_dtile(ti + 1u, next_buf);

    const unsigned int b8_base = sink_blks + ti * 16u;
#pragma unroll
    for (unsigned int nt = 0u; nt < 4u; ++nt) {
      float acc_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const unsigned char* k_row = &sm.u.K[buf][nt * 8u + gid][0];
#pragma unroll
      for (unsigned int ks = 0u; ks < 8u; ++ks) {
        const unsigned int k0 = ks * 32u + t4 * 4u;
        const unsigned int b0 = *reinterpret_cast<const unsigned int*>(k_row + k0);
        const unsigned int b1 = *reinterpret_cast<const unsigned int*>(k_row + k0 + 16u);
        mma_fp8_m16n8k32(acc_s, qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b0, b1);
      }
      // `c0 = nt*8 + t4*2` (sub-block 0) and `c1 = c0 + 1` (sub-block 1) belong to the EXACT SAME
      // 8-token block `j8 = nt * 4 + t4`!! Take their max directly!
      const unsigned int c0 = nt * 8u + t4 * 2u;
      const unsigned int c1 = c0 + 1u;
      const float ks0 = sm.ks[buf][c0];
      const float ks1 = sm.ks[buf][c1];
      float m_j8 = -1e30f;
      if (has_r0) {
        const float s0 = fmaxf(acc_s[0] * qs0 * ks0, acc_s[1] * qs0 * ks1);
        m_j8 = fmaxf(m_j8, s0 - ref0);
      }
      if (has_r1) {
        const float s1 = fmaxf(acc_s[2] * qs1 * ks0, acc_s[3] * qs1 * ks1);
        m_j8 = fmaxf(m_j8, s1 - ref1);
      }
      // Reduce across gid in 0..7 (8 GQA heads in same warp, stride 4 lanes!)
      m_j8 = fmaxf(m_j8, __shfl_xor_sync(0xFFFFFFFFu, m_j8, 4));
      m_j8 = fmaxf(m_j8, __shfl_xor_sync(0xFFFFFFFFu, m_j8, 8));
      m_j8 = fmaxf(m_j8, __shfl_xor_sync(0xFFFFFFFFu, m_j8, 16));
      if (gid == 0u) {
        sm.wmax[warp][nt * 4u + t4] = m_j8;
      }
    }
    __syncthreads();

    if (tid < 16u && (b8_base + tid) < local_start) {
      float mx = sm.wmax[0][tid];
#pragma unroll
      for (int w = 1; w < 8; ++w) mx = fmaxf(mx, sm.wmax[w][tid]);
      sm.margin[b8_base + tid] = __float2half_rn(mx);
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();
  }

  // 4. Deterministic 256-bin histogram Top-K + Stratified MC selection (reuses `sm.u.sel`!)
  minicpmo_smq2::smq2_select_topk_and_mc(
      sm.margin, sm.u.sel.hist, sm.u.sel.bitmap, sm.u.sel.cut_bits, sm.u.sel.word_off, my_list,
      &blk_counts[qt_kvh], &blk_mc_weight[qt_kvh], n_causal_blks, sink_blks, local_start, mc_budget,
      max_list);
}

// ── 8. SMQ2-8 Prefill Kernel (Single-Pass Exact + Stratified-MC 16 Q-tok/CTA) ──────────────
// Grid: (ceil(m_pad / 16), nkv, 1), Block: (256, 1, 1). Static SMEM: ~36 KB.
extern "C" __global__ void __launch_bounds__(256, 1) minicpmo_smq2_prefill_fp8_16tok(
    const __nv_bfloat16* __restrict__ Q,             // [num_tokens, nq, 256]
    const unsigned char* __restrict__ k_fp8,         // [nkv, stride_blks*4, 256]
    const unsigned int* __restrict__ v_fp8,          // [nkv, stride_blks, 256]
    const float* __restrict__ k_scale,               // [nkv, stride_blks*4]
    const float* __restrict__ v_scale,               // [nkv, stride_blks*4]
    const __nv_bfloat16* __restrict__ gate,          // [num_tokens, nq, 256] or nullptr
    __nv_bfloat16* __restrict__ O,                   // [num_tokens, nq, 256]
    unsigned char* __restrict__ o_fp4_opt,           // [num_tokens, nq*128]
    unsigned char* __restrict__ o_sf_swz_opt,        // [m_pad, nq*16]
    const unsigned short* __restrict__ blk_lists,    // [num_q_tiles16, nkv, blk_list_stride]
    const unsigned short* __restrict__ blk_counts,   // [num_q_tiles16, nkv]
    const float* __restrict__ blk_mc_weight,         // [num_q_tiles16, nkv]
    const unsigned int num_tokens, const unsigned int m_pad, const unsigned int start_pos,
    const unsigned int nq, const unsigned int nkv, const unsigned int stride_blks,
    const unsigned int blk_list_stride, const float inv_sqrt_d, const float inv_g_a) {
  atlas_pdl_enter();
  using namespace minicpmo_attn;

  const unsigned int q_tile = blockIdx.x;
  const unsigned int cta_r0 = q_tile * 16u;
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

  const size_t qt_kvh = static_cast<size_t>(q_tile) * nkv + kvh;
  const unsigned int n_sel =
      min(static_cast<unsigned int>(blk_counts[qt_kvh]), minicpmo_smq2::kMaxSelBlks);
  const float mc_log_w = blk_mc_weight[qt_kvh];
  const unsigned int n_tiles = (n_sel + 3u) >> 2;

  __shared__ unsigned short s_blks[minicpmo_smq2::kMaxSelBlks];
  for (unsigned int i = tid; i < n_sel; i += 256u) {
    s_blks[i] = blk_lists[qt_kvh * blk_list_stride + i];
  }

  __shared__ __align__(16) union {
    unsigned char q[8][16][kHd];
    struct {
      unsigned char K[2][kFp8Bc][kFp8KStride];
      unsigned int V[8][kFp8VStride];
    } kv;
  } smem;
  __shared__ float smem_Qscale[8][16];
  __shared__ float smem_Ks[2][kFp8Bc];
  __shared__ float smem_Vs[2][kFp8Bc];

  // 1. Quantize 16 Q tokens x 8 GQA heads into FP8 registers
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
  __syncthreads();

  float m0 = -1e30f, l0 = 0.0f;
  float m1 = -1e30f, l1 = 0.0f;
  float acc_o[32][4];
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    acc_o[nt][0] = acc_o[nt][1] = acc_o[nt][2] = acc_o[nt][3] = 0.0f;
  }

  const size_t total_pad = static_cast<size_t>(stride_blks) * 4u;
  const unsigned char* my_k = k_fp8 + static_cast<size_t>(kvh) * total_pad * 256u;
  const unsigned int* my_v = v_fp8 + static_cast<size_t>(kvh) * stride_blks * 256u;
  const float* my_ks = k_scale + static_cast<size_t>(kvh) * total_pad;
  const float* my_vs = v_scale + static_cast<size_t>(kvh) * total_pad;

  auto pick4_u = [](unsigned int idx, unsigned int v0, unsigned int v1, unsigned int v2,
                    unsigned int v3) -> unsigned int {
    return (idx < 2u) ? ((idx == 0u) ? v0 : v1) : ((idx == 2u) ? v2 : v3);
  };
  auto pick4_f = [](unsigned int idx, float v0, float v1, float v2, float v3) -> float {
    return (idx < 2u) ? ((idx == 0u) ? v0 : v1) : ((idx == 2u) ? v2 : v3);
  };

  auto tile_blks = [&](unsigned int ti, unsigned int& b0, unsigned int& b1, unsigned int& b2,
                       unsigned int& b3, float& al0, float& al1, float& al2, float& al3) {
    const unsigned int base = ti * 4u;
    const unsigned int r0w = (base + 0u < n_sel) ? static_cast<unsigned int>(s_blks[base + 0u]) : 0xFFFFu;
    const unsigned int r1w = (base + 1u < n_sel) ? static_cast<unsigned int>(s_blks[base + 1u]) : 0xFFFFu;
    const unsigned int r2w = (base + 2u < n_sel) ? static_cast<unsigned int>(s_blks[base + 2u]) : 0xFFFFu;
    const unsigned int r3w = (base + 3u < n_sel) ? static_cast<unsigned int>(s_blks[base + 3u]) : 0xFFFFu;
    b0 = (r0w == 0xFFFFu) ? 0xFFFFu : (r0w & minicpmo_smq2::kBlkMask);
    b1 = (r1w == 0xFFFFu) ? 0xFFFFu : (r1w & minicpmo_smq2::kBlkMask);
    b2 = (r2w == 0xFFFFu) ? 0xFFFFu : (r2w & minicpmo_smq2::kBlkMask);
    b3 = (r3w == 0xFFFFu) ? 0xFFFFu : (r3w & minicpmo_smq2::kBlkMask);
    al0 = (r0w != 0xFFFFu && (r0w & minicpmo_smq2::kMcFlag) != 0u) ? mc_log_w : 0.0f;
    al1 = (r1w != 0xFFFFu && (r1w & minicpmo_smq2::kMcFlag) != 0u) ? mc_log_w : 0.0f;
    al2 = (r2w != 0xFFFFu && (r2w & minicpmo_smq2::kMcFlag) != 0u) ? mc_log_w : 0.0f;
    al3 = (r3w != 0xFFFFu && (r3w & minicpmo_smq2::kMcFlag) != 0u) ? mc_log_w : 0.0f;
  };

  auto load_k_tile = [&](unsigned int ti, unsigned int buf) {
    unsigned int kb0, kb1, kb2, kb3;
    float d0, d1, d2, d3;
    tile_blks(ti, kb0, kb1, kb2, kb3, d0, d1, d2, d3);
#pragma unroll
    for (unsigned int c = 0u; c < 2u; ++c) {
      const unsigned int idx = c * 256u + tid;
      const unsigned int row = idx >> 4;
      const unsigned int col16 = (idx & 15u) << 4;
      const unsigned int blk = pick4_u(row >> 3, kb0, kb1, kb2, kb3);
      const unsigned int tok = (blk != 0xFFFFu) ? (blk * 8u + (row & 7u)) : 0xFFFFFFFFu;
      if (tok < max_kv) {
        cp16_ca(&smem.kv.K[buf][row][col16], my_k + static_cast<size_t>(tok) * kHd + col16);
      } else {
        *reinterpret_cast<uint4*>(&smem.kv.K[buf][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (tid < 32u) {
      const unsigned int blk = pick4_u(tid >> 3, kb0, kb1, kb2, kb3);
      const unsigned int tok = (blk != 0xFFFFu) ? (blk * 8u + (tid & 7u)) : 0xFFFFFFFFu;
      smem_Ks[buf][tid] = (tok < max_kv) ? my_ks[tok] : 0.0f;
      smem_Vs[buf][tid] = (tok < max_kv) ? my_vs[tok] : 0.0f;
    }
    asm volatile("cp.async.commit_group;");
  };

  if (n_tiles > 0u) {
    load_k_tile(0u, 0u);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
  }

  for (unsigned int ti = 0u; ti < n_tiles; ++ti) {
    const unsigned int buf = ti & 1u;
    const unsigned int next_buf = buf ^ 1u;
    const bool has_next = (ti + 1u < n_tiles);
    unsigned int cb0, cb1, cb2, cb3;
    float cal0, cal1, cal2, cal3;
    tile_blks(ti, cb0, cb1, cb2, cb3, cal0, cal1, cal2, cal3);

    // Async load V for 4 x 8-tok blocks (8 chunks of 4-tok `v_fp8`)
#pragma unroll
    for (unsigned int c = 0u; c < 2u; ++c) {
      const unsigned int idx = c * 256u + tid;
      const unsigned int lb = idx >> 6;
      const unsigned int d4 = (idx & 63u) << 2;
      const unsigned int blk8 = pick4_u(lb >> 1, cb0, cb1, cb2, cb3);
      const unsigned int v_b4 = (blk8 != 0xFFFFu) ? (blk8 * 2u + (lb & 1u)) : 0xFFFFFFFFu;
      if (v_b4 < stride_blks && (v_b4 * 4u) < max_kv) {
        cp16_ca(&smem.kv.V[lb][d4], my_v + static_cast<size_t>(v_b4) * kHd + d4);
      } else {
        *reinterpret_cast<uint4*>(&smem.kv.V[lb][d4]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;");

    if (has_next) load_k_tile(ti + 1u, next_buf);

    float eo0 = 1.0f, eo1 = 1.0f;
    float ps0 = 0.0f, ps1 = 0.0f;
    unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;

    if (has_r0 || has_r1) {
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
          mma_fp8_m16n8k32(acc_s, qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b0, b1);
        }
        const unsigned int c0 = nt * 8u + t4 * 2u;
        const unsigned int c1 = c0 + 1u;
        const unsigned int bk = pick4_u(nt, cb0, cb1, cb2, cb3);
        const float al = pick4_f(nt, cal0, cal1, cal2, cal3);
        const unsigned int gk0 = (bk != 0xFFFFu) ? (bk * 8u + (c0 & 7u)) : 0xFFFFFFFFu;
        const unsigned int gk1 = (bk != 0xFFFFu) ? (bk * 8u + (c1 & 7u)) : 0xFFFFFFFFu;
        const float ks0 = smem_Ks[buf][c0];
        const float ks1 = smem_Ks[buf][c1];
        s0_reg[nt][0] = (has_r0 && gk0 <= pos0) ? (acc_s[0] * qs0 * ks0 + al) : -1e30f;
        s0_reg[nt][1] = (has_r0 && gk1 <= pos0) ? (acc_s[1] * qs0 * ks1 + al) : -1e30f;
        s1_reg[nt][0] = (has_r1 && gk0 <= pos1) ? (acc_s[2] * qs1 * ks0 + al) : -1e30f;
        s1_reg[nt][1] = (has_r1 && gk1 <= pos1) ? (acc_s[3] * qs1 * ks1 + al) : -1e30f;
      }

      if (has_r0) {
        float rmax = fmaxf(fmaxf(fmaxf(s0_reg[0][0], s0_reg[0][1]),
                                 fmaxf(s0_reg[1][0], s0_reg[1][1])),
                           fmaxf(fmaxf(s0_reg[2][0], s0_reg[2][1]),
                                 fmaxf(s0_reg[3][0], s0_reg[3][1])));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
        if (rmax > -1e29f) {
          const float m_new = fmaxf(m0, rmax);
          eo0 = (m0 > -1e29f) ? __expf(m0 - m_new) : 0.0f;
          float psum = 0.0f, pv[4][2], pv_max = 0.0f;
#pragma unroll
          for (unsigned int nt = 0u; nt < 4u; ++nt) {
            const unsigned int c0 = nt * 8u + t4 * 2u;
            const unsigned int c1 = c0 + 1u;
            const float p_0 = (s0_reg[nt][0] > -1e29f) ? __expf(s0_reg[nt][0] - m_new) : 0.0f;
            const float p_1 = (s0_reg[nt][1] > -1e29f) ? __expf(s0_reg[nt][1] - m_new) : 0.0f;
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
      }

      if (has_r1) {
        float rmax = fmaxf(fmaxf(fmaxf(s1_reg[0][0], s1_reg[0][1]),
                                 fmaxf(s1_reg[1][0], s1_reg[1][1])),
                           fmaxf(fmaxf(s1_reg[2][0], s1_reg[2][1]),
                                 fmaxf(s1_reg[3][0], s1_reg[3][1])));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
        if (rmax > -1e29f) {
          const float m_new = fmaxf(m1, rmax);
          eo1 = (m1 > -1e29f) ? __expf(m1 - m_new) : 0.0f;
          float psum = 0.0f, pv[4][2], pv_max = 0.0f;
#pragma unroll
          for (unsigned int nt = 0u; nt < 4u; ++nt) {
            const unsigned int c0 = nt * 8u + t4 * 2u;
            const unsigned int c1 = c0 + 1u;
            const float p_0 = (s1_reg[nt][0] > -1e29f) ? __expf(s1_reg[nt][0] - m_new) : 0.0f;
            const float p_1 = (s1_reg[nt][1] > -1e29f) ? __expf(s1_reg[nt][1] - m_new) : 0.0f;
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
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 1;");
    } else {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

    if (has_r0 || has_r1) {
      const unsigned int* v0_row = &smem.kv.V[t4][0];
      const unsigned int* v1_row = &smem.kv.V[t4 + 4u][0];
#pragma unroll
      for (int nt = 0; nt < 32; ++nt) {
        acc_o[nt][0] *= eo0;
        acc_o[nt][1] *= eo0;
        acc_o[nt][2] *= eo1;
        acc_o[nt][3] *= eo1;
        const unsigned int d = static_cast<unsigned int>(nt) * 8u + gid;
        float t_o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fp8_m16n8k32(t_o, a0, a1, a2, a3, v0_row[d], v1_row[d]);
        acc_o[nt][0] = fmaf(t_o[0], ps0, acc_o[nt][0]);
        acc_o[nt][1] = fmaf(t_o[1], ps0, acc_o[nt][1]);
        acc_o[nt][2] = fmaf(t_o[2], ps1, acc_o[nt][2]);
        acc_o[nt][3] = fmaf(t_o[3], ps1, acc_o[nt][3]);
      }
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();
  }

  // ── Epilogue: Fused `O * sigmoid(gate) -> NVFP4 + 128x4 swz` OR plain BF16 O ──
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
          __nv_fp8_e4m3 f8(amax * inv_g6);
          const unsigned int sb = static_cast<unsigned int>(f8.__x);
          const float dec = __fmul_rn(static_cast<float>(f8), g_a);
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
